import os
import random
import argparse
import yaml
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from pretraining_dataloader import make_dataset
from model import TOV_Model


def setup_ddp():
    if "RANK" in os.environ and "LOCAL_RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank
    else:
        return 0


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TOVCollator:
    """Builds (sequence, in-order?) pairs for temporal-order verification.

    Half the batch gets its scans permuted (label = 0, "out of order"); the
    other half stays in chronological order (label = 1). Variable-length
    sequences are zero-padded along the time dimension to ``max_seq_len`` so
    every batch tensor has a uniform shape.
    """

    def __init__(self, max_seq_len):
        self.max_seq_len = max_seq_len

    def __call__(self, batch):
        padded_images = []
        labels = []

        indices = list(range(len(batch)))
        random.shuffle(indices)
        shuffled_indices = set(indices[: len(batch) // 2])

        for i, item in enumerate(batch):
            img = item["MRI"]
            if i in shuffled_indices:
                n = img.shape[0]
                perm = torch.randperm(n)
                while torch.equal(perm, torch.arange(n)):
                    perm = torch.randperm(n)
                img = img[perm]
                label = torch.tensor(0.0)
            else:
                label = torch.tensor(1.0)

            pad_size = self.max_seq_len - img.shape[0]
            if pad_size > 0:
                padding = torch.zeros((pad_size,) + img.shape[1:])
                img = torch.cat([img, padding], dim=0)

            padded_images.append(img)
            labels.append(label)

        return {
            "image": torch.stack(padded_images, dim=0),
            "label": torch.stack(labels),
        }


DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "config_tov.yml")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to the training config YAML.")
    args = parser.parse_args()

    local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(42)
    torch.set_float32_matmul_precision("medium")

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    distributed = dist.is_initialized()
    is_main = (not distributed) or (dist.get_rank() == 0)

    dataset = make_dataset(csv=config["data"]["csv_file"], num_scans="any")

    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    collator = TOVCollator(max_seq_len=config["data"]["collate"])
    loader = DataLoader(
        dataset,
        batch_size=config["data"]["batch_size"],
        sampler=sampler,
        shuffle=(sampler is None),
        collate_fn=collator,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
    )

    model = TOV_Model().to(device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["optim"]["lr"],
        weight_decay=config["optim"]["weight_decay"],
    )
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=100, T_mult=1)
    scaler = GradScaler()

    save_dir = config["logger"]["save_dir"]
    latest_path = os.path.join(save_dir, "latest.pth")
    start_epoch = 0

    if is_main:
        os.makedirs(save_dir, exist_ok=True)

    if os.path.exists(latest_path):
        map_location = {f"cuda:0": f"cuda:{local_rank}"} if device.type == "cuda" else "cpu"
        checkpoint = torch.load(latest_path, map_location=map_location)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        if is_main:
            print(f"Resumed from checkpoint at epoch {start_epoch}")

    max_epochs = int(config["model"]["max_epochs"])

    try:
        for epoch in range(start_epoch, max_epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)

            model.train()
            train_loss = 0.0

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            for sample in tqdm(loader, desc=f"Training Epoch {epoch}/{max_epochs - 1}"):
                inputs = sample["image"].to(device)
                labels = sample["label"].float().to(device)

                # Defense in depth: the dataloader already filters NaN/Inf and empty
                # volumes, but strong crop+affine augs can occasionally produce a
                # post-augmentation sample with no brain voxels remaining, and
                # downstream numerical edge cases can still introduce NaN/Inf —
                # drop the batch rather than poison the gradient.
                if torch.isnan(inputs).any() or torch.isinf(inputs).any():
                    if is_main:
                        print("NaN/Inf in batch inputs — skipping batch.")
                    continue
                if inputs.abs().sum() == 0:
                    if is_main:
                        print("All-zero batch input — skipping batch.")
                    continue

                optimizer.zero_grad()
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels.unsqueeze(1))

                # fp16 autocast can overflow to NaN/Inf on rare batches; GradScaler
                # will skip the optimizer step itself, but we also skip loss tracking
                # so train_loss stays clean.
                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    if is_main:
                        print("NaN/Inf in model outputs — skipping batch.")
                    continue

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item() * inputs.size(0)

            train_loss = train_loss / len(loader.dataset)

            if is_main:
                print(f"Epoch {epoch}/{max_epochs - 1} Train Loss: {train_loss:.4f}")

                latest_ckpt = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "epoch": epoch,
                }
                torch.save(latest_ckpt, latest_path)

                if epoch % 10 == 0:
                    epoch_ckpt_path = os.path.join(
                        os.path.dirname(latest_path),
                        f"checkpoint_epoch_{epoch}.pt",
                    )
                    torch.save(latest_ckpt, epoch_ckpt_path)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
