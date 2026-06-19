import os
import random
import itertools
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
from model import TOP_Model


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


PERM_CLASSES = {n: list(itertools.permutations(range(n))) for n in (2, 3, 4)}


def order_class_index(order):
    order_tuple = tuple(order.tolist())
    return PERM_CLASSES[len(order)].index(order_tuple)


def custom_collate(batch):
    """For each sample, randomly permute its T scans and label the batch with
    the permutation index. Class spaces: 2 (T=2), 6 (T=3), 24 (T=4).
    """
    padded_images = []
    labels = []
    for item in batch:
        img = item["MRI"]
        n = img.shape[0]
        perm = torch.randperm(n)
        permuted_img = img[perm]
        padded_images.append(permuted_img)
        labels.append(order_class_index(perm))

    return {
        "image": torch.stack(padded_images),
        "label": torch.tensor(labels),
    }


DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "config_top.yml")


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

    # One dataset per supported tuple length; we pick a random length per epoch
    # so the model trains all three heads.
    train_loaders = {}
    for t in [2, 3, 4]:
        dataset = make_dataset(csv=config["data"]["csv_file"], num_scans=t)
        sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
        loader = DataLoader(
            dataset,
            batch_size=config["data"]["batch_size"],
            shuffle=(sampler is None),
            sampler=sampler,
            collate_fn=custom_collate,
            num_workers=config["data"]["num_workers"],
            pin_memory=True,
        )
        train_loaders[t] = {"loader": loader, "sampler": sampler}

        if is_main:
            print(f"[T={t}] samples={len(loader.dataset)} batch={loader.batch_size} batches/epoch={len(loader)}")

    model = TOP_Model().to(device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
        )

    criterion = nn.CrossEntropyLoss()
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
            # Pick a tuple length on rank 0, broadcast so all ranks train the
            # same head this epoch.
            if not distributed or dist.get_rank() == 0:
                chosen = torch.tensor(random.choice([2, 3, 4]), dtype=torch.long, device=device)
            else:
                chosen = torch.empty(1, dtype=torch.long, device=device)
            if distributed:
                dist.broadcast(chosen, src=0)
            tuple_length = chosen.item()

            train_info = train_loaders[tuple_length]
            train_loader = train_info["loader"]
            if train_info["sampler"] is not None:
                train_info["sampler"].set_epoch(epoch)

            model.train()
            train_loss = 0.0

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            for sample in tqdm(train_loader, desc=f"Training Epoch {epoch}/{max_epochs - 1} (T={tuple_length})"):
                inputs = sample["image"].to(device)
                labels = sample["label"].long().to(device)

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
                    loss = criterion(outputs, labels)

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

            train_loss = train_loss / len(train_loader.dataset)

            if is_main:
                print(f"Epoch {epoch}/{max_epochs - 1} (T={tuple_length}) Train Loss: {train_loss:.4f}")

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
