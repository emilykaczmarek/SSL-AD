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
import torch.nn.functional as F
import torch.distributed as dist

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from pretraining_dataloader import make_dataset
from model import TOPC_Model
from nt_xent import NT_Xent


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


def all_gather_tensor(tensor):
    """Non-differentiable cross-rank gather used for the permutation-head CE.

    Note: ``dist.all_gather`` does not propagate gradients, so other ranks'
    logits contribute to the loss value but not to gradients. Under DDP at
    world_size W this effectively scales the perm-head's gradient by 1/W
    compared to computing CE on local logits only. Preserved here verbatim so
    public users reproducing the paper's results match the original training
    dynamics exactly.
    """
    tensors_gather = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(tensors_gather, tensor)
    return torch.cat(tensors_gather, dim=0)


PERM_CLASSES = {n: list(itertools.permutations(range(n))) for n in (2, 3, 4)}


def order_class_index(order):
    order_tuple = tuple(order.tolist())
    return PERM_CLASSES[len(order)].index(order_tuple)


def custom_collate(batch):
    """Stacks the two contrastive views produced by PublicDataset(contrastive=True)."""
    view1 = [item["view1"] for item in batch]
    view2 = [item["view2"] for item in batch]
    return {"view1": torch.stack(view1), "view2": torch.stack(view2)}


DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "config_topc.yml")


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
    world_size = dist.get_world_size() if distributed else 1
    is_main = (not distributed) or (dist.get_rank() == 0)

    # One dataset per supported tuple length; we pick a random length per epoch
    # so the model trains all three heads.
    train_loaders = {}
    for t in [2, 3, 4]:
        dataset = make_dataset(csv=config["data"]["csv_file"], num_scans=t, contrastive=True)
        sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
        loader = DataLoader(
            dataset,
            batch_size=config["data"]["batch_size"],
            shuffle=(sampler is None),
            sampler=sampler,
            collate_fn=custom_collate,
            num_workers=config["data"]["num_workers"],
            pin_memory=True,
            drop_last=True,
        )
        train_loaders[t] = {"loader": loader, "sampler": sampler}

        if is_main:
            print(f"[T={t}] samples={len(loader.dataset)} batch={loader.batch_size} batches/epoch={len(loader)}")

    model = TOPC_Model().to(device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
        )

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
    simclr_loss_fn = NT_Xent(config["data"]["batch_size"], 0.5, world_size)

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
                view1 = sample["view1"].to(device)
                view2 = sample["view2"].to(device)

                # Defense in depth: the dataloader already filters NaN/Inf and empty
                # volumes, but strong crop+affine augs can occasionally produce a
                # post-augmentation sample with no brain voxels remaining, and
                # downstream numerical edge cases can still introduce NaN/Inf —
                # drop the batch rather than poison the gradient.
                if torch.isnan(view1).any() or torch.isinf(view1).any():
                    if is_main:
                        print("NaN/Inf in batch inputs — skipping batch.")
                    continue
                if view1.sum() == 0:
                    if is_main:
                        print("All-zero batch input — skipping batch.")
                    continue

                optimizer.zero_grad()
                simclr1, simclr2, logits_perm_local, perm_labels_local = model(view1, view2)
                if simclr1.numel() == 0 or simclr2.numel() == 0:
                    if is_main:
                        print(f"[Rank {dist.get_rank() if distributed else 0}] Skipping empty SimCLR batch.")
                    continue

                loss_simclr = simclr_loss_fn(simclr1, simclr2)
                perm_labels_local = perm_labels_local.to(device).unsqueeze(1)

                if distributed and world_size > 1:
                    logits_perm_all = all_gather_tensor(logits_perm_local)
                    perm_labels_all = all_gather_tensor(perm_labels_local)
                else:
                    logits_perm_all = logits_perm_local
                    perm_labels_all = perm_labels_local

                loss_perm = F.cross_entropy(logits_perm_all.float(), perm_labels_all.squeeze(1).long())
                loss = loss_perm + loss_simclr

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item() * view1.size(0)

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
