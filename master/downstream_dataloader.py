import os
import random
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import nibabel as nib
import torch
from torch import Tensor
from torch.utils.data import Dataset

from monai.transforms import (
    Compose, RandSpatialCropd, Resized, RandFlipd, RandAffined,
    RandShiftIntensityd, RandGaussianNoised
)


def _load_array(path: str) -> np.ndarray:
    """Load a 3D volume from an exact file path (.npy, .nii, .nii.gz)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Path not found: {path}")
    if path.endswith(".npy"):
        return np.asarray(np.load(path), dtype=np.float32)
    if path.endswith(".nii") or path.endswith(".nii.gz"):
        img = nib.load(path, mmap=True)
        return np.asarray(img.dataobj, dtype=np.float32)
    raise ValueError(f"Unsupported file extension: {path}")


def load_samples_csv(csv_path: str, num_scans: int) -> List[Dict]:
    """Read one CSV of samples for a single split.

    Required columns: PTID, label, scan_path1..scan_path{num_scans},
                      mask_path1..mask_path{num_scans}.
    If num_scans > 1: time_between1..time_between{num_scans-1}.
    """
    df = pd.read_csv(csv_path)
    samples = []
    for _, row in df.iterrows():
        scans = [row[f"scan_path{i}"] for i in range(1, num_scans + 1)]
        masks = [row[f"mask_path{i}"] for i in range(1, num_scans + 1)]
        times = None
        if num_scans > 1:
            times = [row[f"time_between{i}"] for i in range(1, num_scans)]

        samples.append({
            "ptid": str(row["PTID"]),
            "label": float(row["label"]),
            "image_paths": scans,
            "mask_paths": masks,
            "time_between": times,
        })

    return samples


class DownstreamDataset(Dataset):
    """Per-sample loader for downstream classification.

    Each item loads N scan/mask pairs, applies the brain-region crop, optionally
    runs MONAI augmentations on the training split, then masks and scales by
    the global brain-voxel std.
    """

    def __init__(self, samples, transform=None, time_cond=False):
        self.samples = samples
        self.transform = transform
        self.time_cond = time_cond

    def __len__(self):
        return len(self.samples)

    def scale_by_global_std(
        self,
        images: Tensor,
        masks: Tensor,
        global_std: float = 18.2,
        eps: float = 1e-12,
    ) -> Tensor:
        """Scale brain-region voxels by a global std; leave background untouched."""
        images = images.mul(masks)
        images = images.div(global_std + eps)
        images = images.mul(masks)
        return images

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, float, None]]:
        sample = self.samples[idx]
        item = {}

        imgs = [_load_array(p) for p in sample["image_paths"]]
        msks = [_load_array(p) for p in sample["mask_paths"]]

        item["MRI"] = np.stack(imgs, axis=0).astype(np.float32)
        item["MASK"] = np.stack(msks, axis=0).astype(np.float32)

        for key in ("MRI", "MASK"):
            arr = item[key]
            if np.isnan(arr).any() or np.isinf(arr).any():
                raise ValueError("NaN/Inf encountered")
            arr = np.transpose(arr, (0, 3, 2, 1))[:, 10:160, 19:211, 1:]
            item[key] = arr

        if self.transform is not None:
            item = self.transform(item)

        for key in list(item.keys()):
            if key.endswith("transforms"):
                del item[key]
            elif key not in ("label", "time"):
                item[key] = torch.Tensor(item[key].astype(np.float32)).type(torch.FloatTensor)

        processed_imgs = []
        for t in range(len(item["MRI"])):
            processed_imgs.append(
                self.scale_by_global_std(
                    item["MRI"][t].unsqueeze(0).unsqueeze(1),
                    item["MASK"][t].unsqueeze(0).unsqueeze(1),
                ).squeeze()
            )

        del item["MASK"]
        item["MRI"] = torch.stack(processed_imgs)

        if torch.isnan(item["MRI"]).any() or item["MRI"].sum() == 0:
            raise ValueError("Empty/NaN sample")

        item["label"] = sample["label"]
        item["time"] = sample["time_between"] if self.time_cond else None

        return item


train_transforms = Compose([
    RandSpatialCropd(keys=["MRI", "MASK"], roi_size=(90, 115, 115), random_center=True, random_size=True),
    Resized(keys=["MRI", "MASK"], spatial_size=(150, 192, 192), mode=["trilinear", "nearest"]),
    RandFlipd(keys=["MRI", "MASK"], prob=0.5, spatial_axis=2),
    RandAffined(
        keys=["MRI", "MASK"], prob=0.7,
        rotate_range=(0.1, 0.1, 0.1),
        scale_range=(0.15, 0.15, 0.15),
        translate_range=(5, 5, 5),
        padding_mode="border",
    ),
    RandShiftIntensityd(keys=["MRI"], offsets=0.1, prob=0.5),
    RandGaussianNoised(keys=["MRI"], prob=0.2, mean=0.0, std=0.1),
])


def make_dataset(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    num_scans: int,
    time_cond: bool = False,
    seed: int = 42,
):
    """Build (train_ds, val_ds, test_ds) from three separate CSVs.

    Each CSV must have the schema documented in ``load_samples_csv``.
    Train uses random augmentations; val/test load the volumes untransformed.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    train_samples = load_samples_csv(train_csv, num_scans)
    val_samples = load_samples_csv(val_csv, num_scans)
    test_samples = load_samples_csv(test_csv, num_scans)

    train_ds = DownstreamDataset(train_samples, transform=train_transforms, time_cond=time_cond)
    val_ds = DownstreamDataset(val_samples, transform=None, time_cond=time_cond)
    test_ds = DownstreamDataset(test_samples, transform=None, time_cond=time_cond)

    return train_ds, val_ds, test_ds
