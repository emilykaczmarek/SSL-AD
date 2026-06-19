import os
import random
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import nibabel as nib
import torch
from torch import Tensor
from torch.utils.data import Dataset
from collections import Counter
from logging import getLogger

from monai.transforms import (
    Compose, RandSpatialCropd, Resized, RandFlipd, RandAffined,
    RandShiftIntensityd, RandGaussianNoised, Affined, GaussianSmoothd
)

logger = getLogger()
_GLOBAL_SEED = 0

def _load_array(path: str) -> np.ndarray:
    """Load a 3D volume from an exact file path (NIfTI .nii/.nii.gz or .npy)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Path not found: {path}")
    if path.endswith(".npy"):
        arr = np.load(path)
        return np.asarray(arr, dtype=np.float32)
    if path.endswith(".nii") or path.endswith(".nii.gz"):
        nii = nib.load(path, mmap=True)
        return np.asarray(nii.dataobj, dtype=np.float32)
    raise ValueError(f"Unsupported file extension: {path}")


def load_paths_csv(csv_path: str, num_images):
    """
    Build a single patient dictionary from a CSV where each row contains
    up to 4 (scan,mask) pairs.

    Required columns: PTID, label, scan_path1, mask_path1
    Optional columns: scan_path2..4, mask_path2..4

    Returns:
      {
        PTID: [ { "label": float, "image_paths": [str,...], "mask_paths": [str,...], "time": None }, ... ],
        ...
      }
    """
    df = pd.read_csv(csv_path)
    required = {"PTID", "label", "scan_path1", "mask_path1"}
    missing = required - set(df.columns)
    assert not missing, f"CSV is missing required columns: {missing}"

    # ensure optional columns exist for uniform access
    for c in ["scan_path2", "scan_path3", "scan_path4",
              "mask_path2", "mask_path3", "mask_path4"]:
        if c not in df.columns:
            df[c] = np.nan

    dataset_dict = {}
    any_mode = isinstance(num_images, str) and num_images.lower() == "any"

    for _, row in df.iterrows():
        pid = str(row["PTID"])
        label = float(row["label"])

        scan_paths = [row[f"scan_path{i}"] for i in range(1, 5)]
        mask_paths = [row[f"mask_path{i}"] for i in range(1, 5)]

        # keep pairs where BOTH scan and mask are provided
        pairs = [
            (s, m) for s, m in zip(scan_paths, mask_paths)
            if isinstance(s, str) and len(s) > 0 and isinstance(m, str) and len(m) > 0
        ]

        if any_mode:
            if len(pairs) < 1:
                continue

        else:
            if len(pairs) != num_images:
                continue

        entry = {
            "label": label,
            "image_paths": [p[0] for p in pairs],
            "mask_paths":  [p[1] for p in pairs],
            "time": None,
        }

        if pid not in dataset_dict:
            dataset_dict[pid] = []
        dataset_dict[pid].append(entry)

    return dataset_dict


class PublicDataset(Dataset):
    def __init__(
        self,
        dataset_dict,
        transform = None,
        global_std = 18.2,
        contrastive = False
    ):
        self.dataset_dict = dataset_dict
        self.sample_keys = list(dataset_dict)  # one index per PTID
        self.global_std = global_std
        self.transform = transform
        self.contrastive = contrastive

    def __len__(self):
        return len(self.sample_keys)

    def scale_by_global_std(self, images: Tensor, masks: Tensor, eps: float=1e-12) -> Tensor:
        out = (images * masks) / (self.global_std + eps)
        return out * masks

    def _load_entry(self, entry: Dict) -> Dict[str, np.ndarray]:
        """Load one (possibly multi-timepoint) entry (raises on failure)."""
        imgs, masks = [], []
        image_paths = entry["image_paths"]
        mask_paths  = entry["mask_paths"]

        for img_path, msk_path in zip(image_paths, mask_paths):
            img  = _load_array(img_path)
            mask = _load_array(msk_path)
            imgs.append(img)
            masks.append(mask)

        return {
            "MRI":  np.stack(imgs),   # [T, Z, Y, X]
            "MASK": np.stack(masks),  # [T, Z, Y, X]
        }

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, float, None]]:
        pid = self.sample_keys[idx]
        candidates = self.dataset_dict[pid] 

        k = random.randrange(len(candidates))
        entry = candidates[k]

        arrays = self._load_entry(entry)
        item = {
            "MRI": arrays["MRI"],
            "MASK": arrays["MASK"]}

        for key in ("MRI", "MASK"):
            arr = item[key]
            if np.isnan(arr).any() or np.isinf(arr).any():
                raise ValueError("NaN/Inf encountered")
            
            arr = np.transpose(arr, (0, 3, 2, 1))[:, 10:160, 19:211, 1:]
            item[key] = np.ascontiguousarray(arr, dtype=np.float32)

        if self.contrastive:
            d1 = {"MRI": item["MRI"].copy(), "MASK": item["MASK"].copy()}
            d2 = {"MRI": item["MRI"].copy(), "MASK": item["MASK"].copy()}

            if self.transform is not None:
                d1 = self.transform(d1) 
                d2 = self.transform(d2)

            v1 = self.scale_by_global_std(d1['MRI'], d1['MASK']).squeeze(1)
            v2 = self.scale_by_global_std(d2['MRI'], d2['MASK']).squeeze(1)

            return {
                "view1": v1,
                "view2": v2,
            }

        if self.transform is not None:
            item = self.transform(item)
        y = self.scale_by_global_std(item['MRI'], item['MASK']).squeeze(1)

        item['MRI'] = y.contiguous()
        del item['MASK']

        if torch.isnan(item['MRI']).any() or item['MRI'].sum() == 0:
            raise ValueError("Empty/NaN sample")

        return item


class CustomTemporalAugmentationSimplified:
    def __init__(self, max_rotation=0.34, translate_range=15, scale_range=(0.9, 1.3),
                  apply_prob=0.5, gaussian_sigma_range=(0.25, 1.5), gaussian_noise_std_range=(0.05, 0.09)):
        self.max_rotation, self.translate_range, self.scale_range = max_rotation, translate_range, scale_range
        self.apply_prob, self.gaussian_sigma_range, self.gaussian_noise_std_range = apply_prob, gaussian_sigma_range, gaussian_noise_std_range

    def __call__(self, sample_dict):
        MRI = torch.tensor(sample_dict["MRI"], dtype=torch.float32).unsqueeze(1)  # [T, 1, D, H, W]
        MASK = torch.tensor(sample_dict["MASK"], dtype=torch.float32).unsqueeze(1)
        assert MRI.shape == MASK.shape, "MRI and MASK shape mismatch"
        T = MRI.shape[0]

        # 1. Shared affine parameters
        if random.random() < self.apply_prob:
            rotate_params = (random.uniform(-self.max_rotation, self.max_rotation),) * 3
            translate_params = tuple(random.uniform(-self.translate_range, self.translate_range) for _ in range(3))
            scale_params = tuple(random.uniform(*self.scale_range) for _ in range(3))
        else:
            rotate_params = (0, 0, 0)
            translate_params = (0, 0, 0)
            scale_params = (1, 1, 1)

        transform_affine = Affined(
            keys=["MRI", "MASK"],
            rotate_params=rotate_params,
            translate_params=translate_params,
            scale_params=scale_params,
            padding_mode='zeros'
        )

        # 2. Apply everything per timepoint
        MRI_aug, MASK_aug = [], []
        for t in range(T):
            mri_t = MRI[t]  # [1, D, H, W]
            mask_t = MASK[t]

            # Apply shared affine
            augmented = transform_affine({"MRI": mri_t, "MASK": mask_t})
            mri_t = augmented["MRI"]
            mask_t = augmented["MASK"]

            # Apply per-timepoint blur
            if random.random() < self.apply_prob:
                sigma = tuple(random.uniform(*self.gaussian_sigma_range) for _ in range(3))
                mri_t = GaussianSmoothd(keys=["MRI"], sigma=sigma)({"MRI": mri_t})["MRI"]

            # Apply per-timepoint noise
            if random.random() < self.apply_prob:
                noise_std = random.uniform(*self.gaussian_noise_std_range)
                mri_t += torch.randn_like(mri_t) * noise_std

            MRI_aug.append(mri_t)
            MASK_aug.append(mask_t)

        # 3. Stack back
        MRI_aug = torch.stack(MRI_aug)   # [T, 1, D, H, W]
        MASK_aug = torch.stack(MASK_aug)

        return {"MRI": MRI_aug, "MASK": MASK_aug}


def make_dataset(
    csv,
    num_scans=1,
    seed=42,
    contrastive=False
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset_dict = load_paths_csv(csv_path=csv, num_images=num_scans)

    transform = CustomTemporalAugmentationSimplified()
    dataset = PublicDataset(dataset_dict, transform=transform, contrastive=contrastive)

    return dataset