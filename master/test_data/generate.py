"""Generate synthetic 3D MRI volumes and CSVs for smoke-testing the pipeline.

Run from anywhere:
    python master/test_data/generate.py

Writes everything alongside this script:
    master/test_data/scans/{PID}_scan_{t}.npy
    master/test_data/masks/{PID}_mask_{t}.npy
    master/test_data/pretrain.csv
    master/test_data/downstream_train.csv
    master/test_data/downstream_val.csv
    master/test_data/downstream_test.csv

The synthetic volumes are 64^3 — much smaller than real MNI 152 (193x229x193),
but go through the same crop/resize pipeline so they exercise every code path.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCAN_DIR = os.path.join(HERE, "scans")
MASK_DIR = os.path.join(HERE, "masks")
os.makedirs(SCAN_DIR, exist_ok=True)
os.makedirs(MASK_DIR, exist_ok=True)

# CSV rows store paths relative to master/ so the generated CSVs are portable.
# This is the convention the README documents: run the training/eval scripts
# from master/, and these relative paths just work.
REL_SCAN_DIR = os.path.join("test_data", "scans")
REL_MASK_DIR = os.path.join("test_data", "masks")

NUM_PATIENTS = 8           # enough to fill val/test splits with both classes
SCANS_PER_PATIENT = 4
# Pre-transpose .npy shape (D, H, W). Must be large enough that after
# transpose+crop ([:, 10:160, 19:211, 1:]) the result is ≥ (90, 115, 115) so
# that the MONAI RandSpatialCropd doesn't fail. Real MNI 152 is (193, 229, 193).
SHAPE = (128, 144, 128)
SEED = 42


def make_spherical_mask(shape, margin=2):
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    center = np.array(shape) / 2
    radius = min(shape) / 2 - margin
    sq = (ii - center[0]) ** 2 + (jj - center[1]) ** 2 + (kk - center[2]) ** 2
    return (sq < radius ** 2).astype(np.float32)


def synth_scan(rng, mask):
    """Random brain-shaped MRI intensities (roughly the magnitude of real T1)."""
    bg = rng.normal(loc=50.0, scale=15.0, size=mask.shape).astype(np.float32)
    bg = np.clip(bg, 0, None)
    return bg * mask


def generate_volumes():
    rng = np.random.default_rng(SEED)
    mask = make_spherical_mask(SHAPE)
    patient_ids = [f"P{i+1:03d}" for i in range(NUM_PATIENTS)]
    for pid in patient_ids:
        for t in range(1, SCANS_PER_PATIENT + 1):
            np.save(os.path.join(SCAN_DIR, f"{pid}_scan_{t}.npy"), synth_scan(rng, mask))
            np.save(os.path.join(MASK_DIR, f"{pid}_mask_{t}.npy"), mask)
    return patient_ids


def scan_path(pid, t):
    return os.path.join(REL_SCAN_DIR, f"{pid}_scan_{t}.npy")


def mask_path(pid, t):
    return os.path.join(REL_MASK_DIR, f"{pid}_mask_{t}.npy")


def write_pretrain_csv(patient_ids):
    """Each row = one consecutive sub-tuple of length 2, 3, or 4.

    For a 4-scan patient, contributes 3 pairs + 2 triplets + 1 quad = 6 rows.
    """
    rows = []
    for pid in patient_ids:
        for n in (2, 3, 4):
            for start in range(SCANS_PER_PATIENT - n + 1):
                row = {"PTID": pid, "label": 0}
                for i in range(4):
                    if i < n:
                        row[f"scan_path{i+1}"] = scan_path(pid, start + i + 1)
                        row[f"mask_path{i+1}"] = mask_path(pid, start + i + 1)
                    else:
                        row[f"scan_path{i+1}"] = ""
                        row[f"mask_path{i+1}"] = ""
                rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "pretrain.csv"), index=False)
    print(f"  pretrain.csv          ({len(rows)} rows)")


def make_downstream_row(pid, label, num_scans):
    row = {"PTID": pid, "label": label}
    for i in range(num_scans):
        row[f"scan_path{i+1}"] = scan_path(pid, i + 1)
        row[f"mask_path{i+1}"] = mask_path(pid, i + 1)
    for i in range(num_scans - 1):
        row[f"time_between{i+1}"] = 1.0  # arbitrary; in months/years depending on convention
    return row


def write_downstream_csvs(patient_ids, num_scans=2):
    """2 scans per patient, binary labels, balanced across splits."""
    # Alternate labels so each split has both classes
    rows = [make_downstream_row(pid, i % 2, num_scans) for i, pid in enumerate(patient_ids)]
    # 4 train, 2 val, 2 test — each split contains one of each class
    splits = {
        "downstream_train.csv": rows[:4],
        "downstream_val.csv": rows[4:6],
        "downstream_test.csv": rows[6:8],
    }
    for name, split_rows in splits.items():
        pd.DataFrame(split_rows).to_csv(os.path.join(HERE, name), index=False)
        print(f"  {name}  ({len(split_rows)} rows)")


def main():
    print("Generating synthetic MRI volumes…")
    patient_ids = generate_volumes()
    print(f"  {NUM_PATIENTS} patients × {SCANS_PER_PATIENT} scans × {SHAPE} → "
          f"{NUM_PATIENTS * SCANS_PER_PATIENT * 2} .npy files")
    print("Writing CSVs…")
    write_pretrain_csv(patient_ids)
    write_downstream_csvs(patient_ids)
    print("Done.")


if __name__ == "__main__":
    main()
