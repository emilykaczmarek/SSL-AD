# SSL-AD

PyTorch code for **SSL-AD: Spatiotemporal Self-supervised Learning for Generalizability and Adaptability Across Alzheimer's Prediction Tasks and Datasets**.

Self-supervised pretraining of 3D brain MRI representations using **longitudinal temporal structure**, with three pretext tasks, evaluated on Alzheimer's-related downstream classification (CN/MCI/AD, MCI→AD conversion, CN→MCI conversion).

## Overview

The repository supports three self-supervised pretext tasks and a downstream supervised fine-tuning pipeline. All three pretext tasks share a 3D ResNet-18 backbone and operate over longitudinal sequences of T1-weighted brain MRI scans from the same patient.

### Pretext tasks

1. **TOV — Temporal Order Verification.** Binary "is this sequence in chronological order?" classification. Half of each batch is shuffled; the model learns to detect inverted timelines. ([`train_tov.py`](master/train_tov.py))
2. **TOP — Temporal Order Prediction.** Multi-class classification of the *exact* permutation of 2, 3, or 4 scans (2!, 3!, or 4! classes). A different head is trained for each tuple length, randomly selected per epoch. ([`train_top.py`](master/train_top.py))
3. **TOPC — Temporal Order Prediction + Contrastive.** Combines TOP with a SimCLR-style contrastive loss between two augmented views of the same sequence. Two heads are trained jointly: a permutation classifier and a SimCLR projector. ([`train_topc.py`](master/train_topc.py))

After pretraining, the backbone is fine-tuned on labeled MRI for downstream classification (binary or multi-class).

## Installation

```bash
pip install -r master/requirements.txt
```

Python 3.8.16 is recommended.

## Dataset Preprocessing and Formatting

Preprocessing is performed using the publicly available [TurboPrep](https://github.com/LemuelPuglisi/turboprep). To reproduce the preprocessing, run:

```bash
turboprep $T1_FILE $OUTPUT_DIR $T1_TEMPLATE -m t1 -r r
```

- `$T1_FILE` should be the path to a T1 MRI scan in `.nii.gz` format.
- `$OUTPUT_DIR` is a path to a directory where TurboPrep will output `normalized.nii.gz` (preprocessed MRI) and `mask.nii.gz` (brain mask). Since TurboPrep outputs the same filenames every time, use a unique output directory per input scan.
- `$T1_TEMPLATE` is the path to the MNI 152 ICBM non-linear symmetric 2009c template ([download here](https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009)). The path should look like `mni_icbm152_nlin_sym_09c/mni_icbm152_t1_tal_nlin_sym_09c.nii`.
- `-m t1` specifies T1 modality for intensity normalization.
- `-r r` specifies rigid registration to the template (instead of the default affine).

### Dataset CSVs

After preprocessing, datasets are defined via CSV files. Absolute paths to both the preprocessed image (`normalized.nii.gz`) and the brain mask (`mask.nii.gz`) are required.

Pretraining uses longitudinal scans **1–2.5 years apart** from the same patient.

#### Self-Supervised Pretraining — single CSV (e.g. `pretrain.csv`)

Each row is one training example: a tuple of 2, 3, or 4 consecutive scans from the same patient. A patient with more available scans contributes multiple rows — one for each consecutive sub-tuple. For example, a patient with 5 timepoints contributes 4 pairs, 3 triplets, and 2 quads (9 rows total).

| Column | Required | Description |
| --- | --- | --- |
| `PTID` | yes | Patient identifier (string). The same PTID appears in multiple rows. |
| `label` | yes | Any value — the column must exist, but is unused during SSL pretraining. |
| `scan_path1`, `mask_path1` | yes | First timepoint. |
| `scan_path2`, `mask_path2` | yes | Second timepoint (minimum 2 scans required for any pretext task). |
| `scan_path3`, `mask_path3` | optional | Third timepoint (used only when present). |
| `scan_path4`, `mask_path4` | optional | Fourth timepoint (used only when present). |

The dataloader iterates over unique PTIDs (not rows) and on each access randomly picks one of that patient's rows, so each patient contributes one randomly selected tuple per epoch.

Each trainer filters the CSV to the rows it can use:
- **TOV** uses any row with ≥2 scans (variable-length sequences are zero-padded).
- **TOP / TOPC** train one head per tuple length T ∈ {2, 3, 4}. For each T, only rows with *exactly* T filled scans are used.

#### Supervised Fine-Tuning — three CSVs (`train.csv`, `val.csv`, `test.csv`)

| Column | Required | Description |
| --- | --- | --- |
| `PTID` | yes | Patient identifier. |
| `label` | yes | Classification target (integer for multi-class, 0/1 for binary). |
| `scan_path1 … scan_path{N}` | yes | Absolute paths to each timepoint's `normalized.nii.gz`. |
| `mask_path1 … mask_path{N}` | yes | Absolute paths to each timepoint's `mask.nii.gz`. |
| `time_between1 … time_between{N-1}` | conditional | Time gaps between consecutive scans. **Only required when `--num_images > 1` *and* `--time_cond` is set.** |

`N` matches the `--num_images` argument passed to the eval script (1, 2, 3, or 4). The same three CSVs are reused across pretext-task variants of the eval scripts.

## Running Self-Supervised Pretraining

Each pretext task has its own config file in [`master/configs/`](master/configs). Edit `csv_file` and `save_dir` in the relevant config before training.

Run the commands below from inside `master/`.

```bash
# TOV — Temporal Order Verification (uses configs/config_tov.yml)
torchrun --nproc_per_node=$NUM_GPUS train_tov.py

# TOP — Temporal Order Prediction (uses configs/config_top.yml)
torchrun --nproc_per_node=$NUM_GPUS train_top.py

# TOPC — Temporal Order Prediction + Contrastive (uses configs/config_topc.yml)
torchrun --nproc_per_node=$NUM_GPUS train_topc.py
```

For multi-node runs (e.g. 4 nodes × 4 GPUs):

```bash
torchrun --nproc_per_node=4 --nnodes=4 --node_rank=$SLURM_NODEID \
         --master_addr=$MASTER_ADDR --master_port=29601 \
         train_topc.py
```

SLURM templates are in [`master/slurm/`](master/slurm) — submit with `sbatch slurm/<name>.slurm` from `master/`. TOPC was trained on 12 GPUs (3 nodes × 4 GPUs); see [`master/slurm/train_topc.slurm`](master/slurm/train_topc.slurm) for the multi-node configuration.

Each trainer writes `latest.pth` every epoch and `checkpoint_epoch_{N}.pt` every 10 epochs into the configured `save_dir`. Training resumes automatically from `latest.pth` if present.

## Running Supervised Fine-Tuning / Evaluation

Pick the eval script matching the pretext task you pretrained with:

| Pretext | Eval script |
| --- | --- |
| TOV | [`downstream_eval_tov.py`](master/downstream_eval_tov.py) |
| TOP | [`downstream_eval_top.py`](master/downstream_eval_top.py) |
| TOPC | [`downstream_eval_topc.py`](master/downstream_eval_topc.py) |

Example invocation (binary classification, 2 input timepoints, time-conditioned, using a TOP-pretrained backbone, run from `master/`):

```bash
python downstream_eval_top.py \
    --task mci2ad \
    --train_csv ./data/mci2ad_train.csv \
    --val_csv   ./data/mci2ad_val.csv \
    --test_csv  ./data/mci2ad_test.csv \
    --ssl_checkpoint ./checkpoints/top/latest.pth \
    --out_dir ./downstream_runs/top_mci2ad \
    --num_images 2 \
    --num_classes 1 \
    --time_cond \
    --lr 0.001 \
    --epochs 300 \
    --batch_size 8 \
    --trial 0
```

Key arguments:

- `--task`: free-form tag used only for the output-directory name (e.g. `cn_mci_ad`, `mci2ad`, `cn2mci`).
- `--ssl_checkpoint`: absolute path to the SSL pretraining checkpoint produced by `train_tov.py`, `train_top.py`, or `train_topc.py` (typically `<save_dir>/latest.pth`).
- `--num_images`: number of timepoints per sample (1, 2, 3, or 4).
- `--num_classes`: `1` for binary (BCE), `>1` for multi-class (CE).
- `--time_cond`: requires `--num_images > 1`. When set, concatenates per-gap `time_between*` features into the classifier head; the corresponding CSV columns must be present.

The script writes per-epoch metrics (`train_auc`, `val_auc`, `test_auc`, …) to `metrics.csv` and saves both `latest_model.pth` (every epoch) and `best_model.pth` (selected by val AUC) into a trial-specific subdirectory of `--out_dir`. Re-running with the same `--out_dir` automatically resumes from `latest_model.pth` and ignores `--ssl_checkpoint`.

## Quick End-to-End Example

Want to verify the pipeline runs end-to-end before plugging in real data? The repo ships with a small synthetic-data generator at [`master/test_data/generate.py`](master/test_data/generate.py) that produces 8 fake patients × 4 scans each (~200 MB) plus the corresponding CSVs in the format the trainers expect.

From `master/`:

```bash
# 1. Generate synthetic volumes + CSVs
python test_data/generate.py

# 2. Pretrain (1 epoch each, ~10–30s per task on a single GPU)
python train_tov.py  --config test_data/test_config_tov.yml
python train_top.py  --config test_data/test_config_top.yml
python train_topc.py --config test_data/test_config_topc.yml

# 3. Downstream fine-tune (TOV checkpoint shown; same pattern for top/topc)
python downstream_eval_tov.py \
    --task smoke \
    --train_csv test_data/downstream_train.csv \
    --val_csv   test_data/downstream_val.csv \
    --test_csv  test_data/downstream_test.csv \
    --ssl_checkpoint test_data/checkpoints/tov/latest.pth \
    --out_dir test_data/downstream_runs/tov \
    --num_images 2 --num_classes 1 --time_cond \
    --lr 0.001 --epochs 1 --batch_size 4 --num_workers 0 --trial 0
```

The reported AUCs are meaningless (labels are random) — the point is to confirm every code path runs cleanly with your environment before committing to a real training run. [`generate.py`](master/test_data/generate.py) is also the most precise documentation of the expected CSV schema.

## Acknowledgements

This codebase builds upon and adapts components from the following open-source projects:

- **TurboPrep** — MRI preprocessing and normalization pipeline
  <https://github.com/LemuelPuglisi/turboprep>
- **SimCLR** — A Simple Framework for Contrastive Learning of Visual Representations (the `NT_Xent` and `GatherLayer` classes in [`master/nt_xent.py`](master/nt_xent.py) are vendored from this repo, MIT licensed)
  <https://github.com/Spijkervet/SimCLR>
- **MONAI** — Medical Open Network for AI
  <https://monai.io/>

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{kaczmarek2026sslad,
  author    = {Kaczmarek, E. and Szeto, J. and Nichyporuk, B. and Arbel, T.},
  title     = {{SSL-AD}: Spatiotemporal Self-supervised Learning for Generalizability and Adaptability Across {Alzheimer's} Prediction Tasks and Datasets},
  booktitle = {Learning with Longitudinal Medical Images and Data},
  editor    = {Hou, B. and Mathai, T. S.},
  series    = {Lecture Notes in Computer Science},
  volume    = {16184},
  publisher = {Springer},
  address   = {Cham},
  year      = {2026},
  doi       = {10.1007/978-3-032-16128-4_1},
  url       = {https://link.springer.com/chapter/10.1007/978-3-032-16128-4_1}
}
```
