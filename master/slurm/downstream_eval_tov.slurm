#!/bin/bash
# SLURM template for TOV downstream fine-tuning on a single GPU.
# Adjust SBATCH directives, the venv path, and the data/checkpoint paths for your setup.

#SBATCH --job-name=ssl_ad_eval_tov
#SBATCH --cpus-per-task=6
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/eval_tov_%j.out
#SBATCH --error=logs/eval_tov_%j.err

source /path/to/your/venv/bin/activate    # ← replace

python downstream_eval_tov.py \
    --task mci2ad \
    --train_csv ./data/mci2ad_train.csv \
    --val_csv   ./data/mci2ad_val.csv \
    --test_csv  ./data/mci2ad_test.csv \
    --ssl_checkpoint ./checkpoints/tov/latest.pth \
    --out_dir ./downstream_runs/tov_mci2ad \
    --num_images 2 \
    --num_classes 1 \
    --time_cond \
    --lr 0.001 \
    --epochs 300 \
    --batch_size 8 \
    --trial 0
