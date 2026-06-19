#!/bin/bash
# SLURM template for TOP pretraining on a single node with 4 GPUs.
# Adjust SBATCH directives, the venv path, and module loads for your cluster.

#SBATCH --job-name=ssl_ad_top
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-gpu=78G
#SBATCH --gpus-per-node=4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/top_%j.out
#SBATCH --error=logs/top_%j.err

source /path/to/your/venv/bin/activate    # ← replace

torchrun --nproc_per_node=4 --master_port=29600 train_top.py
