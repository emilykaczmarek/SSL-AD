#!/bin/bash
# SLURM template for TOPC pretraining on multiple nodes (3 × 4 GPUs = 12 GPUs total).
# Adjust SBATCH directives, the venv path, and module loads for your cluster.

#SBATCH --job-name=ssl_ad_topc
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-gpu=78G
#SBATCH --gpus-per-node=4
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/topc_%j.out
#SBATCH --error=logs/topc_%j.err

source /path/to/your/venv/bin/activate    # ← replace

MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
MASTER_PORT=29601

srun --ntasks-per-node=1 --nodes=3 bash -c "
torchrun \
  --nproc_per_node=4 \
  --nnodes=3 \
  --node_rank=\$SLURM_NODEID \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  train_topc.py
"
