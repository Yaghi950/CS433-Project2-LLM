#!/bin/bash
#SBATCH --job-name=llm_baseline
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=baseline_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export NPROC=1
export WANDB_RUN=dummy
export PYTHONUNBUFFERED=1

source .venv/bin/activate

echo "Training started at $(date)"
hostname
nvidia-smi

bash runs/baseline_l40s.sh

echo "Training finished at $(date)"
