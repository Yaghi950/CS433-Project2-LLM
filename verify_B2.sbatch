#!/bin/bash
#SBATCH --job-name=verify_B2
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=verify_B2_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="$HOME/nanochat_B2_packaging"

source .venv/bin/activate

echo "===== OFFICIAL B2 SUBMISSION VERIFICATION ====="
date
nvidia-smi

python -m scripts.evaluate \
    --submission submission_B2 \
    --output results/B2_submission_verification.json

echo "===== VERIFICATION COMPLETED ====="
date
