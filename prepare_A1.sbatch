#!/bin/bash
#SBATCH --job-name=prepare_A1
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=prepare_A1_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export NANOCHAT_BASE_DIR="$HOME/nanochat_persistent"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

source .venv/bin/activate

echo "Data preparation started at $(date)"
hostname

python -m scripts.prepare_data \
    --config configs/data/A1.json \
    --only gsm8k,mbpp,tinygsm,smoltalk,magicoder \
    --num-workers 8

echo "Data preparation completed at $(date)"

du -sh "$NANOCHAT_BASE_DIR/data/sft"
