#!/bin/bash
#SBATCH --job-name=check_flops
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=check_flops_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

source .venv/bin/activate

mkdir -p results

echo "===== STANDARD FLOP CHECK ====="

python -m scripts.check_flops \
    --depth 4 \
    --max-seq-len 256 \
    2>&1 | tee results/flops_check_standard.txt

echo "===== B2 ARCHITECTURE FLOP CHECK ====="

python -m scripts.check_flops \
    --depth 12 \
    --aspect-ratio 64 \
    --head-dim 128 \
    --max-seq-len 1024 \
    --window-pattern L \
    --vocab-size 32768 \
    2>&1 | tee results/flops_check_B2.txt

echo "===== ALL FLOP CHECKS PASSED ====="
