#!/bin/bash
#SBATCH --job-name=measure_A1
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=measure_A1_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export NANOCHAT_BASE_DIR="$HOME/nanochat_persistent"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

source .venv/bin/activate

python -m scripts.measure_A1_tokens
