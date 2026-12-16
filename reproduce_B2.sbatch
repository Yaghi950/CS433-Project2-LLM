#!/bin/bash
#SBATCH --job-name=repro_B2
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=repro_B2_%j.log

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1

REPO="$HOME/CS433-project-build-your-own-llm"
WORK="${TMPDIR:?TMPDIR unavailable}/reproduction_B2"

mkdir -p "$WORK"
df -h "$WORK"

git clone --local --no-hardlinks "$REPO" "$WORK/repo"
cd "$WORK/repo"

cp -a "$REPO/.venv" .venv

export NANOCHAT_BASE_DIR="$WORK/nanochat"
export NPROC=1
export UV_CACHE_DIR="$WORK/uv_cache"

mkdir -p "$NANOCHAT_BASE_DIR"

echo "Reproduction started at $(date)"
git rev-parse HEAD

bash runs/experiment.sh

mkdir -p "$REPO/results/reproduction_B2"
cp results/d12_B2.json "$REPO/results/reproduction_B2/"
cp submission/submission.json "$REPO/results/reproduction_B2/"

echo "Reproduction completed at $(date)"
