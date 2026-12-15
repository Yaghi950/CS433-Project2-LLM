#!/bin/bash
#SBATCH --job-name=llm_local
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=baseline_local_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export NPROC=1
export WANDB_RUN=dummy
export PYTHONUNBUFFERED=1

: "${TMPDIR:?TMPDIR is not set}"

export NANOCHAT_BASE_DIR="$TMPDIR/nanochat"
PERSIST="$HOME/nanochat_persistent"

mkdir -p "$NANOCHAT_BASE_DIR"
mkdir -p "$PERSIST"/{base_checkpoints,chatsft_checkpoints,tokenizer}

echo "Training started at $(date)"
hostname
nvidia-smi

echo "Local storage:"
df -h "$TMPDIR"

echo "Testing local storage..."
dd if=/dev/zero of="$NANOCHAT_BASE_DIR/write_test" \
    bs=1M count=1024 conv=fsync
rm "$NANOCHAT_BASE_DIR/write_test"

echo "Copying existing FineWeb downloads..."
mkdir -p "$NANOCHAT_BASE_DIR/raw"

rsync -ah --info=progress2 \
    "/scratch/$USER/nanochat/raw/" \
    "$NANOCHAT_BASE_DIR/raw/"

echo "Configuring persistent checkpoints..."

ln -s "$PERSIST/base_checkpoints" \
    "$NANOCHAT_BASE_DIR/base_checkpoints"

ln -s "$PERSIST/chatsft_checkpoints" \
    "$NANOCHAT_BASE_DIR/chatsft_checkpoints"

ln -s "$PERSIST/tokenizer" \
    "$NANOCHAT_BASE_DIR/tokenizer"

echo "Storage configuration:"
ls -lh "$NANOCHAT_BASE_DIR"

source .venv/bin/activate

bash runs/baseline_local.sh

echo "Training finished at $(date)"
