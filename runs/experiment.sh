#!/bin/bash
# Team 3 — CS-433 Project 2
# B2: Python-oriented training at a fixed compute budget.
# Run from the repository root on one GPU.
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat_B2_reproduction}"

NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="d12_B2_base"
SFT_TAG="d12_B2"

mkdir -p "$NANOCHAT_BASE_DIR" results

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then
    LAUNCH=(torchrun --standalone --nproc_per_node="$NPROC" -m)
else
    LAUNCH=(python -m)
fi

echo "===== PREPARE DATA ====="

python -m scripts.prepare_data \
    --config configs/data/B.json \
    --num-workers 8

echo "===== TRAIN FIXED TOKENIZER ====="

python -m scripts.tok_train

echo "===== PRETRAIN FROM SCRATCH ====="

"${LAUNCH[@]}" scripts.base_train \
    --depth=12 \
    --aspect-ratio=64 \
    --head-dim=128 \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture=configs/mixtures/B.json \
    --num-iterations=7000 \
    --batch-size=512 \
    --device-batch-size=16 \
    --save-every=3500 \
    --model-tag="$TAG" \
    --run="$WANDB_RUN"

echo "===== SUPERVISED FINE-TUNING ====="

"${LAUNCH[@]}" scripts.chat_sft \
    --source=base \
    --model-tag="$TAG" \
    --model-step=7000 \
    --output-tag="$SFT_TAG" \
    --load-optimizer=1 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.5,magicoder:0.637366345543" \
    --max-seq-len=1024 \
    --batch-size=512 \
    --device-batch-size=16 \
    --num-iterations=80 \
    --init-lr-frac=0.8 \
    --warmup-ratio=0.0 \
    --warmdown-ratio=0.5 \
    --final-lr-frac=0.0 \
    --val-every=0 \
    --save-every=-1 \
    --run="$WANDB_RUN"

echo "===== OFFICIAL EVALUATION ====="

"${LAUNCH[@]}" scripts.evaluate \
    --model "sft:$SFT_TAG:80" \
    --output "results/${SFT_TAG}.json" \
    --save-outputs "results/${SFT_TAG}_outputs.jsonl"

echo "===== PACKAGE SUBMISSION ====="

python -m scripts.make_submission \
    --model "sft:$SFT_TAG:80" \
    --runner runs/experiment.sh \
    --data-card configs/data_card_B2.json \
    --out submission

echo "===== REPRODUCTION COMPLETED ====="
