#!/bin/bash
#SBATCH --job-name=A0_A1
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=A0_A1_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export NANOCHAT_BASE_DIR="$HOME/nanochat_persistent"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

source .venv/bin/activate

mkdir -p results

echo "Experiments started at $(date)"
hostname
nvidia-smi

MIX_A0="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"

MIX_A1=$(python -c 'import json; print(json.load(open("results/A1_token_matching.json"))["mixture"])')

echo "A0 mixture: $MIX_A0"
echo "A1 mixture: $MIX_A1"

run_experiment() {
    local TAG="$1"
    local MIX="$2"

    echo "========================================"
    echo "Starting $TAG at $(date)"
    echo "========================================"

    python -m scripts.chat_sft \
        --source=base \
        --model-tag=d12_baseline \
        --model-step=2520 \
        --output-tag="$TAG" \
        --load-optimizer=1 \
        --mixture="$MIX" \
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
        --run=dummy

    echo "Evaluating $TAG at $(date)"

    python -m scripts.evaluate \
        --model "sft:$TAG" \
        --output "results/${TAG}.json" \
        --save-outputs "results/${TAG}_outputs.jsonl"

    echo "Finished $TAG at $(date)"
}

run_experiment d12_A0_matched "$MIX_A0"
run_experiment d12_A1 "$MIX_A1"

echo "All experiments completed at $(date)"
