#!/bin/bash
#SBATCH --job-name=B2
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=10:00:00
#SBATCH --output=B2_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

source .venv/bin/activate

: "${TMPDIR:?TMPDIR is not set}"

PERSIST="$HOME/nanochat_persistent"
export NANOCHAT_BASE_DIR="$TMPDIR/nanochat"

mkdir -p "$NANOCHAT_BASE_DIR"/{raw,data}
mkdir -p results
mkdir -p "$PERSIST/manifests/B2"

echo "B2 started at $(date)"
hostname
nvidia-smi
df -h "$TMPDIR"

# Reuse downloaded FineWeb data
rsync -ah --info=progress2 \
    "/scratch/$USER/nanochat/raw/" \
    "$NANOCHAT_BASE_DIR/raw/"

# Persist checkpoints and reuse tokenizer
ln -s "$PERSIST/base_checkpoints" \
    "$NANOCHAT_BASE_DIR/base_checkpoints"

ln -s "$PERSIST/chatsft_checkpoints" \
    "$NANOCHAT_BASE_DIR/chatsft_checkpoints"

ln -s "$PERSIST/tokenizer" \
    "$NANOCHAT_BASE_DIR/tokenizer"

# Reuse exactly the same prepared SFT datasets
ln -s "$PERSIST/data/sft" \
    "$NANOCHAT_BASE_DIR/data/sft"

echo "Preparing pretraining datasets at $(date)"

python -m scripts.prepare_data \
    --config configs/data/B.json \
    --only fineweb,codeparrot \
    --num-workers 8

# Verify and preserve dataset manifests
python - <<'PYVERIFY'
import json
import os
import shutil
from pathlib import Path
from nanochat.datapipe import fingerprints

persist = Path.home() / "nanochat_persistent"
local = Path(os.environ["NANOCHAT_BASE_DIR"])

base_meta = json.loads(
    (persist / "base_checkpoints/d12_baseline/meta_002520.json")
    .read_text()
)

a1_meta = json.loads(
    (persist / "chatsft_checkpoints/d12_A1/meta_000080.json")
    .read_text()
)

expected_fineweb = (
    base_meta["compute_ledger"]["stages"][0]
    ["data"]["pretrain"]["fineweb"]
)

actual_pretrain = fingerprints(
    ["fineweb", "codeparrot"], "pretrain"
)

b_meta = json.loads(
    (persist / "base_checkpoints/d12_B_base/meta_002520.json")
    .read_text()
)
expected_pretrain = (
    b_meta["compute_ledger"]["stages"][0]["data"]["pretrain"]
)
assert actual_pretrain == expected_pretrain, (
    "B2 pretraining fingerprints differ from B1"
)

assert actual_pretrain["fineweb"] == expected_fineweb, (
    "FineWeb fingerprint mismatch"
)

expected_sft = (
    a1_meta["compute_ledger"]["stages"][-1]["data"]["sft"]
)

actual_sft = fingerprints(list(expected_sft), "sft")

assert actual_sft == expected_sft, (
    "SFT fingerprint mismatch"
)

print("Pretraining fingerprints:", actual_pretrain)
print("All SFT fingerprints verified.")

for path in (local / "data").rglob("manifest.json"):
    relative = path.relative_to(local / "data")
    target = persist / "manifests/B2" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)

for name in expected_sft:
    source = persist / "data/sft" / name / "manifest.json"
    target = persist / "manifests/B2/sft" / name / "manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

print("Dataset manifests preserved.")
PYVERIFY

echo "Starting B2 pretraining at $(date)"

python -m scripts.base_train \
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
    --model-tag=d12_B2_base \
    --run=dummy

echo "B2 pretraining completed at $(date)"

MIX_B0="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"

MIX_B1=$(python -c 'import json; print(json.load(open("results/A1_token_matching.json"))["mixture"])')

run_experiment() {
    local TAG="$1"
    local MIX="$2"

    echo "Starting $TAG at $(date)"
    echo "Mixture: $MIX"

    python -m scripts.chat_sft \
        --source=base \
        --model-tag=d12_B2_base \
        --model-step=7000 \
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

    python -m scripts.evaluate \
        --model "sft:$TAG" \
        --output "results/${TAG}.json" \
        --save-outputs "results/${TAG}_outputs.jsonl"

    echo "Finished $TAG at $(date)"
}


run_experiment d12_B2 "$MIX_B1"

echo "B2 experiment completed at $(date)"
