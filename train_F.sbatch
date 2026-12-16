#!/bin/bash
#SBATCH --job-name=F_series
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=F_series_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export NANOCHAT_BASE_DIR="$HOME/nanochat_persistent"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

source .venv/bin/activate

mkdir -p results

echo "===== F-SERIES STARTED ====="
date
hostname
nvidia-smi

echo "===== VERIFY DATA AND PARENT CHECKPOINT ====="

python - <<'PY'
import json
from pathlib import Path
from experiment_SFT import common

root = common.base_dir()
stats = json.loads(Path("results/F_data_statistics.json").read_text())

parent = root / "base_checkpoints/d12_B_base"
assert (parent / "model_002520.pt").exists()
assert (parent / "optim_002520_rank0.pt").exists()

for condition, (source, repeats) in common.CONDITIONS.items():
    manifest = json.loads(
        (root / "data/sft" / source / "manifest.json").read_text()
    )
    assert manifest["fingerprint"] == stats[condition]["fingerprint"]
    assert manifest["counts"]["train"] * repeats == 24000
    assert not (
        root / "chatsft_checkpoints" /
        common.checkpoint_tag(condition, 80)
    ).exists()

print("Preflight checks passed.")
PY

echo "===== TRAIN F0, F1 AND F2 ====="

python -m experiment_SFT.run_sft \
    --steps 80 \
    --device-batch-size 16

echo "===== OFFICIAL EVALUATIONS ====="

for condition in f0 f1 f2; do
    TAG="d12_B_${condition}_s80"

    python -m scripts.evaluate \
        --model "sft:${TAG}:80" \
        --output "results/${TAG}.json" \
        --save-outputs "results/${TAG}_outputs.jsonl"

    TAG="$TAG" python - <<'PY'
import json
import os
from pathlib import Path

tag = os.environ["TAG"]
result = Path(f"results/{tag}.json")
outputs = Path(f"results/{tag}_outputs.jsonl")
checkpoint = (
    Path(os.environ["NANOCHAT_BASE_DIR"]) /
    "chatsft_checkpoints" / tag
)

assert result.exists()
json.loads(result.read_text())
assert sum(1 for _ in outputs.open()) == 638
assert (checkpoint / "model_000080.pt").exists()
assert (checkpoint / "meta_000080.json").exists()

meta = json.loads(
    (checkpoint / "meta_000080.json").read_text()
)
assert meta["step"] == 80

print(f"{tag}: evaluation and checkpoint verified.")

for path in checkpoint.glob("optim_000080_rank*.pt"):
    print(f"Removing unneeded optimizer: {path}")
    path.unlink()
PY

done

echo "===== FINAL STORAGE ====="
du -sh "$HOME"

echo "===== F-SERIES COMPLETED ====="
date
