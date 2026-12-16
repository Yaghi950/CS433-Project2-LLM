#!/bin/bash
#SBATCH --job-name=prepare_F
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=prepare_F_%j.log

set -euo pipefail

cd "$HOME/CS433-project-build-your-own-llm"

export PATH="$HOME/.local/bin:$PATH"
export NANOCHAT_BASE_DIR="$HOME/nanochat_persistent"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

source .venv/bin/activate

echo "Preparation started at $(date)"

python -m experiment_SFT.prepare_sft

echo "===== VERIFY PREPARED DATASETS ====="

python - <<'PY'
import json
from pathlib import Path
from experiment_SFT.prepare_sft import has_python_function
from nanochat.tokenizer import get_tokenizer
from experiment_SFT import common

root = common.base_dir() / "data" / "sft"
tokenizer = get_tokenizer()

def read_rows(source):
    return [json.loads(line) for line in
            (root / source / "train.jsonl").open()]

original = {common.magicoder_pair(r) for r in read_rows("magicoder")}
selected = {}
stats = {}

for condition, (source, repeats) in common.CONDITIONS.items():
    rows = read_rows(source)
    manifest = json.loads((root / source / "manifest.json").read_text())
    pairs = {common.magicoder_pair(r) for r in rows}

    assert len(rows) == 24000 // repeats
    assert len(pairs) == len(rows)
    assert pairs <= original, f"{condition}: examples outside original training pool"

    selected[condition] = pairs

    total = 0
    supervised = 0

    for row in rows:
        ids, mask = tokenizer.render_conversation(row, max_tokens=1025)
        total += len(ids)
        supervised += sum(mask[1:])

    valid = sum(has_python_function(p[1]) for p in pairs)

    stats[condition] = {
        "unique_examples": len(rows),
        "repetitions": repeats,
        "planned_examples": len(rows) * repeats,
        "planned_content_tokens": total * repeats,
        "planned_supervised_tokens": supervised * repeats,
        "parseable_function_examples": valid,
        "parseable_function_fraction": valid / len(rows),
        "fingerprint": manifest["fingerprint"],
        "contaminated_removed": manifest["counts"]["contaminated"]
    }

assert selected["F1"] <= selected["F0"]
assert stats["F2"]["parseable_function_fraction"] == 1.0

for condition in stats:
    for metric in ["planned_content_tokens", "planned_supervised_tokens"]:
        stats[condition][metric + "_delta_vs_F1_percent"] = (
            100 * (stats[condition][metric] / stats["F1"][metric] - 1)
        )

Path("results").mkdir(exist_ok=True)
Path("results/F_data_statistics.json").write_text(
    json.dumps(stats, indent=2) + "\n"
)

print(json.dumps(stats, indent=2))
print("All dataset verification checks passed.")
PY

echo "Preparation completed at $(date)"
