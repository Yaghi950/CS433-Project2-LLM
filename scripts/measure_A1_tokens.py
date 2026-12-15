import json
import os
from pathlib import Path

from nanochat.tokenizer import get_tokenizer
from tasks.registry import build_task

base = Path(os.environ["NANOCHAT_BASE_DIR"])
tokenizer = get_tokenizer()
capacity = 1025

# Verify the original baseline data fingerprints.
meta_path = (
    base / "chatsft_checkpoints"
    / "d12_baseline" / "meta_000085.json"
)

meta = json.loads(meta_path.read_text())

expected = meta["compute_ledger"]["stages"][-1]["data"]["sft"]

for name, fingerprint in expected.items():
    path = base / "data" / "sft" / name / "manifest.json"
    actual = json.loads(path.read_text())["fingerprint"]
    assert actual == fingerprint, f"Fingerprint mismatch: {name}"
    print(f"Fingerprint verified: {name}", flush=True)

# Measure conversations exactly as rendered for SFT.
lengths = {}
supervised = {}

for name in ["gsm8k", "mbpp", "tinygsm", "smoltalk", "magicoder"]:
    train, _ = build_task(name)

    counts = []
    targets = []

    for i in range(len(train)):
        ids, mask = tokenizer.render_conversation(
            train[i], max_tokens=capacity
        )
        counts.append(len(ids))
        targets.append(sum(mask[1:]))

    lengths[name] = counts
    supervised[name] = targets

    print(
        f"{name}: rows={len(counts)}, "
        f"tokens={sum(counts):,}, "
        f"mean={sum(counts)/len(counts):.2f}",
        flush=True
    )

# Retain the first half of SmolTalk.
smol = lengths["smoltalk"]
half = len(smol) // 2
removed = sum(smol[half:])

# Find the Magicoder prefix closest to the removed token count.
magic = lengths["magicoder"]

cumulative = 0
best_n = 0
best_error = removed
best_tokens = 0

for n, count in enumerate(magic, start=1):
    cumulative += count
    error = abs(cumulative - removed)

    if error < best_error:
        best_error = error
        best_n = n
        best_tokens = cumulative

# Small offset avoids rounding down by one example.
fraction = min(1.0, (best_n + 0.25) / len(magic))
fraction_text = f"{fraction:.12f}"

assert int(float(fraction_text) * len(magic)) == best_n

fixed = (
    4 * sum(lengths["gsm8k"])
    + 8 * sum(lengths["mbpp"])
    + sum(lengths["tinygsm"])
)

a0_tokens = fixed + sum(smol)
a1_tokens = fixed + sum(smol[:half]) + best_tokens

mixture = (
    "gsm8k:4,mbpp:8,tinygsm:1,"
    f"smoltalk:0.5,magicoder:{fraction_text}"
)

result = {
    "smoltalk_removed_examples": len(smol) - half,
    "smoltalk_removed_tokens": removed,
    "magicoder_selected_examples": best_n,
    "magicoder_selected_tokens": best_tokens,
    "magicoder_fraction": fraction_text,
    "replacement_error_percent": 100 * best_error / removed,
    "a0_content_tokens": a0_tokens,
    "a1_content_tokens": a1_tokens,
    "smoltalk_removed_supervised_tokens":
        sum(supervised["smoltalk"][half:]),
    "magicoder_selected_supervised_tokens":
        sum(supervised["magicoder"][:best_n]),
    "mixture": mixture
}

Path("results").mkdir(exist_ok=True)

Path("results/A1_token_matching.json").write_text(
    json.dumps(result, indent=2) + "\n"
)

print("\nFINAL RESULTS")
print(json.dumps(result, indent=2))
