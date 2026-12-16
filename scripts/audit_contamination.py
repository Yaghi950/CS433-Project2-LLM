import json
import os
import re
import unicodedata
from pathlib import Path
from collections import defaultdict

ROOT = Path(os.environ.get("NANOCHAT_BASE_DIR", str(Path.home() / "nanochat_persistent"))) / "data/sft"
LIMITS = {"smoltalk": 23000, "magicoder": 24082}
B2 = {"gsm8k", "mbpp", "tinygsm", "smoltalk", "magicoder"}

def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+|[^\w\s]", text))

def variants(text):
    yield text.strip()
    for marker in ["\nYour code should pass", "\nassert "]:
        if marker in text:
            yield text.split(marker, 1)[0].strip()
    prefix = (
        "Write a Python function `solution()` that "
        "computes and returns the numerical answer "
        "to this problem.\n"
    )
    if text.startswith(prefix):
        yield text[len(prefix):].strip()

exact = defaultdict(set)
normalized = defaultdict(set)
validation = {}

for path in sorted(Path("data/val").glob("*.jsonl")):
    for line in path.open():
        row = json.loads(line)
        pid = row["id"]
        validation[pid] = row
        for field in ("question", "prompt"):
            text = row.get(field)
            if isinstance(text, str):
                for v in variants(text):
                    if v:
                        exact[v].add(pid)
                        normalized[normalize(v)].add(pid)

assert len(validation) == 638
summary = {}
matches = []
selected_ids = set()

for path in sorted(ROOT.glob("*/train.jsonl")):
    source = path.parent.name
    counts = defaultdict(int)
    exact_ids = set()
    normalized_ids = set()
    b2_ids = set()

    for i, line in enumerate(path.open()):
        counts["rows"] += 1
        row = json.loads(line)
        selected = source in B2 and i < LIMITS.get(source, float("inf"))

        for msg in row["messages"]:
            if msg["role"] != "user":
                continue
            text = msg["content"]
            if not isinstance(text, str):
                counts["unsupported_prompts"] += 1
                continue
            counts["user_prompts"] += 1
            e, n = set(), set()

            for v in variants(text):
                e.update(exact.get(v, set()))
                n.update(normalized.get(normalize(v), set()))

            exact_ids.update(e)
            normalized_ids.update(n)

            if selected:
                b2_ids.update(e | n)

            for pid in sorted(e | n):
                matches.append({
                    "source": source,
                    "row_index": i,
                    "validation_id": pid,
                    "subset": validation[pid]["subset"],
                    "match": "exact" if pid in e else "normalized",
                    "in_B2_prefix": selected,
                })

    selected_ids.update(b2_ids)
    summary[source] = {
        **counts,
        "exact_problem_count": len(exact_ids),
        "normalized_problem_count": len(normalized_ids),
        "B2_prefix_matches": len(b2_ids),
        "matched_ids": sorted(exact_ids | normalized_ids),
    }
    print(source, summary[source], flush=True)

summary["B2_total_unique_matches"] = len(selected_ids)
summary["B2_matched_ids"] = sorted(selected_ids)

Path("results").mkdir(exist_ok=True)
Path("results/contamination_audit.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)
with Path("results/contamination_matches.jsonl").open("w") as f:
    for match in matches:
        f.write(json.dumps(match) + "\n")

print("Audit completed.", flush=True)
