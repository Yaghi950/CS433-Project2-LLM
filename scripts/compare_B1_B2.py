import json
from pathlib import Path
from collections import defaultdict
from math import comb

def load(path):
    rows = [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]
    result = {row["id"]: row for row in rows}
    assert len(result) == len(rows), "Duplicate IDs"
    return result

b1 = load("results/d12_B1_outputs.jsonl")
b2 = load("results/d12_B2_outputs.jsonl")

assert set(b1) == set(b2), "Problem IDs differ"
assert len(b1) == 638

stats = defaultdict(lambda: {
    "n": 0,
    "both_correct": 0,
    "both_wrong": 0,
    "improved": 0,
    "regressed": 0,
    "b1_tokens": 0,
    "b2_tokens": 0
})

changes = []

for pid in sorted(b1):
    x, y = b1[pid], b2[pid]

    assert x["subset"] == y["subset"]
    assert x["family"] == y["family"]

    subset = f'{x["family"]}/{x["subset"]}'
    s = stats[subset]

    s["n"] += 1
    s["b1_tokens"] += x["tokens"]
    s["b2_tokens"] += y["tokens"]

    if x["correct"] and y["correct"]:
        s["both_correct"] += 1
    elif not x["correct"] and not y["correct"]:
        s["both_wrong"] += 1
    elif y["correct"]:
        s["improved"] += 1
    else:
        s["regressed"] += 1

    if x["correct"] != y["correct"]:
        changes.append({
            "id": pid,
            "subset": subset,
            "change": (
                "improved" if y["correct"]
                else "regressed"
            ),
            "b1": x,
            "b2": y
        })

stats["TOTAL"] = {
    key: sum(s[key] for s in stats.values())
    for key in next(iter(stats.values()))
}

for subset, s in sorted(stats.items()):
    n = s["n"]
    improved = s["improved"]
    regressed = s["regressed"]
    discordant = improved + regressed

    p = (
        min(1.0, 2 * sum(
            comb(discordant, k)
            for k in range(min(improved, regressed) + 1)
        ) / 2**discordant)
        if discordant else 1.0
    )

    s["b1_correct"] = s["both_correct"] + regressed
    s["b2_correct"] = s["both_correct"] + improved
    s["net_change"] = improved - regressed
    s["mcnemar_exact_p"] = p
    s["b1_mean_tokens"] = s["b1_tokens"] / n
    s["b2_mean_tokens"] = s["b2_tokens"] / n

    print(f"\n{subset}")
    print(f"  Problems:       {n}")
    print(f"  B1 correct:     {s['b1_correct']}")
    print(f"  B2 correct:     {s['b2_correct']}")
    print(f"  Both correct:   {s['both_correct']}")
    print(f"  Both wrong:     {s['both_wrong']}")
    print(f"  Improved:       {improved}")
    print(f"  Regressed:      {regressed}")
    print(f"  Net change:     {s['net_change']:+d}")
    print(f"  McNemar p:      {p:.6f}")
    print(f"  B1 mean tokens: {s['b1_mean_tokens']:.2f}")
    print(f"  B2 mean tokens: {s['b2_mean_tokens']:.2f}")

Path("results/B1_B2_comparison.json").write_text(
    json.dumps(dict(stats), indent=2) + "\n"
)

Path("results/B1_B2_changed_problems.jsonl").write_text(
    "".join(json.dumps(row) + "\n" for row in changes)
)

print("\nComparison files saved.")
