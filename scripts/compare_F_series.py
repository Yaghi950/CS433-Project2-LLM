import json
import math
from pathlib import Path

models = {}
for i in range(3):
    p = Path(f"results/d12_B_f{i}_s80_outputs.jsonl")
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    models[f"F{i}"] = {r["id"]: r for r in rows}
    assert len(rows) == len(models[f"F{i}"]) == 638

assert models["F0"].keys() == models["F1"].keys()
assert models["F1"].keys() == models["F2"].keys()

results = {}
changes = []

for a, b in [("F0", "F1"), ("F1", "F2"), ("F0", "F2")]:
    name = f"{a}_vs_{b}"
    results[name] = {}
    subsets = ["all"] + sorted({
        r["subset"] for r in models[a].values()
    })

    for subset in subsets:
        pairs = [
            (r, models[b][k])
            for k, r in models[a].items()
            if subset == "all" or r["subset"] == subset
        ]

        improved = sum(not x["correct"] and y["correct"] for x,y in pairs)
        regressed = sum(x["correct"] and not y["correct"] for x,y in pairs)
        both_correct = sum(x["correct"] and y["correct"] for x,y in pairs)
        both_wrong = len(pairs) - improved - regressed - both_correct

        n = improved + regressed
        p = min(1.0, 2 * sum(
            math.comb(n, k) for k in range(min(improved, regressed)+1)
        ) / 2**n) if n else 1.0

        results[name][subset] = dict(
            n=len(pairs),
            improved=improved,
            regressed=regressed,
            both_correct=both_correct,
            both_wrong=both_wrong,
            net_gain=improved-regressed,
            mcnemar_p=p
        )

        if subset == "all":
            for x,y in pairs:
                if x["correct"] != y["correct"]:
                    changes.append(dict(
                        comparison=name,
                        before=x,
                        after=y
                    ))

Path("results/F_series_comparison.json").write_text(
    json.dumps(results, indent=2) + "\n"
)
Path("results/F_series_changed_problems.jsonl").write_text(
    "".join(json.dumps(r)+"\n" for r in changes)
)

for name, subsets in results.items():
    print(f"\n===== {name} =====")
    for subset, r in subsets.items():
        print(subset, "|", r)
