import ast
import json
from pathlib import Path

results = {}

for i in range(3):
    path = Path(f"results/d12_B_f{i}_s80_outputs.jsonl")
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows = [r for r in rows if r["subset"] == "mbpp_easy"]
    assert len(rows) == 91

    valid = functions = missing = correct = 0

    for r in rows:
        correct += int(r["correct"])
        code = r["extracted"]

        if not isinstance(code, str) or not code.strip():
            missing += 1
            continue

        try:
            tree = ast.parse(code)
            compile(tree, "<generated>", "exec")
            valid += 1
            functions += int(any(
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                for n in tree.body
            ))
        except (SyntaxError, ValueError, TypeError):
            pass

    results[f"F{i}"] = dict(
        n=len(rows),
        valid_python=valid,
        invalid_or_missing=len(rows)-valid,
        missing_code=missing,
        top_level_function=functions,
        correct=correct,
        valid_but_incorrect=valid-correct,
        valid_pct=100*valid/len(rows)
    )

Path("results/F_series_syntax_analysis.json").write_text(
    json.dumps(results, indent=2) + "\n"
)

print(json.dumps(results, indent=2))
