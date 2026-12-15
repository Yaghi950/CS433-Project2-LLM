import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from experiment_SFT import common


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate all SFT conditions. Use network isolation for code evaluation."
    )
    parser.add_argument("--steps", type=int, default=common.DEFAULT_STEPS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--families", choices=("math", "math,code"), default="math,code")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    output = args.output or common.base_dir() / "metrics.json"
    env = dict(os.environ, TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    metrics = {}
    with TemporaryDirectory() as directory:
        temporary_output = Path(directory) / "evaluation.json"
        for condition in common.CONDITIONS:
            tag = common.checkpoint_tag(condition, args.steps)
            subprocess.run(
                [
                    sys.executable, "-m", "scripts.evaluate",
                    f"--model=sft:{tag}:{args.steps}",
                    f"--families={args.families}", f"--batch-size={args.batch_size}",
                    f"--output={temporary_output}",
                ],
                env=env,
                check=True,
            )
            result = json.loads(temporary_output.read_text(encoding="utf-8"))
            summary = result["summary"]
            metrics[condition] = {
                "subsets": summary["subsets"],
                "families": summary["families"],
                "final_score": summary["final_score"],
                "sft_flops": result["budget"]["sft_flops"],
            }

    baseline = metrics["F1"]
    for scores in metrics.values():
        scores["delta_vs_f1_pp"] = {
            family: 100 * (score - baseline["families"][family])
            for family, score in scores["families"].items()
        }
        scores["delta_vs_f1_pp"]["final_score"] = 100 * (
            scores["final_score"] - baseline["final_score"]
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
