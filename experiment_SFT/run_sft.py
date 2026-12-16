import argparse
import json
import os
import subprocess
import sys

from experiment_SFT import common

BASE_MIXTURE = "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.5"


def main():
    parser = argparse.ArgumentParser(description="Train F0, F1 and F2 at the same SFT budget.")
    parser.add_argument("--steps", type=int, default=common.DEFAULT_STEPS)
    parser.add_argument("--device-batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    checkpoints = common.base_dir() / "chatsft_checkpoints"
    env = dict(os.environ, TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    costs = {}
    completed_steps = {}
    for condition, (source, repeats) in common.CONDITIONS.items():
        tag = common.checkpoint_tag(condition, args.steps)
        output_dir = checkpoints / tag
        if output_dir.exists():
            raise SystemExit(f"Checkpoint directory already exists: {output_dir}")
        subprocess.run(
            [
                sys.executable, "-m", "scripts.chat_sft",
                "--source=base", "--model-tag=d12_B_base", "--model-step=2520",
                f"--output-tag={tag}", "--load-optimizer=0",
                f"--mixture={BASE_MIXTURE},{source}:{repeats}",
                f"--batch-size={common.GLOBAL_BATCH_SIZE}",
                f"--max-seq-len={common.CONTEXT_LENGTH}",
                f"--device-batch-size={args.device_batch_size}",
                f"--num-iterations={args.steps}",
                "--init-lr-frac=0.8", "--warmup-ratio=0.0",
                "--warmdown-ratio=0.5", "--final-lr-frac=0.0",
                "--val-every=-1", "--save-every=-1", "--run=dummy",
            ],
            env=env,
            check=True,
        )
        meta_path = next(output_dir.glob("meta_*.json"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        completed_steps[condition] = meta["step"]
        costs[condition] = meta["compute_ledger"]["stages"][-1]["flops"]

    if set(completed_steps.values()) != {args.steps} or len(set(costs.values())) != 1:
        raise SystemExit(f"Training budgets do not match: steps={completed_steps}, FLOPs={costs}")
    print(f"All conditions completed {args.steps} steps at {costs['F1']:.6e} SFT FLOPs.")


if __name__ == "__main__":
    main()
