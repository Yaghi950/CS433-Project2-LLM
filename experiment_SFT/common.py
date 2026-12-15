import os
from pathlib import Path

CONDITIONS = {
    "F0": ("magicoder_f0", 1),
    "F1": ("magicoder_f1", 2),
    "F2": ("magicoder_f2", 2),
}
CONTEXT_LENGTH = 1024
GLOBAL_BATCH_SIZE = 512
DEFAULT_STEPS = 80

selected_magicoder = set()


def base_dir():
    path = os.environ.get("NANOCHAT_BASE_DIR")
    if not path:
        raise SystemExit("Set NANOCHAT_BASE_DIR to your experiment workspace.")
    return Path(path)


def checkpoint_tag(condition, steps):
    return f"d12_B_{condition.lower()}_s{steps}"


def magicoder_pair(document):
    question, answer = document["messages"]
    return question["content"], answer["content"]


def keep_magicoder(document, _record):
    return magicoder_pair(document) in selected_magicoder
