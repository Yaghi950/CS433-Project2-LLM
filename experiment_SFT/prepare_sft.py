import ast
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import re
from textwrap import dedent

from experiment_SFT import common

SAMPLE_SIZE = 12_000
SEED = 1337
LENGTH_BIN = 128
CODE_BLOCK = re.compile(
    r"^[ \t]*```([^\n]*)\n(.*?)^[ \t]*```[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)


def train_rows(sft_dir, source):
    with (sft_dir / source / "train.jsonl").open(encoding="utf-8") as rows:
        for line in rows:
            yield json.loads(line)


def has_python_function(answer):
    blocks = CODE_BLOCK.findall(answer)
    snippets = [code for lang, code in blocks if lang.strip().lower() in ("", "py", "python")]
    if not blocks:
        snippets = [answer]
    for code in snippets:
        try:
            tree = ast.parse(dedent(code).strip())
        except (SyntaxError, ValueError, RecursionError):
            continue
        if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in tree.body):
            return True
    return False


def measure_tokens(rows, tokenizer):
    capacity = common.CONTEXT_LENGTH + 1
    measurements = {}
    for row in rows:
        ids, mask = tokenizer.render_conversation(row, max_tokens=capacity + 1)
        measurements[common.magicoder_pair(row)] = (
            min(len(ids), capacity),
            sum(mask[1:capacity]),
            len(ids) > capacity,
        )
    return measurements


def sample_by_length(pool, reference, measurements, count):
    if len(pool) < count:
        raise SystemExit(f"Need {count:,} candidates for sampling; found {len(pool):,}.")

    groups = defaultdict(list)
    for pair in pool:
        groups[measurements[pair][0] // LENGTH_BIN].append(pair)
    rng = random.Random(SEED)
    for group in groups.values():
        rng.shuffle(group)

    target_bins = Counter(measurements[pair][0] // LENGTH_BIN for pair in reference)
    chosen, missing = [], []
    processed = allocated = 0
    for length_bin, size in sorted(target_bins.items()):
        processed += size
        quota = processed * count // len(reference) - allocated
        allocated += quota
        group = groups[length_bin]
        take = min(quota, len(group))
        chosen.extend(group.pop() for _ in range(take))
        missing.extend([length_bin] * (quota - take))

    # Fill sparse bins from the closest bins after all exact matches.
    available = {length_bin for length_bin, group in groups.items() if group}
    for length_bin in missing:
        nearest = min(available, key=lambda other: (abs(other - length_bin), other))
        chosen.append(groups[nearest].pop())
        if not groups[nearest]:
            available.remove(nearest)
    return chosen


def build_selected_source(build_config, source, pairs, magicoder):
    common.selected_magicoder = set(pairs)
    spec = {
        **magicoder,
        "filter": "experiment_SFT.common:keep_magicoder",
        "max_docs": SAMPLE_SIZE,
        "val_fraction": 0,
    }
    build_config({"sft": {source: spec}}, num_workers=2, force=True)


def main():
    sft_dir = common.base_dir() / "data" / "sft"
    os.environ.pop("HF_TOKEN", None)

    from nanochat.tokenizer import get_tokenizer
    from scripts.prepare_data import build_config

    sources = json.loads(Path("configs/data/B.json").read_text(encoding="utf-8"))["sft"]
    magicoder = sources["magicoder"]
    f0_source, _ = common.CONDITIONS["F0"]
    f1_source, _ = common.CONDITIONS["F1"]
    f2_source, _ = common.CONDITIONS["F2"]
    # The pipeline shuffles the train split before applying max_docs.
    build_config(
        {"sft": {**sources, f0_source: {**magicoder, "max_docs": 2 * SAMPLE_SIZE}}},
        num_workers=2,
    )

    measurements = measure_tokens(train_rows(sft_dir, "magicoder"), get_tokenizer())
    f0 = [common.magicoder_pair(row) for row in train_rows(sft_dir, f0_source)]
    if len(f0) != 2 * SAMPLE_SIZE:
        raise SystemExit(f"F0 needs {2 * SAMPLE_SIZE:,} rows; found {len(f0):,}.")

    # Even with val_fraction=0, the current pipeline reserves one validation row.
    sample_count = SAMPLE_SIZE + 1
    f1_candidates = sample_by_length(f0, f0, measurements, sample_count)
    build_selected_source(build_config, f1_source, f1_candidates, magicoder)
    f1 = [common.magicoder_pair(row) for row in train_rows(sft_dir, f1_source)]

    eligible = [pair for pair in measurements if has_python_function(pair[1])]
    print(f"F2 eligible Magicoder answers: {len(eligible):,}")
    f2_candidates = sample_by_length(eligible, f1, measurements, sample_count)
    build_selected_source(build_config, f2_source, f2_candidates, magicoder)

    for condition, (source, repeats) in common.CONDITIONS.items():
        stats = [measurements[common.magicoder_pair(row)] for row in train_rows(sft_dir, source)]
        expected = 2 * SAMPLE_SIZE // repeats
        if len(stats) != expected:
            raise SystemExit(f"{condition} needs {expected:,} rows; found {len(stats):,}.")
        assistant_tokens = repeats * sum(assistant for _, assistant, _ in stats)
        truncated = sum(truncated for _, _, truncated in stats)
        print(
            f"{condition}: {len(stats):,} rows x {repeats}, "
            f"{assistant_tokens:,} planned assistant tokens, {truncated:,} truncated rows"
        )


if __name__ == "__main__":
    main()
