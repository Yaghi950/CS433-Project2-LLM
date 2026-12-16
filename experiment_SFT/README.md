# Magicoder SFT ablation

## Purpose

Compare three Magicoder data recipes at matched SFT FLOPs using the team’s `d12_B_base:2520` checkpoint. The other SFT sources and training settings are fixed.

| Condition | Magicoder training examples |
| --- | --- |
| F0 | 24,000 sampled examples, used once |
| F1 | 12,000 examples from F0, length-matched and used twice |
| F2 | 12,000 length-matched examples with a parseable top-level Python function definition, used twice |

## Run


```text
$NANOCHAT_BASE_DIR/
  base_checkpoints/d12_B_base/
    model_002520.pt
    meta_002520.json
  tokenizer/
    tokenizer.pkl
    token_bytes.pt
```

Run from the repository root.

```bash
export NANOCHAT_BASE_DIR=/content/nanochat-sft
python -m experiment_SFT.prepare_sft
python -m experiment_SFT.run_sft
```

For full evaluation, use a network-isolated Linux environment with the same repository, tokenizer, and trained checkpoints under `NANOCHAT_BASE_DIR`.

```bash
python -m experiment_SFT.evaluate_sft
```

Training targets 80 steps by default. If you set `--steps` for training, pass the same value to evaluation. Evaluation writes scores, F1 differences, and SFT FLOPs to `$NANOCHAT_BASE_DIR/metrics.json`.
