# GPT-2 Small replay checkpoints

The [BS16, GA1 Release](https://github.com/0x797873/gpt2s_weight/releases/tag/bs16-ga1-replay) contains two GPT-2 Small runs with per-device batch size 16 and gradient accumulation 1. Each run has 15 checkpoints, sampled every 2,000 optimizer updates from step 2,000 through 30,000.

- [BF16 downloads](bf16/)
- [FP8 DelayedScaling downloads](fp8-delayed/)

Each `.tar.zst` Release attachment contains one checkpoint. GitHub's `Source code (zip)` and `Source code (tar.gz)` download the Git snapshot at the release tag, which contains the initial repository README.

## Checkpoint contents

| File | Contents |
| --- | --- |
| `pytorch_model.bin` | Model weights at the saved step, including Transformer Engine state for FP8. |
| `training_state.pt` | AdamW state, optimizer step, and saved random-number-generator states. |
| `config.json` | Model architecture configuration. |
| `training_config.json` | Training settings, precision, FP8 recipe, and sample-index metadata. |
| `batch_idx.npy` | Dataset block indices for the next optimizer update, in the saved order. |
| `output_logits_batch_idx.npy` | Dataset block indices associated with the original logits capture at the saved step. |

Replay computes logits during the forward pass.

## Replay with the original dataset

Use the original `fp8_training` checkout and its pre-tokenized OpenWebText `train.bin` (14,465,777,110 bytes). Each saved sample ID selects a contiguous block of 1,024 `uint16` tokens, starting at token offset `ID * 1024`. Obtain the training copy of `train.bin` separately so token IDs and their order match the checkpoints.

Expected `train.bin` SHA-256

`cb3e3cbf46decdb0b778d3998fa9780db2a71c8f4bcb51b1236b108cf02a67d8`

From the original `fp8_training` directory, extract an attachment and point the replay script at the training data.

```bash
tar --zstd -xf /path/to/downloads/bf16-bs16-ga1-step-02000.tar.zst

python results/ga1_bf16_fp8_delayed_replay_20261215/source/attention_imbalance.py \
  --project-dir . \
  --checkpoint-dir baselines/gpt2s_bf16_untied_adjacent_bs16_ga1_bf16_adjacent_20261127 \
  --training-batch-sizes 16 --replay-batch-sizes 16 \
  --precisions bf16 --steps 2000 --gpus 0 \
  --train-bin /path/to/openwebtext/train.bin \
  --output-root replay-bs16-ga1-bf16
```

For FP8, extract the matching FP8 attachment and use `--precisions fp8`, `--checkpoint-dir baselines/gpt2s_fp8_delayed_untied_adjacent_bs16_ga1_20261214`, and a separate `--output-root`. Use the original CUDA/PyTorch environment with Transformer Engine and an FP8-capable GPU for FP8 replay. Add `--dry-run` to validate the checkpoint files and dataset indices before starting GPU work.
