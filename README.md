# GPT-2 Small replay checkpoints

The [BS16, GA1 Release](https://github.com/0x797873/gpt2s_weight/releases/tag/bs16-ga1-replay) contains two GPT-2 Small runs with per-device batch size 16 and gradient accumulation 1. Each run has 15 checkpoints, sampled every 2,000 optimizer updates from step 2,000 through 30,000.

- [BF16 downloads](bf16/)
- [FP8 DelayedScaling downloads](fp8-delayed/)

Each `.tar.zst` Release attachment contains one checkpoint.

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

For a new paired replay, the original `batch_idx.npy` is optional when the replay loader supplies the same valid sample indices in the same order to BF16 and FP8.

Download the raw corpus from [OpenWebText on Hugging Face](https://huggingface.co/datasets/Skylion007/openwebtext). For exact replay, use the original `fp8_training` checkout and its pre-tokenized OpenWebText `train.bin` (14,465,777,110 bytes). Each saved sample ID selects a contiguous block of 1,024 `uint16` tokens, starting at token offset `ID * 1024`. Obtain the training copy of `train.bin` separately so token IDs and their order match the checkpoints.

Expected `train.bin` SHA-256

`cb3e3cbf46decdb0b778d3998fa9780db2a71c8f4bcb51b1236b108cf02a67d8`
