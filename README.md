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

## Replay setup

Clone this repository and run the commands below from its root. Use Python 3.12 on Linux x86-64 with an NVIDIA GPU and driver that support CUDA 12.8. FP8 replay requires FP8-capable hardware. Transformer Engine builds its PyTorch extension during installation, so install the CUDA 12.8 Toolkit, cuDNN 9.3 or newer, and a C++ compiler first. See the [Transformer Engine 2.13 installation guide](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.13/user-guide/installation.html).

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install setuptools wheel packaging pybind11 ninja cmake
python -m pip install --no-build-isolation -r requirements.txt
```

## Replay with the original dataset

Download the raw corpus from [OpenWebText on Hugging Face](https://huggingface.co/datasets/Skylion007/openwebtext). Supply your own pre-tokenized `uint16` `train.bin` with `--train-bin`. Each sample ID selects a contiguous block of 1,024 tokens at offset `ID * 1024`. To reproduce the original batches, use the training copy of `train.bin` (14,465,777,110 bytes).

Expected training `train.bin` SHA-256

`cb3e3cbf46decdb0b778d3998fa9780db2a71c8f4bcb51b1236b108cf02a67d8`

Extract BF16 checkpoints into `checkpoints/bf16` and FP8 DelayedScaling checkpoints into `checkpoints/fp8-delayed`. The extraction command places the `step_N` folders directly in the chosen directory.

```bash
mkdir -p checkpoints/bf16
tar --zstd -xf /path/to/bf16-bs16-ga1-step-02000.tar.zst --strip-components=2 -C checkpoints/bf16
CUDA_VISIBLE_DEVICES=0 python replay/attention_imbalance.py \
  --checkpoint-dir checkpoints/bf16 \
  --train-bin /path/to/train.bin --steps 2000 --replay-batch-sizes 4 16 \
  --output bf16-replay.csv
```

For FP8, extract the matching attachment as shown below, then use `--checkpoint-dir checkpoints/fp8-delayed` and `--output fp8-replay.csv`. The script reads the precision from the checkpoint metadata.

```bash
mkdir -p checkpoints/fp8-delayed
tar --zstd -xf /path/to/fp8-delayed-bs16-ga1-step-02000.tar.zst --strip-components=2 -C checkpoints/fp8-delayed
```

Omit `--steps` to use all extracted steps. Omit `--replay-batch-sizes` to sweep 4 through 64 in increments of 4. Each CSV row reports the layer-wise squared Frobenius norm of the change in `QᵀQ − KᵀK` for one replay update, along with loss, gradient norm, and a hash of the selected indices. Add `--dry-run` to check inputs before GPU work. GPU runs can show small numerical variation in gradient norms and layer increments.

For a new paired replay, `--batch-indices path/to/indices.npy` supplies your own ordered integer indices in place of the checkpoint's saved `batch_idx.npy`. Use the same file for BF16 and FP8. The script takes the first N entries for replay batch size N.

## Plot replay results

Run both precisions with the same checkpoint steps, replay batch sizes, and ordered samples. Then pass the two output CSVs to the plotting script.

```bash
python replay/plot_attention_imbalance.py \
  --bf16 bf16-replay.csv --fp8 fp8-replay.csv --output-dir plots
```

The script saves `replay_overview` and `replay_layers` as PNG and PDF. For each replay batch size, the layer plots sum the squared QK increments over the checkpoint steps in the CSVs. The overview sums those values across all 12 layers. The script checks that steps, layers, batch sizes, and sample hashes match across precisions.
