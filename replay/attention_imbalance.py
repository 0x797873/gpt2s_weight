"""Replay one AdamW update per checkpoint and compute layer-wise Q/K imbalance."""

import argparse
from contextlib import nullcontext
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np


CSV_COLUMNS = (
    "precision", "step", "next_step", "layer", "batch_size", "increment",
    "loss", "grad_norm", "learning_rate", "valid_label_count",
    "sample_indices_sha256", "peak_allocated_gib", "peak_reserved_gib",
)


def prefix_indices(path, batch_size, num_samples):
    """Keep the flattened rank/microstep/sample order, with no random sampling."""
    indices = np.load(path, allow_pickle=False)
    if indices.dtype.kind not in "iu":
        raise ValueError(f"{path}: expected integer sample indices")
    indices = indices.reshape(-1)
    if batch_size < 1 or batch_size > indices.size:
        raise ValueError(f"{path}: need {batch_size} samples, only {indices.size} saved")
    selected = indices[:batch_size].astype(np.int64, copy=True)
    if np.any(selected < 0) or np.any(selected >= num_samples):
        raise ValueError(f"{path}: sample index outside [0, {num_samples})")
    return selected

def read_tokens(token_data, indices, block_size):
    return np.stack([np.asarray(token_data[int(i) * block_size:(int(i) + 1) * block_size],
                                dtype=np.int64) for i in indices])

def learning_rate_for_update(completed_step, config):
    base, minimum = config["learning_rate"], config["min_lr"]
    warmup = config["warmup_steps"]
    horizon = config.get("lr_decay_iters") or config["max_steps"]
    if completed_step < warmup:
        return base * (completed_step + 1) / (warmup + 1)
    if completed_step > horizon:
        return minimum
    fraction = (completed_step - warmup) / (horizon - warmup)
    return minimum + 0.5 * (1 + math.cos(math.pi * fraction)) * (base - minimum)

def restore_rank_zero_rng(state, torch):
    rng = state["rng_states"][0]
    torch.random.set_rng_state(rng["torch"].cpu())
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"].cpu(), device=0)
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])

def load_model(checkpoint, precision, metadata, torch):
    from transformers import AutoConfig, AutoModelForCausalLM
    from patch_hf import replace_conv1d_with_linear, replace_lmhead_with_te

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.tie_word_embeddings:
        raise ValueError(f"{checkpoint}: expected untied embedding/lm_head")
    model = AutoModelForCausalLM.from_config(config)
    replace_conv1d_with_linear(model)
    if precision == "fp8":
        from accelerate import Accelerator
        from accelerate.utils.transformer_engine import convert_model
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        # convert_model's GatheredParameters helper requires initialized state.
        # Do not prepare/wrap the model: all replay math stays explicitly single-GPU.
        Accelerator(mixed_precision="no")
        FP8GlobalStateManager.reset()
        replace_lmhead_with_te(model)
        with torch.no_grad():
            convert_model(model, to_transformer_engine=True)
        model.lm_head.te_fp8_mode = metadata["fp8_recipe"].get("lm_head_mode", "all")
    model.to("cuda:0")
    weights = torch.load(checkpoint / "pytorch_model.bin", map_location="cpu",
                         weights_only=False, mmap=True)
    model.load_state_dict(weights, strict=True)
    del weights
    if model.lm_head.weight is model.transformer.wte.weight:
        raise ValueError("Loading unexpectedly tied the weights")
    return model

def build_optimizer(model, state, config, learning_rate, torch):
    no_decay = ("bias", "LayerNorm.weight")
    named = list(model.named_parameters())
    groups = [
        {"params": [p for n, p in named if not any(term in n for term in no_decay)],
         "weight_decay": config["weight_decay"]},
        {"params": [p for n, p in named if any(term in n for term in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=learning_rate, betas=tuple(config["betas"]))
    optimizer.load_state_dict(state["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        for parameter in group["params"]:
            for key in ("exp_avg", "exp_avg_sq"):
                if optimizer.state[parameter][key].shape != parameter.shape:
                    raise ValueError(f"Optimizer {key} shape does not match parameter")
    return optimizer

def b_matrices(model, torch):
    matrices = []
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for layer in model.transformer.h:
            weight = layer.attn.c_attn.weight.detach().float()
            if weight.shape[0] != 3 * weight.shape[1]:
                raise ValueError(f"Expected converted Linear QKV, got {weight.shape}")
            q, k, _ = weight.chunk(3, dim=0)
            matrices.append((q.T @ q - k.T @ k).cpu())
    return matrices

def replay_one(checkpoint, metadata, token_data, indices, torch):
    """Restore the checkpoint and replay one optimizer update on the selected batch."""
    config = metadata["training"]
    precision = metadata["optimization"]["precision"]
    step = int(checkpoint.name[5:])
    state = torch.load(checkpoint / "training_state.pt", map_location="cpu",
                       weights_only=False, mmap=True)
    if int(state["global_step"]) != step:
        raise ValueError(f"{checkpoint}: saved optimizer step does not match directory name")

    inputs = torch.from_numpy(read_tokens(token_data, indices, config["max_seq_length"])).to("cuda:0")
    model = load_model(checkpoint, precision, metadata, torch)
    labels = inputs.clone()
    pad_id = model.config.pad_token_id
    if pad_id is None:
        pad_id = model.config.eos_token_id
    labels[labels == pad_id] = -100

    learning_rate = learning_rate_for_update(step, config)
    optimizer = build_optimizer(model, state, config, learning_rate, torch)
    before = b_matrices(model, torch)
    restore_rank_zero_rng(state, torch)
    del state
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    fp8_context = nullcontext()
    if precision == "fp8":
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling, Format

        recipe = metadata["fp8_recipe"]
        fp8_context = te.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling(
            fp8_format=Format[recipe["format"]],
            amax_history_len=recipe["amax_history_len"],
            amax_compute_algo=recipe["amax_compute_algo"],
        ))

    with torch.autocast("cuda", dtype=torch.bfloat16), fp8_context:
        outputs = model(input_ids=inputs, labels=labels, use_cache=False)
        loss = outputs.loss
    if not bool(torch.isfinite(loss)):
        raise ValueError(f"{checkpoint}: nonfinite replay loss")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(torch.isfinite(grad_norm)):
        raise ValueError(f"{checkpoint}: nonfinite gradient norm")
    optimizer.step()

    after = b_matrices(model, torch)
    increments = [(new - old).double().square().sum().item() for old, new in zip(before, after)]
    if not all(math.isfinite(value) for value in increments):
        raise ValueError(f"{checkpoint}: nonfinite imbalance increment")

    diagnostics = {
        "precision": precision,
        "step": step,
        "next_step": step + 1,
        "batch_size": len(indices),
        "loss": float(loss.detach()),
        "grad_norm": float(grad_norm),
        "learning_rate": learning_rate,
        "valid_label_count": int((labels[:, 1:] != -100).sum()),
        "sample_indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    return increments, diagnostics


def prepare_replays(args, token_data):
    checkpoints = {int(p.name[5:]): p for p in args.checkpoint_dir.glob("step_*")
                   if p.is_dir() and p.name[5:].isdigit()}
    steps = sorted(args.steps if args.steps else checkpoints)
    if not steps:
        raise ValueError(f"No step_N directories found in {args.checkpoint_dir}")
    jobs = []
    for step in steps:
        if step not in checkpoints:
            raise FileNotFoundError(args.checkpoint_dir / f"step_{step}")
        checkpoint = checkpoints[step]
        for name in ("config.json", "training_config.json", "pytorch_model.bin", "training_state.pt"):
            if not (checkpoint / name).is_file():
                raise FileNotFoundError(checkpoint / name)
        metadata = json.loads((checkpoint / "training_config.json").read_text())
        optimization = metadata["optimization"]
        precision = optimization["precision"]
        if precision not in ("bf16", "fp8") or optimization["optimizer_name"].lower() != "adamw":
            raise ValueError(f"{checkpoint}: expected a BF16 or FP8 AdamW checkpoint")
        if precision == "fp8":
            recipe = metadata["fp8_recipe"]
            if recipe.get("scaling", "delayed") != "delayed" or recipe.get("lm_head_mode", "all") != "all":
                raise ValueError(f"{checkpoint}: expected FP8 DelayedScaling with full LM-head FP8")
        if args.batch_indices is None:
            if (metadata.get("batch_idx_source") != "next_optimizer_step"
                    or metadata.get("batch_idx_step") != step + 1):
                raise ValueError(f"{checkpoint}: invalid next-update batch indices")
        indices_path = args.batch_indices or checkpoint / "batch_idx.npy"
        block_size = metadata["training"]["max_seq_length"]
        indices = prefix_indices(indices_path, max(args.replay_batch_sizes), token_data.size // block_size)
        jobs.append((checkpoint, metadata, indices))
    return jobs


def record_replays(output, jobs, token_data, batch_sizes, torch):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(mode="w", newline="", dir=output.parent, delete=False)
    try:
        with temporary:
            writer = csv.DictWriter(temporary, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for checkpoint, metadata, indices in jobs:
                for batch_size in batch_sizes:
                    print(f"{checkpoint.name}: replay batch {batch_size}", flush=True)
                    increments, diagnostics = replay_one(checkpoint, metadata, token_data,
                                                         indices[:batch_size], torch)
                    for layer, increment in enumerate(increments):
                        writer.writerow({"layer": layer, "increment": increment, **diagnostics})
                    gc.collect()
                    torch.cuda.empty_cache()
        os.link(temporary.name, output)
    finally:
        Path(temporary.name).unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="Run directory containing step_N folders")
    parser.add_argument("--train-bin", type=Path, required=True, help="Path to the tokenized uint16 training data")
    parser.add_argument("--steps", type=int, nargs="+", help="Steps to replay, defaulting to all extracted steps")
    parser.add_argument("--replay-batch-sizes", type=int, nargs="+", default=list(range(4, 65, 4)))
    parser.add_argument("--batch-indices", type=Path, help="Optional ordered integer .npy array to use at every step")
    parser.add_argument("--output", type=Path, default=Path("replay.csv"))
    parser.add_argument("--dry-run", action="store_true", help="Validate files and sample indices on CPU")
    args = parser.parse_args()
    for values in (args.steps, args.replay_batch_sizes):
        if values and (min(values) < 1 or len(set(values)) != len(values)):
            parser.error("Steps and batch sizes must be positive and unique")

    token_data = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    jobs = prepare_replays(args, token_data)
    if args.dry_run:
        print(f"Validated {len(jobs)} checkpoints and {len(args.replay_batch_sizes)} batch sizes")
        return
    if args.output.exists():
        raise FileExistsError(args.output)

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("ACCELERATE_FP8_BACKEND", "NO")
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one CUDA GPU with CUDA_VISIBLE_DEVICES before running replay")
    torch.set_num_threads(2)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    record_replays(args.output, jobs, token_data, args.replay_batch_sizes, torch)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
