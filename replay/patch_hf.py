"""Convert GPT-2 layers to the layout of the released checkpoints."""

import torch
from transformers.pytorch_utils import Conv1D


class PatchLinear(torch.nn.Linear):
    def __init__(self, conv1d: Conv1D):
        super().__init__(in_features=conv1d.nx, out_features=conv1d.nf, bias=True)
        with torch.no_grad():
            self.weight.copy_(conv1d.weight.t().contiguous())
            self.bias.copy_(conv1d.bias)

def replace_conv1d_with_linear(model: torch.nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, Conv1D):
            parent_module = model
            name_parts = name.split(".")
            for part in name_parts[:-1]:
                parent_module = getattr(parent_module, part)
            setattr(parent_module, name_parts[-1], PatchLinear(module))

def replace_lmhead_with_te(model: torch.nn.Module):
    import transformer_engine.pytorch as te

    in_features = model.lm_head.in_features
    out_features = model.lm_head.out_features
    bias = model.lm_head.bias is not None and model.lm_head.bias.numel() > 0
    # TE initialization must not change the subsequent dropout/data RNG stream.
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        te_linear = te.Linear(
            in_features, out_features, bias=bias,
            params_dtype=model.lm_head.weight.dtype,
        )
    with torch.no_grad():
        te_linear.weight.copy_(model.lm_head.weight)
        if bias:
            te_linear.bias.copy_(model.lm_head.bias)
    model.lm_head = te_linear
    model.config.tie_word_embeddings = False
