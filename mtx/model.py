"""Granite 4.0 H Micro for training: kernels, the out_proj fix, hybrid-aware LoRA, summary-only loss.

Granite 4.0 H Micro has 40 layers: 36 Mamba-2 mixers and 4 attention layers (5, 15, 25, 35) with no
position encoding, and a dense shared MLP in every layer. The Mamba mixers hold 29% of the weights
and carry everything the model keeps across a 120k-token session, so LoRA must reach them.
"""
from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn.functional as F

# Every linear projection: Mamba in/out, attention q/k/v/o, shared MLP in/out.
LORA_TARGETS = (
    r".*\.(mamba\.(in_proj|out_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|shared_mlp\.(input_linear|output_linear))"
)
# State-space dynamics stay frozen unless asked: decay rates, skip, step bias, conv filter.
SSM_PARAMS = ("A_log", "D", "dt_bias", "conv1d.weight", "conv1d.bias")


def modeling():
    import transformers.models.granitemoehybrid.modeling_granitemoehybrid as m

    return m


def patch_fused_mamba() -> None:
    """Skip the fused training path of the Mamba mixer.

    In training mode transformers calls mamba_split_conv1d_scan_combined() with
    outproj_weight=self.out_proj.weight, so the projection never runs through the out_proj module
    and a LoRA adapter on it is silently ignored. Returning None falls through to the module path
    (causal_conv1d + the mamba_ssm Triton chunk scan + self.out_proj), where LoRA applies.
    """
    m = modeling()
    if not hasattr(m, "_mtx_stock_fused"):
        m._mtx_stock_fused = m.mamba2_split_conv1d_scan_combined
    m.mamba2_split_conv1d_scan_combined = lambda *args, **kwargs: None


def _bound(fn: Any) -> str:
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if callable(value) and getattr(value, "__module__", "").split(".")[0] in ("mamba_ssm", "causal_conv1d"):
            return f"{value.__module__}.{getattr(value, '__name__', '?')}"
    return "torch fallback"


def kernel_report() -> dict[str, str]:
    """Which implementation each Mamba op is bound to. The torch fallback is unusable at 120k."""
    m = modeling()
    return {
        "mamba_chunk_scan": _bound(m.mamba2_chunk_scan),
        "causal_conv1d_fn": _bound(m.causal_conv1d_fn),
        "fused_split_scan": "disabled (out_proj LoRA fix)"
        if getattr(m.mamba2_split_conv1d_scan_combined, "__name__", "") == "<lambda>"
        else _bound(m.mamba2_split_conv1d_scan_combined),
    }


def load_base(path: str, *, device: str = "cuda", train: bool = True):
    from transformers import AutoModelForCausalLM

    patch_fused_mamba()
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device}
    )
    model.config.use_cache = False
    if train:
        report = kernel_report()
        if report["mamba_chunk_scan"] == "torch fallback":
            raise RuntimeError(f"mamba_ssm Triton kernels are not bound: {report}")
    return model


def add_lora(model, *, r: int, alpha: int, dropout: float = 0.0, train_dt_bias: bool = False,
             gradient_checkpointing: bool = True):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS,
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    if train_dt_bias:
        for name, p in model.named_parameters():
            if name.endswith("mamba.dt_bias"):
                p.requires_grad_(True)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def lora_coverage(model) -> dict[str, Any]:
    """Trainable parameters by module kind, to confirm the adapters reach every intended layer."""
    kinds: dict[str, int] = {}
    layers: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        found = re.search(r"layers\.(\d+)\.(mamba|self_attn|shared_mlp)\.(\w+)", name)
        key = f"{found.group(2)}.{found.group(3)}" if found else name.rsplit(".", 1)[0]
        kinds[key] = kinds.get(key, 0) + p.numel()
        if found:
            layers.add(int(found.group(1)))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(kinds.values())
    return {"trainable": trainable, "total": total, "share": trainable / total,
            "layers_reached": len(layers), "by_module": dict(sorted(kinds.items()))}


def summary_loss(model, prompt: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Cross entropy on the reply tokens only, without materialising logits for the session.

    The lm_head runs on the positions that predict a target token (logits_to_keep as an index
    tensor), so a 122k-token prompt costs ~3k x 100k logits instead of 122k x 100k (~49 GB in fp32).
    Granite divides logits by config.logits_scaling inside forward(), so the model computes them.
    Returns the summed loss and the number of target tokens.
    """
    ids = torch.cat([prompt, target]).unsqueeze(0)
    start = prompt.numel()
    keep = torch.arange(start - 1, ids.shape[1] - 1, device=ids.device)
    out = model(input_ids=ids, logits_to_keep=keep, use_cache=False)
    logits = out.logits[0].float()
    loss = F.cross_entropy(logits, target.long(), reduction="sum")
    return loss, target.numel()
