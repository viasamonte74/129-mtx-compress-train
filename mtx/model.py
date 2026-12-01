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
    """Never let transformers' stock fused training path run.

    In training mode transformers calls mamba_split_conv1d_scan_combined() with
    outproj_weight=self.out_proj.weight, so the projection never runs through the out_proj module
    and a LoRA adapter on it is silently ignored. Returning None falls through to the module path
    (causal_conv1d + the mamba_ssm Triton chunk scan + self.out_proj), where LoRA applies.
    use_fused_mamba() then restores the fused kernel in a LoRA-safe form.
    """
    m = modeling()
    if not hasattr(m, "_mtx_stock_fused"):
        m._mtx_stock_fused = m.mamba2_split_conv1d_scan_combined
    m.mamba2_split_conv1d_scan_combined = lambda *args, **kwargs: None


def use_fused_mamba(enabled: bool = True) -> None:
    """Train the Mamba mixers through the fused mamba_ssm kernel with out_proj kept as a module.

    The fused kernel (conv1d + chunk scan + gated RMSNorm in one autograd function, recomputing
    its intermediates in backward) is faster and saves less memory than the module path. Called
    with outproj_weight=None it returns the normed output, and self.out_proj (with its LoRA) runs
    after it. Falls back to the stock forward whenever there is a cache or a padding mask.
    """
    m = modeling()
    cls = m.GraniteMoeHybridMambaLayer
    if not hasattr(cls, "_mtx_forward"):
        cls._mtx_forward = cls.forward
    patch_fused_mamba()
    if not enabled:
        cls.forward = cls._mtx_forward
        return

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        if not (self.training and cache_params is None and attention_mask is None):
            return cls._mtx_forward(self, hidden_states, cache_params=cache_params,
                                    attention_mask=attention_mask, **kwargs)
        projected = self.in_proj(hidden_states)
        y = m._mtx_stock_fused(
            projected, self.conv1d.weight.squeeze(1), self.conv1d.bias, self.dt_bias,
            -torch.exp(self.A_log.float()), D=self.D, chunk_size=self.chunk_size,
            activation=self.activation, rmsnorm_weight=self.norm.weight,
            rmsnorm_eps=self.norm.variance_epsilon, outproj_weight=None, outproj_bias=None,
            headdim=self.head_dim, ngroups=self.n_groups, norm_before_gate=False,
            return_final_states=False, dt_limit=self.time_step_limit,
        )
        return self.out_proj(y.to(projected.dtype))

    forward._mtx_fused = True
    cls.forward = forward


def amp(model, enabled: bool = True):
    """bf16 autocast for the LoRA branch: adapters stay fp32 (optimizer precision), but PEFT no
    longer casts every layer input to fp32, so the adapter matmuls run in bf16 like the base."""
    import contextlib

    if not enabled:
        return contextlib.nullcontext()
    from peft.helpers import disable_input_dtype_casting

    stack = contextlib.ExitStack()
    stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
    stack.enter_context(disable_input_dtype_casting(model))
    return stack


def decoder_layers(model) -> list:
    inner = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    return list(inner.model.layers)


class CheckpointPlan:
    """Per row, run as many decoder layers as memory allows without gradient checkpointing.

    Recomputing activations is about a third of the work with frozen base weights. Peak memory is
    modelled as static + c * tokens + k * a * tokens, with c (full checkpointing) and a (one layer
    left uncheckpointed) measured on the real model at start-up; k is the largest layer count that
    fits `budget_gb`. A step that still runs out of memory is retried with a smaller budget.
    """

    def __init__(self, model, budget_gb: float, margin_gb: float = 4.0, layer_safety: float = 1.2):
        self.model = model
        self.layers = decoder_layers(model)
        self.budget = budget_gb * 1e9
        self.margin = margin_gb * 1e9
        # Measured: with many layers uncheckpointed the per-layer cost runs up to ~17% above the
        # 8-layer calibration (84 GB peak against an 80 GB budget at 18k tokens), hence 1.2.
        self.layer_safety = layer_safety
        self.static = self.c = self.a = 0.0

    def set_free(self, k: int) -> None:
        k = max(0, min(len(self.layers), k))
        for i, layer in enumerate(self.layers):
            layer.gradient_checkpointing = i < len(self.layers) - k

    def free_for(self, tokens: int) -> int:
        if not self.a:
            return 0
        room = self.budget - self.margin - self.static - self.c * tokens
        return max(0, min(len(self.layers), int(room // (self.a * self.layer_safety * tokens))))

    def apply(self, tokens: int) -> int:
        k = self.free_for(tokens)
        self.set_free(k)
        return k

    def calibrate(self, step_fn, tokens: int = 8192, probe_layers: int = 8) -> dict:
        """step_fn(n) runs forward+backward on n tokens. Measures peaks with 0 and probe_layers free,
        after one unmeasured warm-up pass (Triton autotuning allocates large scratch buffers on the
        first call, which would inflate the peak). Disables itself if the result is implausible."""
        self.model.train()  # from_pretrained returns eval mode: no checkpointing, no fused path
        self.set_free(0)
        step_fn(tokens)  # warm-up: autotuning
        self.model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.static = torch.cuda.memory_allocated() + 12 * trainable  # + fp32 grads and AdamW state
        peaks = []
        for k in (0, probe_layers):
            self.set_free(k)
            torch.cuda.reset_peak_memory_stats()
            step_fn(tokens)
            torch.cuda.synchronize()
            peaks.append(torch.cuda.max_memory_allocated())
            self.model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        base_now = torch.cuda.memory_allocated()
        self.c = max(0.0, (peaks[0] - base_now) / tokens)
        self.a = (peaks[1] - peaks[0]) / (probe_layers * tokens)
        self.set_free(0)
        report = {"static_gb": round(self.static / 1e9, 2), "kb_per_token_checkpointed": round(self.c / 1e3, 1),
                  "kb_per_token_per_free_layer": round(self.a / 1e3, 1), "budget_gb": self.budget / 1e9}
        # Measured on this model: ~420 KB/token checkpointed, ~95 KB/token per free layer.
        if not (1e3 < self.a < 1e6 and self.c < 5e6):
            self.a = 0.0  # free_for() then returns 0: full checkpointing
            report["disabled"] = "implausible calibration; using full checkpointing"
        return report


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
    fused = getattr(m.GraniteMoeHybridMambaLayer.forward, "_mtx_fused", False)
    return {
        "mamba_chunk_scan": _bound(m.mamba2_chunk_scan),
        "causal_conv1d_fn": _bound(m.causal_conv1d_fn),
        "fused_split_scan": "disabled (out_proj LoRA fix)"
        if getattr(m.mamba2_split_conv1d_scan_combined, "__name__", "") == "<lambda>"
        else _bound(m.mamba2_split_conv1d_scan_combined),
        "mamba_training_path": (f"fused {_bound(getattr(m, '_mtx_stock_fused', None))}, out_proj as a module"
                                if fused else "module path"),
    }


def load_base(path: str, *, device: str = "cuda", train: bool = True, fused_mamba: bool = True):
    from transformers import AutoModelForCausalLM

    use_fused_mamba(fused_mamba and train)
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


def summary_loss(model, prompt: torch.Tensor, target: torch.Tensor, *, bf16_lora: bool = False
                 ) -> tuple[torch.Tensor, int]:
    """Cross entropy on the reply tokens only, without materialising logits for the session.

    The lm_head runs on the positions that predict a target token (logits_to_keep as an index
    tensor), so a 122k-token prompt costs ~3k x 100k logits instead of 122k x 100k (~49 GB in fp32).
    Granite divides logits by config.logits_scaling inside forward(), so the model computes them.
    Returns the summed loss and the number of target tokens.
    """
    ids = torch.cat([prompt, target]).unsqueeze(0)
    start = prompt.numel()
    keep = torch.arange(start - 1, ids.shape[1] - 1, device=ids.device)
    with amp(model, bf16_lora):
        out = model(input_ids=ids, logits_to_keep=keep, use_cache=False)
    logits = out.logits[0].float()
    loss = F.cross_entropy(logits, target.long(), reduction="sum")
    return loss, target.numel()
