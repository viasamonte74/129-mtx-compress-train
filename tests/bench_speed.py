"""Measure training speed options on real rows, and check they compute the same thing.

python tests/bench_speed.py [--rows 10] [--budget-gb 80]

Configurations, each a forward + backward per row (one session per micro-batch, as training runs):
  A  module Mamba path, LoRA inputs cast to fp32, full gradient checkpointing   (the first trainer)
  B  fused Mamba kernel with out_proj as a module                              (use_fused_mamba)
  C  B + bf16 autocast for the LoRA branch                                     (amp)
  D  C + adaptive checkpointing: layers left uncheckpointed while memory allows (CheckpointPlan)
Checks: loss of B/C/D vs A on the same row, out_proj LoRA effective on the fused path, gradient
of an out_proj adapter on the fused path vs the module path.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtx.arena import load_arena  # noqa: E402
from mtx.data import Tokens, training_rows  # noqa: E402
from mtx.model import (CheckpointPlan, add_lora, decoder_layers, kernel_report, load_base,  # noqa: E402
                       summary_loss, use_fused_mamba)
from mtx.paths import BASE_MODEL_DIR, RUNS, TRAIN_FILE  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=10)
    ap.add_argument("--budget-gb", type=float, default=80.0)
    args = ap.parse_args()
    arena = load_arena()
    rows = training_rows([TRAIN_FILE])
    rng = random.Random(7)
    picked = rng.sample(rows, args.rows) + [max(rows, key=lambda r: r["input_tokens"])]
    enc = Tokens(BASE_MODEL_DIR / "tokenizer.json", arena, RUNS / "cache").build(picked)
    enc.sort(key=lambda e: e.length)
    print("rows (tokens):", [e.length for e in enc], flush=True)

    model = add_lora(load_base(str(BASE_MODEL_DIR)), r=64, alpha=64)
    model.train()
    dev = next(model.parameters()).device
    t = lambda a: torch.as_tensor(a, device=dev, dtype=torch.long)  # noqa: E731
    plan = CheckpointPlan(model, args.budget_gb)
    out_proj = decoder_layers(model)[0].mamba.out_proj
    results: dict = {"kernels_before": kernel_report()}

    def run(e, *, fused: bool, bf16: bool, k: int | None = None) -> tuple[float, float, float, int]:
        use_fused_mamba(fused)
        free = plan.apply(e.length) if k is None else (plan.set_free(k) or k)
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        loss, n = summary_loss(model, t(e.prompt), t(e.target), bf16_lora=bf16)
        (loss / n).backward()
        torch.cuda.synchronize()
        return time.time() - t0, float(loss) / n, torch.cuda.max_memory_allocated() / 1e9, free

    # Correctness on one ~16k row.
    probe = min(enc, key=lambda e: abs(e.length - 16000))
    with torch.no_grad():
        lb = out_proj.lora_B["default"].weight
        lb.normal_(0, 0.02)  # a non-zero adapter, so gradients and effects reach lora_A too
    _, loss_a, _, _ = run(probe, fused=False, bf16=False, k=0)
    grad_a = out_proj.lora_A["default"].weight.grad.float().clone()
    _, loss_b, _, _ = run(probe, fused=True, bf16=False, k=0)
    grad_b = out_proj.lora_A["default"].weight.grad.float().clone()
    _, loss_c, _, _ = run(probe, fused=True, bf16=True, k=0)
    use_fused_mamba(True)
    with torch.no_grad():
        ids = t(probe.prompt[:4096]).unsqueeze(0)
        y1 = model(input_ids=ids, logits_to_keep=1).logits.float()
        saved = lb.clone()
        lb.zero_()
        y0 = model(input_ids=ids, logits_to_keep=1).logits.float()
        lb.copy_(saved)
    cos = torch.nn.functional.cosine_similarity(grad_a.flatten(), grad_b.flatten(), dim=0).item()
    results["checks"] = {
        "row_tokens": probe.length,
        "loss_A_module_fp32": round(loss_a, 5), "loss_B_fused": round(loss_b, 5), "loss_C_fused_bf16": round(loss_c, 5),
        "fused_out_proj_lora_changes_output": bool((y1 - y0).abs().max() > 1e-4),
        "out_proj_lora_grad_cosine_fused_vs_module": round(cos, 5),
    }
    results["checks"]["ok"] = (abs(loss_b - loss_a) < 0.02 * loss_a and abs(loss_c - loss_a) < 0.02 * loss_a
                               and results["checks"]["fused_out_proj_lora_changes_output"] and cos > 0.98)
    print(json.dumps(results["checks"]), flush=True)
    with torch.no_grad():
        lb.zero_()

    use_fused_mamba(True)
    cal = plan.calibrate(lambda n: (lambda e: (summary_loss(model, t(e[0]), t(e[1]), bf16_lora=True)[0] / 64).backward())(
        (enc[0].prompt[: n - 64], enc[0].target[:64])))
    results["calibration"] = cal
    print("calibration", cal, flush=True)

    configs = {"A": dict(fused=False, bf16=False, k=0), "B": dict(fused=True, bf16=False, k=0),
               "C": dict(fused=True, bf16=True, k=0), "D": dict(fused=True, bf16=True, k=None)}
    table = {}
    for name, cfg in configs.items():
        run(enc[0], **cfg)  # warm-up (Triton autotuning)
        secs = toks = 0.0
        per_row = []
        for e in enc:
            s, loss, peak, free = run(e, **cfg)
            secs, toks = secs + s, toks + e.length
            per_row.append({"tokens": e.length, "s": round(s, 2), "peak_gb": round(peak, 1), "free_layers": free})
        table[name] = {"tokens_per_s": round(toks / secs), "seconds": round(secs, 1), "rows": per_row}
        print(name, table[name]["tokens_per_s"], "tokens/s", [(r["tokens"], r["s"], r["peak_gb"], r["free_layers"]) for r in per_row], flush=True)
    base = table["A"]["tokens_per_s"]
    results["speed"] = {k: {"tokens_per_s": v["tokens_per_s"], "speedup": round(v["tokens_per_s"] / base, 3)} for k, v in table.items()}
    results["rows"] = table
    out = RUNS / "bench_speed.json"
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps(results["speed"], indent=1))
    print(f"wrote {out}")
    return 0 if results["checks"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
