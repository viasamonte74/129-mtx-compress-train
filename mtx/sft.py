"""Stage A: supervised fine-tuning on the audited teacher summaries.

One session per micro-batch (median ~30k tokens, so a single row already fills the GPU and there
is no padding), gradient checkpointing, loss on the reply tokens only, per-token normalisation over
the accumulated rows. Resumable: --resume picks up the latest checkpoint, its optimizer, scheduler,
RNG and position in the sample order.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .arena import load_arena
from .data import Encoded, Tokens, family_holdout, training_rows
from .model import CheckpointPlan, add_lora, kernel_report, load_base, lora_coverage, summary_loss
from .paths import BASE_MODEL_DIR, RUNS


@dataclass
class Sample:
    epoch: int
    index: int  # index into the encoded rows


def schedule(encoded: list[Encoded], epochs: float, curriculum: str, short_max: int, seed: int) -> list[Sample]:
    """The order rows are seen in. `long_last`: every row longer than short_max comes at the end of
    the run (a long-context final phase); `mixed`: a plain shuffle each epoch."""
    out: list[Sample] = []
    whole = int(math.ceil(epochs))
    for e in range(whole):
        order = list(range(len(encoded)))
        random.Random(seed + e).shuffle(order)
        if e == whole - 1 and epochs < whole:  # a fractional last epoch
            order = order[: int(round((epochs - e) * len(order)))]
        out += [Sample(e, i) for i in order]
    if curriculum == "long_last":
        short = [s for s in out if len(encoded[s.index].prompt) <= short_max]
        long_ = [s for s in out if len(encoded[s.index].prompt) > short_max]
        out = short + long_
    elif curriculum != "mixed":
        raise ValueError(f"unknown curriculum {curriculum}")
    return out


def lr_at(step: int, total: int, cfg: dict[str, Any]) -> float:
    base, warm = float(cfg["lr"]), max(1, int(cfg["warmup_frac"] * total))
    floor = base * float(cfg.get("min_lr_frac", 0.0))
    if step < warm:
        return base * (step + 1) / warm
    if cfg["schedule"] == "cosine":
        t = (step - warm) / max(1, total - warm)
        return floor + (base - floor) * 0.5 * (1 + math.cos(math.pi * t))
    if cfg["schedule"] == "wsd":  # warmup, stable, linear decay over the last decay_frac
        decay = max(1, int(float(cfg.get("decay_frac", 0.2)) * total))
        return base if step < total - decay else floor + (base - floor) * (total - step) / decay
    raise ValueError(f"unknown schedule {cfg['schedule']}")


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _save(run: Path, step: int, model, opt, position: int, keep: int) -> Path:
    ckpt = run / "checkpoints" / f"step-{step:06d}"
    tmp = ckpt.with_name(ckpt.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    extra = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n}
    torch.save({"step": step, "position": position, "optimizer": opt.state_dict(), "extra_params": extra,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}},
               tmp / "trainer_state.pt")
    shutil.rmtree(ckpt, ignore_errors=True)
    os.replace(tmp, ckpt)
    for old in sorted((run / "checkpoints").glob("step-*"))[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    return ckpt


def _restore(ckpt: Path, model, opt) -> tuple[int, int]:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(str(ckpt / "adapter_model.safetensors")))
    state = torch.load(ckpt / "trainer_state.pt", weights_only=False)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state["extra_params"].items():
            params[name].copy_(value.to(params[name].device))
    opt.load_state_dict(state["optimizer"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return state["step"], state["position"]


@torch.no_grad()
def validation_loss(model, held: list[Encoded], device, bf16_lora: bool = False) -> float:
    model.eval()
    total, count = 0.0, 0
    for e in held:
        loss, n = summary_loss(model, torch.as_tensor(e.prompt, device=device, dtype=torch.long),
                               torch.as_tensor(e.target, device=device, dtype=torch.long), bf16_lora=bf16_lora)
        total, count = total + float(loss), count + n
    model.train()
    return total / max(1, count)


def train(cfg: dict[str, Any], *, resume: bool = False, max_steps: int | None = None,
          limit_rows: int | None = None) -> Path:
    run = RUNS / cfg["run_name"]
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    d, lc, t = cfg["data"], cfg["lora"], cfg["train"]
    seed = int(t["seed"])
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    arena = load_arena()
    rows = training_rows([d["train_file"], *(d.get("extra_files") or [])], float(d.get("min_score", 0.0)))
    rows = [r for r in rows if r["input_tokens"] <= int(d.get("max_input_tokens", arena.max_input_tokens))]
    rows.sort(key=lambda r: r["item_id"])
    train_rows, held_rows = family_holdout(rows, float(d.get("holdout_families", 0.0)), seed)
    if limit_rows:
        train_rows = train_rows[:limit_rows]
    tokens = Tokens(Path(cfg.get("base_model", BASE_MODEL_DIR)) / "tokenizer.json", arena, RUNS / "cache")
    _log(f"tokenising {len(train_rows)} training rows and {len(held_rows)} held-out rows")
    encoded = tokens.build(train_rows)
    held_all = tokens.build(held_rows) if held_rows else []
    rng = random.Random(seed)
    held = sorted(rng.sample(held_all, min(len(held_all), int(t.get("val_rows", 48)))), key=lambda e: e.length)
    order = schedule(encoded, float(t["epochs"]), t.get("curriculum", "mixed"),
                     int(t.get("short_max_tokens", 32768)), seed)
    accum = int(t["grad_accum"])
    total_steps = math.ceil(len(order) / accum)
    if max_steps:
        total_steps = min(total_steps, max_steps)
    lens = sorted(e.length for e in encoded)
    _log(f"{len(encoded)} rows, {len(order)} samples, {total_steps} optimizer steps of {accum} rows | "
         f"tokens per row median {lens[len(lens) // 2]}, max {lens[-1]} | target tokens "
         f"{sum(len(e.target) for e in encoded)} | held-out rows {len(held)} of {len(held_all)}")

    model = load_base(str(cfg.get("base_model", BASE_MODEL_DIR)), fused_mamba=bool(t.get("fused_mamba", True)))
    model = add_lora(model, r=int(lc["r"]), alpha=int(lc["alpha"]), dropout=float(lc.get("dropout", 0.0)),
                     train_dt_bias=bool(lc.get("train_dt_bias", False)))
    bf16_lora = bool(t.get("bf16_lora", True))
    coverage = lora_coverage(model)
    _log(f"kernels {kernel_report()} | bf16 LoRA math {bf16_lora}")
    _log(f"trainable {coverage['trainable']:,} of {coverage['total']:,} ({coverage['share']:.2%}) "
         f"in {coverage['layers_reached']} layers: {coverage['by_module']}")
    (run / "coverage.json").write_text(json.dumps({"kernels": kernel_report(), **coverage}, indent=1))
    device = next(model.parameters()).device
    as_ids = lambda a: torch.as_tensor(a, device=device, dtype=torch.long)  # noqa: E731
    plan = None
    if t.get("checkpointing", "adaptive") == "adaptive":
        plan = CheckpointPlan(model, float(t.get("memory_budget_gb", 80)))
        probe = min(encoded, key=lambda e: e.length)

        def probe_step(n: int) -> None:
            loss, count = summary_loss(model, as_ids(probe.prompt[: n - 64]), as_ids(probe.target[:64]),
                                       bf16_lora=bf16_lora)
            (loss / count).backward()

        _log(f"adaptive checkpointing: {plan.calibrate(probe_step)}")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(t["lr"]), betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=float(t.get("weight_decay", 0.0)), fused=True)

    step, position = 0, 0
    if resume:
        found = sorted((run / "checkpoints").glob("step-*[0-9]"))
        if found:
            step, position = _restore(found[-1], model, opt)
            _log(f"resumed from {found[-1].name}: step {step}, sample {position}")
    model.train()
    metrics = (run / "metrics.jsonl").open("a", encoding="utf-8")
    skipped: list[str] = []

    def row_loss(e: Encoded, n_target: int) -> float:
        loss, _ = summary_loss(model, as_ids(e.prompt), as_ids(e.target), bf16_lora=bf16_lora)
        (loss / n_target).backward()
        return float(loss.detach())

    while step < total_steps and position < len(order):
        batch = order[position: position + accum]
        position += len(batch)
        lr = lr_at(step, total_steps, t)
        for group in opt.param_groups:
            group["lr"] = lr
        n_target = sum(len(encoded[s.index].target) for s in batch)
        started = time.time()
        # Attempt 0 uses the memory plan, 1 a 10% smaller budget, 2 full checkpointing; a step
        # never runs on a partial accumulation.
        for attempt in range(3):
            torch.cuda.reset_peak_memory_stats()
            loss_sum, failed, free = 0.0, None, []
            for s in batch:
                e = encoded[s.index]
                if plan:
                    free.append(plan.apply(e.length) if attempt < 2 else (plan.set_free(0) or 0))
                try:
                    loss_sum += row_loss(e, n_target)
                except torch.OutOfMemoryError:
                    failed = e.item_id
                    break
            if not failed:
                break
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if plan and attempt == 0:
                plan.budget *= 0.9
            _log(f"step {step}: out of memory on {failed} (attempt {attempt + 1}); "
                 + ("retrying" if attempt < 2 and plan else "giving up on this step"))
            if not plan:
                break
        if failed:
            skipped.append(failed)
            _log(f"step {step}: skipped this step's {len(batch)} rows")
            continue
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(t.get("max_grad_norm", 1.0))))
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        took = time.time() - started
        tokens_in = sum(encoded[s.index].length for s in batch)
        rec = {"step": step, "samples": position, "epoch": round(position / max(1, len(encoded)), 4),
               "loss": round(loss_sum / n_target, 5), "lr": lr, "grad_norm": round(grad_norm, 4),
               "rows": len(batch), "tokens": tokens_in, "target_tokens": n_target,
               "max_len": max(encoded[s.index].length for s in batch), "seconds": round(took, 1),
               "tokens_per_s": round(tokens_in / took), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
        if plan:
            rec["free_layers"] = round(sum(free) / len(free), 1)
        if held and (step % int(t.get("eval_every", 100)) == 0 or step == total_steps):
            rec["val_loss"] = round(validation_loss(model, held, device, bf16_lora), 5)
        metrics.write(json.dumps(rec) + "\n")
        metrics.flush()
        _log(" ".join(f"{k} {v}" for k, v in rec.items()))
        if step % int(t.get("save_every", 200)) == 0 or step == total_steps:
            ckpt = _save(run, step, model, opt, position, int(t.get("keep_checkpoints", 3)))
            _log(f"saved {ckpt}")
    final = run / "final"
    shutil.rmtree(final, ignore_errors=True)
    latest = sorted((run / "checkpoints").glob("step-*[0-9]"))[-1]
    shutil.copytree(latest, final, ignore=shutil.ignore_patterns("trainer_state.pt"))
    extra = torch.load(latest / "trainer_state.pt", weights_only=False)["extra_params"]
    if extra:
        torch.save(extra, final / "extra_params.pt")
    (run / "summary.json").write_text(json.dumps({"steps": step, "samples": position, "skipped_oom": skipped,
                                                  "final": str(final)}, indent=1))
    _log(f"done: {step} steps, adapter in {final}, {len(skipped)} steps skipped for memory")
    return final
