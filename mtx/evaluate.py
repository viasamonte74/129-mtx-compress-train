"""Evaluate a model on labelled rows the way an epoch would, and check every arena requirement.

1. generate(): run the model through the validators' engine and client (temperature 0, max_tokens
   3072, the arena's stop), one call at a time so first-token and per-token timings are comparable
   to the spot check. Outputs are appended to a JSONL, so a stopped run resumes.
2. grade_all(): the official item score plus clean recall, loops and headings, per item.
3. summarize(): ranking metric, the arena's conditions against the baseline's outputs on the same
   items, eligibility against the base model (paired lower bound, clustered by family), latency.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .arena import Arena, load_arena
from .data import read_jsonl
from .grading import Grader
from .paths import use_subnet
from .serve import Engine

use_subnet()
from microtensor_subnet.scoring.stats import Z_ONE_SIDED_95, paired_lb, percentile, wilson_lb  # noqa: E402

LOW_MARGIN_P = 0.55  # a greedy token chosen with p < 0.55 has a close runner-up: spot-check risk
EPOCH_ITEMS = 100  # specialist model items per epoch; the loop and heading limits are per epoch


def item_seed(item_id: str) -> int:
    return int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16)


def generate(model_dir: str | Path, rows: Sequence[dict], out_path: str | Path, *, port: int = 18200,
             gpu_share: float | None = None, concurrency: int = 1, log: Callable[[str], None] = print,
             arena: Arena | None = None) -> list[dict]:
    arena = arena or load_arena()
    out_path = Path(out_path)
    done = {r["item_id"]: r for r in read_jsonl(out_path)} if out_path.exists() else {}
    todo = [r for r in rows if r["item_id"] not in done]
    log(f"{len(done)} outputs already in {out_path.name}, {len(todo)} to generate with {model_dir}")
    if todo:
        engine = Engine(model_dir, port=port, gpu_share=gpu_share,
                        max_num_seqs=concurrency if concurrency > 1 else None,
                        log_path=out_path.with_suffix(".engine.log"))
        with engine, out_path.open("a", encoding="utf-8") as fh:
            client = engine.client()

            def one(row: dict) -> dict:
                prompt = arena.render(row["messages"][0]["content"], row["messages"][1]["content"])
                g = client.generate(prompt, max_tokens=arena.max_tokens, stop=list(arena.stop),
                                    seed=item_seed(row["item_id"]), logprobs=1)
                low = sum(1 for lp in g.logprobs if lp < math.log(LOW_MARGIN_P))
                return {"item_id": row["item_id"], "text": g.text, "prompt_tokens": g.prompt_tokens,
                        "completion_tokens": g.completion_tokens, "ttft_ms": round(g.ttft_ms, 1),
                        "total_ms": round(g.total_ms, 1), "tpot_ms": round(g.tpot_ms, 3),
                        "finish_reason": g.finish_reason, "low_margin_tokens": low,
                        "min_logprob": round(min(g.logprobs), 4) if g.logprobs else None,
                        "token_sha256": hashlib.sha256(json.dumps(list(g.output_tokens)).encode()).hexdigest()}

            started, n = time.time(), 0
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                for rec in pool.map(one, todo):
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done[rec["item_id"]] = rec
                    n += 1
                    if n % 10 == 0 or n == len(todo):
                        log(f"  {n}/{len(todo)} generated, {(time.time() - started) / n:.1f} s per item")
    return [done[r["item_id"]] for r in rows if r["item_id"] in done]


def grade_all(rows: Sequence[dict], outputs: Sequence[dict], grader: Grader, workers: int = 4) -> list[dict]:
    by_id = {r["item_id"]: r for r in rows}

    def one(out: dict) -> dict:
        row = by_id[out["item_id"]]
        g = grader.grade(out["text"], row, completion_tokens=out.get("completion_tokens"))
        return {"item_id": row["item_id"], "family": row["family"], "twin_of": row.get("twin_of") or "",
                "input_tokens": row["input_tokens"], "text": out["text"], **{k: out.get(k) for k in (
                    "prompt_tokens", "completion_tokens", "ttft_ms", "tpot_ms", "total_ms",
                    "finish_reason", "low_margin_tokens")}, **g.to_dict()}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, [o for o in outputs if o["item_id"] in by_id]))


def _lb(values: Sequence[float], z: float = Z_ONE_SIDED_95) -> float:
    """compress_metrics._lower_bound(): one sided lower bound of the mean per item difference."""
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.fmean(values) - z * spread / math.sqrt(len(values))


HOLDS = {"above": lambda m, t: m > t, "at_least": lambda m, t: m >= t,
         "below": lambda m, t: m < t, "at_most": lambda m, t: m <= t}


def summarize(graded: Sequence[dict], arena: Arena | None = None, *, baseline: Sequence[dict] | None = None,
              reference: Sequence[dict] | None = None) -> dict[str, Any]:
    arena = arena or load_arena()
    n = len(graded)
    if not n:
        return {"n": 0}
    passed = sum(g["passed"] for g in graded)
    short = [g for g in graded if (g.get("prompt_tokens") or g["input_tokens"]) <= arena.short_input_tokens]
    long_ = [g for g in graded if g not in short]
    timed = [g for g in graded if g.get("ttft_ms") is not None]
    asked = [g["continuation"] for g in graded if g["continuation"] is not None]
    report: dict[str, Any] = {
        "n": n,
        "families": len({g["family"] for g in graded}),
        "rank_clean_recall": round(statistics.fmean(g["clean_recall"] for g in graded), 4),
        "pass_rate": round(passed / n, 4),
        "pass_wilson_lb": round(wilson_lb(passed, n, 1.96), 4),
        "mean_item_score": round(statistics.fmean(g["score"] for g in graded), 4),
        "recall": round(statistics.fmean(g["recall"] for g in graded), 4),
        "hallucination": round(statistics.fmean(g["hallucination"] for g in graded), 5),
        "continuation": round(statistics.fmean(asked), 4) if asked else None,
        "invalid_format": sum(not g["valid"] for g in graded),
        "headings_missed": sum(not g["headings_ok"] for g in graded),
        "over_budget": sum(not g["within_budget"] for g in graded),
        "looped": sum(g["looped"] for g in graded),
        "hit_max_tokens": sum((g.get("finish_reason") == "length") for g in graded),
        "budget_use_mean": round(statistics.fmean(g["output_tokens"] / g["budget"] for g in graded), 3),
    }
    originals = [g for g in graded if not g["twin_of"]]
    twins = [g for g in graded if g["twin_of"]]
    if originals and twins:
        report["twin_gap"] = round(sum(g["passed"] for g in originals) / len(originals)
                                   - sum(g["passed"] for g in twins) / len(twins), 4)
    if timed:
        lim = {"ttft_short_ms": arena.ttft_short_ms, "ttft_long_ms": arena.ttft_long_ms,
               "e2e_long_ms": arena.e2e_long_ms, "tpot_ms": arena.tpot_ms}
        lat = {
            "ttft_short_p95_ms": round(percentile([g["ttft_ms"] for g in short], 0.95), 1) if short else None,
            "ttft_long_p95_ms": round(percentile([g["ttft_ms"] for g in long_], 0.95), 1) if long_ else None,
            "e2e_long_p95_ms": round(percentile([g["total_ms"] for g in long_], 0.95), 1) if long_ else None,
            "tpot_p95_ms": round(percentile([g["tpot_ms"] for g in timed if g["tpot_ms"]], 0.95), 2),
        }
        report["latency"] = {**lat, "limits": lim, "note": "timed on this GPU, not the P1 RTX 4090"}
        lows = [g.get("low_margin_tokens") or 0 for g in graded]
        report["low_margin_tokens_per_item"] = round(statistics.fmean(lows), 2)

    checks: list[dict] = []
    per_epoch = EPOCH_ITEMS / n
    for rule in arena.conditions.get("rules", []):
        name, metric, target = rule["name"], rule["metric"], float(rule["against"])
        measured = None
        note = ""
        if metric.endswith(".looped"):
            measured, note = report["looped"] * per_epoch, f"{report['looped']} of {n}, scaled to {EPOCH_ITEMS} items"
        elif metric.endswith(".headings_missed"):
            measured, note = report["headings_missed"] * per_epoch, f"{report['headings_missed']} of {n}, scaled"
        elif baseline is not None:
            theirs = {b["item_id"]: b for b in baseline}
            pairs = [(g, theirs[g["item_id"]]) for g in graded if g["item_id"] in theirs]
            if not pairs:
                note = "no items in common with the baseline"
            elif metric.endswith(".recall_gain_lb"):
                measured = _lb([a["recall"] - b["recall"] for a, b in pairs])
            elif metric.endswith(".hallucination_excess_lb"):
                measured = _lb([a["hallucination"] - b["hallucination"] for a, b in pairs])
            elif metric == "copy_overlap":
                measured = sum(a["text"] == b["text"] for a, b in pairs) / len(pairs)
            if pairs:
                note = note or f"{len(pairs)} items paired with the baseline"
        else:
            note = "needs the baseline's outputs (--baseline)"
        ok = None if measured is None else HOLDS[rule["compare"]](round(measured, 6), target)
        checks.append({"name": name, "measured": None if measured is None else round(measured, 6),
                       "compare": rule["compare"], "target": target, "passed": ok, "note": note})
    report["conditions"] = checks
    report["ranked"] = all(c["passed"] for c in checks) if all(c["passed"] is not None for c in checks) else None

    if reference is not None:
        ref = {r["item_id"]: r for r in reference}
        common = [g for g in graded if g["item_id"] in ref]
        if common:
            p = paired_lb([float(g["passed"]) for g in common], [float(ref[g["item_id"]]["passed"]) for g in common],
                          [g["family"] for g in common])
            report["versus_base_model"] = {"delta": p.delta, "lower_bound": p.lower_bound, "n": p.n,
                                           "families": p.families, "eligible": p.lower_bound > 0}
    return report
