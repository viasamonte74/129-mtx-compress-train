"""Evaluate a model on the held-out official dev split, as an epoch would, against every requirement.

python scripts/evaluate.py --model exports/mt_slm_a --split val --limit 200
python scripts/evaluate.py --model exports/mt_slm_a --split test          # the final test, once

The baseline (the arena's conditions compare against it) and the base model (eligibility compares
against it) are run on the same items once and cached in runs/eval/<name>/. Needs the probe model
on --probe-url (pm2 `probe-agent`). Generation is one call at a time with the validators' engine
arguments, so latency numbers are comparable; --concurrency N is faster but its timings are not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtx.arena import load_arena  # noqa: E402
from mtx.data import dev_split, official_rows, read_jsonl, write_jsonl  # noqa: E402
from mtx.evaluate import generate, grade_all, summarize  # noqa: E402
from mtx.grading import Grader, Probe  # noqa: E402
from mtx.paths import BASE_MODEL_DIR, BASELINE_DIR, PROBE_URL, RUNS  # noqa: E402


def subset(rows: list[dict], limit: int | None) -> list[dict]:
    """A fixed subset (by hash of the id), so every model is compared on the same items."""
    ordered = sorted(rows, key=lambda r: hashlib.sha256(r["item_id"].encode()).hexdigest())
    return ordered[:limit] if limit else ordered


def run_model(name: str, model_dir: Path, rows: list[dict], split: str, grader: Grader, args) -> list[dict]:
    folder = RUNS / "eval" / name / split
    folder.mkdir(parents=True, exist_ok=True)
    outputs = generate(model_dir, rows, folder / "outputs.jsonl", port=args.port, gpu_share=args.gpu_share,
                       concurrency=args.concurrency)
    graded_path = folder / "graded.jsonl"
    have = {g["item_id"]: g for g in read_jsonl(graded_path)} if graded_path.exists() else {}
    todo = [o for o in outputs if o["item_id"] not in have or have[o["item_id"]]["text"] != o["text"]]
    if todo:
        print(f"grading {len(todo)} {name} outputs", flush=True)
        for g in grade_all(rows, todo, grader):
            have[g["item_id"]] = g
        write_jsonl(graded_path, have.values())
    ids = {r["item_id"] for r in rows}
    return [g for g in have.values() if g["item_id"] in ids]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="an exported model folder (or any HF model folder)")
    ap.add_argument("--name", help="label for runs/eval/<name> (default: the folder name)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--limit", type=int, help="first N items of a fixed hash order")
    ap.add_argument("--no-baseline", action="store_true", help="skip the baseline and base-model runs")
    ap.add_argument("--port", type=int, default=18200)
    ap.add_argument("--gpu-share", type=float, help="vLLM --gpu-memory-utilization (validators: 0.9)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--probe-url", default=PROBE_URL)
    args = ap.parse_args()

    arena = load_arena()
    val, test = dev_split(official_rows("dev"))
    rows = subset(val if args.split == "val" else test, args.limit)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(BASE_MODEL_DIR / "tokenizer.json"))
    grader = Grader(arena, lambda t: tok.encode(t, add_special_tokens=False).ids, Probe(args.probe_url))
    name = args.name or Path(args.model).name
    print(f"{name}: {len(rows)} {args.split} items from {len({r['family'] for r in rows})} families", flush=True)
    mine = run_model(name, Path(args.model), rows, args.split, grader, args)
    baseline = reference = None
    if not args.no_baseline:
        baseline = run_model("baseline-e7528c49", BASELINE_DIR, rows, args.split, grader, args)
        reference = run_model("base-granite", BASE_MODEL_DIR, rows, args.split, grader, args)
    report = summarize(mine, arena, baseline=baseline, reference=reference)
    report["model"] = str(args.model)
    report["split"] = args.split
    if baseline:
        report["baseline_summary"] = {k: v for k, v in summarize(baseline, arena).items()
                                      if k not in ("conditions", "ranked", "latency")}
    out = RUNS / "eval" / name / args.split / "report.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
