"""Merge adapters into the base and write a checked SLM repository.

python scripts/export.py --stage runs/sft-a/final --out mt_slm_sft-a
python scripts/export.py --stage runs/grpo-a/final --merge-onto exports/mt_slm_sft-a --out mt_slm_grpo-a
python scripts/export.py --check exports/mt_slm_sft-a                                  # checks only

A GRPO adapter is trained on the merged SFT export, so merge it onto that export (--merge-onto);
checks always compare against the official base.

A stage is an adapter folder; a trained step bias (extra_params.pt) next to it is applied too.
Exits non-zero if any check fails (missing files, layout, config, provenance fingerprint).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtx.export import build, check  # noqa: E402
from mtx.paths import EXPORTS, TRAIN_FILE  # noqa: E402


def trained_on(runs: list[Path]) -> list[Path]:
    """The data files the runs trained on, from their saved configs (train_file + extra_files)."""
    files: list[Path] = []
    for run in runs:
        cfg = run / "config.yaml"
        data = (yaml.safe_load(cfg.read_text()) or {}).get("data", {}) if cfg.exists() else {}
        for f in [data.get("train_file"), *(data.get("extra_files") or [])]:
            if f and Path(f) not in files:
                files.append(Path(f))
    return [f for f in files if f.exists()] or [TRAIN_FILE]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="append", default=[], help="adapter folder, in training order")
    ap.add_argument("--out", help="output folder (default: exports/<name>)")
    ap.add_argument("--merge-onto", help="merge onto this model folder instead of the official base")
    ap.add_argument("--data", action="append", default=[],
                    help="training JSONL for the record (default: the runs' train_file and extra_files)")
    ap.add_argument("--eval-report", help="report.json from scripts/evaluate.py, summarised in the README")
    ap.add_argument("--check", help="only check an existing repository")
    args = ap.parse_args()
    if args.check:
        report = check(Path(args.check))
    else:
        if not args.stage or not args.out:
            ap.error("--stage and --out are required")
        stages = []
        for s in args.stage:
            adapter = Path(s)
            extra = adapter / "extra_params.pt"
            stages.append({"adapter": str(adapter), **({"extra": str(extra)} if extra.exists() else {})})
        runs = sorted({Path(s).resolve().parent for s in args.stage})
        data = [Path(p) for p in args.data] or trained_on(runs)
        out = Path(args.out) if "/" in args.out else EXPORTS / args.out
        evals = json.loads(Path(args.eval_report).read_text()) if args.eval_report else None
        extra = {"merge_onto": Path(args.merge_onto)} if args.merge_onto else {}
        report = build(out, stages, runs=runs, dataset_files=data, eval_report=evals, **extra)
        print(f"wrote {out}")
    print(json.dumps(report, indent=1))
    print("EXPORT OK" if report["ok"] else "EXPORT HAS PROBLEMS")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
