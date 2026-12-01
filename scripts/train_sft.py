"""Stage A: python scripts/train_sft.py configs/sft.yaml [--resume] [--max-steps N] [--limit-rows N]

Override any config value with --set, e.g. --set train.lr=1e-4 --set run_name=sft-b.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from mtx.sft import train  # noqa: E402


def apply_overrides(cfg: dict, items: list[str]) -> dict:
    for item in items:
        key, value = item.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for part in path:
            node = node.setdefault(part, {})
        node[last] = yaml.safe_load(value)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--limit-rows", type=int, help="train on the first N rows only (smoke tests)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    train(cfg, resume=args.resume, max_steps=args.max_steps, limit_rows=args.limit_rows)


if __name__ == "__main__":
    main()
