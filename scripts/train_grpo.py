"""Stage C: python scripts/train_grpo.py configs/grpo.yaml [--max-steps N] [--set key=value ...]

Needs the probe model (pm2 `probe-agent`) and a free GPU (vLLM runs colocated). The adapter lands in
runs/<run_name>/final; merge it onto the policy it was trained on:
python scripts/export.py --stage runs/grpo-a/final --merge-onto exports/mt_slm_sft-a --out mt_slm_grpo-a
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from mtx.grpo import train  # noqa: E402
from scripts.train_sft import apply_overrides  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    train(cfg, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
