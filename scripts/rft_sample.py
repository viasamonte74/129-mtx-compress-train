"""Stage B: sample, grade and keep the model's best summaries of unused labelled rows.

python scripts/rft_sample.py --model exports/mt_slm_sft-a --round 1 --rows 3000

Writes data/rft-round<k>.jsonl (accepted, in the training row layout) and .rejected.jsonl; both are
skipped on a rerun, so the job resumes. Then retrain with the rows added:
python scripts/train_sft.py configs/sft.yaml --set run_name=sft-b --set data.files=[data/rft-round1.jsonl]
Needs the probe model (pm2 `probe-agent`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtx.rft import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="exported model folder to sample from")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-score", type=float, default=0.80)
    ap.add_argument("--max-share", type=float, default=0.90, help="accept at most this share of the budget")
    ap.add_argument("--probe-top", type=int, default=3, help="probe only the best N samples past the gates")
    ap.add_argument("--rows-in-flight", type=int, default=8)
    ap.add_argument("--gpu-share", type=float, default=0.85)
    ap.add_argument("--port", type=int, default=18210)
    ap.add_argument("--no-prefix-caching", action="store_true")
    a = ap.parse_args()
    run(a.model, a.round, rows=a.rows, samples=a.samples, temperature=a.temperature, top_p=a.top_p,
        min_score=a.min_score, max_share=a.max_share, probe_top=a.probe_top, rows_in_flight=a.rows_in_flight,
        gpu_share=a.gpu_share, port=a.port, prefix_caching=not a.no_prefix_caching)


if __name__ == "__main__":
    main()
