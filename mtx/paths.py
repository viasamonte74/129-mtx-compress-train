"""Where everything lives on this instance. Override any of these with an environment variable."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


PROJECT = Path(__file__).resolve().parent.parent
RUNS = _path("MTX_RUNS", str(PROJECT / "runs"))
EXPORTS = _path("MTX_EXPORTS", str(PROJECT / "exports"))
DATA = _path("MTX_DATA", str(PROJECT / "data"))

# The arena definition and the validators' code, from the two repositories on this instance.
ARENAS = _path("MTX_ARENAS", "/workspace/microtensor-arenas")
ARENA_ID = os.environ.get("MTX_ARENA", "ctx_compress-3b-120k")
ARENA_YAML = ARENAS / ARENA_ID / "arena.yaml"
ENVELOPES_YAML = ARENAS / "shared" / "envelopes.yaml"
SUBNET = _path("MTX_SUBNET", "/workspace/microtensor-subnet")

# The base model (the arena's only allowed base, at its pinned revision) and the baseline the
# arena's conditions compare against.
BASE_MODEL_DIR = _path("MTX_BASE", "/workspace/models/granite-4.0-h-micro")
BASELINE_DIR = _path("MTX_BASELINE", "/workspace/models/ctx_compress-e7528c49")

# Training rows: one merged file of audited teacher summaries (scripts/merge_dataset.py builds it
# from the part files in /workspace/dataset/parts), and the official dataset with labels.
DATASET_DIR = _path("MTX_DATASET", "/workspace/dataset")
TRAIN_FILE = _path("MTX_TRAIN_FILE", str(DATASET_DIR / "train.jsonl"))
OFFICIAL_DATA = _path("MTX_OFFICIAL", "/workspace/ctx-compress-3b-120k/data")

# The probe model (Qwen2.5-1.5B-Instruct), served by pm2 `probe-agent` from ctx-compress-3b-120k.
PROBE_URL = os.environ.get("MTX_PROBE_URL", "http://127.0.0.1:18100/v1")

# The vLLM install that matches the arena's pinned engine image (vllm/vllm-openai:v0.32.0).
VLLM_PYTHON = os.environ.get("MTX_VLLM_PYTHON", "/venv/main/bin/python")


def use_subnet() -> None:
    """Make the validators' package importable, so grading and checks run their own code."""
    if str(SUBNET) not in sys.path:
        sys.path.insert(0, str(SUBNET))
