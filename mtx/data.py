"""Training rows, the official labelled rows, held-out splits and cached token ids.

JSONL is split on b"\\n" only: replies and sessions contain U+2028/U+2029, which str.splitlines()
treats as line breaks.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .arena import Arena
from .paths import OFFICIAL_DATA

ROLES_TRAIN = ["system", "user", "assistant"]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    raw = Path(path).read_bytes()
    return [json.loads(line) for line in raw.split(b"\n") if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def training_rows(files: Sequence[str | Path], min_score: float = 0.0) -> list[dict]:
    """Accepted rows from the given JSONL files, in order, one per item_id (a repeat is an error).
    Training uses the merged train.jsonl, plus any extra file a stage adds (Stage B rows)."""
    seen: dict[str, dict] = {}
    for path in map(str, files):
        if os.path.isdir(path):
            raise ValueError(f"{path} is a folder; training reads one merged file (train.jsonl)")
        for row in read_jsonl(path):
            if [m["role"] for m in row["messages"]] != ROLES_TRAIN:
                raise ValueError(f"{path}: {row.get('item_id')} is not system, user, assistant")
            check = row.get("check") or {}
            if check and not check.get("accepted", True):
                continue
            if float(check.get("score", 1.0)) < min_score:
                continue
            if row["item_id"] in seen:
                raise ValueError(f"{row['item_id']} appears twice (second time in {path})")
            row["_source"] = os.path.basename(path)
            seen[row["item_id"]] = row
    return list(seen.values())


def official_rows(split: str) -> list[dict]:
    """The official dataset's labelled rows (`train` or `dev`), in the training row layout."""
    files = sorted(glob.glob(str(OFFICIAL_DATA / f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no {split} parquet in {OFFICIAL_DATA}")
    out = []
    for f in files:
        for r in pq.read_table(f).to_pylist():
            out.append({
                "item_id": r["item_id"], "twin_of": r.get("twin_of") or "", "family": r["family"],
                "licence": r.get("licence"), "input_tokens": r["input_tokens"],
                "budget_tokens": r["budget_tokens"], "cut": r.get("cut"), "steps": r.get("steps"),
                "facts": json.loads(r["facts"]) if isinstance(r["facts"], str) else r["facts"],
                "probes": json.loads(r["probes"]) if isinstance(r["probes"], str) else r["probes"],
                "messages": [{"role": "system", "content": r["system"]},
                             {"role": "user", "content": r["user"]}],
            })
    return out


def _rank(seed: int | str, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def dev_split(rows: Sequence[dict], seed: int = 508, val_families: int = 43) -> tuple[list, list]:
    """Split the official dev rows by family into validation and final test (strategy.md, seed 508)."""
    families = sorted({r["family"] for r in rows}, key=lambda f: _rank(seed, f))
    val = set(families[:val_families])
    return [r for r in rows if r["family"] in val], [r for r in rows if r["family"] not in val]


def family_holdout(rows: Sequence[dict], share: float, seed: int = 508) -> tuple[list, list]:
    """Hold out whole families of training rows (for a teacher-forced validation loss)."""
    if share <= 0:
        return list(rows), []
    families = sorted({r["family"] for r in rows}, key=lambda f: _rank(seed, f))
    held = set(families[: max(1, round(share * len(families)))])
    return [r for r in rows if r["family"] not in held], [r for r in rows if r["family"] in held]


@dataclass
class Encoded:
    item_id: str
    prompt: np.ndarray  # int32 token ids of the rendered prompt, exactly as vLLM tokenizes it
    target: np.ndarray  # int32 token ids of the reply plus the end-of-text token

    @property
    def length(self) -> int:
        return len(self.prompt) + len(self.target)


class Tokens:
    """Token ids of every row, cached on disk (prompts are up to 123k tokens each)."""

    def __init__(self, tokenizer_path: str | Path, arena: Arena, cache_dir: str | Path):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.arena = arena
        self.cache_dir = Path(cache_dir)
        eos = arena.stop[0]
        self.eos_id = self.tokenizer.token_to_id(eos)
        if self.eos_id is None:
            raise ValueError(f"stop token {eos} is not a single token")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _key(self, rows: Sequence[dict]) -> str:
        h = hashlib.sha256(b"tokens-v1")
        h.update(hashlib.sha256(self.tokenizer.to_str().encode()).digest())
        h.update(self.arena.prompt.encode())
        for r in rows:
            h.update(r["item_id"].encode())
            for m in r["messages"]:
                h.update(hashlib.sha256(m["content"].encode()).digest())
        return h.hexdigest()[:20]

    def build(self, rows: Sequence[dict]) -> list[Encoded]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"tokens-{self._key(rows)}.npz"
        if path.exists():
            z = np.load(path, allow_pickle=False)
            flat, starts, splits = z["flat"], z["starts"], z["splits"]
            out = []
            for i, r in enumerate(rows):
                seq = flat[starts[i]:starts[i + 1]]
                out.append(Encoded(r["item_id"], seq[: splits[i]], seq[splits[i]:]))
            return out
        prompts = [self.arena.render(r["messages"][0]["content"], r["messages"][1]["content"]) for r in rows]
        replies = [r["messages"][2]["content"] for r in rows]
        p_ids = self.tokenizer.encode_batch(prompts, add_special_tokens=False)
        t_ids = self.tokenizer.encode_batch(replies, add_special_tokens=False)
        out = []
        for r, p, t in zip(rows, p_ids, t_ids):
            if self.eos_id in t.ids:
                raise ValueError(f"{r['item_id']}: the reply contains the stop token")
            out.append(Encoded(r["item_id"], np.asarray(p.ids, dtype=np.int32),
                               np.asarray(t.ids + [self.eos_id], dtype=np.int32)))
        lengths = np.array([e.length for e in out], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lengths)])
        flat = np.concatenate([np.concatenate([e.prompt, e.target]) for e in out]) if out else np.zeros(0, np.int32)
        splits = np.array([len(e.prompt) for e in out], dtype=np.int64)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, flat=flat, starts=starts, splits=splits)
        os.replace(tmp, path)
        return out
