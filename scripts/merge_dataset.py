"""Merge the audited part files into the one training file.

python scripts/merge_dataset.py                       # /workspace/dataset/parts/*.jsonl -> /workspace/dataset/train.jsonl
python scripts/merge_dataset.py --exclude removed.jsonl   # leave out these item ids (JSONL with item_id, or one id per line)

Each row is copied byte for byte (lines split on b"\\n" only: rows contain U+2028), in part-file order
(train, train2, ..., train11, then the shard files). A repeated item_id, a row that is not
system/user/assistant, or a row not marked accepted stops the merge. Writes train.manifest.json next
to the output: every part with its sha256, rows kept and excluded, and each kept id's source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtx.paths import DATASET_DIR, TRAIN_FILE  # noqa: E402


def natural(path: Path) -> tuple:
    """train.jsonl, train2, ..., train11 first (train.jsonl counts as 1), then the other files by name."""
    found = re.fullmatch(r"train(\d*)\.jsonl", path.name)
    return (0, int(found.group(1) or 1), "") if found else (1, 0, path.name)


def excluded_ids(paths: list[str]) -> set[str]:
    ids: set[str] = set()
    for p in paths:
        for line in Path(p).read_bytes().split(b"\n"):
            line = line.strip()
            if not line:
                continue
            ids.add(json.loads(line)["item_id"] if line.startswith(b"{") else line.decode())
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=str(DATASET_DIR / "parts"))
    ap.add_argument("--out", default=str(TRAIN_FILE))
    ap.add_argument("--exclude", action="append", default=[])
    args = ap.parse_args()
    parts = sorted(Path(args.parts).glob("*.jsonl"), key=natural)
    out = Path(args.out)
    if not parts:
        raise SystemExit(f"no part files in {args.parts}")
    if out.resolve() in {p.resolve() for p in parts}:
        raise SystemExit("the output must not be one of the parts")
    skip = excluded_ids(args.exclude)
    seen: dict[str, str] = {}
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "parts": [],
                "excluded": sorted(skip)}
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("wb") as fh:
        for part in parts:
            raw = part.read_bytes()
            kept = dropped = 0
            for line in raw.split(b"\n"):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["item_id"]
                if key in skip:
                    dropped += 1
                    continue
                if key in seen:
                    raise SystemExit(f"{key} is in both {seen[key]} and {part.name}")
                if [m["role"] for m in row["messages"]] != ["system", "user", "assistant"]:
                    raise SystemExit(f"{part.name}: {key} is not system, user, assistant")
                if not (row.get("check") or {}).get("accepted", False):
                    raise SystemExit(f"{part.name}: {key} is not marked accepted")
                fh.write(line + b"\n")
                seen[key] = part.name
                kept += 1
            manifest["parts"].append({"file": part.name, "sha256": hashlib.sha256(raw).hexdigest(),
                                      "rows_kept": kept, "rows_excluded": dropped})
            print(f"{kept:6d} rows  {part.name}" + (f"  ({dropped} excluded)" if dropped else ""))
    os.replace(tmp, out)
    manifest["output"] = {"file": out.name, "rows": len(seen), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    manifest["source_of"] = seen
    out.with_name(out.stem + ".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(seen)} rows -> {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
