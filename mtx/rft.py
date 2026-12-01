"""Stage B: rejection-sampling self-distillation (expert iteration) on labelled rows no teacher used.

The official train split has ~32k labelled rows (facts and probes) and the teacher summarised only a
few thousand. For each unused row the current model samples K summaries; each is graded with the
validators' grader and the dataset audit, and the best one that clears the bar becomes a training
row. Training on the model's own (filtered) outputs fixes errors that only show when it writes
alone, and needs no teacher.

The bar is the dataset builder's plus the ranking conditions: passes with score >= min_score, the
nine headings and nothing else, within max_share of the budget, no loop, no invented identifier,
not fragile (one more wrong probe answer must not drop it below the pass line), and no content
issue from audit_dataset.py (quotes not copied verbatim, missing user messages, ...).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .arena import load_arena
from .data import official_rows, read_jsonl, training_rows
from .grading import Grader, Probe
from .paths import BASE_MODEL_DIR, DATA, PROBE_URL, TRAIN_FILE
from .serve import Engine

AUDIT_DIR = Path("/workspace/ctx-compress-3b-120k")


def _content_issues():
    if str(AUDIT_DIR) not in sys.path:
        sys.path.insert(0, str(AUDIT_DIR))
    from audit_dataset import content_issues  # the dataset audit's checks, unchanged

    return content_issues


def worst_case(g, n_probes: int) -> float | None:
    """The score if one more probe answer were wrong (audit_dataset.worst_case on this grade)."""
    if g.continuation is None or not n_probes:
        return None
    return (1 - g.hallucination) * 0.5 * (g.recall + max(0.0, g.continuation - 1.0 / n_probes))


def unused_rows(seed: str, exclude_files: list[Path]) -> list[dict]:
    """Official train rows not in the training data or an earlier round, in a fixed hash order."""
    used = {r["item_id"] for r in training_rows([TRAIN_FILE])}
    for path in exclude_files:
        if path.exists():
            used |= {r["item_id"] for r in read_jsonl(path)}
    rows = [r for r in official_rows("train") if r["item_id"] not in used]
    return sorted(rows, key=lambda r: hashlib.sha256(f"{seed}|{r['item_id']}".encode()).hexdigest())


def run(model_dir: str, round_no: int, *, rows: int, samples: int, temperature: float, top_p: float,
        min_score: float, max_share: float, probe_top: int, rows_in_flight: int, gpu_share: float,
        port: int, prefix_caching: bool) -> Path:
    arena = load_arena()
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / f"rft-round{round_no}.jsonl"
    rejected = DATA / f"rft-round{round_no}.rejected.jsonl"
    earlier = sorted(DATA.glob("rft-round*.jsonl"))
    pool = unused_rows(f"rft{round_no}", [p for p in earlier if p not in (out, rejected)] + [out, rejected])
    todo = pool[:rows]
    print(f"{len(pool)} unused labelled rows; sampling {samples} summaries for {len(todo)} -> {out.name}", flush=True)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(BASE_MODEL_DIR / "tokenizer.json"))
    grader = Grader(arena, lambda t: tok.encode(t, add_special_tokens=False).ids, Probe(PROBE_URL))
    content_issues = _content_issues()
    stats = {"accepted": 0, "rejected": 0, "samples": 0}
    started = time.time()

    def one(row: dict) -> tuple[bool, dict]:
        prompt = arena.render(row["messages"][0]["content"], row["messages"][1]["content"])
        seed = int(hashlib.sha256(f"{round_no}|{row['item_id']}".encode()).hexdigest()[:8], 16)
        outs = engine.sample(prompt, n=samples, temperature=temperature, top_p=top_p, seed=seed)
        limit = int(max_share * row["budget_tokens"])
        cands = []
        for o in outs:  # cheap gates first, without the probe
            g = grader.grade(o["text"], row, ask_probe=False)
            if (o["finish_reason"] == "stop" and g.valid and g.headings_ok and g.output_tokens <= limit
                    and not g.looped and g.hallucination == 0):
                cands.append((g.clean_recall, -g.output_tokens, o["text"]))
        best = None
        for _, _, text in sorted(cands, reverse=True)[:probe_top]:
            g = grader.grade(text, row)
            issues = content_issues(text, row["messages"][1]["content"])
            wc = worst_case(g, len(row["probes"]))
            ok = g.passed and g.score >= min_score and not issues and (wc is None or wc >= arena.pass_threshold)
            rank = (ok, g.clean_recall, g.score, -g.output_tokens)
            if best is None or rank > best[0]:
                best = (rank, text, g, issues)
        gen = {"model": str(model_dir), "method": "rft", "round": round_no, "temperature": temperature,
               "top_p": top_p, "samples": samples, "candidates_past_gates": len(cands)}
        if best is None:
            return False, {**{k: row[k] for k in ("item_id", "family")}, "generation": gen,
                           "reason": "no sample passed the format, length, loop and invention gates"}
        (ok, *_), text, g, issues = best
        rec = {**row, "messages": row["messages"][:2] + [{"role": "assistant", "content": text}],
               "generation": gen,
               "check": {"score": g.score, "passed": g.passed, "accepted": ok, "min_score": min_score,
                         "token_limit": limit, "output_tokens": g.output_tokens, "recall": g.recall,
                         "invented": g.hallucination, "continuation": g.continuation,
                         "clean_recall": g.clean_recall, "content_issues": issues}}
        return ok, rec

    engine = Engine(model_dir, port=port, gpu_share=gpu_share, max_num_seqs=max(16, rows_in_flight * samples),
                    prefix_caching=prefix_caching, log_path=out.with_suffix(".engine.log"))
    with engine, out.open("a", encoding="utf-8") as good, rejected.open("a", encoding="utf-8") as bad:
        with ThreadPoolExecutor(max_workers=rows_in_flight) as ex:
            for n, (ok, rec) in enumerate(ex.map(one, todo), 1):
                (good if ok else bad).write(json.dumps(rec, ensure_ascii=False) + "\n")
                (good if ok else bad).flush()
                stats["accepted" if ok else "rejected"] += 1
                stats["samples"] += samples
                if n % 10 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)}: {stats['accepted']} accepted, {stats['rejected']} rejected, "
                          f"{(time.time() - started) / n:.1f} s per row", flush=True)
    print(f"done: {stats}", flush=True)
    return out


def summary(path: Path) -> dict[str, Any]:
    rows = read_jsonl(path) if path.exists() else []
    return {"rows": len(rows), "mean_score": round(sum(r["check"]["score"] for r in rows) / max(1, len(rows)), 4)}
