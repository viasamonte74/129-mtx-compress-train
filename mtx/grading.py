"""Grade a summary exactly as validators do, plus everything the ranking conditions look at.

The item score is the validators' own compress.grade(); the ranking metric (clean recall), the loop
rule and the headings rule are computed with the same functions validators call in
microtensor_subnet.validator.compress_metrics. The probe agent is the validators' request body
against an OpenAI-compatible server running the probe model's weights (pm2 `probe-agent`).
"""
from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from .arena import Arena
from .paths import PROBE_URL, SUBNET, use_subnet

use_subnet()
from microtensor_subnet.scoring import loops  # noqa: E402
from microtensor_subnet.validator import compress  # noqa: E402


def _probe_prompt() -> str:
    path = SUBNET / "microtensor_subnet" / "validator" / "sandbox" / "judge.py"
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = [node.target] if isinstance(node, ast.AnnAssign) else getattr(node, "targets", [])
        if any(getattr(t, "id", None) == "PROMPT" for t in targets):
            return ast.literal_eval(node.value)
    raise KeyError("PROMPT not found in judge.py")


class Probe:
    """The validators' probe agent (judge.ProbeAgent._ask), against an OpenAI-compatible server."""

    def __init__(self, url: str = PROBE_URL, max_tokens: int = 64, workers: int = 8):
        self.url = url.rstrip("/")
        self.max_tokens = max_tokens
        self.workers = workers
        self.prompt = _probe_prompt()
        self.http = httpx.Client(timeout=120)
        self.model = self.http.get(f"{self.url}/models").json()["data"][0]["id"]

    def _ask(self, summary: str, question: str) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": f"<summary>\n{summary}\n</summary>\n\nQuestion: {question}"},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        try:
            response = self.http.post(f"{self.url}/chat/completions", json=body)
            response.raise_for_status()
            choices = response.json().get("choices") or []
        except (httpx.HTTPError, ValueError):
            return ""
        return str(((choices[0] or {}).get("message") or {}).get("content") or "") if choices else ""

    def answer(self, summary: str, questions: Sequence[str]) -> list[str]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda q: self._ask(summary, q), questions))


@dataclass
class ItemGrade:
    score: float  # the official item score (0 when the format gate or the budget fails)
    passed: bool  # score >= pass threshold
    reason: str
    valid: bool  # the format gate in grade(): all nine headings, in order, first
    headings_ok: bool  # the stricter `headings` condition: no other '## ' line anywhere
    within_budget: bool
    output_tokens: int
    budget: int
    recall: float
    hallucination: float
    continuation: float | None  # None when no probe was asked (no probe server, or gated out)
    clean_recall: float  # the ranking metric, per item: recall x (1 - hallucination), ungated
    looped: bool  # the `no_looping` condition's check for this item
    loop_reasons: list[str] = field(default_factory=list)
    missed_facts: list[str] = field(default_factory=list)
    invented: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Grader:
    def __init__(self, arena: Arena, encode: Callable[[str], list[int]], probe: Probe | None = None):
        self.arena = arena
        self.encode = encode
        self.probe = probe

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def _judge(self) -> compress.Judge:
        a = self.arena
        answer = self.probe.answer if self.probe else (lambda summary, questions: [""] * len(questions))
        return compress.Judge(
            count_tokens=self.count,
            answer=answer,
            pass_threshold=a.pass_threshold,
            min_output_tokens=a.min_output_tokens,
            max_output_share=a.max_output_share,
            max_output_tokens=a.max_output_tokens,
            headings=a.headings,
            encode=self.encode,
        )

    def loop_reasons(self, text: str, completion_tokens: int | None = None) -> list[str]:
        """compress_metrics.loop_reasons(): the validators' `no_looping` check of one output."""
        p = self.arena.loop_params
        reasons = loops.looped(
            self.encode(compress.text_of(text)),
            cap=int(p["cap"]),
            size=int(p["ngram"]),
            max_repetition=float(p["max_repetition"]),
            tail=int(p["tail"]),
            max_period=int(p["max_period"]),
            min_repeats=int(p["min_repeats"]),
        )
        cap = int(p["cap"])
        if "cap" not in reasons and cap and int(completion_tokens or 0) >= cap:
            reasons.insert(0, "cap")
        return reasons

    def grade(self, text: str, row: Mapping[str, Any], completion_tokens: int | None = None,
              ask_probe: bool = True) -> ItemGrade:
        a = self.arena
        system, session = row["messages"][0]["content"], row["messages"][1]["content"]
        label = {k: row[k] for k in ("facts", "probes", "input_tokens", "budget_tokens")}
        raw = compress.text_of(text)
        stripped = raw.strip()
        valid = compress.sections(raw, a.headings) is not None
        budget = int(row["budget_tokens"]) or a.budget(int(row["input_tokens"]))
        spent = self.count(raw)
        within = spent <= budget
        recall = compress.recall(stripped, row["facts"])
        invented_share = compress.hallucination(stripped, session)
        use_probe = bool(ask_probe and self.probe and valid and within and row["probes"])
        if use_probe:
            verdict = compress.grade(raw, label, {"system": system, "user": session}, self._judge())
            score, passed, reason = verdict.score, verdict.success, verdict.reason
            continuation = round(score / (1 - invented_share) * 2 - recall, 6) if invented_share < 1 else 0.0
        else:
            continuation = None
            if not valid:
                score, reason = 0.0, "the nine headings are not all present, in order, first"
            elif not within:
                score, reason = 0.0, f"{spent} output tokens, over {budget}"
            else:  # no probe: the score if every probe were missed, a lower bound
                score = (1 - invented_share) * 0.5 * recall
                reason = f"recall {recall:.2f}, invented {invented_share:.2f}, continuation not asked"
            passed = score >= a.pass_threshold
        haystack, session_norm = compress.normalise(stripped), compress.normalise(session)
        reasons = self.loop_reasons(raw, completion_tokens)
        return ItemGrade(
            score=round(float(score), 6),
            passed=bool(passed),
            reason=reason,
            valid=valid,
            headings_ok=compress.headings_valid(raw, a.headings),
            within_budget=within,
            output_tokens=spent,
            budget=budget,
            recall=round(recall, 6),
            hallucination=round(invented_share, 6),
            continuation=continuation,
            clean_recall=round(recall * (1 - invented_share), 6),
            looped=bool(reasons),
            loop_reasons=reasons,
            missed_facts=[f["value"] for f in row["facts"]
                          if not any(compress.mentioned(haystack, x) for x in f.get("aliases") or [])],
            invented=sorted(n for n in compress.identifiers(stripped)
                            if not compress.mentioned(session_norm, n, loose=True)),
        )
