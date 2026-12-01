"""The arena's rules, read from its definition (arena.yaml), and the validators' prompt renderer."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import yaml

from .paths import ARENA_YAML, ENVELOPES_YAML, use_subnet

use_subnet()
from microtensor_subnet.validator.context import render_prompt as _render_prompt  # noqa: E402


@dataclass(frozen=True)
class Arena:
    id: str
    prompt: str  # the SLM prompt template the validators fill with {system} and {user}
    stop: tuple[str, ...]
    max_tokens: int  # max_tokens of every SLM call: the envelope's max output, not the item budget
    max_input_tokens: int
    headings: tuple[str, ...]
    pass_threshold: float
    min_output_tokens: int
    max_output_share: float
    max_output_tokens: int
    tokenizer: str
    tokenizer_revision: str
    base_model: str
    base_revision: str
    bases: tuple[str, ...]
    probe: dict[str, Any]
    conditions: dict[str, Any]
    # Envelope, as the spot check times it on the profile card (RTX 4090 for P1).
    short_input_tokens: int
    ttft_short_ms: float
    ttft_long_ms: float
    e2e_long_ms: float
    tpot_ms: float
    memory_gb: float
    profile: str = "P1"
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def render(self, system: str, user: str) -> str:
        """The exact prompt string a validator sends to /v1/completions."""
        return _render_prompt(self.prompt, {"system": system, "user": user})

    def budget(self, input_tokens: int) -> int:
        share = int(self.max_output_share * input_tokens)
        return min(self.max_output_tokens, max(self.min_output_tokens, share))

    @property
    def max_model_len(self) -> int:  # what the validators pass to vLLM --max-model-len
        return self.max_input_tokens + self.max_tokens

    def rule(self, name: str) -> dict[str, Any]:
        return next(r for r in self.conditions.get("rules", []) if r["name"] == name)

    @property
    def loop_params(self) -> dict[str, Any]:
        return dict(self.rule("no_looping").get("params") or {})


@lru_cache(maxsize=1)
def load_arena() -> Arena:
    raw = yaml.safe_load(ARENA_YAML.read_text(encoding="utf-8"))
    envelopes = yaml.safe_load(ENVELOPES_YAML.read_text(encoding="utf-8"))
    group = raw["envelope"]["group"]
    env = dict(envelopes["groups"][group])
    over = raw["envelope"].get("overrides") or {}
    long_base = env.get("long_input") or {}
    long_over = over.get("long_input") or {}
    grading, slm = raw["grading"], raw["slm"]
    return Arena(
        id=raw["id"],
        prompt=slm["prompt"],
        stop=tuple(slm["stop"]),
        max_tokens=int(over.get("max_output_tokens", env["max_output_tokens"])),
        max_input_tokens=int(over.get("max_input_tokens", env["max_input_tokens"])),
        headings=tuple(grading["headings"]),
        pass_threshold=float(grading["pass_threshold"]),
        min_output_tokens=int(grading["min_output_tokens"]),
        max_output_share=float(grading["max_output_share"]),
        max_output_tokens=int(grading["max_output_tokens"]),
        tokenizer=grading["tokenizer"],
        tokenizer_revision=grading["tokenizer_revision"],
        base_model=slm["reference"]["model"],
        base_revision=slm["reference"]["revision"],
        bases=tuple(slm["bases"]),
        probe=dict(raw["evaluation"]["probe"]),
        conditions=dict(raw.get("conditions") or {}),
        short_input_tokens=int(long_base.get("above_tokens", 32768)),
        ttft_short_ms=float(over.get("ttft_p95_ms", env["ttft_p95_ms"])),
        ttft_long_ms=float(long_over.get("ttft_p95_ms", long_base.get("ttft_p95_ms", 0))),
        e2e_long_ms=float(long_over.get("e2e_p95_ms", long_base.get("e2e_p95_ms", 0))),
        tpot_ms=float(over.get("tpot_p95_ms", env["tpot_p95_ms"])),
        memory_gb=float(env["memory_gb"]),
        profile=(raw["evaluation"].get("profiles") or ["P1"])[0],
        raw=raw,
    )
