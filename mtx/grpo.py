"""Stage C: RL on the arena's own reward with GSPO (TRL GRPOTrainer, sequence-level ratios).

The policy is the merged Stage A/B export plus a fresh LoRA on every linear projection, loaded
through mtx.model (fused Mamba path off, so out_proj adapters work). Rollouts come from vLLM
colocated on the same GPU (sleep mode frees it during the update); TRL's vLLM importance-sampling
correction, per token and truncated at 2 (TIS), handles the logprob gap between vLLM's Mamba kernels
and the training kernels (measured ~0.03 nats per token on a smoke run).

Reward per completion, from the validators' grader on the item's labels:
  -1.0  looped (the `no_looping` condition) or ran to max_tokens
  -0.5  fails the format gate or exceeds the item's budget (both score 0 in the epoch)
  else  (1 - h)^2 * (w_recall * recall + w_cont * continuation) * margin
where margin falls linearly from 1 to 0.5 as the output goes from `margin_share` to 100% of the
budget. Recall is weighted above continuation because clean recall decides rank; the squared
hallucination term reflects the hallucination-excess condition against the baseline.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .arena import load_arena
from .grading import Grader, Probe
from .paths import PROBE_URL, RUNS


class ArenaReward:
    __name__ = "arena_reward"

    def __init__(self, grader: Grader, *, w_recall: float = 0.7, w_cont: float = 0.3,
                 margin_share: float = 0.9, workers: int = 8):
        self.grader, self.w_recall, self.w_cont = grader, w_recall, w_cont
        self.margin_share, self.workers = margin_share, workers

    def score(self, text: str, row: dict, n_tokens: int) -> float:
        g = self.grader.grade(text, row, completion_tokens=n_tokens)
        if g.looped:
            return -1.0
        if not g.valid or not g.within_budget:
            return -0.5
        cont = g.continuation if g.continuation is not None else 0.0
        value = (1 - g.hallucination) ** 2 * (self.w_recall * g.recall + self.w_cont * cont)
        use = g.output_tokens / g.budget
        if use > self.margin_share:
            value *= 1 - 0.5 * (use - self.margin_share) / (1 - self.margin_share)
        return float(value)

    def __call__(self, prompts, completions, completion_ids=None, row=None, **kwargs) -> list[float]:
        rows = [json.loads(r) for r in row]
        ids = completion_ids or [[] for _ in completions]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda x: self.score(x[0], x[1], len(x[2])), zip(completions, rows, ids)))


def prompt_dataset(rows: list[dict], max_prompt_tokens: int, limit: int | None):
    from datasets import Dataset

    arena = load_arena()
    keep = [r for r in rows if r["input_tokens"] <= max_prompt_tokens][: limit or None]
    return Dataset.from_list([{
        "prompt": arena.render(r["messages"][0]["content"], r["messages"][1]["content"]),
        "row": json.dumps({k: r[k] for k in ("item_id", "family", "input_tokens", "budget_tokens",
                                             "facts", "probes", "messages")}, ensure_ascii=False),
    } for r in keep])


def train(cfg: dict[str, Any], *, max_steps: int | None = None) -> Path:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from .model import add_lora, kernel_report, load_base, lora_coverage
    from .rft import unused_rows

    arena = load_arena()
    run = RUNS / cfg["run_name"]
    run.mkdir(parents=True, exist_ok=True)
    import yaml

    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    d, lc, t, rw = cfg["data"], cfg["lora"], cfg["train"], cfg.get("reward", {})
    policy_dir = cfg["policy"]
    rows = unused_rows(f"grpo|{cfg['run_name']}", [Path(p) for p in d.get("exclude_files", [])])
    dataset = prompt_dataset(rows, int(d.get("max_prompt_tokens", arena.max_input_tokens)), d.get("rows"))
    print(f"{len(dataset)} prompts (input <= {d.get('max_prompt_tokens')} tokens)", flush=True)

    tok = Tokenizer.from_file(str(Path(policy_dir) / "tokenizer.json"))
    grader = Grader(arena, lambda s: tok.encode(s, add_special_tokens=False).ids, Probe(cfg.get("probe_url", PROBE_URL)))
    reward = ArenaReward(grader, w_recall=float(rw.get("w_recall", 0.7)), w_cont=float(rw.get("w_cont", 0.3)),
                         margin_share=float(rw.get("margin_share", 0.9)))

    model = load_base(policy_dir)
    model = add_lora(model, r=int(lc["r"]), alpha=int(lc["alpha"]), dropout=float(lc.get("dropout", 0.0)),
                     gradient_checkpointing=False)
    (run / "coverage.json").write_text(json.dumps({"kernels": kernel_report(), **lora_coverage(model)}, indent=1))
    processing = AutoTokenizer.from_pretrained(policy_dir)
    processing.padding_side = "left"

    g = int(t["num_generations"])
    args = GRPOConfig(
        output_dir=str(run),
        learning_rate=float(t["lr"]),
        lr_scheduler_type=t.get("schedule", "constant_with_warmup"),
        warmup_steps=int(t.get("warmup_steps", 5)),
        max_steps=int(max_steps or t["max_steps"]),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=g * int(t.get("prompts_per_step", 1)),
        steps_per_generation=g * int(t.get("prompts_per_step", 1)),
        num_generations=g,
        max_completion_length=int(t.get("max_completion_length", arena.max_tokens)),
        temperature=float(t.get("temperature", 1.0)),
        top_p=float(t.get("top_p", 1.0)),
        beta=0.0,
        loss_type=t.get("loss_type", "dapo"),
        importance_sampling_level="sequence",  # GSPO
        epsilon=float(t.get("epsilon", 3e-4)),
        epsilon_high=float(t.get("epsilon_high", 4e-4)),
        scale_rewards=t.get("scale_rewards", "group"),
        mask_truncated_completions=False,  # truncated = looped: keep them, with their negative reward
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=float(t.get("vllm_gpu_share", 0.3)),
        vllm_max_model_length=arena.max_model_len,
        vllm_enable_sleep_mode=bool(t.get("vllm_sleep", True)),
        vllm_importance_sampling_correction=True,
        # Token level: TRL's sequence modes multiply the per-token ratios over the whole completion
        # (no length normalisation), and over 1-3k summary tokens a small kernel gap compounds.
        vllm_importance_sampling_mode=t.get("is_mode", "token_truncate"),
        vllm_importance_sampling_clip_max=float(t.get("is_clip_max", 2.0)),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        max_grad_norm=float(t.get("max_grad_norm", 1.0)),
        logging_steps=1,
        save_steps=int(t.get("save_every", 25)),
        save_total_limit=int(t.get("keep_checkpoints", 3)),
        report_to="none",
        seed=int(t.get("seed", 508)),
    )
    trainer = GRPOTrainer(model=model, reward_funcs=[reward], args=args, train_dataset=dataset,
                          processing_class=processing)
    trainer.train(resume_from_checkpoint=bool(cfg.get("resume")) or None)
    final = run / "final"
    trainer.model.save_pretrained(final)
    with (run / "metrics.jsonl").open("w") as fh:
        for rec in trainer.state.log_history:
            fh.write(json.dumps(rec) + "\n")
    print(f"done: adapter in {final}", flush=True)
    return final
