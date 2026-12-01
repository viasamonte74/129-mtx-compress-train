"""Merge an adapter into the base and write a submission-ready SLM repository, then check it.

The merge is done here, in fp32, on the base safetensors: W' = W + (alpha / r) * B @ A, cast back
to the base tensor's dtype. The output keeps the base checkpoint's exact tensor names, shapes,
dtypes and two-shard layout, and copies config.json, generation_config.json and the tokenizer
files byte for byte, so vLLM serves it with the same architecture, kernels and sampling defaults.

Checks run with the validators' own code: check_slm_repo (required files, training record,
parameter bounds, allowed base), the shard index, the weight format, and the provenance
fingerprint against the base (weights identical to the base count as a public checkpoint).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .arena import load_arena
from .data import read_jsonl
from .paths import BASE_MODEL_DIR, PROJECT, use_subnet

use_subnet()
from microtensor_subnet.artifact import params as subnet_params  # noqa: E402
from microtensor_subnet.artifact import validate as subnet_validate  # noqa: E402
from microtensor_subnet.validator import checks as subnet_checks  # noqa: E402
from microtensor_subnet.validator import provenance as subnet_provenance  # noqa: E402

COPIED = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "vocab.json", "merges.txt", "chat_template.jinja")
PREFIX = "base_model.model."


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def lora_deltas(adapter_dir: Path) -> dict[str, torch.Tensor]:
    """fp32 weight deltas, by base tensor name, from a PEFT LoRA adapter."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    deltas = {}
    for key, a in weights.items():
        if ".lora_A." not in key:
            continue
        b = weights[key.replace(".lora_A.", ".lora_B.")]
        name = key.split(".lora_A.")[0]
        name = name[len(PREFIX):] if name.startswith(PREFIX) else name
        deltas[name + ".weight"] = scale * (b.float() @ a.float())
    return deltas


def merged_state(base_dir: Path, stages: list[dict[str, Any]],
                 stats: dict[str, float] | None = None) -> dict[str, torch.Tensor]:
    """The base weights with each stage's adapter (and trained extra parameters) applied in order.
    A stage is {"adapter": dir, "extra": optional path to extra_params.pt}.

    `stats` receives how much of the LoRA update survives rounding to bf16: the projection of the
    stored change onto the intended change, <round(W + dW) - W, dW> / <dW, dW>. Small updates
    (|dW| near bf16's resolution of |W|) partly round away, so always evaluate the export itself.
    """
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())
    state: dict[str, torch.Tensor] = {}
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(str(base_dir / shard), "pt") as fh:
            for name in fh.keys():
                state[name] = fh.get_tensor(name)
    kept = intended = 0.0
    for stage in stages:
        deltas = lora_deltas(Path(stage["adapter"]))
        for name, delta in deltas.items():
            if name not in state:
                raise KeyError(f"adapter targets {name}, which the base does not have")
            if delta.shape != state[name].shape:
                raise ValueError(f"{name}: delta {tuple(delta.shape)} vs base {tuple(state[name].shape)}")
            old = state[name]
            state[name] = (old.float() + delta).to(old.dtype)
            kept += float(((state[name].float() - old.float()) * delta).sum())
            intended += float((delta * delta).sum())
    if stats is not None and intended:
        stats["lora_delta_kept_after_bf16"] = round(kept / intended, 4)
        if stage.get("extra"):
            for key, value in torch.load(stage["extra"], weights_only=False).items():
                name = key[len(PREFIX):] if key.startswith(PREFIX) else key
                state[name] = value.to(state[name].dtype)
    return state


def write_repo(out: Path, state: dict[str, torch.Tensor], base_dir: Path) -> None:
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    shards: dict[str, dict[str, torch.Tensor]] = {}
    for name, shard in index["weight_map"].items():
        shards.setdefault(shard, {})[name] = state[name].contiguous()
    if set(state) != set(index["weight_map"]):
        raise ValueError(f"tensor names differ from the base: {sorted(set(state) ^ set(index['weight_map']))[:5]}")
    for shard, tensors in shards.items():
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
    total = sum(t.numel() * t.element_size() for t in state.values())
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {**index.get("metadata", {}), "total_size": total}, "weight_map": index["weight_map"]},
        indent=2) + "\n")
    for name in COPIED:
        if (base_dir / name).exists():
            shutil.copyfile(base_dir / name, out / name)


def _sources(dataset_files: list[Path]) -> dict[str, Any]:
    files, teachers = [], Counter()
    for path in dataset_files:
        rows = read_jsonl(path)
        teachers.update((r.get("generation") or {}).get("model", "unknown") for r in rows)
        files.append({"file": path.name, "rows": len(rows), "sha256": sha256_file(path)})
    return {
        "datasets": [{"name": "microtensor-io/ctx-compress-3b-120k",
                      "url": "https://huggingface.co/datasets/microtensor-io/ctx-compress-3b-120k",
                      "use": "prompts, labels (facts, probes) and the official dev split for evaluation",
                      "licence": "see LICENSE.md in the dataset; each row names its licence"}],
        "generated": {"description": "summaries written by teacher models from the dataset's train "
                                     "prompts, graded with the validators' grader and audited",
                      "teachers": dict(teachers), "files": files},
        "excluded": "no released epoch items (canaries), no dev rows in training",
    }


def build(out: Path, stages: list[dict[str, Any]], *, runs: list[Path], dataset_files: list[Path],
          eval_report: dict[str, Any] | None = None, merge_onto: Path = BASE_MODEL_DIR,
          base_dir: Path = BASE_MODEL_DIR) -> dict[str, Any]:
    """Merge `stages` onto `merge_onto` (the official base, or the export an adapter was trained on,
    e.g. the SFT export for a GRPO adapter) and check the result against the official `base_dir`."""
    arena = load_arena()
    started = time.time()
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    merge_stats: dict[str, float] = {}
    state = merged_state(merge_onto, stages, merge_stats)
    write_repo(tmp, state, merge_onto)
    del state
    for name in COPIED:  # config and tokenizer always come from the official base
        if (base_dir / name).exists():
            shutil.copyfile(base_dir / name, tmp / name)

    training = tmp / "training"
    (training / "data").mkdir(parents=True)
    recipe = {"base_model": arena.base_model, "base_revision": arena.base_revision, "arena": arena.id,
              "method": "LoRA on every linear projection (Mamba in/out, attention, shared MLP), merged in fp32 into bf16",
              "merged_onto": str(merge_onto),
              "stages": [{"adapter": str(s["adapter"]), **{k: v for k, v in s.items() if k not in ("adapter",)}}
                         for s in stages]}
    if merge_onto != base_dir and (merge_onto / "training" / "recipe.json").exists():
        recipe["earlier"] = json.loads((merge_onto / "training" / "recipe.json").read_text())
        for prior in (merge_onto / "training" / "runs").glob("*"):
            if prior.is_dir() and not (training / "runs" / prior.name).exists():
                shutil.copytree(prior, training / "runs" / prior.name)
    for run in runs:
        cfg = run / "config.yaml"
        if cfg.exists():
            recipe.setdefault("configs", {})[run.name] = cfg.read_text()
        dest = training / "runs" / run.name
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.jsonl", "config.yaml", "coverage.json", "summary.json"):
            if (run / name).exists():
                shutil.copyfile(run / name, dest / name)
    (training / "recipe.json").write_text(json.dumps(recipe, indent=1) + "\n")
    (training / "data" / "sources.json").write_text(json.dumps(_sources(dataset_files), indent=1) + "\n")
    apache = (PROJECT / "mtx" / "APACHE-2.0.txt").read_text()
    (tmp / "LICENSE").write_text(
        "Licensed under the Microtensor submission terms: https://www.microtensor.cloud/terms\n\n"
        f"Derived from {arena.base_model} (revision {arena.base_revision}), which IBM licenses under "
        "the Apache License, Version 2.0, reproduced below.\n\n" + apache)
    results = ""
    if eval_report:
        keys = ("n", "rank_clean_recall", "pass_rate", "mean_item_score", "recall", "hallucination",
                "continuation", "looped", "headings_missed", "over_budget")
        results = "\n## Held-out results\n\n| Metric | Value |\n|---|---|\n" + "".join(
            f"| {k} | {eval_report.get(k)} |\n" for k in keys) + "\nOn the official dev split, held out by family.\n"
    (tmp / "README.md").write_text(f"""---
license: other
license_name: microtensor-submission
license_link: https://www.microtensor.cloud/terms
base_model: {arena.base_model}
tags:
- microtensor
- {arena.id}
---

# {out.name}

A specialised model for the Microtensor `{arena.id}` arena (agent session compaction): it reads a
coding agent session of up to {arena.max_input_tokens:,} tokens and writes the nine heading compaction summary
within the budget its instruction states.

| Field | Value |
|---|---|
| Base model | `{arena.base_model}` at `{arena.base_revision[:12]}` (Apache 2.0) |
| Method | LoRA on every linear projection (Mamba in/out, attention, shared MLP), merged in fp32 into bf16 |
| Architecture, config, tokenizer | unchanged from the base |
| Training record | `training/` |
{results}""")

    for shard in tmp.glob("*.safetensors"):
        shard.chmod(0o644)
    report = check(tmp, base_dir)
    report.update(merge_stats)
    report["seconds"] = round(time.time() - started, 1)
    (tmp / "training" / "export_report.json").write_text(json.dumps(report, indent=1) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return report


def check(repo: Path, base_dir: Path = BASE_MODEL_DIR) -> dict[str, Any]:
    arena = load_arena()
    findings = subnet_validate.check_slm_repo(repo, None, allowed_bases=arena.bases)
    base_shards = sorted(base_dir.glob("model-*.safetensors"))
    public = ["sha256:" + sha256_file(p) for p in base_shards]
    prov = subnet_provenance.check(repo, base_dirs={arena.base_model: base_dir}, known_public=public)
    same_tensors = True
    for shard in base_shards:
        with safe_open(str(shard), "pt") as a, safe_open(str(repo / shard.name), "pt") as b:
            for name in a.keys():
                sa, sb = a.get_slice(name), b.get_slice(name)
                same_tensors &= sa.get_shape() == sb.get_shape() and sa.get_dtype() == sb.get_dtype()
    files = {p.name: subnet_validate.sha256_of(p) for p in sorted(repo.glob("*.safetensors"))}
    report = {
        "problems": findings.problems,
        "notes": findings.notes,
        "index_problem": subnet_params.index_problem(repo) or None,
        "weight_format": subnet_checks.weight_format(repo),
        "parameters": subnet_params.model_parameters(repo),
        "config_identical_to_base": (repo / "config.json").read_bytes() == (base_dir / "config.json").read_bytes(),
        "generation_config_identical": (repo / "generation_config.json").read_bytes()
        == (base_dir / "generation_config.json").read_bytes(),
        "tensors_match_base_layout": same_tensors,
        "provenance": prov,
        "weights_sha256": subnet_validate.weights_sha256(files),
    }
    report["ok"] = (not report["problems"] and not report["index_problem"] and report["config_identical_to_base"]
                    and report["tensors_match_base_layout"] and bool(prov.get("passed")))
    return report
