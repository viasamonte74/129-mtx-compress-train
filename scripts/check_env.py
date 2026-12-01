"""Check this machine is ready to train and evaluate: packages, kernels, models, data, probe, GPU.

python scripts/check_env.py
"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    from mtx.paths import BASE_MODEL_DIR, BASELINE_DIR, OFFICIAL_DATA, PROBE_URL, SUBNET, TRAIN_FILE

    rows: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    for pkg, want in [("torch", None), ("transformers", None), ("vllm", "0.32.0"), ("peft", None),
                      ("trl", None), ("datasets", None), ("mamba_ssm", None), ("causal_conv1d", None)]:
        try:
            v = importlib.import_module(pkg).__version__
            add(f"package {pkg}", want is None or v == want, v + (f" (arena pins {want})" if want else ""))
        except Exception as exc:  # noqa: BLE001
            add(f"package {pkg}", False, f"{type(exc).__name__}: {exc}")
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        cap = torch.cuda.get_device_capability()
        add("GPU", True, f"{torch.cuda.get_device_name()} sm_{cap[0]}{cap[1]}, {free / 1e9:.0f} of {total / 1e9:.0f} GB free")
        add("GPU memory for training", free > 75e9, "the longest rows need ~70 GB with the default config")
    except Exception as exc:  # noqa: BLE001
        add("GPU", False, str(exc))
    try:
        from mtx.model import kernel_report, patch_fused_mamba

        patch_fused_mamba()
        report = kernel_report()
        add("Mamba kernels bound", "torch fallback" not in report.values(), json.dumps(report))
    except Exception as exc:  # noqa: BLE001
        add("Mamba kernels bound", False, str(exc))
    for name, path in [("base model", BASE_MODEL_DIR), ("baseline model", BASELINE_DIR)]:
        add(name, (path / "model.safetensors.index.json").exists(), str(path))
    add("validators' code", (SUBNET / "microtensor_subnet").is_dir(), str(SUBNET))
    add("official data", any(OFFICIAL_DATA.glob("dev-*.parquet")), str(OFFICIAL_DATA))
    try:
        from mtx.data import training_rows

        train = training_rows([TRAIN_FILE])
        add("training rows", bool(train), f"{len(train)} rows, unique ids, in {TRAIN_FILE}")
    except Exception as exc:  # noqa: BLE001
        train = []
        add("training rows", False, f"{TRAIN_FILE}: {exc}")
    try:
        import httpx

        model = httpx.get(PROBE_URL + "/models", timeout=5).json()["data"][0]["id"]
        add("probe model", True, f"{model} at {PROBE_URL}")
    except Exception:  # noqa: BLE001
        add("probe model", False, f"nothing at {PROBE_URL}: pm2 start probe-agent (evaluation, RFT and GRPO need it)")
    try:
        from tokenizers import Tokenizer
        from vllm.tokenizers import get_tokenizer  # type: ignore[attr-defined]
    except Exception:
        try:
            from vllm.transformers_utils.tokenizer import get_tokenizer  # type: ignore[no-redef]
        except Exception:
            get_tokenizer = None
    if get_tokenizer is not None and train:
        from mtx.arena import load_arena

        arena = load_arena()
        row = min(train, key=lambda r: r["input_tokens"])
        prompt = arena.render(row["messages"][0]["content"], row["messages"][1]["content"])
        ours = Tokenizer.from_file(str(BASE_MODEL_DIR / "tokenizer.json")).encode(prompt, add_special_tokens=False).ids
        theirs = get_tokenizer(str(BASE_MODEL_DIR)).encode(prompt)  # what vLLM's /v1/completions does
        add("training ids == vLLM prompt ids", ours == list(theirs), f"{len(ours)} tokens on {row['item_id']}")
    disk = shutil.disk_usage("/workspace")
    add("disk", disk.free > 30e9, f"{disk.free / 1e9:.0f} GB free (each export is 6.4 GB)")
    width = max(len(r[0]) for r in rows)
    for name, ok, detail in rows:
        print(f"{'ok ' if ok else 'NO '} {name:<{width}}  {detail}")
    return 0 if all(ok for _, ok, _ in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
