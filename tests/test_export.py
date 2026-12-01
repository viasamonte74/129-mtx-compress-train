"""The export is exactly round_to_bf16(W + scale * B @ A) for every adapted tensor, and every other
tensor is the base's, bit for bit. Also reports how far the served (merged bf16) model is from
base + adapter, which bf16 rounding causes when the update is small.

python tests/test_export.py runs/smoke-sft/final exports/smoke-sft
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtx.export import lora_deltas  # noqa: E402
from mtx.model import load_base  # noqa: E402
from mtx.paths import BASE_MODEL_DIR  # noqa: E402


def main(adapter: str, repo: str) -> int:
    deltas = lora_deltas(Path(adapter))
    index = json.loads((BASE_MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    exact = checked = 0
    for name, shard in index.items():
        with safe_open(str(BASE_MODEL_DIR / shard), "pt") as a, safe_open(str(Path(repo) / shard), "pt") as b:
            w, m = a.get_tensor(name), b.get_tensor(name)
        want = (w.float() + deltas[name]).to(w.dtype) if name in deltas else w
        exact += torch.equal(want, m)
        checked += 1
    print(f"{exact}/{checked} tensors exactly as expected ({len(deltas)} adapted)")

    from peft import PeftModel

    torch.manual_seed(0)
    ids = torch.randint(0, 100000, (1, 4096), device="cuda")
    model = PeftModel.from_pretrained(load_base(str(BASE_MODEL_DIR), train=False), adapter).eval()
    with torch.no_grad():
        a = model(input_ids=ids, logits_to_keep=256).logits.float()
        with model.disable_adapter():
            base = model(input_ids=ids, logits_to_keep=256).logits.float()
    del model
    torch.cuda.empty_cache()
    merged = load_base(repo, train=False).eval()
    with torch.no_grad():
        b = merged(input_ids=ids, logits_to_keep=256).logits.float()
    print(f"info: adapter effect on logits {(a - base).abs().max().item():.4f} | merged bf16 vs base+adapter "
          f"{(a - b).abs().max().item():.4f} | same argmax {(a.argmax(-1) == b.argmax(-1)).float().mean().item():.1%}")
    ok = exact == checked
    print("MERGE EXACT" if ok else "MERGE WRONG")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
