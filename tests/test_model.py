"""GPU checks of the training path on the real base model. Run: python tests/test_model.py

1. LoRA on mamba.out_proj changes the output only with the fused-path fix (the fix is needed).
2. summary_loss() equals the standard full-logits loss with the prompt masked.
3. Gradients reach the LoRA weights of every targeted module kind.
4. A forward and backward pass at the longest training row fits, with its time and peak memory.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtx.arena import load_arena  # noqa: E402
from mtx.data import Tokens, training_rows  # noqa: E402
from mtx.model import (add_lora, kernel_report, load_base, lora_coverage, modeling, summary_loss,  # noqa: E402
                       use_fused_mamba)
from mtx.paths import BASE_MODEL_DIR, RUNS, TRAIN_FILE  # noqa: E402


def main() -> int:
    results: dict = {}
    arena = load_arena()
    rows = training_rows([TRAIN_FILE])
    tokens = Tokens(BASE_MODEL_DIR / "tokenizer.json", arena, RUNS / "cache")
    by_len = sorted(rows, key=lambda r: r["input_tokens"])
    short, longest = by_len[0], by_len[-1]
    enc_short, enc_long = tokens.build([short])[0], tokens.build([longest])[0]

    # Tokenising the prompt and the reply apart gives the same ids as tokenising them together.
    joint = tokens.encode(arena.render(short["messages"][0]["content"], short["messages"][1]["content"])
                          + short["messages"][2]["content"])
    results["split_tokenisation_matches_joint"] = joint == list(enc_short.prompt) + list(enc_short.target[:-1])

    model = load_base(str(BASE_MODEL_DIR))
    model = add_lora(model, r=16, alpha=16, gradient_checkpointing=False)
    results["kernels"] = kernel_report()
    results["coverage"] = lora_coverage(model)
    dev = next(model.parameters()).device
    prompt = torch.as_tensor(enc_short.prompt, device=dev, dtype=torch.long)
    target = torch.as_tensor(enc_short.target, device=dev, dtype=torch.long)

    # 1. out_proj LoRA with and without the fix, in training mode (the fused path is train-only).
    m = modeling()
    patched = m.mamba2_split_conv1d_scan_combined
    lora_b = model.base_model.model.model.layers[0].mamba.out_proj.lora_B["default"].weight
    ids = prompt[:2048].unsqueeze(0)
    model.train()
    with torch.no_grad():
        def last_hidden():
            return model(input_ids=ids, logits_to_keep=1).logits.float()
        # Compare within one code path: the fused and unfused kernels differ slightly in bf16.
        fix_zero = last_hidden()
        lora_b.normal_(0, 0.5)
        fix_set = last_hidden()
        use_fused_mamba(False)  # transformers' own forward ...
        m.mamba2_split_conv1d_scan_combined = m._mtx_stock_fused  # ... with its stock fused call
        stock_set = last_hidden()
        lora_b.zero_()
        stock_zero = last_hidden()
        m.mamba2_split_conv1d_scan_combined = patched
        use_fused_mamba(True)  # back to the LoRA-safe fused path
    results["out_proj_lora_changes_output_with_fix"] = bool((fix_set - fix_zero).abs().max() > 1e-3)
    results["out_proj_lora_changes_output_stock_fused"] = bool((stock_set - stock_zero).abs().max() > 1e-3)

    # 2. summary-only loss against the standard loss with prompt labels masked.
    with torch.no_grad():
        mine, count = summary_loss(model, prompt, target)
        ids2 = torch.cat([prompt, target]).unsqueeze(0)
        labels = ids2.clone()
        labels[:, : prompt.numel()] = -100
        ref = model(input_ids=ids2, labels=labels).loss.float()
    results["summary_loss"] = round((mine / count).item(), 6)
    results["standard_loss"] = round(ref.item(), 6)
    results["loss_matches"] = abs((mine / count).item() - ref.item()) < 2e-3 * max(1.0, ref.item())

    # 3. gradients on LoRA B of each module kind (B starts at zero, so A gets none on step one).
    model.zero_grad(set_to_none=True)
    loss, count = summary_loss(model, prompt, target)
    (loss / count).backward()
    kinds = {}
    for name, p in model.named_parameters():
        if "lora_B" in name and p.grad is not None:
            kind = name.split(".lora_B")[0].rsplit(".", 2)[-2:]
            key = ".".join(kind)
            kinds[key] = kinds.get(key, 0.0) + float(p.grad.float().norm())
    results["lora_B_grad_norm_by_module"] = {k: round(v, 5) for k, v in sorted(kinds.items())}
    results["all_module_kinds_get_gradients"] = len(kinds) == 8 and all(v > 0 for v in kinds.values())

    # 4. the longest row, with gradient checkpointing, as training runs it.
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t = time.time()
    p_long = torch.as_tensor(enc_long.prompt, device=dev, dtype=torch.long)
    t_long = torch.as_tensor(enc_long.target, device=dev, dtype=torch.long)
    loss, count = summary_loss(model, p_long, t_long)
    (loss / count).backward()
    torch.cuda.synchronize()
    results["longest_row"] = {"item_id": longest["item_id"], "tokens": enc_long.length,
                              "seconds_fwd_bwd": round(time.time() - t, 1),
                              "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                              "loss": round((loss / count).item(), 4)}
    print(json.dumps(results, indent=1))
    ok = (results["split_tokenisation_matches_joint"] and results["out_proj_lora_changes_output_with_fix"]
          and results["loss_matches"] and results["all_module_kinds_get_gradients"])
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
