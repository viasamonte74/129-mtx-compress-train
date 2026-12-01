#!/bin/bash
# End-to-end smoke test (~20 min, needs the GPU and the probe model):
# environment -> model checks -> 3 SFT steps -> export + validator checks -> exact-merge check ->
# evaluation on 4 items (model, baseline, base) -> 3 GSPO steps. Removes its artifacts at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/venv/main/bin/python
rm -rf runs/smoke-sft runs/smoke-grpo exports/smoke-sft runs/eval/smoke-sft
$PY scripts/check_env.py
$PY tests/test_model.py
$PY scripts/train_sft.py configs/sft.yaml --limit-rows 24 --max-steps 3 --set run_name=smoke-sft \
  --set train.grad_accum=4 --set train.eval_every=2 --set train.save_every=2 --set train.val_rows=4
$PY scripts/export.py --stage runs/smoke-sft/final --out smoke-sft
$PY tests/test_export.py runs/smoke-sft/final exports/smoke-sft
$PY scripts/evaluate.py --model exports/smoke-sft --split val --limit 4
$PY scripts/train_grpo.py configs/grpo.yaml --max-steps 3 --set run_name=smoke-grpo \
  --set policy="$PWD/exports/smoke-sft" --set data.max_prompt_tokens=9000 --set data.rows=6 \
  --set "data.exclude_files=[]" --set train.num_generations=4 --set train.max_completion_length=1024 \
  --set train.save_every=1000 --set train.vllm_gpu_share=0.25
rm -rf runs/smoke-sft runs/smoke-grpo exports/smoke-sft runs/eval/smoke-sft
echo "SMOKE TEST PASSED"
