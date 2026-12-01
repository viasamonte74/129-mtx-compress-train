# mtx-train-model

Fine-tunes `ibm-granite/granite-4.0-h-micro` (at `d5f01a3e`) into the specialist model for the Microtensor
`ctx_compress-3b-120k` arena (SN129 mainnet). The model reads a coding agent session of up to 122,880
tokens and writes the nine-heading compaction summary within the budget its instruction states.

Everything that decides a score runs the validators' own code from `/workspace/microtensor-subnet`
(prompt renderer, vLLM engine arguments and client, `compress.grade()`, the loop detector, the
provenance fingerprint, the SLM repository checks), so a local number means what it means in an epoch.

## How each requirement is met

| Requirement | Where it is handled |
|---|---|
| First token ≤ 4 s (≤ 32,768 input tokens), ≤ 25 s and end to end ≤ 75 s above; ≤ 20 ms per token; ≤ 24 GB | Fixed by the architecture, bf16 and the pinned engine, which fine-tuning cannot change. The export keeps the base's exact tensors, `config.json` and `generation_config.json` (checked byte for byte) and is never quantised or pruned. The baseline with the same architecture measured 5,457 ms first token p95 and 8.3 ms per token on the coordinator's RTX 4090. `scripts/evaluate.py` reports first token, per token and end to end p95 against the limits (on this GPU). |
| Output within the item budget (1,000 to 3,072 tokens; validators always send `max_tokens` 3072) | Training targets use at most 90% of their budget; the GSPO reward is negative over budget and falls off above 90%. Evaluation counts over-budget items. |
| Nine headings, nothing else (`headings` condition, ≤ 2 per epoch) | Targets pass the strict check; reward −0.5 on a format failure; evaluation reports it per 100 items. |
| No looping (`no_looping`, ≤ 2 per epoch) | The validators' loop detector in grading and reward (−1.0, truncated completions kept in the loss); evaluation reports it per 100 items. |
| Recall gain over the baseline, lower bound > 0 | Ranking metric `clean_recall` is the training signal in Stage B selection and Stage C reward; evaluation runs the baseline `microtensor-io/ctx_compress-e7528c49` on the same items and computes the paired lower bound as validators do. |
| Hallucination excess over the baseline ≤ 0.005 | Stage B keeps only summaries with no invented identifier; the reward squares (1 − h); evaluation computes the paired bound. |
| Not a copy (< 90% identical to the baseline) | Evaluation reports the overlap. |
| Eligible: beats the base model (paired lower bound > 0, clustered by family) | Evaluation runs the base model on the same items and uses the validators' `paired_lb`. |
| Exact token match in the spot check | Served exactly as validators serve it (`engine_command`, bf16, seed 0, temperature 0, one sequence). Evaluation counts low-confidence greedy tokens (p < 0.55), where a different card could flip a token. |
| Provenance (spectra of layer 5 attention ≥ 0.9 similar to the base) | `export.py` runs the validators' fingerprint against the base: similarity 1.0 on a test export. |
| Merged bf16 safetensors, required files, training record | `export.py` writes them and runs `check_slm_repo`, the shard index check and the format check. |
| Canaries | Training uses only the public dataset's train rows and teacher summaries of them, never released epoch items. |

## Method

Granite 4.0 H Micro is a hybrid: 36 Mamba-2 layers and 4 attention layers (5, 15, 25, 35) with no
position encoding. The Mamba mixers hold 29% of the weights and everything the model carries across a
120k-token session, so the method is built around them.

* **LoRA on every linear projection**, Mamba `in_proj`/`out_proj` included (all 40 layers reached).
  Attention-only LoRA would touch 4 of 40 layers. State-space dynamics (`A_log`, `D`, `dt_bias`,
  `conv1d`) stay frozen; `lora.train_dt_bias: true` also trains the step bias.
* **The `out_proj` fix.** In training mode transformers runs a fused Mamba kernel that reads
  `out_proj.weight` directly, so a LoRA adapter on `out_proj` is silently ignored (measured: output
  change exactly 0.0). `mtx.model.patch_fused_mamba()` routes training through the module path, which
  still uses the compiled kernels (`mamba_ssm` Triton chunk scan, `causal_conv1d`).
* **Loss on the summary only, logits only where needed.** `lm_head` runs on the ~3k positions that
  predict summary tokens, not on 122k session positions (~49 GB of logits in fp32). Verified equal to
  the standard masked loss.
* **Full-length training.** One session per micro-batch; the longest row (124,732 tokens) fits.
* **Speed (1.63x measured, `tests/bench_speed.py` on 11 real rows; the GPU is power-capped at
  300 W, so time is proportional to work).** (1) The fused `mamba_ssm` kernel, called without its
  out_proj so `out_proj` and its LoRA run as a module: 1.09x and less memory. (2) bf16 autocast for
  the adapter matmuls; PEFT otherwise casts every adapted layer's input to fp32: a further 1.35x.
  (3) Adaptive gradient checkpointing: memory per token is calibrated on the model at start-up
  (~370 KB checkpointed, ~100 KB per layer left uncheckpointed) and each row skips recomputation
  in as many layers as fit `memory_budget_gb`; an out-of-memory step is retried with a smaller
  budget, then with full checkpointing. Loss on the same row: 0.981 / 0.985 / 0.983 (A / fused /
  fused+bf16); out_proj adapter gradient, fused vs module path: cosine 0.998. No packing: the median row is ~30k
  tokens, so a row already fills a micro-batch, and packing a Mamba model needs sequence boundaries
  in the scan to avoid leaking state between rows. Length curriculum `long_last`: sessions over 32k
  tokens form the final phase.
* **Stage B, rejection-sampling self-distillation.** The model samples 8 summaries for each of ~26k
  labelled train rows the teacher never used; the best one that clears the dataset builder's bar,
  has no invented identifier, and passes the dataset audit becomes a training row.
* **Stage C, GSPO on the arena's reward** (TRL GRPOTrainer, sequence-level importance ratios in the
  policy loss, colocated vLLM). A fresh LoRA on the merged Stage A/B model. vLLM's Mamba kernels and
  the training kernels disagree by ~0.03-0.04 nats per token, so rollouts are corrected with
  token-level truncated importance sampling (cap 2). TRL's sequence-level correction multiplies the
  per-token ratios over the whole completion; over 1-3k summary tokens that measured a mean ratio of
  0.33 (down to 0.04) before any update, against 1.00 (0.43 to 1.72) per token.
* **Export.** Adapters are merged in fp32 and cast to bf16 per tensor. Small updates partly round away
  in bf16 (on a 3-step test, 82% of the update survived); the export reports
  `lora_delta_kept_after_bf16`, and evaluation always runs the export, never the adapter.

## Setup (done on this instance)

Added to `/venv/main` without changing any installed package (pinned to the existing versions, so
vLLM 0.32.0, the arena's engine, is untouched): `peft 0.22.0`, `trl 1.19.0`, `datasets 5.2.0`,
`liger-kernel 0.8.5`, and built from source for this GPU (sm_120, CUDA 13.0): `causal-conv1d 1.7.0`,
`mamba-ssm 2.3.1`. Models in `/workspace/models`: the base and the baseline.

```
python scripts/check_env.py           # packages, kernels, models, data, probe, GPU, token-id parity with vLLM
python tests/test_model.py            # out_proj fix, loss equality, gradients on all modules, longest row
python tests/bench_speed.py           # speed of each training option on real rows, with equality checks
bash scripts/smoke_test.sh            # every stage end to end on a few rows (~20 min), then cleans up
```

### Verified on this instance (2026-12-01)

| Check | Result |
|---|---|
| Training token ids vs vLLM's `/v1/completions` tokenisation | identical (7,090-token prompt) |
| Prompt and reply tokenised apart vs together | identical |
| Kernels bound | `mamba_ssm` Triton chunk scan, `causal_conv1d` CUDA |
| LoRA on `mamba.out_proj`, stock fused path vs with the fix | output change 0.0 vs > 0 |
| Summary-only loss vs standard masked loss | 1.003944 vs 1.003944 |
| Gradients | reach all 8 module kinds in all 40 layers |
| Longest row, 124,732 tokens, forward + backward | 33 s, 69.6 GB peak |
| SFT throughput, first version (module path, fp32 adapter inputs, full checkpointing) | ~4,450 tokens/s |
| SFT throughput, fused Mamba + bf16 adapters + adaptive checkpointing | 6,750-7,700 tokens/s on 30-63k-token steps, 70-72 GB peak |
| Export: validator repo checks, index, format, provenance | pass; fingerprint similarity 1.0 |
| Export merge | 466/466 tensors exactly `round_bf16(W + scale * B @ A)` or the base's |
| Evaluation through the validators' engine and client | works; smoke model first token p95 1.0 s (short) / 3.1 s (long), 5.6 ms per token on this GPU |
| Stage B sampling, gates, probe grading, audit, fragility | works; prefix caching works with this hybrid in vLLM 0.32 |
| Stage C GSPO with colocated vLLM and sleep mode | works; ~15 s per step on short prompts with 4 rollouts |
| SFT resume from a checkpoint | works |

The baseline, run on 4 validation items, wrote the strict nine headings on only 1: it looped to the
3,072 cap once, wrote two sections once, and copied `## Description` lines from the session once.
The `headings` and `no_looping` conditions allow 2 failures per 100 items, so format discipline is
where a submission can most easily fall out of the ranking.

The probe model for grading runs from the dataset project: `pm2 start probe-agent` (Qwen2.5-1.5B-Instruct
on :18100, 6 GB). Training needs the rest of the GPU; stop the 27B teacher (`supervisorctl stop vllm`
and check `nvidia-smi`) first.

## Pipeline

```
# Training data: one file, /workspace/dataset/train.jsonl (configs/sft.yaml data.train_file).
# It is merged from the audited part files in /workspace/dataset/parts; after adding or fixing a part:
python scripts/merge_dataset.py                    # writes train.jsonl and train.manifest.json

# Stage A: SFT on train.jsonl, 1 epoch, ~9.5 h here
python scripts/train_sft.py configs/sft.yaml                      # or: pm2 start ecosystem.config.js --only mtx-sft
python scripts/export.py --stage runs/sft-a/final --out mt_slm_sft-a
python scripts/evaluate.py --model exports/mt_slm_sft-a --split val --limit 200

# Stage B: self-distillation on unused labelled rows, then retrain from the base with them
python scripts/rft_sample.py --model exports/mt_slm_sft-a --round 1 --rows 3000
python scripts/train_sft.py configs/sft.yaml --set run_name=sft-b --set "data.extra_files=[data/rft-round1.jsonl]"
python scripts/export.py --stage runs/sft-b/final --out mt_slm_sft-b

# Stage C: GSPO on the arena reward (set policy: in configs/grpo.yaml)
python scripts/train_grpo.py configs/grpo.yaml --set policy=/workspace/mtx-train-model/exports/mt_slm_sft-b
python scripts/export.py --stage runs/grpo-a/final --merge-onto exports/mt_slm_sft-b --out mt_slm_grpo-a

# Choose on validation; run the final test split once, at the end
python scripts/evaluate.py --model exports/mt_slm_grpo-a --split val --limit 200
python scripts/evaluate.py --model exports/<chosen> --split test
```

`--resume` continues an SFT run from its last checkpoint. `--set key=value` overrides any config value.
Evaluation caches each model's outputs and grades in `runs/eval/<name>/<split>/`, so the baseline and
base model run once.

## Held-out data

The official dev split (1,363 rows, 87 families, none shared with the training rows) is split by
family exactly as `strategy.md` does (seed 508): 685 validation rows from 43 families, 678 test rows
from 44. A further 2% of training families is held out for a teacher-forced validation loss.

## Layout

| Path | What |
|---|---|
| `mtx/arena.py` | the arena's rules from `arena.yaml`, the validators' prompt renderer |
| `mtx/grading.py` | the validators' item score, ranking metric, loop and heading checks, probe agent |
| `mtx/data.py` | training rows, official labelled rows, held-out splits, cached token ids |
| `mtx/model.py` | loading with kernels, the `out_proj` fix, hybrid LoRA, summary-only loss |
| `mtx/sft.py` | Stage A trainer |
| `mtx/rft.py` | Stage B sampler and filter |
| `mtx/grpo.py` | Stage C reward and GSPO setup |
| `mtx/serve.py` | vLLM with the validators' engine arguments |
| `mtx/evaluate.py` | generation, grading, conditions, eligibility, latency |
| `mtx/export.py` | fp32 merge, submission repository, validator checks |
| `configs/` | stage configs |
| `runs/`, `exports/`, `data/` | training runs, exported models, Stage B rows |

## Caveats

* Latency is measured on this RTX PRO 6000, not the P1 RTX 4090 the spot check uses.
* Grading here runs the probe model's bf16 weights in vLLM on GPU; validators run the q8_0 GGUF in
  llama.cpp on CPU, so an occasional probe answer differs. Stage B therefore rejects fragile summaries.
* `/workspace` on this instance is not a persistent volume: copy exports and runs off the instance.
