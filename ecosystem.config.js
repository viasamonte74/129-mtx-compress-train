// pm2 jobs for the training pipeline. Each stage needs the GPU to itself (evaluation and GRPO start
// their own vLLM), except the probe model, which runs alongside: pm2 start probe-agent
// (defined in /workspace/ctx-compress-3b-120k/ecosystem.config.js).
//   pm2 start ecosystem.config.js --only mtx-sft      # Stage A, resumes from its last checkpoint
//   pm2 logs mtx-sft
// Edit the args (model folders, run names) before starting a later stage.
const env = { HF_HOME: "/workspace/.hf_home", PYTHONUNBUFFERED: "1",
              PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True" };
const job = (name, script, args, extra = {}) => ({
  name, script, args, cwd: "/workspace/mtx-train-model", interpreter: "/venv/main/bin/python",
  env, autorestart: false, ...extra,
});

module.exports = {
  apps: [
    // Stage A. Restarts after a crash and resumes (--resume), at most 5 times.
    job("mtx-sft", "scripts/train_sft.py", ["configs/sft.yaml", "--resume"],
        { autorestart: true, max_restarts: 5, restart_delay: 60000 }),
    job("mtx-export-sft", "scripts/export.py", ["--stage", "runs/sft-a/final", "--out", "mt_slm_sft-a"]),
    job("mtx-eval-sft", "scripts/evaluate.py", ["--model", "exports/mt_slm_sft-a", "--split", "val", "--limit", "200"]),
    // Stage B: sample the SFT model on unused labelled rows, keep the best, then retrain with them.
    job("mtx-rft", "scripts/rft_sample.py", ["--model", "exports/mt_slm_sft-a", "--round", "1", "--rows", "3000"]),
    // Stage C: GSPO on the arena reward (set `policy` in configs/grpo.yaml to the export to improve).
    job("mtx-grpo", "scripts/train_grpo.py", ["configs/grpo.yaml"]),
  ],
};
