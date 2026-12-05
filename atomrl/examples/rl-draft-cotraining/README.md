# RL draft co-training reproducibility package

> 中文版：[README_cn.md](README_cn.md)

This package reproduces the matched autoregressive (AR) and online DSpark
co-training experiment for Qwen3-8B. It includes immutable run inputs,
provenance capture, offline log analysis, retrospective W&B upload, and the
verified result record. Raw logs, checkpoints, models, and data are excluded.

## Experiment

The paper-aligned arms use BF16 Qwen3-8B (non-Base), GRPO, 4K input / 16K
output (20K total), 32 prompts × 16 generations = 512 responses, eight FSDP2
actor workers, and eight colocated ATOM TP1 replicas. Policy LR is 1e-6 with
five warmup steps and weight decay 0.1. Sampling uses temperature 1 and top-p
1. AIME evaluates all existing 960 rows at completed steps 5 and 10.

The DSpark arm adds the official `deepseek-ai/dspark_qwen3_8b_block7` draft,
LR 3e-5, 64 anchors, weight decay 0.01, and loss weight 1. The AR and DSpark
paper configs otherwise match; both use level-2 sleep. The fixed-prompts32 run
repeats the same 32 unique prepared prompts to isolate acceptance progression.

## Files

- `configs/paper_aligned_{ar,dspark}_bf16.yaml`: matched formal arms.
- `configs/fixed_prompts32_acceptance_bf16.yaml`: repeated unique-prompt check.
- `configs/exploratory_release_4k_*.yaml`: earlier 4K reconstruction, clearly
  exploratory and not interchangeable with the paper-aligned run.
- `scripts/prepare_data.sh`: pinned Qwen3-8B, official DSpark, DAPO-Math-17k,
  AIME-2024, and idempotent 4096-token filtering.
- `scripts/run_benchmark.sh`: smoke/full launch with preserved log, config,
  commit, environment, and hashes.
- `scripts/summarize.py`: callback-scalar parsing and JSON/Markdown summaries.
- `scripts/upload_wandb.py`: offline scalar replay and raw-log artifact upload.
- `results/verified_summary.{md,json}`: checked-in verified measurements.
- `results/provenance.json`: full hashes, byte counts, source paths, commits,
  execution environment, W&B run IDs, and summary commands.

## Reproduce

Run from `atomrl/`:

```bash
export DATA_ROOT=/data/atomrl-draft
bash examples/rl-draft-cotraining/scripts/prepare_data.sh

bash examples/rl-draft-cotraining/scripts/run_benchmark.sh ar full
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh dspark full
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh fixed-prompts32 full
```

Use `smoke` instead of `full` for one update with validation disabled. Each
invocation creates a unique UTC run directory and never overwrites an earlier
log or result. No script accepts credentials as arguments.

Summarize a matched pair:

```bash
python examples/rl-draft-cotraining/scripts/summarize.py \
  --ar-log examples/rl-draft-cotraining/logs/<ar-run>/trainer.log \
  --dspark-log examples/rl-draft-cotraining/logs/<ds-run>/trainer.log \
  --expected-steps 10 --validation-steps 5,10 \
  --output-json examples/rl-draft-cotraining/results/runs/summary.json \
  --output-md examples/rl-draft-cotraining/results/runs/summary.md
```

The parser retains every finite callback `key=value` scalar per step. It
reports all-step, steady steps 2–6, and core-without-validation wall ratios;
pooled E2E and rollout ms/token ratios; acceptance; AIME; memory; KL; and all
raw scalar series.

For W&B, set `WANDB_API_KEY` only in the environment and run:

```bash
python examples/rl-draft-cotraining/scripts/upload_wandb.py \
  --project <project> --group <group> --name <name> \
  --log <trainer.log> --config <config.yaml> --summary <summary.json> \
  --metadata <training-metadata.json> [--run-id <existing-run-id>]
```

Every callback scalar is uploaded at its original step. With `--metadata`, the
uploader verifies the training-time config/log hashes and attaches the config,
log, summary, and metadata. Without it, training provenance is explicitly
unknown and the current checkout is labeled only as the upload environment.
See [logs/README.md](logs/README.md) for provenance.

The verified BF16 runs are available in
[`danyzhan-amd/ATOMRL`](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL)
under group `qwen3-8b-dspark-cotrain-mi350x`.

## Verified outcome and interpretation

Across all 10 paper-aligned updates including AIME at steps 5 and 10, wall
time was 6435.605 s AR versus 4279.938 s DSpark (1.5037×); pooled E2E token
speedup was 1.4929×. Rollout was 3718.543 s versus 2278.468 s (1.6320×);
pooled rollout token speedup was 1.6203×. DSpark acceptance averaged 3.415
(3.299–3.638). Full figures, fixed-prompts32 progression, KL, and methodology are in
[results/verified_summary.md](results/verified_summary.md).

The measured system was 8× MI350X with AtomRL/ATOM; the paper used 32× H100
and a different backend. GPU count, architecture, kernels, scheduling, sleep,
and refit differ. Pooled ms/token normalizes stochastic output length but not
the hardware/backend mismatch. AIME step-10 values (0.567708 AR, 0.551042
DSpark) do not support a quality-difference claim after only 10 updates.
