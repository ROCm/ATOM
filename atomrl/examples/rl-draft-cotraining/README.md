# Qwen3 RL draft co-training

> 中文版：[README_cn.md](README_cn.md)

This example provides reproducible Qwen3-8B autoregressive (AR) and online
DSpark co-training inputs. It intentionally contains no measured outputs,
logs, checkpoints, models, or prepared data.

## Configurations

- `configs/sync_ar_bf16.yaml`: synchronous AR baseline on eight colocated
  actor/rollout GPUs.
- `configs/sync_dspark_bf16.yaml`: matched synchronous DSpark co-training arm.
- `configs/async_4plus4_ar_bf16.yaml`: one-step off-policy AR baseline with
  four actor and four rollout GPUs.
- `configs/async_4plus4_dspark_bf16.yaml`: matched asynchronous DSpark arm.

The AR and DSpark files in each pair differ only in draft training and
speculative-generation settings.

## Reproduce

Run from `atomrl/`:

```bash
export DATA_ROOT=/data/atomrl-draft
bash examples/rl-draft-cotraining/scripts/prepare_data.sh

bash examples/rl-draft-cotraining/scripts/run_benchmark.sh sync-ar smoke
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh sync-dspark smoke
```

Use `full` for the configured run. For the matched asynchronous pair:

```bash
export ATOMRL_WEIGHT_SYNC_DIR=/dev/shm/atomrl-joint-sync
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh async-ar smoke
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh async-dspark smoke
```

All four arms run the rollout engine with `enforce_eager: true` (no CUDA-graph
capture), so absolute throughput is below a tuned deployment; the arms are
compared under identical settings. These configs are Qwen3-8B. The speedups in
the accompanying blog post are for Qwen3.8-27B on a different host and are not
reproduced by these configs.

`prepare_data.sh` downloads revision-pinned Qwen3-8B and DSpark checkpoints,
then prepares revision-pinned DAPO-Math-17k and AIME-2024 parquet files with
prompts limited to 4,096 tokens.

Each benchmark invocation creates a unique UTC run directory. Logs and runtime
metadata are ignored by Git. Authentication is read only from environment
variables used by the underlying tools; the scripts accept no credentials.
