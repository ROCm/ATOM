# Examples runbook

Small, single-node training recipes used to check a new feature. Each row is one command, and every command runs 20 steps. Rows are ordered by model, then by precision: BF16, FP8 delayed, FP8 blockwise, MXFP4. Source: [`atomrl/lumen/examples/README.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/lumen/examples/README.md).

MXFP4 runs on gfx950 (MI350 / MI355). Runs above 10B and the two-node Qwen3-30B-A3B run are not listed here.

## Container setup

- **Latest source**: `atomrl/docker/Dockerfile.lumen` fetches the current AITER revision from upstream.
- **Fixed source**: `atomrl/docker/Dockerfile.lumenrelease` uses the AITER revision recorded in that Dockerfile.

Both install the current `atom` and `atomrl` checkouts plus the `peft` and `accelerate` versions the examples need. From the repository root:

```bash
docker build --pull --no-cache --build-arg AITER_REF=main \
  -f atomrl/docker/Dockerfile.lumen -t atomrl:lumen-latest .

docker build --pull --no-cache \
  -f atomrl/docker/Dockerfile.lumenrelease -t atomrl:lumen-release .

# Or pull the fixed Lumen examples image
docker pull rocm/atom-dev:lumen-examples-runbook-gfx950-rocm7.14.0-261107
```

The CI README-case shard uses the latest-source `Dockerfile.lumen` build.

## Required rows

Run rows **1, 6, 10, 12 and 13**. Together they cover BF16, FP8 delayed, FP8 blockwise, MXFP4, and the FSDP path. The other rows run only when that path changes.

| # | Model | Precision | Backend | Case | Launch |
|---|---|---|---|---|---|
| 1 | Llama2-7B | BF16 | Megatron | Pretrain, mock data | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh` |
| 2 | Llama2-7B | FP8 delayed | Megatron | Pretrain, mock data | `TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh` |
| 3 | Llama2-7B | FP8 blockwise | Megatron | Pretrain, mock data | `MODEL=llama2 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 4 | Llama2-7B | FP8 blockwise | FSDP | LoRA SFT | `MODE=fp8_blockwise SEQ_LEN=2048 TRAIN_STEPS=20 bash examples/llama2/run_fsdp_lora_7b.sh` |
| 5 | Llama3.1-8B | BF16 | Megatron | Pretrain, mock data | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh` |
| 6 | Llama3.1-8B | FP8 delayed | Megatron | Pretrain, mock data | `TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh` |
| 7 | Llama3.1-8B | FP8 blockwise | Megatron | Pretrain, mock data | `MODEL=llama31 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 8 | Qwen3-8B | BF16 | Megatron | Pretrain, mock data | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b.sh` |
| 9 | Qwen3-8B | FP8 delayed | Megatron | Pretrain, mock data | `TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b.sh` |
| 10 | Qwen3-8B | FP8 blockwise | Megatron | Pretrain, mock data | `MODEL=qwen3 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 11 | Qwen3-8B | FP8 blockwise2d (e4m3) | FSDP / FSDP2 | LoRA SFT | `MAX_STEPS=20 EVAL_INTERVAL=20 bash examples/qwen3/run_qwen3_fsdp.sh` |
| 12 | Qwen3-8B | MXFP4 | Megatron | Pretrain, mock data | `TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b_mxfp4.sh` |
| 13 | Qwen3-8B | MXFP4 | FSDP2 | LoRA SFT | `TRAIN_STEPS=20 WARMUP_STEPS=2 bash examples/qwen3/run_qwen3_fsdp_mxfp4_sft.sh` |

Notes:

- Rows 2, 6 and 9 are hybrid FP8 with delayed scaling. Row 8 is the BF16 baseline for both row 9 and row 12.
- Row 4's launcher also accepts `fp8_delayed` and `fp8_blockwise2d`; it needs `HOST_MODEL` (HuggingFace Llama-2-7b) and `HOST_DATA` (a directory with `train.npy` and `validation.npy`).
- The Megatron MXFP4 recipe (row 12) keeps the last 5 layers in BF16 and also takes `LAUNCH=native` (no Docker).
- Row 13 needs `MODEL_PATH` and an alpaca-style `TRAIN_DATA_PATH`. `MXFP4_COMM=1` opts into packed-FP4 all-gather; see {doc}`/advance/mxfp4_training`.
- `examples/scripts/train_pretrain.sh` is the body behind row 12 and accepts `MODEL=llama2_7b|llama31_8b|qwen3_8b` with `PRECISION=bf16|fp8|mxfp4`; `DRY_RUN=1` prints the `torchrun` line.

## 20 steps, 8× MI350X

Measured with the historical runbook image, kept for comparison. Micro-batch 1, global batch 8, seq 2048, seed 1234. Step time is the median of steps 2–20. The per-example pages have their own numbers, measured under different settings and not comparable to this table.

| # | Run | Step time | Loss at step 20 | Val loss |
|---|---|---|---|---|
| 1 | Llama2-7B BF16 | 268 ms | 2.53 | 2.49 |
| 2 | Llama2-7B FP8 delayed | 310 ms | 2.64 | 2.59 |
| 3 | Llama2-7B FP8 blockwise | 354 ms | 2.36 | 2.34 |
| 4 | Llama2-7B FP8 blockwise FSDP LoRA | 610 ms | 1.84 | 1.84 |
| 5 | Llama3.1-8B BF16 | 305 ms | 6.42 | 6.39 |
| 6 | Llama3.1-8B FP8 delayed | 331 ms | 6.73 | 6.68 |
| 7 | Llama3.1-8B FP8 blockwise | 370 ms | 6.80 | 6.75 |
| 8 | Qwen3-8B BF16 | 312 ms | 2.70 | 2.67 |
| 9 | Qwen3-8B FP8 delayed | 355 ms | 2.52 | 2.52 |
| 10 | Qwen3-8B FP8 blockwise | 378 ms | 2.51 | 2.49 |
| 11 | Qwen3-8B e4m3 blockwise2d FSDP LoRA | 720 ms | 1.90 | 1.91 |
| 12 | Qwen3-8B MXFP4 | 294 ms | 2.93 | 2.91 |
| 13 | Qwen3-8B MXFP4 FSDP2 LoRA | 570 ms | 1.90 | 1.91 |
