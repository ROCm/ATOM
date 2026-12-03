# Run on a Single Node

Every runbook recipe runs on one machine with 8 AMD Instinct GPUs. The launchers start a Lumen container, mount the current checkout into it, and run `torchrun`.

## Prerequisites

- 8 AMD Instinct GPUs: gfx950 (MI350X / MI355X) for every runbook row; gfx942 (MI300X / MI308X / MI325X) for the FP8 and BF16 rows (MXFP4 needs gfx950)
- Docker with access to `/dev/kfd` and `/dev/dri`
- A Lumen image; see {doc}`/lumen/containers/docker`

## Run a recipe

From `atomrl/lumen/` in an ATOM checkout:

```bash
docker pull rocm/atom-dev:lumen-examples-runbook-gfx950-rocm7.14.0-261107   # or build one

PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh   # row 1, BF16
TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh                # row 6, FP8 delayed
MODEL=qwen3 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh          # row 10, FP8 blockwise
TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b_mxfp4.sh               # row 12, MXFP4
```

Rows 1, 6, 10, 12 and 13 together cover BF16, FP8 delayed, FP8 blockwise, MXFP4 and the FSDP path; run them after any change to Lumen. The Megatron pretraining rows use mock data and need no downloads. The FSDP LoRA rows need a Hugging Face model and an alpaca-style dataset (`HOST_MODEL` / `MODEL_PATH` and `HOST_DATA` / `TRAIN_DATA_PATH`).

All 13 rows, their notes and reference step times are on the {doc}`/lumen/examples/runbook`.

## Without Docker

The Megatron MXFP4 recipe accepts `LAUNCH=native` to run in the current environment. `examples/scripts/train_pretrain.sh` is the body behind the Megatron rows (`MODEL=llama2_7b|llama31_8b|qwen3_8b`, `PRECISION=bf16|fp8|mxfp4`); `DRY_RUN=1` prints the `torchrun` line. To install Lumen into your own environment, see {doc}`/lumen/quickstart/install`.

Next: {doc}`multi_node`.
