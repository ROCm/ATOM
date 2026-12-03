# Llama 2 SFT

This example demonstrates supervised fine-tuning (SFT) of LLaMA-2 models (7B–70B) with Lumen's FP8 quantized training on AMD Instinct MI300X.

## Overview

| Setting | Value |
|---------|-------|
| Model | LLaMA-2 7B / 13B / 70B |
| Task | Supervised fine-tuning (SFT) |
| Precision | FP8 E4M3 (delayed scaling) |
| Backends | Megatron-LM, FSDP (DeepSpeed ZeRO for 7B pretraining) |
| Hardware | AMD Instinct MI300X (1–8 GPUs) |
| Features | FP8 attention, packed sequences, LoRA, early stopping |

## Quick Launch

From `atomrl/lumen/`:

```bash
# 1. Prepare data and model checkpoint
bash examples/llama2/scripts/prepare_data_and_model.sh

# 2. SFT — Megatron backend (default) or FSDP backend
BACKEND=megatron bash examples/llama2/run_finetune.sh
BACKEND=fsdp bash examples/llama2/run_finetune.sh

# MLPerf-aligned Llama2-70B LoRA SFT on 8× MI300X
bash examples/llama2/run_lora_finetune_llama2_70b.sh

# Llama2-7B FSDP LoRA SFT (fp8_delayed | fp8_blockwise | fp8_blockwise2d)
MODE=fp8_blockwise SEQ_LEN=2048 TRAIN_STEPS=20 bash examples/llama2/run_fsdp_lora_7b.sh

# Llama2-7B Megatron pretraining, mock data (FP8 delayed by default)
PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh
```

The 20-step runbook rows 1–4 cover these launchers on 8× MI350X; see {doc}`/lumen/examples/runbook`.

## Enabling FP8

The training scripts call `quant.enable` before entering the training loop:

```python
import atomrl.lumen.quantize as quant

quant.enable(model, format="fp8_e4m3", scaling="delayed")
```

This patches all eligible linear and attention layers for FP8 execution. No model code changes are needed.

## LoRA Support

LoRA runs through `run_lora_finetune_llama2_70b.sh` (Megatron) and `run_fsdp_lora_7b.sh` (FSDP); `run_finetune.sh` lists every environment variable and default. See {doc}`/lumen/advance/lora` for details on LoRA configuration.

## DeepSpeed ZeRO Pretraining (Llama2-7B)

`run_deepspeed_pretrain_llama2_7b.sh` pretrains Llama2-7B on DeepSpeed with Lumen on 8 GPUs, using mock data generated on first run and the public `NousResearch/Llama-2-7b-hf` tokenizer. ZeRO-1/2 run in BF16 or Lumen FP8; ZeRO-3 runs in BF16 only.

DeepSpeed must be installed with `--no-deps`: unconstrained pip resolution can replace the ROCm PyTorch and Triton in the image with CUDA wheels. From the ATOM repository root, either install the pinned versions or build the example image:

```bash
pip install hjson==3.1.0
pip install --no-deps accelerate==1.14.0 deepspeed==0.19.8
pip install --no-deps -e ./atomrl

docker build -f atomrl/lumen/examples/llama2/Dockerfile.deepspeed -t atomrl-lumen-deepspeed .
```

Then launch:

```bash
ZERO_STAGE=2 PRECISION=bf16 bash atomrl/lumen/examples/llama2/run_deepspeed_pretrain_llama2_7b.sh
ZERO_STAGE=2 PRECISION=fp8 FP8_SCALING=dynamic bash atomrl/lumen/examples/llama2/run_deepspeed_pretrain_llama2_7b.sh
ZERO_STAGE=3 PRECISION=bf16 bash atomrl/lumen/examples/llama2/run_deepspeed_pretrain_llama2_7b.sh
```

| Variable | Default | Notes |
|---|---|---|
| `ZERO_STAGE` | `2` | `1`, `2` or `3` |
| `PRECISION` | `bf16` | `bf16` or `fp8`; `fp8` is rejected with ZeRO-3 |
| `FP8_SCALING` | `delayed` | `delayed` (hybrid format), `dynamic` or `blockwise2d` (E4M3) |
| `MBS` / `GBS` | `1` / `256` | `GBS` must be divisible by `MBS × NPROC_PER_NODE` |
| `SEQ_LEN` / `TRAIN_STEPS` | `4096` / `50` | |
| `NPROC_PER_NODE` | `8` | GPUs per node |

CPU/NVMe offload, DeepSpeed-native FP8, LoRA and FP8 attention are rejected before the model is patched. Checkpoint resume needs the same world size as the original run. [ROCm/ATOM#4041](https://github.com/ROCm/ATOM/pull/4041) validated ZeRO-1/2/3 BF16 and ZeRO-2 FP8 with one-GPU smokes on MI350X; there are no 8-GPU reference step times yet.

## Configuration Reference

### Megatron Backend

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--num-layers` | model-dependent | Number of transformer layers |
| `--hidden-size` | model-dependent | Hidden dimension |
| `--tensor-model-parallel-size` | 1 | Tensor parallelism degree |
| `--pipeline-model-parallel-size` | 1 | Pipeline parallelism degree |
| `--quant-format` | `fp8_e4m3` | Quantization format |
| `--scaling` | `delayed` | Scaling strategy |
| `--lora-r` | 0 (disabled) | LoRA rank |

### FSDP Backend

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--fsdp-sharding-strategy` | `FULL_SHARD` | FSDP sharding mode |
| `--quant-format` | `fp8_e4m3` | Quantization format |
| `--gradient-checkpointing` | `true` | Activation checkpointing |

## Source

Full example code: [`examples/llama2/`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen/examples/llama2)
