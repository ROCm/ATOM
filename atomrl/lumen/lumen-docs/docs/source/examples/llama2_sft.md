# Llama 2 SFT

This example demonstrates supervised fine-tuning (SFT) of LLaMA-2 models (7B–70B) with Lumen's FP8 quantized training on AMD Instinct MI300X.

## Overview

| Setting | Value |
|---------|-------|
| Model | LLaMA-2 7B / 13B / 70B |
| Task | Supervised fine-tuning (SFT) |
| Precision | FP8 E4M3 (delayed scaling) |
| Backends | Megatron-LM, FSDP |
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

The 20-step runbook rows 1–4 cover these launchers on 8× MI350X; see {doc}`/examples/runbook`.

## Enabling FP8

The training scripts call `quant.enable` before entering the training loop:

```python
import atomrl.lumen.quantize as quant

quant.enable(model, format="fp8_e4m3", scaling="delayed")
```

This patches all eligible linear and attention layers for FP8 execution. No model code changes are needed.

## LoRA Support

LoRA runs through `run_lora_finetune_llama2_70b.sh` (Megatron) and `run_fsdp_lora_7b.sh` (FSDP); `run_finetune.sh` lists every environment variable and default. See {doc}`/advance/lora` for details on LoRA configuration.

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
