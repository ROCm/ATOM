# LLaMA 3.1 Pre-training

This example demonstrates pre-training LLaMA 3.1 8B with Lumen's FP8 hybrid training and MXFP8 attention on AMD Instinct MI300X, aligned with MLPerf Training configurations.

## Overview

| Setting | Value |
|---------|-------|
| Model | LLaMA 3.1 8B |
| Task | Pre-training (causal language modeling) |
| Precision | FP8 hybrid (E4M3 forward, E5M2 backward) + MXFP8 attention |
| Backend | Megatron-LM |
| Hardware | AMD Instinct MI300X (multi-node) |
| Reference | MLPerf Training benchmark alignment |

## Quick Launch

From `atomrl/lumen/`:

```bash
# Real-data pretrain (MLPerf-aligned)
bash examples/llama31/run_pretrain.sh

# 20-step mock-data smokes on 8 GPUs (runbook rows 5–7)
PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh   # BF16
TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh                  # FP8 delayed (hybrid)
MODEL=llama31 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh          # FP8 blockwise
```

A DeepSpeed ZeRO entry point for Llama 3.1 is in review; see {doc}`/roadmap`.

## FP8 Hybrid Training

LLaMA 3.1 pre-training uses **hybrid** FP8 precision — E4M3 for forward activations and E5M2 for backward gradients:

```python
from atomrl.lumen.quantize import QuantConfig, QuantFormat, ScalingType

config = QuantConfig(
    format=QuantFormat.HYBRID,          # E4M3 forward + E5M2 backward
    scaling=ScalingType.DELAYED,
    history_len=16,
    quantize_activation=True,
    quantize_grad="fp8",
)
quant.enable(model, config=config)
```

## MXFP8 Attention

For attention layers, MXFP8 (Microscaling FP8) provides finer-grained per-block scaling:

```python
config = QuantConfig(
    format=QuantFormat.MXFP8,
    scaling=ScalingType.BLOCKWISE,
)
```

## Distributed Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| Tensor parallelism | 8 | One model shard per GPU within a node |
| Pipeline parallelism | configurable | Cross-node pipeline stages |
| Data parallelism | configurable | Across pipeline replicas |
| FP8 all-gather | enabled | ~2× communication bandwidth saving |
| Compute-comm overlap | enabled | AG ↔ forward, RS ↔ backward |

## Reference: 20 steps on 8× MI350X

From the {doc}`runbook </examples/runbook>` (historical runbook image; micro-batch 1, global batch 8, seq 2048, seed 1234; step time is the median of steps 2–20, mock data):

| Precision | Step time | Loss at step 20 | Val loss |
|---|---|---|---|
| BF16 | 305 ms | 6.42 | 6.39 |
| FP8 delayed | 331 ms | 6.73 | 6.68 |
| FP8 blockwise | 370 ms | 6.80 | 6.75 |

At this small batch and sequence length the FP8 runs are slower than BF16; they check correctness, not throughput.

## Source

Full example code: [`examples/llama31/`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen/examples/llama31)
