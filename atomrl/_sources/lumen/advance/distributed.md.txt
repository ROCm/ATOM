# Distributed Training

Lumen integrates with three distributed training backends: **FSDP** (PyTorch native), **Megatron-LM** and **DeepSpeed ZeRO**. The same Lumen configuration works with each — Lumen detects the active backend and applies the appropriate FP8 parameter lifecycle. VeOmni (FSDP2) is covered in {doc}`/lumen/examples/veomni`.

## Backend Comparison

| Feature | FSDP / FSDP2 | Megatron-LM |
|---------|--------------|-------------|
| **Ecosystem** | HuggingFace Transformers + Accelerate | NVIDIA NeMo / standalone |
| **Parallelism** | Data parallel + full shard | TP + PP + DP + EP |
| **Best for** | Quick prototyping, medium scale, community models | Large-scale pre-training, MoE, production |
| **Lumen FP8 support** | Full (weights, activations, all-gather) | Full (weights, activations, all-gather) |
| **LoRA** | Supported | Supported |

## FSDP Backend

### How Lumen Integrates

With FSDP (`FULL_SHARD`), each GPU holds a shard of the model parameters. During forward/backward, parameters are gathered via all-gather. Lumen optimizes this path:

1. **FP8 parameter storage** — Shards are stored as FP8, reducing per-GPU memory
2. **FP8 all-gather** — Parameters are gathered as uint8, cutting communication volume by ~50%
3. **Overlap** — All-gather is overlapped with forward computation; reduce-scatter is overlapped with backward

### Usage

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
import atomrl.lumen.quantize as quant

model = build_model()
quant.enable(model, format="fp8_e4m3", scaling="delayed")
model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD)
```

### FSDP2

Lumen also supports PyTorch's FSDP2 API, which provides finer-grained control over sharding:

```python
from torch.distributed._composable.fsdp import fully_shard

quant.enable(model, format="fp8_e4m3", scaling="delayed")
fully_shard(model)
```

## Megatron-LM Backend

### How Lumen Integrates

Lumen provides a shared Megatron stack (`lumen/models/megatron.py`) that:

1. **Patches the model spec** — Replaces standard Megatron layers with Lumen's FP8 equivalents via spec patching (no model code changes)
2. **Manages FP8 buffers** — Contiguous FP8 parameter and gradient buffers aligned with Megatron's distributed optimizer
3. **Handles communication** — FP8 all-gather within TP groups, overlap with compute

### Parallelism Strategies

| Strategy | Flag | Description |
|----------|------|-------------|
| Tensor Parallelism (TP) | `--tensor-model-parallel-size` | Splits layers across GPUs within a node |
| Pipeline Parallelism (PP) | `--pipeline-model-parallel-size` | Splits layers across nodes in stages |
| Data Parallelism (DP) | `--data-parallel-size` | Replicates model across groups |
| Expert Parallelism (EP) | `--expert-model-parallel-size` | Distributes MoE experts via MORI-EP |

### Usage

Lumen adds its quantization flags to the Megatron launcher arguments:

```bash
torchrun --nproc_per_node 8 pretrain_llama31.py \
    --tensor-model-parallel-size 8 \
    --linear-fp8 \
    --fp8-format hybrid \
    --linear-fp8-scaling delayed \
    ...
```

`--linear-fp4` selects MXFP4 instead of `--linear-fp8`. The example launchers (for example `examples/scripts/train_pretrain.sh`) assemble the full command; see {doc}`/lumen/advance/feature_catalog` for every flag.

## DeepSpeed ZeRO Backend

DeepSpeed is an optional dependency. Install it with `--no-deps` (see the {doc}`Llama 2 DeepSpeed example </lumen/examples/llama2_sft>`) so pip does not replace the ROCm PyTorch build.

### Supported combinations

| ZeRO stage | BF16 compute | Lumen FP8 compute |
|---|---|---|
| ZeRO-1 | Yes | Yes |
| ZeRO-2 | Yes | Yes |
| ZeRO-3 | Yes | No |

FP8 compute uses `format="hybrid"` with delayed scaling, or `format="fp8_e4m3"` with dynamic or blockwise2d scaling. The following are rejected before the model is patched: CPU/NVMe parameter or optimizer offload, DeepSpeed-native FP8, LoRA, FP8 attention, gradient quantization, HIP graphs, FP8 parameter gather, and `LUMEN_WEIGHT_QUANT_ONCE=1`. Checkpoint resume requires the original world size.

### How Lumen Integrates

`atomrl.lumen.models.deepspeed` patches the model **in place** before `deepspeed.initialize` and checks that every `Parameter` object is unchanged, so DeepSpeed partitions the patched modules. After initialization it binds amax reduction to DeepSpeed's data-parallel group and, when the recipe needs it, registers an optimizer hook that invalidates cached FP8 weights after each step. Lumen's scaling state is saved and restored with DeepSpeed checkpoints, and ZeRO-3 can load Hugging Face checkpoints.

### Usage

```python
import deepspeed
from atomrl.lumen import LumenConfig
from atomrl.lumen.models.deepspeed import (
    prepare_deepspeed_model,
    register_deepspeed_quant_hooks,
)

ds_config = {
    "train_micro_batch_size_per_gpu": 1,
    "gradient_accumulation_steps": 8,
    "bf16": {"enabled": True},
    "zero_optimization": {"stage": 2},
}
lumencfg = LumenConfig(format="hybrid", scaling="delayed")

manager, model = prepare_deepspeed_model(model, lumencfg, ds_config)
engine, optimizer, _, _ = deepspeed.initialize(
    model=model, model_parameters=model.parameters(), config=ds_config
)
register_deepspeed_quant_hooks(engine, manager)
```

The example entry points (`pretrain_llama2_deepspeed.py`, `pretrain_llama31_deepspeed.py`) wrap this in `DeepSpeedTrainer` with `--zero-stage`, `--linear-fp8` and `--linear-fp8-scaling` flags.

## FP8 Communication

### All-Gather

In standard BF16 training, all-gather communicates 2 bytes per parameter. With FP8:

- Parameters are communicated as **1 byte (uint8)** + a small scale tensor
- This achieves approximately **48% bandwidth saving**
- Scales are broadcast separately (negligible overhead for large models)

### Compute-Communication Overlap

Lumen supports overlapping communication with computation:

| Overlap | Phase | Effect |
|---------|-------|--------|
| AG ↔ Forward | All-gather of next layer overlaps with forward of current layer | Hides gather latency |
| RS ↔ Backward | Reduce-scatter of current layer's gradients overlaps with backward of next layer | Hides scatter latency |

Enable with:

```python
quant.enable(model, format="fp8_e4m3", scaling="delayed")
# Overlap is enabled by default when using Lumen's distributed modules
```

## Hardware Requirements

| Configuration | Minimum hardware |
|---------------|-----------------|
| Single-GPU experimentation | 1× MI300X (192 GB HBM3) |
| 7B–13B full fine-tuning | 1–2× MI300X |
| 70B full fine-tuning | 8× MI300X |
| 70B+ pre-training | Multi-node MI300X cluster |
| MoE models | Multi-node with high-bandwidth interconnect |
