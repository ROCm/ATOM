# Overview

**Lumen** (Light Unified Model Engine for AITER) is an AMD GPU model-training optimization engine built on [AITER](https://github.com/ROCm/aiter). It combines AITER-optimized training kernels with model-level integrations for quantized pretraining, fine-tuning and post-training. Lumen manages the **quantized training lifecycle** — the path a low-precision tensor takes through forward, backward, optimizer and communication — and delegates optimizer execution, data loading and distributed orchestration to the training backend. It ships inside ATOM as the `atomrl.lumen` package ([`ROCm/ATOM/atomrl/lumen`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen)) and is the training engine of [AtomRL](https://rocm.github.io/ATOM/atomrl/).

## What you can expect

- **One-line enablement**: `LumenConfig(...).enable(model)` patches an existing model for quantized training without changing model code, the training loop or the checkpoint format.
- **Low-precision training**: FP8 (E4M3, E5M2, hybrid, MXFP8) with delayed, dynamic, per-token and blockwise scaling, and MXFP4 on gfx950.
- **AMD-native kernels and communication**: fused [AITER](https://github.com/ROCm/aiter) operators with ASM → CK → Triton fallback, and [MORI](https://github.com/ROCm/mori) RDMA collectives with FP8 parameter all-gather.
- **Backend-agnostic**: the same configuration works on Megatron-LM, PyTorch FSDP / FSDP2, DeepSpeed ZeRO and VeOmni.
- **Faster than the reference stack**: 10% faster than TransformerEngine for Qwen3-8B FP8 Megatron pretraining, and an FP8 LoRA SFT recipe 4.9× faster than its baseline with bit-identical validation loss.
- **Reproducible recipes**: one-command launchers for Llama, Qwen3, DeepSeek-V4 and diffusion models, with a 13-row runbook of reference results.

For measured results see {doc}`about/performance`; for the design, see {doc}`architecture`.

```python
from atomrl.lumen import LumenConfig

lumencfg = LumenConfig(
    format="fp8_e4m3",
    scaling="delayed",
    fp8_attn="dpa",
    lumen_norm=True,
    lumen_linear=True,
    fused_mlp=True,
)
lumencfg.enable(model)
# The training loop is unchanged.
```

## News

- **[2026/12]** **DeepSpeed ZeRO-1/2/3** backend: ZeRO-1/2 with BF16 or Lumen FP8 compute, ZeRO-3 with BF16 compute, with Llama 2 and Llama 3.1 entry points ([ROCm/ATOM#4041](https://github.com/ROCm/ATOM/pull/4041)). See {doc}`advance/distributed`.
- **[2026/11]** Lumen moved into ATOM as `atomrl.lumen` ([ROCm/ATOM#3355](https://github.com/ROCm/ATOM/pull/3355)).
- **[2026/11]** **MXFP4 training** on gfx950: Megatron pretrain and FSDP2 LoRA SFT / full-parameter pretrain for Qwen3-8B, with packed-FP4 all-gather. See {doc}`advance/mxfp4_training`.
- **[2026/11]** **VeOmni DiT/VAE** patches for Qwen-Image and Wan2.1: AITER convolutions, efficient SDPA, fused RMSNorm and a local-shard AdamW. See {doc}`examples/veomni`.
- **[2026/11]** **DeepSeek-V4** native Megatron training: a 4-layer GRPO smoke on one node and the 43-layer DeepSeek-V4-Flash model on two nodes (TP4 / PP4 / EP4). See {doc}`examples/dsv4`.
- **[2026/11]** A 13-row single-node {doc}`examples/runbook` covering Llama 2, Llama 3.1 and Qwen3 in BF16, FP8 and MXFP4.
- **In review:** train/inference-aligned Qwen3 kernels, and Kimi-K3 / K3.1 and GLM-5.3 training kernels. See {doc}`about/features` and the {doc}`roadmap`.

## Releases

Lumen is released with ATOM as part of the `atomrl` distribution. The fixed image for the runbook is `rocm/atom-dev:lumen-examples-runbook-gfx950-rocm7.14.0-261107`, and AtomRL's release image includes Lumen. See {doc}`containers/docker`.

```{toctree}
:hidden:
:caption: About

Overview <self>
about/performance
about/model_support
about/features
about/backends
quickstart/quick_start
quickstart/install
roadmap
```

```{toctree}
:hidden:
:caption: Environment Start

environment/single_node
environment/multi_node
```

```{toctree}
:hidden:
:caption: E2E Examples

examples/runbook
examples/llama2_sft
examples/llama31_pretrain
examples/qwen3
examples/dsv4
examples/veomni
```

```{toctree}
:hidden:
:caption: Guides

advance/fp8_training
advance/mxfp4_training
advance/lora
advance/distributed
advance/feature_catalog
advance/patch_registry
```

```{toctree}
:hidden:
:caption: Containers

containers/docker
```

```{toctree}
:hidden:
:caption: Development

development/testing
development/documentation
```

```{toctree}
:hidden:
:caption: Design Docs

architecture
```

```{toctree}
:hidden:
:caption: API Reference

api/quantize
api/modules
api/ops
```
