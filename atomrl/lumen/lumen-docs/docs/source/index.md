# Welcome to Lumen

**Lumen**: Light Unified Model Engine for AITER.

Lumen is an **AMD GPU model-training optimization engine built on [AITER](https://github.com/ROCm/aiter)**. It combines AITER-optimized training kernels with model-level integrations for quantized pretraining, fine-tuning, and post-training. Lumen ships inside ATOM as the `atomrl.lumen` package ([`ROCm/ATOM/atomrl/lumen`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen)) and is the training-side engine of [AtomRL](https://rocm.github.io/ATOM/atomrl/).

Lumen manages the **quantized training lifecycle** — the vertical path a low-precision tensor takes through forward, backward, optimizer, and communication — and delegates optimizer execution, data loading, and distributed orchestration to the training backend.

Lumen is **non-invasive** with:

- **One-line enablement** — `LumenConfig(...).enable(model)` patches an existing model for quantized training without changing model code or checkpoint format.
- **Unified `LumenConfig`** — A single configuration object governs format, scaling strategy, amax algorithm, activation/gradient quantization, AITER kernel routing, model patches, and distributed features.
- **Backend-agnostic** — The same quantization semantics work across **FSDP**, **FSDP2**, and **Megatron-LM** backends, so switching parallelism strategies does not require re-engineering precision paths. RL training (GRPO, PPO, DAPO, FlowGRPO) runs through AtomRL with ATOM, vLLM or SGLang rollout on ROCm.

Lumen is **fast** with:

- **FP8 formats** — FP8 E4M3, E5M2, MXFP8, and Hybrid precision with up to **2× peak FLOPS** over BF16 on AMD Instinct MI300X.
- **MXFP4 training** — 4-bit Linear forward, dgrad and wgrad on gfx950 (MI350 / MI355), with optional packed-FP4 parameter all-gather under FSDP2. See {doc}`advance/mxfp4_training`.
- **[AITER kernels](https://github.com/ROCm/aiter)** — High-performance fused operators for attention, GEMM, normalization, RoPE, MoE, MLP, convolution, cross-entropy, and quantization with ASM → CK → Triton fallback.
- **[MORI communication](https://github.com/ROCm/mori)** — Optional native RDMA + GPU communication with FP8 parameter all-gather (~2× bandwidth saving) and compute–communication overlap.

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

- **[2026/11]** Lumen moved into ATOM as `atomrl.lumen` ([ROCm/ATOM#3355](https://github.com/ROCm/ATOM/pull/3355)).
- **[2026/11]** **MXFP4 training** on gfx950: Megatron pretrain and FSDP2 LoRA SFT / full-parameter pretrain for Qwen3-8B, with packed-FP4 all-gather. See {doc}`advance/mxfp4_training`.
- **[2026/11]** **VeOmni DiT/VAE** patches for Qwen-Image and Wan2.1: AITER convolutions, efficient SDPA, fused RMSNorm and a local-shard AdamW. See {doc}`examples/veomni`.
- **[2026/11]** **DeepSeek-V4** native Megatron training: a 4-layer GRPO smoke on one node and the 43-layer DeepSeek-V4-Flash model on two nodes (TP4 / PP4 / EP4). See {doc}`examples/dsv4`.
- **[2026/11]** A 13-row single-node {doc}`examples/runbook` covering Llama2, Llama 3.1 and Qwen3 in BF16, FP8 and MXFP4.
- **In review:** DeepSpeed ZeRO-1/2/3, train/inference-aligned Qwen3 kernels, and Kimi-K3 / K3.1 and GLM-5.3 training kernels. See the {doc}`roadmap`.

## Model coverage

| Model | Backends | Precision | Page |
|---|---|---|---|
| Llama2 7B / 70B | Megatron, FSDP | BF16, FP8 (incl. FP8 attention), LoRA | {doc}`examples/llama2_sft` |
| Llama 3.1 8B | Megatron, FSDP | BF16, FP8 hybrid, FP8 blockwise, MXFP8 attention | {doc}`examples/llama31_pretrain` |
| Qwen3-8B | Megatron, FSDP / FSDP2 | BF16, FP8 delayed / blockwise2d, MXFP4, LoRA | {doc}`examples/qwen3` |
| Qwen3-30B-A3B (MoE) | FSDP2 (DP×EP), Megatron | BF16, FP8 blockwise2d | {doc}`examples/qwen3` |
| DeepSeek-V4-Flash (4-layer and full 43-layer) | Megatron, TP4 / PP4 / EP4 | BF16 (opt-in FP8 linear via `LUMEN_DSV4_LINEAR_FP8=1`) | {doc}`examples/dsv4` |
| Qwen-Image, Wan2.1 (DiT + VAE) | VeOmni FSDP2 | BF16 | {doc}`examples/veomni` |

---

```{toctree}
:maxdepth: 2
:caption: Getting Started

quickstart/install
quickstart/quick_start
```

```{toctree}
:maxdepth: 2
:caption: Architecture

architecture
```

```{toctree}
:maxdepth: 2
:caption: Examples

examples/runbook
examples/llama2_sft
examples/llama31_pretrain
examples/qwen3
examples/dsv4
examples/veomni
```

```{toctree}
:maxdepth: 2
:caption: Advanced Features

advance/fp8_training
advance/mxfp4_training
advance/lora
advance/distributed
advance/feature_catalog
advance/patch_registry
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api/quantize
api/modules
api/ops
```

```{toctree}
:maxdepth: 1
:caption: Project

roadmap
```
