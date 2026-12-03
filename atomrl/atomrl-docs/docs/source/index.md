# Overview

**AtomRL** is an AMD-native post-training library for large language and diffusion models. It runs reinforcement learning (GRPO, DAPO, PPO, and FlowGRPO for diffusion models) and Speculative Decoding Draft Distillation (SDDD) on AMD Instinct GPUs, with [ATOM](https://github.com/ROCm/ATOM) for rollout and {doc}`Lumen </lumen/index>` for training. Designed for reproducibility and scale, AtomRL runs from a single-GPU quick start to disaggregated multi-node training, and ships inside [ROCm/ATOM](https://github.com/ROCm/ATOM/tree/main/atomrl) as the separate `atomrl` distribution.

## What you can expect

- **Fast rollout on AMD** with ATOM: 1.9× faster per step than vLLM on Qwen3-30B-A3B DAPO at the same train/rollout alignment.
- **Asynchronous RL** that overlaps generation and training: 2.7× faster to the same accuracy on one node, and further speedups across nodes with RDMA weight sync.
- **Low-precision end to end**: FP8 rollout and FP8 training through Lumen and [AITER](https://github.com/ROCm/aiter) kernels, with rollout correction to keep training stable; Lumen also trains in MXFP4 on gfx950.
- **Scale with Megatron-Core or FSDP2**: TP / PP / EP / CP for MoE models such as Qwen3-30B-A3B and DeepSeek-V4-Flash.
- **Integration with existing frameworks**: verl and vime can use the AtomRL engines and ATOM rollout through in-tree plugins.
- **Reproducibility**: each example runs with one command in a published release image; 15 examples and the unit tests pass against recorded references there.

For measured results see {doc}`about/performance`; for the design, see {doc}`architecture`.

## Highlights

| | Result | Setup |
|---|---|---|
| **Fully async RL** | **2.7×** faster to step 60 (204 vs 555 min) at matching accuracy: train reward 0.421 vs 0.426, AIME24 0.211 vs 0.225 | Qwen3-30B-A3B DAPO, 8× MI355X: 4 training + 4 rollout GPUs vs synchronous on 8 |
| **Multi-node async** | **2.3×** faster to step 30 with vLLM (47 vs 108 min), **2.6×** with ATOM (41 min) | Same model and data on 2×8 MI355X (8 training + 8 rollout GPUs) vs 4 + 4 on one node; RCCL weight sync over RoCE |
| **ATOM rollout** | **1.9×** faster per step than vLLM (56.7 vs 106.7 s) at the same train/rollout alignment (`k3_kl` 0.00153 vs 0.00144) | Qwen3-30B-A3B DAPO, 4k-response smoke, 8× MI355X |
| **Diffusion RL** | Validation reward **0.978** at step 300 (official best 0.975); **0.523** images/GPU/s vs 0.517 for the official run on 4× H200 | Qwen-Image (20B) full-parameter FlowGRPO, 8× MI350X |
| **Reproducibility** | 15 examples and the unit-test suite pass against recorded references in the published release image | One command per example; see {doc}`examples/catalog` |

## News

- **[2026/11]** AtomRL ships inside [ROCm/ATOM](https://github.com/ROCm/ATOM) (`atomrl/`, [ROCm/ATOM#3355](https://github.com/ROCm/ATOM/pull/3355)) with a published release image and a one-command launcher for each example. See {doc}`examples/catalog`.
- **[2026/11]** ATOM rollout can **pause and resume generation** around a weight update and **receive trained weights over RCCL** into resident GPU memory ([ROCm/ATOM#3059](https://github.com/ROCm/ATOM/pull/3059), [ROCm/ATOM#3058](https://github.com/ROCm/ATOM/pull/3058)). See {doc}`advance/weight_sync`.
- **[2026/11]** **One-step off-policy and fully async training** on the Ray controller path: 2.7× faster on Qwen3-30B-A3B DAPO at matching accuracy. See {doc}`advance/async_training`.
- **[2026/11]** **Diffusion RL**: Qwen-Image full-parameter FlowGRPO on 8× MI350X reaches validation reward 0.978; Lumen actor patches cut actor time by 8%. See {doc}`examples/flowgrpo_training`.
- **[2026/11]** **Framework integrations**: verl and vime can use the AtomRL training engines and ATOM rollout through in-tree plugins. See {doc}`advance/plugins`.
- **[2026/09]** The ATOM fixes AtomRL's rollout depends on (FP8 expert weight sync, CUDA graph release across sleep/wake) are merged upstream ([ROCm/ATOM#2028](https://github.com/ROCm/ATOM/pull/2028)).
- **[2026/08]** **DeepSeek-V4-Flash GRPO**: Megatron TP4/PP4/EP4 training with vLLM FP8 rollout on three nodes.
- **[2026/07]** MoE RL on Qwen3-30B-A3B with fused routing and R3 router alignment; Megatron-Core backend (TP/EP/DP, distributed optimizer, sequence parallelism); training–inference separation.
- **[2026/05]** **SDDD**: Eagle3 drafts for Kimi K2.5 and Qwen3-8B on MI350, with [Mooncake](https://github.com/kvcache-ai/Mooncake)/MORI RDMA transfer.
- **[2026/03]** [R3](https://arxiv.org/abs/2510.11370) router replay for stable MoE RL, and the [FP8-RL](https://arxiv.org/abs/2601.18150) stack with TIS/MIS rollout correction.

Work in review (score centering, bitwise train/inference consistency, RL observability, GRPO performance optimization, and more) is summarized in {doc}`about/features` and listed in full on {doc}`roadmap`.

## Releases

AtomRL is released as a validated container image. The current image is `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119`; how each image is built, the examples it was validated with and their reference metrics are recorded in [`release/VALIDATION.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/release/VALIDATION.md). See {doc}`containers/docker`.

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
advance/algorithms
roadmap
```

```{toctree}
:hidden:
:caption: Environment Start

environment/local_workstation
environment/clusters
```

```{toctree}
:hidden:
:caption: E2E Examples

examples/catalog
examples/grpo_training
examples/dapo_training
examples/ppo_training
examples/fp8_training
examples/flowgrpo_training
examples/sddd_training
```

```{toctree}
:hidden:
:caption: Guides

advance/async_training
advance/weight_sync
advance/fp8_quantization
advance/moe_r3
advance/distributed
advance/sddd
advance/plugins
```

```{toctree}
:hidden:
:caption: Lumen

Overview <lumen/index>
lumen/quickstart/index
lumen/examples/index
lumen/advance/index
lumen/containers/docker
lumen/development/testing
lumen/architecture
lumen/api/index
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

api/config
api/protocol
api/algorithms
api/quantization
api/moe
```
