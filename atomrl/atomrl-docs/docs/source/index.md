# Welcome to AtomRL

**AtomRL** is an AMD-native **post-training framework for LLMs**. It runs RL post-training (GRPO, DAPO, PPO, and FlowGRPO for diffusion models) and **Speculative Decoding Draft Distillation (SDDD)** on AMD Instinct GPUs, with [ATOM](https://github.com/ROCm/ATOM) for rollout and [Lumen](https://rocm.github.io/ATOM/lumen/) for training. AtomRL ships inside [ROCm/ATOM](https://github.com/ROCm/ATOM/tree/main/atomrl) as the separate `atomrl` distribution.

## Highlights

| | Result | Setup |
|---|---|---|
| **Fully async RL** | **2.7×** faster to step 60 (204 vs 555 min) at matching accuracy: train reward 0.421 vs 0.426, AIME24 0.211 vs 0.225 | Qwen3-30B-A3B DAPO, 8× MI355X: 4 training + 4 rollout GPUs vs synchronous on 8 |
| **Multi-node async** | **2.3×** faster to step 30 with vLLM (47 vs 108 min), **2.6×** with ATOM (41 min) | Same model and data on 2×8 MI355X (8 training + 8 rollout GPUs) vs 4 + 4 on one node; RCCL weight sync over RoCE |
| **ATOM rollout** | **1.9×** faster per step than vLLM (56.7 vs 106.7 s) at the same train/rollout alignment (`k3_kl` 0.00153 vs 0.00144) | Qwen3-30B-A3B DAPO, 4k-response smoke, 8× MI355X |
| **Diffusion RL** | Validation reward **0.978** at step 300 (official best 0.975); **0.523** images/GPU/s vs 0.517 for the official run on 4× H200 | Qwen-Image (20B) full-parameter FlowGRPO, 8× MI350X |
| **Reproducibility** | 15 examples and the unit-test suite pass against recorded references in the published release image | One command per example; see {doc}`/examples/catalog` |

## News

- **[2026/11]** AtomRL ships inside [ROCm/ATOM](https://github.com/ROCm/ATOM) (`atomrl/`, [ROCm/ATOM#3355](https://github.com/ROCm/ATOM/pull/3355)) with a published release image and one-command reproduction of every example. See {doc}`/examples/catalog`.
- **[2026/11]** ATOM rollout can **pause and resume generation** around a weight update and **receive trained weights over RCCL** into resident GPU memory ([ROCm/ATOM#3059](https://github.com/ROCm/ATOM/pull/3059), [ROCm/ATOM#3058](https://github.com/ROCm/ATOM/pull/3058)). See {doc}`/advance/weight_sync`.
- **[2026/11]** **One-step off-policy and fully async training** on the Ray controller path: 2.7× faster on Qwen3-30B-A3B DAPO at matching accuracy. See {doc}`/advance/async_training`.
- **[2026/11]** **Diffusion RL**: Qwen-Image full-parameter FlowGRPO on 8× MI350X reaches validation reward 0.978; Lumen actor patches cut actor time by 8%. See {doc}`/examples/flowgrpo_training`.
- **[2026/11]** **Framework integrations**: verl and vime can use the AtomRL training engines and ATOM rollout through in-tree plugins. See {doc}`/advance/plugins`.
- **[2026/09]** The ATOM fixes AtomRL's rollout depends on (FP8 expert weight sync, CUDA graph release across sleep/wake) are merged upstream ([ROCm/ATOM#2028](https://github.com/ROCm/ATOM/pull/2028)).
- **[2026/08]** **DeepSeek-V4-Flash GRPO**: Megatron TP4/PP4/EP4 training with vLLM FP8 rollout on three nodes.
- **[2026/07]** MoE RL on Qwen3-30B-A3B with fused routing and R3 router alignment; Megatron-Core backend (TP/EP/DP, distributed optimizer, sequence parallelism); training–inference separation.
- **[2026/05]** **SDDD**: Eagle3 drafts for Kimi K2.5 and Qwen3-8B on MI350, with [Mooncake](https://github.com/kvcache-ai/Mooncake)/MORI RDMA transfer.
- **[2026/03]** [R3](https://arxiv.org/abs/2510.11370) router replay for stable MoE RL, and the [FP8-RL](https://arxiv.org/abs/2601.18150) stack with TIS/MIS rollout correction.

Work that is in review but not merged yet (score centering, bitwise train/inference consistency, RL observability, DeepSpeed for Lumen, NeMo-RL GRPO parity, and more) is tracked on {doc}`/roadmap`.

## Capabilities

| Category | Supported |
|---|---|
| Algorithms | GRPO, DAPO, PPO; FlowGRPO for diffusion models (via verl-omni); SDDD (Eagle3, DSpark) |
| Training | FSDP2, Megatron-Core (TP / EP / DP / PP / CP, sequence parallelism), LoRA |
| Rollout | ATOM, vLLM; colocated or on dedicated GPUs and nodes |
| Scheduling | Synchronous, one-step off-policy, fully async with partial rollout |
| Weight sync | CUDA IPC on one node; RCCL over RDMA across nodes |
| Quantization | FP8 rollout (blockwise W8A8), FP8 KV cache, FP8 training (hybrid E4M3/E5M2), MXFP8 / MXFP4 inference; TIS / MIS rollout correction |
| MoE | R3 routing replay, fused routing with aux loss, expert parallelism, MORI MoE dispatch |
| Kernels and communication | [AITER](https://github.com/ROCm/aiter) (ASM / FlyDSL / HIP / Triton), [MORI](https://github.com/ROCm/mori), [Mooncake](https://github.com/kvcache-ai/Mooncake) |
| Integrations | In-tree integrations for verl and vime; slime and miles are external compatibility targets with no in-tree adapter yet |
| Hardware | AMD Instinct MI300 / MI350 architecture coverage; the release image is validated on MI350X / MI355X (gfx950). MI450 is a target with no recorded run |

## Supported Models

"Validated" means a recorded smoke passed on the published ROCm release image; other rows state their evidence.

### RL models

| Workload | Model / checkpoint | Training backend | Rollout | Status |
|---|---|---|---|---|
| GRPO quick start | Qwen3-0.6B | FSDP2, BF16 or FP8 | ATOM | Validated, 1 GPU |
| DAPO / GRPO | Qwen3-8B-Base | FSDP2, BF16 or FP8 | vLLM or ATOM, BF16 or FP8 | Validated, 1×8 MI355X |
| DAPO / GRPO MoE | Qwen3-30B-A3B-Base | FSDP2 or Megatron EP=8 | vLLM or ATOM | Validated, 1–2 nodes; R3 is exercised on the vLLM path |
| GRPO MoE | DeepSeek-V4-Flash-BF16 | Megatron TP4 / PP4 / EP4 | vLLM FP8 | Three-node long-run recipe |
| FlowGRPO | Qwen-Image (20B DiT) | VeOmni, with optional Lumen actor patches | vLLM-Omni; Qwen3-VL-8B reward model | 300-step MI350X results recorded |
| DAPO / GRPO | Llama 3.1 8B Instruct | Dense FSDP2, including FP8 configs | vLLM or ATOM | Configuration coverage; not in the release smoke catalog |
| Other Llama/Qwen-style dense or routed-MoE checkpoints | Generic Megatron GPT bridge | Megatron | vLLM or ATOM | Compatibility path only; validate each architecture before use |

### SDDD models

| Teacher | Draft | Teacher execution | Transfer | Status |
|---|---|---|---|---|
| Qwen3-8B | Eagle3 | HF forward | — | Validated smoke, 1 GPU |
| Kimi K2.5 (1T MoE) | Eagle3 | ATOM MXFP4 or mixed BF16 | Mooncake / MORI | 1×8 MI350X long-run recipe |
| Kimi-K3 | DSpark (MLA draft) | ATOM DSpark proposer | Mooncake | Runtime support in ATOM; no recorded AtomRL distillation run |

### Backends

| Feature | FSDP2 | Megatron-Core |
|---|---|---|
| Dense FP8 training | Yes | Yes |
| MoE training | Limited | Yes |
| FP8 rollout (ATOM) | Yes | Yes |
| R3 router replay | Yes | Yes |
| Training–inference separation | Yes | Yes |
| Multi-node | Yes | Yes |

```{toctree}
---
maxdepth: 2
caption: Getting Started
---
quickstart/install
quickstart/quick_start
```

```{toctree}
---
maxdepth: 2
caption: Architecture
---
architecture
```

```{toctree}
---
maxdepth: 2
caption: Examples
---
examples/catalog
examples/grpo_training
examples/dapo_training
examples/ppo_training
examples/fp8_training
examples/flowgrpo_training
examples/sddd_training
```

```{toctree}
---
maxdepth: 2
caption: Advanced Features
---
advance/fp8_quantization
advance/moe_r3
advance/sddd
advance/distributed
advance/weight_sync
advance/async_training
advance/plugins
advance/algorithms
```

```{toctree}
---
maxdepth: 2
caption: API Reference
---
api/config
api/protocol
api/algorithms
api/quantization
api/moe
```

```{toctree}
---
maxdepth: 1
caption: Project
---
roadmap
```
