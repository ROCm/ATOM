# Roadmap

This page lists AtomRL work that is **open or in draft and not merged into `main`**. Nothing here is available in the release image yet; descriptions and numbers are as reported in each pull request and may change during review. Last updated: 2026-12-02.

Status: **Open** = ready for review; **Draft** = still being validated or waiting on a dependency.

Development moved from [ZhangDanyang-AMD/Lumen-RL](https://github.com/ZhangDanyang-AMD/Lumen-RL) into ATOM with [ROCm/ATOM#3355](https://github.com/ROCm/ATOM/pull/3355). Most Lumen-RL pull requests opened before the move are being ported as new ATOM pull requests; the "Port of" column links the original.

## Algorithms and train/inference alignment

| PR | Status | What | Port of |
|---|---|---|---|
| [ROCm/ATOM#3980](https://github.com/ROCm/ATOM/pull/3980) | Open | **Score centering** ([arXiv 2609.20807](https://arxiv.org/abs/2609.20807)) for vLLM rollout on the Megatron-Native and FSDP2 backends: subtracts the sampler's expected score from the policy gradient, which removes the drift term that sampler/trainer mismatch (FP8 vs BF16 rollout, engine differences) adds to plain PG. Off by default (`algorithm.score_centering.enabled`). REINFORCE estimator plus correction with none, TIS or IcePop weights; vLLM returns the sampler's top-k head per token. | [Lumen-RL#47](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/47) |
| [ROCm/ATOM#4031](https://github.com/ROCm/ATOM/pull/4031) | Open | **Bitwise train/inference consistency on ATOM rollout** (`ATOMRL_CONSISTENT=1`) for Qwen3-8B and Qwen3-30B-A3B, BF16 and FP8: decode-aligned attention, row-invariant BF16 GEMM, batch-invariant BF16 and per-1x128 FP8 MoE experts, FP32 log-softmax scoring. Reported `mismatch/abs_diff = 0` and `k3_kl = 0` on every step over 100-step runs. | [Lumen-RL#48](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/48), [#54](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/54) |
| [ROCm/ATOM#3937](https://github.com/ROCm/ATOM/pull/3937) | Open | **GRPOPerf**: GRPO performance optimization on MI355X (in progress), benchmarked on NeMo-RL v0.8's GRPO performance cases and running NeMo-RL's GRPO (reference KL with the reference model kept in the actors, leave-one-out advantages, Math-Verify reward, `force_on_policy_ratio`, frozen router). Also requantizes FP8 experts in an RL weight sync, makes colocated Megatron weight sync and Megatron-native FP8 training work on Qwen3-30B-A3B, and builds the `…-261125` release image (16 examples pass). Adds an `atomrl-strategy-search` agent skill. | — |

## Training backends and memory

| PR | Status | What | Port of |
|---|---|---|---|
| [ROCm/ATOM#3880](https://github.com/ROCm/ATOM/pull/3880) | Open | Release the full-model staging memory after FSDP2 sharding. On Qwen3-30B-A3B over 7× MI300X with colocated vLLM, each actor held 123 GB through rollout and the first update ran out of memory; with the fix each actor settles at 21 GB and peaks at about 62 GB. | [Lumen-RL#55](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/55) |
| [ROCm/ATOM#3989](https://github.com/ROCm/ATOM/pull/3989) | Open | Load FSDP2 shards from CPU (`policy.training.fsdp_cfg.load_hf_shards_from_cpu`) and support `param_offload: true`: only the destination rank's shard is transferred, gradient norms are computed from CPU shards. | — |
| [ROCm/ATOM#4062](https://github.com/ROCm/ATOM/pull/4062) | Open | Load tied-embedding checkpoints that omit `lm_head.weight` (for example Qwen3-4B) in the Megatron engines. | [Lumen-RL#21](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/21) |
| [ROCm/ATOM#3980](https://github.com/ROCm/ATOM/pull/3980) | Open | Megatron trainer memory and checkpoint fixes found with score centering: `policy.training.max_memory_fraction` actor allocator cap, BF16 logits into the log-prob ops (worst-case bin peak 36.6 → 16.8 GiB), freeing the actor cache before IPC weight sync, and forcing Megatron's dist-checkpoint optimizer gather onto gloo (RCCL 2.27.7 corrupted large gathers). | [Lumen-RL#47](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/47) |
| [Lumen-RL#50](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/50) | Open (Lumen-RL) | Sharded data parallelism for the Megatron-native engine: PyTorch FSDP2 and Megatron FSDP. | not yet ported |
| [Lumen-RL#49](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/49) | Open (Lumen-RL) | ATOM IPC weight sync: stage oversized tensors in the receiver instead of sizing the sender's bucket. | not yet ported |

## Observability

| PR | Status | What |
|---|---|---|
| [ROCm/ATOM#4063](https://github.com/ROCm/ATOM/pull/4063) | Open | **AtomRL Insight P1** (RFC [ROCm/ATOM#3918](https://github.com/ROCm/ATOM/issues/3918)): a pluggable observability subsystem that records where an RL step's time goes across rollout, training and weight sync, data staleness, and how many generated tokens reach the loss. Non-blocking event bus with per-sink queues, run manifest and health file, trainer and rollout instrumentation, ATOM engine statistics, and a rocm-trace-lite profiler plugin. Off by default (`insight.enabled: false`); offline analysis and the Perfetto timeline follow in P2. |

## Examples

| PR | Status | What | Port of |
|---|---|---|---|
| [ROCm/ATOM#4033](https://github.com/ROCm/ATOM/pull/4033) | Draft | **SimWAM NAVSIM FlowGRPO** example (FlowGRPO for SimWAM's action expert on NAVSIM) with bit-identical and faster switch sets, plus new off-by-default `atomrl.lumen` switches for SDPA masks, AITER flash-attention backward and AITER LayerNorm. Fixes a hang in single-GPU ATOM rollouts. | [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) |
| [ROCm/ATOM#4034](https://github.com/ROCm/ATOM/pull/4034) | Draft | SimWAM NAVSIM kernel switches on AITER ops (exact gate, Triton RoPE, RMSNorm backward, LayerNorm + modulate). Stacked on #4033; waits for [ROCm/aiter#8979](https://github.com/ROCm/aiter/pull/8979) and [ROCm/aiter#8980](https://github.com/ROCm/aiter/pull/8980). | [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) |
| [Lumen-RL#46](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/46) | Open (Lumen-RL) | Kimi-K3 DSpark SDDD: Mooncake hidden-state transfer optimization (the PR reports a 40% improvement). | not yet ported |

## Framework integrations

| PR | Status | What |
|---|---|---|
| [ROCm/ATOM#3847](https://github.com/ROCm/ATOM/pull/3847) | Open | Sync the maintained plugin adapters for verl, VIME, MILES and slime with the current ATOM APIs; shared lifecycle, Megatron hook and SGLang-host rollout helpers; pinned framework revisions in dedicated plugin images. See {doc}`/advance/plugins`. |

## Lumen training engine

Lumen-side work (DeepSpeed support, MXFP4 through upstream AITER APIs, Kimi-K3/K3.1 and GLM-5.3 training kernels, Wan2.2 VAE) is tracked on the [Lumen roadmap](https://rocm.github.io/ATOM/lumen/roadmap.html).
