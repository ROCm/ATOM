# Roadmap

This page lists AtomRL work that is **open or in draft and not merged into `main`**. Nothing here is available in the release image yet; descriptions and numbers are as reported in each pull request and may change during review. Last updated: 2026-12-03.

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

Lumen work ported from the standalone [ZhangDanyang-AMD/Lumen](https://github.com/ZhangDanyang-AMD/Lumen) repository; "(Lumen)" marks pull requests still open there.

### Quantization

| PR | Status | What |
|---|---|---|
| [Lumen#34](https://github.com/ZhangDanyang-AMD/Lumen/pull/34) | Open (Lumen) | Integrate upstream AITER MXFP4 APIs and make runbook examples 12/13 reproducible. |
| [Lumen#29](https://github.com/ZhangDanyang-AMD/Lumen/pull/29) | Open (Lumen) | Shared linear-quant CLI and the MXFP4 config chain. |
| [Lumen#28](https://github.com/ZhangDanyang-AMD/Lumen/pull/28) | Open (Lumen) | MXFP4 training for Kimi-K3 DSpark (the SDDD draft). |
| [Lumen#26](https://github.com/ZhangDanyang-AMD/Lumen/pull/26) | Open (Lumen) | Keep the tuned Qwen3 stack on AITER `main`. |

### Train/inference alignment

| PR | Status | What | Origin |
|---|---|---|---|
| [ROCm/ATOM#4031](https://github.com/ROCm/ATOM/pull/4031) | Open | Lumen ops for bitwise-equal training and ATOM rollout log-probs on Qwen3-8B and Qwen3-30B-A3B: row-invariant BF16 GEMM with a gfx950 tile table, FP8 blockscale bpreshuffle GEMM table, batch-invariant BF16 and per-1x128 FP8 MoE experts, and a Qwen3 model shared with the ATOM forward. | [Lumen#33](https://github.com/ZhangDanyang-AMD/Lumen/pull/33), [Lumen#36](https://github.com/ZhangDanyang-AMD/Lumen/pull/36) |

### Kernels and model patches

| PR | Status | What | Origin |
|---|---|---|---|
| [ROCm/ATOM#4033](https://github.com/ROCm/ATOM/pull/4033) | Draft | New `LumenConfig` switches, all off by default: `hf_attn_mask_fallback` (bool keep-masks become additive biases under `hf_attn_patch`), `sdpa_drop_true_masks` (drop SDPA masks declared all-True, CUDA-graph safe), `sdpa_aiter_backward` (PyTorch flash forward + AITER flash-attention backward), `aiter_layernorm` (affine BF16 `nn.LayerNorm` on AITER Triton), and `class_routes.patch_rmsnorm_class` (a model's own RMSNorm on AITER CK). | [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) |
| [ROCm/ATOM#4034](https://github.com/ROCm/ATOM/pull/4034) | Draft | RMSNorm input-gradient backward on AITER (`patch_rmsnorm_class(..., triton_backward=True)`) and LayerNorm + modulate for SimWAM. Waits for [ROCm/aiter#8979](https://github.com/ROCm/aiter/pull/8979) and [ROCm/aiter#8980](https://github.com/ROCm/aiter/pull/8980). | [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) |
| [ROCm/ATOM#4018](https://github.com/ROCm/ATOM/pull/4018) | Draft | Example: SimWAM Wan2.2-TI2V-5B VAE at NAVSIM GRPO shapes on AITER Triton (`aiter_conv`) and FlyDSL convolutions. On MI350X the FlyDSL encode takes 5.404 ms vs 7.372 ms for torch BF16 (1.36×). | [Lumen#32](https://github.com/ZhangDanyang-AMD/Lumen/pull/32) |
| [Lumen#38](https://github.com/ZhangDanyang-AMD/Lumen/pull/38) | Draft (Lumen) | Kimi-K3 / K3.1: train the KDA (Kimi Delta Attention) layer on AITER on MI350X. | — |
| [Lumen#31](https://github.com/ZhangDanyang-AMD/Lumen/pull/31) | Draft (Lumen) | MI450X: Wan2.1 single-GPU training test. | — |

### New model support (tracking issues)

| Issue | What |
|---|---|
| [Lumen#35](https://github.com/ZhangDanyang-AMD/Lumen/issues/35) | **Kimi-K3 and Kimi-K3.1** training kernel support: the AITER kernels each layer type needs (KDA, gated MLA / DSA, AttnRes, latent MoE, MXFP4), with shapes and per-kernel status. |
| [Lumen#37](https://github.com/ZhangDanyang-AMD/Lumen/issues/37) | **GLM-5.3** 22-layer SFT: training kernels and end-to-end support. |
