# Roadmap and work in review

This page lists Lumen work that is **open or in draft and not merged into `main`**. Descriptions and numbers are as reported in each pull request and may change during review. Last updated: 2026-12-02.

Status: **Open** = ready for review; **Draft** = still being validated or waiting on a dependency.

Lumen lives in ATOM as `atomrl.lumen` since [ROCm/ATOM#3355](https://github.com/ROCm/ATOM/pull/3355). Work started in the standalone [ZhangDanyang-AMD/Lumen](https://github.com/ZhangDanyang-AMD/Lumen) repository is being ported as ATOM pull requests; the "Origin" column links the original.

## Training backends

| PR | Status | What | Origin |
|---|---|---|---|
| [ROCm/ATOM#4041](https://github.com/ROCm/ATOM/pull/4041) | Open | **DeepSpeed ZeRO-1/2/3** integration: ZeRO-1/2 with BF16 or Lumen FP8 compute, ZeRO-3 with BF16 compute. Unsupported combinations (CPU/NVMe offload, DeepSpeed-native FP8, FP8 ZeRO-3, LoRA, FP8 attention) fail before the model is patched. FP8 optimizer invalidation, scaling-state checkpoint/resume, ZeRO-3 Hugging Face checkpoint loading; Llama2 and Llama 3.1 DeepSpeed entry points and a pinned ROCm example image. | [Lumen#25](https://github.com/ZhangDanyang-AMD/Lumen/pull/25) |

## Quantization

| PR | Status | What |
|---|---|---|
| [Lumen#34](https://github.com/ZhangDanyang-AMD/Lumen/pull/34) | Open (Lumen) | Integrate upstream AITER MXFP4 APIs and make runbook examples 12/13 reproducible. |
| [Lumen#29](https://github.com/ZhangDanyang-AMD/Lumen/pull/29) | Open (Lumen) | Shared linear-quant CLI and the MXFP4 config chain. |
| [Lumen#28](https://github.com/ZhangDanyang-AMD/Lumen/pull/28) | Open (Lumen) | MXFP4 training for Kimi-K3 DSpark (the SDDD draft). |
| [Lumen#26](https://github.com/ZhangDanyang-AMD/Lumen/pull/26) | Open (Lumen) | Keep the tuned Qwen3 stack on AITER `main`. |

## Train/inference alignment

| PR | Status | What | Origin |
|---|---|---|---|
| [ROCm/ATOM#4031](https://github.com/ROCm/ATOM/pull/4031) | Open | Lumen ops for bitwise-equal training and ATOM rollout log-probs on Qwen3-8B and Qwen3-30B-A3B: row-invariant BF16 GEMM with a gfx950 tile table, FP8 blockscale bpreshuffle GEMM table, batch-invariant BF16 and per-1x128 FP8 MoE experts, and a Qwen3 model shared with the ATOM forward. | [Lumen#33](https://github.com/ZhangDanyang-AMD/Lumen/pull/33), [Lumen#36](https://github.com/ZhangDanyang-AMD/Lumen/pull/36) |

## Kernels and model patches

| PR | Status | What | Origin |
|---|---|---|---|
| [ROCm/ATOM#4033](https://github.com/ROCm/ATOM/pull/4033) | Draft | New `LumenConfig` switches, all off by default: `hf_attn_mask_fallback` (bool keep-masks become additive biases under `hf_attn_patch`), `sdpa_drop_true_masks` (drop SDPA masks declared all-True, CUDA-graph safe), `sdpa_aiter_backward` (PyTorch flash forward + AITER flash-attention backward), `aiter_layernorm` (affine BF16 `nn.LayerNorm` on AITER Triton), and `class_routes.patch_rmsnorm_class` (a model's own RMSNorm on AITER CK). | [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) |
| [ROCm/ATOM#4034](https://github.com/ROCm/ATOM/pull/4034) | Draft | RMSNorm input-gradient backward on AITER (`patch_rmsnorm_class(..., triton_backward=True)`) and LayerNorm + modulate for SimWAM. Waits for [ROCm/aiter#8979](https://github.com/ROCm/aiter/pull/8979) and [ROCm/aiter#8980](https://github.com/ROCm/aiter/pull/8980). | [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) |
| [ROCm/ATOM#4018](https://github.com/ROCm/ATOM/pull/4018) | Draft | Example: SimWAM Wan2.2-TI2V-5B VAE at NAVSIM GRPO shapes on AITER Triton (`aiter_conv`) and FlyDSL convolutions. On MI350X the FlyDSL encode takes 5.404 ms vs 7.372 ms for torch BF16 (1.36×). | [Lumen#32](https://github.com/ZhangDanyang-AMD/Lumen/pull/32) |
| [Lumen#38](https://github.com/ZhangDanyang-AMD/Lumen/pull/38) | Draft (Lumen) | Kimi-K3 / K3.1: train the KDA (Kimi Delta Attention) layer on AITER on MI350X. | — |
| [Lumen#31](https://github.com/ZhangDanyang-AMD/Lumen/pull/31) | Draft (Lumen) | MI450X: Wan2.1 single-GPU training test. | — |

## New model support (tracking issues)

| Issue | What |
|---|---|
| [Lumen#35](https://github.com/ZhangDanyang-AMD/Lumen/issues/35) | **Kimi-K3 and Kimi-K3.1** training kernel support: the AITER kernels each layer type needs (KDA, gated MLA / DSA, AttnRes, latent MoE, MXFP4), with shapes and per-kernel status. |
| [Lumen#37](https://github.com/ZhangDanyang-AMD/Lumen/issues/37) | **GLM-5.3** 22-layer SFT: training kernels and end-to-end support. |

AtomRL-side work (score centering, RL observability, NeMo-RL GRPO parity, framework plugins) is tracked on the [AtomRL roadmap](https://rocm.github.io/ATOM/atomrl/roadmap.html).
