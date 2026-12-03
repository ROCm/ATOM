# Features and Roadmap

## Available now

- **One-call enablement** — `LumenConfig(...).enable(model)` patches an existing model for quantized training; the training loop and checkpoint format are unchanged. See {doc}`/lumen/quickstart/quick_start`.
- **FP8 training** — E4M3, E5M2, hybrid and MXFP8 formats with delayed, dynamic, per-token, blockwise and blockwise2d scaling; FP8 attention (DPA / MHA), FP8 weight gradients, FP8 activation store. See {doc}`/lumen/advance/fp8_training`.
- **MXFP4 training** — 4-bit Linear forward, dgrad and wgrad on gfx950, with a BF16 tail and packed-FP4 parameter all-gather under FSDP2. See {doc}`/lumen/advance/mxfp4_training`.
- **AITER kernels** — attention, GEMM (including pre-shuffled FP8 blockscale), normalization, RoPE, MoE, fused MLP, convolution, cross-entropy and quantization, with ASM → CK → Triton fallback.
- **Training backends** — Megatron-LM, PyTorch FSDP / FSDP2, DeepSpeed ZeRO-1/2/3 (ZeRO-1/2 with BF16 or Lumen FP8 compute, ZeRO-3 with BF16 compute), and VeOmni for diffusion models. See {doc}`backends`.
- **Distributed FP8** — FP8 parameter all-gather, FP8 parameter manager for FSDP2 and Megatron, compute–communication overlap, and [MORI](https://github.com/ROCm/mori) collectives and MoE dispatch. See {doc}`/lumen/advance/distributed`.
- **LoRA** — frozen-weight FP8 cache, skipped frozen-weight WGrad and FP8 base-weight storage. See {doc}`/lumen/advance/lora`.
- **Model patches** — Hugging Face SDPA on AITER, diffusers RMSNorm fusion, AITER convolutions, a local-shard AdamW for FSDP2, and a Megatron patch registry. See {doc}`/lumen/advance/feature_catalog` and {doc}`/lumen/advance/patch_registry`.
- **Train/inference alignment for RL** — Lumen is AtomRL's training engine; the same patches run in AtomRL's actors. See {doc}`AtomRL </index>`.

## Planned / in progress

The following are open or draft pull requests and tracking issues; the {doc}`/lumen/roadmap` page links each one with its status.

- **Train/inference-aligned kernels** — bitwise-equal training and ATOM rollout log-probs on Qwen3-8B and Qwen3-30B-A3B.
- **MXFP4** — upstream AITER MXFP4 APIs, a shared linear-quant CLI, and MXFP4 training for Kimi-K3 DSpark.
- **New model support** — Kimi-K3 / K3.1 (KDA, gated MLA / DSA, AttnRes, latent MoE) and GLM-5.3 training kernels.
- **More model patches** — SDPA mask handling, AITER flash-attention backward, AITER LayerNorm and model-class RMSNorm routing; a Wan2.2 VAE example.
- **New hardware** — MI450X Wan2.1 training test.
