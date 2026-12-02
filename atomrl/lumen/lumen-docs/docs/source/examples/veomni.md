# Diffusion Models on VeOmni

Lumen accelerates diffusion-model training on [VeOmni](https://github.com/ByteDance-Seed/VeOmni) without modifying VeOmni or the installed AITER. Reusable optimizations are switched on through `LumenConfig`; `veomni_patches/` keeps only VeOmni-specific workarounds. Source: [`examples/perf-veomni`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen/examples/perf-veomni) ([English report](https://github.com/ROCm/ATOM/blob/main/atomrl/lumen/examples/perf-veomni/README_EN.md)).

## Results

Three-level ladder on 8× AMD Instinct MI350X (gfx950), FSDP2 full-parameter SFT, global batch 8, 10 steps (median after step 1, three interleaved repeats): the stock example → the best configuration-only tuning → Lumen on top of the best configuration.

| Workload | Stock | Config best | Lumen best | Config | Lumen on top | Total |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-Image 1024² online training | 1.855 s | 0.971 s | **0.680 s** | 1.91× | 1.43× | **2.73×** |
| Wan2.1 81×368×544 online training | 3.569 s | 2.654 s | **1.160 s** | 1.34× | 2.29× | **3.08×** |
| Wan2.1 video embedding (`offline_embedding`) | 2.027 s | 1.493 s | **0.340 s** | 1.36× | 4.39× | **5.96×** |

The configuration gains come from restoring VeOmni defaults that the example YAML overrides (`empty_cache_steps` 1 → 500; for Wan `num_workers` 0 → 2 and `pin_memory` true) and trading memory for time (no gradient checkpointing; for Qwen, no reshard after forward). Most of the Lumen gains come from the AITER fused attention backward (Qwen −12.5%, Wan −18.8%) and running the VAE in BF16 on FlyDSL convolutions (Wan training −44% in total, video embedding −77%).

```{note}
The performance tables were measured on an earlier experimental FlyDSL path. The current in-package convolution path (`atomrl.lumen.ops.conv`) needs to be re-measured.
```

## Lumen switches

| Switch | `LumenConfig` field | What | Numerics |
|---|---|---|---|
| `vae_bf16` | — (example) | Run the VAE in BF16 | SNR vs FP32 encode 50.4–50.7 dB (native BF16 50.3–50.4 dB) |
| `vae_conv` / `vae_conv_video` | `aiter_conv` | VAE `nn.Conv2d` / `nn.Conv3d` on AITER through `atomrl.lumen.ops.conv` (the tables above were measured on the earlier FlyDSL path; video path with T>1 and feature cache) | deterministic |
| `conv_pad_in_kernel` | — (example) | Causal-conv padding handled in the kernel | bit-identical latents |
| `sdpa_efficient` | `dit_sdpa_efficient` | Attention backward on AITER fused `fmha_bwd` | non-deterministic (FP32 atomic dQ); Qwen loss differs by up to 0.66% between repeats |
| `attn_triton_fwd` | `dit_sdpa_triton_forward` | DiT attention forward on AITER Triton | 52.5–52.9 dB vs FP32, same as the efficient backend |
| `rmsnorm_fuse` | `diffusers_rmsnorm_fuse` | diffusers RMSNorm forward fused into one kernel | 55.6 dB vs FP32 (original 52.6 dB) |
| `local_adamw` | `local_shard_adamw` | AdamW on the local FSDP2 shards | bit-identical |

## In RL

The same `rmsnorm_fuse` and `local_adamw` patches cut actor time by 8% in AtomRL's Qwen-Image FlowGRPO example; see the [AtomRL FlowGRPO page](https://rocm.github.io/ATOM/atomrl/examples/flowgrpo_training.html). A SimWAM Wan2.2 VAE example at NAVSIM GRPO shapes and new SDPA/LayerNorm switches for SimWAM are in review; see {doc}`/roadmap`.
