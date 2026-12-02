# Performance

This page collects Lumen's measured results. Each section names its hardware and settings and links the example that reproduces it. Numbers from different sections were measured under different settings and are not comparable with each other.

## Nomenclature

- **GBS / MBS**: global / micro batch size.
- **Step time**: wall-clock time of one optimizer step; the median over the steps each section names.
- **Lossless**: the optimization leaves validation loss bit-identical. **Memory-for-speed**: it trades GPU memory for time without changing numerics.
- **FP8 delayed / hybrid**: E4M3 forward and E5M2 backward with delayed (amax-history) scaling. **FP8 blockwise / blockwise2d**: per-block scales (128×128 tiles for blockwise2d). **MXFP4**: 4-bit E2M1 with a shared scale per 32-element block.

## Lumen vs TransformerEngine (Megatron)

Qwen3-8B Megatron pretraining on 8× MI325X, MBS 2, GBS 128, seq 8192, TP 1, PP 1; steady-state step time and peak allocated memory. Reproduce with {doc}`/examples/qwen3`.

| Precision | Framework | Step time | Peak memory |
|---|---|---|---|
| BF16 | TransformerEngine | ~15.54 s | 133.8 GB |
| BF16 | Lumen | **~14.90 s (−4.1%)** | 138.5 GB |
| FP8 delayed | TransformerEngine | ~11.60 s | 137.8 GB |
| FP8 delayed | Lumen | **~10.44 s (−10.0%)** | 138.2 GB |

## FP8 LoRA SFT optimization ladder (FSDP)

Qwen3-8B LoRA SFT with FP8 blockwise2d on 8× MI308X. Validation loss is bit-identical across all stages. Reproduce with {doc}`/examples/qwen3`.

| Stage | Step time |
|---|---|
| FP8 baseline | 2784 ms |
| + frozen-weight cache + skip WGrad | 1912 ms |
| + no grad-ckpt + `SHARD_GRAD_OP` | 1542 ms |
| + bpreshuffle GEMM (FSDP1 best) | 960 ms |
| + FSDP2 + AITER attention + fused RMSNorm/RoPE | 634 ms |
| + RMSNorm-bwd large-M-small-N kernel (AITER) | 603 ms |
| + FP8 GEMM gfx942 tune (AITER) | 578 ms |
| + zero-copy RoPE layout (Lumen) | **568 ms** |

The BF16 reference takes ~1.73 s/step.

## MXFP4 training (gfx950)

Reproduce with {doc}`/advance/mxfp4_training`.

| Run | Hardware | Step time |
|---|---|---|
| Qwen3-8B Megatron pretrain, MXFP4 | 8× MI350X, GBS 8, seq 2048 | 294 ms (BF16: 312 ms) |
| Qwen3-8B FSDP2 LoRA SFT, MXFP4 | 8× MI350X, GBS 8, seq 2048 | 570 ms (FP8 blockwise2d: 720 ms) |
| Qwen3-8B FSDP2 full-parameter pretrain, MXFP4 + AITER attention, Lumen norm, fused RoPE | 8× MI350X, GBS 16, seq 8192, median of steps 21–250 | **1,310 ms** (MXFP4 alone 1,844 ms; BF16 1,951 ms) |

## Diffusion models on VeOmni

FSDP2 full-parameter SFT on 8× MI350X, GBS 8, 10 steps (median after step 1, three interleaved repeats). Reproduce with {doc}`/examples/veomni`.

| Workload | Stock | Config best | Lumen best | Total speedup |
|---|---:|---:|---:|---:|
| Qwen-Image 1024² online training | 1.855 s | 0.971 s | **0.680 s** | **2.73×** |
| Wan2.1 81×368×544 online training | 3.569 s | 2.654 s | **1.160 s** | **3.08×** |
| Wan2.1 video embedding | 2.027 s | 1.493 s | **0.340 s** | **5.96×** |

```{note}
The VeOmni tables were measured on an earlier experimental FlyDSL convolution path; the current in-package path (`atomrl.lumen.ops.conv`) needs to be re-measured.
```

In AtomRL's Qwen-Image FlowGRPO example, two of these patches cut actor time by 8%; see the [AtomRL performance page](https://rocm.github.io/ATOM/atomrl/about/performance.html).

## Runbook smokes

The 13-row {doc}`/examples/runbook` runs 20 steps per recipe on 8× MI350X (MBS 1, GBS 8, seq 2048) to check correctness after a change. At that batch and sequence length the FP8 rows are slower than BF16; the runbook checks numerics, not throughput.
