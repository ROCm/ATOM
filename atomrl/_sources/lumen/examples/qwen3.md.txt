# Qwen3

Qwen3-8B recipes cover FSDP / FSDP2 LoRA SFT with FP8 blockwise2d, MXFP4 SFT and pretraining on gfx950, and Megatron pretraining in BF16, FP8 delayed and MXFP4. Qwen3-30B-A3B (128 experts) runs with FSDP2 and DP×EP. Source: [`examples/qwen3`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen/examples/qwen3), [`examples/qwen3-30b-a3b`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen/examples/qwen3-30b-a3b).

## Qwen3-8B LoRA SFT — FSDP + FP8 blockwise2d

LoRA SFT on 8 GPUs with PyTorch FSDP for sharding and Lumen FP8 **blockwise2d** (128×128 tiles) on the linears; attention and norm stay BF16. The data is alpaca-style jsonl `{instruction, input, output}` rendered through the Qwen3 chat template with an answer-only loss mask.

From `atomrl/lumen/`:

```bash
python examples/qwen3/scripts/download_model.py   --model_name Qwen/Qwen3-8B --output_dir /data/Qwen3-8B
python examples/qwen3/scripts/download_dataset.py --dataset_name tatsu-lab/alpaca --output_dir /data/alpaca

HOST_MODEL=/data/Qwen3-8B HOST_DATA=/data/alpaca \
TRAIN_FILE=train.jsonl VAL_FILE=validation.jsonl \
  bash examples/qwen3/run_qwen3_fsdp.sh
```

| Item | Value |
|---|---|
| Sharding | FSDP1 `FULL_SHARD` (or FSDP2 `fully_shard` via `FSDP_VERSION=2`), DP=8 |
| Precision | FP8 e4m3 blockwise2d on linears; attention and norm BF16 |
| LoRA | rank 16, alpha 32, dropout 0.1 on q/k/v/o/gate/up/down (~0.53% trainable) |
| Seq length / micro-batch / global batch | 2048 / 1 / 8 |
| Optimizer | AdamW (β = 0.9, 0.95; eps 1e-5; wd 1e-4), cosine to 0, grad clip 0.3, LR 4e-4, 200 steps |

### Optimization ladder (8× MI308X)

The base recipe is the unoptimized FP8 baseline (~2.78 s/step). Lossless and memory-for-speed optimizations bring it to **~568 ms/step**, faster than the BF16 reference (~1.73 s/step). Validation loss is bit-identical across all stages.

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

| Env flag | Effect | Type |
|---|---|---|
| `CACHE_FROZEN_WEIGHT=1` | Quantize the frozen LoRA base weight to FP8 once; also caches the DGrad transpose and skips the frozen-weight WGrad | lossless |
| `BPRESHUFFLE=1` | Pre-shuffle the cached FP8 weight → blockscale GEMM ~2.6× (needs `CACHE_FROZEN_WEIGHT`) | lossless |
| `AITER_ATTN=1` | AITER CK FMHA v3 attention instead of PyTorch AOTriton SDPA | lossless |
| `LUMEN_NORM=1` | Fused RMSNorm (`Qwen3RMSNorm` → `LumenRMSNorm`) | lossless |
| `FUSE_ROPE=1` | Fused RoPE (HF `apply_rotary_pos_emb` → AITER autograd RoPE) | lossless |
| `GRAD_CKPT=0` | Disable gradient checkpointing | memory-for-speed |
| `SHARDING=shard_grad_op` | ZeRO-2: params stay resident (pair with `GRAD_CKPT=0`) | memory-for-speed |
| `LIMIT_ALL_GATHERS=0` `FORWARD_PREFETCH=1` | Loosen FSDP all-gather throttling / prefetch | memory-for-speed |
| `FSDP_VERSION=2` | FSDP2 (`fully_shard`) | — |
| `FSDP_FP8_PARAM_STORAGE=1` | Store the frozen base as FP8 in the shard (all-gather FP8) — for models too large to cache the full FP8 weight; needs FSDP2 | memory |

Fastest 8B configuration (memory permitting):

```bash
FSDP_VERSION=2 CACHE_FROZEN_WEIGHT=1 BPRESHUFFLE=1 GRAD_CKPT=0 \
SHARDING=shard_grad_op LIMIT_ALL_GATHERS=0 FORWARD_PREFETCH=1 \
AITER_ATTN=1 LUMEN_NORM=1 FUSE_ROPE=1 MODE=fp8_blockwise2d \
HOST_MODEL=/data/Qwen3-8B HOST_DATA=/data/alpaca \
  bash examples/qwen3/run_qwen3_fsdp.sh
```

When memory is tight, drop `GRAD_CKPT=0` and `SHARDING`; the lossless flags alone still give about −31%.

## Qwen3-8B MXFP4 (gfx950)

`run_qwen3_fsdp_mxfp4_sft.sh` (LoRA SFT), `run_qwen3_fsdp_mxfp4_pretrain.sh` (full-parameter FSDP2 pretrain) and `run_pretrain_qwen3_8b_mxfp4.sh` (Megatron) are the MXFP4 launchers; `run_qwen3_fsdp.sh` rejects `MODE=mxfp4`. See {doc}`/lumen/advance/mxfp4_training` for the recipe, packed-FP4 all-gather and measured step times.

## Qwen3-8B Megatron pretraining (8× MI325X)

`run_pretrain_qwen3_8b.sh` runs BF16 or FP8 delayed/hybrid with the validated Lumen fusions on mock data:

```bash
bash examples/qwen3/run_pretrain_qwen3_8b.sh                 # FP8 delayed/hybrid, 50 steps
PRECISION=bf16 bash examples/qwen3/run_pretrain_qwen3_8b.sh  # BF16
```

FP8 mode enables fused quant+amax, fused cast-transpose, fused SwiGLU/norm quant, transpose cache and weight-quant-once, plus `--linear-fp8 --fp8-format hybrid --linear-fp8-scaling delayed`. BF16 keeps only the precision-agnostic fusions (SwiGLU, residual-norm).

Lumen vs TransformerEngine, same config (MBS 2, GBS 128, seq 8192, TP 1, PP 1), steady-state step time and peak allocated memory:

| Precision | Framework | Step time | Peak memory |
|---|---|---|---|
| BF16 | TransformerEngine | ~15.54 s | 133.8 GB |
| BF16 | Lumen | ~14.90 s (−4.1%) | 138.5 GB |
| FP8 delayed | TransformerEngine | ~11.60 s | 137.8 GB |
| FP8 delayed | Lumen | ~10.44 s (−10.0%) | 138.2 GB |

## Qwen3-30B-A3B MoE

Qwen3-30B-A3B (128 experts) trains with FSDP2 plus 2-D parallelism (DP × EP=8) on multi-node MI308X (`run_qwen3_30b_a3b_fsdp_mi308.sh`, `train_qwen3_30b_a3b_fsdp_ep8.py`). Megatron and FSDP pretraining for this model were sped up with SonicMoE and blockwise2d FP8 ([Lumen#13](https://github.com/ZhangDanyang-AMD/Lumen/pull/13), [#20](https://github.com/ZhangDanyang-AMD/Lumen/pull/20), [#21](https://github.com/ZhangDanyang-AMD/Lumen/pull/21), [#24](https://github.com/ZhangDanyang-AMD/Lumen/pull/24)). The same model is the MoE workhorse for AtomRL's DAPO and GRPO examples.
