# MXFP4 Training

Lumen trains Linear layers in **MXFP4** on gfx950 (MI350 / MI355): 4-bit E2M1 values with an E8M0 shared scale per 32-element block, on the forward, dgrad and wgrad GEMMs. MXFP4 is a fixed recipe; it does not share the FP8 format selector.

## Enabling MXFP4

| Entry point | How |
|---|---|
| Megatron CLI | `--linear-fp4`. Mutually exclusive with `--linear-fp8`; passing `mxfp4` to `--linear-fp8-format` is rejected. |
| `LumenConfig` | `LumenConfig(format="mxfp4", lumen_linear=True, ...)`. The block size is fixed at 32; an explicit other value fails in `QuantConfig`. |
| Qwen3 FSDP example | `train_qwen3_fsdp.py --mode mxfp4` (LoRA SFT via `run_qwen3_fsdp_mxfp4_sft.sh`, full-parameter pretrain via `run_qwen3_fsdp_mxfp4_pretrain.sh`) |

`fp8_param_manager` cannot be combined with MXFP4: it replaces `nn.Linear` weights with FP8 storage before MXFP4 quantization, and MXFP4 already caches packed FP4 weights per master-weight version.

## BF16 tail

The MXFP4 recipes keep the **last 5 transformer layers in BF16**, matching the Megatron runs. With `--task pretrain` the FSDP script defaults to the same tail and requires `--lora-rank 0`.

## Optimizer hooks under FSDP

Any FSDP trainer that enables MXFP4 must call `atomrl.lumen.models.fsdp.register_quant_optimizer_hooks` after building its optimizer. Without it, the MXFP4 weight cache falls back to keying on the parameter's `_version`, which under FSDP tracks a reused all-gather buffer rather than the sharded parameter the optimizer updates. Every quantized layer then keeps training against its step-0 weights, with no error and a loss and grad norm that stop moving.

## Packed-FP4 all-gather (FSDP2)

Packed-FP4 parameter all-gather is opt-in and requires FSDP2:

```bash
torchrun --nproc_per_node=8 train_qwen3_fsdp.py \
  --model-name-or-path /model-qwen3 \
  --train-data-path /data/train.jsonl \
  --mode mxfp4 --fsdp-version 2 --fsdp-mxfp4-comm
```

`MXFP4_COMM=1` sets the same flag in the launchers. Without it, MXFP4 still quantizes Linear compute but FSDP communicates the BF16 master weights.

A weight is eligible for FP4 communication only if it is 2-D, MXFP4-patched, and shaped so each rank's row shard stays block-aligned (`N % (32 * world_size) == 0` and `K % 32 == 0`). Qwen3-8B's `lm_head` fails this and stays BF16. If the flag matches no weight at all, `apply_fsdp2` raises rather than all-gathering BF16 under a config whose logs read as compressed.

## Results

| Run | Hardware | Step time |
|---|---|---|
| Qwen3-8B Megatron pretrain, MXFP4 (runbook row 12) | 8× MI350X, GBS 8, seq 2048 | 294 ms (BF16 row 8: 312 ms) |
| Qwen3-8B FSDP2 LoRA SFT, MXFP4 (runbook row 13) | 8× MI350X, GBS 8, seq 2048 | 570 ms (FP8 blockwise2d row 11: 720 ms) |
| Qwen3-8B FSDP2 full-parameter pretrain, MXFP4 + `--aiter-attn --lumen-norm --fuse-rope` | 8× MI350X, GBS 16, seq 8192, median of steps 21–250 | 1,310 ms (MXFP4 alone 1,844 ms; BF16 1,951 ms) |

Launch commands are on the {doc}`/lumen/examples/runbook`. MXFP4 through upstream AITER MXFP4 APIs, a shared linear-quant CLI, and MXFP4 training for Kimi-K3 DSpark are in review; see {doc}`/lumen/roadmap`.
