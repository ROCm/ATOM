# Qwen4-35B-A3B-FP8 on SGLang-ATOM (MI308X TP1)

Performance recipe for `Qwen4-35B-A3B-FP8` (`qwen4_exp`) on a single MI308X
with TP1 / EP1. It captures the `atom-sglang:qwen4-performance-v3` launch
contract and the TTFT / TPOT tuning recommendations measured on that stack
(OSL=2048, ISL∈{4098, 8192, 16384, 32768, 63488}, batch∈{1…48}).

Run inside the ATOM SGLang performance image (or an equivalent release image
that bundles ATOM + SGLang + AITER with the Qwen4 v3 fuse flags). Set
`MODEL_PATH` to the local checkpoint (for example
`/raid/models/Qwen4-35B-A3B-FP8`).

## Environment (v3 decode / MoE fuse flags)

```bash
export MODEL_PATH=${MODEL_PATH:-/raid/models/Qwen4-35B-A3B-FP8}
export PYTHONPATH=/app/sglang/python:/app/ATOM
export SGLANG_PLUGINS=atom_sglang
export SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=atom.plugin.sglang.models
export SGLANG_USE_AITER=1
export SGLANG_AITER_KV_CACHE_LAYOUT=nhd
export AITER_MOE_PADDING_SIZE=128
export FLYDSL_RUNTIME_CACHE_DIR=${FLYDSL_RUNTIME_CACHE_DIR:-/workspace/cache/flydsl}

# v3: must be 16 (do not reuse v2's 32)
export ATOM_REPLAYSSM_CACHE_LEN=16
export AITER_CONFIG_GEMM_BF16=${AITER_CONFIG_GEMM_BF16:-/app/configs/qwen4_bf16_tuned_gemm.csv}
unset AITER_CONFIG_FMOE AITER_USE_NT || true

# v3 decode / front-end fuse switches
export ATOM_QWEN4_EXP_GDN_FUSED_VERIFY=1
export ATOM_SGLANG_REPLAYSSM_FUSED_FRONT=1
export ATOM_QWEN4_EXP_AITER_HC_ROWS=16
export ATOM_QWEN4_EXP_QSA_FRONT=1
export ATOM_QWEN4_EXP_FUSED_QSA_METADATA=1
export ATOM_QWEN4_EXP_FUSED_SHARED_MLP=1
export ATOM_QWEN4_EXP_MOE_FRONT=1
export ATOM_QWEN4_EXP_PACKED_PROJ=1
export ATOM_QWEN4_EXP_PACKED_LM_HEAD=1
export ATOM_SGLANG_DRAFT_LM_HEAD_FP8=1
export ATOM_SGLANG_ASYNC_SEQ_LENS=1
```

### Performance-only simulated accept length

For **throughput-oriented** sweeps that need a fixed MTP accept length:

```bash
export SGLANG_SIMULATE_ACC_LEN=3
```

Unset this (and do not export it) for production serving or accuracy / real-MTP
evaluation. Simulated accept hides draft quality regressions in TPOT.

## Launch server (TP1)

```bash
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --trust-remote-code \
  --host 127.0.0.1 --port 30080 \
  --tp 1 --ep-size 1 \
  --attention-backend aiter \
  --kv-cache-dtype bf16 \
  --page-size 64 \
  --context-length 132096 \
  --max-running-requests 64 \
  --mem-fraction-static 0.88 \
  --chunked-prefill-size 32768 \
  --max-prefill-tokens 32768 \
  --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 64 \
  --speculative-algo=NEXTN \
  --speculative-num-steps=3 \
  --speculative-eagle-topk=1 \
  --speculative-num-draft-tokens=4 \
  --sampling-defaults openai \
  --mamba-radix-cache-strategy extra_buffer \
  --max-mamba-cache-size 330
```

Notes:

* **AITER long-context mem factor.** With `attention-backend aiter` and
  `context-length` > 8k, SGLang multiplies `--mem-fraction-static` by 0.85.
  Requesting `0.88` therefore lands near **0.75** effective KV budget. Confirm
  the printed fraction at startup; if KV is tight at ISL≥32k, raise the
  requested fraction carefully (for example 0.90–0.92) or shrink
  `--context-length` when 132k is not required.
* **Chunked prefill.** The measured v3 default used `chunked_prefill_size=16384`
  / `max_prefill_tokens=16384`, so ISL=64k paid ~4 chunks and inflated TTFT.
  Prefer **32768** (as above) unless you intentionally keep smaller chunks to
  interleave decode. Re-measure before changing further.
* **Prefill CUDA graph** was disabled in the measured server; decode graph was
  `full` with `max_bs=64`. Enabling prefill graph is an optional follow-up for
  mid-length ISL, not part of the validated v3 baseline.
* For bursty idle-server TTFT, consider
  `SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP=1` (see
  [Qwen3.8-Flash-Next](./Qwen3.8-Flash-Next.md)); it can slightly reduce
  steady-state throughput.

## Working points (measured, simulate ACC=3, OSL=2048)

| Goal | Suggested point | Observed |
| --- | --- | --- |
| Latency–throughput balance | ISL 8k–16k, concurrency **32** | TTFT ~0.4–0.5 s, TPOT ~8.3 ms, ~3k out tok/s |
| Peak total throughput | ISL **32768**, concurrency **48** | ~60.7k total tok/s (not the latency optimum) |
| Long context (64k) | concurrency **≤8** (prefer ≤4 for interactive) | ≥24 concurrent collapses TTFT/TPOT |

At ISL=63488 and concurrency ≥24, TTFT rose to tens of seconds and TPOT roughly
doubled versus ISL=32768 — a **KV / Mamba capacity cliff**, not a decode-kernel
regression. Cap `--max-running-requests` (or client concurrency) for 64k
workloads instead of pushing the short-context batch sizes.

## Benchmarking (TTFT-accurate)

The prior sweep used `num_prompts ≈ clamp(4 × concurrency, 8, 48)`. That
`np ≫ concurrency` pattern queues requests and creates a **false TTFT hump** at
mid concurrency (worst around concurrency 8–16) even when kernels are healthy.

For latency / TTFT / TPOT comparison:

```bash
# Prefer num_prompts == max_concurrency (PROMPT_MULTIPLIER=1)
RANDOM_RANGE_RATIO=1.0 \
  bash scripts/run_benchmark.sh "$MODEL_PATH" 30080 8192 2048 32 1
```

Or the dedicated helper (caps concurrency automatically for long ISL):

```bash
MODE=latency bash scripts/performance/qwen4_35b_mi308x_tp1_perf.sh sweep
```

For saturated throughput, a larger prompt multiplier (historical default ×10 in
`run_benchmark.sh`, or ×2–4) remains appropriate — just do not mix those
numbers into TTFT SLAs.

### Real MTP accept

```bash
unset SGLANG_SIMULATE_ACC_LEN
# restart the server, then:
MODE=latency bash scripts/performance/qwen4_35b_mi308x_tp1_perf.sh sweep
```

Record accept length from server decode logs together with TPOT. If real accept
stays well below ~2.5, tune speculative steps / draft tokens before further
kernel micro-optimizations.

## Optional follow-ups

1. Re-run the ISL×concurrency matrix with `num_prompts = concurrency` to remove
   queue bias from TTFT.
2. Sweep `chunked-prefill-size` ∈ {16k, 32k, 64k} at ISL=32k / 64k.
3. Confirm effective `mem_fraction` and raise it if KV usage leaves headroom.
4. Profile BS=32→48 TPOT step-up (MoE GEMM) under **real** accept length.
5. For higher 64k concurrency on one node, move beyond TP1 (TP2 / PD).

## Boundaries

* Validated performance口径: MI308X, TP1, EP1, BF16 KV, page size 64, NEXTN
  with simulate accept length 3. Other parallel sizes and images are outside
  this recipe's measurement set.
* `ATOM_REPLAYSSM_CACHE_LEN` must stay **16** for v3; do not carry forward v2's
  32.
* Simulated accept is for performance ranking only; remove it for accuracy and
  production traffic.
