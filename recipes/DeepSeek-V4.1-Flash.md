# DeepSeek-V4.1-Flash

The native text backbone and the paged ModelRunner/Scheduler lifecycle are
usable. With `--kv_cache_dtype fp8`, eligible layers use AITER's
`fused_norm_rope_attn_rope_cast` by default over contiguous MXFP8 data and
scale planes. Its public `is_fused_norm_rope_attn_rope_cast_supported` query
owns device, shape and RoPE support; ATOM additionally requires MXFP8 Q
latents, eight-head output groups and a quantized `wo_a`. Other FP8 layers,
including FP4PTPC and BF16 projection configurations, retain
`mla_sparse_prefill_v41`; where AITER's MXFP8 sparse attention does not serve
the device (gfx942 today), they attend with a BF16 query over the MXFP8
planes, and the SGLang bridge refuses FP8 KV. See the [execution details](../docs/deepseek_v41_performance.md#cache-format-and-attention-boundary).
With FP4 KV,
`ATOM_DSV41_A8W4_ATTN=auto` (the default) uses AITER's V4.1 capability API
to select native A8W4. On eligible gfx950 configurations, OPUS takes
prequantized MXFP8 Q and returns BF16. On eligible gfx1250 configurations,
fused ASM takes raw BF16 Q and writes inverse-rotated MXFP8 output.
`ATOM_DSV41_A8W4_NORM_ROPE=1` (the default) folds KV RoPE and quantization
into the dual RMSNorm where supported. Setting
`ATOM_DSV41_A8W4_ATTN=off`, or using a query/backend that cannot run A8W4,
selects the BF16 adapter. BF16 KV uses the original V4 BF16 attention.
Chat, tool and reasoning-effort protocol integration is complete, and native
image requests support chunked prefill and request-owned embedding lifetime.

The reference revision is `dba1be0a40aa45a94ad051997016db3960a90277`, AITER is
pinned to `a53213dc474521a52ace1cecc079b70e3a0afafb` (it was
`2039d2b96cd547ebc52f8d55f5f29ec1b8290796` until the
[gfx942 (MI308X)](#gfx942-mi308x) section; the other sections' numbers predate
the change; gfx1250 needs a newer AITER, see
[gfx1250 (MI455X)](#gfx1250-mi455x)), and Engram builds on
ROCm/ATOM PR #2185. The primary deployment scope is TP4 with whole-expert EP
on MI355X GPUs. For measured TP2/TP4 no-EP, level-3 FULL AgentX performance,
see the [AgentX benchmark recipe](DeepSeek-V4.1-Flash-Agentic.md), using
fixed acceptance length 3.51. For MI455X, see [gfx1250 (MI455X)](#gfx1250-mi455x);
for MI308X, [gfx942 (MI308X)](#gfx942-mi308x).

| Capability | Status |
|---|---|
| Nested configuration, CSA2 topology, format schema | Complete |
| Native FP8/FP4 weights and kernel interfaces | Complete |
| Single-Pass mHC, MoE arithmetic, Engram math and history | Complete |
| Full-layer text execution | Implemented |
| Paging, batching and request-state lifecycle | Complete |
| Chat, tools and reasoning-effort protocol | Complete |
| Vision and image requests | Implemented; [visual quality remains unstable](../docs/deepseek_v41_vision.md#current-limitations) in eager and FULL graph modes |
| Multimodal chunking and embedding lifetime | Supported; output can vary with chunk size |
| Packed cache, native quantized experts and graph execution | Implemented; see [memory and numerical limits](../docs/deepseek_v41_performance.md#memory-and-numerical-limits) |
| FP8 (MXFP8) KV cache (`--kv_cache_dtype fp8`; BF16 and FP4 also accepted) | Complete on the original path and in mono; 1.84x the rows of the BF16 pool, GSM8K within the BF16 baseline's spread |
| FP8 (default) or FP4 (`--index_cache_dtype fp4`) index plane, paged scorer, whole-forward target graph | Complete; a decode step is the draft's replay plus the target's, and prefill scores in the plane too |
| DSpark speculation and accepted-prefix state commit | Fixed-width lifecycle supported at level 0; [quality and throughput acceptance remain incomplete](../docs/deepseek_v41_dspark.md#current-limitations) |
| Candidate-only indexing, Engram residency and fusion | Partial: Engram UVA/overlap and fusions exist. Visibility-sized scratch, candidate-only Reindex and HBM residency remain |
| Fused decode (mono) for decode and DSpark verify steps and the draft backbone | On by default (`ATOM_MONO_ENABLE`) on the deployments `config.config_refusal` and `config.atom_refusal` admit; see [Fused decode](#fused-decode-mono) |
| Decoder SWA bounded replay (the decoder on each prompt's last window rows) | On by default (`--no-decoder-swa-bounded-replay`); see [the runtime guide](../docs/deepseek_v41_runtime.md#decoder-swa-bounded-replay) |
| Encoder SWA bounded replay (no state checkpoints; a hit rebuilds one PAGE) | On by default (`--no-encoder-swa-bounded-replay`); see [the runtime guide](../docs/deepseek_v41_runtime.md#encoder-swa-bounded-replay) |
| P/D disaggregation (Mooncake, MoRIIO fabric) | Mooncake 1P1D TP2+TP2 validated with DSpark (gsm8k and AgentX c32); standalone MoRIIO with `moriio_backend: fabric`, explicit `kv_role`, and consumer `moriio_mode: write` validated on 2-node MI455X 1P1D DEP4+DEP4 (TP1 DP4 EP4 per side, fp4 KV/index, CUDA graphs, `ATOM_MORI_V2=1`, DSpark 5, `ATOM_ENGRAM_UVA=0` to skip memfd page-locking during accuracy validation — not required by fabric; GSM8K 3-shot 0.9227 strict / 0.9227 flexible ± 0.0074; RDMA MoRIIO and `multi` with MoRIIO stay refused). See [the PD guide](pd_disaggregation_guide.md#deepseek-v41-flash) |
| TP4 with routed experts sharded across TP instead of whole-expert EP | Supported; relative throughput is workload-dependent |
| TP2 no EP | GPU benchmark completed at level 3 FULL; see the [AgentX recipe](DeepSeek-V4.1-Flash-Agentic.md) for commands and measured points |
| Other TP sizes | Configuration tests cover TP1/2/4/8 and dimension divisibility; this does not establish GPU or quality validation for TP1. TP8 starts on gfx950 through the shared expert's in-place K pad, 288 -> 320 (`fp8_group32_k_pad_align`; the pad goes away with ROCm/aiter#7967). GSM8K at TP8 (MI355X, 1,319 questions, 64 in flight, real acceptance): 0.9727 strict / 0.9719 flexible on ATOM's path |

The full-layer path remains the numerical and performance baseline. CED and
bounded replay are approximate modes with separate quality gates and cache
provenance. Model math, cache ownership, Engram preparation and graph execution
have separate implementations.

## Run and validate

Development and acceptance currently use `--level 0` (or
`CompilationConfig(level=0)`). Add `--enforce-eager` when isolating a failure;
level 0 also supports the existing FULL decode CUDA graphs. Level-3 compiler
correctness is deferred and is not part of the current acceptance claim.

See the [runtime guide](../docs/deepseek_v41_runtime.md) for paged execution and
supported configuration. The [protocol guide](../docs/deepseek_v41_protocol.md)
covers numeric reasoning effort, tool calls and multi-turn history. The runtime
validates unsupported combinations before loading weights. Arithmetic is judged
against the published model through the `ATOM_DSV41_REFERENCE` unit tests, and
quality end to end through `lm_eval`.

For a bounded real-checkpoint TP4 scheduler regression:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 \
AITER_REUSE_IDENTICAL_COMM_GROUPS=1 OMP_NUM_THREADS=4 \
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
torchrun --standalone --nproc_per_node=4 \
  -m tests.attentions.deepseek_v41.validate_runtime \
  --model /mnt/DeepSeek-V4.1-Flash --cache-dtype fp4 --graph \
  --output /tmp/v41-runtime.json
```

Omit `--graph` and use `--cache-dtype bf16` for the uncaptured BF16 baseline.
[Cache format and graph execution](../docs/deepseek_v41_performance.md)
describes what is packed and what is captured.

Weights remain native FP8 32x32 or FP4 group32. Dense projections use native
FP8 microscaling MFMA (`tl.dot_scaled`) with FP32 accumulation; the grouped
`wo_a` keeps its FP8 weight in AITER's batched MXFP8 GEMM, its input quantized
by the fused inverse RoPE. Routed experts reuse V4/FusedMoE's configured kernels,
with numerical behavior described in the cache and graph guide. They
run under whole-expert EP or shard across TP, whichever the launch selects.
V4.1 initializes the same distributed environment as every other model and has no
collective policy of its own.

## Shared Mooncake Store across data-parallel ranks

A Mooncake Store shared by every DP rank lets a request run on any rank and load
the prefix another rank computed, so requests need no session affinity. Start a
Mooncake master (with its HTTP metadata server) and a DRAM owner on the host, then
start the server with the Store as the offload tier and the `share_cache` router:

```bash
export ATOM_KV_OFFLOAD=mooncake_store
export ATOM_KV_OFFLOAD_EXTRA_CONFIG='{
  "mooncake_store.master": "127.0.0.1:19861",
  "mooncake_store.metadata": "http://127.0.0.1:19862/metadata",
  "mooncake_store.protocol": "rdma",
  "mooncake_store.rdma_devices": "<rdma device>",
  "mooncake_store.local_hostname": "127.0.0.1"}'
python -m atom.entrypoints.openai_server --model <V4.1 checkpoint> \
  --enable_prefix_caching --enable-dp-attention -tp 4 \
  --dp-load-balance share_cache
```

- `share_cache` needs `--enable_prefix_caching` and `ATOM_FRONTEND_PREFIX_HASH=1`
  (the default), and excludes `ATOM_DP_SESSION_AFFINITY=1`. It places a request on
  the rank with the least prefill left, charging it only what it will compute.
- The Store tier loads from 512 tokens (`OFFLOAD_MIN_LOAD_TOKENS`) and starts a load
  as soon as the lookup answers (early tier load), without a flag.
- Set `ATOM_PREFILL_DELAYER_TARGET_FILL=0.8` (default 0.9). At 0.9 a DP4 shared
  Store had a median TTFT well above main's; at 0.8, against main with session
  affinity (DP4, AgentX, 1800 s, same time, MI355X), 256 concurrency gave throughput
  +5.2%, mean TTFT -50.9%, median -17.0%, ITL -1.6%; 512 gave +4.7%, -31.4%, -41.2%,
  and ITL +2.8%.
- Use one Store every DP rank reaches. `share_cache` refuses
  `mooncake_store.pools` that name more than one (master, metadata) pair:
  each worker reads its own NIC's pool, so a request placed on another rank
  would miss every load. NIC aliases of one pair are accepted.
- Give the owner enough DRAM for the prefixes you expect (768 GB held a 30-minute
  agentic run at 256 concurrency), and watch `OFFLOAD-STORE-STATS`: repeated
  `NO_AVAILABLE_HANDLE` failures mean the master dropped the owner's segment (raise
  the master's `--client_ttl` if the owner can be starved of CPU while the engine
  starts).
- Prefill/decode disaggregation: on the prefill side set the same variables and
  add the Mooncake transfer connector (`kv_role: kv_producer`) through
  `--kv-transfer-config`; ATOM composes the two into one `multi` connector. The
  decode side runs the Mooncake consumer only and does not use the Store.
  `share_cache` accepts that composite on the prefill side.

## gfx1250 (MI455X)

V4.1 runs on gfx1250 at TP4 (`--level 0`, BF16 KV, FP8 index), with or without
DSpark, and at DEP4 (EP + DP attention). On gfx1250 its FP8 linears, the grouped
`wo_a` and the FP8 index scoring run on AITER's FlyDSL kernels:

- FP8 linears and `wo_a`: the batched mxfp8_32 GEMM, which reads the 32x32
  weight scale as stored. The 32x32 linears, including DSpark's `main_proj`
  and Engram's `wkv`, are held preshuffled on gfx1250 as on gfx950. A K that
  128 does not divide (the shared expert's down projection at TP4, K = 576)
  runs as a ragged last k-tile.
- FP8 index scoring: `flydsl_fp8_paged_mqa_logits`, over the same packed,
  preshuffled 8-row-page cache.

gfx1250 needs a newer AITER than the pin above, at least
`c1dc1e6400288576b9390043524a39db2407c1f5` (which includes
[#10032](https://github.com/ROCm/aiter/pull/10032) — its mxfp8_32 GEMM takes an
N that is a multiple of 32 but not of 128, and its all-gather falls back when
the custom communicator is unusable — and
[#10359](https://github.com/ROCm/aiter/pull/10359), whose fused `gate_up`
SwiGLU + MXFP8 quant names the shared expert imports at construction; building
V4.1 on gfx1250 against an older AITER fails with an `ImportError`).

The optional `AITER_DSV41_PROFILE=tp4_c16` and `AITER_DSV41_PROFILE=dep4`
recipes additionally require an AITER build containing
[#10199](https://github.com/ROCm/aiter/pull/10199). The default runner does
not require those extensions.

What differs from gfx950:

- **The per-layer mono kernels are gfx950-only** (wave64, `permlane32`). On
  gfx1250 the deployment check refuses them and logs `V4.1 mono decode off:
  arch gfx1250`. gfx1250 has its own fused decode instead, the
  [single-launch step](#gfx1250-single-launch-decode-step), switched like the
  gfx950 mono decode (`ATOM_MONO_ENABLE`, on by default); with
  `ATOM_MONO_ENABLE=0`, or a deployment it refuses, DSpark's draft passes and
  verify steps take the original, unfused path.
- **The router GEMV** (bf16 MFMA) is gfx950-only; gfx1250 uses the regular gate.
- **FP4 index interface.** With
  `--index-cache-dtype fp4`, gfx1250 uses natural query/cache rows with AITER's
  H32 OPUS MQA API, including full-layer and candidate tables and packed logits.
  Requires AITER [#7128](https://github.com/ROCm/aiter/pull/7128) and
  [#6952](https://github.com/ROCm/aiter/pull/6952). The single-launch step needs
  this format. On the original path (TP4, DSpark, FP4 KV) GSM8K is 0.965 (T=0,
  1319 questions). On gfx950, FP4 defaults to the OPUS
  scorer with MFMA cache layout; set `ATOM_V4_UNIFIED_MQA=flydsl` before
  startup to use the FlyDSL scorer and its page-8 layout.
- **`--level 0`.** A first `--level 3` start can stall while ranks compile and
  autotune at different times.

TP4. For DSpark with the
[single-launch step](#gfx1250-single-launch-decode-step), add
`--method dspark --num-speculative-tokens 5` and use
`--kv_cache_dtype fp4 --index-cache-dtype fp4`; with the FP8 index below, DSpark
takes the original path:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 ATOM_DISABLE_MMAP=true \
AITER_REUSE_IDENTICAL_COMM_GROUPS=1 HF_HUB_OFFLINE=1 \
python3 -m atom.entrypoints.openai_server \
  --model /models/deepseek-ai/DeepSeek-V4.1-Flash --trust-remote-code \
  --server-port 8000 -tp 4 \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 \
  --gpu-memory-utilization 0.9 \
  --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --block-size 16 --level 0 --max-num-seqs 64 \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,12,16,24,32,40,48,56,64]'
```

DEP4 (EP + DP attention, MegaMoE over mori v2):

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 ATOM_DISABLE_MMAP=true \
AITER_REUSE_IDENTICAL_COMM_GROUPS=1 HF_HUB_OFFLINE=1 \
MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250 \
ATOM_MORI_V2=1 MEGA_DISPATCH_WIRE=fp4 ATOM_MEGA_COMBINE_WIRE=fp4 \
ATOM_MOE_GU_ITLV=1 ATOM_DP_LM_HEAD_MODE=allgather MORI_SHMEM_HEAP_SIZE=16G \
python3 -m atom.entrypoints.openai_server \
  --model /models/deepseek-ai/DeepSeek-V4.1-Flash --trust-remote-code \
  --server-port 8000 -tp 4 --enable-expert-parallel --enable-dp-attention \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 \
  --gpu-memory-utilization 0.9 \
  --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --block-size 16 --level 0 --max-num-seqs 512 \
  --cudagraph-capture-sizes '[1,2,4,8,16,32,48,64,96,128,192,256,320,384,448,512]'
```

`--max-num-seqs` counts per DP rank. If the image's mori loads only
`libamd_smi.so.<N>`, point `MORI_AMD_SMI_PATH` at it.

DP attention shares Engram tables through memfd by default. These tables
remain userptr-backed and page migration can still evict GPU queues, even
when other pinned host allocations use GTT. Set `ATOM_ENGRAM_DP_IPC=1` on
every DP rank to opt into GTT-backed table sharing through ROCr IPC.

Validation on MI455X, GSM8K 3-shot on the full test set (`lm_eval
local-completions`, `num_concurrent=32`):

| Launch | GSM8K |
|---|---|
| TP4 | 0.926 |
| TP4 + DSpark (5 speculative tokens) | 0.926; acceptance about 50% on these prompts |
| DEP4 | 0.916 |

The DEP4 gap to TP4 has not been investigated; its fp4 dispatch / combine wire
is the first suspect.

### Flash serving profile (`AITER_DSV41_PROFILE`)

With `AITER_DSV41_PROFILE` set to `tp4_c16` or `dep4` on a native V4.1-Flash
checkpoint, `admit` (`atom/models/deepseek_v41/flash_profile.py`) selects
`FlashModelRunner` and binds the profile's model, block, attention, MoE, and
DSpark subclasses once at construction (requiring FP4 KV, FP4 index, 128-token
pages, 16384 prefill chunk / token budget, `--level 0`, `--method dspark
--num-speculative-tokens 5`, `ATOM_MONO_ENABLE=0`, standard `moe_backend`, and
static disk weights without `ATOM_PRELOAD`, `ATOM_ENABLE_RECAPTURE`, or
`ATOM_KV_OFFLOAD`; any partial or unsupported configuration raises `ValueError`
naming why). When `AITER_DSV41_PROFILE` is unset or `0` (the default), every
V4.1 deployment runs the default runner and classes unchanged.

TP4 compact (`tp4_c16`, `C16`, `--max-num-seqs 64`, reserves
`c16_phase2.RESERVE_BYTES` = 118 GiB per GPU via `_kv_budget_extra_reserve`
before KV pool sizing; `ATOM_DECODER_GRAPH_SIZES` controls decoder stages while
`--cudagraph-capture-sizes` covers up to 64 concurrent sequences):

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
ATOM_MONO_ENABLE=0 AITER_DSV41_PROFILE=tp4_c16 \
ATOM_SPEC_LOSSLESS_SAMPLING=0 ATOM_GC_THRESHOLD=20000,50,50 \
ATOM_DECODER_GRAPH_SIZES=1,2,3,4,5,6,7,8,12,16 \
AITER_PREFER_LAMPORT_PLAIN_AR=1 \
AITER_CUSTOM_AR_MIN_SIZE=131072 AITER_CUSTOM_AR_MAX_SIZE=8388608 \
FLYDSL_GPU_ARCH=gfx1250 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=1 HSA_XNACK=1 \
HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0 \
python3 -m atom.entrypoints.openai_server \
  --model /models/deepseek-ai/DeepSeek-V4.1-Flash --trust-remote-code \
  --host 0.0.0.0 --server-port 8000 -tp 4 \
  --kv_cache_dtype fp4 --index-cache-dtype fp4 \
  --gpu-memory-utilization 0.9 \
  --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --level 0 --max-num-seqs 64 \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,12,16,24,32,40,48,56,64]' \
  --method dspark --num-speculative-tokens 5 \
  --disable-uvicorn-access-log
```

DEP4 (`dep4`, `--max-num-seqs 64` for `C64` / `C128` or `--max-num-seqs 128` for
`C32` / `C256` per DP rank, reserves `dep4.reserve_bytes` = 17.36 GiB at 64 seqs
or 17.86 GiB at 128 seqs per GPU via `_kv_budget_extra_reserve` before KV pool
sizing, including one aligned 26 MiB shared gate layout per layer). Keep
`ATOM_MEGA_COMBINE_WIRE` at its `bf16` default for prefill numerics.
`AITER_EPS_DIRECT=1` applies on eligible decode steps.
This profile uses staged S1F dispatch with an external shared output and unit
routed scale. Leave `AITER_MOE_LOC` unset: grouped IOD placement uses
`AITER_IOD_PLACE`, not the separate megakernel layout. Keep `AITER_MEGAKERNEL`
disabled; the persistent protocol uses different routing-weight rounding.

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
ATOM_MONO_ENABLE=0 AITER_DSV41_PROFILE=dep4 \
ATOM_SPEC_LOSSLESS_SAMPLING=1 ATOM_ENGRAM_DP_IPC=1 ATOM_DP_SESSION_AFFINITY=1 \
ATOM_DP_LM_HEAD_MODE=allgather ATOM_MORI_V2=1 MEGA_DISPATCH_WIRE=fp4 \
MORI_SHMEM_HEAP_SIZE=17179869184 MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250 \
AITER_MEGAKERNEL=0 AITER_MEGA_S1F=1 AITER_COMBINE_ADAPTIVE_BLOCK=1 \
AITER_EPS_DIRECT=1 AITER_COMBINE_FUSE_SYNC=0 AITER_PREFILL_IOD=0 \
ATOM_ENGRAM_UVA=1 ATOM_GC_THRESHOLD=20000,50,50 ATOM_DISABLE_MMAP=true \
AITER_REUSE_IDENTICAL_COMM_GROUPS=1 HIP_FORCE_DEV_KERNARG=1 \
HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 HSA_ENABLE_SDMA=1 HSA_USE_SVM=1 HSA_XNACK=1 \
HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0 \
python3 -m atom.entrypoints.openai_server \
  --model /models/deepseek-ai/DeepSeek-V4.1-Flash --trust-remote-code \
  --host 0.0.0.0 --server-port 8000 -tp 4 \
  --kv_cache_dtype fp4 --index-cache-dtype fp4 \
  --gpu-memory-utilization 0.9 \
  --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --level 0 --max-num-seqs 64 \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,12,16,24,32,40,48,56,64]' \
  --method dspark --num-speculative-tokens 5 \
  --disable-uvicorn-access-log \
  --enable-expert-parallel --enable-dp-attention \
  --all2all-backend high-throughput --api-server-count 4
```

For `C32` and `C256` (`--max-num-seqs 128`), extend `--cudagraph-capture-sizes`
to `'[1,2,3,4,5,6,7,8,12,16,24,32,40,48,56,64,80,96,112,128]'`. If the image's
mori loads only `/opt/rocm/lib/libamd_smi.so.27`, export
`MORI_AMD_SMI_PATH=/opt/rocm/lib/libamd_smi.so.27`.

## gfx942 (MI308X)

V4.1 runs on gfx942 at TP4 (`--level 0`, BF16 KV, FP8 index), with or without
DSpark, from the FP4PTPC checkpoint (`quant_method: w8a8_fp8`): the native
checkpoint with its dense linears stored as per-channel FP8.

- **Routed experts.** FP4 in the checkpoint, converted to per-channel FP8 at
  load by the `--online_quant_config` below. It is required: the model
  refuses to build unless every routed expert is converted, the draft's
  included, and the backbone's per-channel FP8 shared expert runs in their
  fused slot. Expert parallel and data parallel are refused. As with any
  online quant config, the comm-fused MoE backend is off.
- **BF16 fallback.** AITER has no group32 FP8 GEMM on gfx942, so the linears
  the checkpoint keeps native 32x32 (`wo_a` and DSpark's draft) are
  dequantized to BF16 at load. At TP4 that costs 0.31 GiB more per GPU for
  `wo_a`, and with DSpark another 0.21 GiB for the draft.
- **AITER.** Needs [#8086](https://github.com/ROCm/aiter/pull/8086) (the
  group32 GEMM query) and [#8178](https://github.com/ROCm/aiter/pull/8178)
  (the clamped per-channel FP8 MoE at this checkpoint's 576-wide TP4
  intermediate). The pin above has both.

TP4 (add `--method dspark --num-speculative-tokens 5` for DSpark):

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 \
AITER_REUSE_IDENTICAL_COMM_GROUPS=1 HF_HUB_OFFLINE=1 \
python3 -m atom.entrypoints.openai_server \
  --model <FP4PTPC checkpoint> --trust-remote-code \
  --server-port 8000 -tp 4 \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 \
  --gpu-memory-utilization 0.85 \
  --max-num-batched-tokens 8192 --attn-prefill-chunk-size 8192 \
  --block-size 16 --level 0 --max-num-seqs 64 \
  --cudagraph-capture-sizes '[1,2,4,8,16,32,48,64]' \
  --online_quant_config '{"layer_quant_config": {"*.ffn.experts*": "ptpc_fp8"}}'
```

Validation on MI308X, GSM8K 3-shot on the full test set (`lm_eval
local-completions`, `num_concurrent=32`):

| Launch | GSM8K |
|---|---|
| TP4 | 0.925 |
| TP4 + DSpark (5 speculative tokens) | 0.927; acceptance about 56% on these prompts |

## Fused decode (mono)

A decode or DSpark verify step (routed by its rows alone, however they split
into requests) runs as persistent kernels a layer
(`atom/models/deepseek_v41/mono/`): K1 (mHC seam, attention norm, q / kv
projections, the indexer query) and K2, which runs K2a (the indexer's scores
and top-k at any context length, the sparse decode attention, the output
projections and their all-reduce, the FFN seam) and then K2b (the MoE and its
all-reduce) in one launch; where the layer kernel serves the step, K1 and K2
of a layer are one launch (`kernels/layer.py`, a compressing layer's
compressor in it). Each step width has its own kernel builds, every key from
the deployment's plan (`build_plan.StepPlan`, made once at install). The
compressor, the Engram gate, the final norm and LM head and the draft's
context write run in launches of their own where built, else on the original
modules. The DSpark draft's block backbone (its three window-only stages)
runs on the same kernels, after a prefill as after a decode, its head and
Markov sampler in one launch where built. A step runs up to the rows its
plan's widest step holds (`build_plan.widest_step`); under DP attention with
`--moe-backend mega` the steps past the mono MoE's widest take MegaMoE for the
MoE. It is on by default; `ATOM_MONO_ENABLE=0` turns it off. The deployments
it serves are what `config.config_refusal` (the premises shared with the hi
monokernels) and `config.atom_refusal` (ATOM's kernels' own) let through,
each refusal with its reason (see
`ATOM_MONO_ENABLE` in the [environment variable
guide](../docs/environment_variables.md)); any other deployment, and every
other target step (prefill, more rows), keeps the original path.

The routed experts run A8W4 (MXFP4 weights, MXFP8 activations, gate / up
interleaved: the checkpoint reference's precision), read in place from the
MoE's own tensors; any other layout is refused when the weights bind.

Against the original path on the same inputs (`ATOM_MONO_CHECK=1` with
`--enforce-eager`), every target layer's outputs and the indexer's selection
are bit-identical against the original run 6 rows at a time: the original
decode attention picks its splits from a call's rows, while the mono attention
keeps a 6-row call's order, so a row's result never depends on the other rows
of its step. The draft's attention sums its keys in another order than the
original draft's Triton kernel, so the draft is not; its acceptance is
unchanged. Measured on MI355X, TP4, `--level 0` with FULL graphs (2026-09-29;
a step is the draft's pass plus the target's verify, GSM8K run at the step's
request count):

| Requests a step | Step time, mono (graph trace) | Step time, original | GSM8K 3-shot, mono / original | Acceptance, mono / original |
|---|---|---|---|---|
| 1 | 3.7 ms | 10.9 ms | 0.9219 / - | 50.3% / - |
| 2 | 5.1-6.3 ms | 11.3 ms | 0.9158 / 0.9265 | 50.2% / 50.2% |

The kernels are built for the TP size of the deployment (TP2, TP4 or TP8;
`kernels/dims.py` holds every per-rank width). TP4's kernels are unchanged
instruction for instruction. At TP2 (2026-09-30, MI355X, `--level 0`,
concurrency 2) the check mode holds as at TP4, and GSM8K 3-shot on the first
200 questions is 0.940 / 0.945 (mono / original) with acceptance 49.5% /
49.2%. At TP8 the shared expert's down projection has K = 288, which AITER's
gfx950 group-32 FP8 GEMM cannot step (it needs a multiple of 64): the loader
stores the shared expert's pair padded in place to 320 (`fp8_group32_k_pad_align`,
`kernels/dims.py`'s `SHARED_PAD`) until ROCm/aiter#7967, and the mono decode
computes the 288 alone. On MI355X at TP8 the
mono decode runs with it (forced acceptance 3.51: 3.88 ms a decode step, TPOT
p50 1.52 ms at c1 and c8), and GSM8K on all 1,319 questions at 64 in flight is
0.9727 / 0.9719 (strict / flexible).

## gfx1250 single-launch decode step

On gfx1250, mono decode (`ATOM_MONO_ENABLE`, on by default) runs each DSpark
decode step as one
persistent kernel per TP rank, issued as two launches: the target
launch covers the 40 target layers, the LM head, sampling and the block
verification; the draft launch covers the draft context KV, the three draft
stages, the draft head and the Markov drafts. Inside the kernel:

- the compressor, Engram, the indexer (2-level selection, REINDEX) and the MoE;
- temperature / top-p sampling with the probabilistic draft and block verify.

It replaces the target forward, the sampler, the rejection sampler and the
DSpark proposer of a served step
(`atom/models/deepseek_v41/mono/gfx1250/`).

- **Deployment.** TP4 (1 to 16 requests, 6 to 96 verify rows a step) and TP8
  (one request, 6 rows; one host or two), DSpark with 5 speculative tokens, FP4 index cache
  (`--index-cache-dtype fp4`), no DSpark confidence schedule or ragged verify.
  Prebuilt objects ship for the KV formats a width is served in: at TP4 the FP4
  KV cache has all 16 widths (6, 12, ..., 96 rows) and the BF16 KV cache has
  6 rows only; at TP8 the BF16 KV cache has 6 rows only. A step of any other
  width takes the native path (mono stays on for the covered widths).
  The prebuilt objects need xnack-off code generation: the amdgpu module's
  `noretry` must be non-zero (and readable) and the device must not report
  xnack+. A host where it is 0 or unreadable finds no object and serves the
  native path.
  A device that cannot run an object (its ISA or wave width, fewer than its
  256 workgroups resident, a CU mask: `HSA_CU_MASK`, `ROC_GLOBAL_CU_MASK` or
  `HIP_CU_MASK`) takes the native path too, and so does a server started with
  `ATOM_ENGRAM_UVA=0`, `ATOM_ENGRAM_OVERLAP=0` or dummy weights: the step looks
  Engram up from its staging on the device. A KV format with no objects at the
  TP (FP4 KV at TP8) takes it as well.
  These are decided at load (`V4.1 single-launch step off: <why>`). A refusal
  found later (the KV cache geometry, the Engram layout, Engram tables that
  could not be page-locked) stops the startup with an error; `ATOM_MONO_ENABLE=0` then serves the native path.
- **LM head.** The target's BF16 LM head is quantized to MXFP8 at load; the
  native path and the draft head keep BF16.
- **Memory.** The kernel reads the routed experts in place, as the
  production MoE keeps them (no second copy). Its own buffers a rank: scratch
  of ~324 MB (309 MiB) at TP4 for 96 rows (a 512K index bound; the 145 MiB
  selection-level buffer is the largest, then ~20 MB for the MoE histogram), or
  ~223 MB (213 MiB) at TP8 (sized for 48 rows, a 1M index bound), a peer receive
  buffer of ~154 MiB (161 MB) at TP4 for 96 rows or 50 MiB (52 MB) at TP8, and the
  shared experts' FP8 planes (~0.4 GB). With the full embedding table and the LM
  head copies, the tensors derived from the weights take 4.43 GiB at TP4 with BF16
  KV. All of it is allocated after the KV cache is sized, outside its budget.
- **Host memory.** ATOM defaults `HSA_USERPTR_FOR_PAGED_MEM` and
  `HSA_SVM_FOR_PAGED_MEM` to `0` before spawning native GPU workers when
  neither is set. Both settings select GTT for paged host allocations.
  With userptr backing, page migration evicted GPU queues on
  gfx1250 and could stall or hang the persistent kernel. See
  [environment_variables.md](../docs/environment_variables.md).
- **Steps it does not serve** take the production path. Top-k, a table or index
  bound and a request count between two capture sizes log why once per kind
  (`not served (...)`), a width without objects logs `no prebuilt objects`; the
  others are not logged. These are:
  - prefill;
  - steps with structured output, logprobs or top-k;
  - a block table or index bound past the kernel's (`tables.BCOLS`, `ILW`);
  - a width with no prebuilt object (BF16 KV above 6 rows, more
    than 16 requests at TP4, more than one at TP8);
  - a request count between two capture sizes, which runs padded to the larger
    one (a count above the largest is served): start the server with
    `--cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]'` to
    serve every count from 1 to 16.
- **Objects.** The step is a set of prebuilt code objects
  (`gfx1250/prebuilt/`, one `.co` each), loaded and launched through the HIP
  runtime; nothing is built at run time and FlyDSL is not used to load them.

Measured on MI455X with the earlier step that built its kernel at run time (FP8
index cache), not with these objects (TP4, `--level 0`, same machine, original
path as the reference):

| | single launch | original |
|---|---|---|
| GSM8K (T = 1, 512 questions) | 453 | 455 |
| GSM8K draft acceptance | 0.365 | 0.365 |
| step time, 8 requests (short prompts) | 7.18 ms | 7.97 ms |
| step time, 1 request | 5.44 ms | 6.75 ms |
| TPOT, 8 requests, ~26.6k-token agentic prompts (2 runs) | 2.01 / 2.06 ms | 2.30 / 2.15 ms |

## Equal-score index selection

Equal scores go to the smaller position, for index top-k, candidate-block ties
and Reindex alike. The published implementation's `torch.topk` defines no tie
rule at all; ATOM needs one because every tensor-parallel rank has to select
the same KV set. The newest visible candidate block remains mandatory, and
selected indices are returned in ascending position order.
