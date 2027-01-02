# GLM-5.2 AgentX Recipe on MI355X

This recipe runs the SemiAnalysis/Weka AgentX replay workload against
GLM-5.2-MXFP4 with ATOM on AMD MI355X GPUs. It covers both a standalone TP4
server on 4 GPUs and an optimized, single-node PD-disaggregated deployment on
8 GPUs. Both deployments use:

- `amd/GLM-5.2-MXFP4`
- FP8 KV cache
- MTP, with the draft depth chosen per concurrency point (5 / 4 / 3)
- forced acceptance length fixed to the InferenceX golden AL for that depth
- the SemiAnalysis Weka AgentX workload

Their parallelism and cache configurations differ and are documented in their
respective sections below.

The workload uses the AIPerf scenario `inferencex-agentx-mvp` and public dataset
`semianalysis_cc_traces_weka_062126`. It replays long-context, multi-turn coding
traces with subagent fan-out rather than a fixed ISL/OSL workload.

The optimized single-node PD setup is documented below. For the general
multi-node PD workflow, see
[`mesh/Agentic-GLM-5.2.md`](mesh/Agentic-GLM-5.2.md).

## 1. Start the ATOM Server

### PD Disaggregated Deployment (1P1D)

The optimized topology uses all 8 GPUs of one MI355X node:

```text
AIPerf
  |
  v
atomesh router (:8000)
  |-- Prefill (:8010), GPU 0-3: TP1 × PP4
  `-- Decode  (:8020), GPU 4-7: TP4 × DCP4
```

The validated prefill and decode configurations are:

| Item | Prefill node | Decode node |
|---|---|---|
| GPU count | 4 | 4 |
| Parallelism | TP1 × PP4 | TP4 × DCP4 |
| PP partition | `20,20,20,18` | N/A |
| KV cache | FP8, block size 16 | FP8, block size 16 |
| GPU memory utilization | 0.85 | 0.94 |
| Maximum sequences | 512 | 512 |
| Compilation | Level 3, enforce eager | Level 3 |
| CUDAGraph | Disabled by enforce eager | Full mode, configured sizes up to 256 |
| Batched-token budget | 8192 | 2048 |
| LMCache | 256 GiB CPU tier, 256-token chunks, lookup server on every PP stage | Disabled |
| HTTP keep-alive | 900 s | 900 s |
| Native prefix caching | Enabled | Enabled |
| Speculative decoding | MTP3, forced AL 2.99 | MTP3, forced AL 2.99 |

Both nodes use MXFP4 weights, online PTPC FP8 quantization,
`ATOM_MLA_PAGE_SIZE=1`, `ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB=2047`,
`ATOM_ONLINE_QUANT_STREAMING=0`, and `ATOM_USE_TRITON_MLA=0`. The prefill node
enables `OFFLOAD_PROFILE=1` and `OFFLOAD_MIN_LOAD_TOKENS=0`. The decode node sets
`AITER_REUSE_IDENTICAL_COMM_GROUPS=1`.

Why these settings matter at high concurrency (c48 and above):

- **`LMCACHE_LOOKUP_SERVER_WORKER_IDS=0,1,2,3` (prefill).** Only spells out the
  default: without it every PP stage answers an LMCache lookup too. Do not limit
  it to stage 0. Stages 1-3 would then never refresh their LRU and evict in FIFO
  order; once the CPU tier fills, the stages disagree on which chunks exist, and
  loads fail all-or-nothing.
- **`--timeout-keep-alive 900` (prefill and decode).** uvicorn's 5 s default
  is shorter than the router's 50 s idle-connection timeout. The router can
  reuse a socket the server just closed. It then retries both prefill and
  decode, and the first prefill's KV is orphaned.
- **Decode memory bundle.** Three decode settings together raise decode KV
  blocks from about 154K to about 196K (+28%):
  - `--gpu-memory-utilization 0.94`
  - `--max-num-batched-tokens 2048`; MTP decode batches stay far below it.
  - `AITER_REUSE_IDENTICAL_COMM_GROUPS=1`

  Once prefill keeps up, decode KV caps the request rate. The retained prefix
  pool also keeps P->D re-pulls down.

#### Start the PD Deployment

Cold-start the deployment for each concurrency point. Each script below is
self-contained and can be run from a separate terminal. They write `prefill.log`,
`decode.log`, and `mesh.log` in the current directory.

Start prefill and decode first. **Do not start atomesh until both workers are
ready** — otherwise the router may fail health checks or route traffic to servers
that are still loading weights. After each worker starts, wait until its endpoint
responds (model load can take several minutes):

```bash
curl -sf http://127.0.0.1:8010/v1/models   # prefill ready
curl -sf http://127.0.0.1:8020/v1/models   # decode ready
```

If a curl fails, check the corresponding log (`prefill.log` or `decode.log`) and
retry once the server is up.

##### Start Prefill

```bash
export MODEL_PATH=${MODEL_PATH:-amd/GLM-5.2-MXFP4}

rm -rf "${HOME}/.cache/atom/"*

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export AITER_LOG_LEVEL=WARNING
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export AITER_USE_FLYDSL_MOE_SORTING=1
export ATOM_MONO_ENABLE=0
export ATOM_MLA_PAGE_SIZE=1
export ATOM_ONLINE_QUANT_STREAMING=0
export ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB=2047
export ATOM_USE_TRITON_MLA=0
export MAX_JOBS=16
export ATOM_HOST_IP=127.0.0.1
export LD_LIBRARY_PATH="$(python3 -c \
  'import sysconfig; print(sysconfig.get_path("purelib"))')/mooncake:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

env \
  HIP_VISIBLE_DEVICES=0,1,2,3 \
  VLLM_PP_LAYER_PARTITION=20,20,20,18 \
  LMCACHE_LOCAL_CPU=True \
  LMCACHE_NUMA_MODE=auto \
  LMCACHE_MAX_LOCAL_CPU_SIZE=256 \
  LMCACHE_CHUNK_SIZE=256 \
  LMCACHE_LOOKUP_SERVER_WORKER_IDS=0,1,2,3 \
  OFFLOAD_PROFILE=1 \
  OFFLOAD_MIN_LOAD_TOKENS=0 \
  nohup python3 -m atom.entrypoints.openai_server \
    --model "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --trust-remote-code \
    --kv_cache_dtype fp8 \
    --block-size 16 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 512 \
    --enable_prefix_caching \
    --online_quant_config \
      '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate","model.layers.[0-9].mlp.*expert*","model.layers.[1-6][0-9].mlp.*expert*","model.layers.7[0-7].mlp.*expert*","model.layers.78.*"]}' \
    --level 3 \
    --method mtp \
    --num-speculative-tokens 3 \
    --spec-decode-acceptance-length 2.99 \
    --server-port 8010 \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 4 \
    --enforce-eager \
    --max-num-batched-tokens 8192 \
    --timeout-keep-alive 900 \
    --kv-transfer-config \
      '{"kv_connector":"multi","connectors":[{"kv_connector":"mooncake","kv_role":"kv_producer","proxy_ip":"127.0.0.1","handshake_port":6301,"protocol":"rdma"},{"kv_connector":"lmcache_offload","kv_role":"offload"}]}' \
    >prefill.log 2>&1 &
```

##### Start Decode

```bash
export MODEL_PATH=${MODEL_PATH:-amd/GLM-5.2-MXFP4}

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export AITER_LOG_LEVEL=WARNING
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export AITER_USE_FLYDSL_MOE_SORTING=1
export ATOM_MONO_ENABLE=0
export ATOM_MLA_PAGE_SIZE=1
export ATOM_ONLINE_QUANT_STREAMING=0
export ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB=2047
export ATOM_USE_TRITON_MLA=0
export MAX_JOBS=16
export ATOM_HOST_IP=127.0.0.1
export LD_LIBRARY_PATH="$(python3 -c \
  'import sysconfig; print(sysconfig.get_path("purelib"))')/mooncake:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

env \
  HIP_VISIBLE_DEVICES=4,5,6,7 \
  AITER_REUSE_IDENTICAL_COMM_GROUPS=1 \
  nohup python3 -m atom.entrypoints.openai_server \
    --model "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --trust-remote-code \
    --kv_cache_dtype fp8 \
    --block-size 16 \
    --gpu-memory-utilization 0.94 \
    --max-num-seqs 512 \
    --enable_prefix_caching \
    --online_quant_config \
      '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate","model.layers.[0-9].mlp.*expert*","model.layers.[1-6][0-9].mlp.*expert*","model.layers.7[0-7].mlp.*expert*","model.layers.78.*"]}' \
    --level 3 \
    --method mtp \
    --num-speculative-tokens 3 \
    --spec-decode-acceptance-length 2.99 \
    --server-port 8020 \
    --tensor-parallel-size 4 \
    --decode-context-parallel-size 4 \
    --cudagraph-mode FULL \
    --cudagraph-capture-sizes \
      '[1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,216,224,232,240,248,256]' \
    --max-num-batched-tokens 2048 \
    --timeout-keep-alive 900 \
    --kv-transfer-config \
      '{"kv_connector":"mooncake","kv_role":"kv_consumer","proxy_ip":"127.0.0.1","handshake_port":6301,"protocol":"rdma"}' \
    >decode.log 2>&1 &
```

##### Start ATOMesh

Run this only after both prefill (`:8010`) and decode (`:8020`) pass the curl checks
above.

```bash
nohup atomesh launch \
  --host 0.0.0.0 \
  --port 8000 \
  --pd-disaggregation \
  --prefill http://127.0.0.1:8010 6301 \
  --decode http://127.0.0.1:8020 \
  --policy random \
  --backend atom \
  --log-level info \
  --disable-circuit-breaker \
  --prometheus-port 29100 \
  >mesh.log 2>&1 &
```

### Single node and PD Mixed Deployment (Standalone)

Start a fresh server for each concurrency point.

The validated standalone configuration is:

| Item | Value |
|---|---|
| Hardware | 4×MI355X (`gfx950`) |
| Model | `amd/GLM-5.2-MXFP4` |
| Parallelism | TP4 |
| KV cache | FP8, 64-token blocks |
| Index cache | FP4 |
| Prefix cache | Enabled |
| CPU offload | `C2`-`C10`: none, GPU prefix cache only. `C16`+: LMCache, 256 GiB per TP rank (1 TiB total), 256-token chunks |
| Speculative decoding | Native MTP, draft depth per concurrency (see below) |
| Forced acceptance length | Golden AL for that depth (see below) |
| Profiling duration | 3,600 seconds |
| Warmup | 10 additional one-token requests per lane |
| AIPerf | `0.12.0` (`agentx-v1.0.4`) |

Use TP + MTP for small concurrency (`C2`-`C10`), and TP + DCP + MTP for large
concurrency (`C16` and above). Both modes run speculative decoding; the draft
depth is chosen per concurrency point.

| Concurrency | Parallelism | `--num-speculative-tokens` | `--spec-decode-acceptance-length` |
|---|---|---:|---:|
| C1, C2 | TP4, mono decode | 3 | `2.99` |
| C1, C2 on 8 GPUs | TP8, mono decode (see [TP8 C1/C2](#tp8-c1c2-mono-decode)) | 3 | `2.99` |
| C4, C8 | TP4 | 5 | `3.61` |
| C10 | TP4 | 4 | `3.33` |
| C16, C24, C32, C40 | TP4 + DCP4 | 4 | `3.33` |
| C48 | TP4 + DCP4 | 3 | `2.99` |

Acceptance lengths are the golden values from
[`golden_al_distribution/glm5.2_mtp.yaml`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/golden_al_distribution/glm5.2_mtp.yaml)
(`glm-5.2-fp8`, `thinking_on`).

#### GLM-5.2 MXFP4 with TP + MTP (small concurrency)

For small-concurrency runs, `C1` and `C2` run the GLM-5.2 MonoKernel decode
with three speculative tokens, `C4`-`C8` use five and `C10` uses four; the
script resolves the draft depth, its golden AL and whether mono is on from
`CONC`. These points run on the native GPU prefix cache alone -- LMCache CPU
offload is only used from `C16` upwards. `C1` and `C2` cap the server at exactly
`CONC` running sequences (`--max-num-seqs` 1 and 2); the other points admit
2x `CONC`.

> With `--index_cache_dtype fp4` and no DCP, the sparse-prefill indexer splits
> its query rows across the TP group, with no switch: every TP rank holds the
> whole index cache, so each scores a contiguous 1/TP of the rows and the
> selections are all-gathered back in place.

Mono's per-step cost grows with the verify width, so it is fastest at the
shallowest served draft, while the production path is fastest at MTP5. In a C2
AgentX sweep (TP4, 1800 s per point, golden AL per depth), mono at MTP3 reached
239.82 output tok/s/user against 206.95 for the production path at MTP5
(+15.9%; ROCm/ATOM#2535). C1 uses the same depth: swept on mono alone, it was
also fastest at MTP3. C4 and above stay on the production path because the
current multi-chunk native schedule is slower. Set `ENABLE_MONO=0` to run C1/C2
on the production path (MTP5, AL 3.61) for an A/B.

Check the server log before using a mono number: an armed run logs
`GLM-5.2 MonoKernel on: atom::glm5_mono_s<width>_tp<N>_...` (the kernels it
launched, by name) on its first served step at each width, and a refused
deployment logs `GLM-5.2 MonoKernel off: <why>` and serves on the production
path without any other sign.

```bash
export MODEL_PATH=${MODEL_PATH:-amd/GLM-5.2-MXFP4}

export PYTHONNOUSERSITE=1
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export AITER_USE_FLYDSL_MOE_SORTING=1

export TP=${TP:-4}
export CONC=${CONC:-8}
export ENABLE_MONO=${ENABLE_MONO:-1}
ATOM_MONO_ENABLE=0

# Admission is 2x CONC, except C1/C2, which admit exactly CONC sequences and
# capture graphs only up to it.
MAX_NUM_SEQS=$((CONC * 2))

# MTP_K and MTP_AL move together: the AL is the golden value for that depth.
case "${CONC}" in
  1)
    CUDAGRAPH_CAPTURE_SIZES='[1]'; MAX_NUM_SEQS=1; MTP_K=5; MTP_AL=3.61
    ;;
  2)
    CUDAGRAPH_CAPTURE_SIZES='[1,2]'; MAX_NUM_SEQS=2; MTP_K=5; MTP_AL=3.61
    ;;
  4)  CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8]';                   MTP_K=5; MTP_AL=3.61 ;;
  8)  CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16]';             MTP_K=5; MTP_AL=3.61 ;;
  10) CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20]';          MTP_K=4; MTP_AL=3.33 ;;
  12) CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24]';       MTP_K=4; MTP_AL=3.33 ;;
  *)
    echo "Unsupported CONC=${CONC}" >&2
    exit 2
    ;;
esac

# C1/C2 run mono decode at MTP3, mono's fastest depth; 2.99 is MTP3's golden
# AL. ENABLE_MONO=0 keeps them on the production path (MTP5 above).
if [[ "${ENABLE_MONO}" == "1" && ( "${CONC}" == "1" || "${CONC}" == "2" ) ]]; then
  MTP_K=3
  MTP_AL=2.99
  ATOM_MONO_ENABLE=1
fi

export ATOM_MONO_ENABLE

python -m atom.entrypoints.openai_server \
  --model "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --server-port 8000 \
  --gpu-memory-utilization 0.95 \
  --kv_cache_dtype fp8 \
  --index_cache_dtype fp4 \
  --block-size 64 \
  --online_quant_config \
    '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate","model.layers.[0-9].mlp.*expert*","model.layers.[1-6][0-9].mlp.*expert*","model.layers.7[0-7].mlp.*expert*","model.layers.78.*"]}' \
  --tensor-parallel-size "${TP}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --cudagraph-capture-sizes "${CUDAGRAPH_CAPTURE_SIZES}" \
  --num-speculative-tokens "${MTP_K}" \
  --method mtp \
  --spec-decode-acceptance-length "${MTP_AL}" \
  --max-num-batched-tokens 16384 \
  2>&1 | tee "server-glm52-mtp${MTP_K}-c${CONC}.log"
```

##### TP8 C1/C2 (mono decode)

Mono decode also serves TP8, on the external-indexer path (the fused indexer is
TP4-only). To run `C1` or `C2` on all eight GPUs, set `TP=8` and the `CONC`
before the block above and change nothing else: each point is the TP4 command
for that `CONC` with `-tp 8`, so both run mono at MTP3 with AL `2.99`, and each
admits exactly `CONC` sequences.

| Concurrency | `--max-num-seqs` | `--cudagraph-capture-sizes` | Mono width (`S`) |
|---|---:|---|---:|
| C1 | 1 | `[1]` | 4 |
| C2 | 2 | `[1,2]` | 4, 8 |

```bash
TP=8 CONC=1   # C1: --max-num-seqs 1
# or
TP=8 CONC=2   # C2: --max-num-seqs 2
# then run the server block above unchanged
```

An armed run logs `GLM-5.2 MonoKernel on: atom::glm5_mono_s<width>_tp8_..._ix0_...` (`ix0`:
the external indexer) on its first served step at each width (`s4` for one
request, `s8` for two).

The numbers below are C1 only; TP8 C2 has not been measured yet.

AgentX C1, 3,600 s, forced AL `2.99`, `rocm/atom-dev:nightly_202610181506`
(ATOM `df86c482` plus this TP8 admission). The TP4 column is InferenceX run
39540045682 (job 121211066939) on a CI node; the TP8 column was measured on a
different MI355X node.

| Metric | TP8, mono | TP4, mono |
|---|---:|---:|
| p90 interactivity (tok/s/user, `1 / p90 ITL`) | 310.30 | 265.94 |
| p50 interactivity (tok/s/user) | 324.00 | 275.76 |
| Mean ITL (ms) | 3.07 | 3.61 |
| Mean TTFT (ms) | 1,102.64 | 1,389.68 |
| Total token throughput (tok/s) | 19,931.82 | 18,044.52 |
| Total token throughput per GPU (tok/s) | 2,491.48 | 4,511.13 |
| Requests completed | 266 | 253 |

The replay runs for a fixed duration, so the faster server reaches further into
the trace (266 vs 253 requests, mean ISL 267K vs 254K); the throughput rows
compare different request mixes, the latency rows much less so.

Accuracy at TP8 C1 (GSM8K, first 250, 3-shot completions, real MTP3
acceptance, one request at a time so every decode step is mono's): mono on
0.932 / 0.928 across two runs, mono off 0.932 / 0.932 (flexible-extract); MTP
acceptance 76.4% / 76.5% on vs 75.1% / 75.2% off. Mono-on and mono-off outputs
differ no more than two mono-off runs differ from each other.

##### Forced Acceptance Semantics

`--spec-decode-acceptance-length 3.33` fixes the mean acceptance length, the draft model and target verification still run. This override controls which real draft tokens are committed, so performance comparisons do not depend on each engine's measured draft-head quality.

This mode is **performance-only**. Disable
`--spec-decode-acceptance-length` for SWE-bench, GSM8K, or any correctness
evaluation because forced acceptance does not preserve model accuracy.

#### GLM-5.2 MXFP4 with TP + DCP + MTP (large concurrency)

For large-concurrency runs, TP4 + DCP4 reuses the same four GPUs to shard the
decode KV cache and increase the available decode batch capacity. Speculative
decoding stays on: `C16`-`C40` use four draft tokens and `C48` uses three.

> **Note:** the draft layer carries its own KV, which shrinks the pool by
> ~3.7% regardless of MTP/DCP interaction. DCP query replication (QREP) is
> **on by default** here (this recipe never sets `ATOM_USE_TRITON_MXFP4_BMM`,
> so the mxfp4 gate does not apply) and adds its own separate KV cost, on top
> of the ~3.7% above — see `enable_query_replication` in
> [Context Parallel Guide](../docs/context_parallel_guide.md#enable_query_replication-qrep)
> for that cost's typical size (~5% on DeepSeek-R1 tp8/dcp8). If
> `--gpu-memory-utilization 0.95` runs tight at your concurrency, lower it or
> pass `--dcp-config '{"enable_query_replication": false}'` to opt back out.
> Compare MTP and non-MTP runs at the same concurrency and QREP setting.
>
> Sparse prefill uses two DCP optimizations: `ATOM_DCP_PREFILL_QREP=1` builds
> the DCP group's query heads locally instead of all-gathering them, and the
> non-persistent fp8 gqa64 MLA kernel (`ATOM_DCP_SPARSE_PREFILL_NONPS`, on by
> default) needs no work metadata; it needs an aiter with ROCm/aiter#6132 and
> `--max-num-batched-tokens` <= 32768. Together they cut prefill latency by ~20%
> on MI355X TP4/DCP4 (64K prompt: 4.73 s to 3.74 s; 16K: 1.23 s to 1.00 s), measured
> as the time to the first token of a unique prompt with `max_tokens=1`, mean of
> 4 runs per setting; the per-flag breakdown is in ROCm/ATOM#2506.
> These apply to the `q` sparse-prefill transport. By default
> (`ATOM_DCP_SPARSE_PREFILL=auto`) most prefill steps take the `kv` transport
> instead, which all-gathers KV rows and uses neither; only a long cached
> prefix with few new tokens stays on `q`. See `docs/environment_variables.md`.
>
> The sparse-prefill indexer is also split across the DCP group by query row
> instead of by key (ROCm/ATOM#2496). This has no switch and is always on under
> DCP. On this configuration (AgentX, 3600 s per arm, the two arms differing
> only in that commit) it cut per-request latency by a paired median of 4.15%
> at C32 and 5.53% at C48, raised p90 ITL interactivity by 8.3% and 8.9%, and
> raised throughput per GPU by 3.5% and 5.1%.

```bash
export MODEL_PATH=${MODEL_PATH:-amd/GLM-5.2-MXFP4}

export PYTHONNOUSERSITE=1
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export AITER_USE_FLYDSL_MOE_SORTING=1
export ATOM_MONO_ENABLE=0

# DCP sparse prefill, q transport only: local query heads (QREP); the non-persistent MLA kernel is on by default
export ATOM_DCP_PREFILL_QREP=1

# LMCache-related settings
export PYTHONHASHSEED=0
export LMCACHE_LOCAL_CPU=True
export LMCACHE_NUMA_MODE=auto
export LMCACHE_MAX_LOCAL_CPU_SIZE=256
export LMCACHE_CHUNK_SIZE=256
export OFFLOAD_MIN_LOAD_TOKENS=8192

export TP=${TP:-4}
export DCP=${DCP:-4}
export CONC=${CONC:-64}

if (( CONC < 16 )); then
  echo "DCP mode expects large CONC (>=16); got CONC=${CONC}" >&2
  exit 2
fi

# Draft depth by concurrency; AL is the golden value for that depth.
if (( CONC >= 48 )); then
  MTP_K=3; MTP_AL=2.99
else
  MTP_K=4; MTP_AL=3.33
fi
CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8'
for ((size=12; size <= CONC * 2; size += 4)); do
  CUDAGRAPH_CAPTURE_SIZES+=",${size}"
done
CUDAGRAPH_CAPTURE_SIZES+=']'

python -m atom.entrypoints.openai_server \
  --model "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --server-port 8000 \
  --gpu-memory-utilization 0.95 \
  --kv_cache_dtype fp8 \
  --index_cache_dtype fp4 \
  --block-size 64 \
  --online_quant_config \
    '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate","model.layers.[0-9].mlp.*expert*","model.layers.[1-6][0-9].mlp.*expert*","model.layers.7[0-7].mlp.*expert*","model.layers.78.*"]}' \
  --kv-transfer-config \
    '{"kv_connector":"lmcache_offload","kv_role":"offload"}' \
  --tensor-parallel-size "${TP}" \
  --decode-context-parallel-size "${DCP}" \
  --max-num-seqs "$((CONC * 2))" \
  --cudagraph-capture-sizes "${CUDAGRAPH_CAPTURE_SIZES}" \
  --num-speculative-tokens "${MTP_K}" \
  --method mtp \
  --spec-decode-acceptance-length "${MTP_AL}" \
  --max-num-batched-tokens 16384 \
  2>&1 | tee "server-glm52-dcp${DCP}-tp${TP}-mtp${MTP_K}-c${CONC}.log"
```

##### Use GPU Prefix Caching Without LMCache

This configuration and the no-MTP one below are the remaining ones that offload
to LMCache. To run either on the native GPU prefix cache only, unset the
LMCache-related environment variables before starting the server:

```bash
unset PYTHONHASHSEED
unset LMCACHE_LOCAL_CPU
unset LMCACHE_NUMA_MODE
unset LMCACHE_MAX_LOCAL_CPU_SIZE
unset LMCACHE_CHUNK_SIZE
unset OFFLOAD_MIN_LOAD_TOKENS
```

Also remove the `--kv-transfer-config` argument from the server command.

#### GLM-5.2 MXFP4 Without MTP

> With `--index_cache_dtype fp4` and no DCP, the sparse-prefill indexer splits
> its query rows across the TP group, with no switch: every TP rank holds the
> whole index cache, so each scores a contiguous 1/TP of the rows and the
> selections are all-gathered back in place.

```bash
export MODEL_PATH=${MODEL_PATH:-amd/GLM-5.2-MXFP4}

export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export AITER_USE_FLYDSL_MOE_SORTING=1
export ATOM_MONO_ENABLE=0

# LMCache-related settings
export PYTHONHASHSEED=0
export LMCACHE_LOCAL_CPU=True
export LMCACHE_MAX_LOCAL_CPU_SIZE=200
export LMCACHE_CHUNK_SIZE=256
export OFFLOAD_MIN_LOAD_TOKENS=8192

export TP=${TP:-4}
export CONC=${CONC:-8}

case "${CONC}" in
  1)  CUDAGRAPH_CAPTURE_SIZES='[1,2]' ;;
  2)  CUDAGRAPH_CAPTURE_SIZES='[1,2,4]' ;;
  4)  CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8]' ;;
  8)  CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16]' ;;
  10) CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20]' ;;
  12) CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24]' ;;
  16) CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32]' ;;
  *)
    echo "Unsupported CONC=${CONC}" >&2
    exit 2
    ;;
esac

python -m atom.entrypoints.openai_server \
  --model "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --server-port 8000 \
  --kv_cache_dtype fp8 \
  --index_cache_dtype fp4 \
  --block-size 64 \
  --online_quant_config \
    '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate","*expert*"]}' \
  --kv-transfer-config \
    '{"kv_connector":"lmcache_offload","kv_role":"offload"}' \
  --tensor-parallel-size "${TP}" \
  --max-num-seqs "$((CONC * 2))" \
  --cudagraph-capture-sizes "${CUDAGRAPH_CAPTURE_SIZES}" \
  --max-num-batched-tokens 16384 \
  2>&1 | tee "server-glm52-c${CONC}.log"
```

## 2. Run the AgentX Profile

### PD Mixed Deployment (Standalone)

Run this once per concurrency point against a newly started server:

```bash
export CONC=${CONC:-10}
export MODEL_PATH=${MODEL_PATH:-amd/GLM-5.2-MXFP4}
export OUTPUT_DIR=${OUTPUT_DIR:-results/glm52-agentx-c${CONC}}

export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0
export AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800
export AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800
export AIPERF_UI_REALTIME_METRICS_ENABLED=true
export AIPERF_HTTP_TCP_USER_TIMEOUT=900000

mkdir -p "${OUTPUT_DIR}"

aiperf profile \
  --scenario inferencex-agentx-mvp \
  --url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions \
  --endpoint-type chat \
  --streaming \
  --model "${MODEL_PATH}" \
  --concurrency "${CONC}" \
  --benchmark-duration 3600 \
  --stats-interval 30 \
  --random-seed 42 \
  --failed-request-threshold 0.10 \
  --trajectory-start-min-ratio 0.25 \
  --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 \
  --trace-idle-gap-cap-seconds 300 \
  --warmup-grace-period 1800 \
  --use-server-token-count \
  --no-gpu-telemetry \
  --tokenizer "${MODEL_PATH}" \
  --tokenizer-trust-remote-code \
  --max-context-length 1048576 \
  --num-dataset-entries 393 \
  --slice-duration 1.0 \
  --output-artifact-dir "${OUTPUT_DIR}" \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --server-metrics http://127.0.0.1:8000/metrics \
  2>&1 | tee "${OUTPUT_DIR}/aiperf.log"
```

### PD Disaggregated Deployment (1P1D)

Use the same AIPerf command. The client URL remains
`http://127.0.0.1:8000`, which is the atomesh endpoint. Replace the
single-server metrics argument with both ATOM endpoints:

```bash
--server-metrics \
  http://127.0.0.1:8010/metrics \
  http://127.0.0.1:8020/metrics
```

## Accuracy

Forced acceptance is performance-only. For accuracy evaluation, either use the
non-MTP standalone command or use MTP without
`--spec-decode-acceptance-length`/`--spec-decode-acceptance-rate`.

```bash
export MODEL_PATH=${MODEL_PATH:-amd/GLM-5.2-MXFP4}

python3 -m lm_eval \
  --model local-chat-completions \
  --model_args \
    "model=${MODEL_PATH},base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=64,max_retries=3,tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k \
  --num_fewshot 5 \
  --apply_chat_template \
  --fewshot_as_multiturn \
  --gen_kwargs max_gen_toks=16384,temperature=0,top_p=1
```

Validated standalone GSM8K 20-shot result:

```text
local-chat-completions ({'model': 'amd/GLM-5.2-MXFP4', 'base_url': 'http://0.0.0.0:8000/v1/chat/completions', 'api_key': 'EMPTY', 'eos_string': '</s>', 'max_retries': 5, 'num_concurrent': 16, 'timeout': 1800, 'tokenized_requests': False, 'max_length': 1048576}), gen_kwargs: ({'max_tokens': 16384, 'temperature': 0, 'top_p': 1}), limit: None, num_fewshot: None, batch_size: 1
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|    20|exact_match|↑  |0.9689|±  |0.0048|
|     |       |strict-match    |    20|exact_match|↑  |0.9697|±  |0.0047|
```

Validated MTP4+TP4 GSM8K 5-shot result:

```text
local-chat-completions ({'model': '/shared/data/amd_int/models/GLM-5.2-MXFP4', 'base_url': 'http://0.0.0.0:8015/v1/chat/completions', 'api_key': 'EMPTY', 'eos_string': '</s>', 'max_retries': 5, 'num_concurrent': 64, 'timeout': 1800, 'tokenized_requests': False, 'max_length': 1048576}), gen_kwargs: ({'max_tokens': 16384, 'temperature': 0, 'top_p': 1}), limit: None, num_fewshot: None, batch_size: 1
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     5|exact_match|↑  |0.9704|±  |0.0047|
|     |       |strict-match    |     5|exact_match|↑  |0.9712|±  |0.0046|
```

The decode memory bundle was checked with full GSM8K (1319 samples, 20-shot
`local-completions`, real MTP3 without forced acceptance), with and without the
bundle. The decode configuration matches the one above. The prefill was the
two-NUMA LMCache MP variant from the stacked PR. The results were strict 0.9287
vs 0.9340 and flexible 0.9280 vs 0.9356. A paired McNemar test on the
same questions gives p=0.53 (strict) and p=0.34 (flexible), so the difference
is not significant.

Validated GSM8K 5-shot accuracy for the PD-disaggregated deployment above
(full 1319 samples, real MTP3 without synthetic acceptance):

```text
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     5|exact_match|↑  |0.9613|±  |0.0053|
|     |       |strict-match    |     5|exact_match|↑  |0.9621|±  |0.0053|
```
