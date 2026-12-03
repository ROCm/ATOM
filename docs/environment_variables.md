# ATOM Environment Variables

This document describes the environment variables used in the ATOM project.

## OpenTelemetry tracing

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_ENABLE_OTEL_TRACE** | bool | false | Enable standalone request tracing with `1` or `true` (case insensitive). Requires the optional `tracing` dependencies and an explicit OTLP/HTTP traces endpoint. Read at process startup; restart to change. |
| **ATOM_TRACE_VERSION** | str | `unknown` | Exact build version attached to each tracing resource as `atom.version`. Set before startup. |

The standard `OTEL_SERVICE_NAME` and `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`
variables configure service identity and delivery. See [tracing setup and
limitations](observability/README.md).

## DeepSeek FP4 index scoring

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_V4_UNIFIED_MQA** | str | `opus` | DeepSeek-V4/V4.1 FP4 index scorer on gfx950 (MI355): `opus` uses AITER OPUS MQA with MFMA cache layout; `flydsl` uses FlyDSL with its preshuffled cache layout. On gfx1250 the FP4 path uses OPUS with natural cache layout; this switch does not select FlyDSL there. V4.1 gfx1250 hardware validation is pending. Set before process startup/cache allocation and restart to change it; existing cache bytes cannot be reused across physical layouts. Has no effect on FP8 index scoring. |

## Data parallelism

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DP_RANK** | int | 0 | The rank ID for the current process in data parallelism. |
| **ATOM_DP_RANK_LOCAL** | int | 0 | The local rank ID for the current process (used in SPMD mode). |
| **ATOM_DP_SIZE** | int | 1 | Total number of data parallel ranks. |
| **ATOM_DP_SYNC_INTERVAL** | int | 1 | DP > 1, single- or multi-node (not read under PP): after a sync that saw unfinished work, sync the DP engine state only every N paired busy rounds. Values below 1 use 1. At most 16. All DP ranks must use the same value; mismatched, non-integer or out-of-range input raises on every rank before the busy loop. Utility commands (abort included) and shutdown wait for the next sync round, and once the group drains every rank still runs up to N-1 dummy rounds before that sync; idle and held phases then sync every round. |
| **ATOM_DP_MASTER_IP** | str | 127.0.0.1 | Master IP address for DP ranks coordination. |
| **ATOM_DP_MASTER_PORT** | int | 29500 | Master port for DP ranks coordination. |
| **ATOM_MULTINODE_PG_TIMEOUT_S** | int | 7200 | When the DP group (`data_parallel_size_local < data_parallel_size`) or the TP group (`--tensor-parallel-size-local`) has ranks on other nodes, the floor, in seconds, for the timeout of process groups created without one, such as the default group and aiter's gloo and NCCL groups (torch's own defaults are 30 minutes for gloo, 10 for NCCL). It raises the defaults and never lowers them. |
| **ATOM_DP_LB_REQ_EQUIV** | int | 512 | Token-equivalent decode pressure assigned to each in-flight request by `least_tokens` routing, by new-session placement under `ATOM_DP_SESSION_AFFINITY`, and by the `share_cache` backlog rule (the default). The opt-in `share_cache` lockstep rule (`--dp-share-cache-lockstep`) does not read it. |
| **ATOM_DP_DISPATCH_DEPTH** | int | 0 | Per-rank cap on in-flight load-balanced requests for an offline batch (`LLMEngine.generate` / `generate_multimodal`). `0` sprays that batch up front. `>0` holds the rest and refills a rank as it finishes, so ranks finish prefilling together and the tail stays all-decode on the CUDA graph. A prefill on any rank is what leaves the graph; an idle rank's dummy batch does not. Online API requests are dispatched immediately even when this is set. While set, offline dispatch balances on in-flight request count and ignores `--dp-load-balance` (`round_robin` and `least_tokens`); init warns when the configured strategy is not `least_requests`. Under `prefix_spread` the depth itself is ignored: that strategy places every request, and offline batches are sent at once (init warns). A failed send puts the requests back on the pending pool instead of dropping them. `abort_request` removes a request that is still pending. Keep it `>= max_num_seqs` (about 1.2–1.5× is a starting point). A non-integer or negative value warns and disables the feature. A positive value below `max_num_seqs` warns and still caps every rank's running batch. |
| **ATOM_DP_SESSION_AFFINITY** | bool | false | Load-place each new session, then keep later turns on the same prefix-cache owner. Reads `X-Dynamo-Session-ID`, then `X-Session-ID` (MLPerf Endpoints client), then `X-Correlation-ID`. |
| **ATOM_DP_PREFIX_IDLE_TOKENS** | int | 32768 | `--dp-load-balance prefix_spread`: a rank with less queued prefill than this is about to idle and may take a request whose prefix's rank has over twice this queued. Must be positive; the default is two 16k prefill chunks. The only tuning knob. |
| **ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT** | int | 360000 | DP prefill cost balancing (always on under DP attention with more than one rank; needs the prefill delayer): each lockstep prefill step aims at min(costliest, mean x (1 + slack)) of the ranks' estimated chunk costs, and a costlier rank takes fewer tokens. This is the per-token term of the chunk cost, in attended-context tokens: cost = new tokens x (weight + prior context + new / 2). |
| **ATOM_DP_PREFILL_BALANCE_SLACK** | float | 0.1 | The target cost is at most mean x (1 + slack) over the ranks that prefill. |
| **ATOM_DP_PREFILL_BALANCE_MIN_TOKENS** | int | 4096 | Fewest tokens a shrunk rank still prefills in a step. |
| **ATOM_DP_IDLE_WHEN_BLOCKED** | bool | unset: on on a P/D prefill instance (`kv_producer`), off otherwise | Unset (or empty), it is on by default on a P/D prefill instance and off on an aggregated server and a decode instance; an explicit `0`/`1` is used as is, on any role. Only the DP engine loop (data parallel > 1) reads it. DP engine loop: a rank tells its group it has work only when a scheduling pass could produce a batch (a running request, a rejected one, or a waiting request not blocked). Requests blocked on an in-flight tier lookup (at most `OFFLOAD_LOOKUP_DEFER_S`), an in-flight remote/tier load, or the P/D admission gate (a P request waiting for D to reserve its pages: chunked transfer, `ATOM_PD_EARLY_HANDOFF`), and finished requests whose KV is still being sent (`deferred_free_blocks`) no longer make every rank run back-to-back DP dummy forwards; the idle loop polls them instead (0.5 ms sleep between polls while a waiting request is blocked). A busy peer still gets this rank's dummy, so lockstep is unchanged. The vote runs only on rounds that sync (`ATOM_DP_SYNC_INTERVAL`): after a sync that saw work the group still runs up to interval - 1 paired rounds before the next sync can let it idle. Once the group agrees to shut down, ranks vote as with the flag off until those requests settle. Set it the same on every DP rank: a mismatch stays in lockstep but only the ranks that set it idle. Requires `ATOM_ENABLE_PREFILL_DELAYER=0`: the prefill delayer is on by default with DP > 1 and its cadence counts passes, so with it on this flag is ignored, with a warning only when set explicitly (the role default stays silent). The P/D prefill instances this default targets run with the delayer off. The PAGE checkpoint copies issued by the last batch are completed on the idle pass, so they do not stay `COPYING` while the rank idles. |

## Tensor parallelism across nodes

One TP group over several nodes (`--tensor-parallel-size-local`, `--tensor-parallel-rank`): the node that runs TP rank 0 runs the engine and the API server, the others only their workers.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_MULTINODE_TP_TIMEOUT_S** | float | 1800 | How many seconds the nodes wait for each other at startup: a node that runs only workers waits this long for the engine's endpoints, the engine waits this long for every remote rank to subscribe to its broadcast queue, and a rank waits this long on the model-runner store (for the NCCL id of a communicator created on first use). The process groups' own timeout is `ATOM_MULTINODE_PG_TIMEOUT_S`. A value that is not a finite positive number is warned about and replaced by the default. |

Every node reads its own environment, so a variable that changes what a rank computes must have the same value on every node. A worker node refuses to start when one it knows of differs from the engine node's: `AITER_MLA_DECODE_PS1_FLYDSL`, which decides whether DCP decode runs persistent on gfx1250.

The nodes trust each other: the engine's store and the workers' reply channels are unauthenticated TCP on `--data-parallel-master-ip` and carry pickled objects, so that address must be on a network only the nodes can reach.

## Pipeline parallelism

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_PP_MAX_INFLIGHT** | int | 0 | Batches the PP head keeps in flight before it waits for the oldest to return. Every launched batch counts until the last stage completes it, middle prefill chunks included. `0` uses `pipeline_parallel_size`; a negative value is an error. A larger cap keeps the head issuing while a long batch holds the stages ahead of it. Its cost is queueing: batches past the stage count wait on the stages, so each takes longer to return. Kimi-K3's PP8 P/D prefill at C88 sets 16, ~15% more throughput than 8, and 12 was no better than 16. Other models and PP sizes are unmeasured, so the default stays the stage count. |

## Prefill delayer (TP/DCP and DP attention)

Coalesces waiting prefills while decode continues. DP attention enables it by
default through `ATOM_ENABLE_PREFILL_DELAYER`. For a single scheduler (DP=1,
PP=1), including TP/DCP, it is opt-in: set `ATOM_PREFILL_DECODE_INTERVAL` above
zero and keep the master switch enabled. Interval 0 leaves TP scheduling
unchanged; setting only the master switch does not enable TP coalescing.
On TP, the interval and coalescer are enabled together.
This applies to the standard scheduler, including connector-based P/D roles.
RapidServe's dedicated `PrefillScheduler`/`DecodeScheduler` do not use the delayer.

After each executed prefill-only forward, the decode interval runs before all coalescing
bounds. Once it expires, fill, queue age, KV pressure, partial-prefill, no-decode
and stall bounds decide when to release; with DP, a group where some rank has no
prefill also waits for alignment, and stall and the cost gate release it only
once such a rank cannot align before `ATOM_PREFILL_DELAYER_TTFT_MAX_TICKS`. A
rank whose waiting head cannot be admitted counts as aligned, so a group that
is otherwise prefill-ready can still release on fill. `MAX_QUEUE_MS` stops extra coalescing after that
interval; it does not guarantee end-to-end TTFT. DP decisions reduce local
signals across ranks to keep their phases aligned.

The local fill signal discounts HBM cache hits and uses the admission path's
chunk limits. It counts the rows the next forwards would compute, up to one
batch budget and the free slots, and stops at a request admission defers behind
a running producer's prompt-end checkpoint. It reports only work found so far;
it does not treat unseen requests as a full batch. If parked transfers exhaust the unreserved slots, a fresh
request may signal possible work with zero estimated tokens until admission
resolves its connector match. This is an estimate, not a reservation: checkpoint dependencies,
connector results and resource changes during admission can still reduce a batch.
Repeated probes reuse immutable prompt hashes while rechecking pool contents
and resource fit. During decode protection, only the existence of queued or
partial work is checked for admission (an active initial ramp still probes its
own fill); partial-prefill hold bounds start after the interval.

Local hybrid models with state checkpointing can wait for an in-flight
producer's reusable prompt-end checkpoint. The expected prefix must exceed both
the HBM hit and any offload match by at least one prefill budget. P/D transfers
and already-started offload loads keep their own progress paths. Deferred
requests retain their relative order, while at most 16 later queue entries are
examined for independent work each pass. Each request's wait expires after
`TTFT_MAX_TICKS` scheduler passes from its first dependency wait; bypassing it
does not restart that deadline. `MAX_QUEUE_MS` bounds coalescing, not this
dependency wait: time spent queued before a producer becomes runnable does not
make duplicate prefill useful. Pure-attention models do not use checkpoint waits.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_ENABLE_PREFILL_DELAYER** | bool | true | Master switch for the prefill coalescer. |
| **ATOM_PREFILL_DELAYER_TARGET_FILL** | float | 0.9 | Release once accumulated pending tokens reach `target_fill × prefill_budget` (averaged across prefillable ranks). Each rank's prefill budget excludes tokens reserved for decode when mixed prefill/decode is enabled. In (0, 1]; higher = fewer, larger prefills at some TTFT cost. Clamped to (0, 1]. |
| **ATOM_PREFILL_DELAYER_TTFT_MAX_TICKS** | int | 200 | Max consecutive scheduler ticks a held prefill waits before force-release. Values `< 1` clamped to 1. |
| **ATOM_PREFILL_DELAYER_PARTIAL_MAX_TICKS** | int | 100 | Tighter bound for a held mid-chunked-prefill (it holds allocated KV). Values `< 1` clamped to 1. |
| **ATOM_PREFILL_DELAYER_STALL_TICKS** | int | 10 | After this many consecutive ticks in which the group's work does not change, release an underfilled or unaligned prefill. A tick counts only if pending tokens did not grow, no rank turned prefillable or non-prefillable, and no request arrived on any rank: pending-token probes are capped per rank, so a flat sum alone does not mean decoding peers stopped receiving work. An unaligned group is released this way only when some rank without prefill cannot align before `TTFT_MAX_TICKS`: it runs no decode, or none of its decodes reaches `max_tokens` in time (a completion frees the slot its next request takes). By default an unaligned group (some rank has no prefill and no waiting work it cannot admit) waits for its peers until this stall bound, the cost gate (`COST_GATE`, under the same condition), or a TTFT, partial, KV or no-decode bound fires (`MAX_QUEUE_MS` is off by default). Values `< 1` clamped to 1. |
| **ATOM_PREFILL_DELAYER_COST_GATE** | bool | true | With DP prefill cost balancing (DP attention, DP > 1): while some DP rank has no prefill and cannot align before `TTFT_MAX_TICKS` (see `STALL_TICKS`), release when a held decode step is not expected to pay off (request arrival rate on the ranks without prefill × the decode stall of one unaligned prefill step < waiting requests), or once the held requests have waited (in measured decode steps) as long as that stall. Step times and arrival rates are combined over the DP group; until every rank has timed both steps, only the stall and must-fire bounds release. A rank that will complete a decode in time is waited for instead: releasing for it fragmented prefills at 8k/1k c128 DPA. |
| **ATOM_PREFILL_DELAYER_KV_HIGH_WATERMARK** | float | 0.9 | At/above this KV usage a prefillable rank force-releases the group (it can't accumulate a bigger batch). A rank whose waiting head cannot be admitted (no KV for it, or its remote KV still loading) does not trigger it; it counts as aligned instead, since waiting cannot make its head admittable, and runs a dummy prefill beside its peers. |
| **ATOM_PREFILL_DELAYER_TOKEN_USAGE_LOW_WATERMARK** | float\|"" | "" (None) | If set, a prefillable rank below this KV usage force-releases (GPU starving). |
| **ATOM_PREFILL_DELAYER_MAX_QUEUE_MS** | float\|"" | "" (None) | After decode protection, release coalescing when the oldest schedulable waiting prefill reaches this age since arrival. Empty disables the age guard. Checkpoint dependency waits use `TTFT_MAX_TICKS`. This is not a hard TTFT limit. |
| **ATOM_PREFILL_DECODE_INTERVAL** | int | 0 | Protect this many scheduler passes after an executed prefill-only forward; a mixed forward also advances decode and does not re-arm the interval. Ignored with `--prefill-admit-policy adaptive`. On DP=1, PP=1, a positive value also enables local coalescing when the master switch is on; `0` leaves TP scheduling unchanged. On DP>1, `0` disables only the interval. With a positive value and `ATOM_PREFILL_INITIAL_RAMP=1`, the initial ramp releases prefill ahead of this interval while it is active. |
| **ATOM_PREFILL_INITIAL_RAMP** | bool | false | Initial ramp, armed only with a positive `ATOM_PREFILL_DECODE_INTERVAL` or `--prefill-admit-policy adaptive` (the two rules that hold prefill back); with interval `0` and the `interval` policy it does nothing. From startup (or once the whole DP group has no decode), while admission's own probe on every DP rank counts at least one fresh request into a free seq slot and, with its resumable partials, fills `target_fill` of a prefill chunk (`target_fill` of this step's prefill budget, after each prompt's prefix-cache hit) or stops because the batch budget cannot take its next request, and KV usage is below the high watermark, prefill is released on every scheduler pass, ahead of the interval and the adaptive rule: the same as an interval of 0 until the seq slots or the KV fill. One rank that cannot, e.g. a drained rank, a saturated one with no free seq slot, or one whose only work is a long prompt's partial, ends the ramp for the whole group (the admit policy then decides as usual); it re-arms once the group has no decode. With `--enable-mixed-prefill-decode` a ramp release whose forward also decodes arms no interval (no mixed forward does), so the ramp keeps releasing each pass until it ends; this is intended. Off by default. Set `1` for high-concurrency loads that start, or restart after a drain, with more requests than free seq slots: on DeepSeek-R1 MLPerf offline (DP4 + EP, interval 32) the slots fill in about 1 minute instead of 7.5; the nightly DeepSeek-V4.1-Flash DTP2/DEP2 agentic configs (c=128) set it and match ramp off. Leave it off for low-concurrency, latency-tuned intervals: with long prompts it releases each arrival ahead of the interval. |
| **ATOM_PREFILL_DELAYER_DEBUG** | bool | false | Per-tick FIRE/HOLD debug logging. |
| **ATOM_PREFILL_DELAYER_LOG_EVERY** | int | 1000 | Emit aggregate stats (per-exit fire counts + hold rate) every N decisions (0 disables). |

## Dynamic chunking

Interpolates pipeline-parallel chunk sizes between the configured batch budget
and the equal-latency size solved from the calibrated chunk model. Used when
neither `--dynamic-chunking-smooth-factor` nor `Config.dynamic_chunking_smooth_factor`
is given, and read only when dynamic chunking is enabled, so a malformed value
cannot affect a server that does not use the feature.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR** | float | 0.75 | Blend from the initial chunk (`0`) to the equal-latency chunk (`1`). Must be in `[0, 1]` when dynamic chunking is enabled. |

## Model loading

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DISABLE_MMAP** | bool | false | If set to `true`, disable memory-mapped file loading for model weights. Useful in containerized environments where mmap may cause issues. |
| **ATOM_LOADER_NUM_THREADS** | int | 16 | Worker threads for weight loading. `>1` (default `16`) enables the batched parallel loader (routed expert weights staged in a CPU buffer, flushed with a single H2D copy when every routed expert of that parameter has arrived) with that many threads; set to `1` to fall back to the original sequential per-expert path. Raise on high-core hosts if loading is CPU-bound. |
| **ATOM_TOKENIZE_CACHE_MB** | int | 512 | Host memory, in MB, the API server keeps for reusing prompt tokenization across requests. A chat template separates messages with added (special) tokens, and the text between two of them tokenizes the same on its own. Each prompt is kept with its ids up to its last added token, so the next turn of the conversation reuses them up to the last added token both share; the rest is split at added tokens and each segment's ids are cached by content, the missing ones encoded in one parallel batch. Both are exact: they are used only when the tokenizer's added tokens, normalizer and pre-tokenizer allow it, and the first prompts are checked against the plain encoder (any difference turns the cache off). Prompts under 100K characters are encoded whole. One budget covers segment ids and stored prompts, counted by the bytes they retain (ids, text, per-entry overhead). The result still covers the whole prompt, so a request costs time linear in its length; what is saved is re-encoding text already encoded. Lowers TTFT on long multi-turn conversations; ITL and throughput are unaffected. Prompts sent as token IDs keep their block-hash chains in a store of their own with a budget of the same size (`ATOM_TOKENIZE_CACHE_BLOCK_HASHES`). `0` turns both off. |
| **ATOM_LOADER_STRICT_COVERAGE** | bool | `true` | Fail loading when a fused MoE parameter does not receive every routed expert from the checkpoint. Set to `false` to downgrade to a warning and load anyway, leaving those expert slots at their init values — useful when bringing up a checkpoint known to be partial, misleading otherwise (the symptom is an accuracy drop much later). |
| **ATOM_LOADER_PREFETCH** | bool | `true` | Warm the page cache by reading this rank's share of the checkpoint sequentially on a background thread, instead of leaving it to demand faults through the mmap. The fault pattern sustains ~3.2 GB/s on a local NVMe that a single sequential reader drives at 6.06 GB/s, so this is an access-pattern fix, not a queue-depth one. Measured on DeepSeek-R1 MXFP4 (350 GiB, TP=4): cold load 154s → 69s. Set to `false` to restore demand faulting. Also applies with `ATOM_DISABLE_MMAP=true`, whose whole-file reads go through the same page cache (DeepSeek-V4.1-Flash, TP=4, cold: 282–315s without it, 169–207s with it). |
| **ATOM_LOADER_PREFETCH_THREADS** | int | 4 | Concurrent sequential readers per rank used by the prefetcher. The device saturates at ~2 streams, so raising this mostly adds contention with the loader; `0` is clamped to `1` (use `ATOM_LOADER_PREFETCH=false` to switch prefetching off). |
| **ATOM_LOADER_PREFETCH_BLOCK_MB** | int | 16 | Read block size for the prefetcher, in MiB. |
| **ATOM_LOADER_FADVISE** | bool | `false` | Issue `posix_fadvise(SEQUENTIAL\|WILLNEED)` per shard before reading it. Off by default and ignored while `ATOM_LOADER_PREFETCH` is on: `WILLNEED` is a hint the kernel drops for most of a 350 GiB checkpoint, and running both makes the kernel read ahead over random-ish ranges while the prefetcher streams the same files, so the two compete for the device. Only useful with prefetching disabled. |
| **ATOM_ONLINE_QUANT_STREAMING** | bool | `false` | Opt in to quantizing eligible online-quant modules as soon as their checkpoint weights are complete, then release source storage to reduce load-time peak memory. Only active with a valid online quantization config. See the [streaming online quantization guide](./online_quantization_streaming_guide.md). |
| **ATOM_ONLINE_QUANT_STREAMING_HOST_STAGING** | bool | `true` | Assemble streamed module weights in CPU storage before one H2D transfer. Keeps the checkpoint walk parallel; disabling it buffers loader calls and forces the checkpoint walk to one thread. |
| **ATOM_ONLINE_QUANT_STREAMING_THREADS** | int | `4` | Tail workers for H2D, per-module quantization, and source release. More workers increase overlap and in-flight memory; `0` runs finalization inline. |
| **ATOM_FUSE_SHARED_EXPERT** | bool | 1 (true) | Fuse the shared expert into the routed MoE kernel, loaded as one more expert, where the quant config allows it. Under DP attention with MoRI EP, the fused path exists only for MXFP4 / NVFP4 routed experts: an FP8 MoE such as DeepSeek-V3 makes `FusedMoE` raise `NotImplementedError` unless this is `0`, which keeps the shared expert a separate MLP. vLLM likewise requires shared-expert fusion off with MoRI. |
| **ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4** | bool | 0 (false) | Fuse an MXFP8 shared expert into MXFP4 routed experts (the Quark MXFP4 export of MiniMax-M3.1), so the MoE runs as one fused MoE with the shared expert as one more expert (129 experts, top-5). The shared expert is staged in MXFP8 while loading and re-quantized to MXFP4 after it, so it carries MXFP4 rounding error. Refused at load (`NotImplementedError`) with EPLB under all2all EP, with an `--online_quant_config` that re-quantizes the MoE layer, or across a weight reload; an `--online_quant_config` that leaves the MoE out (the MiniMax-M3.1 recipe's `"*block_sparse_moe"` exclusion) fuses. Off keeps the shared expert a separate MXFP8 MLP. Part of the compile cache key. Under MiniMax-M3 mono decode the setting also picks the MoE kernel (see the MiniMax-M3 mono paragraph below): on, every expert runs on MXFP8 activations (a8w4); off, the routed experts run on MXFP4 activations (a4w4) beside the MXFP8 shared expert. |

### Weight cache

Experimental. `ATOM_PRELOAD=1` keeps a launch's loaded weights (and drafter) on the GPUs in a daemon, so a restart of the server maps them over CUDA IPC instead of reading the checkpoint. The daemon exits after an hour without a connected server; `python -m atom.model_loader.weight_cache status|stop [--force]` shows or stops this user's daemons (their sockets and logs are in `/tmp/atom_weight_cache_<uid>`). Every ATOM launch, with `ATOM_PRELOAD` or without, needs an AITER build with [ROCm/aiter#8333](https://github.com/ROCm/aiter/pull/8333): ATOM passes `init_dist_env` its `device_communicators` option.

A launch goes without the cache, with a warning, and loads from disk: with PP, sequence parallelism, EPLB, `--fake-eplb`, streaming online quantization (`ATOM_ONLINE_QUANT_STREAMING=1`), multi-node DP or TP, or a custom runner (`ATOM_PRELOAD=daemon` fails instead; a daemon already on those GPUs stays until it is stopped by hand); when the server is its container's PID 1, whose exit stops the container and the daemon in it (give the container a long-lived command and start, or restart, the server inside it); when it cannot record its launch; outside the API server.

The server also falls back to a disk load when no daemon can be started, when the daemon it started itself cannot be used, and for a drafter the cache cannot give (if the daemon cached that drafter but a server cannot use it, the daemon keeps those weights on the GPU meanwhile). A daemon whose load leaves state the cache cannot share records that and exits: later launches with the same key load from disk at once, until `stop`. Any other configuration whose launches all end on a disk load pays the daemon's load before its own: run it without `ATOM_PRELOAD`. A server's KV budget counts the daemon's weights as a disk load counts its own, and leaves out what the daemon's process holds beside them (about 1 GiB on DeepSeek-V4.1-Flash TP4); the `--gpu-memory-utilization` headroom holds that. The launch fails instead, with the reason, when a daemon that would have to be replaced has other servers connected or cannot be stopped, and when applying the process state the daemon's load recorded, or setting up the model's MoE communication, fails after its weights were mapped.

A server uses a daemon's weights when the cache key matches: the files loading reads from the checkpoint and the drafter's (`*.safetensors`, their index, `config.json`), the model's HF config (with `--hf-overrides`), the rank and parallel layout, the quantization config, and the launch options and environment variables listed in `atom/model_loader/weight_cache/key.py` (`_CONFIG_FIELDS`, `_ENV_VARS`). The files are taken as they are before a load, so the launch that downloads a hub model, or the next one, loads from disk or replaces the daemon once. Code is not compared: after a change to weight-loading code (ATOM's or a kernel library's), or to a setting that is not on those lists, stop the daemon by hand, and add a setting to the list when loading starts to depend on it.

Checked on Qwen3-14B, Qwen3.5-35B-A3B and DeepSeek-V4.1-Flash (with DSpark, DP attention + EP, and the FP4PTPC checkpoint with online-quantized experts). Other models and settings are untested; the server's log says when a daemon's weights cannot be used, and why.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_PRELOAD** | str | unset | `1` (or `true`, `yes`, `on`): the API server starts a daemon with its own command line if there is none, maps its weights when the cache key matches, and restarts it once when it does not (e.g. another quantization config); if that daemon cannot be used either, it loads from disk. `daemon`: this launch only loads the weights and serves them to `ATOM_PRELOAD=1` servers, no requests (what a server starts; set it by hand to load ahead of the first server); only the API server reads it, other entry points run as without it. `0`, `false`, `no` or `off` (or unset): off. |
| **ATOM_PRELOAD_LAUNCH** | str | unset | Internal: set by an `ATOM_PRELOAD=1` API server for its own processes, to name the launch they start a daemon from. Do not set it. |

## Plugin mode

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DISABLE_VLLM_PLUGIN** | bool | 0 (false) | If set to `1`, disable the vLLM plugin registration entirely. |
| **ATOM_V4_CG_INSTR_DIR** | str | — (off) | vLLM plugin, DeepSeek-V4 diagnostic: directory for per-process cudagraph dispatch counters (dispatched modes, steps whose uniform decode was overridden for a still-prefilling row, guard trips), one `cg_<pid>.json` per process, rewritten on every step. |

## Kernel / backend selection

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_USE_TRITON_GEMM** | bool | 0 (false) | If set to `1`, use AITER Triton FP4 weight preshuffled GEMM. Otherwise use AITER ASM FP4 weight preshuffled GEMM. |
| **ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE** | bool | unset (per checkpoint) | E8M0 rather than FP32 128x128 FP8 block scales, for the weight and the activation quantized for it; on gfx950 E8M0 operands take the AITER FlyDSL GEMM. Unset: E8M0 on every arch but gfx942 when the checkpoint declares `scale_fmt: ue8m0` (DeepSeek-V4), whose power-of-two scales E8M0 restates exactly; FP32 otherwise. `1`/`0` force it on/off; forcing it on for a checkpoint with non-power-of-two FP32 scales rounds them. |
| **ATOM_GROUP32_WEIGHT_PRESHUFFLE** | bool | 1 (true) | On gfx950, (16, 16)-shuffle native FP8 group32 weights (1x32 or 32x32) at load and after a weight sync. Native 32x32 uses the preshuffled group32 GEMM and emits BF16 only; native 1x32 uses AITER's `a8w8_blockscale_mxscale_bpreshuffle` MXFP8/BMM backend when `N % 16 == 0`, `K % 128 == 0` and the matching table exists. Set to `0` to keep ordinary checkpoint weights row-major; V4.1's grouped `wo_a` remains shuffled because that module explicitly requires it. Native FP8 group32 linears need an AITER build with [ROCm/aiter#8086](https://github.com/ROCm/aiter/pull/8086) on every arch. |
| **ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM** | bool | 0 (false) | If set to `1`, use AITER Triton FP4 GEMM with non-shuffled weights. Takes precedence over the FP4 preshuffled GEMM path selected by `ATOM_USE_TRITON_GEMM`. |
| **ATOM_FP4_MXSCALE_USE_32X4_SCALE_SHUFFLE** | bool | 0 (false) | On gfx1250, if set to `1`, keep the 1x32 E8M0 weight scale of every 2D MXFP4 (`per_1x32`) linear with K % 128 == 0 in AITER's 32x4 layout, quantize the activation into the matching layout (or move the scale of one a fused norm/activation already quantized into it) and call AITER `gemm_a4w4`, which picks FlyDSL or ASM per shape. The other layers keep the Gluon FP4 preshuffled GEMM, as do those whose scale other kernels read directly (MLA `kv_b_proj`; DeepSeek `fused_qkv_a_proj` under `ATOM_USE_TRITON_GEMM=1`). No effect when disabled, on other archs, or when `ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM=1`. |
| **ATOM_MHC_USE_BF16** | bool | 1 (true) | Use AITER BF16 hi/lo mHC computation for attention, FFN and head. After loading, replace FP32 fn storage with `mhc_shuffle_fn` output; no FP32 copy is retained. Set to `0` for FP32 mHC. Takes effect at model load; restart to change modes. On gfx1250, AITER enables shuffled residuals only while its runtime `mhc_fused_post_pre` policy remains fused (`M < 1024`); larger M uses ordinary residual layout and the standalone post/pre fallback. |
| **ATOM_DSV41_MHC_BACKEND** | str | `auto` | V4.1 delayed post/pre/RMSNorm backend, selected after checkpoint loading. `auto` packs each FP32 MHC weight once for HIP on gfx950 or gfx1250 with `hc_mult=4`, H=4096/5120/6144/7168. On gfx942, seams with a post pass the FP32 weight to AITER `mega_mhc`, which runs the ASM seam and RMSNorm, wherever `mhc_fused_post_pre_delayed_asm_supported` holds (`hc_mult=4`, H=5120; needs an AITER whose `mega_mhc` accepts a raw FP32 `fn`, ROCm/aiter#7710); seams without a post use Triton. Otherwise it uses Triton. `hip` requires the gfx950/gfx1250 conditions and raises at load on gfx942 and any other arch; `triton` forces Triton everywhere, gfx942 included. Activations/norm weights and outputs are BF16; attention also takes the fused MXFP8 norm output with row-major E8M0 scales: always on gfx950 and gfx1250. Each MHC fn keeps one packed copy shared across shapes and streams; AITER reuses weight-independent scratch per device/stream. Warm up each capture stream with sufficient scratch capacity; calls and graphs sharing that scratch must execute serially. Set the backend before loading. Reload repacks weights and requires graph recapture. Original FP32 weights remain available for mono decode's own kernels. |
| **ATOM_USE_TRITON_MXFP4_BMM** | bool | 0 (false) | If set to `1`, use FP4 BMM in MLA attention module. |
| **ATOM_MLA_ABSORB_BF16** | bool | 0 (false) | Keep MLA K/V absorb weights in BF16 rather than quantizing them to FP8. Does not override `ATOM_USE_TRITON_MXFP4_BMM`. |
| **ATOM_MLA_ABSORB_BF16_FUSE_QOUT** | bool | 0 (false) | Opt in to writing BF16 K-up directly into the BF16/FP8 q_out NoPE slice when aiter's `q_nope_prestored_supported()` returns true. Requires BF16 absorb, shuffled KV, matching query/slot counts and M >= 64. Shuffled KV's existing restrictions exclude sparse MLA, DCP>1, segmented MLA and fused head padding; FP4 BMM keeps the ordinary path. Each layer picks its decode q writer (`atom/model_ops/mla_fused/q_out_writer.py`) once at init, so changing the flag requires a model reload/graph recapture. Default off and opt-in, with no plan to turn it on by default; it only changes FP8 or BF16 KV decode. The M >= 64 floor has not been swept. |
| **ATOM_MLA_FUSED_KUP_QPE** | bool | 0 (false) | Opt-in gfx1250 B0 MLA decode fusion for K-up, q_pe RoPE and shuffled FP8 KV-cache write. Requires `ATOM_MLA_ABSORB_BF16=1`, `ATOM_MLA_KV_SHUFFLED=1`, `ATOM_MLA_ABSORB_BF16_FUSE_QOUT=1` (default 0), pure decode with M>=64 and DCP=1, plus aiter's multi-warp KV helper (#8308) and prestored-query API (#8309). L is in {256,512,1024}, nope width in {32,64,128}, RoPE width in {32,64,128,256}; ATOM retains a conservative 224 KiB raw LDS budget (L=256/nope=128/RoPE=256 is excluded). The decode q writer (`atom/model_ops/mla_fused/q_out_writer.py`) is chosen at layer initialization; the shape and layout contracts are checked once on a layer's first decode step, only M and the positions per step. Requested prerequisites, activation and each distinct decline reason log once per process; unsupported cases keep the two-kernel prestored path. Do not set it on gfx1250 A0 (no BF16 WMMA; nothing checks for A0). Default off; it only changes FP8 KV decode. |
| **ATOM_MLA_PAGE_SIZE** | int | 1 | MLA KV cache page size. Above 1 (without `ATOM_USE_TRITON_MLA`) selects the segmented MLA layout, which needs `64`, `--block-size 64` and aiter's segmented MLA kernels. Sparse MLA (DSA models) refuses any value above 1 at startup, with the Triton MLA decode too: the indexer's top-k indices are token slots, not pages. |
| **ATOM_USE_FLYDSL_GATHER_KV_B_PROJ** | bool | 1 (true) | Use the FlyDSL fused gather + `kv_b_proj` GEMM for MLA's cached-prefix path. Covers page_size-1 fp8 (e4m3) KV with an fp8 weight on gfx950 — i.e. Kimi-K3 / DeepSeek MLA under `--kv-cache-dtype fp8`. Unavailable imports or unsupported tensor configurations use Triton; kernel execution errors propagate. Set `0` to force Triton. |
| **ATOM_USE_FLYDSL_FP8_PREFILL_ATTN** | bool | 0 (false) | Enable FlyDSL FP8 MLA prefill on gfx950, including fused K concatenation with QKV quantization and direct FP8 output from FlyDSL gather where supported. AITER capability checks are cached per layer. Missing FP8 attention support or unsupported device/model configurations select BF16 attention before quantization and emit a warning once per process. FP16 activations and synthetic RoPE-padding configurations also use the normal attention path. Cached K/V reuse descales `max(new_token_descale, 1e-6) * 2`; larger outliers saturate. Unsupported FP8 gather configurations use BF16 gather followed by fused K/V dynamic quantization when FP8 attention is supported. Kernel execution errors propagate without retry. Added 2026-09-10. |
| **ATOM_PA_FLYDSL** | bool | 0 (false) | Route the MHA paged decode to aiter's FlyDSL kernel, with its work planner, instead of gluon. On GPUs with gluon support, shapes outside FlyDSL's domain, calls over 4096 sequences and calls whose context bound is below the query window fall back to gluon. gfx1250 has no gluon fallback: native MiniMax-M3 requires this flag and validates the FlyDSL architecture and `max_num_batched_tokens * local_num_kv_heads` planner bound at model initialization. Dense calls FlyDSL declines stay on `unified_attention` when its cache scaling/layout is supported; per-token FP8 KV is rejected because unified attention cannot carry its scales. Applies to the vLLM bridge too, except for MiniMax-M3's FP8-output sparse PA (below). **Needs aiter with #5809**; upgrade ATOM and aiter together. Plans use aiter's default workgroup budget (2×CU) and partition ceiling (CU count), with two exceptions: at head_dim 256 (Qwen3.5) they use 64 partitions and a 256-workgroup budget to keep aiter's head-256 reducer on its fast path (until aiter #5949), and MiniMax-M3's FP8-output sparse PA (below) uses six workgroups per CU. In native ATOM, captured dense batch sizes use plans built by the metadata builder (shared by target and EAGLE draft); other calls, and every vLLM bridge call, get a runtime plan. MiniMax-M3 sparse and the vLLM bridge keep their static split count. In native ATOM only, without Ulysses SP (the vLLM and SGLang bridges never take this path; under SP the head exchange decides the FP8 output instead), on a GPU without gluon (gfx1250), with an FP8 KV cache, one KV head per rank and a per-token FP8 o_proj, MiniMax-M3's sparse PA writes o_proj's FP8 input and per-token descales itself, with a budget of six workgroups per CU (**needs aiter with #7401**); that budget makes each process-lifetime decode plan's scratch up to 3× larger than with aiter's default, about 4 MiB more per captured decode row count at 16 query heads per rank on 256 CUs. Sparse prefill keeps ATOM's plan/scratch tensors on its step metadata; when the local tail block is forced, all sparse layers also share one plan refresh. Sparse decode keeps process-lifetime plan/scratch tensors because captured graphs retain their addresses. A new row count still compiles aiter's planner once. `ATOM_PA_FLYDSL_PLAN` was removed and is ignored with a warning. |
| **ATOM_V4_HCA_PERSIST** | bool | 1 (true) | DeepSeek-V4 HCA (`compress_ratio` 128) fp8 decode through aiter's persistent V4-NM kernel (`aiter.mla.mla_decode_fwd_v4_nm_ps`): one launch that splits the KV on the GPU and merges in-kernel, instead of the decode ASM plus a host-built split plan. Taken only with fp8 KV, 128 local heads, gfx950, row-dense KV pools and `ATOM_V4_HCA_PERSIST_MIN_ROWS <= rows <= 32768`; everything else stays on the ASM path. An aiter without the kernel keeps the ASM path (logged once). One workspace per device (about 64 MiB) is allocated at model load, before KV sizing and CUDA-graph capture. Set `0` to force the ASM path. |
| **ATOM_V4_HCA_PERSIST_MIN_ROWS** | int | 15 | Smallest decode call (q rows) that uses `ATOM_V4_HCA_PERSIST`; smaller calls stay on the ASM path. |
| **ATOM_DCP_SPARSE_PREFILL** | str | auto | DSA models under DCP: how sparse prefill moves data across the DCP group. `q` all-gathers the group's query heads, attends this rank's 1/dcp of the KV and merges the partial outputs by LSE. `kv` all-gathers the step's KV rows from the fp8 cache and attends this rank's own heads over the whole top-k, with no merge; the attention is the one the same TP runs without DCP. `auto` takes `kv` while the step's context (all its requests, cached prefix included) is at most ~200K + k × its new tokens (k = 52 with 16 or more query heads a rank, 40 with fewer: the crossover measured on GLM-5.2 at TP4/DCP4 and TP8/DCP8 on MI355X; on MI300X at TP8/DCP8 the bound is conservative) and its gathered KV fits `ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS`, else `q`: a long cached prefix with few new tokens is faster on `q`. `kv` drops the first condition and warns when it cannot be taken. `kv` needs fp8 KV and `ATOM_MLA_PAGE_SIZE=1`, and is not taken in plugin mode or with PCP; otherwise `q` is used (logged at startup). A `kv` step uses neither `ATOM_DCP_PREFILL_QREP` nor the `ATOM_DCP_SPARSE_PREFILL_NONPS` kernel. |
| **ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS** | int | 1048576 | Largest gathered KV, in rows (576 B each with fp8), a `kv` sparse prefill step may use: the step's padded rows (each request's context rounded up to whole local blocks, summed over the step's requests and DCP ranks). A larger step takes `q` (warned once with `kv`). Per layer a `kv` step allocates, and frees after it, the gathered rows (~0.56 GiB at the default), this rank's 1/DCP of them, the per-rank output and, when the kernel pads this rank's query heads (e.g. 8 → 16, 24 → 32), a copy of the padded query. The startup memory profile counts these at the cap with `kv`, and with `auto` at the most rows `auto` can take for a step of `max_num_batched_tokens` (~200K + k × those tokens + each request's block padding, capped); the `q` transport's buffers are not counted, as before. Must be >= 0. |
| **ATOM_DCP_SPARSE_PREFILL_NONPS** | bool | 1 (true) | DSA models under DCP: run `q`-transport sparse prefill steps on the non-persistent fp8 gqa64 MLA kernel, which needs no work metadata (a `kv` step keeps the dcp=1 kernel). Applies with fp8 q/KV, 64 gathered heads (tp4/dcp4, tp8/dcp8), gfx950, `ATOM_MLA_PAGE_SIZE=1` and `--max-num-batched-tokens` <= 32768 (each prefill token is one kernel row; a larger step budget logs a warning and keeps the default kernel). Needs an aiter that ships the kernel (ROCm/aiter#6132); with an older aiter set `0`, or the first sparse prefill past `index_topk` raises. |
| **ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB** | int | 2048 | Sparse (DSA) indexer dense fp32 logits budget, in MiB. Prefill scores query rows in bands within it. It also sizes the logits workspace (`LogitsWorkspace`, allocated once and counted in the KV budget): decode rows as wide as a request of `max_model_len` sees (a pooled indexer's pools of it), and FP8 prefill rows packed for a PCP/DCP rank's share of a step, each up to `max_model_len`. Lowering it saves memory but adds bands, so launches. `0` keeps only aiter's hard 2 GiB buffer-descriptor cap. |
| **ATOM_V4_INDEXER_QSPLIT** | bool | 1 (true) | DeepSeek-V4 prefill indexer under plain TP: each TP rank scores and top-ks every TP-th query row, against the full compressed key set, and the selections are all-gathered back over the TP group. The rows are dealt round-robin because a row's cost grows with its position: contiguous shares would leave the last rank the most work. The indexer is replicated across TP, so off means every rank repeats the same scoring. Not applied with DP attention, TBO, PCP, DCP, simulated TP, plugin mode, the gfx1250 OPUS scorer or on a P/D (mooncake / moriio) decode instance (that connector's own `kv_role` `kv_consumer`, a `multi` sub-connector's included). A prefill step under `ATOM_V4_INDEXER_QSPLIT_MIN_LOGITS` index logits is scored whole. It and `ATOM_V4_INDEXER_QSPLIT_MIN_LOGITS` must be the same on every rank: a split step's ranks gather together. `0` restores full per-rank scoring. |
| **ATOM_V4_INDEXER_QSPLIT_MIN_LOGITS** | int | 67108864 (2^26) | The fewest index logits at which `ATOM_V4_INDEXER_QSPLIT` splits a prefill step; a smaller step is scored whole, as it saves little scoring and still pays the per-layer gather. A step's logits are the keys its rows see in all: a request's new rows see up to its committed index keys (`ctx_len // 4` after the step), one fewer every 4 rows back, each request at its own width, unlike the plane `ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB` bounds. The default is a compromise set on one setup: TP8 MI355X, FP4 index, `--max-num-seqs 32`, 6 speculative tokens and a 1M `max_model_len` (these size the FP4 logits bands a single request's step is scored in, so they move the crossover), on prefix hits. FP8, TP4 and cold prompts use it uncalibrated. |
| **ATOM_DSV41_FUSE_WEIGHTS_PROJ** | bool | 1 (true) | DeepSeek-V4.1 gfx1250 FP4 indexer: fold the per-layer `weights_proj` projection into the query RoPE/MXFP4-quant launch (aiter `q_rope_mxfp4_quant`), so the head weights are not a separate bf16 GEMM launch. The kernel returns the weights as bf16 directly (`weights_dtype=bfloat16`), so the fused path is a single launch with no trailing cast. Applied only on the gfx1250-only FP4 NATURAL plane and for a step of at most 128 rows (the small, launch-bound decode and short-prefill chunks); a larger step keeps the standalone GEMM, which is not launch-bound there. `0` always runs the standalone GEMM. |

### Qwen3.8-Flash-Next (QSA)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_QSA_STACKED_DECODE_SCORER** | bool | 1 (true) | Score decode-sized QSA index calls (at most 256 query rows: the target's MTP verify and the draft) with the MFMA kernel that stacks every row's index heads into the M dimension, so each key tile is read once per 4 rows instead of once per row; BF16, FP8 and MXFP4 index keys. Needs power-of-two index heads (at least 4) and head dim; other shapes keep the CUDA-core scorer. Set `0` to force the CUDA-core scorer. |
| **ATOM_QSA_DRAFT_KV_BF16** | bool | 1 (true) | With `--kv_cache_dtype fp8` or `--index-cache-dtype fp8/fp4`, keep the MTP draft layer's K/V and index caches in BF16, in a row space (`qsa_draft`) of their own, while the target's 12 QSA layers use the quantized caches. On Qwen3.8-Flash-Next an FP8 draft KV lowers the real acceptance length by about 3.5% (3.05 vs 3.17 tokens a forward at MTP 3); a BF16 one keeps it, at about 6% of the KV pool. Set `0` to quantize the draft's caches like the target's. |
| **ATOM_QSA_FLYDSL_ATTN** | bool | 1 (true) | `0` / `false` / `off` disables. Run the QSA sparse attention of SGLang-ATOM eager prefill (target prefill and the MTP drafter's prefill extend) with aiter's FlyDSL kernel instead of `qsa_sparse_paged_gqa`. Prefixed chunks read their requests' full-context K/V in place from the paged cache, through a slot table. Falls back to the native kernel outside eager unpacked extends, under graph capture, with an FP8 KV cache, for a compression ratio other than 4, for shapes other than BF16 D256 with one KV head and 12, 6 or 3 query heads per rank, and where aiter reports no selection widths (`qsa_sparse_prefill_widths()`, empty on GPUs its kernel does not run on), has no width for the indexer budget (`budget + 3` must be one of them), or rejects the selection (`qsa_sparse_prefill_supports_selection(rows, width)`). The first FlyDSL call logs an INFO line and each distinct fallback reason a WARNING, once per process. **Needs aiter with ROCm/aiter#8083:** `qsa_attention` imports these queries at module level, so an older aiter fails at import, with the flag on or off. |
| **ATOM_QWEN4_EXP_SP_MIN_TOKENS** | int | 1024 | Under TP, eager forwards with at least this many tokens keep the hyper-connection residual streams token-sharded across the TP ranks, so the replicated per-token HC work (norm, low-rank GEMMs, gated mean) and the QSA index selection are split TP ways. Sub-layer inputs are all-gathered and their partial sums reduce-scattered, which moves the same bytes as the all-reduce they replace. The target model never shards forwards of at most 1024 tokens (`HC_QUANT_ROWS_MAX`), so they keep the fused HC FP8 activation quant whatever this value. The MTP drafter's prefill extend follows this value alone. Graph-captured steps never shard. `0` disables; a malformed or negative value logs a warning and keeps the default. |
| **ATOM_QWEN4_EXP_SP_SDMA** | bool | 0 | SGLang plugin, Qwen3.8-Flash-Next: run the sequence-parallel reduce-scatters and all-gathers of `ATOM_QWEN4_EXP_SP_MIN_TOKENS` on the copy engines (mori CCO SDMA, HIP IPC buffers), overlapped with the hyper-connections around them. gfx942 only (validated on MI308X). Needs mori (ATOM images; elsewhere `pip install -e ".[qwen38-tp-sdma]"`) built with CCO SDMA, FlyDSL, aiter's `SdmaComm` (ROCm/aiter#6514), and the TP group on one node; `MORI_ENABLE_SDMA=0` disables it; with ROCm's private libdrm loaded by torch, `LD_PRELOAD` it (see the Qwen3.8-Flash-Next recipe). Receive buffers: (4 x TP - 2) x ceil(max_num_batched_tokens / TP) rows x hidden x 2 B per rank (16k tokens: ~252 MB at TP2, ~294 MB at TP4), logged at startup. If any rank cannot use it (no gfx942, a dependency or the preload missing, TP across nodes, no SDMA queue), every rank logs one warning and keeps RCCL; a failure inside the collective setup of mori or aiter's `SdmaComm` (e.g. its buffer allocation) can still block startup until the gloo timeout. bf16 transport: no quantization, though the chunked hyper-connection GEMMs are not bit-identical to the unchunked ones. |

### GDN (Qwen3-Next, Qwen3.5, Qwen3.8-Flash-Next)

The two backend switches apply only to Qwen3.8-Flash-Next, in native ATOM and the SGLang and RTP-LLM plugins. Each is read once per process (cached), the first time a Qwen3.8-Flash-Next GDN layer picks its kernels. FlyDSL needs HIP (ROCm); elsewhere both stages stay on Triton.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_GDN_PREFILL_BACKEND** | str | `auto` | GDN prefill kernel: `auto` or `flydsl` runs aiter's FlyDSL chunked prefill, `triton` forces Triton; any other value raises `ValueError`. `flydsl` behaves like `auto`: it does not override the gates below, and a forward FlyDSL does not support (its shapes, or `ATOM_GDN_STATE_MIDSTEP` snapshots) runs Triton. Under ReplaySSM (MTP target verification in native ATOM and the SGLang plugin, on by default) FlyDSL prefill runs only on gfx942, the arch it is validated on, and writes its checkpoint into the same contiguous KV pool as Triton; the RTP-LLM plugin never uses ReplaySSM, so its prefill, MTP included, follows the rule without ReplaySSM. The SGLang plugin runs FlyDSL prefill only on gfx942, with or without ReplaySSM. Set `triton` to roll back. |
| **ATOM_GDN_DECODE_BACKEND** | str | `auto` | GDN decode kernel: `auto` or `flydsl` runs aiter's FlyDSL decode on a zero-copy VK view of the state, `triton` forces Triton; any other value raises `ValueError`. FlyDSL decode runs only on gfx942, with 128x128 BF16 or FP32 state and BF16 activations, and never under ReplaySSM, whose kernels address the contiguous KV pool; `ATOM_ENABLE_GDN_DECODE_LOSSY_FAST=1` also keeps Triton. A batch whose inputs FlyDSL does not support runs Triton. Set `triton` to roll back. |
| **ATOM_ENABLE_GDN_DECODE_LOSSY_FAST** | bool | 0 (false) | Set to `1` to run decode-only GDN batches with no speculative tokens, when ReplaySSM is off, through `gdn_decode_update_lossy_fast`: one Triton kernel that fuses the gating into the recurrent update, instead of `fused_gdn_gating` followed by `fused_recurrent_gated_delta_rule`. It is approximate: the state update can differ from that path at BF16 scale (#838 reports GSM8K on par on Qwen3.5-35B-A3B-FP8). Applies to ATOM's GDN layer (Qwen3-Next, Qwen3.5, Qwen3.8-Flash-Next) in native ATOM and the SGLang plugin; where it applies, FlyDSL decode does not run. The RTP-LLM plugin does not support it: Qwen3.5 there runs the plugin's patched GDN forward, which ignores it, and Qwen3.8-Flash-Next keeps each slot's conv state next to its SSM state, so the state is never contiguous and the kernel raises. |

### GLM-5.3

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_GLM5_KPOOL** | bool | 1 (true) | Enable the pooled sparse indexer. Setting `0` is an exact token-granular A/B only at or below `index_topk`; longer requests are refused. |
| **ATOM_GLM5_FORCE_DENSE_MLA** | bool | 0 (false) | Disable sparse MLA for short-context bring-up comparisons. |
| **ATOM_GLM5_DISABLE_FUSED_MHC** | bool | 0 (false) | Force the PyTorch mHC reference path instead of AITER's fused kernels. |

### Native model decode

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_MONO_ENABLE** | bool | 1 (true) | Enable fused decode for supported GLM-5.2, Kimi-K3, MiniMax-M3, DeepSeek-V4.1, and Qwen3.8-Flash-Next deployments and step geometries, and the shared mono LM head (`atom/mono/lm_head`) on a drafted model's verify steps. Unsupported configurations and forwards keep the production path; `0` disables every Mono runner and the shared head (the verify then picks with ATOM's Triton head). Qwen3.8-Flash-Next (Quark MXFP4, TP1, MTP3) runs either GDN verify (ReplaySSM by default, or classic with `ATOM_ENABLE_REPLAYSSM=0`); see `recipes/Qwen3.8-Flash-Next-Mono-Program.md`. |

### MiniMax-M3

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_MONO_CHECK** | bool | 0 (false) | Debug aid for `ATOM_MONO_ENABLE`. MiniMax-M3: the dense layers run mono and then the original modules, compared where they hand the first sparse layer its input; every sparse layer also runs the original decoder layer on the same input (after the mono layer, so mono reads only the cache entries it inserted) and rank 0 logs the per-layer, per-token difference of the residual and of the reduced output. DeepSeek-V4.1: K2a and K2b are launched apart and every layer's kernel outputs are compared with the original modules run on the same inputs (K1: seam, query, window row, indexer query / weights; the indexer's selection and candidate blocks against the original scorer; K2a: its inverse-RoPE quant, `wo_a`, residual and FFN seam; K2b: router logits and the reduced MoE output, the reference also run twice to show its own run-to-run change), logged on rank 0 as the fraction of differing elements, the largest difference and the relative error (`atom/mono/runtime/compare.py`; MiniMax-M3 logs the same three). DeepSeek-V4.1 on gfx1250 (the single-launch step): the production forward serves every step and the launch runs beside it on the same inputs; rank 0 logs its head input and logits, each indexer layer's selection overlap, the draft taps and the drafts against the production's (`atom/models/deepseek_v41/mono/gfx1250/debug.py`). Run it with `--enforce-eager`. |
| **ATOM_MONO_TRACE** | path | unset | Debug aid for `ATOM_MONO_ENABLE`: rank 0 appends every mono step's input tokens, positions, top-2 logits and greedy pick to this file (one JSON line per step), with a fingerprint of every stage (dense layers, each sparse layer's output, the cache history it reads). Two runs of the same prompt then align token by token. |
| **ATOM_MONO_DEBUG** | bool | 0 (false) | Debug aid for `ATOM_MONO_ENABLE`: the mono kernels are built with bounded mailbox waits. A wait still unmet after 10 s gives up and records its region, pair index, expected and seen tags and CTA; at the end of the step the runner raises with every record (a region recorded by its `region_id`, the CRC-32 of its name, and reported by name: the kernels' hand-off tables; DeepSeek-V4.1 adds its kernels' scratch regions, the peer regions and K2's readiness flags) instead of the GPU hanging on a peer or stage that never delivers; the step's peer fence (`atom/mono/runtime/step_begin.py`, after each zeroing of the peer buffer) likewise gives up and names the ranks that never arrived. Run it with `--enforce-eager`: the records are read after a synchronize, which a graph replay does not run. |
| **ATOM_MONO_TIMELINE** | path prefix | unset | Debug aid for `ATOM_MONO_ENABLE`: the mono layer kernels are built with their per-phase `s_memrealtime` stamps, each sparse layer into its own buffer, and after 20 warm-up steps of every decode token count S the next 5 steps are saved per rank as `<prefix>_r<rank>_s<S>_<i>.pt` (int64 [layer][CTA][stamp], 100 MHz ticks, 0 = not reached); DeepSeek-V4.1 saves its K1 and K2 stamps apart, as `<prefix>_k1_r...` and `<prefix>_k2_r...` (K2a's points, then K2b's; with `ATOM_MONO_CHECK` `<prefix>_k2a_r...` and `<prefix>_k2b_r...`). Run it with `--enforce-eager`: a graph replay runs no Python. DeepSeek-V4.1 on gfx1250 (the single-launch step): set to anything, a served step's host preparation, GPU gaps, kernel time and kernel spans (target layers, head, sampling, verify, draft, Markov), averaged every 64 steps, logged and appended to `<prefix>_r<rank>.jsonl`; graphs allowed. |
| **ATOM_MONO_POLL_SLEEP_UNITS** | int | 4 (16 in a model runner with a KV transfer or offload connector) | gfx950 Mono mailbox retry spacing, in `s_sleep` units of 64 clocks (1..127; anything else is an error at startup, since the hardware reads only bits [6:0] of the immediate). Read once at import (`atom/mono/polling.py`) and part of every Mono kernel's JIT cache key. Unset, it is `polling_env.DEFAULT` (4); when `kv_transfer_config` is set (offload or P/D connectors copy KV beside the Mono kernels) each model runner worker's entrypoint sets it to `polling_env.COPY_SAFE` (16) before it imports `atom/mono/polling.py` (`Config.mono_poll_sleep_units`, applied by `atom/process_env.py`; `atom/mono/polling_env.py` holds the name and values, read from no environment). In plugin mode (vLLM, SGLang) ATOM owns no worker entrypoint, so there it stays 4 unless set. `1` restores the polling from before ROCm/ATOM#3350 exactly (`s_sleep 1` in the shared waits, `s_nop 0` in `spin_pause` and the V4 helpers). Below 16 beside such copies the reproducer hung (1 and 4 in every run, 8 once in four 1024-round runs; `tools/mono_mailbox_copy_repro.md`, ROCm/ATOM#3369): an explicit value below 16 with a connector logs a warning. |
| **ATOM_GLM52_FUSED_INDEXER** | bool | 0 (false) | GLM-5.2 only. Moves the sparse indexer *inside* the mono decode launch on the 18 "full" layers that actually select: index Q/K/W projection, the paged FP8 index-cache update, scoring and the exact top-2048 all run in one kernel instead of `_refresh_indexer`'s separate pass. Off leaves the external-indexer mono path untouched. Requires `--index_cache_dtype fp8` (the default when `--kv_cache_dtype fp8`), `--block-size 16` exactly (the index plane shares `block_tables` with the KV cache), and `--max-model-len` at or under `FUSED_INDEX_MAX_SEQ`, which is **1048576** tokens. 16384 is not a ceiling but the build granularity: `fused_index_capacity()` rounds each deployment UP to a whole 16384-token leaf and builds at that, because the scoring work map is enumerated from the compiled capacity rather than from the request — a 16 k deployment built against a 1 M capacity inflates that table 64x to do identical work (measured: +11.14 % against the external indexer at a 1 M build, -0.09 % at a 16 k build). Anything else is refused by name in `atom.models.glm52.mono.config.fused_indexer_refusal` and falls back to the external indexer unchanged; "shared" layers (57 of 78) never use this kernel either way. |
| **ATOM_GLM52_INDEXER_CP** | bool | 0 (false) | GLM-5.2 only, and strictly narrower than `ATOM_GLM52_FUSED_INDEXER` — on its own it does nothing. Shards index scoring and selection across the TP ranks inside the fused indexer: each rank scores a contiguous 64-token-aligned shard of the query's live context and the ranks exchange score shards through in-kernel peer mailboxes. Selection stays exact and the index caches stay replicated — CP distributes computation, not storage. Refusals in `atom.models.glm52.mono.config.indexer_cp_refusal`; a refusal leaves the fused indexer running exactly as it does with CP off. |

#### Mono decode routing

**DeepSeek-V4.1** (`atom/models/deepseek_v41/mono/`): two kernels a layer -- K1 (mHC seam, attention norm, q / kv projections, the indexer query) and K2, one launch of K2a (the indexer's scores and top-k at any context length, the sparse decode attention, the output projections and their all-reduce, the FFN seam) then K2b (the MoE and its all-reduce) -- with the compressor and Engram left to the original modules. It routes a decode step of up to 48 rows, however they split into requests (a DSpark verify of any length a request, confidence-scheduled or ragged included, or one token a request without a drafter; each row's window from its own batch id; one kernel build per width) and the DSpark draft's block backbone of up to 8 requests at the full block width (`draft_runner.py`; after a prefill as after a decode), the draft's LM head and Markov sampler unchanged. It needs TP2, TP4 or TP8 without EP (the routed experts sharded across TP; every per-rank width from `kernels/dims.py`; at TP8 on gfx950 the shared expert's rank share is padded in place, 288 -> 320 (`linear.fp8_group32_k_pad_align`, the K step of AITER's group-32 FP8 GEMM; the pad goes away with ROCm/aiter#7967)), DP / PP / CP 1, no TBO, no plugin mode, FULL cudagraph or eager, fp8 (MXFP8) or bf16 KV and an fp8 or fp4 index cache (fp4: K1 quantizes the indexer query to E2M1 and K2a scores with `index_score_fp4`), no speculative decoding, or DSpark with a request's verify (speculative tokens + 1) of at most 48 rows (another drafter's hooks on the target layers would not fire under mono), `ATOM_DSV41_SIDE_STREAMS=0`, routed experts in A8W4 (MXFP4 weights, MXFP8 activations, gate / up interleaved: checked when the weights bind), at most 1024 attention keys a token (sliding window + index top-k) and the indexer shape the kernels are written for (top-512, 2048 candidate blocks of 8 rows, 32 index heads of 128).

**MiniMax-M3** (`atom/models/minimax_m3/mono/`): decode steps of up to 16 tokens (requests x speculative query tokens; a verify's tokens one row each), dense and sparse layers, Eagle3 aux hidden states and DSpark's taps included (DSpark with fixed blocks, not `confidence_schedule` / ragged). It needs TP4; ptpc-FP8 attention linears, or the checkpoint's native MXFP8 1x32 ones (every layer alike, and not with M3's dense-attention prefix, whose kernels read ptpc FP8); fp8 KV and index cache, or NVFP4 KV and index cache; KV block size 128, `max_model_len` up to 1M, no TBO / DP / PP / plugin mode, and FULL cudagraph or eager. The routed experts are MXFP4, and the shared expert either fused into their table (129 experts: an MXFP4 shared expert as in `amd/MiniMax-M3-MXFP4`, or an MXFP8 one with `ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4=1`) or the checkpoint's MXFP8 MLP of its own (an MXFP8 shared expert with `ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4` unset); any other unfused shared expert is refused, and every MoE layer must have the same layout. The two layouts run different mono MoE kernels, with different numerics. The unfused layout runs the routed experts on MXFP4 activations (a4w4) and the shared expert on its own MXFP8 weights with MXFP8 activations. The fused layout runs every expert, the shared one included, on MXFP8 activations (a8w4). Neither is the original path's MoE arithmetic: there, aiter's `fused_moe` picks the activation dtype by token count: bf16 below `GPTOSS_SWIGLU_MXFP4_BF16_BOUND` (256 tokens by default, so every decode step), MXFP4 from it; MXFP8 instead only with `ATOM_MOE_GU_ITLV=1` (gate / up interleaved: bf16 below `AITER_BF16_FP8_MOE_BOUND`, also 256). A layer that reuses an earlier layer's selection is served, as long as the first sparse layer selects. The same entry class serves both paths.

**GLM-5.2** (`atom/models/glm52/mono/`): the MoE suffix of the layers, at decode widths of 1 token (no speculation) or an MTP verify of 4, 5 or 6, batched 1 or 2. It needs TP4, ptpc-FP8 attention linears, fp8 KV, `ATOM_MLA_PAGE_SIZE=1`, and no DP attention / plugin mode / shuffled MLA cache. Unlike DeepSeek-V4.1 and MiniMax-M3 it does **not** refuse TR_HYBRID: it routes inside the *uncompiled* outer `GlmMoeDsaForCausalLM` and bypasses the compiled inner `DeepseekV2Model` entirely, so a token graph of that module never runs underneath mono and cannot conflict with it (`common_refusals(..., refuse_tr_hybrid=False)`). TR_HYBRID — which a config with no `cudagraph_mode` resolves to at level 3 (`Config.__post_init__`; the CLI itself defaults `--cudagraph-mode` to FULL) — is accepted, as is FULL and eager. By default the indexer runs outside the kernel (`_refresh_indexer`); `ATOM_GLM52_FUSED_INDEXER=1` moves it inside the launch on the 18 full layers, with the extra requirements listed in the table above, and `ATOM_GLM52_INDEXER_CP=1` additionally shards its scoring across the four ranks. Which one a width ended up on is named in the `GLM-5.2 MonoKernel on: <kernel names>` line (`_ix1` the fused indexer, `_cp1` its CP), not inferred.

#### DeepSeek-V4.1 high-interactivity monokernels

On the deployment they are built for, V4.1 mono decode's served steps run the high-interactivity (hi) monokernels (`atom/models/deepseek_v41/mono/hi/`; they need FlyDSL 0.5.0): every decoder layer, the verify head, the DSpark draft's context write and block draft, and the round's glue (cache bridge, verdict, Engram commit) inside the CUDA graphs (`atom/models/deepseek_v41/mono/hi_*.py`). That deployment is MI355X (gfx950, every CU) at TP2, TP4 or TP8 without DP attention (at TP8 ATOM's own path starts on gfx950 through the shared expert's in-place K pad, 288 -> 320, `linear.fp8_group32_k_pad_align`, until ROCm/aiter#7967) (per rank at TP2: 32 attention heads, every routed expert's 1152-wide slice, 64,640 vocabulary rows; at TP8: 8 heads, 288-wide slices, 16,160 rows), a bf16 KV cache with the FP4 index cache in either gfx950 layout (`ATOM_V4_UNIFIED_MQA`: the OPUS scorer's 64-row groups or FlyDSL's page-8 layout), ATOM's 128-token V4.1 KV pages (whatever `--block-size` asks), DSpark with 5 drafts, ATOM's Engram runtime (UVA host shards, overlap staging), the gfx950 FlyDSL MoE (not `ATOM_USE_TRITON_MOE=1`), no two-batch overlap, no KV transfer, DeepSeek-V4.1-Flash's geometry, and a context up to 1 Mi tokens (`atom/models/deepseek_v41/mono/hi_gate.py`). Any other deployment, and any step the hi path does not serve (prefill, other widths), keeps ATOM's mono decode. The hi path builds its programs and packs its weights (from the target's and the draft's loaded tensors) at load, before the KV cache is sized. It reads and writes ATOM's own storage in place: the compressed KV, the FP4 index keys and the compressor state in ATOM's KV pool (through the block tables, every store masked by its row's liveness), the routed experts' weights and scales and the RoPE caches; it takes ATOM's own token embedding lookup; what it allocates of its own (the packed dense weights, the window rings, two scratch arenas) comes out of the memory the KV cache would otherwise take.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DSV41_MONO_HI** | str | auto | `auto`: the hi monokernels on the deployment they serve (above), ATOM's mono decode on any other with one info line (`V4.1 mono hi off: <why>`), also when only the loaded model shows the mismatch; `1`: on, or an error naming why not; `0`: off. Off, the `mono/hi` package is never imported. |

The hi path serves the step widths 6 to 48 rows (1 to 8 requests verifying DSpark's 5 drafts and the anchor; past 4 requests on the batch bands of 6 and 8) and a context up to 1 Mi tokens (a `--max-model-len` past it keeps ATOM's mono decode). Its builds use FlyDSL's disk cache (`FLYDSL_RUNTIME_CACHE_DIR`), which also holds the gfx950 linear blocks' fitted prefetch depths where the frozen table does not apply (`dsv41_hi_fits`).

## MoE all2all (MoRI) wire format

Both are opt-in and default to off; they only apply with DP attention + expert
parallelism. They are *not* symmetric — FP4 dispatch only moves a quantization
the MoE GEMM was going to perform anyway (it consumes FP4 activations either
way, and `per_1x32` is per-row, so it does not matter which rank runs it), while
FP8 combine adds a quantization that would not otherwise happen, since the
expert output is bf16. Treat the dispatch knob as format matching and the
combine knob as a quality/throughput tradeoff.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_MORI_FP4_DISPATCH** | bool | 0 (false) | If set to `1`, quantize activations to packed FP4 (E2M1, `per_1x32`) before the MoE all2all instead of sending bf16 — a quarter of the bytes on the dispatch wire — which selects `EpDispatchIntraNodeKernel_fp4`. MoRI picks its dispatch kernel from the dtype of the tensor handed to `dispatch()` but sizes its staging buffers from the config built at init, so this also switches `scale_dim` to `hidden_dim/32` and the scale type to e8m0. All three are resolved together by `routed_rows.resolve_routed_rows_wire()`; never set one without the others, as a mismatch strides the staging scale buffer wrong and faults on the first real batch instead of erroring cleanly. |
| **ATOM_MEGA_STAGE2_FUSED** | bool | 1 (true) | Under `ATOM_MORI_V2=1` the MoE layer runs on aiter's `MegaMoEGfx1250` (MegaMoE); this is its `stage2_fused`, i.e. which combine it runs. `1`: the gemm2 epilogue P2P-writes each weighted route into the peers' combine staging, so combine only barriers and sums. `0`: fused_moe returns its rows and mori's combine gathers them (bf16) or pushes them as MXFP4 (`fp4` wire). Not supported together with the Triton experts when `0`. Formerly `ATOM_MORI_V2_FUSED`. |
| **ATOM_MEGA_STAGE1_FUSED** | bool | 1 (true) | MegaMoE's `stage1_fused`, i.e. which dispatch it runs. `1`: compact stage 1, routing/layout planning fused with the flydsl TDM dispatch, which writes the grouped GEMM's per-expert rows directly. `0`: mori's token-major dispatch. Only takes effect with `ATOM_MEGA_STAGE2_FUSED=1` and `MEGA_DISPATCH_WIRE=fp8`/`fp4`; otherwise dispatch runs on mori. Not supported together with the Triton experts. |
| **ATOM_MEGA_COMBINE_WIRE** | str | `bf16` | MegaMoE combine wire: `bf16`, `fp8` (mxfp8) or `fp4` (mxfp4); `ATOM_MEGA_STAGE2_FUSED=0` has no `fp8`. Prefill-only: decode steps combine in bf16 unless `ATOM_MEGA_DECODE_COMBINE_QUANT=1`, and the choice is DP-agreed so every rank reduces in the same format. |
| **ATOM_MEGA_DECODE_COMBINE_QUANT** | bool | 0 (false) | Decode steps also combine on `ATOM_MEGA_COMBINE_WIRE` (e.g. `fp4`) instead of bf16. No effect when `ATOM_MEGA_COMBINE_WIRE=bf16`, or on decode steps run by the Triton experts, whose combine is bf16 only. |
| **ATOM_MEGA_DECODE_MTPR** | int | 128 | Capacity (rows per rank) of the small MegaMoEV2 instance that DP-unified decode / verify / draft passes reuse (`ATOM_MEGA_DECODE_FAST_PATH=1`); one of 128, 256, 512, 1024. A pass with more rows falls back to the instance sized for `max_num_batched_tokens`. Size it to cover the DP-padded decode graphs (`running_bs * (num_speculative_tokens + 1)` rows); above 128 the instance stays on aiter's fixed-slot path only if `AITER_MEGA_FIXED_SLOT_MAX_MTPR` admits it (511 / 1023 / 2047), otherwise it runs compact. |
| **ATOM_MORI_COMBINE_QUANT** | str | `none` | Combine-side codec passed into the MoRI config. `none` returns bf16; `fp8_blockwise` selects `EpCombineIntraNodeKernel_*_fp8bwq_*`; MoRI also accepts `fp8_direct_cast`. |
| **ATOM_MORI_V1_LL** | bool | 0 (false) | With `--all2all-backend low-latency`, run MoRI as vLLM's `mori_low_latency` does. Across nodes it uses `InterNodeV1LL`, launched at the geometry its handle was built with (no per-call block/warp override); aiter sizes that from `MORI_EP_BLOCK_NUM`, `MORI_EP_RDMA_BLOCK_NUM` and `MORI_EP_WARP_PER_BLOCK`, and vLLM uses 64 / 32 / 8 on gfx950. Within a node it uses the `IntraNode` kernel, as high-throughput does. Off keeps aiter's mapping, which picks `AsyncLL` within a node. |

## EPLB

Applies with `--enable-eplb`; the schedule itself is set by `--eplb-config`
(`load_window_size`, `rebalance_interval`, `rebalance_min_balancedness`, ...).

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_EPLB_MAX_REBALANCES** | int | 0 (no limit) | Stop periodic rebalancing once this many rebalances have run, and serve with that expert placement for the rest of the process: balance on early traffic, then pay no further migrations. Only rebalances that run count; an interval the balancedness gate skips does not, nor does one whose load window is empty (only dummy or warm-up steps ran since startup). The limit is checked after a rebalance's last migration chunk commits, on every rank in lockstep; after it, the manager also stops reducing the per-step has-prefill flag. Load recording continues (its buffers are fixed for CUDA graphs) but is no longer read. `0` or a negative value keeps rebalancing for the life of the process. Read when the EPLB manager is built, so set it before the server starts. |

## Fusion passes

### RMSNorm

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_USE_MODEL_SENSITIVE_RMSNORM** | bool | 0 (false) | If set to `1`, use AITER's model-sensitive RMSNorm rounding mode. This can change numerical results and prefill performance, so it is opt-in. |

### TP AllReduce fusion

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION** | bool | 1 (true) | If set to `1`, fuse allreduce with RMSNorm in tensor parallel mode. |
| **ATOM_ENABLE_GLUON_FUSED_AR** | bool | 1 (true) | If set to `1`, ATOM sets `AITER_GLUON_FUSED_AR=1`, and aiter runs its Gluon all-reduce + residual add + RMSNorm for decode (fused calls up to 2 MiB) at TP4. aiter uses it on gfx1250 only. |

### DeepSeek-style

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_ENABLE_DS_INPUT_RMSNORM_QUANT_FUSION** | bool | 1 (true) | If set to `1`, fuse RMSNorm with quantization. |
| **ATOM_ENABLE_DS_QKNORM_FUSION** | bool | 1 (true) | If set to `1`, use the fused Q/K RMSNorm path (`fused_qk_rmsnorm`) in the DeepSeek MLA attention module when Q-LoRA is enabled and QK norm+quant fusion is not used. If set to `0`, apply separate RMSNorm for the Q and KV branches instead. On gfx1250, with an MXFP4 `q_b_proj` in the 32x4 scale layout (`ATOM_FP4_MXSCALE_USE_32X4_SCALE_SHUFFLE=1`) and Q/KV-LoRA widths that aiter's `qkv_a_rmsnorm_fp4` serves (no indexer, `ATOM_USE_MODEL_SENSITIVE_RMSNORM=0`), the fused path also quantizes Q for `q_b_proj` in the same launch. |
| **ATOM_ENABLE_DS_QKNORM_QUANT_FUSION** | bool | 1 (true) | If set to `1`, fuse QK norm with quantization in MLA attention module. |
| **ATOM_V4_USE_TRITON_FUSION** | bool | 0 (false) | DeepSeek-V4/V4.1 shared expert: run clamp + `silu(gate) * up` + FP8 quant as one aiter triton kernel (`fused_clamp_act_mul`) and pass its scale to `w2`. A native MX `w2` (V4.1, 32x32 weights) gets a row-major 1x32 E8M0 scale, a blockscale `w2` a transposed FP32 1x128 one. The kernel needs the rank's intermediate width to be a multiple of 128 (V4.1-Flash's 2304: unsharded, e.g. under DP attention, or at TP2; not at TP4 or TP8), so other widths keep the unfused path. |
| **ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD** | int | 1024 | Upper bound on MoE token count (`num_tokens` in the MoE forward) for using the dual-stream path: shared experts on a secondary CUDA stream while routed experts run on the runner's stream. If `num_tokens` exceeds this value, that forward uses single-stream MoE instead. DeepSeek-V4 / V4.1 / V4-Pro MoE layers whose experts exchange tokens across ranks (expert parallelism over more than one DP rank) use 1536 on decode steps when the variable is not set (prefill steps and deployments without such an exchange, e.g. plain TP or TP-only expert parallelism, keep 1024); an explicit value applies to every case, as to every other model. Set to `0` to disable dual-stream setup entirely (no alt stream, no `maybe_dual_stream_forward` registration). The fork is taken in eager runs, FULL capture and token-graph segments alike; only a plugin frontend's own PIECEWISE graphs stay single-stream, and so do graphs `ATOM_GRAPH_SIDE_STREAMS` keeps on one stream. |
| **ATOM_GRAPH_SIDE_STREAMS** | bool | 1 (true); 0 when `GPU_MAX_HW_QUEUES` > 4 on MI355X (gfx950) | `0` records every CUDA graph on one stream: in a graph window (the capture loop, its warmup forward included, or any other stream capture) the dual-stream MoE fork (shared experts on `alt_stream`), DeepSeek-V4's compressor forks (`alt_stream`, `indexer_stream`), the Engram lookup (`EngramStaging`'s side stream) and every `side_stream` region (DeepSeek-V4.1's compressor and indexer in a whole-forward graph) run inline on the capture stream. Eager forwards keep their side streams, and so do a token graph's eager regions, which run between its segments rather than in them. HIP replays each recorded branch on a parallel stream bound to one of `GPU_MAX_HW_QUEUES` hardware queues; on MI355X, a branch whose queue shares a command-processor pipe with the launch queue (queue ids four apart, so a fifth queue is the first to) ran its kernels several times slower. Without branches nothing is bound, at the cost of the side branches' overlap in every graph. Unset, it is `0` where `GPU_MAX_HW_QUEUES` is above 4 (HIP's default) on MI355X (gfx950), the one generation measured, and `1` otherwise; set it to override either way. |
| **ATOM_HIGH_PRIORITY_COMPUTE_STREAM** | bool | 0 | Opt-in: run the model runner on a High-priority CUDA stream, so a captured graph's side branch (the dual-stream shared experts) cannot be serialized behind its main branch. Ignored (with a warning) when TBO is enabled. See the note below this table. |

#### ATOM_HIGH_PRIORITY_COMPUTE_STREAM

HIP gives every instantiated graph its own Normal-priority parallel streams and
binds each to the least-used of `GPU_MAX_HW_QUEUES` hardware queues, so the
binding rotates from graph to graph; when it lands on the launch stream's queue
the runtime uses it anyway and the side branch runs in order behind the main
branch. Hardware queues are pooled per priority, so a High-priority launch
stream is never in the same pool. Only the stream a graph is *launched* from
matters, not the one it was captured on, which covers FULL, PIECEWISE and draft
graphs.

The switch is per thread (`torch.cuda.set_stream`), so background threads keep
the default stream and no longer share one with the forward: work that relied on
that implicit ordering has to wait on an event instead. The KV-transfer paths do
-- a send worker waits on the prefill's ready event before gathering state into
staging, and the notify listener waits for its slot scatter before decode is
told the receive is done. Both run on the connector's per-thread staging stream
(`_thread_stream`) rather than the thread's current one, which is the null
stream the forward may still be using.

TBO overrides the flag because TBO computes on this stream, and its comm stream
may itself be High (V4 and V4.1 both set `tbo_comm_stream_priority = -1`) to run
ahead of the other microbatch's compute; ROCm has only one priority above Normal,
so both would land at the same level and in the same queue pool.

A plugin frontend (vLLM, SGLang) ignores the flag: it never runs ATOM's
`ModelRunner`, which is what makes the switch.

`ATOM_GRAPH_SIDE_STREAMS=0` leaves this flag nothing to do in a graph: with
every branch recorded on the capture stream there is no parallel stream to keep
out of the launch queue. That is the default on MI355X whenever
`GPU_MAX_HW_QUEUES` is set above four, as the DeepSeek-V4 and V4.1 agentic and
mesh recipes set it (to five), so the flag reaches captured graphs only where
the variable is unset or at most four, as the Kimi-K3 recipes and the other
DeepSeek recipes leave it. The two cover different bindings and
neither substitutes for the other: `ATOM_GRAPH_SIDE_STREAMS` is for a branch
queue that shares a command processor pipe with the launch queue, and a separate
priority pool does not renumber the queues it would share that pipe with; this
flag is for a branch queue that *is* the launch queue, which dropping the
branches avoids only by giving up the overlap.

Measured on Kimi-K3, 8x MI355X, `GPU_MAX_HW_QUEUES=2`, C32 128k/1k: without it
every even captured batch size serialized the shared expert. At the unset
default of four, a graph's parallel stream lands on the launch queue about a
quarter of the time rather than half, so expect less than the measured gain.

### DSpark block sampling

DSpark drafts a `num_speculative_tokens`-wide block in one backbone pass, then
samples it left-to-right with a low-rank first-order Markov head
(`logits_k = base_logits_k + W1[x_{k-1}] @ W2ᵀ`, `x_k = argmax(logits_k)`). The
unfused loop casts the whole `[V, r]` `W2` table to fp32 on every iteration and
materializes two `[B, V]` fp32 tensors that only an `argmax` reads. See
`atom/model_ops/dspark_markov_argmax.py`.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DSPARK_FUSED_MARKOV_SAMPLE** | bool | 1 (true) | Sample the DSpark block with a fused Triton kernel that computes the rank-`r` bias GEMV, adds the base logits in the GEMM epilogue and reduces to token ids in registers — so `W2` stays bf16 and is read exactly once per block position, and no `[B, V]` intermediate exists. Covers both native DSpark block samplers, Kimi-K3 (`r=256`) and DeepSeek-V4 (`r=512`); the op is shape-generic and hands anything it cannot index back to the reference, but only K3 has been run on hardware. Tie-breaking matches `torch.argmax` (lowest index). The bias moves from an fp32 matmul to bf16 MFMA with an fp32 accumulator: every product is exact in fp32 either way, so the result is equal to the reference up to accumulation order. Measured on Kimi-K3 (MI355X, TP8, fp8 KV, full GSM8K 5-shot at 64 concurrency): acceptance 87.08% against 87.06% unfused with the accept-length distribution equal to within 0.1pp, and flexible-extract inside the run-to-run band. Saves 145 µs per drafting step at B=1 and ~235 µs at B=64. Set to `0` to force the reference spelling if an acceptance-rate regression is suspected — the two paths are not bit-identical by construction, so this is the fastest way to rule the kernel in or out. Once `ATOM_SPEC_LOSSLESS_SAMPLING` arms, Kimi-K3 honours this flag only on steps that replay the greedy block (see that flag). Under TP, `0` also turns off the sharded greedy block of both DeepSeek-V4.1 and MiniMax-M3.1 (`_sharded_markov_sample` requires `markov.fused_sample`): their greedy blocks all-gather the logits instead of exchanging each position's `(max, id)`, and on DeepSeek-V4.1 the sampled block gathers them too rather than keep the LM head sharded. Read at Markov-head construction, so set it before the server starts. |
| **ATOM_SPEC_LOSSLESS_SAMPLING** | bool | 0 (false) | Lossless speculative sampling: the DSpark draft samples its block from `q` and the verify accepts by the probability ratio (`u * q < p`, residual `relu(p - q)` on rejection) instead of greedy proposal with exact-match acceptance. Off by default because it changes the emitted draw. Once armed, a step in which some row draws a `q` drafts every row through the sampled block, greedy rows included; with `data_parallel_size == 1` any other step (all-greedy, dummy, align-only) replays a second, greedy capture of the block. Honoured only by draft models that declare `supports_lossless_draft` (today: both Kimi-K3 DSpark drafts, MLA and GQA, and DeepSeek-V4.1 DSpark, whose vocab-sharded head stays sharded and whose sampled drafts are verified as one block). Where it arms on DeepSeek-V4.1, the mono hi path and the gfx1250 single-launch step stand down: they draft without publishing `q`. Under TP it needs an aiter build that includes ROCm/aiter#6954. Where it arms, `ATOM_ENABLE_RELAXED_MTP` is refused at startup. Read at drafter construction. Costs, fallbacks and the `Sampler` law it sets: `RejectionSampler` in [`model_ops_guide.md`](model_ops_guide.md). |

### Qwen3 style

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION** | bool | 0 (false) | If set to `1`, fuse QK norm, RoPE, and cache quantization into one kernel for Qwen3 dense and MoE models. |
| **ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS** | int | 8192 | With the fusion above on, Gemma-norm models (Qwen3-Next, Qwen3.5) run the q/k norm, RoPE and cache write as separate kernels when a batch has more tokens than this; the fused kernel is slower at prefill sizes. |

### Llama-style

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_RMSNORM_QUANT** | bool | 1 (true) | If set to `1`, use Triton kernel to fuse RMSNorm with quantization. |
| **ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_SILU_MUL_QUANT** | bool | 1 (true) | If set to `1`, use Triton kernel to fuse SiLU and mul with quantization in MLP module. |

### Draft CUDAGraphs (all drafter flavors)

A drafter declares its forward passes as `DraftGraph`s (`atom/spec_decode/drafter.py`).
At the end of CUDAGraph capture the runner runs each one once per captured batch
size, so the per-shape JIT — aiter's flydsl builds an hgemm per tile config,
in-process — is paid at startup instead of stalling a serving step. At serve
time a pass runs at the batch the target just ran, which `ForwardMode.decide`
picks out of those same `capture_sizes` — that is what makes a warmed shape and a
reachable shape one set rather than two lists that drift. A pass must support capture; the switch below then decides whether its warmup also records. V4.1 DSpark currently warms and drafts eagerly because its request windows and expert dispatch are outside the whole-block capture contract.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DRAFT_CUDAGRAPH** | bool | 1 (true) | Capture each declared draft pass into a per-`capture_sizes` CUDAGraph as it is warmed, so a draft pass replays instead of relaunching every kernel. `0` keeps the warmup (and therefore the JIT saving) but drafts eagerly. Only declared passes with capture support are recorded; every drafter ATOM ships declares at least one pass, including the separate-draft Kimi-K3 path, whose block pass builds its paged metadata at warmup so nothing host-side is left inside the recording. EPLB no longer declines the padding: the target pads on every cudagraph decode step and its rows reach the same expert-load recorder, so declining on the draft protected nothing. A DP-sync dummy DOES replay, in lockstep with the ranks holding work — anything per-rank (whether a rank has requests) splits one DP group across two collectives if a replay gates on it. Measured on V4-Flash-DSpark tp1: GSM8K 0.9527 / acceptance 65.25% captured against 0.9497 / 65.21% eager, i.e. indistinguishable; on tp4 with the LM head inside the capture, draft kernel launches went 30 → 0 per pass and draft wall time 915.8 → 118.9 µs. Read per pass at warmup time, so set it before the server starts. Grep a trace for a trailing ` graph` in a `propose_*` label to confirm which passes replayed. |

### DSpark drafting

The Kimi-K3 DSpark draft writes the target's context rows into its own paged MLA
cache once per draft layer per drafting step; the switch below shortens that
path. The first write of each process logs which path it took, and logs again if
that ever changes, so a fusion left inert by an unrecognised layout says so.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DSPARK_FUSED_CTX_KV** | bool | 1 (true) | Write the context rows with one Triton kernel (RMSNorm + RoPE + concat + paged store) instead of four launches plus a throwaway `empty_like` for the RoPE's query side. Falls back per call when the cache layout or the RoPE is not the plain one the kernel understands (seg / shuffled-KV layouts keep their own write kernels), and until the RoPE's cos/sin cache has reached the device. Measured on Kimi-K3 (MI355X, TP8, fp8 KV): one 4.65 µs kernel replaces a 14 µs three-kernel chain, saving ~39 µs per drafting step at B=1 and ~36 µs at B=64. Set to `0` to force the per-op chain; that chain is the fallback above rather than debug code, so it stays reachable either way (it runs the first write of every layer). |
| **ATOM_DSPARK_DISABLE_COMPILE** | bool | 0 (false) | Run the DSpark draft eager while the target stays compiled. Prefer it over `--level 0`, which drops compilation for both models; `--enforce-eager` does not reach it, because `support_torch_compile` keys off `compilation_config.level` alone. Flips the decorator's own bypass rather than handing the draft a cloned config, so the shared `static_forward_context` registry stays one object. |

### Speculative acceptance

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_ENABLE_RELAXED_MTP** | bool | 0 (false) | Accept a draft token when it lands in the target's top 10 within 0.6 of the top logit, instead of requiring the argmax. Intended for quantized MTP heads, whose drafts are right about the region and wrong about the exact winner often enough that strict acceptance throws away usable tokens. Read once at `rejection_sampler` import, so it must be set before the server starts. |

## Structured output

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_TOOL_CALL_GRAMMAR** | bool | 0 (false) | `1`: on a chat request that declares tools and sets no `response_format`, hold each tool call to its tool's schema when the tool parser declares a grammar for its format (Kimi-K3: a call cannot close before its required arguments). Needs ATOM's structured-output backend (llguidance and RE2, in the base install). Where it cannot apply -- backend unavailable (e.g. the vLLM image's older llguidance), P/D, relaxed MTP, custom stop strings, speculative logprobs, a schema that fails the structured-output safety checks, or a grammar that fails to prepare -- the output stays unconstrained. Off by default: every constrained request computes a CPU token mask per decode position. |

## API image input

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_IMAGE_URL_ALLOW_PRIVATE** | bool | 0 (false) | Let image URLs in Chat requests reach any address, through the system proxy if one is set. By default a URL, and every redirect, must resolve to public addresses and is fetched without a proxy, so a client cannot make the server read its own network. Set it where clients are trusted with the internal network: an intranet image store, or egress only through a proxy. See [API image input](api_image_input.md). |

## Engram (DeepSeek-V4.1)

The n-gram tables are per-layer and large enough that where they live, and
whether they are rebuilt, both show up at startup. Both switches below are
all-or-nothing on purpose: a half-registered set would keep the host path for
some layers and the device path for others, which is the confusing state.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_ENGRAM_UVA** | bool | 1 (true) | Page-lock this rank's shard of the hash tables and let a device kernel read the rows it needs across the bus, dequantizing there. No HBM for the table. `0` falls back to gathering the rows on the host, which returns the same rows but costs ~50 ms of CPU per decode step with the GPU idle behind it. A TP or single-GPU rank copies its shard into page-locked memory of exactly its size (`hipHostMalloc`, on base pages: with transparent huge pages it compacts memory once the page cache has fragmented it, ~197 s per TP2 rank instead of ~12 s): one `copy_` below 512 MiB, otherwise one thread per 128 MiB but at least 8, at most 16 and the CPUs this process may run on; each copied chunk of the checkpoint is dropped from the process (`madvise(DONTNEED)`; it stays in the page cache, reclaimable), so the shard is resident once. Under DP attention every rank holds the whole tables, the same ones on every rank: one copy a node (~189 GiB for V4.1-Flash), cut into one page-aligned segment a rank of the node, each in that rank's own memfd and filled by that rank (~2-4 s a ~94 GiB table at DP8; the ranks filling one memfd fault its pages in against each other, ~4x slower), every rank mapping the node's segments back to back into one contiguous range through their descriptors (`/proc/<pid>/fd`) and page-locking it in one call (~50 s for both tables at DEP8, all ranks at once). A node's ranks open each other's descriptors, so they must be in one PID namespace: a DP group spanning nodes holds one copy on each, and one whose ranks of a node are in several PID namespaces (containers) is refused before any copy is made; that refusal, and a failure on any rank on any node, raises on every rank of the group (`SharedTablesError`) rather than turning it to the host path. A shared range is locked for the rank's own GPU alone through ROCr (`hsa_amd_memory_lock` with that GPU's agent, found by PCI address): `hipHostRegister` maps a range into every visible GPU whatever its flags (~200 s for both tables at DEP8); without ROCr, an agent at the GPU's address, or where the lock is refused, it is registered through HIP. A shard is always one allocation or one lock: the kernel reads it from one device address, and HIP maps each registration to a device range of its own. The locked range is `mlock`ed while locked; set `vm.compact_unevictable_allowed=0` and `vm.compaction_proactiveness=0`, or kcompactd migrates its pages and each migration evicts the process's GPU queues (decode stalls of seconds, or a hang; watch `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`). A refused HIP call clears HIP's last error so the host-path fallback still runs. `tools/engram/bench_uva_shard.py` reproduces per-rank time, memory and gather latency. Anything that would make the device path unsafe — no CUDA or HIP runtime, more TP ranks than hash heads, a copy that will not fit — falls back on its own, so the switch is for taking the host path deliberately. The fallback is the whole TP group's: the lookup ends in an all-gather, so one rank that cannot register turns every rank around rather than leaving the others in a collective it never enters. Also governs the Qwen3.8 PLE n-gram table (~95 GiB in BF16): page-locked on the host and read over UVA on gfx950 and gfx942, in HBM elsewhere, for a dummy load, under the SGLang / RTP-LLM plugins and with `0`, except where Qwen Mono serves the deployment (TP1 Quark MXFP4 with MTP3, `atom/models/qwen38/mono/ple.py`), which keeps it on the host whatever this variable says. Unlike the Engram tables, each data-parallel rank pins its own copy of the PLE table (sharing one is tracked in [#2861](https://github.com/ROCm/ATOM/issues/2861)), and a rank whose PLE shard cannot be page-locked keeps it in HBM with a warning. |
| **ATOM_ENGRAM_CACHE_DIR** | path | `~/.cache/atom/engram` | Where the compressed-vocab table is cached between runs. The table is reproducible from the tokenizer, so this only trades startup time for disk; point it at shared storage to let several servers build it once. A truncated or stale cache is rebuilt rather than raised. An empty value reads as the default, not as the working directory. |

## Attention side streams (DeepSeek-V4.1)

A layer's compressor reads the hidden row and its own arena state, and its
indexer reads the normed query latent; neither reads what the query projection
and the fused rope/window launch produce, so the three are branches of one
dependency graph that a single stream serializes.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DSV41_A8W4_ATTN** | str | "auto" | DeepSeek-V4.1 direct attention over NVFP4 CSA and MXFP8 SWA. Requires AITER with the merged public `get_mla_sparse_prefill_v41_backend` and `mla_sparse_prefill_v41` APIs. `auto` queries AITER for the current shape and uses MXFP8 queries with A8W4 attention when supported (OPUS on gfx950, ASM on gfx1250); unsupported shapes keep the BF16 adapter. For existing FP4 users, the default `auto` changes query arithmetic from BF16 to MXFP8 on supported shapes and can change numerical results. `off` uses the BF16 adapter over FP4 KV. On gfx950 with 64 or 128 attention heads per GPU, startup reports that FP4 attention performance is still being optimized; explicit `--kv_cache_dtype fp4` keeps FP4 storage and sizing. Benchmark `--kv_cache_dtype fp8` (FP8 KV + A8W8) for your workload if memory allows. Native DP attention has one attention TP rank per GPU. This switch does not change KV precision or draft precision. |
| **ATOM_DSV41_SIDE_STREAMS** | int (0/1/2) | 0 | How many of a layer's branches leave the main stream. **0** — none. **1** — the compressor, on the MoE's `alt_stream`, waited at the scorer rather than at attention, because `visible` counts the index row a boundary crossed in this same forward writes, so the scorer is its first reader a whole top-k chain earlier. It borrows that stream because the MoE joins it inside its own forward, a sublayer after the compressor was joined, so the two are never live at once. **2** — the same, plus the indexer on a stream of its own; it is the only branch live beside both others, so it is the only one worth a queue. A value outside 0–2 raises rather than rounding. |
| **ATOM_TOKEN_GRAPH_SIZES** | str | "256,512,1024,2048,3072" | Prefill token buckets to record as TR graphs (`atom/utils/region_graph.py`), comma-separated. Each bucket's forward is recorded once at startup as graph segments broken at the model's eager regions (DeepSeek-V4.1: indices, sparse attention, window write, compressor, indexer, Engram; Kimi-K3: the KDA recurrence and the MLA prefill core), and a prefill padded to the smallest bucket that holds it (under DP attention, every prefilling rank's to the one holding the group's largest) replays them instead of launching every kernel; a longer prefill runs eagerly. Empty records nothing. Only a backend with `supports_token_graph` uses it: DeepSeek-V4.1, and Kimi-K3 outside DP while every MLA layer of the target opted into the prefill split and takes it (no sparse layer, PCP > 1 or `ATOM_USE_TRITON_GEMM`); a drafter's layers are not recorded and do not count. No model on Kimi's MLA+GDN builder with a sparse MLA layer records any: Kimi-K3.1, whose MLA layers opt in but all carry a DSA indexer, and GLM-5.3-Flash, whose MLA layers are all sparse and opt nothing in. A disaggregated decode instance records none. The default stops at 3072 because the graph pool grows with the largest bucket: on V4.1 TP4 per GPU, FULL decode alone takes 1.15 GB, the five default buckets 3.1 GB, buckets up to 16384 10.8 GB. On Kimi-K3 TP8 per GPU (MI455X), FULL decode up to 32 requests takes 0.19 GB alone and 5.08 GB with buckets up to 8192; FULL decode up to 512 requests with the five default buckets takes 3.69 GB. Below 3072 a prefill step is CPU-bound, so a graph cuts its TTFT by 30–40 ms and padding to the next bucket costs about nothing; longer prefills are GPU-bound. The KV budget's graph estimate does not include these buckets: they come out of the safety margin. Under DP attention a rank with no prefill of its own gives its decode up for an idle step (no request, in the group's prefill phase) while a peer prefills, and every rank of the step replays one bucket, the smallest holding the group's largest row count. Without the prefill delayer (`ATOM_ENABLE_PREFILL_DELAYER=0`) a rank may decode beside a peer's prefill; it pads its decode rows to that bucket and replays the same prefill recording. |
| **ATOM_TOKEN_GRAPH_DP_MAX_TOKENS** | int | 512 | Under DP attention with a drafter, the largest decode token bucket recorded as a TR_HYBRID token graph; larger `bs × q` buckets are skipped at capture and left out of the graph memory estimate. Such buckets never run under DP, and recording them only grows the graph pool. The same skip on every DP rank keeps their capture loops in step. |
| **ATOM_DECODER_GRAPH_SIZES** | str | "1,2,3,4,5,6,7,8,12,16" | The `running_bs` at which DeepSeek-V4.1's decoder (layers 20..39) on a bounded-replay prefill's tail is recorded as a request graph (`models/deepseek_v41/decoder_graph.py`), comma-separated. The tail is laid out for the step's `running_bs` requests, a window each, at one set of addresses per `running_bs`, so a recording replays the whole decoder in one launch; any other `running_bs` runs the same layout eagerly, and empty records nothing. Not on an FP8 index plane. Under DP attention each size also records the tail of padding a rank finishing no prompt runs beside its peers. On a 16k-token prefill step the decoder in one graph cuts the step's CPU time from 84 to about 45 ms; the six sizes 1,2,3,4,8,16 add about 0.33 GB to the graph pool on V4.1 TP4. `running_bs` is always a cudagraph capture size (`ForwardMode.decide` rounds up the ladder), so the default follows the usual ladder up to 16; 5, 6, 7 and 12 were added because without them steps of 5-7 and 9-12 requests ran the decoder eagerly (on V4.1 EP4 + DP attention the graph pool stayed at 8.71 GB per GPU). |

**Level 0 is the default because forking measured slower, not faster.** Median
steady-state layer period, MI355X TP4 bf16 KV DSpark-5, 1024/1024 at
concurrency 64, ~10k sampled layers per trace:

| level | layer period | vs 0 |
|-------|--------------|------|
| 0 | 636.40 µs (repeat: 636.72) | — |
| 1 | 645.76 µs | +1.47% |
| 2 | 640.32 µs | +0.62% |

The anchor is the gap between consecutive `topk_gating` launches, so a branch
that moves to another stream cannot drop out of the sample. The two level-0
traces were taken either side of the other two, which puts the floor — session
drift included — at 0.05%, making those deltas 12× and 29× the noise; the
unfiltered medians (604.0/605.9 against 618.8 and 607.6) order the levels the
same way. End-to-end throughput cannot resolve this: one wall-clock number per
run carries 2–6% spread, which is why an earlier A/B called the same
arrangement a wash. Whoever revisits it should start from these numbers and
from `GPU_MAX_HW_QUEUES`, not from where the forks sit.

## V4 attention backend (Migration)

Selects between the legacy per-seq Python dispatch path in `atom/models/deepseek_v4.py`
and the new batched `V4AttentionBackend` (`atom/model_ops/v4_attention_backend.py`).
The new backend removes ~256 GPU→CPU `.item()` syncs per forward and is required
to enable CUDAGraph capture for V4. Legacy stays available during PR-A migration
for byte-equal A/B verification via dump-bisect; it is removed once all phases
land. See `atom/model_ops/v4_backend_gate.py` for the selector.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_V4_BACKEND** | str | `legacy` | `legacy` keeps the per-seq dispatch loop. `new` routes through `V4AttentionBackend`. Layer-restricted by `ATOM_V4_BACKEND_LAYERS` if set. |
| **ATOM_V4_BACKEND_LAYERS** | csv int | "" (= all) | Comma-separated layer ids that use the new backend (others stay legacy). Empty means: apply `ATOM_V4_BACKEND` uniformly. Used for layer-by-layer bisect during migration (e.g. `0,3,15,30`). |

## Prefix cache lookup

These options default on and reduce repeated prefix work or move it off the scheduler thread.
`ATOM_FRONTEND_PREFIX_HASH=0` and `ATOM_PREFIX_WALK_MEMO=0` give the same hits.
`ATOM_PREFIX_FAST_WALK=0` does not always: the fast walk compares tokens only on the last hit block, so a
64-bit xxhash chained-hash collision on an interior block reuses another
prompt's KV with no error (wrong output). `0` compares every hit block's tokens
and catches it; set it when chasing a corruption that does not reproduce.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_TOKENIZE_CACHE_BLOCK_HASHES** | bool | true | Keep the prompt block-hash chain that frontend prefix hashing ships to the engine (`ATOM_FRONTEND_PREFIX_HASH`) with each prompt the tokenizer cache stores, and on the next turn hash only the blocks after the tokenizer's matched prefix instead of the whole prompt. Content hashes only: whether a block's KV is still resident is decided by BlockManager, so this cannot turn into a KV prefix hit. The hashes count toward `ATOM_TOKENIZE_CACHE_MB`. Needs prefix caching, `ATOM_FRONTEND_PREFIX_HASH=1` and an active tokenizer cache. A prompt sent as token IDs (`prompt_token_ids`, gRPC) is stored with its chain instead, in a store of its own sized by `ATOM_TOKENIZE_CACHE_MB`; the next one takes the complete blocks it shares with the stored prompt sharing the most leading tokens, found by token comparison. The first reuses are checked against a full rehash, and any difference turns reuse off. `/debug/cache_stats` reports the blocks hashed and reused under `token_prefix_chains`. Multimodal requests hash as before. `0` hashes every prompt in full. |
| **ATOM_FRONTEND_PREFIX_HASH** | bool | true | Hash the prompt's block chain while the request is built (API server preprocessing executor) and ship it to the engine with a fingerprint of the prompt tokens, beside the request in the ADD message (never inside a pickled `Sequence`; with `DisaggCoreManager` only the decode engine, which allocates, gets it). The engine adopts it if block size, seed, length and fingerprint match and its first, middle and last links rehash equal, then uses it for the prefix walk, `allocate` and publishing the prompt blocks after prefill, so prefill hashes no prompt block on the scheduler thread (it hashes the prompt bytes once for the fingerprint, about 26 us at 186k tokens; the LMCache/offload and PD-transfer publish paths still hash their blocks). Any mismatch falls back to engine-side hashing. Read in the API server process. |
| **ATOM_PROMPT_IDS_B64** | bool | true | Read a chat request's `prompt_token_ids_b64` (the prompt ids packed as little-endian uint32 and base64-encoded into one JSON string, e.g. `base64.b64encode(array.array("I", ids).tobytes())` on a little-endian host) into the `array("i")` a `Sequence` stores, instead of parsing and validating a JSON list of ids. A P/D client sends this field in place of `prompt_token_ids`. A P/D prefill leg (`kv_transfer_params.do_remote_decode`) that got its ids this way does not echo them (`return_token_ids`), so the PD router carries no second JSON copy into decode's `kv_transfer_params`: decode reads the same field from the client body the router forwards. Any other request with `return_token_ids` (for example on a single server) still gets its ids, and a multimodal prefill still echoes (its ids have the image placeholders expanded). A multimodal decode leg runs on its prefill's expanded ids from `kv_transfer_params` and does not compare them with the b64 ids. Enable on P and D together; a mixed setup is not supported. Upgrade P and D before a client sends the field. A P or D that runs an ATOM without this change, or sets it to 0, makes the pair mixed. Malformed base64, an empty or ragged buffer, ids above int32, or ids that disagree with `prompt_token_ids` are a 422. Chat completions only. A request without `prompt_token_ids_b64` is served exactly as before. `0`: the field is ignored (one warning). Read in the API server process. |
| **ATOM_PREFIX_FAST_WALK** | bool | true | Look the prompt's chain up with C-speed `map` rounds (the first block alone, then 16, 64, ... blocks, so a cold prompt costs one lookup), compare tokens on the last hit block only (all blocks if that one differs), and let `allocate` claim the blocks `can_allocate` found instead of walking the prompt again; any block that changed in between sends it back to the block-by-block walk. `0` walks block by block with a token compare per block. |
| **ATOM_PREFIX_WALK_MEMO** | bool | true | Reuse a waiting request's prefix walk across the probes that run every scheduler tick: the delayer's head check and probe, and the DP chunk-cost estimate (`BlockManager.can_allocate_memoized`). It walks again when a hash the walk read is evicted, remapped to another block or revoked by a republish of its block, the hash at its first miss is published, `clear_cache` runs, more than 8192 such changes happened since its last check, or the request's token count or seed changed. The fit, state gates and replay are re-asked on every tick, so the answer equals the exact probe; admission still probes exactly. `0` re-walks every tick. |

## KV pool backend

No variables. The paged KV pool is the engine's own unless a KV connector
provides it (`KVConnectorBase.kv_pool_memory`,
`KVConnectorSchedulerBase.make_block_pool`). The `umbp_pool` connector hands it to
a MORI-UMBP standalone server so DP ranks share cached prefixes; it is set up
through `--kv-transfer-config` like any connector, e.g.
`{"kv_connector": "umbp_pool", "kv_connector_extra_config": {"address":
"unix:///tmp/umbp-l1/server.sock", "share_ratio": 0.5}}`. Below a share ratio
of 1, `placement` (`private`, `shared` or `write_through`) says where fresh
content goes and what moves between the private part and UMBP's. Its settings
are documented in `atom/kv_transfer/pool/umbp/settings.py`. It serves
DeepSeek-V4.1 under data-parallel attention (one runner per engine rank) and
needs a MORI build whose UMBP L1 client copies into held slots (`Fetch` with
`dst_slots`); startup refuses other models and tensor-parallel attention.

## State checkpoints

For models carrying per-request recurrent state (GDN: Qwen3-Next / Qwen3.5;
Kimi-K3's KDA; DeepSeek-V4's compressor ring), a checkpoint lets a later prefix
hit resume mid-prompt instead of recomputing from zero. *Where* they are placed
is a policy, set by `--state-checkpoint-interval-tokens` (three regimes carried
by the sign — see the [configuration guide](configuration_guide.md)) and the
flag below. Details in the state-checkpoint section of the
[scheduling & KV cache guide](scheduling_kv_cache_guide.md).

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_STATE_CHECKPOINT_DEMAND** | bool | 1 (true) | Set to `0` to stop a prefix hit that was refused for want of a checkpoint from placing a rung of its own, leaving the prompt-end anchor as the only placement. Overrides `--state-checkpoint-demand`, so the policy can be A/B'd without editing a launch script. The rung is most of the checkpoint write traffic and little of the read-back, and every write evicts something — `StateSlotPool.mark_speculative` carries the measurement. |
| **ATOM_STATE_CHECKPOINT_END_MARGIN** | int | 0 | Minimum number of prompt tokens left after the prompt-end anchor. The anchor goes on the last hash-block boundary at least `max(successor room, min final prefill rows, margin)` tokens before the prompt end: the largest of the three, not their sum. A chat template can re-render the tail of a prompt when the next user turn is appended: Qwen3.5's generation prompt ends in `<think>\n`, which the next turn drops, so the next prompt diverges at P-2 and an anchor whose last block covers P-2 (every prompt with P % 16 == 1) is never matched again. Set it to the template's generation-prompt length (`5` for Qwen3.5) to keep the anchor before that suffix. `0` keeps the old placement. Cost when the next turn does resend the prompt verbatim: the anchor moves back by up to `ceil((margin - room) / block)` hash blocks of recompute, where room is the larger of the other two terms: at most one block while the margin exceeds the room by no more than one block (Qwen3.5: margin 5, PAGE room 0, block 16), several for a larger margin. A prompt shorter than `margin + one block` keeps no anchor at all. |
| **ATOM_DSV4_STATE_REPLAY** | bool | 0 (false) | DeepSeek-V4: keep a prefix hit that reaches past the nearest state checkpoint by more than the window's receptive field (7,748 tokens on V4-Pro, 7,875 with MTP or DSpark) and recompute only that field below it, which rebuilds the state exactly, instead of resuming at the checkpoint (`Config.state_replay_tokens`). Off on anything but the DeepSeek-V4 trunk with compress ratios 4 / 128, and with context parallelism, a speculative method other than MTP or the model's own DSpark layers (not a separate `--draft-model`), prefix caching off, or a KV connector other than LMCache MP offload alone. With that one LMCache saves carry the PAGE KV alone, no state image (the native layout registers the PAGE group alone, under a namespace of its own, so a stock LMCache server's hit is how far that KV reaches), and a hit whose PAGE KV LMCache holds past the HBM prefix loads that KV alone and replays below it. Every other model, and DeepSeek-V4 without the replay, keeps storing images. |
| **ATOM_STATE_CHECKPOINT_INTERVAL_TOKENS** | int | — (the model's native interval) | vLLM plugin (DeepSeek-V4 and DeepSeek-V4.1 state checkpoints): overrides the checkpoint interval in tokens, snapped down to a multiple of the block size. DeepSeek-V4.1 with `AtomLMCacheOffloadConnector` requires it to equal the LMCache chunk size, so with the default 256-token chunk it must be `256`; the connector refuses any other value at startup. `>0` a rung every N tokens plus the prompt-end anchor and the demand rung; `-1` no rungs, anchor and demand only; `0` no state checkpoint is published, so there is no prefix hit at all (vLLM reports a hit only when every state checkpoint group is cached; the state checkpoint groups still allocate their working blocks). |
| **ATOM_STATE_CHECKPOINT_CHECK_BLOCKS** | bool | 0 (false) | vLLM plugin (state checkpoints) diagnostic: after every schedule, raise if a request holds more than two blocks in any state checkpoint group. |
| **ATOM_GDN_SSM_DTYPE** | str | `fp32` | Native ATOM server: storage dtype of the KDA recurrent state pool on Kimi-K3 and GLM-5.3-Flash: `fp32`, `fp16` or `bf16`; any other value fails at startup (the vLLM plugin ignores this variable and keeps the KDA recurrent state in fp32; `--mamba-cache-dtype` sets only the conv state). The recurrence computes in fp32 whatever the pool stores, so `fp16` halves the pool and rounds each state it writes back; prefer it to `bf16`, whose range the O(1) state does not need and whose shorter mantissa costs accuracy. Kimi-K3 mono decode serves `fp32` and `fp16` pools and refuses `bf16`. Qwen3.8-Flash-Next keeps its checkpoint's `mamba_ssm_dtype` whatever this says, but its mono decode refuses anything but `fp32`. |
| **ATOM_GDN_STATE_MIDSTEP** | bool | 0 (false) | Set to `1` to take Qwen3-Next / Qwen3.5 GDN state checkpoints inside a prefill forward, from the chunk kernel's per-64-token states, instead of cutting the prefill into several forwards that end on them. Applies to both the PAGE checkpoint path (Qwen3-Next / Qwen3.5, and Qwen4Exp under a KV transfer tier that reads PAGE images) and the fork-slot path (Qwen4Exp otherwise, and the Qwen GDN hybrids under pipeline parallelism or RapidServe). A Qwen4Exp build with a PLE layer (Qwen3.8) ignores it on both paths and warns once: nothing checkpoints the PLE windows inside a forward. Checkpoint positions move back onto the forward's 64-token grid, so a resume recomputes up to 48 more tokens. This switch does not gate Kimi KDA: native `kimi_linear` PAGE checkpoints with a conv/SSM image and pipeline parallel size 1 are midstep-readable by default whenever the effective checkpoint interval is nonzero, including `-1`. Kimi re-runs heads at ladder, demand and anchor targets; full shared scratch falls back to an anchor cut. |
| **ATOM_QWEN35_GDN_MERGE_QKVZBA** | bool | 1 (true) | Qwen3.5 GDN input projection. The default builds one `in_proj_qkvzba` layer; set to `0` to keep `in_proj_qkvz` and `in_proj_ba` separate. Merging removes one FP8 GEMM and one activation quant per GDN layer (about 11.8 us/layer at TP4 bs1): `in_proj_ba` is 32 columns per rank, padded to a full 128-column tile, so on its own it costs nearly as much as the 5120-column `in_proj_qkvz` next to it. Only applies to per-token FP8 checkpoints -- block-scale ones never merge (32 columns is not a whole number of 128-column scale blocks) and BF16 ones always do. |
| **ATOM_FUSED_NORM_PER_TOKEN_QUANT** | bool | 0 (false) | Set to `1` to let `GemmaRMSNorm` fold a per-token FP8 activation quant into the norm, as it already does for `per_1x128` block scales. On the fused all-reduce path the all-reduce, the Gemma RMSNorm and the quant become one kernel instead of two; off that path (layer 0, or no all-reduce fusion) the norm and the quant stay two kernels as today. Default `0`: it changes the norm's return arity for every per-token model that reads `use_fused_quant`, Qwen3-Next as well as Qwen3.5, and is not yet validated on GPU. Refused on an aiter whose fused per-token path drops `gemma_norm` (it would normalize with `x * w`). |

### LMCache offload tier

ATOM's own offload knobs are defined in `atom/utils/envs.py`; their behavior is
documented in `atom/kv_transfer/offload/README.md`. Where a
`kv_connector_extra_config` key also exists, it takes precedence over the env
var. `LMCACHE_EC_PIN_TIMEOUT_SEC` belongs to LMCache and is read only to
derive a bound.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_KV_OFFLOAD** | str | "" (off) | Enables KV offload without `--kv-transfer-config`, so a launcher that owns that flag for P/D can still add offload. `lmcache` selects the in-process `lmcache_offload` connector, `lmcache_mp` the standalone-server `lmcache_mp` connector (start `lmcache server` first), `mooncake_store` the `mooncake_store` connector, which puts and gets KV chunks straight to a Mooncake Store with no LMCache (start the Store's master and owners first; it moves the dense KV layout, M3 PAGE layout, and V4.1's PAGE regions, whose state is rebuilt by replay). With a P/D connector in `--kv-transfer-config`, both run behind a `multi` connector. Setting it while `--kv-transfer-config` already names an offload connector is an error. |
| **ATOM_KV_OFFLOAD_EXTRA_CONFIG** | JSON object | "" | The offload connector's `kv_connector_extra_config`: `lmcache.<field>` overrides (e.g. `{"lmcache.chunk_size": 256}`), for `lmcache_mp` `lmcache.mp.*` options (e.g. `{"lmcache.mp.port": 5556}`), and for `mooncake_store` the `mooncake_store.*` settings (e.g. `{"mooncake_store.master": "10.0.0.1:26051", "mooncake_store.metadata": "http://10.0.0.1:26080/metadata"}`; all of them are listed in `atom/kv_transfer/offload/README.md`). Requires `ATOM_KV_OFFLOAD`. |
| **OFFLOAD_COPY_WORKERS** | int | 1 | Save executor threads per offload worker. Also scales the default `OFFLOAD_MAX_PENDING_SAVES`. |
| **OFFLOAD_LOAD_WORKERS** | int | 1 | Load executor threads per offload worker. DSV4's in-process path ignores it (its SLOT load path needs a serial load executor). |
| **OFFLOAD_MAX_PENDING_SAVES** | int | unset: `max(2, 2 × OFFLOAD_COPY_WORKERS)` for connectors, × `pipeline_parallel_size` on Kimi-K3's, since under PP a save reports only once every stage has stored. The scheduler's state-tier stores take the connector's bound (16 on Kimi-K3 at PP8 with one copy worker), and **2** only behind a connector that sets none | Bound on running-plus-queued saves. KV and state saves share it because both pin the same pool. A non-integer raises on the connector path and warns (using 2) on the state-tier path. Overridden by `max_pending_saves` in `kv_connector_extra_config`. While both are unset, `mooncake_store` leaves its saves unbounded (one per request in flight at most). |
| **OFFLOAD_MIN_LOAD_TOKENS** | int | 8192 (512 with a Mooncake Store tier) | Smallest external-tier hit worth loading; shorter hits are recomputed. Negative values clamp to 0. Every Mooncake Store tier defaults to 512, independently of the DP routing strategy, so it serves what HBM would; set the variable to override either default. |
| **OFFLOAD_MIN_SAVE_TOKENS** | int | 8192 | Shortest prefix native `lmcache_mp` stores, as an absolute boundary for normal and late saves. Keep it at most `OFFLOAD_MIN_LOAD_TOKENS`'s value: a prefix shorter than the save threshold is never stored. Other connectors ignore it. |
| **ATOM_STORE_SAVE_BATCH_CHUNKS** | int | 0 | Opt-in save pipeline of the KV-store offload connectors (`mooncake_store`). `0` saves serially: each window is looked up, packed and put in turn on the save thread. A value of 1–64 moves every store call of a save to one sender thread per worker, which puts batches of at most this many missing chunks while the save thread packs the next one and its next window's lookup is already queued; two connector-wide credits bound the batches being packed or put. Held chunks are skipped either way. The sender's one preparing flag serves a single save thread, so a value of 1–64 needs `OFFLOAD_COPY_WORKERS=1` (the default) and raises at connector init otherwise. A non-integer or a value outside 0–64 also raises at connector init. An empty value means 0. |
| **OFFLOAD_LOOKUP_MEMO_STEPS** | int | 32 | Scheduler steps a memoised tier-lookup answer is replayed before the tier is asked again. |
| **OFFLOAD_LOOKUP_RETRY_STEPS** | int | 32 | Scheduler steps a failed tier lookup suppresses the next attempt. |
| **OFFLOAD_ASYNC_LOOKUP_DEPTH** | int | 16 | `lmcache_mp` sends tier lookups for the head of the waiting queue before admission, as non-blocking requests, and admission consumes the answer; a request whose answer has not arrived is passed over (in arrival order) instead of blocking the scheduler. This is how many waiting requests per scheduling pass get a prefetched lookup. |
| **OFFLOAD_LOOKUP_DEFER_S** | float | 2.0 | How long admission may pass over a request whose prefetched lookup is still in flight (finite, ≥ 0). After it `lmcache_mp` waits for the answer; the Mooncake Store never waits and admits the request with the answer it holds, none if the lookup has not finished. Also bounds how long a `lmcache_offload` state tier holds an admission for the LRU touch verdict on the CPU state image it would load; `0` disables the hold. |
| **OFFLOAD_MP_LOOKUP_THREAD** | bool | 0 | `lmcache_mp`: a scheduler-process thread sends each request's tier lookup as soon as it arrives (from the input IO thread) and chains the prefetch-status query the moment the lookup is acknowledged, instead of advancing lookups only when the scheduler runs a pass (nothing advanced during a forward). Admission, `OFFLOAD_ASYNC_LOOKUP_DEPTH` prefetch and detaching are unchanged. An answer left unconsumed for 0.4 x the server's read TTL (`lmcache.mp.read_ttl_seconds`, default 300 s, so 120 s) has its read locks released and is asked again. |
| **OFFLOAD_MP_LOOKUP_WINDOW** | int | 64 | With `OFFLOAD_MP_LOOKUP_THREAD`: how many lookups the thread keeps in flight or answered but not yet consumed. Each answered one holds tier read locks until admission consumes it. |
| **OFFLOAD_MP_TRANSFER_THREAD** | bool | 0 | `lmcache_mp`: TP workers submit stores and retrieves from a thread instead of the forward thread, fenced by reused interprocess events recorded on the forward thread. An LMCache adapter that records its own pooled producer events must accept `producer_event_recorded`, or the worker keeps submitting inline. |
| **OFFLOAD_MP_SAVE_SAME_STEP** | bool | 0 | `lmcache_mp`: emit a prefill chunk's save in the step that computes it instead of one step later. The worker fences it right after that step's forward is enqueued and submits it once the forward has finished: with `OFFLOAD_MP_TRANSFER_THREAD` as soon as the fence completes, otherwise after the forward returns. (Submitting mid-forward would make the LMCache server wait on its single copy stream and block every transfer queued behind the save.) Off under pipeline parallelism and for native-state (DSv4) layouts. |
| **OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT** | bool | 1 (true) | On by default; set to `0` to always wait for the lookup. Admit a prefill without waiting for its external-tier lookup when the lookup cannot change what is loaded: the HBM prefix leaves fewer than `OFFLOAD_MIN_LOAD_TOKENS` tokens uncached, so every load path would refuse the tier hit. Requires an asynchronous lookup (LMCache MP) and is not applied with joint KV/state offload. The lookup is still sent, because it refreshes the prefix's L1 LRU recency and opens the MP session whose end touches the request's chunks; its answer is not used as a load hit. The save floor starts at the HBM prefix and is lowered to the tier's contiguous hit when the answer arrives (or to 0 if it never does), so chunks the tier evicted are stored again. Read locks are released when the answer arrives; the MP session ends after that, and an unanswered lookup is given up after 120 s, leaving its locks to the read TTL. |
| **OFFLOAD_PROFILE** | bool | 0 | Emit `[OFFLOAD-SAVE-PROF]` / `[OFFLOAD-LOAD-PROF]` per-transfer records, and once a minute an `[OFFLOAD-PERF]` line per scheduler with lookup/save/load-skip counters and per-step timings. An empty value reads as off. |
| **OFFLOAD_SINGLE_STREAM** | bool | 0 | Experimental: run the staging pack and copy legs on one stream. |
| **ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK** | float | 0.7 | Early tier load, Mooncake Store only (a waiting request whose async lookup answered gets its blocks and its load on any scheduler tick, not only in the admission pass). No early allocation once the KV pool would be fuller than this fraction; the request is left to the admission pass. |
| **ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC** | float | 0.15 | Cap on the KV blocks held by early-loaded requests, as a fraction of the pool. |
| **ATOM_OFFLOAD_LOAD_EVENT_WAIT** | bool | 1 | Offload load wait: the doorbell part (on by default, `0` turns it off). Installed only when the KV connector's offload tier loads early (`supports_early_load`: Mooncake Store); with any other connector (dense or DSV4 offload, P/D only) there is no hook and nothing changes. An engine step hook (`atom/kv_transfer/offload/load_wait.py`) of the single-engine and DP engine loops (`EngineCore`, `DPEngineCoreProc`; not `PPEngineCoreProc` nor the RapidServe cores). Before each `schedule()` it runs the early tier load (not while a decode is running: that decode's page reservation is installed inside `schedule()`) and ships the loads it started. Workers ring a doorbell on their KV output channel when a load job ends, and a Store lease renewal (`ATOM_STORE_ASYNC_RENEW`) that finishes or reaches its timeout rings it in the engine; after a ring the engine fetches one completion answer requested after it before `schedule()` (a query round trip, bounded by one forward; none before the first forward), so a load that already landed prefills one forward earlier. Loads still in flight are waited for only by the hold (`ATOM_OFFLOAD_LOAD_WAIT_HOLD`, on by default). Rank-local, no collective. Counters are logged once a minute per rank (`[LOAD-WAIT]`). |
| **ATOM_OFFLOAD_LOAD_WAIT_HOLD** | bool | 1 | On by default (`0` turns it off); needs `ATOM_OFFLOAD_LOAD_EVENT_WAIT`. Also holds the step for the loads the pre-schedule pass started while holding pays: at most `tick * gain / (cost * dp_size)` and never more than one tick, where `tick` is the wall time of the engine's last forward, `gain` the started loads this step could still admit (slot and token budget) and `cost` the requests the step carries anyway (`running` plus the admittable waiters ahead). The hold blocks on the doorbell, not a sleep, and ends as soon as every started load landed; a load that misses the bound rides the forward, a failed one falls back to prefill. **DP peers:** the hold delays every DP peer at the next forward collective; the bound charges that through `cost * dp_size`, never exceeds one tick, and is 0 while any rank of the DP group has a running decode (one more flag on the existing per-step `_sync_dp_state` reduction, no new collective; kept between syncs under `ATOM_DP_SYNC_INTERVAL`). `tick` includes the DP dummy forward, so an idle rank measures the group's step, not its own last prefill. With no decode anywhere (a P/D prefill instance) the bound is unchanged. **Measured:** 1P1D (P DEP4 with Mooncake Store, D DEP4) DeepSeek-V4.1-Flash on MI355X, AgentX c256: TTFT mean -20.2% (P90 -24.9%), ITL mean -1.0%, throughput +0.55% against `ATOM_OFFLOAD_LOAD_EVENT_WAIT=0`. **When to turn off:** if a deployment shows an ITL or throughput loss (not measured yet: 4P8D, a DP aggregated Store server, where the group-decode flag keeps the hold at 0 while any rank decodes), set `0`; the doorbell and the fresh answer before `schedule()` stay on. |
| **OFFLOAD_GPU_STAGING_CHUNKS** | int | derived from KV geometry | GPU staging buffer size in LMCache chunks (≥ 1). |
| **OFFLOAD_GPU_STAGING_MAX_BYTES** | int | unset | Upper bound on the GPU staging buffer in bytes; must hold at least one chunk. Unset, `mooncake_store` bounds it at 48 MiB, which it holds back from the KV budget per save and load thread. |
| **OFFLOAD_RELEASE_GPU_STAGING_AFTER_TRANSFER** | bool | 0 | Free the GPU staging buffer after each transfer instead of keeping it. |
| **OFFLOAD_SLOT_STAGING_SLOTS** | int | 1 | DSV4 in-process SLOT sidecar staging rows. Overridden by `slot_sidecar_staging_slots`. |
| **OFFLOAD_COMMITTED_SIDECAR_CAPACITY** | int | 65536 | DSV4 in-process committed SLOT sidecar index capacity. Overridden by `committed_sidecar_index_capacity`. |
| **OFFLOAD_PUBLICATION_TIMEOUT_S** | float | 5.0 | DSV4 in-process wait for a saved SLOT sidecar to become visible (finite, ≥ 0). |
| **OFFLOAD_PUBLICATION_POLL_INTERVAL_S** | float | 0.01 | Poll period of that wait (finite, > 0). |
| **LMCACHE_MP_TRANSFER_MODE** | str | auto | `lmcache_mp` transfer mode: `auto` or `lmcache_driven` (`engine_driven` is rejected). Overridden by `lmcache.mp.mp_transfer_mode`. |
| **LMCACHE_CHUNK_SIZE** | int | 256 | LMCache's chunk size in tokens (an `lmcache.chunk_size` extra takes precedence). With `--dp-load-balance prefix_spread` or `share_cache` and `lmcache_mp` across more than one routable engine, it must equal the MP server's `--chunk-size`; startup refuses a mismatch. |
| **LMCACHE_EC_PIN_TIMEOUT_SEC** | float | LMCache's own (300) | LMCache's source-pin timeout. ATOM reads it only to derive the engine's save-abandon window (`pin + 30s`), so the two stay ordered: a lost store report is reclaimed only after LMCache would already have force-unpinned its source. Non-positive disables ATOM's reclamation. ATOM sets no default of its own and, when unset, assumes LMCache's. |

## Mooncake Store lease renewal (opt-in)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_STORE_ASYNC_RENEW** | bool | 0 (off; any value other than empty, `0`, `false`, `no` or `off` enables it) | Mooncake Store only. Renew the read leases of the chunks a load reads (a snapshot of immutable keys) on the bounded renewal executor instead of blocking the scheduler thread right before dispatch. A load whose renewal has not finished stays parked and is retried on the next scheduler step until 1 s after the renewal was submitted (a renewal queued behind others in a burst can time out before it ran), so with the flag on a load whose renewal has not finished goes out one or more steps later than with the synchronous renewal (which blocks for up to 1 s instead), while a fresh hit (no renewal needed), a rejected submission or a new submission while an earlier renewal is still stuck dispatches in the same step (a renewal already queued behind a hung RPC stays parked until its own 1 s timeout); a finished renewal (whatever it answered), a timeout (1 s), an executor error, a cancelled renewal, a rejected submission or a renewal still stuck from an earlier load all dispatch the GET as the synchronous path does, because the GET validates what the Store holds. The `[OFFLOAD-PERF]` counters (`OFFLOAD_PROFILE=1`) report `renew_parked` (polls while parked, not steps) and `renew_fallback_<reason>`. Aborting a request before its load is dispatched releases its reservation without a GET and cancels a queued renewal; a running renewal cannot be cancelled, so it is kept until it returns and later loads skip renewal (`renew_fallback_renewal_busy`) meanwhile. Once dispatched, the blocks stay until the workers' terminal report. Off keeps the synchronous renewal. |

## KV cache events

The scheduler can publish prefix-cache changes (`BlockStored`, `BlockRemoved`,
`AllBlocksCleared`; KV received from a PD producer is a `BlockStored` on `GPU`
like any other) over ZMQ so external routers and cache managers can mirror what
each engine holds. Events are encoded as vLLM's: a batch is a msgpack array
`[ts, events, data_parallel_rank]` and each event a map tagged with `type`. Every
block of a multimodal request carries `extra_keys` entry `[[seed, 0]]`, `seed`
the request's cache seed in 16 hex digits: an ATOM marker that the block's hash
is seeded by its media, so it must not be matched by tokens. Every batch
carries a monotonic 8-byte sequence number, and the first (seq 0) is a lone
`AllBlocksCleared`; a consumer that sees a gap can ask for the missed batches
over the optional replay socket. Events are advisory and never stall inference:
the in-process queue drops the oldest batch when full. These variables are the
only way to configure the feature today: they build `KVEventsConfig` (see
`atom/config.py`) and there is no CLI flag.

Endpoint rules: each publisher binds its PUB and replay endpoints offset by its
data-parallel rank (see `ATOM_KV_EVENTS_ENDPOINT`), so with `tcp://` the two
configured ports must be at least `data_parallel_size` apart or rank N's PUB
lands on rank N-1's replay port. Under pipeline parallelism only the head stage
publishes; downstream stages bind nothing. Prefill/decode disaggregation runs
separate engine processes, and only decode publishes; if other engines share
the host, give each its own endpoints.

Discovery: `GET /kv_event_sources` maps the global DP rank of each engine the
server runs to where its publisher binds: `endpoint`, offset per rank like the
bind itself (a wildcard host stays a wildcard, so a consumer substitutes the
server's address), `topic`, `block_size`, the tokens per hashed block, and
`replay_endpoint`, offset alike, when replay is on. It is `{}` with events off or
the `null` publisher. A server that offloads to a Mooncake Store
(`mooncake_store`) also reports `offload`, the same for every rank: `backend`,
the pools' `masters`, and the key rule's `namespace`, `chunk_tokens` and `world`,
with `min_load_tokens`, the threshold the engine resolved (`OFFLOAD_MIN_LOAD_TOKENS`
when set, else the Store's own 512), and `chain_check`, the hex
digest of the first chunk of tokens `0..chunk_tokens`, by which a router checks
that it computes the same keys.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_KV_EVENTS_ENABLE** | bool | 0 (false) | Set to `1` to publish KV cache events. |
| **ATOM_KV_EVENTS_PUBLISHER** | str | `zmq` | `zmq` or `null` (accepts events and discards them). |
| **ATOM_KV_EVENTS_ENDPOINT** | str | `tcp://127.0.0.1:5557` | ZMQ PUB bind address. Under data parallelism every rank binds its own socket: `tcp://` endpoints get the DP rank added to the port, `ipc://`/`inproc://` endpoints get a `_dp<rank>` suffix. Rank 0 uses the configured value unchanged. |
| **ATOM_KV_EVENTS_TOPIC** | str | `""` | Subscription topic prefix sent as the first frame of every message. |
| **ATOM_KV_EVENTS_HWM** | int | 0 | ZMQ high-water mark on the PUB socket (0 = unlimited). |
| **ATOM_KV_EVENTS_BUFFER_STEPS** | int | 10000 | Depth of the in-process queue between the scheduler and the sender thread. When full, the oldest batch is dropped and counted in the publisher's `dropped` stat; the dropped batch still consumes a sequence number, so subscribers see the loss as a gap. |
| **ATOM_KV_EVENTS_REPLAY_ENDPOINT** | str | `""` | ZMQ ROUTER bind address for replay requests, served with vLLM's protocol. Empty disables replay (PUB-only). A DEALER sends `[b"", start]`, `start` an 8-byte big-endian sequence, and receives `[b"", topic, seq, payload]` for every retained batch with `seq >= start`, then the end marker `[b"", b"", REPLAY_DONE, window]`: `REPLAY_DONE` is eight `0xff` bytes and `window` the msgpack `[oldest, latest]` seqs retained (vLLM sends it empty). Offset per DP rank the same way as the PUB endpoint. Replay is serviced on the sender thread with non-blocking sends: a client that stops reading has its replay abandoned (counted in `replay_aborted`) rather than stalling live publication. |
| **ATOM_KV_EVENTS_REPLAY_BUFFER_STEPS** | int | 10000 | Number of most recently *sent* batches retained for replay. Independent of `ATOM_KV_EVENTS_BUFFER_STEPS`; each entry holds an encoded payload including token ids, so size it against the event rate and memory budget. Map-encoded events name every field, so a payload is larger than with the `array_like` encoding before: about +93% for a decode step's single-block events, under +2% for a prefill step's large stores, whose token ids dominate, and +32% for a prefill step that also removes 2,048 blocks. Must be >= 1 when replay is enabled. |

## Shutdown

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_SHUTDOWN_TIMEOUT_S** | float | 5 | Seconds that shutdown waits for child processes to exit on their own before terminating them (SIGTERM, then SIGKILL): the server process waits this long for its EngineCores, and each EngineCore for its ModelRunner workers. All the children of one process share the same deadline. Must be finite and positive. Raise it when workers need longer to finish on exit, for example to write a profiler's output (`rocprofv3` writing a thread trace can take minutes). Set it before starting the server; every process reads it. |

## Profiling & debugging

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_METRICS_UPDATE_INTERVAL_S** | float | 1.0 | Shared interval in seconds for ordinary/DP/PP engine metrics pushes and API snapshot refresh. Must be finite and positive; read when each loop starts, so set it before starting every service process. Prometheus scraping is configured independently. Does not cache rendered `/metrics` responses or change when histogram observations are recorded. |
| **ATOM_ENABLE_METRICS_DEVICE_TIMER** | bool | 0 (false) | Set to `1` before starting the service to collect GPU forward duration and cumulative request prefill GPU time. Uses CUDA/HIP events, a reusable pool capped at 256 pending pairs, and FIFO polling that stops at the first incomplete event. Adds event recording and query overhead; disabled services emit no GPU timing samples. Agentic dashboard CI explicitly enables it. |
| **ATOM_TORCH_PROFILER_DIR** | str | — | When set, enables PyTorch profiler and writes traces to this directory. Create subdirectories per rank (e.g., `rank_0`, `dp0_tp0`). An empty value (`ATOM_TORCH_PROFILER_DIR=`) reads as unset, so a launcher can clear it inline. `--torch-profiler-dir` takes precedence over it. |
| **ATOM_ONLINE_QUANT_INFO_DIR** | str | — | Directory where rank 0 writes the `online_quant_info_*.json` dump after online quantization. Unset or empty falls back to `ATOM_TORCH_PROFILER_DIR`, then to the working directory. Unlike `ATOM_TORCH_PROFILER_DIR`, setting it does not also give the engine a profiler directory. |
| **ATOM_PROFILER_MORE** | bool | 0 (false) | When `ATOM_TORCH_PROFILER_DIR` is set and this is `1`, enables detailed profiling: `record_shapes`, `with_stack`, and `profile_memory`. Applies to both the run-phase profiler and the CUDA-graph capture profiler. Each option can be overridden individually by the per-option flags below. |
| **ATOM_PROFILER_RECORD_SHAPES** | bool | `ATOM_PROFILER_MORE` | Set to `1`/`0` to enable/disable `record_shapes`. Takes precedence over `ATOM_PROFILER_MORE`; unset or empty falls back to it. |
| **ATOM_PROFILER_WITH_STACK** | bool | `ATOM_PROFILER_MORE` | Set to `1`/`0` to enable/disable `with_stack` (Python stack capture). Takes precedence over `ATOM_PROFILER_MORE`; unset or empty falls back to it. |
| **ATOM_PROFILER_PROFILE_MEMORY** | bool | `ATOM_PROFILER_MORE` | Set to `1`/`0` to enable/disable `profile_memory`. Takes precedence over `ATOM_PROFILER_MORE`; unset or empty falls back to it. |
| **ATOM_ENABLE_DETAILED_ANNOTATION** | bool | 0 (false) | When profiling is active, appends detailed attention aggregates to the `prefill[]`/`decode[]` trace labels: `sqsq` (Σ N_Q²), `sqsk` (Σ N_Q·N_KV), and `sk` (Σ N_KV), where N_Q is the scheduled query tokens and N_KV the KV length per request. Used to estimate attention FLOPs for downstream roofline analysis. |
| **ATOM_LOG_LEVEL** | str | `INFO` | Standard Python logging level name for ATOM's `atom` logger and its console handler (for example, `DEBUG`, `WARNING`, or `ERROR`). `NOTSET` and invalid names fall back to `INFO`. Each ATOM record is printed once: by the application's handlers on the root logger when it has any (for example after `logging.basicConfig`), in the application's format; otherwise by ATOM's own console handler. The root logger's level does not filter ATOM records; this variable does. The diffusion server's `--log-level` overrides this variable for the server and its workers. This does not control AITER logging; set `AITER_LOG_LEVEL` separately for the AITER library. |
| **ATOM_LOG_MORE** | bool | 0 (false) | If set to `1`, ATOM's own console handler uses a verbose format (includes process name, PID, path, line number, function name). Records printed by the application's root-logger handlers keep the application's format. |

## Garbage collection

CPython's generation-2 pass is stop-the-world and walks every tracked
container, so its cost tracks the live heap — which in a serving process is
almost entirely startup state (model, compiled graph, tokenizer, KV block
pool) that is never garbage. Measured on DeepSeek-V4-Flash-DSpark tp1: 242.8 ms
in the EngineCore, up to 596 ms in a ModelRunner worker, while reclaiming zero
objects once startup was done. See `atom/utils/gc_utils.py`.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_GC_FREEZE** | bool | 1 (true) | Move the startup heap into CPython's permanent generation once warmup is done, so collections stop scanning it. Applied in every process that outlives startup — the API server, the atomesh frontend, every EngineCore and every ModelRunner worker; undone on engine shutdown so an in-process teardown does not leak. Set `0` to keep the pre-freeze behaviour. |
| **ATOM_GC_DEBUG** | bool | 0 (false) | Log every collection: generation, duration, objects reclaimed, objects tracked. Costly — counting the tracked set on every pass added ~90s of startup on a V4-Flash tp1 — but the only way to see these pauses, since a stall in the EngineCore idles the workers with no event in their torch trace. |
| **ATOM_GC_THRESHOLD** | csv int | "" (= CPython default 700,10,10) | `t0,t1,t2` for `gc.set_threshold()`. Thresholds are per-interpreter, so each process reads it independently; anything that is not three integers is logged and ignored, applying nothing. Raising these does not make a pass cheaper, it makes passes rarer — the same total scan lands in fewer, longer stop-the-world pauses, which is a trade against tail latency and not measured here. It is also **not uniform across processes**: at concurrency 4096 the API server's collector ran 13,956 times in twenty minutes over a set that grew to 688,646 objects and reclaimed **zero**, while each ModelRunner worker reclaimed thousands per pass, where spacing collections out defers real work. Read `atom:gc_collected_total` for the process you mean to tune before setting this — and note that only the API server exports it, so a worker has to be read with `ATOM_GC_DEBUG=1`. |

Raising a process's thresholds is free only while its collector keeps finding
nothing to free, which is a property of that one process, so it is exported
rather than assumed. All three are wired into the API server only; the engine
and worker processes serve no `/metrics`, so `ATOM_GC_DEBUG=1` is what reads
them there.

- **`atom:gc_collected_total`** (`/metrics`, per generation — `prometheus_client`
  appends the `_total`) is the invariant as a series. Flat after startup is the
  expected shape; a rising line means the process has started building reference
  cycles, and spacing its collections out would defer real work into a growing
  heap. `atom:gc_collections_total`, `atom:gc_uncollectable_total` and
  `atom:gc_threshold` sit beside it for context. All are O(1) reads taken at
  scrape time, which is a bound and not a preference: `/metrics` renders on the
  loop that delivers every stream. The frozen count is deliberately **not**
  here — `gc.get_freeze_count()` walks the permanent generation (11.9 ms at
  430k frozen, the cost freezing exists to remove) for a number that changes
  twice in a process's life. The startup log has it, and so does the census.
- **`reclaim_watch`** logs one warning — once, not per check — if that line
  ever rises, because a counter nobody looks at is not a safeguard. It sees
  only what a collection reclaimed, so cyclic garbage that reaches gen-2 before
  it dies is invisible to it where gen-2 passes are rare; the gen-2 size in
  `/debug/gc_census` is what shows that.
- **`GET /debug/gc_census`** breaks the scanned set down by type and by owning
  library. Unlike the metrics it walks every tracked object (~1s at a million),
  so it is asked for, never scraped, and it runs in a worker thread rather than
  on the loop that delivers the streams. It reports counts only: naming what a
  container *holds* would mean serialising the keys of parsed request bodies
  into an unauthenticated response. `top` and `types_per_owner` bound the two
  breakdowns.

## Incremental detokenizer

Streaming decodes each delta from two `tokenizer.decode` calls that share a
window start, so subtracting one from the other isolates the new text without
emitting a half-formed UTF-8 character. These two settings govern the shortcut
that removes one of those calls. Nothing here is related to the KV prefix
cache, which is what "cache" means everywhere else in this repository.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_DETOKENIZER_DELTA_REUSE** | auto \| on \| off | auto | Whether the incremental detokenizer may reuse the delta it last emitted in place of one of its two `tokenizer.decode` calls per update. The two decodes share a window start so that subtracting one from the other isolates the new text; the first one only ever yields a length, and its span is what the previous call already emitted. Measured on DeepSeek-V4-Pro: **1.74x** at one token per update, **1.40x** at sixty-four. Holds only where decoding a token span does not depend on where the window started — true for the byte-level BPE tokenizers measured (DeepSeek, Qwen3.5, GLM-5.2), not for a SentencePiece-style decoder that adds or strips a leading space by position. `auto` therefore verifies it at startup (~15 ms) instead of assuming it from a class name, and leaves it off on any failure. Case-insensitive; an unrecognised value is logged and leaves reuse off, since off is what someone spelling this setting is reaching for. Unrelated to the KV prefix cache. |
| **ATOM_DETOKENIZER_AUDIT_EVERY** | int | 1000 | How often a reused delta is checked against a real decode once reuse is on. A mismatch answers that call from the decode, then turns reuse off for the process and logs once. Only audited calls are checked, so at the default up to 999 deltas can ship between a tokenizer starting to disagree and the audit that notices it; `1` checks every update, which is what the startup probe runs at. An unusable value — 0, negative, or not a number — is logged and the default used; this is not how reuse is turned off, `ATOM_DETOKENIZER_DELTA_REUSE=off` is. |

### Debug dump (`atom.utils.debug_helper`)

Env-gated dump / compare / monkey-patch primitives for forward bisect &
batch invariance investigation. All entries are **no-op when their
controlling `*_DIR` is unset**, so they are safe to leave wired into
production paths. See `.claude/skills/dump-bisect-debug.md` for the
methodology and `atom/utils/debug_helper/` for the implementation.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_FWD_DUMP_DIR** | str | — | Enables `install_block_forward_hooks`. Per-Block hidden state is saved to `{DIR}/layer{LL}_{Cls}_rank{R}[_call{NNN}].pt`. |
| **ATOM_FWD_DUMP_LAYERS** | csv int | "" (= all) | Comma-separated layer ids to dump (e.g. `0,5,15,30`). Empty string means dump every layer. |
| **ATOM_FWD_DUMP_BLOCK_CLASS** | csv str | `Block` | Module class names to hook. Multiple values supported (e.g. `Block,DeepseekV4Attention,MoE,Compressor,Indexer`) for sub-stage bisect. Override per model. |
| **ATOM_FWD_DUMP_LAYER_ATTR** | str | `layer_id` | Attribute name on the block carrying its index. Some non-DeepSeek models use `layer_idx`. |
| **ATOM_FWD_DUMP_ONE_SHOT** | bool | 1 (true) | When `1`, only the first call per layer is dumped (typical: warmup). Set to `0` to enumerate every call (`_call000.pt`, `_call001.pt`, …) — required when bisecting per-seq dispatch loops. |
| **ATOM_WEIGHT_DUMP_DIR** | str | — | Enables `maybe_dump_weights_and_exit`. Per-rank params + buffers for selected layers dumped to `{DIR}/weight_rank{R}_layer{L}.pt`. Skips `.experts.*` (FP4 packed). |
| **ATOM_WEIGHT_DUMP_LAYERS** | csv int | `0` | Comma-separated layer ids to dump weights for. |
| **ATOM_WEIGHT_DUMP_EXIT** | bool | 1 (true) | When `1` (default), call `sys.exit(0)` after dumping. Set to `0` to continue inference after dump. |
| **ATOM_DEBUG_TOPK** | int | 0 | Set to `K > 0` to log top-K logits per row from `Sampler.forward` via `maybe_log_topk()`. Only rank 0 writes. |
| **ATOM_DEBUG_TOPK_PATH** | str | — | Optional output file for top-K logs. Writes to stderr if unset. |

CLI for comparing dumps:

```bash
python -m atom.utils.debug_helper.compare slot-invariance --dir DIR --n-slots 4
python -m atom.utils.debug_helper.compare ref-vs-target  --dir DIR
python -m atom.utils.debug_helper.compare layer-bisect   --dir DIR --threshold 0.99
python -m atom.utils.debug_helper.compare schema --a A.pt --b B.pt
```

## Benchmarks (optional)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **OPENAI_API_KEY** | str | — | API key for OpenAI-compatible benchmark requests. |
| **VLLM_USE_MODELSCOPE** | bool | false | If set to `true`, use ModelScope for model downloads in benchmarks. |
| **SAVE_TO_PYTORCH_BENCHMARK_FORMAT** | bool | false | If set, save benchmark results in PyTorch benchmark format. |

## Internal / Set by ATOM

The following variables are set internally by ATOM; users typically do not need to configure them:

| Variable | Description |
|----------|-------------|
| **AITER_QUICK_REDUCE_QUANTIZATION** | Set to `INT4` for Llama models with bf16/fp16. |
| **TORCHINDUCTOR_CACHE_DIR** | Inductor cache, set by `atom/process_env.py` `set_compile_cache_dirs` when the compiler interface initializes its cache. |
| **TRITON_CACHE_DIR** | Triton cache, set by `atom/process_env.py` `set_compile_cache_dirs` when the compiler interface initializes its cache. |

## Reference

Environment variables are defined and accessed via `atom.utils.envs`:

```python
from atom.utils import envs

# Example: check data parallel size
dp_size = envs.ATOM_DP_SIZE
```

See `atom/utils/envs.py` for the full list of lazy-evaluated environment variables.

## Mooncake PD matched rails

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_MOONCAKE_MATCHED_RAILS** | str | "" | Use `auto` to discover ACTIVE local HCAs in the primary HCA's numbered name family, or set a comma-separated allowlist. Enables a single-HCA engine pool on P, selected by D's advertised HCA name. P registers every matched rail at startup, in parallel, before it serves (startup grows by about the slowest rail); a rail that fails stays failed and the others serve. With `auto` this includes discovered rails a given D may never use. Requires RDMA, a single primary HCA, and corresponding same-name rails across hosts. Unset preserves existing behavior. |

See [Mooncake matched rails](mooncake_matched_rails.md) for independent P/D
rank configuration, deployment requirements, and registration lifetime.

## Mooncake devices and E/P/D image embeddings

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_MOONCAKE_IB_DEVICE** | str | "" | Comma-separated HCAs every Mooncake engine of this server registers on: the KV connector's (when `kv_transfer_config` names no `ib_device`) and the E/P/D image embedding pool and reader's. Unset selects each GPU's local HCA (`rdmaN`, else `ionic_N`). |
| **ATOM_EC_LEASE_S** | float | 60 | E/P/D encoder. Seconds an image embedding entry stays readable by P before its pool space may be reused. When every entry new embeddings would overwrite is inside its lease, the pool is full and the encode is refused; ATOMesh then sends the request to P without embeddings and P encodes. |

## Mooncake PD MLA staging

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_PD_MLA_STAGING** | bool | 1 | Prefill (`kv_producer`, plain `mooncake` connector) only. When the decode side runs DCP, gather the MLA tokens each decode rank owns into a GPU staging slot laid out as its destination pages, then RDMA one descriptor per run of adjacent destination pages instead of one per 576-byte token. Destination bytes are identical. The pool holds one 8 MiB slot per send worker (`num_worker_threads`, default 16), capped at 256 MiB per producer GPU, and is held back from the KV cache budget. A prefill learns the decode's DCP size only per request, so every Mooncake producer of a plain MLA model (not DeepSeek-V4 or an MLA hybrid such as Kimi) without producer DCP reserves the pool while this is on; set 0 where no decode runs DCP. 0 restores the per-token path. |
| **ATOM_PD_FAILED_WRITE_HOLD_S** | float | 60 | Mooncake P/D. Mooncake gives up on a sync RDMA write at `MC_TRANSFER_TIMEOUT` without cancelling the work it posted, so a failed write may still land afterwards; a prefill therefore never retries one. A decode holds a failed receive's KV pages (and its staging row) this many seconds before reporting the failure; the scheduler then aborts the request and frees its pages, which no late write can reach any more. A prefill keeps a landing slot whose write failed out of use for as long. 60 s covers a write Mooncake keeps re-posting while the network is down (each of its 9 tries waits at most a 5 s connect); behind a decode whose handshake hangs it can take about 10 minutes. 0 releases at once. MoRIIO P/D holds a failed receive's blocks the same way; a MoRIIO decode in write mode refuses 0, since the hold is also what lets a push started just before its deadline finish. |
| **ATOM_PD_WRITE_EVENT_FENCE** | bool | 1 | Mooncake P/D, read on the decode (`kv_consumer`). A write request may name pages a request that just finished freed while its last (deferred-output) forward still writes them, and a staging row the previous request's state copy (`_scatter_slot`) may still be reading, so the consumer posts it only after the GPU work queued ahead of that memory. 1: `start_load_kv` records one event per receive on the runner's current stream, once all of its destination memory (pages and staging row) is assigned, and the write-request thread polls it (every 0.2 ms) before posting that receive's write requests. 0: the write-request thread runs `torch.cuda.synchronize` on the device before each batch, which waits for the device to go idle and, while waiting, holds up the runner thread's next launch for the rest of the running step, so under DP attention every DP rank waits for that rank (a periodic decode stall) and each write request is delayed by tens of ms. |
| **ATOM_PD_EARLY_HANDOFF** | bool | 1 | Mooncake P/D, read on the prefill (`kv_producer`). On by default; `0` means P never offers it, so every pair keeps the legacy relay. 1: offer early handoff in `/kv_transfer_info` (`"early_handoff": {"version": 1}`) when this P can answer early (single-node DP, the routing `CoreManager`, a Mooncake producer, and no `enable_chunked_transfer`, whose concurrent router mode takes precedence). Nothing changes until the router asks for it per request (`kv_transfer_params.early_handoff`). The ATOM router asks only when the chosen D declares in its `/kv_transfer_info` that it can receive chunked transfer (`"chunked_receive": {"accepts": true, ...}`: a Mooncake consumer, D PP=1, no DCP decode of a model with per-request state) and D's TP is a multiple of P's; any other pair (an old or non-ATOM D, a Kimi-K3 or DeepSeek-V4.1 DCP decode, D PP>1) keeps the legacy relay, so no deployment needs a per-model opt-out. Asked, P answers when the batch first commits positive prefill work, after source allocation. A Store-only allocation on a HOLD tick may register its owned source internally with P's worker, but it sends no early answer and starts neither deadline. An unallocated queued request is neither answered nor registered, so a long P queue makes D reserve no pages and starts neither P's admission deadline (`chunked_admission_timeout_s`, 300 s) nor the lookup deadline (60 s, from D's write request). Allocation before D is allowed only while `pinned pages + prompt pages + largest other registered prompt pages <= usable P pool`, with the equivalent state-slot reservation for stateful requests. Otherwise the request remains unanswered until resources drain. Registered, unallocated requests belong to the legacy router-chunked D-first protocol; keeping room for the largest one prevents early P pins from deadlocking against those D reservations. A positive-prefill answer is immediately dispatched and cannot take the preadmission rollback path. The answer is an NDJSON body: line 1 is the usual prefill answer carrying chunked-transfer metadata (this P's endpoint, a fresh `transfer_id`, the DP rank) and no first token; line 2, `{"atom_pd_prefill_done": {"ok": ..., "finish_reason": ...}}`, is written when the prefill ends. A request that ends before it was scheduled (aborted, rejected) gets an error instead of line 1. The router relays line 1 to D at once and keeps P's load guard until line 2, so its P load accounting covers the queued and running prefill, and a P failure after the early answer (line 2 `ok: false`, or the body breaking) fails the request if D has not answered yet; after D's response headers the router only releases P, and D ends the request on its own timeouts. If the router hangs up first, P aborts the prefill. Because the router asks per pair, an incompatible D needs no opt-out: it keeps the legacy relay with the default on. Measured with the earlier answer at DP dispatch (DeepSeek-V4.1-Flash, MI355X): 1P1D on one node at c256, TTFT mean 543 -> 495 ms (-8.8%) with ITL and throughput flat; an earlier revision measured about -19% TTFT on 4P8D at c256. That answer at dispatch failed under a long P queue (one P at c1024, cold-start warmup: 3,196 of 11,339 responses empty), which answering at schedule addresses. C1024 functional validation on `ba3c7f0b`: 66,075 requests admitted over 900 s all eventually completed with text, 0 empty/failed/unexpected cancellations; 32 deliberate disconnects and fresh per-owner actual-zero drain within 65.59 s. That run had 103 router "P HTTP send" errors, all retried to successful completion; the flag-0 control on the same commit had 53 from the same call site, so they are not caused by early handoff. Their cause is a keep-alive mismatch: the API server's uvicorn closes idle connections after 5 s (its default `--timeout-keep-alive`), while the router's pool keeps them 50 s (`atom/mesh/src/app_context.rs`), so a request sent on a just-closed connection fails on its first write and is retried. The flag-1 rerun on `ea33b12` with `--timeout-keep-alive 75` on P and D had 0 such errors and 0 empty responses (72,108 requests). Not an A/B or formal performance point; GPU queue residence beyond 301 s was not exercised. Relies on #4044's startup rail registration. On a build without it, a cold rail can stall a chunked source past the 60 s lookup timeout and return empty responses; set `ATOM_PD_EARLY_HANDOFF=0` there, or warm every rail first. See [validation and limits](../recipes/DeepSeek-V4.1-Flash-PD.md#early-handoff-c1024-functional-lifecycle-validation-2026-12-01). |
| **ATOMESH_ATOM_PD_EARLY_HANDOFF** | bool | 1 | Read by the atomesh router (`atom/mesh`, `placement/backend/atom.rs`), not by ATOM. Router kill switch for early handoff: `0` makes the router never ask for it, so every pair keeps the legacy relay (P answers after its prefill) whatever P offers and D declares; unset or any other value lets the router ask per request when P offers `early_handoff` version 1, D declares `chunked_receive` with `accepts`, and D TP is a multiple of P TP. Read once per router process. |

## Mooncake PD MLA landing

Set on the decode side; the prefill side follows what each write request offers and needs MLA staging enabled.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_PD_MLA_LANDING** | bool | 1 | Decode (`kv_consumer`, plain `mooncake` connector, DCP > 1, a plain MLA model) only. Allocate a GPU landing pool per rank and give prefill stages partitions of it. A stage writes a rank's MLA rows packed in rank order into a landing slot with one RDMA descriptor per slot (instead of one per run of adjacent destination pages); the decode rank scatters the slot into its paged KV cache on a side stream and returns the slot. A request completes only after its slots are scattered. Destination bytes are identical to the staged path. The pool is 256 MiB of 8 MiB slots per decode rank; it and the scatter's segment table (about 12 MiB at block size 1, less for larger blocks) are held back from the KV cache budget. Only a non-DCP MLA prefill with `ATOM_PD_MLA_STAGING=1` lands, so set 0 where none does (for example symmetric DCP P/D) to give the pool back to the KV cache. Partitions go first come, first served: a prefill stage endpoint gets `max(1, 32 // its PP size)` slots on first contact and keeps them while the decode runs, so with several prefill instances per decode rank a later one may get fewer slots, or none and keep the staged path. A stage that reports it cannot land returns its partition at its first write-done and is not offered slots again. A prefill sends a transfer needing fewer than 2 slots, or the rest of one after waiting 10 ms for a free slot, through the staged path. 0 keeps the staged writes. |

## Mooncake PD MiniMax PP-to-TP landing

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_PD_MINIMAX_LANDING** | bool | 0 | Set on both prefill and decode. MiniMax-M3 only, TP1 (PP) prefill to a TP-sharded decode without DCP. The prefill gathers each decode rank's heads of every PAGE into a staging slot, byte for byte; the decode lands the slot in a GPU pool and scatters it into its paged KV cache. Works with and without `enable_chunked_transfer`. The prefill holds one 8 MiB staging slot per send worker, capped at 256 MiB per GPU; each decode GPU holds a 256 MiB landing pool and a 96 KiB scatter table; both come out of the KV cache budget. A transfer needing fewer than 2 landing slots, or the rest of one after waiting 10 ms for a free slot, is written from the staging slot straight to the decode's pages. Other models, DCP, and state-slot layouts are unaffected. |
| **ATOM_PD_SEND_PROCESS** | bool | 0 | Prefill only: a MiniMax-M3 TP1 (PP) Mooncake `kv_producer` with `ATOM_PD_MINIMAX_LANDING`, without `enable_chunked_transfer`, `ATOM_PD_EARLY_HANDOFF` (on by default, so set `ATOM_PD_EARLY_HANDOFF=0` with this flag) or matched rails; any other producer refuses to start. Each stage spawns one process, `pd-send-ppK` (`atom/kv_transfer/disaggregation/mooncake/send_process.py`, logs prefixed `[pd-send ppK]`), that runs the stage's whole send path: the write listener on the stage's port, the send workers, landing credits, gathers, RDMA writes, READY and write-done. It has its own interpreter, HIP runtime, Mooncake engine and staging slots and reads the stage's KV through one HIP IPC mapping of the paged pool; only its staging is registered with a NIC, so it sends staged pages only. The stage reports each forward's finished requests once that forward completed, and stage 0 learns which transfers every decode rank released. A transfer whose KV was never reported fails after at most 60 s. A dead send process stops the server. 1 GiB per prefill GPU comes out of the KV budget for it: the process measured 298-386 MiB of VRAM while serving on MI355X, and every GPU validation ran with this 1 GiB. Decodes and the wire protocol are unchanged. |

MLA and MiniMax share the staging pool lifecycle, landing receiver and failure
handling described above; the peer topology selects ownership and the region
layout selects bytes.

## P/D concurrent dispatch (late KV)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_PD_LATE_KV** | bool | 0 | P/D, set on the decode (`kv_consumer`). Serves `POST /v1/pd/late_kv/chat/completions`, the decode leg of atomesh's concurrent dispatch (`--atom-pd-concurrent` on the router, ATOM backend, legacy relay mode, `/v1/chat/completions` only). The router opens this request together with the prefill leg and streams a two-line body: the chat request, then `{"kv_transfer_params": {...}}` once P has answered. D parses and validates the request while P works, so the request-body ingest leaves the P→D critical path; when the client sent `prompt_token_ids` and the request is text-only, the router also stops asking P to echo them (a request with media keeps P's echo). Nothing is enqueued before the second line, so a failed prefill (the router aborts the leg, or the body ends early) leaves no state on D. The request line must not carry `kv_transfer_params`. On this route D's `atom:time_to_first_token_seconds` and its `atom.request` span start when line 1 arrives, so they include the wait for P: D's TTFT rises when the flag is turned on, so compare the client's (or router's) TTFT instead. 0 = the route answers 404 and the router falls back to its serial relay. |

## MoRIIO PD

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| **ATOM_MORIIO_MODE** | str | "" | Decode (`kv_consumer`) only; a prefill serves both modes. `read` pulls the KV with RDMA reads; `write` sends the prefill the decode's block ids and has it push the KV with RDMA writes. Unset uses `moriio_mode` from `--kv-transfer-config`, else `read`. |
| **ATOM_MORIIO_HANDSHAKE_TIMEOUT_S** | float | 300 | How long a request waits for the handshake with its peer (the prefill, in read mode; the decode, for a prefill in write mode) before it fails. A single handshake gives up after at most 30 s without a reply, so a peer that is gone cannot hold up the others, which share one thread. |
| **ATOM_MORIIO_WRITE_TIMEOUT_S** | float | 600 | Write mode. A prefill starts no push this many seconds after the decode asked for it and reports it failed instead. A decode that never hears back fails the request `ATOM_PD_FAILED_WRITE_HOLD_S` after that deadline and holds its blocks until then, so a push started just in time can finish. The deadline is wall-clock, so prefill and decode clocks must agree to well within that hold. |
| **ATOM_MORIIO_VERIFY** | bool | 0 | Debugging. Digest each layer's destination blocks before and after every receive and log, per request, the layers the transfer left unchanged. Costs a device sync per request and about 100 MiB of scratch on the worker loop, whatever the prompt length (4 MiB slices widened to int64, and their weights, which stay cached), so it is not meant for runs under load. |

A failed receive, in either mode, holds its blocks `ATOM_PD_FAILED_WRITE_HOLD_S` before the failure is reported: MoRI marks a batch failed on its first failed work request while the rest of it may still be in flight.
