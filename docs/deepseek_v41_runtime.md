# DeepSeek-V4.1 native paged runtime

Native ATOM text execution runs through ModelRunner and Scheduler with chunked
prefill, ragged batches, continuous decode and complete request-state recovery.
The existing V4 BF16 sparse attention and inverse RoPE kernels are unchanged.
Arithmetic is validated against the published model and generation quality
through end-to-end `lm_eval` evaluation.

## Ownership and execution boundaries

- `models/deepseek_v41/model.py` and `attention.py` own model arithmetic.
  `runtime.py` adapts its input/output contract to ModelRunner. Q/KV and output
  projections run over the flat token batch, and compression and index selection
  take every boundary in that batch in one call rather than looping per request.
- `model_ops/attentions/deepseek_v41/` owns metadata, addresses, PAGE/STATE views
  and checkpoint copies. Geometry is declared separately in
  `pool_layout/v41_pool_geometry.py` without model or scheduler imports.
- `model_loader/deepseek_v41.py` owns native checkpoint loading and mapped-table
  lifetime. Native post-load processing runs exactly once, preserving W4A8/QAT.
- `model_ops/engram/` prepares Engram rows after final GPU token IDs and restored
  state are available. There is no separate committed history map. Its host half
  (`mapping`, `tables`, `host`) imports without Triton; `device/` does not.
- `runtime.py` compiles the forward as one graph (`_Backbone`), or as two
  around the last KV-source layer (`_EarlyLayers`, `_LateLayers`) under decoder
  SWA bounded replay; `bounded_replay.py` lays out the rows each layer from 20
  on runs (below).
- Scheduler consumes the existing generic `StateTransfer.copy` capability, or `StateTransfer.replay` under `--encoder-swa-bounded-replay` (the default).
  Bounded replay adds where a prefill forward starts (`BlockManager.replay_start`,
  below); cancellation of requests with no sampled output is fixed too,
  including a middle prefill chunk and the first deferred step.

Only Full owners 2, 8, 14 and 20 allocate global main/index storage. Reuse and
Reindex layers read those owner regions. Every request has all 40 SWA rings,
three ratio-2 FP32 compressor tails, the latest three compressed Engram IDs and
a committed position in its STATE entry. Prefill retains the old rings until
all queries have consumed their causal prefixes, including chunks wider than
the ring. Index reads gather a tile or candidate positions, never a full copy
of the historical main KV.

Allocation and checkpoints use the same `V41PoolGeometry` declarations.
Positions and Engram history advance after the model forward; checkpoints
carry the SWA rings and the cursor (position and Engram history), but not the
FP32 compressor tails: CSA2 pools without overlap and a checkpoint sits on a
PAGE boundary, a multiple of every ratio, so the first group a resumer reads is
one its own forward writes (as DeepSeek-V4 leaves out its HCA tails). Images
are versioned by geometry, including the index plane format. See
[cache format and graph execution](deepseek_v41_performance.md#cache-format-and-attention-boundary)
for the storage formats.

An exact prefix hit restores the entire state before preparing Engram inputs.
Without a matching image, the generic scheduler replays from a recoverable
boundary. Checkpoint relocation/fork and restored tentative suffixes cannot
retain stale window rows or Engram history; a restore leaves the slot's own
compressor tails, which the resumed forward overwrites before reading.

## Scheduler acceptance

`tests/attentions/deepseek_v41/validate_runtime.py` drives the real TP4 engine
through chunked and reordered batches, prefix forks, replay from a missing
image, preemption and cancellation, and asserts each finishes with the tokens
an uninterrupted scheduled run produced. It carries no separate oracle.

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 \
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
torchrun --standalone --nproc_per_node=4 \
  -m tests.attentions.deepseek_v41.validate_runtime \
  --model /mnt/DeepSeek-V4.1-Flash --output /tmp/v41-runtime.json
```

## Current execution scope

The architecture is `DeepseekV41ForCausalLM` and the cache block size must be
even. Routed experts take either arrangement: `enable_expert_parallel=True`
gives each rank whole experts, and leaving it off shards every expert's
intermediate dimension across TP instead, which is the path `FusedMoE` takes on
its own. Both arrangements are supported at TP4; whole-expert EP is the primary
deployment configuration. Validate quality and throughput for the selected
arrangement and workload.

The index plane is `index_cache_dtype="fp8"` (default) or `"fp4"`, and the
runtime refuses any other before loading weights. FP4 is the official
arithmetic (E2M1, one E8M0 per 32 dims), values and scales in two planes
(`index_plane.py`). On gfx950, `ATOM_V4_UNIFIED_MQA=opus` selects AITER's
unified OPUS scorer and 64-row physical cache groups; logical pages and
candidate blocks remain 8 rows. `flydsl` selects the original page-8 layout.
OPUS requires complete 64-row groups within each PAGE (block size a multiple
of 128 with ratio-2 owners), index dimension 128, and at most 4 GiB per owner's
values plane. Lower `gpu_memory_utilization` if the cache would exceed that
bound. gfx1250 continues to use OPUS's natural layout. Select the backend
before allocating caches or capturing graphs; existing cache bytes cannot be
reinterpreted in another layout.

The fused writer norms, rotates, quantizes and stores each key directly in the
selected layout. V4.1 Mono reads either gfx950 cache layout with its own
16x16x128 scorer; the OPUS backend does not replace Mono's scoring arithmetic.

The main pool is independent of it and takes
`kv_cache_dtype="fp8"` (the deployed configuration), `"bf16"` or `"fp4"`.
Under FP8, main and SWA rows are MXFP8 (E4M3, one E8M0 per 32 dims).
Eligible native and vLLM plugin layers use
AITER's `fused_norm_rope_attn_rope_cast` by default: Q RoPE/quantization and
the inverse-RoPE/output quantization are part of attention. ATOM requires
MXFP8 Q latents, eight-head output groups and a quantized `wo_a`; AITER's
public `is_fused_norm_rope_attn_rope_cast_supported` query owns kernel
eligibility. Its result is cached per layer for the device and RoPE metadata,
while cache layout is checked each forward. Other FP8 layers use
`mla_sparse_prefill_v41` with separate preparation and output quantization,
or, where AITER's MXFP8 sparse attention does not serve the device (gfx942
today), a BF16 query over the MXFP8 planes
(`sparse_attn_v41_paged_2src_bf16`). The SGLang bridge still refuses FP8 KV
there.
Under FP4, main rows use their own format and SWA uses FP8; supported
configurations use A8W4 as described in the
[performance guide](deepseek_v41_performance.md#cache-format-and-attention-boundary).
The BF16 pool and FP4 adapter retain V4's BF16 attention and inverse RoPE;
no V4 file is modified to serve V4.1.

Each plane format has one scorer, for every shape. It reads the plane in place and
gives each query row its own bound and its own tile list, so a prefill token, a
decode token and a drafted token are one shape to it and a ragged batch is not
a case. The scorer consumes the existing paged index plane during prefill,
decode and speculative verification.

Because a block id names 16 index rows and a ratio-2 owner halves the PAGE
before that count is taken, the PAGE token count has a floor of 32; production
uses 128, coarse enough to keep the block table small and no coarser than the
window, since a PAGE is also the prefix cache's hash block (the granularity of
prefix reuse and of what encoder bounded replay recomputes below a hit).

The index query is left on the grid its reader rounds it to: the paged scorer
quantizes the query itself. The published model instead FP4-rounds query and
key alike whatever it holds (`inference/model.py`, `fp4_act_quant` on both
sides of the index score).

With `enforce_eager=False`, compilation level 0 supports both graph modes
below. Level 3 requires `CUDAGraphMode.FULL`.

- `cudagraph_mode=CUDAGraphMode.FULL` captures the whole decode forward, one
  graph per `(batch size, query bucket)`, and a decode step is one replay of
  it. The scorer reads its bounds off the device, so there is nothing here for
  a capture to freeze. The native runner separately records eligible
  prefill token graphs and bounded decoder request graphs. A stage without
  a matching recording runs eagerly.
- `cudagraph_mode=CUDAGraphMode.TR_HYBRID` records the forward as token
  graphs, attention running eagerly between their segments.

A native prefill fuses the SWA window producer, with TP or DP attention and
decoder bounded replay on or off, when it uses FP8 KV or A8W4 (FP4 KV)
attention, TBO is off, no plugin serves it, it is not a disaggregated decode
instance, and the GPU is gfx950 or gfx1250, where the fused kernels were
measured. The RoPE/quantization kernels
snapshot the SWA history into the step's staging source and commit the new ring
rows themselves, so attention reads staging and no window write follows it.
Under bounded replay the encoder layers and the forward's own rows are fused;
the decoder tail, which records in a request graph, keeps the separate snapshot
and the commit behind attention, as does every other configuration.

Under either mode a decode forward runs the width the step declares --
`running_bs` requests and `running_tokens` rows -- rather than the scheduled
batch, because a replay runs the width it was captured at whatever the batch
turns out to be. The padding carries V4's own sentinels: a padding token's
batch id is `-1` and a padding request is zero-length in `cu_seqlens_q`, and
every scatter bails on one or the other, so those rows read and write nothing.

The FFN and its collective reductions are captured with the rest: the routed experts
are V4's `FusedMoE`, which is capturable at every shape, so there is no expert
backend to select and no capture exclusion.

See [cache format and graph execution](deepseek_v41_performance.md) for cache
formats, graph ownership and memory limits. Native five-token DSpark admits
TP sizes that satisfy model dimension divisibility, with FP8 or BF16 caches
and optional target graphs; its draft
windows, accepted-prefix state, calibration profile, supported scope and **quality
limitations** are in [the DSpark guide](deepseek_v41_dspark.md). Packed
speculative caches and multimodal speculation are rejected, as are
PP/CP, DP without DP attention, decode TBO, KV transfer other than `lmcache_mp`,
`mooncake_store` or `umbp_pool` (both with encoder SWA bounded replay),
`mooncake` or standalone `moriio` with `moriio_backend: fabric` (both with an
explicit `kv_role`, and consumer `moriio_mode: write` on MoRIIO), or `multi`
combining `mooncake` with `lmcache_mp` or `mooncake_store`,
and RapidServe — all before loading. EPLB is supported with expert parallelism:
under decoder bounded replay it places only layers before `decoder_start`
(0..19 on V4.1-Flash), whose prefills run every row. Later layers keep the
ordinary EP expert layout, without redundant slots, remapping, load recording
or migration. Without decoder bounded replay, EPLB places all target MoE
layers. With `ATOM_EPLB_DECODE_STATS=1` (EPLB on decode load) and
`ATOM_EPLB_DECODER_LAYERS=1` it places every target MoE layer under decoder
bounded replay too: on decode load every row runs every layer.
V4.1 mono decode serves EPLB without redundant experts: the placement
is then a permutation of the experts over the ranks' slots, which the mono
router takes on as its gate rows in slot order (`mono/eplb_gate.py`, reordered
on each layer's commit). With redundant experts it refuses EPLB. With
`ATOM_EPLB_DECODE_STATS=1` it refuses EPLB at any number of redundant experts,
since the mono MoE routes in its kernel and records no expert load: mono
decode is off, and with `ATOM_DSV41_MONO_HI=1` the server fails to start. Plugin
execution is no longer among them: V4.1
runs on the vLLM plugin backend, described in
[the plugin backend guide](vllm_plugin_backend_guide.md). `lmcache_mp` offloads PAGE units. With
encoder SWA bounded replay (the default) it moves PAGE alone, and a tier load
resumes like an HBM hit: the forward replays the hash block below it
(`BlockManager.tier_resume_replays`). With `--no-encoder-swa-bounded-replay` it
restores STATE through the same PAGE-backed checkpoint images the local prefix
cache uses (`get_kv_transfer_tensors` publishes each plane of a unit, in
`StateCopies` order).

That admission is native-only. On the plugin backend `lmcache_mp` is refused:
vLLM resolves the connector through its own registry, so what runs there is
vLLM's `LMCacheMPConnector` rather than the ATOM transport that publishes those
checkpoint images, and a hit would restore PAGEs whose STATE nobody wrote. The
plugin's one connector is `AtomLMCacheOffloadConnector`, which needs V4.1's
state checkpoints on and stores each boundary's checkpoint in the same object
as the PAGE KV ending there; see
[the LMCache recipe](../recipes/atom_vllm/DeepSeek-V4.1-Flash-LMCache-Byte-Offload.md).
DP attention supports text requests and prefill TBO.
Compilation level 3 is admitted with FULL graphs or eager execution; the
[AgentX recipe](../recipes/DeepSeek-V4.1-Flash-Agentic.md) records TP2/TP4
no-EP GPU benchmark results with fixed acceptance length 3.51.

The [chat and tool protocol](deepseek_v41_protocol.md) and
[vision and multimodal chunking](deepseek_v41_vision.md) are enabled
independently of speculation.

## Engram lookup

Engram hashes a step's row ids on the device and reads their rows from this
rank's page-locked shard of the hash tables over UVA; the tables stay in host
memory (`ATOM_ENGRAM_UVA=0` gathers the rows on the host instead). A decode
step, and a step in a graph window kept on one stream, looks its rows up in
the snapshot's own launch: the launch that freezes the lookbacks also hashes
this rank's heads and reads their rows (`engram_snapshot`'s `gather`), and
staging publishes them on the compute stream (`EngramStaging.start`). A forked
lookup (a prefill overlapping the early layers, and the vLLM plugin's every
step) hashes the row ids in the snapshot and reads them with the UVA gather on
the side stream. A step the decode round serves only advances the cursor.

## Verify steps

A verify step is staged before the previous step's verdict is known, its
requests at tentative heads (`_prepare_step`), and moved to the verdict's
heads before the step is published (`_settle_heads`), at any batch size. A
step whose Engram rows the forward looks up settles in `take_spec_status`; any
other step settles in `prepare_model_inputs`, which reads where its requests
start. Either restages only what a request's start decides: the positions,
visible counts and the step planners' tables over them (`stage_positions`),
and the compress plans' positions and boundary rows, moved in place
(`move_compress_plans`). Nothing else the step staged depends on where its
requests start.

## Data-parallel attention

`--tensor-parallel-size 4 --enable-dp-attention` starts four attention ranks,
each with TP1 attention, embeddings and output head. Tensor-sharded routed
experts exchange activations through the existing DP gather/scatter transport.
For five-token DSpark, use the FP8 KV cache (BF16 also works) and the FP4 or
FP8 index plane:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 python -m atom.entrypoints.openai_server \
  --model /mnt/DeepSeek-V4.1-Flash \
  --tensor-parallel-size 4 --enable-dp-attention \
  --kv-cache-dtype fp8 --index-cache-dtype fp4 \
  --method dspark --num-speculative-tokens 5 \
  --level 3 --cudagraph-mode FULL \
  --max-num-seqs 64 --max-num-batched-tokens 16384 \
  --attn-prefill-chunk-size 16384
```

Idle ranks schedule no request: every row they run is padding, in the same pool
buffers that graph capture used. Padding rows carry batch ID -1 and sentinel
write plans, so captured attention kernels neither read nor write state.
Startup warmup, before pool allocation, continues to use its private scratch
cache.

Engram follows the attention TP group: under DPA each rank reads all hash
heads for its own requests. Each Flash rank registers about 183 GiB of mapped
host table storage, so startup registration takes longer than TP4.

## Prefill two-batch overlap

Add `--enable-tbo prefill` to the DPA command above. Tensor-sharded experts
use DP gather/scatter. DPA4 with MORI EP4 and the high-throughput backend was
also validated with BF16 KV, FP8 index and native DSpark5; that configuration
requires `MORI_SHMEM_HEAP_SIZE=17179869184` (16 GiB). This does not establish
coverage for every EP backend or deployment shape.
V4.1 prefill TBO requires DP attention with more than one effective DP rank.
V4.1 validation uses the TP × DP rank count, which is unchanged by
CoreManager's existing DP/TP launch normalization:
TP4 with the default DP size of 1 launches four DP-attention ranks and is accepted.
Plain TP and effective single-rank DPA are rejected. Microbatches use
the configured compilation level; decode keeps its CUDA Graph path.
The existing `ATOM_TBO_PREFILL_MIN_TOKENS` threshold applies.
A prefill splits at its token midpoint, within a request if one straddles it. Eligibility
is agreed across DP ranks; an idle or incompatible peer selects ordinary execution.

Parent preparation and TBO children both preserve the explicit prefill phase.
A one-token prefill therefore uses prefill indptrs and bounded tile tables even
when DSpark is enabled; tentative verification retains decode semantics.

Each microbatch preserves absolute token positions, request state slots and
page tables, with separate compression plans, attention indptrs and cross-layer
selection state. Ragged prefill uses the existing TBO DP padding contract:
attention sees each microbatch's local rows, while MoE pads to the per-microbatch
DP maximum before gathering and trims the padding after reduce-scatter.
The shared worker scheduling, DP context and collective selection are unchanged.

Engram snapshots the parent's n-gram history before its cursor advances.
After metadata construction, the parent starts one side-stream lookup around
both microbatches. Each consumes its token slice and waits at its Engram layer;
the parent joins the lookup after both workers finish, including model errors.
Already-staged rows are sliced identically when Engram overlap is disabled.

V4.1 uses communication stream priority -1 as a fixed backend policy;
other backends keep the default priority 0.
MoE keeps the existing compute-to-communication yield and event order.
The V4.1-local `v41_record_tbo_expert_output` runtime marker protects the routed
output after dispatch and before downstream shared-expert combine or mHC.
It remains an opaque custom op in compiled execution. Shared `FusedMoE` has no
new `record_stream` calls in this change. MORI owns persistent per-ubatch
transport buffers whose reuse is governed by its existing stream dependencies.
The existing
`create_comm_fused_moe_backend` factory rejects TBO and DP > 1, so TBO cannot
enter the communication-fused backend. If comm-fused TBO support is added, its
internal allocations and consumer boundaries must be audited separately.
The shared `moe_forward` custom-op boundary does not replace the V4.1 marker
or protect unsupported communication-fused backend internals.
Microbatches use the normal `(input_ids, positions)` model call and honor the
configured compilation level. DPA remains text-only: image requests are
rejected during request preprocessing, before sequences reach any DP worker,
including when DSpark is disabled. TP vision runs without TBO.

Parent and child metadata use one assembler and the same buffer capacity
checks. Compression-plan names come from the
plan publisher. TBO rejects compacted scheduler rows before applying a request
slice, so scheduler indices cannot silently address another request.

Each microbatch has one set of `ub{i}_` pinned/device step buffers in the
runner's `forward_vars`, plus builder-owned attention indptrs. Packed FP4
score plans use independent child buffers too. The runner's forward-buffer
event and H2D publication ownership gate reuse; the child buffers keep fixed
addresses and there is no separate `PrefillStoragePool` or alternating slot.

These buffers are persistent execution memory, allocated in builder
initialization before warmup and KV sizing. `ModelRunner.get_num_blocks()`
subtracts peak/current PyTorch allocated bytes from the GPU budget, which
already includes the device buffers and indptrs; pinned CPU memory is host
memory. There is no second TBO-specific reservation.

DeepSeek-V4.1 refuses a rollout sleep that would free KV memory. Dropping
the PAGE/STATE views with `release_kv_pools()` leaves the arena and the
runner's execution buffers allocated. For KV-only sleep with CUDA graphs,
set `Config.sleep_keeps_memory_resident=True` and keep `enforce_eager=False`.
The pools stay allocated at the same addresses across sleep and wake, so
this mode returns no KV memory to a colocated trainer.

When the private Engram TP collective is unavailable, the TBO parent
materializes one fallback gather per layer before launching workers; child
views only wait for and slice these rows. Ordinary TP keeps lazy per-layer
consumption, so later lookups can overlap earlier layer computation. Completion
events belong to `EngramStaging` and are reused across forwards.

Eager prefill expands index tile tables only through the largest request end,
including cached prefixes. Paged scoring bounds each logits band by both its
addressing limit and `ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB` (default 2048 MiB).
Decode retains fixed-width metadata for graph replay. TBO uses the existing
single warmup and KV sizing calculation, with no additional budget policy.

Correctness and overlap must be checked together: serial execution can hide
cross-stream reuse errors, while overlapping kernels alone do not demonstrate
an end-to-end throughput improvement. The GPU regressions exercise fallback
dispatch and a synthetic `complete=True` return under delayed consumption and
partner allocation pressure. The latter checks downstream output lifetime and
completion-flag preservation, not real comm-fused backend internals. The CPU
comm-fused integration tests verify that its factory rejects TBO and DP > 1.

## Native mixed prefill and decode

Use `--enable-mixed-prefill-decode` for text requests with speculative decoding
and TBO disabled. The server rejects image input in this mode, including
when DP attention is off. With FP8 KV, native mixed scheduling requires
AITER's native MXFP8 sparse attention for the local query shape. If the
device uses the BF16-query fallback over MXFP8 planes, use BF16 KV or leave
mixed scheduling off.

The chunked scheduler can append
ordinary one-token decode requests after the prefill requests in a step. CSA2
runs one ragged extend across these requests. Each request keeps its own
positions, PAGE table, STATE slot, compression boundaries and Engram history.
The LM head reads the final scheduled row of each request. Encoder and decoder
SWA bounded replay can both use their defaults. With decoder replay enabled,
layer 20 still compresses the entire extend. Each finishing prefill contributes
its last window to the decoder and each decode contributes its current row,
which reads the preceding keys from its committed decoder ring. Prefills that
continue in a later step contribute no decoder rows. Layer 39 returns one
output per finishing prefill or decode at its original row in the extend.

For a text mixed step, the model reuses the smallest recorded prefill token
bucket that fits the largest token count across the DP-attention group. A
decode-only or idle rank joins the same bucket. Attention and Engram use
the live request layout between graph segments. Padding rows produce no
samples or cache updates.

With bounded replay and an FP4 index, the decoder also reuses its recorded
request bucket. When a DP group contains both a prefill and a decode-only rank,
the decode-only rank gathers one row per request into the decoder tail. All
ranks use the recorded tail width for layers 20–38 and the recorded request
count for layer 39. A group containing a decode-only peer needs a common token
bucket and a decoder recording for that request count. All ranks replay the
same recorded collectives. A rank with no tail publishes zero live rows.
When every rank runs a prefill or mixed extend, it can replay a matching
decoder request graph even if the encoder has no matching token bucket.
With an FP8 index the decoder runs its bounded stages directly because its
score tile tables depend on the live context.

By default each decoder request graph reserves a window per request. With
128 rows per window and a 2,048-token limit, 16 requests fill the buffer.
For native mixed scheduling with bounded decoder replay, FP8 KV and a
gfx950 OPUS FP4 index layout (`ATOM_V4_UNIFIED_MQA=opus`),
`ATOM_MIXED_DECODER_GRAPH_SIZES=64x64,64x192` additionally records two
graphs for 64 request slots with a total of 64 and 192 rows respectively.
This leaves the token limit and pure decode FULL capture unchanged.

A mixed rank contributes the last window of each finishing prompt and one
row per decode. A decode-only peer contributes its scheduled rows. A pure
prefill peer finishing a prompt contributes its unpadded input length as a
safe upper bound. An idle peer or a prefill with no final output contributes
zero. Each rank uses the same DP exchange to pick the smallest recorded width
that covers the maximum. For example, 100 live rows select `64x192` when the
group request bucket is 64. More than 192 rows fall back to the existing
path. Groups with no locally mixed rank use no extra recordings.

Keep request counts with a full-window recording out of the mixed list.
The server rejects overlaps at startup. Extra recordings use GPU memory
even when a workload never selects them, so this option defaults to empty.
Choose the shape list from observed tail sizes and available memory.
Extra recordings need at least two request slots (a prefill and a decode)
and at most 576 rows. Wider mixed tails fall back because their numerical
agreement is still under investigation. This limit leaves full-window
recordings unchanged.

An image prefill or multiple score-workspace bands on any rank make the
entire group run eagerly. Startup measures
workspace with a private pool, then primes the allocator on serving KV before
graph capture. Both passes seed the committed cursor for each synthetic prefix.
Priming restores the PAGE and STATE rows it used before admitting requests.
To compare greedy generations against serial execution on four Instinct GPUs, run
`torchrun --nproc_per_node=4 -m tests.attentions.deepseek_v41.validate_runtime --model /path/to/model --mixed --graph --output mixed.json`.

## Decoder SWA bounded replay

Decoder SWA bounded replay is on by default; `--no-decoder-swa-bounded-replay`
turns it off. It follows the V4.1 report's SWA Bounded Replay (section 3.2.2).
V4.1 is a causal encoder (layers 0..19) and a decoder (layers 20..39) whose
global KV layer 20 projects from the encoder's output; past that, the decoder
layers own only their sliding-window rings, so a prefill computes only what
anything after it reads (`models/deepseek_v41/bounded_replay.py`). With `W`
the window (128), the forward that finishes a prompt runs, per request:

- every row: the encoder, and layer 20's compressed KV and index keys;
- its last `W` rows, the tail: layers 20..38, and layer 39's KV;
- its last row: layer 39's query, attention and FFN, the row the LM head reads.

Every decoder layer's window starts at the tail (`swa_replay_start`): a tail
row at position `i` reads `[max(s, i - W + 1), i]`, `s` the tail's first
position. A forward that does not finish its prompt
(`ScheduledBatch.is_final_chunk`) runs nothing past the encoder but layer 20's
compression: no kernel of the decoder's attention or FFN -- except under DP
attention, where, while another rank runs the decoder, it runs the decoder on
its tail of padding so every MoE collective has all ranks (see below). Layer 39's queries
are fewer than its KV rows (`QueryRows`): the rows are gathered in one launch
(`token_layout.gather_rows`), the index lists built over all KV rows with every
other row's batch id -1, so the queries' lists come out adjacent, and attention
runs on the queries alone. The DSpark draft's window is built from layers
37..39, so it follows the decoder: a replayed forward leaves its plan on the
step (`BatchStep.replay`), and the draft writes its context on the tail through
the tail's step, and nothing in a forward that ran no decoder.

The forward finishing a prompt has to hold its last `W` rows. One that resumes
closer to the end -- a short last chunk, or a prefix hit with a short suffix --
starts a whole hash block earlier (`BlockManager.replay_start`,
`Config.min_final_prefill_rows`), recomputing rows the cache holds without
changing them: their global KV is not written again
(`make_compress_plans(write_from=...)`), the encoder's rings keep the rows they
hold (`swa_write(cached_until=...)`), and the rows from where the forward
resumed read those rings below that point (`swa_cached_until`), as a forward
resuming there would. The slot's state stays; its cursor steps back to the
forward's start. Only what the recomputed rows feed the decoder is new. The
forward starts on the hash-block grid, however its resume was cut. Its
long-prefill cap counts from where it resumed, and one the budget cannot carry
past that point waits for a step that can: a chunk ending there would recompute
cached rows alone and hand the next pass the same back-off.

With `--no-decoder-swa-bounded-replay` the runtime model compiles its forward
as one graph (`runtime._Backbone`), as before. Otherwise layers 0..19 and
21..38 are two graphs (`_EarlyLayers`, `_LateLayers`, each with its own
compile-cache key) and layers 20 and 39 run between and after them, where a
replay cuts their rows. Decode, warmup, draft and TBO-split steps run every
layer on every row.

For pure prefill, the tail uses a request bucket. The backend lays it out
for `running_bs` requests, `W` rows each (`bounded_replay.tail_width`, within the
token buffer): the finishing requests' rows first, then zero-length padding
requests and rows no request owns, which repeat a real row
(`lay_out_tail`, `DeepseekV41MetadataBuilder._publish_decoder`). Every step of
a `running_bs` publishes at the same addresses, so the decoder -- layer 20's
attention and FFN through layer 39 -- records once per bucket as a `ReqGraph`
(`decoder_graph.DecoderGraph`, at `ATOM_DECODER_GRAPH_SIZES`) and replays
with no Python; any other `running_bs`, a step with image rows, an FP8 index
plane, or a decoder reading a selection carried off the encoder runs the same
layout eagerly. The runner records the buckets after the token graphs
(`ModelRunner._record_prefill_req_graphs`).

Under DP attention, every rank derives the decoder's MoE collective sizes
from the same packed step exchange (`sync_dp_metadata`). A pure prefill rank
uses the group's request bucket and its padded tail width. An idle rank
joining that prefill uses the same sizes. A pure decode rank keeps its own
running rows for both stages.

A shared decoder recording overrides these live widths. Each rank then
publishes its live counts inside the same padded request and tail buckets.
When that recording is unavailable, a mixed rank uses a compact tail. Its first decoder stage uses
the last `min(chunk length, W)` rows of each finishing prompt plus one row
per decode request. The final stage uses one query per finishing prompt or
decode request. An unfinished prompt contributes zero rows to both stages.
For example, with `W=128`, a two-request bucket and room for 256 rows, a
rank with one unfinished prompt and one decode runs one row in both stages.
A pure prefill peer runs 256 tail rows and two query rows. Every rank uses
these per-rank counts for the two collectives
(`bounded_replay.decoder_stages`, `run_decoder_stages`,
`ForwardContext.use_dp_stage`).

When any rank finishes a prompt or decodes, pure prefill peers with no
finishing requests still participate with padding. When no rank has output
requests, the whole group skips the decoder. The LM head reads only the
final output row of each finishing prompt and each decode request.

Accuracy: this is not a full prefill. In every decoder layer the tail's rows
see a window truncated at the tail start, so from layer 21 on even the last
token's window is made of rows computed from truncated windows, and the last
token's logits and every ring row decode reads differ from a full prefill's.
The encoder and the global path (the compressed KV and the top-k selections
the decoder reuses) are exact. DeepSeek post-trains on this truncation.

## Encoder SWA bounded replay

`--encoder-swa-bounded-replay` (on by default; `--no-encoder-swa-bounded-replay`
keeps state checkpoints instead) resumes a prefix hit without a
state checkpoint. The backend declares a `replay` state transfer
(`StateTransfer.replay()`): the engine keeps no checkpoint (so no prefill chunk
is cut for one, and no PAGE unit holds a STATE image), accepts a hit at any
hash-block boundary, and starts the hit's forward a whole hash block below it
(`BlockManager.replay_start`; 128 rows at V4.1's block size, the report's
`n_win`, which also leaves the decoder its `W` rows however short the suffix).
That forward rebuilds the sliding-window state in a fresh slot: it recomputes
the rows below the hit without writing what the prefix cache holds
(`make_compress_plans(write_from=...)` drops every compressed group ending
below the hit), its windows start at its first row (`swa_replay_start`), and
its Engram history is the compressed tokens before that row, an image position
DEAD (`Sequence.replay`, `Replay.history_ids`; `Config.replay_history_tokens`
of them). The hit stays the reported hit. `validate_runtime_config` refuses a
PAGE shorter than the window - 1, which one PAGE of rebuild would not cover.
TorchSpec hidden-state export reads every prefill row, so it needs
`--no-decoder-swa-bounded-replay` at launch.

Accuracy: the encoder's rebuilt rows see windows truncated at the replay
start, so a resumed request's logits differ from a cold prefill's the way decoder replay's
do; the cached global KV it reads is exact.
