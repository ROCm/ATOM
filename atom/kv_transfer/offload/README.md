# LMCache CPU/NVMe KV Cache Offload (ATOM standalone)

This module adds a **CPU DRAM (L2) and optional NVMe (L3) cache tier** on top of
ATOM's native HBM prefix and state caches. It exposes four standalone connector
paths:

- `lmcache_offload` embeds an LMCache engine in each ATOM worker;
- `lmcache_mp` connects ATOM workers to an external LMCache multiprocess server;
- `mooncake_store` puts and gets KV chunks straight to and from a Mooncake Store,
  with no LMCache anywhere ([its own section](#mooncake-store-offload-without-lmcache-mooncake_store));
- `umbp_pool` with `share_ratio` 0 does the same against a Mori UMBP standalone
  server ([its own section](#mori-umbp-offload-umbp_pool-with-share_ratio-0)).
  The two KV-store
  backends share the store-agnostic `kv_store/` layer.

The in-process path keeps dense MHA/MLA data as opaque KV blocks. Stateful
DeepSeek V4 (DSV4) uses a stricter pair:

- **PAGE** — page-major compressed KV from `KVTransferTensors.block_regions`,
  persisted incrementally through standard `LMCacheEngine.store/retrieve`.
- **SLOT** — one complete request-state slot from `swa_block_regions` (legacy
  field name), persisted as a fixed AOS1 sidecar.

A DSV4 boundary is reusable only when both PAGE and SLOT restore successfully.
Missing, incompatible, or corrupt sidecar data fails closed to recomputation.

For the in-process path, the public configuration remains
`kv_connector: "lmcache_offload"`. The thin top-level shell resolves one of four
layouts: `m3` for MiniMax-M3 PAGE regions
(including its NSA index cache), `kimi_k3` when the text config has
`model_type == "kimi_linear"` (dense paged MLA KV plus a KDA per-request state
tier), `qwen` for GDN hybrids (`qwen3_next`, `qwen3_5_*`, `qwen4_exp`; a
subclass of the K3 tier over a PAGE image in the MHA pool, or in the QSA arena
for Qwen3.8, whose image also carries the PLE windows), `hybrid` when
`hf_config.compress_ratios` is
present (DSV4 PAGE+SLOT), and `dense` otherwise.
`kv_transfer_config.offload_layout` can override compatible choices without
giving scheduler and worker different connector names. MiniMax-M3 cannot be
overridden away from `m3`, because the other codecs do not preserve its NSA
index cache. A model with per-request state (GDN `qwen`, K3 `kimi_k3`,
DeepSeek-V4.1 `dsv41`) accepts only its own layout as an override: any other
one, `qwen` and `kimi_k3` for each other included, has no tier for its state
and would restore KV over a stale slot. DeepSeek-V4.1 resolves to `dsv41` (its
PAGE+STATE pool, offloaded over `lmcache_mp` only), and no other model may
name `dsv41`.

It is the **ATOM-native, in-engine** offload path: the connector plugs straight
into ATOM's scheduler/worker via the shared
[`KVConnectorFactory`](../disaggregation/factory.py), with no vLLM in the loop.
For the **vLLM-plugin** offload path (LMCache driven through vLLM's own connector
API), and for the LMCache-from-source ROCm build steps both paths need, see
[`recipes/atom_vllm/LMCache-KV-Cache-Offload.md`](../../../recipes/atom_vllm/LMCache-KV-Cache-Offload.md).

New to this module? Read top to bottom: the early sections give the big picture;
the byte-level deep dives ([Key Modules](#key-modules-in-depth),
[Relationship to LMCache](#relationship-to-lmcache-reuse-vs-override)) come later.
Unfamiliar terms are in the [Glossary](#glossary).

## In-process `lmcache_offload` Design at a Glance

Four rules carry the module:

1. **LMCache owns token chunking and storage; ATOM owns GPU byte layout.**
   PAGE traffic uses `LMCacheEngine.store()` / `retrieve()`, preserving
   LMCache's `LMCACHE_CHUNK_SIZE` cadence, token-derived keys, lookup pins,
   CPU/NVMe backends, and eviction. Dense MHA/MLA uses `DenseKVByteCodec`; DSV4
   selects `DSV4PageSlotCodec` and packs each physical block in page-major
   order: `block0.region0 || block0.region1 || ... || block1.region0 || ...`.

2. **Stateful DSV4 is PAGE+SLOT, never PAGE-only.** Registration rejects a
   half-described stateful layout. PAGE excludes request state. SLOT includes
   every byte in one complete reverse-indexed request slot: compressor state,
   every SWA ring, and DSpark field windows when present. One codec owns both
   byte layouts, but PAGE chunks and SLOT checkpoints remain separate storage
   objects with independent save cadences.

3. **AOS1 is a commit sidecar, not another token chunk.** Its content-derived
   key includes the chained prefix-block hash, a 16-byte layout fingerprint,
   and TP size/rank. A save writes/verifies PAGE first, then writes AOS1. The
   scheduler commits a boundary only after every TP rank reports the same
   sidecar save generation.

4. **The SLOT snapshot is ordered before the next `forward`.** Connector
   metadata is dispatched before the batch forward. `start_load_kv` copies the
   live Active SLOT into a bounded connector-owned staging row on the current
   CUDA stream, records an event, and submits the remaining work to a copy
   daemon. The following forward is ordered after that snapshot on the same
   stream, so it may safely mutate the shared PAGE/SLOT allocation. Once the
   staging row has completed D2H into its owned CPU frame, the temporary GPU row
   is released; PAGE publication and AOS1 storage do not retain it.

## Module Map

| File | Role |
|------|------|
| `__init__.py` | Registers the `lmcache_offload` backend with `KVConnectorFactory`. |
| `connector.py` | Public config-only `dense`/`hybrid`/`kimi_k3` selector and thin worker/scheduler delegation shells. |
| `_offload_common.py` | Shared LMCache engine construction, role validation, executors, and completion plumbing. |
| `_block_gpu_connector.py` | Family-neutral raw-block LMCache `GPUConnectorInterface`; DCP-aware bounded staging and two-stage copies. |
| `config.py` | Builds the per-rank `LMCacheEngineConfig` + `LMCacheMetadata` from `LMCACHE_*` env and `kv_transfer_config` extras. |
| `metadata.py` | Opaque PAGE allocation metadata plus PAGE/SLOT request descriptors and exact save-generation IDs. |
| `dense/connector.py` | Dense MHA/MLA worker and scheduler implementations. |
| `dense/kv_byte_codec.py` | `DenseKVByteCodec`: maps a token range → AITER KV blocks and packs/unpacks them as raw bytes. The layout-bridging core. |
| `dense/triton_kv_staging.py` | Dense fused chunk-major pack/unpack kernels. |
| `hybrid/dsv4/connector.py` | Production DSV4 PAGE+SLOT worker and scheduler implementations. |
| `hybrid/dsv4/policy.py` | DSV4 geometry/profile, PAGE/SLOT cadence, prefix hashes, fingerprint, committed-checkpoint policy, and bounded staging-row admission. |
| `hybrid/dsv4/codec.py` | `DSV4PageSlotCodec`, `DSV4CheckpointCodec`, and `DSV4CheckpointStore`: unified GPU layout plans plus AOS1 framing/storage. |
| `hybrid/dsv4/triton_page_slot.py` | Raw-`uint8` PAGE/SLOT gather/scatter kernels; PAGE is forward-indexed and SLOT is reverse-indexed. |
| `hybrid/kimi_k3/connector.py` | Kimi-K3 worker and scheduler: the dense paged-KV path plus one extra leg for the KDA per-request state tier. |
| `hybrid/qwen/connector.py` | Qwen GDN worker and scheduler. Subclasses the K3 tier; the pages come from the MHA pool or Qwen3.8's QSA arena. |
| `hybrid/kimi_k3/staging.py` | Single-entry bounded GPU staging buffer, D2H/H2D copy stream, and producer event for one flat state entry per transfer. |
| `hybrid/kimi_k3/state_object.py` | One state checkpoint as a single opaque object keyed by ATOM's own hash, bypassing LMCache's `ChunkedTokenDatabase` (state bytes are not token-sliceable). |
| `hybrid/kimi_k3/state_tier.py` | Worker-side store/load driver for the state tier on its own executor; reports store/finished/failed hash sets for the engine-side `StateOffloadIndex` to apply. |
| `atom_lmcache_staging.py` | Per-thread CUDA streams, staging buffer, ready/free events, env helpers. |
| `mp/connector.py` | Capability-selected public `lmcache_mp` worker/scheduler shells. |
| `mp/deployment.py` | LMCache MP configuration, topology, model namespace and server adapters. |
| `mp/worker.py`, `mp/scheduler.py` | LMCache MP connector halves. The worker registers PAGE views, plus checkpoint image groups when the backend publishes them; the vLLM plugin builds it directly. |
| `page_codec.py` | `pure_page_codec`: complete PAGE-only geometry (one tensor view per region, no SLOT state) and the `DSV4PageSlotCodec` shared by M3 and V4.1. |
| `capabilities.py` | `publishes_native_state`, `copies_paged_state`, and `replays_state`: lightweight state-transfer capability checks, independent of Torch and byte codecs. |
| `tier.py` | `OffloadTierProfile`: shared tier loadability and minimum-transfer contract consumed by the connector factory and DP routing. |
| `load_math.py` | Pure functions for how many tokens a tier moves (`loadable_hit`, `load_start`, `tier_load_tokens`) and where a prefill resumes a per-request state (`anchor_room`, `anchor_end`, `anchor_backoff`, `midstep_snap_bound`, `anchor_grid`, `anchor_floor`, `rebuild_boundary`, `replay_backoff`), used by the offload scheduler and `BlockManager` and by DP routing's `OffloadTierProfile`. |
| `mp/token_shipping.py` | Incremental token shipping: the scheduler sends each transfer only the tokens past what the workers hold; the worker shell rebuilds the prefix. |
| `mp/metadata.py` | MP-specific shipped/resolved token types and drop-only step metadata; shared metadata keeps plain token lists. |
| `mp/transfer_thread.py` | The transfer thread: submits off the forward thread under `OFFLOAD_MP_TRANSFER_THREAD`, and also polls for a worker built with `transfers_off_step`; `_ProducerFences`, the reused producer events. |
| `mp/lookup.py` | Scheduler-side MP lookups and read-lock bookkeeping. |
| `mp/transfer.py` | Transfer identity, terminal detection and the fail-stop transfer deadline. |
| `mp/page_views.py` | Shared validation of backend-published PAGE views. |
| `mp/native_state_{layout,scheduler,worker}.py` | The PAGE-backed native-state layout and `stores_state_images`, scheduler leases, and the worker's restore into an Active SLOT. Its registration and block-id validation are `mp/worker.py`'s (shared with the plugin), and `require_native_state_server` is `mp/deployment.py`'s. |
| `kv_store/client.py` | The store client protocol every KV-store backend implements (register/unregister/exists/put/get/close/stats), and `CallRefused`. |
| `kv_store/keys.py` | Layout namespace (with each backend's own prefix), the prompt's 16-byte chunk hash chain, and object key spelling. |
| `kv_store/layouts.py` | The layouts a KV store moves (dense, M3 PAGE, V4.1 replay PAGE, Kimi-K3's dense KV beside its state images) and the codec for each; a backend names the subset it moves. |
| `kv_store/pool.py` | `TransferSlotPool`: the registered save/load slots in HBM, with quarantine. |
| `kv_store/save_pipeline.py` | Opt-in save pipeline (`ATOM_STORE_SAVE_BATCH_CHUNKS`, default 0): one sender thread per worker makes a save's lookups and puts, so the save thread packs the next batch while the previous one is put. |
| `kv_store/scheduler.py`, `kv_store/worker.py` | The scheduler (digest-carrying requests, paced save retries, lookup helpers) and worker (windowed put/get through the pool, completion protocol) every KV-store backend extends. |
| `mooncake_store/config.py` | The `mooncake_store.*` settings (per-NIC Store pools included), the startup refusals (layouts other than dense, M3 PAGE, V4.1 PAGE and Kimi-K3, DCP > 1, odd chunks, worker metrics ports with prefill context parallelism or past 65535), and the worker and scheduler classes for a layout (`store_worker_class`, `store_scheduler_class`). |
| `mooncake_store/layouts.py` | Which layouts this connector moves (dense, M3 PAGE, V4.1 replay PAGE, Kimi-K3's dense KV). |
| `mooncake_store/state_tier.py` | The per-request state tier on the Store: `StoreStateCodec` (checkpoint images over pinned host lanes for TCP or HBM lanes for RDMA), `StoreImageProbe` (image keys asked in the KV lookup), and the K3 tier's scheduler and worker over the Store's connector. |
| `mooncake_store/superseded_images.py` | `SupersededImages`: which state images the engine retires from the Store because a newer one of the same conversation is in it. |
| `mooncake_store/keys.py` | The `atomkv1-` namespace prefix, Mooncake groups, and the taint marker key. |
| `mooncake_store/nic.py` | One PCI-local RDMA device per worker. |
| `mooncake_store/client.py` | Pure zero-copy `MooncakeDistributedStore` client, result codes, per-call counters. |
| `mooncake_store/pool.py` | `TransferSlotPool` named for the Mooncake Store. |
| `mooncake_store/taint.py` | The Store's taint marker, placed after a put Mooncake failed without proving its transfer over, which every client of the Store checks before it loads. |
| `umbp_store/config.py` | The settings of `umbp_pool` at `share_ratio` 0, the layouts UMBP moves (dense, M3 PAGE, V4.1 replay PAGE), the `atomumbp1-` key namespace, and the startup refusals. |
| `umbp_store/client.py` | `mori.umbp.UMBPClient` against one standalone server: bool-per-key answers, one deregister for every region, per-call counters. |
| `umbp_store/taint.py` | Which servers this process no longer loads from, after a put that raised (UMBP has no pinned object for a shared mark). |
| `umbp_store/scheduler.py`, `umbp_store/worker.py` | UMBP offload scheduler (lookups against the one server, which hold nothing) and worker (a call settles by its answer, the process-local mark, a startup probe that cannot remove its object). |
| `mooncake_store/scheduler.py`, `mooncake_store/worker.py` | `mooncake_store` scheduler (lookups across the Store pools, the taint marker, read-lease renewal) and worker (NIC selection, Mooncake groups, RDMA-aware slot settlement, the taint marker, startup probe). |

The engine-side counterpart of the state tier lives outside this directory:
`atom/model_engine/state_offload.py` holds `StateOffloadIndex`, which applies the
store/finished/failed hash sets that `hybrid/kimi_k3/state_tier.py` reports back,
so a later prefix hit knows which checkpoints the CPU tier can actually serve.

State images and paged KV share one LocalCPU pool and one LRU, and a state hit
is answered by the index rather than an LMCache lookup. So every voted hit is
also sent to the workers as a touch (`LMCacheOffloadMetadata.state_touches`):
each rank refreshes the image (`StateByteCodec.touch`) and reports on
`k3_state_touch` whether it is still there; a gone image leaves the index. An
admission that would load an image not confirmed within `tier_verified_for_s`
(sized from `LMCACHE_MAX_LOCAL_CPU_SIZE`) is held a pass, at most
`OFFLOAD_LOOKUP_DEFER_S`, for that verdict. Touches that only confirmed presence
(the image is held by another backend only, or the touch raised) are counted in
the connector statistic `state_touches_unrefreshed`.

That paragraph is the LMCache tier's. On the Mooncake Store
(`mooncake_store/state_tier.py`) a step's touches are one `exists` on a thread of
their own, which does not block the step. The read lease it grants also moves the
image back in the Store's eviction order (oldest lease first), so only a touch
that was not answered counts in `state_touches_unrefreshed`. Its verdict arrives
at a later `get_finished`, and a confirmed image is trusted for the fixed floor
`_TIER_VERIFIED_MIN_S`. The questions of `ATOM_STORE_STATE_DROP_SUPERSEDED` go the
same way, but as one `probe`, which grants no lease. Touches and questions that
wait at the same time take turns: a touch waits for one batch of questions at
most, and a question for one batch of touches. A state store or load stops at the
window its KV saves stop at, counted from the scheduler's stamp
(`state_dispatched_at`): past it the engine may have handed the store's units, or
an aborted request's load slot, to another request. A joint park waits the
Store's `save_abandon_timeout_s`, past every load's deadline.

## LMCache Multiprocess (`lmcache_mp`)

The `lmcache_mp` connector selects one of two paths from capabilities published
by the attention backend:

- ordinary backends publish PAGE views and use PAGE-only transfer;
- stateful backends additionally publish a `PagedStateCheckpointSpec` and an
  `execute_paged_state_copies` callback, enabling a combined PAGE/native-STATE
  transfer.

Selection does not inspect model names or layout-ID prefixes. A new backend can
reuse the native path by implementing these shared contracts.

The vLLM plugin does not go through this shell. For DeepSeek-V4.1 it builds
`LMCacheMPConnector` (`mp/worker.py`) directly with `transfers_off_step=True`:
the backend publishes PAGE views plus checkpoint image groups
(`recurrent_page_groups`), a load restores the image from the PAGE units it
fills, the transfer thread submits and polls, and vLLM's preemption fence
(`fence`) waits on that thread's rounds. The native path
leases existing READY checkpoint PAGE units; it does not snapshot the request's
live Active SLOT again. Every running request therefore keeps its normal fixed
SLOT.

The PAGE-only path covers both sparse MLA and MHA/GQA layouts. GLM-5.2's MLA KV
and index cache are byte-identical across TP, so automatic rank collapse stores
one copy while every rank retrieves it. MiniMax-M3 publishes its GQA KV, scale,
and NSA index-cache planes as zero-copy PAGE views and deliberately stores one
shard per TP rank. Both use chunk-completion events to release source PAGE
blocks before the remote store becomes terminal.

GLM-5.3 and K3.1 Pro also support the OPUS FP4 indexer cache
(`--index-cache-layout mfma`, `--index-cache-dtype fp4`, `--block-size 64`) with
standalone `lmcache_mp`, including Mono decode (`ATOM_MONO_ENABLE=1`). Packed
keys and e8m0 scales retain the OPUS MFMA layout and are transferred as separate
opaque planes. Their namespace is distinct from legacy FP4. K3 additionally
transfers its native KDA checkpoint, without TP rank collapse. PCP=PP=1 is
required; plugins, P/D, `multi`, and `lmcache_offload` remain unsupported for
OPUS DSA FP4. Model checkpoint weight quantization is unchanged.

For GLM DSA and K3, MP also admits TP8+DCP8 with DP=1, no DP attention and no
separate draft KV pool. Each rank stores its own local PAGE bytes; TP rank
collapse is disabled. MP token ranges remain global, so one local PAGE covers
`block_size * 8` tokens. Set **both** the server's `--chunk-size` and ATOM's
`LMCACHE_CHUNK_SIZE` to a multiple of that logical block size: for page64, use
512 (or a multiple), not 256. DCP interleave must divide the physical block size.
K3's checkpoint boundaries must also align to the chunk size. DCP size and
interleave are part of the cache namespace; this does not convert caches
between DCP1 and DCP8. Other DCP topologies remain unsupported.

### Running the MP server

The matching LMCache build must support the global `--null-block-id` setting
and sparse null handling. Run the MP server on the same host, with GPU IPC
access to the ATOM worker allocations:

```bash
lmcache server --host 127.0.0.1 --port 5555 \
  --chunk-size 256 \
  --null-block-id -1 --separate-object-groups \
  --supported-transfer-mode lmcache_driven --l1-size-gb 64 \
  --eviction-policy LRU
```

For a large L1 and a high-concurrency DP-attention deployment, add:

- `--l1-use-lazy` once L1 is near a terabyte or more. Pinning the whole pool
  up front made `register_kv_cache` fail with `hipErrorInvalidDevicePointer`
  at 1.2 TB on MI355X; the lazy allocator registers at once and grows the
  pool in the background.
- `--l1-read-ttl-seconds` above the longest admission wait (for example 900).
  A lookup's read locks expire after this TTL; under a long queue its chunks
  can be evicted before the retrieve, which then fails into a full recompute.
  Set `lmcache.mp.read_ttl_seconds` in `kv_connector_extra_config` to the same
  value: with `OFFLOAD_MP_LOOKUP_THREAD`, ATOM releases and re-asks an answer
  left unconsumed for 0.4 x that TTL, before its locks can expire.
- `--eviction-trigger-watermark 0.98`; the default 0.8 evicts a fifth of a
  pool that is far from full.
- Leave `--max-gpu-workers` at its default. Per-thread lazy initialisation
  with many GPU workers stalled the server past the client heartbeat.

For example, add the following settings to a DSv4 launch that publishes the
native-state contract:

```bash
export LMCACHE_CHUNK_SIZE=256
export OFFLOAD_MAX_PENDING_SAVES=2
export OFFLOAD_MIN_LOAD_TOKENS=8192
export OFFLOAD_MIN_SAVE_TOKENS=8192

python -m atom.entrypoints.openai_server \
  --model deepseek-ai/DeepSeek-V4-Pro --kv_cache_dtype fp8 -tp 8 \
  --enable_prefix_caching --state-checkpoint-interval-tokens 8192 \
  --kv-transfer-config '{
    "kv_connector": "lmcache_mp",
    "kv_role": "offload",
    "kv_connector_extra_config": {
      "lmcache.mp.host": "tcp://127.0.0.1",
      "lmcache.mp.port": 5555,
      "lmcache.mp.tp_rank_collapse": true,
      "lmcache.mp.client_chunk_hashes": true
    }
  }'
```

Set `"lmcache.mp.client_chunk_hashes": true` (default `false`) to hash each
prompt once on the scheduler with `lmcache_chunk_hashes` and pass chunk hashes
across lookups, lock releases, saves, and loads instead of token prefixes. This
requires LMCache >= 0.5.9 (`ACCEPTS_CALLER_CHUNK_HASHES`) and starting the MP
server with `--kv-event-log-size 0`.

`tp_rank_collapse: auto` decides from the config alone, before any backend is
built, and leaves every state-owning layout (`kimi_k3`, `qwen`, `dsv41`) one
copy per rank. DeepSeek-V4.1's backend declares its PAGE and STATE identical
across TP, so `true` stores one copy for the TP group; the worker still refuses
to register a collapse its backend does not declare.

ATOM's configured chunk size must equal the MP server chunk size, and both must
align to ATOM's PAGE/hash block size. A native prefix is loadable only where
PAGE KV and a complete STATE checkpoint exist at the same boundary on every TP
rank.

A native restore borrows `units_per_checkpoint` PAGE units for its STATE image
while the transfer is in flight; on success those units are adopted in place as
a READY checkpoint that later prefix hits reuse. There is no separate byte
budget on these images: a request has at most one load, so the admitted batch
bounds them, and a PAGE pool without room for an image refuses the load (which
then recomputes). Saves remain bounded by the shared save limit below.
Candidates consume no PAGE/image pin until admission. If a request has
already finished, admission resolves its token/hash chain through the live
prefix index and stores only the still-resident contiguous prefix.
Native MP never stores a prefix shorter than `OFFLOAD_MIN_SAVE_TOKENS`: with
the default equal to `OFFLOAD_MIN_LOAD_TOKENS` it could never be loaded back,
and on a 1K-token workload skipping those saves took the offload throughput
cost from 12% to within run-to-run noise. It is an absolute boundary for normal
and late saves alike, so the short tail of a long request is still stored.
Other connectors ignore it. Unless configured otherwise, the shared save limit
is `max(2, 2 * OFFLOAD_COPY_WORKERS)`.

Engine memory under an MP transfer (PAGE sources, restore destinations,
checkpoint pins, descriptor slots) is released only on a terminal report from
the server. A timeout cannot prove that a remote DMA stopped, so no clock ever
frees it. Instead, a transfer that is still not terminal after
`lmcache.mp.transfer_deadline_s` (default 30 s) is fatal: the worker raises
`LMCacheTransferUnprovable` and the engine stops. This is a per-transfer deadline
from submission, including time queued at the MP server, not a model request
timeout or a heartbeat timeout. A native-state load's restore is held to the same
deadline, counted from when its copy is enqueued, not from submission.
The deadline from submission also catches a live server whose ZMQ handler
failed without replying; no LMCache transport changes are required. The scheduler
independently watches dispatched operations with an additional 10 s margin for
lost or never-aggregated completion reports. These checks run when the respective
worker/scheduler polls completions; they are not an independent watchdog for a
blocked process. A future query/result exception stops the engine immediately.
The engine-wide stalled-save reclaim leaves MP leases alone for the same reason.

Set `"lmcache.mp.transfer_deadline_s": 180` in `kv_connector_extra_config`, for
example, if measured normal transfer/queue latency on a slower storage tier
requires a longer deadline. The value must be finite and positive. The default
is a failure-detection policy, not a guarantee that every overloaded deployment
can complete transfers within 30 s.

The model namespace includes PAGE/model geometry, TP and speculation settings,
native layout/image sizes, the Hugging Face commit when available, and the
optional `lmcache.mp.model_revision`. Set that revision when weights are
replaced in an existing local model directory; a directory name alone cannot
identify changed contents. DeepSeek-V4.1 resolved to `hybrid` before it had a
layout of its own and keeps the namespace that gave it, so native ATOM's V4.1
tiers stay reachable across the change. The vLLM plugin, which had no V4.1
tiers before, also hashes V4.1's `sliding_window` and `candidate_block_size`.

A load-only tier (`kv_role: kv_consumer`) can stop being asked once what it
holds is back in HBM, for example a recorded benchmark warmup after it was
replayed: `POST /offload/lookups` with `{"enabled": false}` makes every DP
engine start no tier lookup for new requests, and `true` resumes them. An
answer a request already holds still loads, and a load planned before the
switch re-takes its pin with one synchronous lookup when it is dispatched. A
lookup that no request has consumed yet, answered or still in flight, is
released, so that request prefills its prompt and is not held back waiting
for the tier. The call
answers 409 with each engine's reply unless all of them applied it. A tier
that saves refuses to switch off: without a lookup its saves would store
every prompt from token 0.

### MP lifetime and representation

Engine group `0` contains ordinary PAGE views, where block ID `0` is valid
data. Native image ordinal `j` uses engine group `1+j`, aliases the same PAGE
allocation, and declares a one-chunk recurrent window. Earlier chunks use `-1`
for every STATE group and all STATE ordinals become present together at the
checkpoint endpoint. The server-wide `--null-block-id -1` distinguishes those
absent chunks, while `--separate-object-groups` separates PAGE and STATE
objects. The final STATE alias is trimmed at `image_bytes` without changing the
underlying PAGE stride.

The scheduler dispatches one combined PAGE/STATE generation at a time per
request, using round-robin admission plus count and byte bounds. It leases the
exact READY state image only after admission. Source-safe events release PAGE
leases chunk by chunk. The state image stays pinned until the STORE terminal:
a PAGE chunk milestone does not prove the server has read the STATE groups.
Terminal completion also settles the logical operation. Failed saves roll back the
watermark for at most three attempts at one boundary. An uncertain remote DMA
is never reclaimed by elapsed time alone.

Restore transfers PAGE KV only for `[hbm, lmcache)` and restores the endpoint's
full native image into the request's already allocated SLOT. An unaligned HBM
hit is first prefetched to the next chunk boundary; the aligned remainder is
loaded only when it meets `OFFLOAD_MIN_LOAD_TOKENS`. Native restoration uses a
dedicated stream and descriptor slot, and completion is polled through a CUDA
event without synchronizing the compute stream. On success, the temporary
STATE PAGE units are atomically adopted as an unpinned READY checkpoint for
normal local reuse and LRU eviction.

```text
SAVE
  live request PAGEs ---- chunk-safe events ----> early PAGE release
  READY state PAGEs ---- endpoint-safe event ---> state lease release
  remote store terminal ------------------------> operation settlement

RESTORE
  remote PAGE/STATE -> temporary PAGE units -> Active SLOT
                    -> adopt units as READY local checkpoint
```

### MP scope and constraints

- One MP server supports TP, single-host DP, and single-host DP-attention with
  EP. DP replicas use private request-session IDs but share the same
  content-addressed model namespace.
- Multi-node DP, PP, PCP, and engine-driven transfers are rejected.
  DCP is limited to GLM DSA / K3 TP8+DCP8 with DP=1, no DP attention
  or separate draft KV pool, and matching DCP-aware chunks as described above.
  Multi-node DP needs one GPU-local LMCache server per host plus routing.
- PAGE tensors are registered as zero-copy `uint8` views, preserving FP8/BF16
  bit patterns and avoiding numerical dtype conversion in ROCm pointer paths.
- DSv4 declares PAGE and native STATE fully TP-replicated. In `auto` mode, one
  rank stores and every rank retrieves (`num_kv_readers=TP`). GLM-5.2 follows
  the same replicated sparse-MLA rule. MiniMax-M3 remains sharded and stores on
  every rank. Kimi-K3 also stores on every rank: its MLA PAGE is replicated,
  but the KDA state packed into the same PAGE-unit image is sharded by head.
- External native restore supports zero-HBM and incremental local-prefix cases;
  native lookup truncates the query to
  `floor((prompt_tokens - 1) / chunk_size) * chunk_size`, and PAGE and STATE
  must resolve to the same real endpoint.
- Running requests never give their Active SLOT to the MP connector. Pending
  saves are unpinned; admitted saves retain only source-unsafe PAGE chunks and
  the exact READY state image.
- LMCache may still allocate internal GPU transfer buffers. Direct aliases
  remove an additional ATOM SLOT image, not every transport copy.

### MP validation

CPU tests cover READY leases, generation replay, eviction/reset, save limits,
fair admission, cancellation/failure, full-prompt boundaries, alias byte order,
and strided-tail registration. LMCache tests cover null markers, serialization,
sparse STATE lookup, and capability negotiation.

The independent-process GPU transport contract can be tested from the matching
LMCache checkout:

```bash
python -m pytest -xvs tests/v1/multiprocess/test_native_state_alias_gpu.py
```

The DSv4-Pro TP8 integration test additionally exercises a cold save followed
by full remote restore, READY reuse, incremental restore, exact next-token
comparison, per-rank retrieve counts, one-writer storage, and promoted ranges.

## Mooncake Store offload without LMCache (`mooncake_store`)

`mooncake_store` keeps everything of the dense in-process path except LMCache:
`ChunkedOffloadSchedulerBase` (save cadence, load decisions, early block
release, exact operation completions), the `DenseOffloadConnector` worker
plumbing (executors, per-step producer fence, completion reports),
`BlockGPUConnector` and a byte codec (`DenseKVByteCodec`, or `DSV4PageSlotCodec`
through `pure_page_codec` for M3 and V4.1). What replaces LMCache is a Mooncake
Store whose memory belongs to separate owner processes -- on the prefill node's
NUMA nodes and, across two nodes, on the decode node -- reached directly by
every prefill worker. There is no CPU L1, no LMCache engine or lookup server,
and no `import lmcache`.

Dense layouts use `DenseKVByteCodec`. MiniMax-M3, M3.1, and V4.1 use
`pure_page_codec`, which builds `DSV4PageSlotCodec` over the ordered PAGE
regions in `KVTransferTensors.block_regions`, with no SLOT state and a tensor
view for every region. M3's regions include the NSA index cache and the draft
KV. The `m3-page-regions` codec namespace keeps these objects separate from
dense KV objects and from V4.1's `v41-replay-page-v1` objects. V4.1 stores PAGE
regions only; its request state is rebuilt by replay. Kimi-K3 moves its dense
KV with `DenseKVByteCodec` and its KDA state as checkpoint images through
`StoreStateCodec` (`mooncake_store/state_tier.py`), one object per (PP stage,
TP rank) and prefix hash. Other stateful layouts and DCP greater than 1 remain
unsupported.

### Data path

```text
save: KV blocks --pack (Triton), in place--> run of slots of the worker's registered pool --batch_put_from--> owners
load: owners --batch_get_into--> run of slots of the registered pool --unpack (Triton), in place--> KV blocks
```

A window whose slots are one run of the HBM pool is one chunk-major buffer, and
the dense codec packs or unpacks it in place with one kernel and one stream
sync. The DSV4/M3 PAGE codec also restores (load only) a run of padded slots in
place, reading each slot at the pool's slot stride and skipping the padding;
saves into padded slots still go through staging. A window whose slots are
scattered (quarantined slots broke the region up) goes through the block GPU
connector's staging buffer instead: pack, then a copy into each slot (and the
reverse).

- One Store object is one (PP/TP rank, 256-token chunk): the dense codec's
  opaque bytes of that rank's layers, 16 blocks in one contiguous range
  (2.99-3.21 MB per stage on GLM-5.2 cpp4).
- The pool is one HBM allocation per worker, registered with the Store client
  once and cut into chunk slots: a `save` region (default 256 MiB) and a `load`
  region (default 1 GiB). The NIC reads and writes HBM directly (GPUDirect,
  measured 45-49 GB/s per NIC into HBM); slots hold bytes only while a
  transfer is in flight -- nothing is cached on the worker.
- Transfers move in windows of `usable region slots / max(threads, 4)`
  chunks -- at most a quarter of a region, so a transfer whose slots are
  quarantined (below) leaves the rest working. A save packs a window (highest chunks
  first, like the dense tail-to-head order), then puts it; a load gets a
  window (lowest first), then unpacks it. With the dense codec, slots in pinned
  host memory (TCP) and `ATOM_STORE_SAVE_BATCH_CHUNKS` unset, a save packs up to
  four windows ahead of their puts, fewer when it needs the slots of the oldest
  for the next one. With `ATOM_STORE_SAVE_BATCH_CHUNKS` set (1-64), a sender
  thread puts each batch while the save packs the next. A non-integer or a value outside
  0-64 raises at connector init, and so, with the flag at 1-64, does
  `OFFLOAD_COPY_WORKERS` > 1: the sender's one preparing flag serves a
  single save thread.

### Keys and lookup

- Key: `{namespace}/w{rank}of{world}/{digest}`. `rank` is
  `pp_rank * tp + tp_rank`, `world` is PP x TP.
- `namespace` = `atomkv1-` + blake2b of the offload page namespace (model,
  dtypes, block/chunk size, world, HF geometry, speculative config) plus what a
  Store that outlives the server also needs: every PP stage's layer span
  (`VLLM_PP_LAYER_PARTITION` included), the online quantization, the KV byte
  layout the environment selects (`ATOM_MLA_PAGE_SIZE`, `ATOM_USE_TRITON_MLA`,
  `ATOM_USE_TRITON_MLA_SHUFFLE_KV`, `ATOM_USE_UNIFIED_ATTN`,
  `ATOM_FORCE_ATTN_TRITON`: same block size, bytes arranged differently), the
  GPU arch and the torch dtypes AITER stores the KV and index caches in (`fp8`
  is e4m3fnuz on gfx942 and e4m3fn on gfx950, one byte each; a DSA index cache
  is fp8 under a bf16 KV cache too), how K and V are encoded on their way into
  the cache (the RoPE settings under every name a model reads them by, such as
  MiMo-V2's `swa_rope_theta`, and MiMo-V2's `attention_value_scale` on V), every
  `--hf-overrides` field, the checkpoint revision when the HF config names one
  (`_commit_hash`), and the codec version. Scheduler and workers derive it
  from the same `Config` and environment; the K/V encoding, like the HF
  geometry, from a snapshot `Config` takes before either process gets it,
  since a worker changes the live `hf_config` while it builds the model.
- `digest` is a 16-byte prefix chain over the prompt's full chunks:
  `h_i = blake2b(h_{i-1} || int32-LE tokens of chunk i, person="atom-kv-chain-v1")`
  from 16 zero bytes (a multimodal prompt starts from its media's
  `cache_seed`). No `PYTHONHASHSEED` dependence. The scheduler hashes each
  prompt once (kept on the `Sequence`) and ships the digests in the request
  metadata (`LMCacheReqMeta.chunk_hashes`) instead of the prompt's token ids.
- Every rank's object of a chunk is put in one Mooncake group,
  `{namespace}/group/{digest}` (`ReplicateConfig.group_ids`). The master
  evicts a group whole, by the lease its members share, so one PP stage's
  object of a chunk is not evicted while the others stay: a chunk any rank
  lacks is a miss, and the rest would only hold memory. A key that already
  exists keeps its group, so a rank that re-puts a chunk joins the group the
  others are in while any of them lives.
- Lookup runs in the scheduler process over its own tcp Store client per
  pool, each opened on the first lookup that asks it (every PP stage builds a
  scheduler; only the head asks): one `batch_is_exist` for the Store's taint
  marker and every rank x chunk key (split into calls of at most 8192 keys).
  The hit is the shortest run of present chunks from chunk 0 over all ranks,
  because a load is all-or-nothing across stages. A key no pool answered (an
  error code, or a pool that raised, is paused or cannot say whether it
  carries the taint marker) leaves the lookup `None` -- "no answer", retried
  later, never a remembered miss -- where it could change the hit; an error
  past the hit cannot lengthen it, and the hit stands. A pool that carries
  the marker holds nothing for the lookups from then on and is not asked
  again. A lookup blocks the scheduler thread, and a master that is down
  holds each call for seconds, so a pool that failed a lookup is not asked
  for 10 s, or ten times as long as the failed call blocked if that is
  longer, and one the scheduler could not reach for 30 s; with one pool,
  lookups meanwhile answer `None` without asking. A prompt too short to load
  whatever the Store holds -- its longest loadable hit, one token short of the
  prompt and floored to a chunk, is below `OFFLOAD_MIN_LOAD_TOKENS` -- is not
  looked up at all; its saves then cannot skip chunks the Store already holds,
  and a put of those returns at once without a transfer.
  With `ATOM_STORE_COEVICT_ORPHANS=1` (opt-in, default off) the lookup asks
  every chunk key with the lease-free `batch_probe_key` instead, computes the
  hit the same way, and then leases only every rank's chunks `[0, hit)` (and
  the state images) with `batch_is_exist`; a key no pool answered in either
  pass leaves the lookup `None`. When some rank truncated the hit and every
  pool answered, the objects of chunks past the hit -- which no prompt can
  load -- are removed (non-force, on a background worker) once that hole was
  seen at least 35 s earlier by lookups at most 70 s apart; a hole found
  present again starts over. It needs the `batch_probe_key` and
  `batch_remove` bindings of the Mooncake build the images pin.
- With per-NIC pools the scheduler cannot tell which pool a rank writes to, so
  it asks every pool for every key, concurrently: a key is present if any pool
  holds it, and absent if a pool answered and none holds it, so a pool that
  fails or is paused counts as absent for every key another pool answers.
  That never makes a hit longer, and the pools that answer keep loading
  whatever they hold. It is exact while every server on the pools puts each
  rank on the same NIC (one prefill server per node, as the launcher runs).
  Servers that place a rank on different NICs -- two on one node, or DP ranks
  -- see each other's objects as hits their workers then miss: the load
  fails, the request recomputes and saves the chunks into its own pool, once
  per prefix, never with another layout's bytes. Asking each rank's own pool
  needs the workers' NIC placement in the scheduler (a follow-up).
- `batch_is_exist` gives each present key a 10 s read lease (master default),
  and only the lease keeps it from eviction; ATOM itself removes objects only
  with the two opt-ins: orphan chunks (`ATOM_STORE_COEVICT_ORPHANS`, above)
  and the state tier's retired images (`ATOM_STORE_STATE_DROP_SUPERSEDED`: a
  state image a request resumed from, once the Store is known to have a newer
  one and no other request of this engine resumed from it; every holding
  worker removes its part, non-force, once and about 11 s later: until then a
  read lease may be on the image, that request's own if it ran under 10 s or the
  next turn's when its lookup asked for the image before it was retired, and the
  Store would refuse; a refusal after it is another reader's lease, and the
  image stays for the Store's eviction). The use counts are this engine's own, so
  with more than one DP rank the switch is off, unless
  `ATOM_DP_SESSION_AFFINITY=1` keeps a conversation on one, which it does only
  for requests with a session id (see the settings table); several servers of
  the same model and layout on one Store master share the namespace too, and
  nothing detects that. A request that waits for KV
  blocks after its lookup outlives it, so for a hit more than a second old
  the chunks its load reads, `[hbm, transfer_end)` of every rank, are asked
  for again when the load is dispatched (`_ensure_lookup_pin`): that renews
  their leases right before the get. The same call asks for what else the load
  reads: the joint load's state image, every holder's key, and Muse Spark's
  window tail at the load's boundary. A state image loaded without KV (HBM still
  holds it) is asked for in a call of its own. The load goes ahead whatever that
  answers -- the engine parked the request when it admitted it, and only the
  load's report wakes it -- so a prefix evicted meanwhile fails the get like
  any other miss. With `ATOM_STORE_ASYNC_RENEW=1` (opt-in, default off) the
  renewal runs on the renewal executor instead of blocking the scheduler
  (which otherwise waits up to 1 s) and the load stays parked, retried each
  step, until the renewal finishes or 1 s after its submission (a renewal
  queued behind others in a burst can time out before it ran): a load
  whose renewal has not finished goes out one or more steps later than with
  the synchronous renewal, while a fresh hit (no renewal needed, unless it
  reads an image or tail its lookup did not lease), a rejected
  submission or a new submission while an earlier renewal is still stuck
  dispatches in the same step; a renewal already queued behind a hung RPC
  stays parked until its own 1 s timeout. A finished renewal -- judged by
  completion, not by how late the scheduler polls -- a timeout (1 s), an
  executor error, a cancelled renewal, a rejected submission or a renewal
  still stuck from an earlier load then dispatch the get exactly as above. Polls while parked
  (not steps: the idle drain polls every 1 ms) and each fallback reason are
  counted (`renew_parked`, `renew_fallback_<reason>` in `[OFFLOAD-PERF]`,
  which needs `OFFLOAD_PROFILE=1`). Aborting before the dispatch releases the reservation
  without a get and cancels a queued renewal; a running one cannot be
  cancelled, so it is kept until it returns and later loads skip renewal
  (`renew_fallback_renewal_busy`) meanwhile. After the dispatch the blocks
  stay until the workers'
  terminal report. Workers have nothing to unpin. A miss at get time fails the
  load and the request recomputes, once.
- After a load succeeds, the scheduler publishes the loaded prefix into the HBM
  prefix index (`offload_load_start_tokens`), so a later turn finds it in HBM
  instead of loading it again, and the suffix the request computes chains its
  own block hashes onto it.

### Completion protocol and failure handling

- Every save ends in exactly one store terminal per worker. A failure after
  all of its GPU reads have finished (a failed put, no usable slot, the source
  read deadline below) also reports the source quiescent and every chunk it
  never read as source-safe, so the scheduler may retry at once and every PP
  stage reports the same per-chunk set (a stage that stopped early would
  otherwise leave those groups short of their all-stage quorum for good). An
  exception from the GPU copy claims neither; `_guard` reports the failure.
  With `ATOM_STORE_SAVE_BATCH_CHUNKS` on, the save instead waits for its
  queued puts, then, if a fresh device fence succeeds, claims the source
  quiescent and reports source-safe every chunk below the lowest one read
  (on the staged path that can repeat a group already reported before a
  later one raised; the aggregators drop repeats); if the fence fails, it
  reports the failure without either claim.
- Every load ends in exactly one done or failed, all-or-nothing: any key whose
  result is not exactly the chunk's size (missing, unready, lease expired, an
  object of another size) fails the whole load.
- A slot returns to the pool only when no GPU or NIC access can still reach it.
  Mooncake leaves RDMA work posted in two cases: a transfer runs out its
  hard-coded 60 s wait, or a submission fails after it posted part of its work.
  The second returns at once: Mooncake posts a submission in rounds of
  `MC_MAX_WR` (256) slices of `MC_SLICE_SIZE` (64 KiB), and the NIC goes down
  between two. A chunk in an owner's memory is a submission of its own, so one
  that fits a round cannot meet it. The worker counts on 240 slices, so 15 MiB,
  less if either is set lower and no more if it is set higher (TCP has no
  rounds). A slice also ends where a registration does, so with
  `MC_MAX_MR_SIZE` below about 2 MiB it counts on nothing. A chunk of at most those 15 MiB frees its slot on any result of a call
  shorter than 60 s, a `TRANSFER_FAIL` from a dead owner after a second
  included. In the two cases a `TRANSFER_FAIL`, an `INTERNAL_ERROR` or an
  unknown code quarantines the slot for good, since nothing bounds how late
  that work can land (a NIC whose completion queue stalls holds it
  indefinitely), and so do a call that raised and a GPU copy that failed
  without a device fence. A failure that Mooncake returns only before a
  transfer is submitted or after it completed (no space, a missing object,
  `LEASE_EXPIRED` after a read, `ILLEGAL_CLIENT` after a put whose key another
  client took over, a failed master RPC) always frees it. The startup probe's
  put and get are settled the same way. A region with no usable slot left fails
  its transfers at once (logged once as an error), and a pool with a
  quarantined or still-leased slot stays registered and allocated after
  `close()` for the life of the process, while the Store client's teardown ends
  its RDMA work. Re-creating the client after repeated stalls, which would let
  the slots return, is a follow-up.
- The chunks of one get that an owner holds only on its disk (`enable_offload`)
  are one submission together, so its rounds count over all of them. When
  several chunks of a get fail and pass the 15 MiB only together, the worker
  asks the master where they are (`batch_get_replica_desc`), and settles each
  by the bytes of all of them if any has a disk replica, or if the master does
  not answer. A chunk it answers is gone, as one of an owner that died, counts as
  on disk only once a disk replica was seen in this Store. A get that succeeds asks nothing, and one
  that failed because the owner could not read its disk posted nothing. The
  answer is later than the get: a chunk promoted to memory since still shows its
  disk replica, but one that lost it in between does not. Nor does the answer say
  which replica the get read, and with `enable_offload` Mooncake copies every
  object to disk by default: there a failed get whose chunks pass one round
  together costs their slots also when it read them from memory.
- A put that quarantines its slot may also still write the owner memory it was
  given, and that memory is no longer the put's. Mooncake revokes a failed put
  before the call returns (`FinalizeBatchPut` sends `BatchPutRevoke`), and the
  master frees the memory at once for the next put that needs as much
  (`PutRevoke`). A late write would land inside another key's object of the
  same size, of any namespace, which a load's size check accepts. After such a
  put (or a startup probe put that raised or was left unsettled) the worker
  loads nothing more from the Store, logged once as an error, and marks the
  Store tainted, so no client of it loads from it again: not the engine's other
  workers, not other engines on the same Store, and not an engine restarted
  against it. Over TCP a put can write late too, though its slot is free:
  Mooncake fails one that makes no progress for 30 s
  (`MC_TCP_PROGRESS_TIMEOUT_SEC`), or that the owner does not acknowledge for
  30 s once all is sent (`MC_TCP_STATUS_TIMEOUT_SEC`), and closes the socket,
  but the kernel still delivers what it had buffered. So a `TRANSFER_FAIL` of a
  put after 30 s, or the lower of the two if one is set lower, taints the Store
  as well: the owner hangs, or its host is gone. One whose process died refuses
  or resets the connection sooner. Over RDMA, a put of a chunk or a state image
  above the 15 MiB is one of them whenever it returns `TRANSFER_FAIL`, so there
  a dead owner taints the Store too. `mooncake_store.chunk_tokens` keeps a
  rank's chunk below it but does not change a state image: Kimi-K3's is 57.4 MB
  a rank at TP8 (with an fp32 SSM state), so one put of it to a dead owner
  taints the Store, and each such failure of a put or a get retires one of the
  worker's two lanes. A put whose end the master refuses 10 minutes after its
  start taints it as well: the master has given its memory away by then
  (`put_start_release_timeout_sec`). A put refused before Mooncake was called
  (duplicate keys, a `ReplicateConfig` the binding refuses) posts nothing and
  fails only its save.
- The mark is one object, `atomkv/store-tainted`, outside every namespace.
  The master creates it on its own, through Mooncake's put session (no
  transfer, so it gets there while the fabric is stalled), hard-pinned
  (`ReplicateConfig.with_hard_pin`: eviction never takes it) and with a
  replica on every segment it can (`replica_num=100`; a segment that
  unmounts takes its own objects, late write included, and the mark lives on
  in the others). The worker retries a mark the Store does not take, with
  backoff up to 30 s, logging each failure as an error, while its own loads
  stay off. Every worker looks for the mark at startup, right before every
  get and again after a load's last get (a mark placed while a get ran fails
  that load), never trusting an earlier look, and every scheduler lookup asks
  for it with the chunks; a process that has seen it loads nothing from that
  Store for the rest of its life, and a look that gets no answer refuses that
  load or lookup. What no look can catch is a late write that lands, and is
  read by a load that ends, between Mooncake failing the put and the mark
  landing: one master call when the Store takes the mark at once. A worker that cannot tell at startup refuses to start. A load needs
  every rank's chunks, so every load of an engine on a tainted Store fails
  and its request prefills. Saves go on.
- A taint clears only when the Store restarts: its master and owners, which
  frees the memory the late write may reach. Restart the engines that saw
  it too: they keep refusing that Store. Removing the key, or every object
  (`remove_all`), drops the mark but not the late write: restart a tainted
  Store, never just empty it. The mark is also lost if every segment holding
  a replica of it unmounts while the Store goes on.
- A per-chunk digest checked before the unpack would keep loads going, but
  Mooncake's own (`MOONCAKE_STORE_CHECKSUM=1`) runs a byte-wise CRC64 on
  the CPU after copying each object off the GPU, far below the in-place
  load rate.
- The engine reclaims a save's source blocks `save_abandon_timeout_s` after
  dispatch. A worker therefore stops starting GPU reads for a save that is
  still queued `timeout - min(60 s, timeout / 5)` after the scheduler
  dispatched it: it would otherwise pack another request's KV into this
  prompt's keys. The request carries the dispatch time, since a downstream PP
  stage receives a save only after the forwards queued ahead of it. It is
  stamped on the scheduler's CLOCK_MONOTONIC, the clock the reclaim runs on,
  which every process of an engine shares (they run on one host) and no
  wall-clock step moves. A stamp from another host's clock, told apart by its
  boot ID, gives an age the worker cannot read: that save reads nothing. The
  scheduler and the workers refuse to start where the kernel's boot ID
  (`/proc/sys/kernel/random/boot_id`) cannot be read, since every save would
  then read nothing.
- A put of a key that already exists succeeds (Mooncake reports 0). Before
  it packs a window, a save asks the Store which of the window's chunks it
  holds (one `batch_is_exist`, the shared `kv_store` worker's) and neither
  reads nor puts those: they are source-safe at once and count as stored. The
  scheduler's lookup counts only the prefix every rank holds, so a save often
  starts below what this rank has stored. The lookup grants the chunks it finds
  a read lease, as a scheduler lookup does; it covers only chunks already held
  and never stops a new chunk's put. A failed lookup, or a key it answers with
  an error, puts the chunk as before.
- After a failed save that the base retries, no save is emitted for 1 s,
  doubled for each further such failure in a row up to 30 s. A stored save
  ends the pause and starts the doubling over, also when it reports after a
  failure that set the pause (saves run concurrently). The base retries a
  failed save on the next step; a failure that repeats (a full Store, a
  master that is down, a stage whose save slots are all quarantined) would
  otherwise re-pack the request's unsaved range on every PP stage every step.
  A failed save the base retires instead (its request finished, or its ID was
  reused) has nothing to pace and pauses nothing.
- The base retries one request's failed save at most
  `OFFLOAD_MAX_FAILED_SAVE_RETRIES` times (3) since its last stored save, and
  never once that save has made no progress (a new range dispatched, or a save
  stored) for `save_abandon_timeout_s`. Past either it drops the save with a
  warning, so the request's blocks and state slot are freed; its prefix is
  then missing from the Store and a later hit on it recomputes. Without the
  bound a client whose puts all fail kept every request it saved parked in
  `deferred_free_blocks` until admission stalled: each retry restarts the
  reclaim clock, as it must, since the workers count a save's source read
  deadline from its dispatch.
- At startup every worker sends one chunk of random bytes (at most the 15 MiB
  above) through the Store and compares it back: an unregistered pool, an
  unreachable owner or a misrouted NIC fails startup instead of turning every
  lookup into a miss. A probe put that returns a failure in under 60 s
  (30 s over TCP) taints no Store (where something fits a round); one that raises,
  or that returns a `TRANSFER_FAIL` later, does.

### Configuration

`ATOM_KV_OFFLOAD=mooncake_store` selects the connector (alone, or beside a P/D
producer under `multi`), and `ATOM_KV_OFFLOAD_EXTRA_CONFIG` carries its
settings. The same keys work in `kv_connector_extra_config` of
`{"kv_connector": "mooncake_store", "kv_role": "offload"}`. An unknown
`mooncake_store.*` key is an error.

| Key | Default | Meaning |
|-----|:-------:|---------|
| `mooncake_store.master` | required without `pools` | Master RPC address, `host:port`. |
| `mooncake_store.metadata` | required without `pools` | Metadata server, `http://host:port/metadata` (or `P2PHANDSHAKE`). |
| `mooncake_store.pools` | -- | Per-NIC pools instead, as a JSON object: `{"rdma0": {"master": "h:p", "metadata": "<url>"}, ...}`. A worker uses its NIC's pool; needs the `rdma` protocol. |
| `mooncake_store.owner_rdma_devices` | `""` | Without pools, a worker whose NIC is listed here is refused. |
| `mooncake_store.rdma_devices` | `""` | NIC override: one for every GPU, or one per local GPU ordinal. Default: the GPU's NIC in the PCI tree. |
| `mooncake_store.protocol` | `rdma` | Worker transfer protocol (`rdma` or `tcp`). Lookups always use tcp. |
| `mooncake_store.local_hostname` | `ATOM_HOST_IP` / route IP | This host's reachable address for the Store clients. |
| `mooncake_store.chunk_tokens` | 256 | Tokens per Store object; a multiple of the KV block size. |
| `mooncake_store.load_pool_mib` | 1024 | Load region per worker, MiB. |
| `mooncake_store.save_pool_mib` | 256 | Save region per worker, MiB. |
| `mooncake_store.save_abandon_timeout_s` | 300 | Seconds before the engine reclaims an unreported save's source; must be > 0. |
| `mooncake_store.put_release_timeout_s` | 600 | Seconds after which a put that the master refuses to end may have written memory that is another key's by then, and marks the Store. Must not exceed the master's `--put_start_release_timeout_sec`. |
| `mooncake_store.session_migrate_margin` | unset | With DP session affinity, lets a session move off its owner once the owner holds `max(1, margin × mean)` requests above the per-rank mean and another rank is as far below it; the new rank may then reuse the session's saved chunks from the Store, as much of the history its new prompt still starts with (by prompt hash chain), past the new rank's own cached prefix, as clears the load floor (`OFFLOAD_MIN_LOAD_TOKENS`) in whole chunks and, for a model whose per-request state resumes only at a checkpoint or replays below the hit, up to where the load can restore that state; routing charges it the rest as prefill. Unset keeps sessions pinned. Needs one shared pool (refused with `pools` on distinct masters) and a role that both saves and loads (`offload` / `kv_both`; otherwise ignored, with a warning). With DP across nodes, every rank must reach that same Store: each node checks only its own config. Must be >= 0. |
| `mooncake_store.worker_metrics_port_base` | unset | Every worker serves its Mooncake client's own metrics over HTTP (`/metrics`), on port `base + dp_rank * W + rank`, where `W` is the workers of one DP replica (pipeline stages × TP) and `rank` the worker's place among them. Servers that share a host need ranges that do not overlap: Mooncake goes on without the endpoint when its port is taken, and says so only in its own log. The lookup clients serve none. The endpoint has no authentication, and Mooncake has to be new enough to offer it (v0.3.14 is). Refused with prefill context parallelism, whose workers share a Store rank. |
| `max_pending_saves` | unbounded | Optional cap on saves in flight across requests (one per request at most either way). |

`OFFLOAD_COPY_WORKERS`, `OFFLOAD_LOAD_WORKERS`, `OFFLOAD_MIN_LOAD_TOKENS`,
`OFFLOAD_PROFILE` and the `OFFLOAD_GPU_STAGING_*` knobs apply as for the dense
path, except that `ATOM_STORE_SAVE_BATCH_CHUNKS` 1-64 needs
`OFFLOAD_COPY_WORKERS=1`. `ATOM_STORE_ASYNC_RENEW=1` (default off) moves the
pre-load lease renewal off the scheduler thread; see the lease paragraph above.

```bash
# Store: one master, owners on NICs no prefill worker uses (here NUMA1's).
mooncake_master --rpc_port=26051 --enable_http_metadata_server=true \
  --http_metadata_server_port=26080 --default_kv_lease_ttl=10000 ...
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 MC_NUM_QP_PER_EP=1 mooncake_client \
  --master_server_address=$IP:26051 --metadata_server=http://$IP:26080/metadata \
  --protocol=rdma --device_names=rdma6,rdma7 --global_segment_size=768GB ...

# Prefill server
MC_NUM_QP_PER_EP=1 MC_TCP_BIND_ADDRESS=$IP MC_MAX_MR_SIZE=1073741824 \
ATOM_KV_OFFLOAD=mooncake_store \
ATOM_KV_OFFLOAD_EXTRA_CONFIG='{"mooncake_store.master": "'$IP':26051",
  "mooncake_store.metadata": "http://'$IP':26080/metadata",
  "mooncake_store.owner_rdma_devices": "rdma6,rdma7",
  "mooncake_store.local_hostname": "'$IP'"}' \
python -m atom.entrypoints.openai_server --model <model> --kv-cache-dtype fp8 ...
```

The atomesh launcher (`MOONCAKE_STORE=1`, `.github/scripts/atomesh/pd_server_atom.sh`)
starts the masters and owners, sizes and binds them to NUMA nodes, and builds
this worker config.

### Deployment notes

- **`MC_NUM_QP_PER_EP=1` in every Mooncake process** -- owners, masters, the
  prefill server and the decode server (whose P/D engine must match the
  prefill's QP count). With Mooncake's default of 2, concurrent reads stalled
  for 30-60 s and failed. An rdma worker refuses to start without it, and with
  `MC_MS_AUTO_DISC=1`, which would make it use every NIC. The launcher sets
  the QP count, and refuses another one or `MC_MS_AUTO_DISC=1` before it
  starts anything.
- **One PCI-local NIC per worker, owners on other NICs.** Requesters on several
  NICs, or owners on the requesters' NICs under one master, stalled concurrent
  reads. Where the owners must share the workers' NICs (two half nodes), use
  one master per NIC (`pools`); 4 x 37 GB/s with no retransmission.
- **Owners need transparent huge pages** (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`,
  page cache dropped and memory compacted first); 4 KiB pages exhaust the NIC's
  registration budget.
- **Leases and timeouts.** A read lease lasts 10 s (`--default_kv_lease_ttl`);
  a get that completes later returns `LEASE_EXPIRED` and fails its load. Every
  transfer batch waits at most 60 s, hard-coded in Mooncake.
  The master gives the memory of an unfinished put away after its
  `--put_start_release_timeout_sec` (600 s). A master started with a lower value
  needs `mooncake_store.put_release_timeout_s` at most that high.
- **HBM.** The pool (1.25 GiB per worker by default, plus 2 MiB to align it)
  is allocated after the KV cache, and so are the staging buffers scattered
  windows go through: one per save and load thread, each at most
  `OFFLOAD_GPU_STAGING_MAX_BYTES` (48 MiB unset; a chunk larger than that
  refuses to start). The model runner holds both back from the KV budget
  (`kv_budget_reserve_bytes`).
  `MC_MAX_MR_SIZE=1 GiB` splits its registration into 1 GiB regions.
- **Store contents outlive the server.** The namespace covers the layout and
  the revision an HF config names, not the bytes of local weights: restart
  the Store (or `remove_all`) after changing weights under the same model
  path, or any other setting that rearranges the KV bytes without being named
  above. A Store whose log or workers report the taint marker needs a
  restart, not `remove_all` (see above).
- **Logs.** `OFFLOAD_PROFILE=1` emits `[OFFLOAD-SAVE-PROF]` (`held_chunks` and
  `put_chunks`; `windows`, the windows the save reached, each looked up once,
  and `segments`, the runs of missing chunks it packed and put, of which
  `in_place_segments` in place; `put_bytes`, the bytes of the chunks it
  put, held chunks not included; `exists_ms`, `pack_ms`, `put_ms`; with
  `ATOM_STORE_SAVE_BATCH_CHUNKS` on, `segments` counts batches, `put_ms`
  sums the native time of the save's puts, and `exists_ms` is the wait for
  each lookup, which includes the time it queues behind this save's earlier
  puts on the sender thread and building the next window's keys)
  and `[OFFLOAD-LOAD-PROF]` (`get_ms`, `unpack_ms`, `retrieve_ms`,
  `effective_gbps`) per operation, with `status=ok` or the failure that ended
  it, whose rate-limited warning names the first Mooncake result code.
  Every worker logs `[OFFLOAD-STORE-STATS]` (calls, keys, bytes, the saves'
  lookups and the chunks they put or found held (`save_exists`,
  `save_put_chunks`, `save_held_chunks`, `save_held_bytes`), failures by
  code, quarantined slots) at most once a minute while it transfers;
  `put_bytes` counts every chunk a put left in the Store, those it already
  held included, since Mooncake answers both alike. The
  scheduler logs `[OFFLOAD-LOOKUP-STATS]` once a minute: answered lookups,
  those whose ranks held prefixes of different lengths (`uneven_lookups`),
  and the rank objects they found past the shared prefix
  (`stranded_objects`), present but unusable while another rank lacks the
  chunk. Because a chunk's objects are evicted as one group, these are saves
  a slower stage is still writing: each stage puts a prompt's chunks tail
  first, and its prefix grows only when its head window lands. At c112, 13 of
  a run's 22 uneven lookups came before the master's first eviction.

### Not supported in phase 1

- Layouts other than dense, MiniMax-M3/M3.1 PAGE, V4.1's replay PAGEs and
  Kimi-K3 (DSV4 PAGE+SLOT, Qwen's state tier) and DCP > 1 on the offload side:
  refused at startup.
- Decode-side offload, and reading the Store from decode workers: decode DRAM
  joins as Store owners only.
- A second offload connector beside it in one `multi`.
- Sharing the P/D transfer engine: the Store client opens its own, on its own
  NIC.

## Mori UMBP offload (`umbp_pool` with `share_ratio` 0)

This is the KV-store offload pointed at a Mori UMBP standalone server
(one per node, started outside ATOM) instead of a Mooncake Store. Like
`mooncake_store` it is built on `kv_store/`: `ChunkedOffloadSchedulerBase` with
digest-carrying requests, the `DenseOffloadConnector` worker plumbing, the
chunk hash chain keys, the HBM transfer slot pool, the windowed put/get loop
(held chunks skipped) and the dense or M3 PAGE codecs. What differs:

- One server per node over a unix socket; no master, NIC selection or RDMA
  setup. Shared-prefix DP routing is refused across nodes, since each node's
  ranks reach only their own server. The server reads and writes the registered staging pools through
  HIP IPC, before it answers each call, so a call that returned settles its
  slots whatever it answered; only one that raised quarantines them.
- Lookups run synchronously on the scheduler thread, each bounded by
  `lookup_timeout_ms` (Mori's deadline, ROCm/mori#949); one that
  raised or ran into the deadline answers nothing and pauses lookups to the
  server. Put and get have no deadline in Mori.
- The client uses UMBP's per-key `bool` results. There is no per-key remove
  (the startup probe's object stays until evicted), no read lease (nothing is
  renewed before a load) and no eviction groups; the taint mark after a put
  that raised is kept in-process.
- Keys use the `atomumbp1-` namespace prefix, so they never collide with
  Mooncake Store objects.
- Dense, M3 PAGE and V4.1 replay PAGE layouts; other stateful layouts are
  refused at startup. V4.1's request state is rebuilt by replay, as on
  `mooncake_store`, so it needs encoder SWA bounded replay
  (`validate_runtime_config`); no state tier is kept.

Select it with `{"kv_connector": "umbp_pool", "kv_role": "offload",
"kv_connector_extra_config": {"address": "unix:///tmp/umbp/server.sock",
"share_ratio": 0}}`. The factory resolves `umbp_pool` at `share_ratio` 0 to the
`umbp_offload` backend, through the `resolve_backend` hook of its registration;
every flag and class below is then that backend's. `umbp_offload` is registered
with `internal_to="umbp_pool"`: no config can name it.
Offload only: `validate_multi_config` refuses it beside a P/D connector.
`ATOM_STORE_SAVE_BATCH_CHUNKS` switches its saves to the save pipeline as it
does `mooncake_store`'s.

One connector covers both UMBP uses, chosen by `share_ratio` of `umbp_pool`
(`atom/kv_transfer/pool/umbp/`). At `share_ratio` 0 no HBM is handed to UMBP and
the connector is this KV offload tier: each worker puts and gets chunks of its
own KV through `mori.umbp.UMBPClient`, and the HBM KV pool stays ATOM's. Above 0
(default 1) UMBP adopts that share of the paged KV pool itself
(`mori_umbp_l1.L1Client`), so DP ranks share cached prefixes in HBM; see the KV
pool backend section of `docs/environment_variables.md`. `umbp_pool` is the
only connector name for UMBP; the offload's settings are plain keys beside
`address`, and the pool's are refused at `share_ratio` 0. Use `share_ratio` 0 to extend the prefix cache into host memory, a
share above 0 to share HBM prefixes across DP ranks.
How to install, start and check UMBP, with the settings table, is in
[`recipes/UMBP-KV-Offload.md`](../../../recipes/UMBP-KV-Offload.md); the
MiniMax-M3 aggregated TP4 walkthrough is
[`recipes/MiniMax-M3-UMBP.md`](../../../recipes/MiniMax-M3-UMBP.md).

## In-process `lmcache_offload` Architecture

The connector is split across two processes, mirroring ATOM's P/D split:

```mermaid
flowchart LR
    subgraph SCHED["SCHEDULER · EngineCore process"]
        direction TB
        S1["① get_num_new_matched_tokens(seq)<br/>park seq + record LoadSpec if hit &gt; HBM"]
        S2["② build_connector_meta()<br/>LMCacheOffloadMetadata { LMCacheReqMeta }"]
        S3["③ get_finished() → wake<br/>finished_loading · failed_loading · save terminals"]
        S1 --> S2 --> S3
    end

    subgraph WORK["WORKER · one per TP rank"]
        direction TB
        LK["LookupServer<br/>(the shortest hit of all ranks counts)"]
        SL["start_load_kv() — enqueue work<br/>DSV4 snapshots SLOT before return"]
        CE["CacheEngine.retrieve() / .store()<br/>BlockGPUConnector + DenseKVByteCodec"]
        SL --> CE
    end

    TIER[("CPU DRAM / NVMe")]
    HBM[("HBM KV blocks")]

    S1 -- "ZMQ lookup" --> LK
    LK -- "# cached tokens" --> S1
    S2 -- "RPC: metadata" --> SL
    CE -- "poll completion sets<br/>(post-forward)" --> S3
    HBM <-- "Triton pack / unpack<br/>via bounded staging" --> CE
    CE <-- "MemoryObj put / get" --> TIER
```

### DSV4 PAGE+SLOT data model

`DeepseekV4AttentionMetadataBuilder.get_kv_transfer_tensors()` supplies three
different concepts. They must not be substituted for one another:

```text
pages              PAGE: physical-block units, forward indexed; each a
                    PageRegion (its region, plus the byte view LMCache MP
                    registers). `block_regions` / `block_tensor_views` read
                    the two halves back
swa_block_regions  SLOT: complete request-slot units, reverse indexed
                    (the field name is historical)
staging_region     compressor-only P/D staging; never a full sidecar source
```

In current DSV4 the PAGE and SLOT views may describe the same underlying HBM
allocation. They remain distinct logical regions: PAGE addresses grow from the
low end by physical block ID, while SLOT addresses grow backward from the high
end by request-group ID. The codec snapshots both geometries independently and
never treats an equal base allocation or semantic plane role as a duplicate.

For physical block IDs `[b0, b1]` and regions `[r0, r1]`, one PAGE object is:

```text
b0.r0 | b0.r1 | b1.r0 | b1.r1
```

`bytes_per_block = sum(region.unit_bytes for region in block_regions)`.
LMCache still decides token chunk boundaries and keys; the PAGE codec only
controls the bytes presented for each chunk.

One SLOT payload is:

```text
plane0 complete slot | plane1 complete slot | ... | DSpark field windows
```

`slot_bytes = sum(region.unit_bytes for region in swa_block_regions)`. The
payload intentionally contains no PAGE bytes or physical Active SLOT group ID.
Restore always targets the newly allocated request group.

### AOS1 sidecar contract

Every sidecar is a 128-byte, little-endian, zero-padded header followed by the
full SLOT payload:

```text
magic=AOS1 | version=1 | flags=0 | boundary_tokens | boundary_block_hash
payload_bytes | payload_crc32 | fingerprint[16] | tp_size | tp_rank
reserved zeros
full SLOT payload
```

The canonical identity is:

```text
atom-slot-v1:<tp_size>:<tp_rank>:<boundary_hash_hex>:<fingerprint_hex>
```

Its BLAKE2b digest becomes `CacheEngineKey.chunk_hash`; the object is stored via
the existing LMCache `StorageManager`, so it follows the configured CPU/NVMe
tier. The fingerprint covers model/layout identity, KV dtype, compression
ratios, block/slot geometry, region sizes/indexing, and TP geometry. Decode
requires exact boundary, payload size, fingerprint, and TP matches before CRC
validation. CRC32 detects accidental storage corruption; it is not
authentication.

The sidecar is also the scheduler session's logical commit record. An orphan
PAGE chunk is harmless, but an orphan sidecar could authorize incomplete PAGE
state, so save order is strict:

```text
snapshot full SLOT -> submit PAGE store -> poll PAGE visibility through B
-> submit sidecar put -> poll sidecar contains -> publish in this session
-> all TP ranks report the same SaveOperationId -> commit B
```

`store`/`batched_put` returning means submitted, not durably flushed. The
bounded visibility polls handle asynchronous `LocalDiskBackend` publication.
Successful `lookup`/`contains` establishes logical availability to this running
session; it does not certify that the backend has completed a durable media
flush.

Commit discovery is scheduler-session-local in version 1. Persisted AOS1 objects
remain harmless after scheduler restart, but are not rediscovered or reused.

### HBM L1 versus LMCache L2/L3

Native DSV4 state checkpoints are PAGE-backed and coordinated by
`PagedStateCheckpointCoordinator`; Active SLOT groups remain reserved for live
requests. They are not disabled, replaced, leased to, or populated from
LMCache. A complete native HBM hit wins without offload. LMCache PAGE+AOS1 is an
independent L2/L3 representation for a boundary no longer available as a
complete L1 checkpoint. After an LMCache restore, the request owns its new
Active SLOT directly and later native checkpoints again use PAGE units.

### Scheduler side (`LMCacheOffloadConnectorScheduler`)

Runs in the EngineCore process. It decides **what** to load/save; it never
touches GPU memory.

- **`get_num_new_matched_tokens(seq)`** — on a new request, queries every rank's
  `LookupServer` over ZMQ for how many prompt tokens LMCache holds. The query is
  the expensive part (prompt copy, chunk hashing, blocking round trip on the
  scheduler thread) and the call runs *before* allocation, so a request that
  cannot be admitted is asked again on the very next step: the hit is therefore
  remembered per request lifetime and replayed for up to
  `OFFLOAD_LOOKUP_MEMO_STEPS` steps, while the answer built from it is re-derived
  every call. The pin that query takes is released with the step, so the step
  that actually dispatches the load queries once more to re-take it, and drops
  the load if the tier no longer holds what the `LoadSpec` promised. If the hit
  exceeds what HBM already has, it records a `LoadSpec` and returns
  `(need, True)` to **park the sequence** in `WAITING_FOR_REMOTE_KVS`. For a
  stateful DSV4 request, the PAGE hit is reduced to the newest aligned boundary
  whose sidecar hash was committed in this scheduler session; PAGE without SLOT
  is not a hit.
- **`update_state_after_alloc` / `should_park_for_load_after_alloc`** — after
  block allocation, re-reads the *real* HBM-cached count (the lookup ran before
  the HBM prefix match, so `num_cached_tokens` was stale). Loads only the gap
  `[hbm_cached, lmcache_hit)`, chunk-aligned, and only if it clears
  `OFFLOAD_MIN_LOAD_TOKENS`. Loading below the HBM floor would overwrite shared
  prefix-cache blocks → output corruption, so that floor is strict. Version 1
  skips a **stateful** LMCache load whenever that real HBM floor is nonzero:
  combining a partial HBM state checkpoint with a SLOT from a later LMCache
  boundary is not proven safe.
- **`build_connector_meta()`** — emits one `LMCacheReqMeta` per load/save into
  `LMCacheOffloadMetadata`, the snapshot forwarded to the worker each step.
  Saves walk a persistent `_save_tracker` that stores newly-computed prompt
  chunks as the computed frontier (`num_cached_tokens`) advances. DSV4 SLOT
  specs are emitted only at the aligned state cadence or terminal aligned
  prompt boundary.
- **Save/free coordination** — `should_defer_free` holds blocks until their
  in-flight save lands; `save_finished` / `load_failed` reconcile the trackers
  (a failed load lowers the save floor so the recomputed chunks get persisted).
  Every emitted save has a scheduler-lifetime `SaveOperationId`; PAGE and SLOT
  completions must match that exact generation across all TP ranks.

### Worker side (`LMCacheOffloadConnector`)

Runs in each TP-rank worker. It does the actual byte movement.

- **`register_kv_caches`** — builds `DenseKVByteCodec` for dense KV or one
  `DSV4PageSlotCodec` for DSV4 PAGE and SLOT regions, then creates the LMCache
  engine and this rank's `LookupServer`. Stateful PAGE registration also
  requires complete SLOT geometry and creates its checkpoint codec/store,
  admission pool, and fingerprint; partial initialization fails startup.
- **`start_load_kv(metadata)`** — enqueues each load on `_load_executor` and each
  save on `_save_executor`. One CUDA event per step (`ProducerFence`), recorded on
  the dispatching stream, goes to every load and save of that step that needs it
  (`producer_event`); a Store or UMBP KV load does not. A dense save thread waits for
  it on the host before it reads KV, and forwards it through
  `engine.store(producer_event=...)` so `batched_from_gpu` orders its pack stream
  after the producing forward too. The load thread waits for it before it writes
  (see [Producer fence for loads](#producer-fence-for-loads)). DSV4 also issues
  its source-safe D2D SLOT snapshot on the current stream before returning, and
  that save waits on the snapshot's own event; all subsequent D2H, PAGE
  transfer, encoding, and publication work stays on the executors.
- **`_do_load_req` / `_do_save_req`** — run on the daemon threads. They call
  `engine.retrieve()` / `engine.store()`, which flow through the ATOM GPU
  connector. Stateful save performs PAGE before sidecar put. Stateful load
  performs PAGE retrieve before sidecar validation/restore. Loads are
  all-or-nothing per shard and across PAGE+SLOT.
- **`get_finished()`** — polled post-forward; returns completion sets that the
  scheduler turns into wakes (see protocol below).

## Request Lifecycle

Following one request end to end ties the pieces together:

1. **Lookup.** A new request arrives; the scheduler's
   `get_num_new_matched_tokens` asks every rank's `LookupServer` over ZMQ how many
   prompt tokens LMCache holds, and takes the shortest answer — once per request,
   not once per step: if allocation fails the request comes back at the same
   frontier and the remembered hit answers it (see the scheduler-side description
   above). If that hit exceeds the HBM prefix cache, it records a `LoadSpec` and
   **parks** the sequence in `WAITING_FOR_REMOTE_KVS`.
2. **Decide.** After blocks are allocated, `_decide_load_after_alloc` re-checks the
   *real* HBM floor and chooses load vs. recompute (see
   [When Does a Reload Actually Happen?](#when-does-a-reload-actually-happen)).
3. **Enqueue.** `build_connector_meta` re-takes the lookup pin (one query per
   load actually dispatched) and emits an `LMCacheReqMeta`; the worker's
   `start_load_kv` submits the load to the load daemon and returns — the RPC
   thread stays free to run `forward`.
4. **Move.** The daemon waits for the forwards enqueued before the dispatch
   ([Producer fence for loads](#producer-fence-for-loads)), then runs
   `engine.retrieve`, which drives `BlockGPUConnector`: MemoryObj → staging
   buffer → HBM blocks (Triton unpack), bit-identical.
5. **Wake.** Post-forward, `get_finished` returns `finished_loading` (success) or
   `failed_loading` (recompute). The scheduler wakes the seq, which prefills only
   the still-uncached **suffix**.
6. **Save.** As prefill computes new chunks, the scheduler emits saves; the save
   daemon stores them fire-and-forget to CPU/NVMe. Blocks whose free was deferred
   are released on `finished_saving`.

For stateful DSV4, step 2 additionally requires a session-committed sidecar at
the candidate boundary. The worker then loads in this order:

```text
wait for the forwards enqueued before the dispatch
-> PAGE retrieve
-> AOS1 get
-> header/boundary/fingerprint/TP/size/CRC validation
-> SLOT H2D + scatter into destination group
-> all TP workers report finished_loading
-> scheduler publishes the PAGE prefix and resumes suffix prefill
```

Any failure before the final worker completion reports `failed_loading`. The
scheduler keeps the allocated PAGE blocks/group and recomputes; it never
publishes a PAGE-only stateful prefix.

## Completion Protocol

Offload extends the P/D completion states. The mapping is the crux of
correctness — note the deliberate asymmetry vs a P/D producer:

| Worker set | Scheduler effect |
|------------|------------------|
| `finished_loading` | PAGE, and required SLOT, restored on this worker. Aggregation wakes only after all TP workers succeed. |
| `failed_loading` | This worker failed PAGE or SLOT. Once every rank is terminal, wake to **recompute** into already allocated storage. |
| `finished_saving` | This exact `SaveOperationId` finished PAGE work; release deferred PAGE blocks only when the composite save is terminal. |
| `connector_completions[atom.dsv4.checkpoint.save]` | This exact generation published or failed to publish AOS1. `succeeded=False` is failure-dominant across TP ranks; only all-rank success commits the boundary. |
| `finished_sending` | **Never used by standalone offload.** P/D producer semantics free live blocks, so `is_producer = False`. |

Save-generation identity matters because one long prefill can have multiple PAGE
saves and a later PAGE+SLOT save in flight at once. A late notification for an
earlier generation cannot release or commit the later operation.

`is_offload = True` on the scheduler opts into offload-wake (suffix prefill)
rather than the P/D decode-jump in `Scheduler.schedule()`.

## Save / Load Data Flow

**Save (HBM → CPU/NVMe), fire-and-forget after a prefill chunk computes:**

```mermaid
flowchart LR
    A["seq.num_cached_tokens<br/>advances"] --> B["scheduler:<br/>SaveSpec(skip_leading_tokens)<br/>new chunk-aligned tokens only"]
    B --> C["worker _do_save_req:<br/>engine.store(tokens, mask, block_ids,<br/>producer_event=producer fence)"]
    C --> D["batched_from_gpu"]
    subgraph PIPE_S["BlockGPUConnector (2-stage)"]
        direction LR
        D --> E["stage A — Triton pack<br/>HBM blocks → uint8 staging buf"]
        E --> F["stage B — copy<br/>staging buf → MemoryObj"]
    end
    F --> G[("CPU DRAM<br/>→ NVMe by LMCache")]
```

**Load (CPU/NVMe → HBM), on the TTFT critical path:**

```mermaid
flowchart LR
    A["lookup hit &gt; HBM<br/>seq parked WAITING_FOR_REMOTE_KVS<br/>blocks allocated"] --> B["scheduler:<br/>LoadSpec(hbm_cached, lmcache_cached)"]
    B --> C["worker _do_load_req:<br/>engine.retrieve(tokens, mask=skip HBM, block_ids)"]
    C --> D["batched_to_gpu"]
    subgraph PIPE_L["BlockGPUConnector (2-stage)"]
        direction LR
        S[("CPU DRAM / NVMe")] --> E["stage A — copy<br/>MemoryObj → uint8 staging buf"]
        E --> F["stage B — Triton unpack<br/>staging buf → HBM blocks"]
    end
    D --> E
    F --> G{"all shards<br/>present?"}
    G -- yes --> H["finished_loading"]
    G -- no --> I["failed_loading<br/>(recompute)"]
```

For DSV4, the PAGE diagrams above describe only the `block_regions` branch.
The request-level SLOT branch is deliberately separate:

```text
SAVE
producer event
-> active full SLOT --D2D--> dedicated staging row
-> PAGE engine.store
-> PAGE lookup verifies coverage through boundary B
-> D2H directly into [128-byte AOS1 header | payload] CPU tensor
-> CRC + in-place header write -> DSV4CheckpointStore.put
-> staging release/quarantine -> sidecar completion generation

LOAD
producer fence (host wait)
-> PAGE engine.retrieve
-> borrow StorageManager tensor -> AOS1 validation + zero-copy payload view
-> payload-view H2D to dedicated staging row before releasing the store object
-> scatter full SLOT to destination request group
-> synchronize -> staging release/quarantine -> load completion
```

The sidecar write is last. If PAGE succeeds but staging, D2H, encoding, or
sidecar storage fails, PAGE remains a harmless uncommitted cache object. If load
retrieves PAGE but SLOT is missing or invalid, the whole stateful load fails and
the scheduler recomputes.

The SAVE sketch compresses two ownership milestones. In the implementation,
the connector releases the temporary GPU SLOT row immediately after its D2H
copy has completed and the CPU frame owns the bytes. CRC/header finalization,
PAGE visibility polling, and `DSV4CheckpointStore.put()` continue from that CPU
frame.

The GPU connector uses a **bounded** staging buffer (sized in bytes by
default, see below; `OFFLOAD_GPU_STAGING_CHUNKS` overrides) and a two-stage
pipeline: while
one group copies host↔staging, the next packs/unpacks on a separate CUDA stream,
handed off via ready/free events. Transfers larger than the buffer are split into
groups, so HBM staging cost is capped regardless of prefix length.

SAVE chunk staging is scheduled strictly tail-to-head by token range. For B1–B8
with two-block LMCache chunks, GPU source reads and source-safe notifications are
B7–B8, B5–B6, B3–B4, B1–B2. Each assembled transfer record keeps its original
MemoryObj, token range, and block-ID slice together, so reversing scheduling
cannot cross-wire payloads. LOAD remains head-to-tail. LMCache's current
`CacheEngine.store` API retains the cache-key list internally and exposes only
MemoryObjs/ranges to the GPU connector; therefore ATOM cannot safely reorder the
later `StorageManager.batched_put` batch. Backend submission remains one opaque
batch in LMCache's original key/object order, after tail-to-head GPU staging.

**`OFFLOAD_GPU_STAGING_CHUNKS` sizes *each* staging buffer, and there is more than
one.** The buffer is thread-local (`threading.local`), and load and save run on
separate executors (§ worker side). So the **load path** owns one staging buffer
and the **save path** owns one per save worker — they are never shared. Resident
staging HBM is therefore:

```
staging_chunk_bytes = (LMCACHE_CHUNK_SIZE / block_size) * bytes_per_block
per_buffer_bytes    = OFFLOAD_GPU_STAGING_CHUNKS * staging_chunk_bytes
resident_HBM        ≈ (OFFLOAD_LOAD_WORKERS load + OFFLOAD_COPY_WORKERS save) * per_buffer_bytes
```

For the chunk2 run that is `2 * 16.76 MiB ≈ 33.5 MiB` per buffer × (1 load + 1
save) ≈ **67 MiB** total. Raising `OFFLOAD_GPU_STAGING_CHUNKS` speeds up transfers
but multiplies *both* buffers.

**A chunk is not a fixed size, so the default is denominated in bytes.**
`staging_chunk_bytes` scales with `LMCACHE_CHUNK_SIZE / block_size`, which is 8
for the reference config above and **1** for GLM-5.2 (`LMCACHE_CHUNK_SIZE=64`,
`--block-size 64`). A fixed chunk count therefore hands the two models buffers
~6x apart -- 33.5 MiB vs 5.8 MiB -- and the model on the small end pays the
difference in per-group overhead. Unset, the connector instead asks for
`_DEFAULT_GPU_STAGING_BYTES` (48 MiB) worth of chunks, clamped to
`[2, 64]`: geometries whose chunk already exceeds the target keep the two
chunks they have always had, and a geometry with a very small chunk cannot turn
the byte target into an unbounded count. Setting
`OFFLOAD_GPU_STAGING_CHUNKS` explicitly bypasses all of this;
`OFFLOAD_GPU_STAGING_MAX_BYTES` still caps whatever comes out.

Measured on GLM-5.2 (TP4, 28K prefix, pool 64, 600 s, seed 71502, paired arms):

| `OFFLOAD_GPU_STAGING_CHUNKS` | per buffer | tok/s | vs 2 chunks |
|---|---|---|---|
| 2 (old default) | 5.8 MB | 378.73 | -- |
| 11 | 33.6 MB | 403.24 | +6.47% |
| 16 | 48.8 MB | 403.98 | +6.67% |
| 32 | 97.7 MB | 403.23 | +6.47% |
| unset (new default) | 48.8 MB | 398.42 | +5.20% |

The last row is the byte rule running for real, not a forced chunk count: on
this model it resolves to 16 chunks and a byte-identical 48,844,800-byte
buffer, so it and the `16` arm are a **same-config repeat**. They differ by
1.38%, which is therefore the measured run-to-run floor for this grid and is
what the other rows have to clear. The three large forced arms span 0.19% --
below that floor, i.e. indistinguishable -- so the plateau starts at or before
11 chunks and 48 MiB sits inside it rather than on its edge. Taking the
pessimistic member of the repeat pair, the byte default is worth **+5.20%**
over the old fixed 2. External hit rate is 81.0-81.2% in every arm above 2
(79.7% at 2), so the gain is not "reads less, therefore faster".

GLM-5.2 is hybrid KV -- 78 sparse-MLA layers at 576 B/token plus 21 DSA
indexer layers at 132 B/token -- but the DSV4 codec reports one fused
`bytes_per_block` covering both (47,700 B/token x 64 = 2.91 MiB), so the byte
rule resolves once per rank, not once per layer group.

Stateful DSV4 reserves an additional persistent full-SLOT staging allocation:

```text
slot_staging_HBM = OFFLOAD_SLOT_STAGING_SLOTS * slot_bytes
slot_bytes       = sum(r.unit_bytes for r in swa_block_regions)
```

The default is one row. Raising it allows a load reservation and one or more
concurrent save snapshots to coexist, but memory grows linearly with the full
request-state slot. If no row is free, save still stores PAGE but does not
commit that SLOT boundary; load fails before touching PAGE and recomputes.

Worker save admission is separately bounded before operation metadata, a SLOT
snapshot, or executor submission is retained:

```text
admitted running + queued saves <= max_pending_saves
running full-SLOT host frames     <= OFFLOAD_COPY_WORKERS
one host frame                    = 128 bytes + slot_bytes
```

The default `max_pending_saves` is `max(2, 2 * OFFLOAD_COPY_WORKERS)`. A full
admission set is a terminal save rejection: PAGE blocks may be released, while
a requested SLOT boundary is reported failed and is never committed. Standalone
`kv_connector=lmcache_offload` also allocates no compressor-only
`ATOM_PD_STAGING_POOL`. Other connectors and composite topologies keep their
existing staging behavior; this change does not adapt them to LMCache offload.

## When Does a Reload Actually Happen?

A lookup hit does **not** guarantee a reload. After block allocation,
`_decide_load_after_alloc` re-checks the *real* HBM-cached count and picks one of
the outcomes below. Everything is quantized to `LMCACHE_CHUNK_SIZE` (default
256 tokens) because that is the granularity of an LMCache PAGE key. The
unaligned-handoff rows below apply to dense KV; stateful DSV4 takes the
`stateful_nonzero_hbm_floor` recompute guard before attempting a partial-HBM
handoff.

| Situation (`hbm` = HBM-cached, `lmc` = lookup hit) | Outcome |
|---|---|
| `lmc <= hbm` | `hbm_satisfies_after_alloc` — HBM already covers the hit; **no load**. |
| `hbm` not a multiple of `chunk` | `unaligned_hbm_prefill` — takes the **handoff** path (always on, see below): recompute up to the chunk boundary, then load the rest. |
| `lmc - hbm < OFFLOAD_MIN_LOAD_TOKENS` (default 8192) | `too_small` — reload cheaper to skip; **recompute**. |
| `hbm` aligned **and** gap large enough | `aligned_large_hit` — **load** `[hbm, lmc)` from CPU/NVMe. |

Two hard rules behind the table:

- **Never load below the HBM floor.** The lookup runs *before* the HBM prefix
  match, so the recorded `hbm_cached_tokens` is stale (often 0). We always reload
  using the post-allocation `num_cached_tokens` as the floor — loading underneath
  it would overwrite prefix-cache blocks that may be shared with other sequences,
  corrupting their output.
- **Worker re-checks alignment too.** If a load request still arrives with an
  unaligned HBM prefix, `_do_load_req` refuses it (`failed_loading` → recompute)
  rather than write a misaligned chunk.

### Unaligned HBM: prefill to the chunk boundary first, then load

For a dense request whose HBM prefix is *not* chunk-aligned, the gap
`[hbm, lmc)` cannot be loaded directly (a chunk would straddle the boundary).
The connector unconditionally computes the short stretch to the next chunk
boundary, then reloads the rest:

```mermaid
flowchart TB
    A["hbm not chunk-aligned<br/>boundary = ceil(hbm / chunk) · chunk"] --> B{"lmc − boundary<br/>≥ MIN_LOAD_TOKENS?"}
    B -- no --> R["recompute the whole gap<br/>(handoff not worth it)"]
    B -- yes --> C["mark handoff · set boundary"]
    C --> D["adjust_prefill_chunk_after_alloc<br/>cap this prefill chunk to stop AT the boundary"]
    D --> E["prefill [hbm, boundary)<br/>HBM now chunk-aligned"]
    E --> F["should_park_partial_prefill_for_load<br/>re-decide load from the boundary"]
    F --> G["park + load [boundary, lmc)<br/>from CPU/NVMe"]
```

So the handoff splits the request: a tiny recomputed segment to reach alignment
(≤ one chunk), followed by a large reload — only taken when the post-boundary
remainder still clears `OFFLOAD_MIN_LOAD_TOKENS`, otherwise plain recompute wins.

### Save alignment

PAGE and SLOT have intentionally different cadences:

- **PAGE cadence:** every newly computed `LMCACHE_CHUNK_SIZE` frontier (256
  tokens by default). PAGE remains incremental and uses normal LMCache chunk
  keys. The unaligned prompt tail is considered only on final prefill; a
  partial trailing chunk is never persisted mid-prefill.
- **SLOT cadence:** the configured `state_checkpoint_interval_tokens` snapped
  to a common resume boundary. Define
  `snapped_state_interval = floor(state_checkpoint_interval_tokens / hash_block_size) * hash_block_size`,
  `resume_alignment = lcm(LMCACHE_CHUNK_SIZE, hash_block_size)` and
  `slot_interval = lcm(snapped_state_interval, resume_alignment)`. SLOT saves
  occur only at that interval. A terminal boundary is eligible only when it
  lands exactly on an interval rung; an off-interval terminal creates no extra
  SLOT object, and a zero interval disables SLOT saves. A terminal SLOT is
  copied before the request's first forward past the prompt, or not at all until
  a preemption makes it prefill again: from then on the live row holds tokens
  past the prompt.

`DSV4PageSlotCodec` unifies geometry, typed copy plans, and gather/scatter; it
does **not** unify persistence cadence or object identity. A normal 256-token
PAGE frontier is stored through `LMCacheEngine.store()` as standard PAGE
chunks, while a complete SLOT is stored only at its checkpoint interval as a
separate AOS1 object. Together they form one logical reusable boundary after
PAGE coverage and SLOT publication both succeed.

A SLOT is saved only when a prefill chunk ends exactly on its boundary, so the
snapshot is of that completion frontier. The scheduler ends a chunk there when
it cuts one for an HBM state checkpoint at that position, which needs HBM prefix
caching; otherwise a SLOT is saved only where a chunk happens to end there.
Boundaries at zero, beyond fully computed tokens, or without a valid request
group are not emitted. The prefill does not wait. A boundary reached while an
earlier SLOT of the request is still being saved is stored only if that save is
reported done before the request's next forward is scheduled.

## Correctness, fp8 & Failure Handling

KV offload is unforgiving — a single mis-placed byte corrupts a model's output
silently. The design leans on a few hard invariants.

### Byte-identical round-trip

The codec moves **opaque bytes**, never re-interpreted values, so a block written
to CPU/NVMe and read back is bit-for-bit what the attention kernel wrote. This is
what lets us bypass LMCache's layout assumptions entirely. The round-trip
(including the fp8 path below) is verified to be byte-identical in
`tests/test_lmcache_offload_connector.py`.

### fp8 KV and per-block scales

Under `--kv_cache_dtype fp8`, each KV block carries its own `k_scale` / `v_scale`.
`DenseKVByteCodec` enumerates **four** segments per layer when present — `k_cache`,
`v_cache`, `k_scale`, `v_scale` — and moves them all as part of one block's bytes
(`dense/kv_byte_codec.py`). The scales travel with the quantized data, so a
reloaded fp8 block dequantizes identically; no scale is recomputed or dropped.

### Multimodal prompts: salted keys

Image placeholder ids are the same for every picture, so a prompt with a
`cache_seed` keys its tier objects by it as well (`tier_cache_salt`,
`_offload_common.py`): `lmcache_mp` as `IPCCacheServerKey.cache_salt`, the
in-process engine as the `lmcache.tag.cache_salt` key tag. Lookups, saves and
loads of the chunked schedulers and of DSV4 PAGE+SLOT carry it. Text prompts
key unchanged. DSV4's SLOT boundary hashes start from the same `cache_seed`, as
`BlockManager`'s chain does; Mooncake seeds its chain (`chain_seed`).

### Invariants enforced in code

| Invariant | Where | Why |
|-----------|-------|-----|
| `chunk_size % virtual_block_size == 0` | `metadata.py`, `_block_gpu_connector.py`, DSV4 profile | Under DCP one scheduler block ID covers `physical_block_size × dcp_size` global tokens; an LMCache chunk must contain whole virtual blocks. |
| Never load below the HBM floor | scheduler `_decide_load_after_alloc` | Loading under `num_cached_tokens` overwrites prefix-cache blocks shared with other seqs → corruption. |
| Stateful DSV4 load requires HBM floor 0 (v1) | scheduler `_decide_load_after_alloc` | One later SLOT cannot safely be combined with PAGE/state already resident at an earlier partial boundary. |
| Load is all-or-nothing per shard | worker `_do_load_req` | A half-loaded prefix is worse than none; a missing shard fails the whole load → recompute. |
| Chunk-aligned load/save only | scheduler + worker | LMCache keys are per-chunk; an unaligned write has no valid key. |
| Stateful PAGE requires a complete SLOT layout | worker registration | PAGE-only DSV4 reuse would restore compressed KV without request state. |
| PAGE coverage precedes AOS1 put | worker `_do_save_req` | The sidecar is the commit marker; it must never authorize missing PAGE chunks. |
| AOS1 identity, size, TP, and CRC match | `decode_checkpoint` | Stale geometry, wrong rank, truncation, and corruption all recompute rather than restore. |
| Exact save generations aggregate across TP | `SaveOperationId`, aggregator | A failed or delayed rank from another save cannot commit a boundary. |
| Dense save packs wait on the step's producer event | dense `start_load_kv`, `batched_from_gpu` | A non-final prefill chunk yields no token, so nothing else orders the save thread's pack stream after the producing kernels; `producer_fenced` in the transfer stats reports the wait was enqueued. Under PP the save frontier runs ahead of the forwards (`schedule()` advances it at dispatch), but it never covers the chunk of the batch whose metadata carries the save, and every stage takes metadata and batches in dispatch order: each records the event after enqueueing the forward of every chunk the save reads. |
| Kimi-K3 state stores wait on the step's producer event | K3 `_start_state_stores`, `StateOffloadTier._do_store` | A checkpoint is READY once the batch carrying its slot->PAGE copy is issued, not once the copy has run, so the gather is ordered after the copy only by this event. |
| Loads off the forward's stream wait for the forwards enqueued before them (exceptions under [Producer fence for loads](#producer-fence-for-loads)) | dense / DSV4 `start_load_kv`, K3 `_start_state_loads`, the vLLM plugin's `_dispatch_kda_loads`, `wait_producer_fence` | The previous owner of a freed block or slot may still have a forward running that writes it; see [Producer fence for loads](#producer-fence-for-loads). |

### Async save contract

The dense KV save and the Kimi-K3 state store share one contract, written out
above `ProducerFence` in `_offload_common.py`:

- **Fence.** One event per step, recorded on the current stream after the
  writes the step's saves read are enqueued (`ProducerFence`), is handed to every
  save of the step; the save thread host-waits on it (`wait_producer_fence`)
  before it reads the source, and the KV save also passes it to `store()` for
  the pack stream. A fence that cannot be recorded fails the step's saves, and
  one that raises while waited on fails that save.
- **Lifecycle.** "Source safe to release" and "store succeeded" are separate
  facts. Each save releases its source at most once and reports exactly one
  terminal outcome on every path. The state store reports them apart through
  `SaveLifecycle`: the release as soon as the D2H drains, or at the terminal
  when the store was refused or raised. The KV save's terminal comes from
  `_do_save_req`, or from `_guard` when it raised; with early block release the
  GPU connector reports the source per staging group, and without it (Kimi-K3)
  the terminal releases the source.

KV chunk packing and state image packing stay separate, and both saves keep
the host wait.

### Producer fence for loads

A load is dispatched before the step's forward (in vLLM 0.29.0 and later, after
it unless the step also has synchronous loads) and writes on a stream of its
own, so nothing on the device orders it after the forwards already queued. One of
those may still write the load's destination. With deferred output (the default)
the scheduler learns that a request sampled EOS one forward late: the request is
freed while one more forward of it runs and writes its tail block, or its state
slot. That block holds no full, hashed content, so it is among the first the pool
hands out again. Parking the request that loads covers the new owner, not this
one.

Each such load is therefore handed the event the step's saves get, and the load
thread host-waits on it (`wait_producer_fence`) before it writes KV or state. Two
saves wait on an event of their own: a DSV4 save with a SLOT snapshot on the
snapshot's, and the vLLM plugin's KDA state stores on one recorded after the
step's forward. `start_load_kv` resets the connector's `ProducerFence`, and the first leg
of the step that needs the event records it on the current stream. All the
others get the same one: the dense KV loads and saves (MiniMax-M3, Kimi-K3 and
Qwen inherit them), the state loads and stores (Kimi-K3, Qwen, and the draft
windows of MiniMax-M3 and Muse Spark over the Mooncake Store), the SWA tails
Muse Spark saves out of window images, DSV4's PAGE and SLOT loads and its saves
without a SLOT snapshot, and the KDA state loads of the vLLM plugin's in-process
backend, whose KV loads run the dense connector.

- **Cost.** The load thread waits out the forwards queued at dispatch: at most
  the rest of one with deferred output, more on a pipeline-parallel stage or
  after a run of middle prefill chunks, which return at enqueue. vLLM 0.29.0 and
  later starts its async loads once the step's own forward is launched, unless the
  step also has synchronous loads, so in the plugin they then wait for that
  forward too; a step with no scheduled tokens has none. The runner
  thread never waits. One wait ahead of the whole load keeps it simple; the
  price is that it does not overlap the tier read. `fence_ms` in
  `[OFFLOAD-LOAD-PROF]` is the wait of a dense load. A DSV4 SLOT load holds its
  staging row through the wait. One row is still correct: a SLOT load that finds
  it taken recomputes, and a save goes on without its sidecar.
- **Failure.** A load whose wait raises reports `failed_loading` and its request
  recomputes (under vLLM with `kv_load_failure_policy` `recompute`; its default,
  `fail`, ends the request with an error). An event that cannot be recorded fails
  every load and save of the step that needs it, of KV and of state, each through
  its own path. It is logged once until a step records one again.
- **On the host.** Wherever a forward kernel may need every CU co-resident, the
  wait belongs on the host: a `wait_event` left pending on a side stream can
  deadlock with it. The in-process LMCache paths cannot rule such a kernel out,
  so they always wait on the host.
- **Not fenced here.** Mooncake Store and `umbp_offload` KV loads unpack on the
  forward's stream, which orders them. So does Muse Spark's SWA tail load, or it
  starts once the last unpack of the request's KV has run there. `lmcache_mp`
  hands the server an event recorded at dispatch, and its native state restore
  waits for the compute stream.
- **Under vLLM.** vLLM (0.24.0 and later) itself gives a freed request's blocks
  back only once the steps in flight have finished, but only if its top-level
  `kv_role` consumes KV. Under a `MultiConnector` whose own role is `kv_producer`
  it does not, though an offload child with `kv_both` still loads, and the child
  cannot see the outer role. So the plugin's in-process loads always wait.

### Failure handling

Every failure degrades to "lose this offload opportunity," never to a hang or a
corrupt write:

- **Save fails** — `_guard` marks the request `done_save` (instead of leaving its
  blocks pinned forever); the request simply isn't persisted this time.
- **Load fails / misses / cannot be fenced** — the worker reports
  `failed_loading`; the scheduler wakes the seq to **recompute** into its
  already-allocated blocks, and `load_failed` lowers the save floor so the
  recomputed `[hbm, lmc)` chunks get stored again rather than being treated as
  already-persisted.
- **PAGE present, SLOT absent/corrupt/incompatible** — stateful load reports
  `failed_loading`; the PAGE prefix is not published. Missing AOS1, CRC failure,
  fingerprint/TP/boundary/size mismatch and malformed storage objects all take
  the same recompute path. Corrupt keys are invalidated before replacement; if
  removal fails, the key stays fenced and cannot be falsely re-committed.
- **SLOT save staging exhausted** — PAGE saving proceeds, but
  a failed `atom.dsv4.checkpoint.save` completion prevents boundary commit.
  Admission never blocks the RPC thread waiting for a row.
- **One TP rank fails a sidecar save** — exact-generation aggregation reports a
  global sidecar failure after every rank is terminal; no logical commit occurs.
- **SLOT GPU completion cannot be confirmed** — the staging row is quarantined
  rather than reused, and the save/load fails closed.
- **Request aborts mid-save** — `should_defer_free` holds the blocks until the
  in-flight save lands (`finished_saving`), so a save never reads freed memory.
- **Lookup server unavailable** — `register_kv_caches` logs a warning and runs
  save-only; loads are simply never offered (lookup returns no hits).

## TP > 1 Notes

- **Every rank answers a lookup, and the shortest hit counts**
  (`cfg.lookup_server_worker_ids = []`). Each rank loads its own KV shard from its
  own pool, and each pool evicts on its own. A prefix that one rank has evicted
  cannot be restored, whatever rank 0 still holds, so one rank that answers 0 makes
  the scheduler recompute. The lookup also pins the chunks and refreshes their LRU
  order on every rank that it asks. `LMCACHE_LOOKUP_SERVER_WORKER_IDS` limits it to
  the ranks it names.
- **Load is all-or-nothing.** If any rank's shard is missing, `_do_load_req`
  reports `failed_loading` and the scheduler recomputes — no half-loaded state.
- **AOS1 is rank-local.** Its key and header contain TP size/rank, and its
  fingerprint also changes with TP geometry. The scheduler commits a boundary
  only when every rank reports sidecar success for the same save generation.

## Key Modules in Depth

`connector.py` (the scheduler/worker orchestration) is covered under
[Architecture](#architecture). The rest of this section details the
**byte-movement stack** — the part that makes ATOM's KV layout work with LMCache —
and the two support files.

### `dense/kv_byte_codec.py` — dense MHA/MLA layout bridge

This is the dense-path bridge. DSV4 does not synthesize this segment list; it
uses the explicit PAGE regions in the next section.

**What LMCache expects — token-major.** Its GPU connectors only accept the clean
NHD/HND family (`KV_2LTD` etc.), i.e. KV indexed roughly as
`[layer, k/v, token, head, head_dim]`, contiguous in `head_dim` then token.
`normalize_kv_and_discover_format` rejects anything else.

**What AITER actually stores — x-packed, head-major, paged.** Per layer
(`bs` = block size, `H` = local KV heads, `D` = head dim, `x = 16 // elem_bytes`,
so `x=16` for fp8 / `x=8` for bf16):

| Tensor | Shape | Notes |
|--------|-------|-------|
| `k_cache` | `(num_blocks, H, D//x, bs, x)` | head-major; `D` split into `D//x` outer × `x` inner, with `bs` between → not token-contiguous |
| `v_cache` | `(num_blocks, H, …, bs, …)` | strided, head-major (exact split is model-dependent) |
| `k_scale`, `v_scale` (fp8) | `(num_blocks, H, bs)` | one fp32 scale per (head, token) in a block |

This is a **persistent HBM storage layout** (not the transient LDS bank "swizzle"),
and is specific to this ATOM AITER path — stock vLLM's `rocm_aiter_fa` uses the
clean token-major `(2,nb,bs,H,D)` that LMCache handles natively.

**How the bridge works — gather/scatter of opaque bytes, no transcode.** The codec
never reinterprets values. A whole *block* of any of those tensors
(`tensor[block_id]`) is contiguous in memory, so one block's KV is just a set of
contiguous byte slices (per layer: K, V, and fp8 scales). The codec gathers the
blocks of an LMCache chunk into a **chunk-major `uint8`** buffer —
`[chunk: seg0 blocks | seg1 blocks | …]` — which LMCache stores as an opaque blob;
on reload it scatters the exact bytes back to the exact block slots. The only
transformation is *which bytes land where* (a paged-block gather into contiguous
chunk order), never the bit pattern — so the round-trip is byte-identical and the
AITER kernel reads back its native layout. LMCache only ever sees a `uint8` array
keyed per chunk; it needs to know nothing about `x`, heads, or paging.

**Three terms that make the rest precise:**

- **segment** — one movable per-layer KV tensor. The codec enumerates, for every
  layer, up to four: `k_cache`, `v_cache`, and (fp8) `k_scale`, `v_scale`. Flattened
  across all layers this is one ordered list — an N-layer fp8 model has `4N`
  segments (`2N` for bf16). The codec is deliberately agnostic to which kind a
  segment is; it only requires a `[num_blocks, …]` tensor whose per-block slice is
  contiguous. `seg_block_bytes = segment[0].numel() × elem_size`.
- **block** — one slot on a segment's dim 0: `segment[block_id]`, a contiguous byte
  run. `bytes_per_block` = Σ `seg_block_bytes` over all segments (one block across
  every layer/tensor).
- **MemoryObj** — LMCache's storage unit for one chunk. ATOM stores one opaque
  `uint8` record with TD shape `(1, nblocks × bytes_per_block)`
  (`nblocks = ceil(tokens / block_size)`). The singleton axis counts the
  indivisible record; the trailing axis holds its original bytes. Both raw KV
  chunks, K3/Qwen state checkpoints and DSV4 AOS1 sidecars use `EC_TD`.
  This format is supported by both LMCache v0.4.5 and the newer release wheel
  and selects the pinned-tensor allocator with one record. `BINARY` is rejected by the mixed allocator;
  `BINARY_BUFFER` selects unpinned byte storage and is not a substitute.
  `fmt` is **not inert**: LocalCPU cleanup uses its record dimension. Accordingly,
  `get_num_tokens()` and `clear()` count opaque records for these objects, not
  covered request tokens. Lookup/retrieve token ranges still come from the token
  database, and the byte codec flattens each object without changing its payload,
  size or key. `metadata.py` defines this record once (`opaque_record_shape`,
  `opaque_record_format`) for every allocation site. `build_lmcache_config()`
  rejects LMCache's token-sliced P2P/PD modes for this layout.
  Internally the bytes remain **segment-major, then block-major**:
  ```
  one MemoryObj  (= 1 chunk = nblocks blocks):
    [ L0.K : blk0 blk1 … blk_{n-1} ]   each blk = seg_block_bytes, raw AITER bytes
    [ L0.V : blk0 … blk_{n-1} ]
    [ L0.kS: blk0 … blk_{n-1} ]        (fp8 only)
    [ L0.vS: blk0 … blk_{n-1} ]        (fp8 only)
    [ L1.K : … ] …                     segments in codec order, all layers
  ```

  e.g. the chunk2 run: `block=32`, `chunk=256` → `nblocks=8`,
  `bytes_per_block=2,095,104` → one MemoryObj = `8 × 2,095,104 = 16,760,832` bytes.

**API & guarantees.** The two entry points are
`gpu_to_chunk_major_device_buffer` (gather) and `chunk_major_device_buffer_to_gpu`
(scatter), both moving scattered GPU blocks ↔ the chunk-major `uint8` staging
buffer described above; the segment list is built once at construction from the
registered `{layer: KVCacheTensor}`. The codec validates the block-id range,
rejects duplicate blocks, and requires a `uint8` device buffer. Both directions
**require** the Triton fused staging kernel — there is no slow Python fallback on
the production path.

### `hybrid/dsv4/{codec,triton_page_slot}.py` — unified DSV4 byte bridge

DSV4 already exposes each movable compressed-KV plane through
`block_regions` and each complete request-state plane through SLOT regions.
`DSV4PageSlotCodec` snapshots both immutable geometries. PAGE regions must be
forward indexed; SLOT regions must be reverse indexed. It creates typed PAGE,
SLOT, or composite checkpoint plans, always in item-major then region-minor
order. `bytes_per_block` is the PAGE width only and deliberately excludes SLOT.
There is no segment-major fallback and no value conversion.

The same two shared `BlockGPUConnector` entry points gather and scatter these
plans. DSV4 PAGE therefore keeps
standard LMCache incremental `store/retrieve` orchestration. PAGE explicitly
excludes compressor state, SWA, DSpark windows, and state-pool ownership.

`hybrid/dsv4/triton_page_slot.py` executes both layouts as raw-`uint8` copies.
Composite checkpoint movement is two ordered launches on the same caller-owned
stream—PAGE specialization first, then SLOT specialization—not one kernel with
a runtime direction branch. The wrappers enqueue only; synchronization and
events remain connector-owned.

The same `hybrid/dsv4/codec.py` also contains `DSV4CheckpointCodec`, which owns
deterministic rank-local keys and AOS1 framing, and `DSV4CheckpointStore`, which
puts/gets the framed object through the PAGE engine's existing
`StorageManager`. Decode fails closed on identity, geometry, size,
reserved-byte, or CRC mismatch, and LMCache object references are released
exactly once.

### `hybrid/dsv4/{connector,policy}.py` — DSV4 orchestration and policy

- **`hybrid/dsv4/connector.py`** owns PAGE-before-SLOT save/load ordering,
  connector-owned SLOT temp rows, checkpoint-store calls, completion reporting,
  and fail-closed recovery.
- **`hybrid/dsv4/policy.py`** owns physical/virtual geometry, the independent
  PAGE chunk and SLOT checkpoint grids, prefix hashes, layout fingerprint, and
  the bounded committed-checkpoint index. It also owns nonblocking temp-row
  admission and quarantines rows whose GPU completion cannot be proven.

### `dense/triton_kv_staging.py` — dense fused chunk-major pack/unpack

The dense fast path used by `DenseKVByteCodec`. Two JIT kernels (`_pack_chunk_major_kernel`,
`_unpack_chunk_major_kernel`) move every `(chunk, segment)` tile in **one launch**
instead of thousands of per-block copies.

- **Grid** — `(num_chunks × num_segments, ceil(max_tile_bytes / 1024))`: one
  program per `(chunk, segment)` per 1 KiB tile.
- **Gather/scatter** — each program resolves `block_ids[block_offset + local_block]`
  to a physical block, then byte-copies through `uint8` pointers. Operating on raw
  bytes side-steps ROCm's fp8 indexed-copy kernels entirely.
- **`_build_meta`** — precomputes segment base pointers, per-segment prefix bytes,
  and per-chunk block/byte offsets as device int64 tensors, so the kernel does
  pure address arithmetic. Also validates `device_buf` size and `block_ids` length.

### `_block_gpu_connector.py` — the LMCache `GPUConnectorInterface`

The adapter LMCache's `engine.store()` / `engine.retrieve()` actually call. It
turns LMCache's *token ranges* into ATOM *block ranges* and drives bounded
staging. Dense and DSV4 instantiate this shared adapter directly.

- **Range → blocks** — `_range_block_ids` maps a chunk's `[start, end)` tokens to
  `block_ids[start//bs : ceil(end/bs)]`, enforcing block-aligned starts.
- **Bounded, pipelined staging** — `_iter_transfer_groups` packs chunks into
  groups capped by `OFFLOAD_GPU_STAGING_CHUNKS`; `_run_staged_pipeline` runs each
  group through a two-stage, event-synced pipeline (pack stream ↔ copy stream) so
  packing the next group overlaps copying the current one.
- **save vs load** — `batched_from_gpu` = pack(Triton) → copy-to-MemoryObj;
  `batched_to_gpu` = copy-from-MemoryObj → unpack(Triton). `batched_from_gpu`
  takes a keyword-only `producer_event`; LMCache forwards `store(**kwargs)` to
  it, which is the one cross-repo assumption the dense save fence rests on
  (a store that reaches the connector without the event reports
  `producer_fenced=0`). State is thread-local,
  so the load and save executors own **separate** staging buffers (see the HBM
  formula under [Save / Load Data Flow](#save--load-data-flow)).

### `atom_lmcache_staging.py` — staging primitives

Small but load-bearing. `_ThreadTransferState` lazily creates, per thread, the two
CUDA streams (`pack_stream`, `copy_stream`) and a `_StagingBuffer` holding the
device tensor plus `ready`/`free` CUDA events that gate the pipeline hand-off.
The `OFFLOAD_*` knobs are parsed in `atom/utils/envs.py` like every other ATOM
env var. This per-thread isolation is exactly why load and save never contend.

### `config.py` & `metadata.py` — wiring and descriptors

- **`config.py`** — `build_lmcache_config()` reads `LMCACHE_*` env, forces
  `use_gds=False` (cufile hangs without NVMe-GDS hardware), and lets every rank
  answer a lookup unless `lookup_server_worker_ids` is set.
  `build_lmcache_metadata()` fills `kv_shape` from `hf_config` and pins a
  shared `engine_id` so the scheduler's lookup client and the workers' lookup
  servers derive the **same** ZMQ socket path, one per server
  (`server_instance_id`) and DP rank.
- **`metadata.py`** — `ATOMRawBytesLMCacheMetadata` overrides LMCache's allocation
  to hand out opaque `uint8` MemoryObjs (`get_shapes` returns the record shape
  `(1, nblocks × bytes_per_block)`) and asserts
  `chunk_size % virtual_block_size == 0`. The
  dataclasses `LoadSpec` / `SaveSpec` / `LMCacheReqMeta` / `LMCacheOffloadMetadata`
  are the per-request descriptors that travel scheduler → worker each step.

## Relationship to LMCache: reuse vs. override

This connector is **thin** — it reuses LMCache's storage engine wholesale and
overrides only the two seams where ATOM's KV layout is incompatible. We did **not**
fork LMCache. The single integration point is
`LMCacheEngineBuilder.get_or_create(id, config, metadata, gpu_connector, …)`: we
pass our own `metadata` and `gpu_connector` and otherwise let LMCache run.

### 1. Reused as-is (not reimplemented)

| LMCache module / class | How we use it |
|---|---|
| `lmcache.v1.config.LMCacheEngineConfig` | `from_env()` builds config from `LMCACHE_*` (`config.py`) |
| `lmcache.v1.metadata.LMCacheMetadata` | base metadata, then wrapped (see below) |
| `lmcache.v1.cache_engine.LMCacheEngineBuilder` | `get_or_create()` builds the engine; we call `engine.store()` / `engine.retrieve()` / `engine.lookup_unpin()` / `post_init()` |
| `lmcache.v1.memory_management.MemoryFormat` | `EC_TD`, fed to `engine.fmt` (one opaque record) |
| `lmcache.v1.lookup_client.factory.LookupClientFactory` | `create_lookup_server()` (worker) / `create_lookup_client()` (scheduler); client `.lookup()` / `.clear_lookup_status()` |

**Core idea:** LMCache is used as a *storage-orchestration engine*. Chunking, key
generation, lookup pins, CPU/NVMe put/get, and eviction are all left to it — one
`engine.store()` in, one `engine.retrieve()` out.

### 2. What we override / hook (the parts we had to write)

These are the only places we diverge from stock LMCache. **If you port to a new
LMCache version, these are what to re-check.**

| Ours | Replaces (LMCache default) | Why it must change | How it's wired / what changed |
|---|---|---|---|
| **`BlockGPUConnector`** | LMCache's stock vLLM `GPUConnectorInterface` (the GPU↔MemoryObj mover) | The stock connectors only emit **token-major** KV (`KV_2LTD` etc.) via `normalize_kv_and_discover_format`, which rejects ATOM's x-packed head-major AITER layout | Passed as the `gpu_connector` arg to `get_or_create`. LMCache's engine calls our `batched_from_gpu` / `batched_to_gpu` instead of its own. **This is the main hook.** |
| **`ATOMRawBytesLMCacheMetadata`** | `LMCacheMetadata`'s allocation shape/dtype | MemoryObjs must be allocated as **opaque `uint8` blobs** (`nblocks × bytes_per_block`), not typed KV tensors | Wraps the base metadata and overrides `get_shapes()` / `get_dtypes()` / `get_num_groups()`; passed as `meta` to `get_or_create` |
| **`DenseKVByteCodec`** | *(nothing — new component)* | LMCache has no concept of AITER's paged x-packed byte layout | Owned by `BlockGPUConnector`; does the actual block-byte gather/scatter via Triton |
| **`DSV4PageSlotCodec`** | *(DSV4-specific component)* | DSV4 PAGE is explicit forward-indexed `block_regions`; SLOT is complete reverse-indexed request state | Selected at DSV4 registration. One codec builds both copy-plan types, but PAGE and SLOT remain separate storage objects with separate cadences |
| **`DSV4CheckpointCodec` / `DSV4CheckpointStore`** | *(separate request-state checkpoint)* | Request state is one boundary snapshot, not token-chunked PAGE data | AOS1 uses the engine's `StorageManager` directly; it does not replace or fork `LMCacheEngine.store/retrieve` |
| `engine.fmt = opaque_record_format()` (`EC_TD`) + `post_init()` | the format LMCache would pick for allocation | Each opaque uint8 blob has shape `(1, nbytes)` so allocator and cleanup share a valid record dimension; token coverage comes from the token database | `_offload_common.py` `build_offload_engine`; the record itself is defined in `metadata.py` |
| `get_or_create(…, lambda t,s: None, lambda o,s: o)` | LMCache's trailing token-processing / output-transform callbacks | We don't use LMCache's token-shaping hooks — our codec moves raw bytes | Passed as no-op / identity callables |
| `cfg.use_gds = False` | LMCache may enable cufile GDS | cufile init hangs without NVMe-GDS hardware here | `config.py` |
| `StateByteCodec.touch` | `LocalCPUBackend.touch_cache()` after `contains(pin=True)` | A pin needs a paired unpin, and `keys_in_request` belongs to the concurrent KV lookup | `cache_policy.update_on_hit(key, hot_cache)` under `cpu_lock`, resolved once at bind; if one is missing it warns and touches only confirm presence |

### 3. Fully delegated to LMCache (we never touch the implementation)

Driven only indirectly through `engine.store()` / `engine.retrieve()`:

- **StorageManager** — CPU (L2) / NVMe (L3) put/get and capacity management
- **ChunkedTokenDatabase** — token → configured `LMCACHE_CHUNK_SIZE` PAGE key generation / hashing
- **LocalCPUBackend / LocalDiskBackend** — the two storage tiers
- **lookup pins + ZMQ LookupServer/Client transport** — cross-process hit query (we call only the factory and client methods, never the implementation)
- **eviction** — the cache replacement policy

## Configuration

LMCache is driven by `LMCACHE_*` env, exactly like the vLLM recipe:

| Env | Purpose |
|-----|---------|
| `LMCACHE_LOCAL_CPU` | Enable the CPU hot-cache tier. Set `False` for NVMe-only storage. |
| `LMCACHE_MAX_LOCAL_CPU_SIZE` | CPU hot-cache/staging allocator size, GiB. This must remain greater than zero for NVMe I/O even when `LMCACHE_LOCAL_CPU=False`. |
| `LMCACHE_CHUNK_SIZE=256` | LMCache chunk size (must be a multiple of ATOM block size). |
| `LMCACHE_LOCAL_DISK` | NVMe (L3) tier path; omit together with disk size to disable. |
| `LMCACHE_MAX_LOCAL_DISK_SIZE` | NVMe tier size, GiB; must be greater than zero when a disk path is set. |

NVMe uses LMCache's host-mediated POSIX path, not GDS: HBM is staged through
the CPU allocator before `LocalDiskBackend` writes or reads the NVMe files. At
startup each worker logs the realized backend list and capacities; a configured
disk tier fails startup if `LocalDiskBackend` was not actually created.

Connector-specific tuning (env):

| Env | Default | Purpose |
|-----|:-------:|---------|
| `OFFLOAD_MIN_LOAD_TOKENS` | 8192 | Don't reload a hit smaller than this; recompute is cheaper. |
| `OFFLOAD_COPY_WORKERS` | 1 | SAVE daemon threads. |
| `OFFLOAD_LOAD_WORKERS` | 1 | LOAD daemon threads. One is enough until the CPU tier serves real traffic; past that, requests park inside `retrieve` and the scheduler admits fewer of them. Each thread costs one more `gpu_staging_buffer_bytes` per rank. |
| `OFFLOAD_MAX_PENDING_SAVES` | `max(2, 2 × OFFLOAD_COPY_WORKERS)`, × `pipeline_parallel_size` on Kimi-K3's connector | Positive integer bound on total admitted worker saves (running + queued), acquired before SLOT snapshot or executor submission. |
| `OFFLOAD_MAX_FAILED_SAVE_RETRIES` | 3 | Retries of one request's failed chunked save since its last stored save before the save is dropped and the request's blocks are released without it; 0 drops at the first failure. |
| `OFFLOAD_GPU_STAGING_CHUNKS` | 48 MiB worth, clamped to `[2, 64]` | Chunks per bounded GPU staging buffer. Unset, the count is derived from a byte target so geometries with different bytes-per-chunk get the same buffer size. Sizes **each** buffer — load and save own separate ones, so resident HBM ≈ `(OFFLOAD_LOAD_WORKERS + OFFLOAD_COPY_WORKERS) × chunks × chunk_bytes`. |
| `OFFLOAD_GPU_STAGING_MAX_BYTES` | — (48 MiB for `mooncake_store`) | Hard cap on staging bytes (clamps the chunk count). |
| `OFFLOAD_RELEASE_GPU_STAGING_AFTER_TRANSFER` | 0 | Free the staging buffer after each transfer (lower idle HBM, higher churn). |
| `OFFLOAD_SLOT_STAGING_SLOTS` | 1 | DSV4 only: number of persistent full-SLOT GPU staging rows. Must be at least 1; HBM cost is this value × `slot_bytes`. |
| `OFFLOAD_PUBLICATION_TIMEOUT_S` | 5.0 | Finite, nonnegative maximum wait after PAGE or AOS1 submission for session visibility. `0` performs exactly one immediate probe. |
| `OFFLOAD_PUBLICATION_POLL_INTERVAL_S` | 0.01 | Finite, positive sleep interval between visibility probes; prevents busy-spinning. |
| `OFFLOAD_COMMITTED_SIDECAR_CAPACITY` | 65536 | Positive integer bound for scheduler-session AOS1 commit discovery. Oldest commits are evicted first. |
| `ATOM_STORE_ASYNC_RENEW` | 0 | Mooncake Store only: renew a load's read leases on the bounded renewal executor instead of blocking the scheduler. A finished renewal, a timeout, an error, a cancelled renewal, a rejected submission (full executor) or a renewal still stuck from an earlier load all dispatch the get as the synchronous path does; a renewal already queued behind a hung RPC stays parked until its own 1 s timeout. A state tier (Kimi-K3) keeps it off, with a warning: a parked renewal would hold the KV leg while the state leg lands. |
| `ATOM_STORE_COEVICT_ORPHANS` | 0 | Mooncake Store only: lookups probe without a lease, lease only the hit's chunks, and remove the rank objects past a truncated hit once its hole was seen 35 s (see the lookup bullet). Needs the `batch_probe_key` and `batch_remove` bindings. |
| `ATOM_STORE_STATE_DROP_SUPERSEDED` | 0 | Mooncake Store state tier only: retire and remove (non-force) the state image a request resumed from once the Store is known to have a newer image of its prompt: a store or load of it landed in the last 5 s, or every worker found it when asked. A request that ran longer asks for the newest of its images when it is released, without a read lease (`batch_probe_key`), so that the Store's eviction order stays as it was; unanswered, or with that image gone, the old one stays. The Store may still evict the newer image between the answer and the next turn, which then resumes from an older one or recomputes. A next turn whose prompt no longer contains the newer image's prefix, because the client dropped or rewrote earlier turns, could have used only the old image, and recomputes. Shared prefixes stay. The removal goes out once, about 11 s after the image is retired, past the 10 s read lease its last reader may hold (`--default_kv_lease_ttl=10000`; under a longer one it is refused). With more than one DP rank on the namespace it needs `ATOM_DP_SESSION_AFFINITY=1` and is off, with a warning, without it. Affinity keeps a conversation on one rank only if its requests carry `X-Dynamo-Session-ID`, `X-Session-ID` or `X-Correlation-ID` (`dp_session_id` over gRPC); others are balanced as usual and may move between ranks. An image another rank still wants may go; its load then fails and the request recomputes, and never reads wrong bytes. Servers of the same model and layout on one Store master share the namespace too, and nothing detects that. Needs the `batch_probe_key` and `batch_remove` bindings. |
| `OFFLOAD_PROFILE` | 0 | Emit `[OFFLOAD-SAVE-PROF]` / `[OFFLOAD-LOAD-PROF]` records with transfer counts, fast-path evidence, and outer store/retrieve wall time. |

Pinned-host asynchronous copies and one batched PAGE block-ID upload per
transfer are the built-in `BlockGPUConnector` fast path; there are no feature
flags for these two pieces. Both the Dense codec and the DSV4/M3 PAGE codec
implement the prepared-ID API. A future codec or direction without that API
still falls back safely to per-group ID preparation and blocking host copies.

`kv_transfer_config` may also override any LMCache field via a
`"lmcache.<field>": value` extra. The actual connector extra
`"slot_sidecar_staging_slots": N` overrides `OFFLOAD_SLOT_STAGING_SLOTS`, and
`"committed_sidecar_index_capacity": N` overrides
`OFFLOAD_COMMITTED_SIDECAR_CAPACITY`. `"max_pending_saves": N` overrides
`OFFLOAD_MAX_PENDING_SAVES`. All apply only to that connector.

AOS1 follows the engine's location policy exactly. Submission passes
`store_location` to `StorageManager.batched_put`; discovery searches only
`retrieve_locations`, and reads target the backend location returned by that
search. The local-CPU allocator is therefore not an implicit readable cache tier
when, for example, policy allows only `LocalDiskBackend`.

## How to Run

LMCache must be built from source for ROCm first — see
[the recipe](../../../recipes/atom_vllm/LMCache-KV-Cache-Offload.md) Step 2.

```bash
export LMCACHE_LOCAL_CPU=True
export LMCACHE_MAX_LOCAL_CPU_SIZE=200          # GiB CPU tier
export LMCACHE_CHUNK_SIZE=256
export OFFLOAD_SLOT_STAGING_SLOTS=1            # required full-SLOT staging
# Optional NVMe L3 tier:
# export LMCACHE_LOCAL_DISK=/nvme/lmcache
# export LMCACHE_MAX_LOCAL_DISK_SIZE=2000

# For an NVMe-backed tier without a CPU hot cache, use:
# export LMCACHE_LOCAL_CPU=False
# export LMCACHE_MAX_LOCAL_CPU_SIZE=8           # required host staging pool
# export LMCACHE_LOCAL_DISK=/nvme/lmcache
# export LMCACHE_MAX_LOCAL_DISK_SIZE=2000

python -m atom.entrypoints.openai_server \
  --model /path/to/model \
  --kv_cache_dtype fp8 \
  --block-size 16 \
  -tp 2 \
  --kv-transfer-config '{"kv_connector":"lmcache_offload","kv_role":"offload"}'
```

`ATOM_KV_OFFLOAD` enables the same connector without taking
`--kv-transfer-config`, so a launcher that owns that flag for P/D transfer can
still add offload. `lmcache` selects `lmcache_offload` and `lmcache_mp` the
standalone-server `lmcache_mp`, both with `kv_role: offload`.
`ATOM_KV_OFFLOAD_EXTRA_CONFIG` (a JSON object) becomes the connector's
`kv_connector_extra_config`, e.g. `lmcache.chunk_size` or `lmcache.mp.port`.
With a P/D connector in `--kv-transfer-config`, both run behind a `multi`
connector:

```bash
ATOM_KV_OFFLOAD=lmcache python -m atom.entrypoints.openai_server ...
ATOM_KV_OFFLOAD=lmcache_mp ATOM_KV_OFFLOAD_EXTRA_CONFIG='{"lmcache.mp.port":5555}' \
  python -m atom.entrypoints.openai_server ...
# with P/D: --kv-transfer-config '{"kv_connector":"mooncake",...}' plus ATOM_KV_OFFLOAD=lmcache
```

Standalone DSV4 LMCache offload supports both FP8 and FP4 indexer layouts.
FP4 PAGE objects include the packed data and separate e8m0 scale regions for
every CSA layer. FP4 remains unsupported with PD connectors such as Mooncake
or Moriio. Pipeline parallelism greater than one is also rejected; TP stores
one PAGE shard and one AOS1 sidecar per rank.

### NVMe-only standalone example

Use the following configuration to keep reusable KV on NVMe without retaining
it in the LMCache CPU hot-cache tier. `LMCACHE_MAX_LOCAL_CPU_SIZE` must still be
positive because the POSIX disk backend stages data through host memory.

Start the server in terminal 1:

```bash
export MODEL_PATH=/path/to/model
export NVME_CACHE_DIR=/mnt/nvme/lmcache
export SERVER_LOG=/tmp/atom-lmcache-nvme.log

mkdir -p "${NVME_CACHE_DIR}"
export PYTHONHASHSEED=0
export LMCACHE_LOCAL_CPU=False
export LMCACHE_MAX_LOCAL_CPU_SIZE=8
export LMCACHE_LOCAL_DISK="${NVME_CACHE_DIR}"
export LMCACHE_MAX_LOCAL_DISK_SIZE=200
export LMCACHE_CHUNK_SIZE=256
export LMCACHE_USE_GDS=False
export OFFLOAD_MIN_LOAD_TOKENS=0

python -m atom.entrypoints.openai_server \
  --model "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --server-port 8000 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --kv_cache_dtype fp8 \
  --block-size 16 \
  --max-model-len 8192 \
  --no-enable_prefix_caching \
  --kv-transfer-config '{"kv_connector":"lmcache_offload","kv_role":"offload"}' \
  2>&1 | tee "${SERVER_LOG}"
```

`LMCACHE_CHUNK_SIZE` must be divisible by `--block-size`. Native prefix caching
is disabled above so repeated requests demonstrate LMCache retrieval rather than
an HBM prefix-cache hit. It may remain enabled in production if both tiers are
desired. `OFFLOAD_MIN_LOAD_TOKENS=0` makes short validation prompts eligible for
reload; tune it upward in production when recomputing small prefixes is cheaper.

In terminal 2, wait for readiness and send requests normally:

```bash
export MODEL_PATH=/path/to/model
export NVME_CACHE_DIR=/mnt/nvme/lmcache
export SERVER_LOG=/tmp/atom-lmcache-nvme.log

curl -sf http://127.0.0.1:8000/v1/models

curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL_PATH}\",\"prompt\":\"Repeat a sufficiently long prompt here...\",\"max_tokens\":32,\"temperature\":0}"
```

Send the same prompt again to exercise the NVMe reload path, then confirm the
realized backend topology and store/retrieve operations:

```bash
grep -E 'storage: backends|Stored [1-9]|Retrieved [1-9]|OFFLOAD-(LOAD|SAVE)-PROF' \
  "${SERVER_LOG}"
find "${NVME_CACHE_DIR}" -name '*.pt' -type f | wc -l
```

For a GSM8K validation, run the evaluator twice against the same live server.
The first pass populates NVMe and the second pass reuses the same prompt KV:

```bash
export OPENAI_API_KEY=dummy

lm_eval \
  --model local-completions \
  --model_args "model=${MODEL_PATH},base_url=http://127.0.0.1:8000/v1/completions,tokenizer=${MODEL_PATH},tokenized_requests=False,max_length=4096,num_concurrent=32,max_retries=3,trust_remote_code=True" \
  --tasks gsm8k \
  --num_fewshot 5 \
  --batch_size 1 \
  --output_path /tmp/gsm8k-pass1 \
  --log_samples
```

To require physical disk reads rather than Linux file-page-cache hits during a
controlled test, evict only this cache directory between passes. Do not drop the
host's global page cache:

```bash
python - "${NVME_CACHE_DIR}" <<'PY'
import os
import sys
from pathlib import Path

files = list(Path(sys.argv[1]).rglob("*.pt"))
for path in files:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
print(f"evicted file pages for {len(files)} LMCache chunks")
PY

lm_eval \
  --model local-completions \
  --model_args "model=${MODEL_PATH},base_url=http://127.0.0.1:8000/v1/completions,tokenizer=${MODEL_PATH},tokenized_requests=False,max_length=4096,num_concurrent=32,max_retries=3,trust_remote_code=True" \
  --tasks gsm8k \
  --num_fewshot 5 \
  --batch_size 1 \
  --output_path /tmp/gsm8k-pass2 \
  --log_samples
```

`kv_role` selects direction: `offload` (default, save + load), `kv_producer`
(save only), `kv_consumer` (load only), `kv_both`.

Send requests normally to `/v1/completions` or `/v1/chat/completions` on the
server's API port — offload is transparent to the client; reused prefixes are
served from CPU/NVMe instead of being recomputed.

## Observability and Troubleshooting

Stateful registration emits one bounded summary per rank:

```text
LMCache offload PAGE+SLOT registered rank=...
page_bytes_per_block=... slot_bytes=...
slot_staging_slots=... fingerprint=<12-hex-prefix>
```

The fingerprint is deliberately truncated and no token content, sidecar
payload, canonical key, or model data is logged. Each SLOT operation emits one
terminal message distinguishing `SLOT sidecar save published` from
`SLOT sidecar save failed`, and `SLOT sidecar load restored` from
`SLOT sidecar load failed`. “Published” means the submitted object became
visible through LMCache `contains` within the bounded policy; it does not claim
a durable backend flush. PAGE transfer diagnostics remain opt-in with
`OFFLOAD_PROFILE=1` via `[OFFLOAD-SAVE-PROF]` and `[OFFLOAD-LOAD-PROF]`.
These records report payload/group counts, whether batched IDs and asynchronous
host copies actually ran, and outer store/retrieve wall time; a dense load's also
its wait for the [producer fence](#producer-fence-for-loads), `fence_ms`. Other
connector phase and GPU-event timings are not collected.

Common diagnostics:

- **No PAGE+SLOT registration line:** the model did not expose DSV4
  `block_regions`, or startup rejected incomplete PAGE/SLOT geometry, PP, or
  an invalid staging count. Treat startup exceptions as
  configuration errors; do not force PAGE-only stateful operation.
- **`SLOT sidecar load failed` with `reason=sidecar_unavailable`:** PAGE was
  loaded, but the tier has evicted the boundary's sidecar, or the sidecar failed
  validation and was dropped. Recompute is the correct outcome. (A boundary whose
  sidecar save failed, or that an earlier scheduler stored, is not offered for a
  load at all: version-1 discovery is session-local.)
- **Fingerprint, TP, boundary, payload-size, or CRC failure:** the log does not
  name the failed check; the load ends with `reason=sidecar_unavailable`, as
  above. The object is stale, from different geometry/rank, truncated, or
  corrupt. Start a fresh cache generation; do not bypass validation.
- **`SLOT sidecar load failed` with `reason=staging_or_submission`, or `SLOT
  sidecar save failed` with `reason=operation error_type=RuntimeError`:** no
  full-SLOT row was free. PAGE save can still succeed, but no sidecar commit
  occurs; load recomputes. Increase `OFFLOAD_SLOT_STAGING_SLOTS` only after
  accounting for `slot_bytes × staging_slots` HBM. Both lines have other causes:
  the load's executor refused the load (`failed to submit load`), or the save's
  snapshot copy failed or its PAGE store raised a `RuntimeError`.
- **`reason=stateful_nonzero_hbm_floor` in debug load-skip logs:** version 1
  intentionally skips a stateful LMCache load when allocation found a partial
  HBM prefix. This is a correctness guard, not a storage miss.
- **`SLOT sidecar save skipped ... reason=earlier_save_in_flight`:** the prompt
  ends on a SLOT boundary, but an earlier SLOT of the request was still being
  saved when the request's first forward past the prompt was scheduled, so this
  one is not stored. A later request over that prompt restores an earlier
  boundary.
- **PAGE saved but no logical sidecar commit at TP>1:** inspect every rank's
  sidecar terminal log for the same boundary. One failed rank makes the global
  exact-generation result a failure.
- **Configured NVMe but no `LocalDiskBackend`:** startup is expected to fail.
  Verify both disk path/size and a positive local-CPU staging capacity, even
  with `LMCACHE_LOCAL_CPU=False`.

## Cache Compatibility and Migration

PAGE keys now use a deterministic model-name namespace containing an explicit
ATOM PAGE layout version plus a config fingerprint. The fingerprint covers
PAGE mode, KV/index dtype, the actual DSV4 `kv_head_dim` and `index_head_dim`,
model/compression geometry, block/chunk, TP/DCP, and speculative configuration.
Version 2 also binds the corrected virtual-DCP block mapping. Version 4 stores
every LMCache object as one opaque `EC_TD` `(1, nbytes)` record. Scheduler and
workers derive the same namespace; `worker_id` remains the rank-local
`CacheEngineKey` dimension. Semantic PAGE packing changes must bump
`PAGE_LAYOUT_VERSION`.

Earlier unnamespaced or differently namespaced PAGE objects are intentionally
unreachable and cannot authorize current AOS1 state. AOS1 fingerprints and keys
also bind the PAGE namespace. The current PAGE payload is block-then-region
page-major and is not byte-compatible with experimental segment-major objects;
AOS1 is not compatible with old AOB1/bundle formats. There is no fallback
decoder. A fresh disk directory is optional for cleanup/capacity reclamation,
not correctness.

Dense `DenseKVByteCodec` objects remain valid only under their matching
fingerprinted namespace. Model/layout, dtype, compression, slot geometry, or
parallel/speculation changes derive a different namespace instead of colliding
with previous bytes.

## Benchmarks

Two complementary benchmark families were used to validate offload. They measure
different things — keep them separate when reading results.

| | **CI agentic-coding** | **LMBenchmark CxS** |
|---|---|---|
| Tool | AIPerf (`aiperf profile`) | LMBenchmark `multi-round-qa.py` |
| Scenario | `inferencex-agentx-mvp`, real traces (`semianalysis_cc_traces_*_256k`) | multi-round QA over fixed docs (32K/64K/128K) |
| Prefix reuse | multi-turn trace context (~97% prefix hit) | fixed source files reused across rounds (`-c`/`-s`) |
| Shape | ISL ~100K / OSL ~500 (long-in, short-out) | per-case `ctx:c:s`, `--num-rounds 2` |
| Headline metric | throughput, TTFT p50, E2E p50, valid requests | per-round / follow-up TTFT speedup, Retrieve/Store counts |
| Compares | ATOM baseline vs offload, then vs vLLM | baseline vs CPU reload (same engine) |

### Mechanism microbench (the core evidence)

Isolated reload-vs-recompute TTFT — proves the reload itself wins on MI325X:

| Path | recompute | CPU reload | NVMe reload |
|------|----------:|-----------:|------------:|
| vLLM + LMCache | 2.50s | 0.32s (7.8×) | 0.46s (5.4×) |
| ATOM standalone (tuned) | 2.50s | **0.37s (6.8×)** | — |

### CI agentic-coding, current-code fullset run

AIPerf agentic fullset on the current connector (Triton-fused bounded staging,
`OFFLOAD_GPU_STAGING_CHUNKS=2`), MiniMax-M2.5-MXFP4, TP=1, `util=0.95`,
`conc=16`, `block=32`, 30 min. The ATOM offload column is the chunk2 run; the
ATOM baseline and the two vLLM columns are from separate runs and serve as
reference (see caveat below):

These measurements predate the DSV4 PAGE+AOS1 path and validate the dense
raw-byte connector only. `MXFP4` here describes model weights; it is not
performance evidence for the DSV4 FP4 indexer offload path.

| metric | vLLM none | ATOM baseline | vLLM LMCache | ATOM offload (chunk2) |
|--------|----------:|--------------:|-------------:|----------------------:|
| valid requests | 141 | 160 | 296 | **394** |
| total throughput (tok/s) | 7,879 | 9,043 | 16,596 | **22,317** |
| TTFT p50 | 79.7s | 75.1s | 24.1s | **20.1s** |
| E2E p50 | 123.7s | 110.9s | 54.3s | **39.6s** |

Against the ATOM baseline this is **~2.5× throughput** and **~3.7× faster TTFT
p50** — confirming ATOM CPU reload works end-to-end.

> **Comparison caveat.** The chunk2 offload run is offload-only; its baseline is a
> separate run with a slightly different prefix-hit structure (96.1% vs 94.2%), so
> the ratios are indicative, not bit-equivalent A/B. Also, `OFFLOAD_GPU_STAGING_CHUNKS=2`
> is a **low-HBM-pressure sanity config, not the throughput-optimal default**: it
> fragments a 16K-token store into up to 32 transfer groups and a long load into
> hundreds (save effective ~2.74 GiB/s p50). Larger staging is faster but uses
> more idle HBM; tune per deployment.

Exact run configuration (so the numbers reproduce):

| Knob | Value | Note |
|------|-------|------|
| model | MiniMax-M2.5-MXFP4 | |
| `kv_cache_dtype` | `fp8` | with per-block k/v scales |
| `-tp` | 1 | |
| `--block-size` | 32 | ATOM KV block |
| `LMCACHE_CHUNK_SIZE` | **256** | chunk / block = **8** (must divide evenly) |
| `--max-model-len` | 196608 | |
| `--max-num-batched-tokens` | 16384 | |
| `--attn-prefill-chunk-size` | 16384 | chunked prefill on |
| `--max-num-seqs` / concurrency | 16 | |
| `--gpu-memory-utilization` | 0.95 | tight HBM → forces eviction → exercises reload |
| `LMCACHE_MAX_LOCAL_CPU_SIZE` | 312.5 | GiB per rank |
| `OFFLOAD_MIN_LOAD_TOKENS` | 8192 | |
| `OFFLOAD_GPU_STAGING_CHUNKS` | **2** | pinned; equals the byte-derived default for this geometry |
| prefix cache | on | |

The LMBenchmark CxS runs use the same `LMCACHE_CHUNK_SIZE=256` / `block-size=32`;
they vary only the per-case context length (32K/64K/128K) and the `-c`/`-s` reuse
factors. Vary `LMCACHE_CHUNK_SIZE` and `--block-size` together — their ratio must
stay an integer (see [Correctness invariants](#correctness-fp8--failure-handling)).

> **Validity gotchas.** An earlier agentic-coding run was **voided**: AIPerf sends
> `max_completion_tokens`, which the old ATOM API ignored and fell back to
> `DEFAULT_MAX_TOKENS=8192`, so every request over-generated to ~8K tokens. The
> table above is from the corrected rerun (API honors `max_completion_tokens`,
> returns HTTP 400 on context overflow). Always confirm `OSL mismatch = 0`.
> Likewise, never use saturated fixed-shape throughput as an offload verdict —
> use long-in/short-out + tight HBM + reusable prefix, and check the
> `OFFLOAD-LOAD-PROF` / `OFFLOAD-SAVE-PROF` counters to confirm reloads actually
> happened (`OFFLOAD_PROFILE=1`).

### Launch (A/B harness)

Both benchmarks restart the server per variant/case (and scrub `/dev/shm` +
`ipcrm` between runs — stale LMCache CPU pools and IPC segments otherwise leak
across runs). Reference A/B scripts live in the `009-kv-off-llmcache` project
workspace under `scripts/`; the essential commands are:

**CI agentic-coding** — ATOM server (offload variant) + AIPerf client:

```bash
# server: same as "How to Run", plus profiling + agentic tuning
export LMCACHE_LOCAL_CPU=True LMCACHE_MAX_LOCAL_CPU_SIZE=312.5 LMCACHE_CHUNK_SIZE=256
OFFLOAD_PROFILE=1 OFFLOAD_MIN_LOAD_TOKENS=8192 \
OFFLOAD_GPU_STAGING_CHUNKS=2 \
python -m atom.entrypoints.openai_server \
  --model /path/to/MiniMax-M2.5-MXFP4 -tp 1 --kv_cache_dtype fp8 --trust-remote-code \
  --enable_prefix_caching --enable_chunked_prefill --attn-prefill-chunk-size 16384 \
  --max-num-batched-tokens 16384 --block-size 32 --max-num-seqs 16 \
  --max-model-len 196608 --gpu-memory-utilization 0.95 \
  --kv-transfer-config '{"kv_connector":"lmcache_offload","kv_role":"offload"}'
  # baseline variant: drop the --kv-transfer-config line

# client
aiperf profile --scenario inferencex-agentx-mvp \
  --url http://127.0.0.1:8000 --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model <MODEL> --concurrency 16 --benchmark-duration 1800 --random-seed 42 \
  --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --use-server-token-count --tokenizer-trust-remote-code --num-dataset-entries 472 \
  --public-dataset semianalysis_cc_traces_weka_with_subagents_256k
```

**LMBenchmark CxS** — server as above, then the multi-round client per case:

```bash
cd LMBenchmark/real-multi-round-qa
python3 multi-round-qa.py \
  -c <ctx_reuse> -s <sys_reuse> \
  --src-dir <DATA>/<ctx> --num-rounds 2 --answer-len 20 --timeout 900 \
  --model <MODEL> --base-url http://127.0.0.1:8000 \
  --src-files <fixed_files> --output <out>.json
# cases swept: 32k:2:2  64k:2:4  128k:2:2  (ctx:c:s)
```

## Testing

| Test | Covers |
|------|--------|
| [`tests/test_dsv4_page_slot_codec.py`](../../../tests/test_dsv4_page_slot_codec.py) | Unified PAGE/SLOT plan layout, section offsets, forward/reverse addressing, and validation. |
| [`tests/test_dsv4_checkpoint_codec.py`](../../../tests/test_dsv4_checkpoint_codec.py) | AOS1 round trip, deterministic rank-local key, identity checks, and CRC rejection. |
| [`tests/test_dsv4_checkpoint_format.py`](../../../tests/test_dsv4_checkpoint_format.py), [`tests/test_dsv4_checkpoint_store.py`](../../../tests/test_dsv4_checkpoint_store.py) | Detailed AOS1 framing/corruption validation and LMCache StorageManager ownership. |
| [`tests/test_dsv4_staging_admission.py`](../../../tests/test_dsv4_staging_admission.py), [`tests/test_dsv4_policy.py`](../../../tests/test_dsv4_policy.py) | Bounded temp-row ownership/quarantine and checkpoint-grid policy. |
| [`tests/test_dsv4_page_slot_triton.py`](../../../tests/test_dsv4_page_slot_triton.py) | PAGE-then-SLOT launch order on one stream and enqueue-only wrappers; the GPU round trips are in [`tests/gpu/test_dsv4_page_slot_triton.py`](../../../tests/gpu/test_dsv4_page_slot_triton.py). |
| [`tests/test_lmcache_offload_config.py`](../../../tests/test_lmcache_offload_config.py) | Stable PAGE namespace derivation, geometry/version separation, and scheduler/worker metadata parity. |
| [`tests/test_lmcache_offload_v4_page_slot.py`](../../../tests/test_lmcache_offload_v4_page_slot.py) | PAGE-before-SLOT save, PAGE-then-SLOT load, missing/corrupt SLOT, staging exhaustion, and bounded logs. |
| [`tests/test_lmcache_offload_connector.py`](../../../tests/test_lmcache_offload_connector.py) | Scheduler cadence, session commits, nonzero-HBM guard, exact save generations, and dense regressions. |
| [`tests/test_kv_aggregator.py`](../../../tests/test_kv_aggregator.py) | TP all-rank completion/failure and cross-generation isolation. |
| [`tests/test_lmcache_offload_disk_integration.py`](../../../tests/test_lmcache_offload_disk_integration.py) | Real-LMCache local-disk PAGE and AOS1 sidecar round trips; explicit skip without LMCache. |
| [`tests/gpu/test_lmcache_offload_gpu_disk_e2e.py`](../../../tests/gpu/test_lmcache_offload_gpu_disk_e2e.py) | Real PAGE-region + full-SLOT GPU `LocalDiskBackend` round trip; skips without LMCache (the GPU suite provides the rest). |
| [`tests/test_mooncake_store_offload.py`](../../../tests/test_mooncake_store_offload.py) | `mooncake_store` on CPU with a fake Store: settings, keys and namespace, NIC choice on a fake sysfs, lookups (rank minimum, pools, non-answers), request metadata, windowed save/load, failure terminals, slot quarantine, the PP quorum of a failed stage, the startup probe. |
| [`tests/gpu/test_mooncake_store_offload_gpu_e2e.py`](../../../tests/gpu/test_mooncake_store_offload_gpu_e2e.py) | Real GPU KV through a running Mooncake Store and back into other blocks; needs a GPU, Triton, `mooncake.store` and `ATOM_TEST_MOONCAKE_STORE_{MASTER,METADATA}`. |

## Known Limitations & Future Work

- **Stateful load with a nonzero HBM floor is skipped.** Version 1 does not merge
  a partial native HBM checkpoint with a later AOS1 snapshot. It recomputes for
  correctness even when LMCache has additional PAGE chunks.
- **DSV4 FP4 indexer is standalone-offload only.** LMCache PAGE geometry
  includes both packed data and e8m0 scale regions. PD transfer through
  Mooncake/Moriio still fails at startup until its producer/consumer mapping is
  extended for the separate scale pool.
- **Pipeline parallelism is unsupported for DSV4 PAGE+SLOT.** TP is supported
  with one rank-local PAGE shard and AOS1 object per rank.
- **Sidecar discovery is session-local.** A scheduler restart does not rebuild
  `_committed_sidecar_hashes`; persisted AOS1 objects are not reused across that
  restart in version 1. The in-session index is an LRU-set bounded by
  `OFFLOAD_COMMITTED_SIDECAR_CAPACITY`; an evicted boundary fails closed and
  recomputes.
- **Full-SLOT staging consumes persistent HBM.** Cost is
  `OFFLOAD_SLOT_STAGING_SLOTS × slot_bytes`, in addition to the PAGE staging
  buffers. The default one-row pool can skip a boundary under contention.
- **Per-block staging cost.** The codec stages KV one block at a time through the
  bounded buffer. For very long prefixes this dominates reload latency; a
  bulk/contiguous copy path would cut it substantially. The Triton fused
  chunk-major kernel (`dense/triton_kv_staging.py`) is the current fast path.
- **Reload only pays off above `OFFLOAD_MIN_LOAD_TOKENS`.** Small hits are skipped
  because, at the current copy speed, recompute is cheaper. The break-even point
  is workload- and hardware-dependent — tune the threshold per deployment.
- **`min_load` is ATOM-standalone only.** The vLLM-plugin path
  (`LMCacheConnectorV1`) does not consume `OFFLOAD_MIN_LOAD_TOKENS`; its analog is
  LMCache's `min_retrieve_tokens` (default 0 — no threshold).
- **GDS / NVMe-direct is disabled.** `config.py` forces `use_gds=False` (cufile
  init hangs without NVMe-GDS hardware here); the NVMe tier goes through LMCache's
  host path.

## Glossary

| Term | Meaning |
|------|---------|
| **HBM prefix cache (L1)** | ATOM's native on-GPU KV reuse. `num_cached_tokens` = how many prompt tokens it already holds for a request. |
| **Native PAGE state checkpoint (L1)** | `PagedStateCheckpointCoordinator`-managed HBM state snapshots. They remain enabled and independent of LMCache sidecars. |
| **HBM-cached (`hbm`)** | Tokens resident in the HBM prefix cache for this request — the floor a load must never go below. |
| **lookup hit / lmcache-cached (`lmc`)** | Tokens LMCache holds in CPU/NVMe for this request's prefix, reported by the lookup. |
| **chunk** | LMCache PAGE storage/key granularity (`LMCACHE_CHUNK_SIZE`, default 256). One MemoryObj per chunk. |
| **block** | ATOM's KV paging unit (`--block-size` tokens). `chunk = chunk_size / block_size` blocks. |
| **PAGE** | Incremental token-chunked KV bytes. DSV4 packs explicit `block_regions` page-major. |
| **SLOT** | One complete request-state snapshot: compressor state, SWA, and DSpark windows where present. |
| **AOS1** | Version-1 fixed SLOT sidecar frame and commit object. |
| **segment** | Dense-path movable tensor (`k_cache`/`v_cache`/scales); not the DSV4 PAGE representation. |
| **shard** | One TP rank's slice of a layer's KV. Loads are all-or-nothing across shards. |
| **park** | Suspend a sequence in `WAITING_FOR_REMOTE_KVS` until its load completes. |
| **suffix prefill / offload-wake** | Resuming a parked seq to prefill only the still-uncached suffix (vs the P/D decode-jump). |
| **P/D** | Prefill/Decode disaggregation — the sibling connector this module shares base/factory/types with. |
| **RPC thread** | The worker thread that runs per-step engine calls. DSV4 only enqueues the source-safe SLOT D2D snapshot there; blocking D2H/storage work runs on daemons. |
| **completion sets** | `finished_loading` / `failed_loading` plus exact-generation PAGE/SLOT save sets, aggregated across TP workers. |

## See Also

- [`recipes/atom_vllm/LMCache-KV-Cache-Offload.md`](../../../recipes/atom_vllm/LMCache-KV-Cache-Offload.md)
  — vLLM-plugin offload path, LMCache ROCm build, benchmark numbers.
- [`../disaggregation/README.md`](../disaggregation/README.md) — the sibling P/D
  disaggregation connector this module's factory/base/types are shared with.
- `atom/model_ops/attentions/aiter_attention.py` — the AITER KV layout the byte
  codec round-trips.
