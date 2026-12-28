# Packed metadata publication

The runner combines small metadata uploads: each consumer group goes up as one
H2D of a packed arena and one GPU scatter. There is no per-member mode.
Packing is selected once for eligible groups; noncontiguous bindings use direct
copies. A single active member also uses a direct copy to avoid an extra kernel.
It neither borrows the packed arena nor releases an earlier packed read.
The consumer boundaries (`token_inputs` and every group the runner composes
from a builder's `h2d_group_members`) each get an arena, even when one covers
another. A producer group fully covered by a packed group keeps checked direct
copies for standalone callers, without a duplicate packed arena.
Producers record counts by member name (`set_counts`) or by buffer
(`set_count`); a successful `publish()` clears them, so the next publication
uploads only the members its producers count.

## Consumer boundaries

| Group | Data | First GPU consumer |
| --- | --- | --- |
| `token_inputs` | Sampling parameters, padded query prefix and token -> request map (`prepare_query_metadata`), input IDs, deferred source indices and speculative verification indices | Token assembly, then draft ID gather |
| `prefill_metadata` | The buffers tagged `seq_metadata` (a request's attention metadata, which a decode writes too and declares into its own group) and ordinary positions, plus the builder's own: a GDN hybrid's state slots; V4's state slots, compression/write plans, indexer keys and paged-prefill indptrs | Attention preparation |
| `decode_metadata` | MHA/MLA decode: slots, context lengths, block tables, KV prefix and positions; MLA adds last-page lengths and, where the step uses them, the DCP global prefix and local lengths, sparse prefix and index row bounds; a GDN hybrid adds its state slots (graph padding included). V4 decode and its graph capture: positions, context lengths, block tables, state slots, plans and, with an FP8 cache, the per-token query prefix | KV-index generation |
| `step_metadata` | V4.1's step, a prefill's and a decode's alike: plans, state slots, step rows and changed block tables | V4.1 `begin_step` |
| `ub{i}_metadata` | One TBO micro-batch's own copy of its phase's metadata, with its query prefix and token map: every buffer tagged `ub{i}_metadata`, either phase | That micro-batch's first kernel |
| `ub{i}_prefill_metadata` | A V4.1 prefill micro-batch's step and plans | That micro-batch's first kernel |

Every step uses two H2Ds and two scatters: token inputs and its phase's
metadata, out to the running rows; a TBO micro-batch adds its own. MRoPE
counts its positions plane into the phase group (`_stage_mrope`). A builder
declares its members where it allocates them (`h2d_group_members`), joining
the group of that name. The attention preparation runs in three parts:
`stage_prefill` / `stage_decode` write the host sources and count them into
the phase group (a TBO step adds `stage_ubatch_prefill` /
`stage_ubatch_decode`), the groups are published once, and `finish_prefill` /
`finish_decode` (`finish_ubatch_prefill` / `finish_ubatch_decode`) run the GPU
work that reads them, hanging each micro-batch's metadata on
`AttentionMetaData.ubatches` for the TBO wrapper. A builder extends each part
after `super()`; a GDN hybrid stages its state slots there. V4.1 stages a step,
and a TBO prefill's micro-batch steps, in `_prepare` and publishes their
groups itself. GDN speculative decode still copies its
accepted-token counts on their own: that destination is one tensor every PP
slot shares.
Every builder reads the step's `batch_id_per_q_token` from the token inputs;
`build()` hands it to the metadata unless the builder set its own. The map
numbers only requests that own tokens: zero-token rows get none, and an idle
DP rank's dummy decode step is all `-1`; its prefill runs its padding as one
request, all `0`. TBO micro-batches stage their own maps with
their own group; a capture, or the vLLM plugin, publishes its query prefix and
map through `publish_query_metadata`.
The shared table state records publication only after the upload succeeds.

Engram tentative preparation writes cursor candidates together with its
snapshot, preserving every accepted prefix. Committed in-place cursor updates
remain ordered after the snapshot. The sampler corrects greedy rows without
reading a GPU mask back to the CPU. Uniform top-k/top-p filters stay as CPU
scalars through ordinary and speculative sampling; only per-request filters
are uploaded. This preserves AITER scalar dispatch without a GPU readback.
The runner restores an implicit CPU default after GPU initialization to avoid
per-call DeviceContext dispatch. MRoPE decode planes use the running token
width as their axis stride before their first publication, for every backend.
V4 TBO consumers retain views of their own ubatch buffers; CPU query lengths
also supply the maximum query width without a device reduction or readback.

## Lifetime and publication contract

Each existing runner slot owns its pinned sources, packed arenas and completion
event. `begin()` waits for source reuse before any producer writes and starts
one forward epoch. `finish()` records completion after preparation; it does not
wait for GPU execution. PP rotates the existing slots. Late TBO preparation
resumes the same epoch and records completion again after its uploads.

Buffers are declared with a group and count unit (`rows`, `elements` or `bytes`)
at allocation. Initialization binds their fixed source/destination storage and
checks overlaps. Producer counts include semantic padding. `None` omits a
member; zero is an explicit empty publication. A group validates all counts,
owner thread/device/stream and duplicate publications before submitting work.
Sampling, input IDs, query prefixes, speculative indices and common attention
producers declare their source groups with `@h2d_producer("group", ...)`.
The shared decorator checks the current slot before entering the producer, including when its upload uses a
combined group. Rejected producer reentry leaves earlier sources intact.
A deliberate second publication supplies a reason and acquires its source
before rewriting it. Enqueue failures invalidate the owner and retain storage.

The packed arena contains int64 offset/count pairs and byte payloads in one DMA.
A producer may also hand a packed group a row plan for a two-dimensional `rows`
member (`set_row_plan(buffer, RowPlan(rows, row_bytes))`, after `set_count`).
That one publish then takes a separate path (`PackedCopy._submit_planned`):
the same int64 (offset, count) pairs for every member, followed by an int64
(row bytes, row map offset) pair per member; the planned member's payload holds
only the leading ``row_bytes`` (a multiple of 16) of the listed rows and an
int32 row map naming each row's destination row. Its scatter
(`scatter_packed_rows`) runs `scatter_packed_words` for the other members and
writes each planned row at its destination row's pitch; it is compiled when the
group is created, if a member can take plans. Only members of whole 16-byte
rows at a 16-byte-aligned destination take a plan, and the publish consumes
it. Groups and steps without a plan run the plain path unchanged.
The scatter preserves bit patterns and writes only the published ranges into
the original GPU addresses. It reuses its compiled kernel and fixed destination
table. No new synchronization event or GPU scalar read is added by packing.

Publication runs before actual graph capture/replay on the consumer stream.
Bound metadata storage stays fixed; rebuilding those buffers requires the
caller's existing consumer drain and graph rebuild. This API does not manage
checkpoint pools, bulk embeddings, model weights or KV offload storage.

## Verification

The GPU publication and producer tests are part of the GPU unit suite
(`tests/gpu`, `.github/scripts/run_gpu_unit_tests.sh`); the publication
contracts that hold on host tensors alone stay in the CPU unit suite.
The suites are organized by contract and consumer, with reentry regressions
kept beside the producers they protect:

| Test file | Coverage |
| --- | --- |
| `tests/test_h2d_publication.py` (CPU suite) | Owner thread and aliasing, atomic and retryable group validation, epochs and counts, the sealed-epoch check before capture, bitwise and tail-preserving copies, failure poisoning, transport fallback and V4.1 query metadata reuse |
| `tests/gpu/test_h2d_publication.py` | Delayed copies and slot rotation, graph capture and replay, stream/thread/device identity, the real runner's and prefill builder's publication, and RapidServe's source gating |
| `tests/gpu/test_packed_h2d.py` | Byte-preserving DMA/scatter, arena reuse and direct fallback |
| `tests/gpu/test_h2d_runner_publication.py` | Sampling, token inputs, query prefixes and speculative indices |
| `tests/gpu/test_h2d_attention_publication.py` | Common attention consumers, page maps and PP/TBO buffers |
| `tests/gpu/test_h2d_v4_publication.py` | V4/V4.1 plans, state, step metadata and dummy isolation |
| `tests/gpu/test_h2d_v4_indexer_publication.py` | V4 indexer, PCP, TBO and Opus |
| `tests/gpu/test_h2d_draft_publication.py` | Draft and GDN consumers |
| `tests/gpu/test_block_table_row_plan.py` | Block-table row plans through the real packed transport: the row scatter, scheduler churn, destination replacement and failed publishes |

These suites check delayed source reuse, exact values, untouched tails, changing
batch sizes, graph padding and first consumers. CPU page-table state transitions
remain in `tests/test_shared_block_tables.py`, and the block-table row tracking
(plans, the whole-prefix path, races, failed and partial publishes) in
`tests/test_block_table_row_plan_cpu.py`; both are in the CPU unit suite.

Use the server's torch profiler endpoints for model traces. On ROCm, correlate
copies with HIP runtime `kind=1`; displayed memcpy names can mislabel H2D as DtoD.
Measure from preparation GPU work through the first model kernel as well as
counting copies. Fewer copies alone do not establish a universal TTFT benefit.
Experiment logs and one-off profiling tools are maintained outside this PR.

## Shared block-table preparation

`block_table_state(buffer)` attaches page-map state to the existing physical
`CpuGpuBuffer`. Common attention, MHA/MLA, V4 and V4.1 share this preparation
and publication policy. Derived attention backends inherit it. Each PP slot
and each TBO buffer has its own state; this optimization is independent of TP,
DP or PP topology. The worker RPC decoder preserves versioned rows for the
same reason, rather than rebuilding page-map change information in attention.

A source `BlockTable` carries an append-lineage version. Ordered version and
length vectors identify the batch mapping without reading page IDs. Appending retains the version; modifying or deleting existing IDs draws
a new version. The decoder copies a growing row while preserving that lineage,
so older batches remain unchanged. Independent copies draw new versions.
Unversioned array/list callers compare against the pinned snapshot instead.

The pinned page table is the CPU snapshot: preparation retains no source
array views or intermediate ndarray/tuple copies. A hit reads only row versions
and lengths. An append checks and copies the added IDs; a changed mapping
updates only changed rows. Full-width rows are copied without clearing the
bytes they replace; fully replaced batches clear exposed tails in one bytewise
pass. The fixed destination view is reused, and no source view is retained.
Optional page-range validation follows each append lineage across reordering,
with the pool limit as part of the proof. Single-page suffixes use scalar bounds
checks. Request spans still check their required number of pages every step. All rows
are validated and source ownership acquired before any host write.

CPU preparation and successful GPU publication have separate revisions.
Prefill can prepare CPU slots without uploading a table. Publication reuses the
GPU table only when its destination, prepared revision and requested row count
match. A table whose buffer is at most its plain prefix bound, or whose rows
are not whole 16-byte words, is a plain `BlockTableState` and always goes up
whole. Within the fitted byte-budget domain (ROCm `gfx950`, `gfx1250`, and
`gfx1250-strict`, matched via AITER's `get_gfx_runtime()` and
`is_gfx1250_family()`, for tables up to `256` rows and `8192` int32 columns),
that bound is `WHOLE_PREFIX_BYTES` (1 MiB, a chosen hysteresis bound above the
512 KiB savings floor: a 1-row plan passes from just above 512 KiB, while a
plan at the 0.5 fraction ceiling needs at least 2.5 MiB because of the 1.6x
slope). Buffers in `(1, 4]` MiB inside that domain (for example `160 x 4096`
int32 = 2.5 MiB) therefore use `TrackedBlockTableState` and precompile
`scatter_packed_rows` in `PackedCopy.create`. Outside that domain (e.g.
`gfx942`, non-CUDA buffers, or wider/taller tables), tables keep the legacy
`LEGACY_WHOLE_PREFIX_BYTES` (4 MiB) bound and the row-count gate
(`PLAN_MAX_CHANGED_FRACTION * count`). A larger buffer gets a
`TrackedBlockTableState`, which runs the same plain code while untracked: at a
count within its plain prefix bound, on a step whose prepare wrote nothing, on
a busy step, and for a group that is not packed. Within the byte-budget domain,
a candidate byte count `bytes_planned` passes when both
`bytes_planned <= PLAN_MAX_CHANGED_FRACTION * whole_bytes` (`0.5`) and
`whole_bytes - PLAN_BYTE_COST_FACTOR * bytes_planned >= MIN_PLAN_SAVED_BYTES`
(`1.6` and `512 KiB`), evaluated via a precomputed per-count integer limit.
`stage()` applies this limit to its busy-step estimate
`changed * active_row_bytes` (16-byte-aligned `max_length` from `prepare()`
when `count <= zero_to`, or full row width when `count > zero_to`), whereas
`_stage_tracked()` re-checks the actual `RowPlan` bytes `len(rows) * row_bytes`
(where `row_bytes` also covers the destination's old nonzero `gpu_bound`);
outside the byte-budget domain, `stage()` and `_stage_tracked()` compare row
counts against `0.5 * count`. Above the plain bound it counts the rows each
prepare writes (reusing `prepare`'s `max_length` in O(1)); any other step
enters the tracking, from unknown, so that first stage sends every row at full
width. Tracked, a step sends only the rows the destination does not hold, each
only as wide as its pages and the destination's old nonzero bound need
(`_row_plan`); a busy step, a step at a small count (a prefill staging the same
buffer) or a plan exceeding its budget goes up whole instead, and the rows sent
stay recorded either way, so the next step can plan. Gating on transfer bytes within the fitted domain
lets narrow active-context batches (e.g. 4K-64K context in a 128K table) keep
using `RowPlan` even when 65%-100% of rows change per step, while full-width
high churn still falls back to whole-prefix copies to avoid CPU `gather_rows`
overhead. Eight busy steps in a row, or eight small stages in a row, leave the
tracking; a whole copy because of a wide plan counts as neither. A stage into a
group that is not packed, or a direct `publish()`, stops the tracking at once.
The transport also copies whole a member that is the group's only active one.
Provided the table is not prepared again between its stage and the publish, the
destination ends byte-identical to a whole-prefix copy. A tracked stage whose
plan was fixed at stage time (rows to send, or none found) makes its publish
raise `PublicationError` if the table is prepared again before it; a
whole-prefix stage uploads the host as it stands then and records nothing; a
stage of an unchanged table (same revision and count as its last publish)
uploads and checks nothing. Rows a failed or interrupted publish covered are
unknown until a later publish succeeds and are sent again; a new destination
gets every row at full width. A combined group omits an unchanged table but
consumers retain its GPU view. Failed publication never marks the new revision
as published.
Padding, TBO slices and capture table preparation use the same state. Direct
writes to the CPU/GPU table outside these entry points invalidate this contract.

V4.1 `RequestSpan` describes only the request interval and state slot;
`begin_step(..., block_tables=rows)` receives the page mappings separately.
Runtime dummy PAGE/state storage remains private. Graph capture continues to
bind serving storage, as required by its fixed addresses. This change does not
alter either cache-allocation policy.
