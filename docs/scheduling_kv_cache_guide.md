# ATOM scheduling & KV cache guide

ATOM (AiTer Optimized Model) uses a prefill-first scheduler by default (mixed off) with paged KV cache block management to drive LLM inference on AMD ROCm/HIP GPUs. This guide covers the scheduling algorithm, batch construction, block-level KV cache management, prefix caching, postprocessing, speculative decoding integration, and sequence lifecycle.

## Quick reference

| Component | File | Purpose |
|---|---|---|
| `Scheduler` | `atom/model_engine/scheduler.py` | Orchestrates prefill/decode scheduling, preemption, and postprocessing |
| `capture_aux` | `atom/spec_decode/aux_capture.py` | Runtime aux capture for compiled target forwards |
| `profile_mixed_memory` | `atom/model_engine/mixed_profile.py` | Mixed attention workspace profiling before KV sizing |
| `EngineStats` | `atom/model_engine/engine_stats.py` | MTP acceptance, prefix-cache hit, and throughput statistics |
| `ScheduledBatch` | `atom/model_engine/scheduler.py` | Immutable snapshot of a scheduled batch sent to the model runner |
| `ScheduledBatchOutput` | `atom/model_engine/scheduler.py` | Holds sampled token IDs and draft token IDs returned from forward pass |
| `BlockManager` | `atom/model_engine/block_manager.py` | Manages paged KV cache blocks with allocation, deallocation, and prefix caching |
| `Block` | `atom/model_engine/block_manager.py` | Single KV cache block with ID, reference count, hash, and token IDs |
| `Sequence` | `atom/model_engine/sequence.py` | Tracks a single request through its lifetime (tokens, blocks, status, timing) |
| `SequenceStatus` | `atom/model_engine/sequence.py` | Enum: `WAITING`, `RUNNING`, `FINISHED`, `EXIT_ENGINE` |
| `SequenceType` | `atom/model_engine/sequence.py` | Enum: `DUMMY`, `PREFILL`, `DECODE` |
| `RequestOutput` | `atom/model_engine/request.py` | Dataclass streamed to clients with new tokens and finish status |
| `Config` | `atom/config.py` | Scheduling-related fields: `max_num_seqs`, `max_num_batched_tokens`, `kv_cache_block_size`, etc. |

**Key config defaults:**

| Field | Default | Description |
|---|---|---|
| `max_num_seqs` | 512 | Maximum sequences in a single batch |
| `max_num_batched_tokens` | 16384 | Maximum tokens scheduled in a single step |
| `kv_cache_block_size` | 16 | Tokens per KV cache block (must be multiple of 16, or 1; exactly 64 for the FP4 sparse indexer) |
| `enable_prefix_caching` | `True` | Enable hash-based prefix block sharing |
| `scheduler_delay_factor` | 0.0 | Delay factor for batching prompt requests (0 = no delay) |
| `gpu_memory_utilization` | 0.9 | Fraction of GPU memory for KV cache |

## Scheduling algorithm

The scheduler implements a **prefill-first** policy by default (mixed off): all waiting (prefill) requests are scheduled before any running (decode) requests. The entry point is `Scheduler.schedule()`, which returns a `(ScheduledBatch, dict[int, Sequence])` tuple or `None` if both queues are empty.

### Scheduler initialization

```python
class Scheduler:
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.bos_token_id = config.bos_token_id
        self.eos_token_id = config.eos_token_id
        self.stop_token_ids = config.stop_token_ids
        self.block_manager = BlockManager(config)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.prev_time = 0.0
        self.prev_prompt = False
        self.last_prompt_latency = 0.0
        self.delay_factor = config.scheduler_delay_factor
        self.use_spec = config.speculative_config is not None
        self.mtp_k: int = (
            config.speculative_config.num_speculative_tokens if self.use_spec else 0
        )
        self.total_draft_tokens = 0
        self.total_accepted_tokens = 0
```

The scheduler maintains two deques — `waiting` (pending prefill) and `running` (active decode) — plus a `BlockManager` for KV cache allocation.

### Schedule flow

`Scheduler.schedule()` first promotes completed transfers, finishes the aborted
head and the waiting requests the connector aborted in place
(`take_aborted_waiting`), and asks the prefill delayer whether this tick allows prefill; the
delayer's probes read the same per-request admission decision Phase 2 acts on
(`Scheduler._admission_decision`). It then selects work in three phases:

1. Resume partial prefills from `running`, subject to the token budget,
   `long_prefill_token_threshold` and state-checkpoint chunk boundaries.
2. Admit fresh or offload-resumed prefills from `waiting`. A fresh request calls
   `can_allocate(seq, record=False, block_hashes=hashes)` to obtain its HBM hit
   and check capacity (`-1` means refusal; `0` is a valid cold admission).
   After dependency-wait and token-budget checks, `record_allocation` commits
   the joint boundary and `allocate` claims resources. Remote loads park until
   their completion; ready offload resumes retain their existing allocations.
   Local checkpoint waiters permit a bounded scan for independent work and
   retain their relative FIFO order. On a P/D decode, a tick the delayer holds
   still admits the requests whose KV is received; on a P/D prefill server,
   admission walks past a head that does not fit HBM or the step's budget yet
   for a bounded time (`blocked_head_walk`). See the [delayer settings](environment_variables.md#prefill-delayer-tpdcp-and-dp-attention).
3. If no prefill was selected, or mixed prefill/decode is enabled, schedule
   decode from `running` within the remaining token and request budgets. `_has_page_units(append_blocks_needed(...))`
   checks extension capacity; pressure can preempt a running request back to
   `waiting`. `may_append` reserves the selected tokens, including speculative
   tokens when enabled. With mixed disabled, partial prefills skipped by the
   delayer return to the tail of `running`; mixed scheduling preserves their
   previous positions, including on ticks with no admitted prefill.

By default, prefill batches return without decode mixing. With
`--enable-mixed-prefill-decode`, admitted decode rows follow the prefill rows in
the same batch. A waiting cancellation is removed
on the abort event rather than waiting for admission to reach it. In-flight
transfers retain their resources until their terminal notification; running
cancellations finish through postprocess.

### Delay factor

When `scheduler_delay_factor > 0`, the scheduler delays prefill scheduling to allow the waiting queue to accumulate more requests for better batching:

```python
def _passed_delay(self, now: float) -> bool:
    if self.prev_prompt:
        self.last_prompt_latency = now - self.prev_time
    self.prev_time, self.prev_prompt = now, False
    if self.delay_factor > 0 and self.waiting:
        earliest_arrival_time = min([seq.arrive_time for seq in self.waiting])
        passed_delay = (now - earliest_arrival_time) > (
            self.delay_factor * self.last_prompt_latency
        ) or not self.running
    else:
        passed_delay = True
    return passed_delay
```

A new prefill is scheduled only when the earliest waiting request has waited longer than `delay_factor * last_prompt_latency`, or when there are no running decode requests.

### Short requests first (opt-in)

By default a prefill step goes to a rank's requests in arrival order: the next
chunks of the long prompts in progress, then the waiting queue. Under a mixed
load a short request then waits a step for every long prompt ahead of it.

The scheduler asks one object for that order, chosen when it is built
(`atom/model_engine/prefill_order.py`): `ArrivalOrder`; with
`ATOM_PREFILL_SHORT_FIRST_ROWS=N` (0 = off) `ShortFirstOrder`, described here;
or, with `ATOM_SCHED_SHORTEST_FIRST_AGE_S` or `ATOM_SCHED_PARTIAL_RESERVE_TOKENS`,
`ShortestFirstAdmission` (see their rows in `environment_variables.md`). It asks each
step, before it admits from the waiting queue and after. `ShortFirstOrder` orders one
rank's requests inside a step the group has already agreed on; the delayer's
decision, the cost target and the long-prefill cap are untouched.
(`ShortestFirstAdmission` sorts `waiting` earlier, before the delayer reads the
queue; it was measured only at DP=1 with an offload connector, and startup refuses
DP > 1, mixed prefill-decode and P/D with it.) `ShortFirstOrder`'s order is:

1. a preemption victim until it is admitted again, and a request that
   `ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS` steps have overtaken (the starvation
   bound, 0 = none) until its prefill is done;
2. the requests with at most `N` new tokens left after prefix reuse;
3. the long prompts. With a request of the two groups above waiting,
   admission runs first, for the requests of those two groups only and inside
   the step less `ATOM_PREFILL_SHORT_FIRST_LONG_ROWS` tokens and their cost,
   and the long prompts in progress then take whatever it left of the step:
   what admission will take is not predicted. A long prompt still waiting is
   not admitted in such a step, so it gets its first chunk after the ones in
   progress, as in arrival order. With nobody of the two groups above
   waiting, the long prompts in progress go first and admission takes every
   request it can, as in arrival order. The held tokens come out of the
   step's token budget and cost target, never on top.

Arrival order holds inside each group and nothing overtakes a request that
cannot be admitted now. A step overtakes a request when it gives prefill to a
later arrival and none to the request, so a queue of short requests alone
never reaches the bound, and a long prompt that reaches it goes ahead of the
short ones until its prefill is done. A server with a KV connector, with
`--enable-rapidserve`, with `--scheduler-delay-factor`, with
`--enable-mixed-prefill-decode`, or with `ATOM_SCHED_SHORTEST_FIRST_AGE_S` or
`ATOM_SCHED_PARTIAL_RESERVE_TOKENS` (the waiting-queue order and partial
reserve that do run with a KV connector) does not start with the switch set.

`docs/environment_variables.md` lists these switches and
`ATOM_DP_SESSION_PREFIX_OWNER_TOKENS`, which places a new session on the rank
whose completed prefills cover the longest prefix of its prompt
(`atom/model_engine/dp_routing/prefix_owner.py`).

### Preemption

When a decode step cannot extend a sequence's KV cache, the scheduler scans the running queue from the tail for a preemptable request. Connector-pinned requests are skipped. If no queued victim can release space, the current decode may preempt itself. With mixed scheduling, a settled waiting KV owner is considered before a running victim only when it arrived no earlier than that victim. Waiting owners are ordered by arrival time, with waiting-tail order breaking ties. If there is no running victim, the comparison uses the current decode before it preempts itself. In-flight transfers and protected waiting owners remain excluded. Mixed prefill admission and continuation preserve the decode page reservation; insufficient capacity skips their execution without blocking transfer completion or changing surviving requests' queue order.

```python
def preempt(self, seq: Sequence) -> bool:
    if not self._is_preemptable(seq):
        return False
    self.total_preemptions += 1
    seq.status = SequenceStatus.WAITING
    # ... strip the placeholder tokens postprocess appended, reset the
    # speculative state, reset partial-prefill accounting ...
    self.block_manager.deallocate(seq)
    pos = self._behind_settled_resumes()
    self.waiting.insert(pos, seq)
    return True
```

The scheduler fully deallocates the victim's blocks and re-prefills it from `waiting`. Where it is queued depends on whether an offload tier is configured:

- **No offload tier:** `_behind_settled_resumes()` returns `0`, so the victim goes to the front of `waiting`, as `appendleft` did.
- **With an offload tier:** the victim is inserted behind the *leading run of settled offload resumes*, i.e. the requests at the head of `waiting` that are back in `WAITING` after a load that finished (or failed) and still holding blocks (`_is_offload_prefill_resume`). Those resumes already hold blocks, and a preempted head that cannot allocate stops admission, so putting the victim in front of them could starve the very resume whose blocks it needs. Requests still in `WAITING_FOR_REMOTE_KVS` (load in flight) inside that run are skipped over and do not end it, but the position is only advanced past them when a settled resume sits behind them; the scan stops at the first queued request that is neither. The victim therefore ends up ahead of all waiters outside that leading run (fresh requests, in-flight loads with no settled resume behind them, failed loads that kept no blocks); an in-flight load sandwiched between two settled resumes stays in front of it.

**Parked partial prefills** follow the same rule. `_park_ready_offload_partial_prefills` moves a running sequence that the connector asks to park for a load (`should_park_partial_prefill_for_load`, e.g. a partial prefill that has reached a handoff boundary with a load pending) back to `waiting` as `WAITING_FOR_REMOTE_KVS`. It is inserted at `_behind_settled_resumes()` (parked requests keep their relative order), which is behind the leading settled resumes only when the connector is an offload tier and index 0 otherwise, instead of always at the front, so that they do not stand in front of a settled resume, as admission and its probes read the queue in order.

Settled resumes are promoted ahead of other waiters once, when a load completes or fails (`_prioritize_ready_remote_kv_requests`). Event-free ticks do not re-sort `waiting` (except `ATOM_SCHED_SHORTEST_FIRST_AGE_S`, whose sort runs every tick, keeps parked loads behind and keeps a preemption victim ahead of the requests it sorts); `preempt` and parking are the paths that insert at the head, and they queue behind the resumes.

**Placeholder stripping:** When speculative decoding is active (`mtp_k > 0`) or deferred output is on (the default unless PP, `--enable-dwdp`, or a P/D producer with recurrent state without `ATOM_PD_PRODUCER_DEFER_OUTPUT=1`, turns it off), `postprocess()` appends placeholder tokens (EOS) to running sequences to reserve KV cache slots for the next step (see section 5.6). If a sequence is preempted before those placeholders are consumed, they must be removed so that re-prefill starts from the correct token history. The strip count is `seq.num_placeholder_tokens`, the width `postprocess()` recorded when it appended them (bounded by the generated tokens actually present). The method deletes that many trailing entries from both `seq.token_ids` and `seq.output_tokens` and decrements `seq.num_tokens` accordingly.

**Speculative state reset:** After stripping, the sequence's speculative decoding state is fully cleared: `num_rejected`, `num_bonus_tokens` and `num_placeholder_tokens` are zeroed, and `spec_token_ids` is set to an empty array. This ensures the sequence re-enters the scheduling pipeline with a clean state — no stale draft predictions or acceptance metadata carry over across preemption.

## ScheduledBatch structure

`ScheduledBatch` is constructed by `Scheduler.schedule()` and passed to the model runner. It is a frozen snapshot of batch metadata.

### Constructor signature

```python
class ScheduledBatch:
    def __init__(
        self,
        seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        total_tokens_num: int,
        total_tokens_num_prefill: int = 0,
        total_tokens_num_decode: int = 0,
        total_seqs_num: int = 0,
        total_seqs_num_prefill: int = 0,
        total_seqs_num_decode: int = 0,
        is_dummy_run: bool = False,
        num_spec_step: int = 0,
        scheduled_spec_decode_tokens: dict[int, np.ndarray] | None = None,
    ):
```

### Fields

| Field | Type | Description |
|---|---|---|
| `req_ids` | `list[int]` | Sequence IDs in batch order (`list(seqs.keys())`) |
| `scheduled_tokens` | `np.ndarray[int32]` | The tokens to process, flattened in batch order and sliced by `num_scheduled_tokens` |
| `temperatures` | `list[float]` | Sampling temperature per sequence |
| `context_lens` | `list[int]` | Total token count per sequence (`seq.num_tokens`) |
| `block_tables` | `list[BlockTable]` | Block ID tables for sequences that have block tables, held as `Sequence.block_table` gives them. Travels to the TP workers as appends alone — see `atom/model_engine/block_table_codec.py` |
| `last_block_num_tokens` | `list[int]` | Number of valid tokens in each sequence's last block |
| `num_cached_tokens` | `list[int]` | Number of tokens served from prefix cache per sequence |
| `num_scheduled_tokens` | `list[int]` | Number of new tokens scheduled per sequence |
| `total_tokens_num` | `int` | Sum of all scheduled tokens across all sequences |
| `total_tokens_num_prefill` | `int` | Total scheduled tokens for prefill sequences |
| `total_tokens_num_decode` | `int` | Total scheduled tokens for decode sequences |
| `total_seqs_num` | `int` | Total number of sequences in the batch |
| `total_seqs_num_prefill` | `int` | Number of prefill sequences |
| `total_seqs_num_decode` | `int` | Number of decode sequences |
| `is_dummy_run` | `bool` | A fabricated batch: the warmup forward (before the KV pool is bound) or a dynamic-chunking profile; never an idle DP rank's step, which has no request |
| `num_spec_step` | `int` | Number of speculative decode steps (`mtp_k`) |
| `scheduled_spec_decode_tokens` | `np.ndarray[int32]` | Draft tokens from the prior speculative step, densified to `[bs, num_spec_step]` in batch order (the constructor takes them keyed by request ID) |
| `extra_output` | `RoutesRequest \| None` | What `Scheduler.output_hooks` asks the runner to return with this step; set by `enable_return_routed_experts` only: the prefix-cache hits whose positions no earlier step returned routes for (`prefix_ranges`), and each request's preemption count once any is nonzero (`epochs`). See [Routed-expert replay](#routed-expert-replay) |

### ScheduledBatchOutput

Returned by the model runner after a forward pass:

| Field | Contents |
| --- | --- |
| `req_ids` | Request IDs corresponding to the rows of accepted output |
| `token_ids` | Accepted token tuples, aligned with `req_ids`; `get_idx(req_id)` finds a request's row |
| `draft_token_ids` | Optional NumPy array of speculative draft tokens |
| `num_rejected`, `num_bonus` | Optional NumPy arrays of per-request speculative rejection and bonus counts |
| `is_deferred_out`, `is_prev_prefill` | Deferred-output and previous-prefill state |
| `logprobs` | Optional sampled-token log probabilities |
| `dspark_ell` | Optional request-ID-to-verification-length map from the DSpark scheduler |
| `extra_output` | What the runner's `step_hooks` return with the ids: a `RoutedExpertsPatch` under `enable_return_routed_experts`, the step's route rows, one segment per request, each starting at an absolute position. See [Routed-expert replay](#routed-expert-replay) |

The output owns the storage of `draft_token_ids`, `num_rejected`, and
`num_bonus`. The constructor copies non-owning NumPy views and retains
already-owned arrays and `None`. This prevents the transport thread from
holding the last reference to pinned PyTorch storage and paying its allocator
release cost while replacing a previous result.

#### Deferred output transfers

| Module | Responsibility |
| --- | --- |
| `model_engine/output_transfer.py` | FIFO transfers, reusable pinned slots and completion events, and independent NumPy snapshots |
| `spec_decode/status.py` | Copy the two packed speculative status rows into independently owned arrays in scheduler order |
| `model_engine/model_runner.py` | Provide contiguous status counts and consume outputs at the existing scheduling boundaries |
| `model_engine/scheduler.py` | Enforce the output object's storage-ownership contract |

Bounded queues (`capacity=int`, used for sampled token IDs, PP last-stage
outputs, draft IDs, and speculative status) size each D2H slot from the
server's `max_num_seqs` (`_output_request_capacity`, floored at two requests
for block-drafter warmup): sampled-token capacity is that request limit times
`num_speculative_tokens + 1` (shared by deferred last-stage PP outputs), draft
capacity is that request limit times `num_speculative_tokens`, status capacity
is twice the request limit, and exceeding capacity raises `ValueError`.
Unbounded queues (`capacity=None`, used for `logprobs_cpu`) grow a slot's
pinned buffer on demand to the largest shape seen. Slots are allocated on first
use, and their number is bounded by peak outstanding outputs. Only the active
batch region is copied. Changing batch size within capacity reuses the same
allocation, and a dtype change reallocates the slot's pinned buffer in place
while reusing its completion event. No additional GPU staging buffer is
allocated.

The queue keeps each pending slot until receiving it has waited for D2H and
copied its active NumPy output. The slot and its completed event can then be
reused; no per-transfer handle is allocated. Already received arrays remain
valid after later copies or processor cleanup. Each slot caches only its current
shape's views, so changing batch sizes does not retain a growing view cache.

Both prefill and verification submit contiguous `[bonus, rejected]` rows with
one D2H operation and one completion event. Verification uses the final
post-broadcast verdict, excluding its GPU-only anchor. Prefill views a persistent
flat zero buffer, slicing before reshaping to keep the active rows contiguous.
Neither path launches a packing kernel. `SpecStatusQueue` specializes only the
snapshot: it copies each row once and returns `(rejected, bonus)` in scheduler
order. Each returned row owns its storage, so `ScheduledBatchOutput` does not
copy it a second time.

Draft IDs use a separate queue. Their transfer waits on the producer stream;
the next draft graph replay still follows a target forward, preserving the
existing overlap. Deferred sampled-token and PP last-stage transfers use the
bounded `token_ids_cpu` queue (bypassing `_D2HSlot` allocation via
`_MirroredSlot` for host-mirrored outputs), while paired logprob
transfers use the unbounded `logprobs_cpu` queue (`D2HQueue(None, ...)`,
aligned via `None` placeholders on non-logprob steps); when paired, both sends
wait on the same producer `ready` event while each queue records and
synchronizes its own `copy_done` completion event.

`token_ids` contains accepted-token rows, not the runner's intermediate mapping:
the runner extracts the deferred-output sentinel before constructing this object.

### Routed-expert replay

With `enable_return_routed_experts`, each request accumulates its MoE routes
(int16 `[seq_len - 1, num_hidden_layers, top_k]`) in a `RequestRoutes` on its
`Sequence.extra_output`, and `generate()` returns them as `routed_experts`. All
of it is in `atom/model_engine/routed_experts.py`: a runner hook
(`ModelRunner.step_hooks`) and a scheduler hook (`Scheduler.output_hooks`). With
the flag off both tuples are empty and every `extra_output` is `None`.

Under vLLM and SGLang the host's own `--enable-return-routed-experts` turns it on
and the host collects and returns the routes, in its own format; none of the hooks
below run. ATOM's MoE layers only hand their logical expert ids to the host's
collector (`atom/plugin/routed_experts.py`). vLLM needs Model Runner V2
(`VLLM_USE_V2_MODEL_RUNNER=1`), and two-batch overlap and speculative decoding are
refused on both. The
rest of this section is native ATOM.

- **Capture.** `allocate_kv_cache` has the hook allocate one buffer indexed by
  KV slot, `[num_slots + 1, num_hidden_layers, top_k]` (the extra row absorbs
  CUDA-graph pad slots), and bind each target `FusedMoE` to its layer of it on
  TP rank 0. The bound layers' `select_experts` hand over their `topk_ids`, and
  the forward's last MoE layer scatters them all at its `slot_mapping` in one
  write (ids in a buffer the layers share are written by each layer at once). HERD routing, which drops a candidate inside the
  kernel, is turned off on every rank. Sleep frees the buffer with the KV
  cache; wake binds a new one.
- **Export.** After each forward the hook gathers that step's slots in batch
  token order; the next token copy takes the gathered rows to the host on the
  async copy stream, and they return as that copy's
  `ScheduledBatchOutput.extra_output`, the same deferral as the tokens. A
  prefix-cache hit adds its `prefix_ranges`, read from the cached blocks. A pure
  middle prefill chunk queues no copy: its rows stay on the device and ride the
  next step's copy (any step with output, a DP dummy included), so they arrive
  one output later than a step's own.
- **Merge.** `postprocess` has the hook apply each segment to its request by id.
  Overlap overwrites; a segment starting past the rows held raises. Rows for a
  request that has left `running` are dropped: a finished request's extra row
  is past its routes, and a preempted request drops its held rows, rewinds
  `forwarded_end` to 0, and asks for every position again (a prefix hit from the
  blocks it resumes on, which may hold a newer forward's KV after a weight sync;
  the rest by recompute). Each preemption also bumps the request's `epoch`, and
  every segment carries the epoch it was scheduled under, so a segment from
  before the preemption that arrives after the request resumes (waiting
  middle-chunk rows, or an output still in flight) is dropped too. Rejected
  speculative rows are trimmed each step.
- **Finish.** The routes are trimmed to `num_tokens - 1` rows and frozen.
  After each output the hook records `owed_from`, the first position a scheduled
  forward still owes routes for: the just-scheduled batch's, plus any middle
  chunks' whose rows have not arrived (`held_from` until a copy takes them). A
  request finishing early (abort, structured-output or logprob error) may return
  fewer rows when the missing ones are owed; fewer rows with nothing owed before
  `num_tokens - 1` raises. Mid-prefill, including a mid-recompute after
  preemption (where `forwarded_end` may already sit past the prompt), bounds the
  check by `forwarded_end` rather than `num_tokens - 1`: the tail never ran.
  These checks cover a running request only. A request finished from `waiting`
  (`_finish_rejected_waiting`: an abort or "unschedulable", possibly after a
  preemption) returns the rows it holds unchecked — 0 after a preemption.

## Block manager

The `BlockManager` implements paged KV cache management with fixed-size blocks.

### Block class

```python
class Block:
    def __init__(self, block_id):
        self.block_id = block_id   # Unique integer ID
        self.ref_count = 0         # Number of sequences referencing this block
        self.hash = -1             # xxhash64 digest for prefix caching (-1 = unhashed)
        self.token_bytes = b""     # int32 bytes of the tokens this block holds
```

The tokens are kept as `bytes`, not as an `array("i")`: the cyclic GC does not
track a bytes object, so the per-block token record of a reused pool adds
nothing to a gen-2 collection.

Methods:
- `update(hash, token_ids)` — Sets the block's hash and stores the tokens (an `array("i")` slice or its bytes) as int32 bytes (`pack_tokens`).
- `reset()` — Sets `ref_count = 1`, `hash = -1`, `token_bytes = b""` (used on fresh allocation).
- `token_ids` (property) — A fresh `array("i")` decoded from `token_bytes`, for readers that want token ids; hit checks compare `token_bytes` directly.

### BlockManager initialization

```python
class BlockManager:
    def __init__(self, config: Config, *, state_runtime: StateRuntime = DEFAULT_STATE_RUNTIME):
        block_size = config.kv_cache_block_size      # Tokens per block (default 16)
        num_blocks = config.num_kvcache_blocks        # Total blocks in pool
        self.block_size = block_size
        self.enable_prefix_caching = config.enable_prefix_caching
        self.kv = BlockPool(num_blocks, on_evict=self._record_evicted)
        
        # Per-request cache slot pool. Used by attention types whose state
        # lives outside the paged KV pool (GDN recurrent state, the
        # DeepSeek-V4 compressor ring); they declare it as a STATE entry
        # class via AttentionMetadataBuilder.sub_pool_specs().
        # Slots are counted raw, not divided into per-request groups: what one
        # request occupies is a property of the request (`1 + num_spec` while
        # it speculates, 1 otherwise) and a checkpoint occupies exactly one
        # whatever the model does, so there is no single width to divide by.
        pool_entries: dict = getattr(config, "pool_entries", None) or {}
        pool_per_req: dict = getattr(config, "pool_entries_per_req", None) or {}
        self.num_state_slots = int(pool_entries.get(STATE_SLOT_CLASS, 0))
        self.state_slots_per_req = int(pool_per_req.get(STATE_SLOT_CLASS, 1)) or 1
        # A P/D producer's transfer slots sit above the live ones.
        self.num_state_transfer_slots = config.state_transfer_slots
        self.num_state_slots -= self.num_state_transfer_slots
        checkpoint_spec = state_runtime.checkpoint_spec
        self.paged_state_checkpoints = None
        if checkpoint_spec is not None:
            self.paged_state_checkpoints = PagedStateCheckpointCoordinator(
                self.kv,
                checkpoint_spec,
                enabled=self.enable_prefix_caching and self.num_state_slots > 0,
            )
        self.state = StateSlotPool(
            self.num_state_slots,
            transfer=(
                StateTransfer.none()
                if self.paged_state_checkpoints is not None
                else state_runtime.transfer
            ),
            hash_block_size=self.hash_block_size,
            enabled=self.enable_prefix_caching,
        )
```

The block pool is pre-allocated at startup. [`BlockPool`](../atom/model_engine/block_pool.py) holds the blocks, their ref counts, a free list (a heap of ids holding no content, a `ReleaseOrder` linked list of cached ids in release order for O(1) append/remove/pop, and a set for membership) and the content-hash index.

`BlockManager` holds one, for the compressed KV. The sliding window used to hold a second — see **Sliding window: a ring, not a pool** below for why it no longer does.

#### Sliding window: a ring, not a pool

DeepSeek-V4's sliding window is a per-request ring inside that request's **slot** — a fixed run of rows at the high end of the shared row space, holding its compressor state and then every layer's window. `win_with_spec = window + max_spec_steps` positions are addressable per layer, and one formula serves every layer of a compress class ([`v4_pool_geometry.py`](../atom/model_ops/attentions/pool_layout/v4_pool_geometry.py)):

```
row = slot * slot_rows + ring_start + (q // ring_stride) * run_rows + q % ring_stride
```

where `q = pos % win_with_spec`. The layer term is not in it: a layer's view is anchored at its own base row, which is what lets one index buffer serve the whole class.

It was a content-addressed block pool until this change, which is worth writing down because the choice is not obvious and it is not permanent. **The question is where reuse comes from: a block pool reuses by sharing rows, a ring reuses by copying them.** Everything else follows.

Sharing rows was the only mechanism available before per-request state could be checkpointed by copying (`PagedStateCheckpointCoordinator` under `StateTransfer.copy(layout_id)`). A private ring at that time meant a request resuming someone else's cached prefix had never written that prefix into its own ring and read stale rows — issue #1417, which is exactly what replaced the ring with a pool. The ring is back only because `execute_paged_state_copies` now gathers the saved window and compressor state into the resumer's Active Slot. **Reverting the addressing without that copy reintroduces #1417 silently**, so the two are one change, not two.

What the ring buys:

- **Memory is sized in tokens, not blocks.** A block-addressed window straddling a boundary occupies `ceil(win/block)+1` blocks — at V4's 128-token window and 256-token block that is 512 tokens of full-resolution KV to hold 128. Measured on V4-Flash-DSpark tp2: the SWA sub-pool went 4.04 GB → 0.92 GB (fp8) and 6.47 GB → 1.58 GB (bf16), all of it returned to the paged pool as ~3,100 more blocks.
- **It shares a slot with the compressor state, so both are one entry class.** They are allocated and given up together and no request can have one without the other; pricing them apart would only invite a split that cannot happen. It also collapses a checkpoint copy to one range per plane.
- **The pool itself disappears** — free list, content index, window-freeing walk, per-request block table, `-1` out-of-window sentinels, and the admission term that had to account for all of it.
- **The bound is constructed, not measured.** The block pool carried a flat 64-block cushion because admission checked free blocks per request without reserving them, while materialization for the whole scheduling pass happened later. A ring is allocated with the request's state slot and cannot transiently exceed itself.
- **It stops gating prefix hits.** A block-addressed window vetoed any boundary whose trailing window was not resident. In the cache-stats line that veto is visible as `Lost-unrecoverable`; it moved to `Lost-to-checkpoint` (0.32% on V4-Flash-DSpark GSM8K) — the same reuse, now recoverable.

What it costs:

- **Positions alias.** `pos → row` is injective under block addressing and is not under a ring, so two invariants exist that did not before, and violating either corrupts silently rather than failing: `write_per_batch <= win_with_spec` (else one seq's own tokens race for a row) and, for the DSpark draft gather, `window <= win_with_spec` (the draft's `window_size` and the target's `win_with_spec` are separate configs). Both are asserted.
- **Ring size is coupled to speculation depth.** `win_with_spec` must grow with the draft count; a block pool did not care where drafts landed.
- **Nothing older than the window survives**, and every resume pays a copy where claiming a cached block paid nothing.

**When the trade reverses.** The memory win is entirely the `window / block_size` ratio: at V4's 128/256 a ring is 4× smaller, but at a 2048-token window a block pool needs `ceil(2048/256)+1 = 9` blocks = 2304 tokens for 2048, and the ring saves almost nothing while keeping all of its aliasing invariants. Note also that sharing rows was worth less than it looks: a resuming request shares only the trailing window and starts writing its own rows immediately, so a block pool never held one window for N requests either. **If V4's window ever grows past its block size, revisit this.**

**Per-Request Cache Pools (Stateful-Attention Models):** For models whose attention type maintains per-request state outside the paged KV pool (GDN: Qwen3-Next, Qwen3.5, Kimi-Linear; DeepSeek-V4's compressor ring):
- `state` — a [`StateSlotPool`](../atom/model_engine/state_pool.py), owning the Active Slot free list and the fork-checkpoint index. PAGE-copy checkpoints are owned separately by [`PagedStateCheckpointCoordinator`](../atom/model_engine/page_unit_checkpoint.py). Slots are handed out per need rather than in fixed-width groups: a live request takes `state_slots_per_req` of them (1 for a single committed state, `1 + num_speculative_tokens` where a rollback slot per speculated token is kept) while a checkpoint takes exactly one, because a resumed prefix has no speculation to roll back. See **State checkpoints** below.
- `num_state_slots` — the slots live requests can take (a P/D producer's transfer slots are carved off above them), so callers can tell "all slots busy" (transient) from "the pool can never hold one request" (permanent). Compared against `state_slots_per_req`, not against zero.

The state class costs no paged blocks at admission time: sizing reserves every STATE class's floor before the paged class is sized (see [`sub_pool_spec.py`](../atom/model_ops/attentions/pool_layout/sub_pool_spec.py)), so a sequence only needs a free slot index. Because that floor is exactly `max_num_seqs` requests' worth, the slot pool never binds before `max_num_seqs` does.

### State checkpoints (stateful-attention prefix caching)

Neither the GDN recurrent state nor the V4 compressor ring can be rebuilt from cached KV blocks — the cache holds the compressor's *output*, the state is its rolling *input* window. So for a stateful model a prefix-cache hit is only resumable at a boundary where some earlier request saved its state (unless the hit is replayed instead, below; the DSpark draft ring's offload boundary may also be rebuilt, below, which these target states never are), and `can_allocate` gates on that as a third shrink, chained after the SWA one:

```
for cache in state_caches:                        # to a fixpoint, not in series
    boundary = cache.resumable_hit(seq, boundary, hashes)
```

Run to a fixpoint rather than `min()`-ed or chained: the answer has to satisfy every class at once, and the largest boundary one class allows need not be one another class can resume from — nor is the nearest boundary below it necessarily acceptable to the first. Every answer is `<=` its input, so each round either terminates or strictly decreases. There is one member today (the compressor ring), which is why the loop currently converges in one pass; it is written for N because the next class is a matter of when, not whether.

**N classes, one protocol.** A `Pool.STATE` class (see [`sub_pool_spec.py`](../atom/model_ops/attentions/pool_layout/sub_pool_spec.py)) scales with in-flight requests rather than with history, and can therefore veto a prefix hit. [`StateCache`](../atom/model_engine/state_cache.py) is that shape — `resumable_hit` to answer how far back this class can resume from, `checkpoint` to keep a boundary that way, and one number saying what keeping one costs the forward that follows. The sliding window was the second member until it became a per-request ring carried by the checkpoint, which left it with nothing to veto; GDN's recurrent state becomes one the moment it stops forking. The tests exercise the multi-class behaviour through a stub rather than whichever class happens to exist, so they stay honest across that turnover.

That number, `successor_room`, is mutability quantified. A rolling state (GDN recurrence) is still being written by its owner and is not one range to duplicate, so keeping it means handing the group over and taking a fresh one — and the next forward has to refill the replacement, which is `min_fork_tokens` of it. An immutable entry, or one that can simply be copied, needs no hand-over and no successor, i.e. `0`. `inf` means the class is never checkpointed. `StateTransfer.none()` decodes to it, so a backend with no transferable state lands there rather than being special-cased, and so does `StateTransfer.replay()`, whose hits rebuild the state instead (below).

**Checkpoint capacity follows the transfer kind.** A fork checkpoint *is* a slot sitting on the free list with its content intact, indexed by the content hash of the last block it covers — the same lazy-eviction model the block pool uses, where hand-out (`StateSlotPool.pop`), not free, is the eviction event. The pool therefore never holds a slot back, and under full concurrency the fork checkpoint set drains on its own. One slot, whatever `state_slots_per_req` is: the rollback slots beside a live request's committed state are scratch a resumed prefix has no use for. A copy checkpoint does not occupy an Active Slot at all: it owns an ordered set of arbitrary PAGE units and is reclaimed only as a whole record. Active Slots remain reserved for resident requests.

**A store takes what its image needs and nothing more.** `begin_store` asks for `units_per_checkpoint`, and `ensure_free_units` takes vacant units first. Past them it spends whichever is colder, the next cached prefix block or the least recently used checkpoint (`_colder_victim`), so a checkpoint goes before the cache only when it was last used before that block was released. With `ATOM_SCHED_RETAIN_WAITING_PREFIX` on, claims come first: unclaimed content of either kind goes before claimed content, a later waiting request's before an earlier one's, and release time decides only between equal claims; the blocks a store then takes follow the pool's own order, so a store can still spend claimed blocks while an unclaimed image survives (as on main). A store whose units are not reachable is dropped and counted in `checkpoints_dropped`, and it is dropped *before* evicting anything: eviction gives up only after it has emptied the cache, so an unreachable request would destroy the cache on its way to refusing.

**There is no floor held back for live KV, and there cannot usefully be one.** `_fresh_block` raises when the pool is dry and nothing is evictable, so it is worth stating why the cache cannot take it there. A READY unpinned checkpoint is *already* available to live KV — `has_available_units` counts it and `ensure_free_units` will spend it — so the size of the cache is not the variable. What competes is the unevictable set, a checkpoint that is `COPYING` or held by a restore pin, and that set is confined to one pass: `schedule` publishes the previous batch's stores and releases its pins before it allocates anything, and this batch's stores are taken at batch construction, after every allocation. The one overlap is `allocate`, which pins a restore and then asks for fresh blocks in the same pass — and its own `can_allocate` counted that pin, protecting the checkpoint it is about to take and skipping the pins earlier admissions took. `may_append` follows `_has_page_units(append_blocks_needed(...))`, and the two ask about the same eligible set (`_is_evictable`): pins a mixed step's prefill admissions took earlier in the pass are outside it for both, and nothing is consumed between them -- the decode loop may preempt in between, which only frees. Under contention the reachable outcome is therefore a refused admission or a skipped decode, which the next pass retries, and never the raise. A floor would not improve on that in any case: live KV's demand is unbounded and legitimate — `allocate` takes a whole prompt's blocks, up to `max_model_len` of them — so no reserved quantity can promise it a block. *(The decode half used to rest on prefill and decode never sharing a pass; under mixed batching they do, and the argument above is the one that holds.)*

**Eligibility and eviction policy are separate.** `_is_evictable` says whether a checkpoint may be spent — READY, unpinned, not the one the caller is protecting — and is the single rule `has_available_units` and `ensure_free_units` share. `_next_victim` says which eligible one to spend first: least recently used, which `_lru` orders (with `ATOM_SCHED_RETAIN_WAITING_PREFIX` on, an unclaimed one first, then the one the request served last claims). Whether it goes before a cached prefix block is `_colder_victim`'s call. `has_available_units` asks whether the eligible set reaches a count, which the order it is walked in cannot change -- only how soon the loop gets there -- so a new policy can change which checkpoint is spent and never what the gate answers. The refusal for an unreachable count sits in `ensure_free_units` itself rather than in a caller, because the bare loop gives up only after it has emptied the cache.

The ladder asks a stricter question before it acts. A demand is an instruction to cut a prefill chunk onto a rung, and that cut costs the request a forward, so `_record_checkpoint_demand` records one only while `_checkpoint_has_room` holds — otherwise the forward is bought for a store `begin_store` is about to refuse. It is not "does an image fit": the admission asking takes its own block table first, so the question is `has_available_units(num_new_blocks + units_per_checkpoint)`, and it is asked with the same `protected_hash` `can_allocate` passes to `_has_page_units` on the next line, so the two gates of one pass agree on what eviction could reclaim. A pool with room for an image but not for this request *and* an image answers yes to the weaker question and refuses at `begin_store`, with the cut already bought. It is asked afresh on every attempt, because a demand recorded while the pool had room is not still affordable once it does not; what must not repeat is the counting, so the sequence carries a marker per counter rather than the gate reading a position it is about to overwrite. It remains a sample even so — the store happens many forwards later, at the rung this cut creates, against a pool that has moved — so what this gate removes is the loss knowable at admission and `checkpoints_dropped` counts the rest; the two are meant to be read together. What is *not* suppressed is the attribution: `num_wanted_hit_blocks` and hence `Lost-to-checkpoint` still say the reuse was declined for want of a checkpoint, because it was. `demands_declined_no_room` is where the difference shows, which keeps "the ladder is quiet because there is no demand" distinguishable from "the ladder is quiet because the pool is tight". A demand whose chunk floor equals a nonzero hit is dropped rather than declined and counted in `demands_dropped_at_grid_hit`, which also counts the shape a floored prompt-end anchor leaves the next turn and so bounds from above the real forks dropped under one chunk above a grid rung.

**The free list is two halves.** Groups carrying nothing sit in one container ordered by index; groups carrying a checkpoint sit in another ordered least-recently-used. `pop` always drains the first before touching the second, so a checkpoint can only be spent once there is nothing free left to take — a single release-ordered queue cannot express that, because a checkpoint handed back before a never-used group sits ahead of it and is spent first. Reuse counts as use: `claim` leaves the hash in place, so a resumed checkpoint returns through `release` to the LRU tail.

Index order in the vacant half is not a fairness choice. Allocating lowest-first keeps the top of the pool cold — a high index is only reached at a concurrency high-water mark — which is what lets `retire_top` hand the pool's top group back when the KV/state boundary moves. When something *is* sitting there, `retire_top` relocates it and spends the least recently used checkpoint instead, wherever that one lives; retiring by index alone would be anti-LRU, since an index records the high-water mark at hand-out and is never refreshed by use.

**Two ways to keep one.** How a group reaches the index is the backend's `StateTransfer`, declared by `AttentionMetadataBuilder.state_transfer()`, and it decides *where* that backend may checkpoint.

The builder that declares the state, its transfer and its image bytes is the target's attention backend, or a draft's when the draft holds the state: MiniMax-M3.1's DSpark window under `--dspark-config` `draft_window_state` (`AttentionMetadataBuilder.state_owner`, read through `ModelRunner.state_builder`).

After pool sizing, the runner combines that capability with the optional `PagedStateCheckpointSpec` in one validated `StateRuntime`. COPY requires a spec with the same versioned layout id; FORK and NONE forbid one. The nested runtime wire payload is reconstructed once in `EngineCore` and passed explicitly through the scheduler to `BlockManager`, so neither `Config` nor downstream constructors can observe an invalid transfer/spec combination.

*Fork* (`StateTransfer.fork(n)`, GDN). At a rung the request hands its group to the index and takes a fresh one; for exactly one forward it then reads the handed-over group and writes the new one (`non_spec_state_indices_in_tensor` / `non_spec_state_indices_tensor`). A checkpointed group is never written again, which is what makes it safe to share. Resuming is the same move in reverse. The cost is that the *next* forward is bound: it has to leave the replacement self-contained, which takes `n` committed tokens.

*Copy* (`StateTransfer.copy(layout_id)`, DeepSeek-V4). The resident request keeps one contiguous Active Slot ([`EntryMajorArena`](../atom/model_ops/attentions/pool_layout/entry_arena.py)); an immutable checkpoint scatters that slot's canonical byte stream across an ordered set of arbitrary PAGE units, so the owner is not disturbed and checkpoint allocation does not require a large contiguous extent.

*Replay* (`StateTransfer.replay()`, DeepSeek-V4.1 under `--encoder-swa-bounded-replay`, its default). Nothing is kept: `successor_room` is `inf`, so no rung, anchor or demand checkpoint is placed and no prefill chunk is cut for one. A hit resumes at any hash-block boundary; `BlockManager.replay_start` moves the forward's start one hash block back, and the backend recomputes those tokens into a fresh slot without writing what the prefix cache holds. The scheduler budgets the chunk from the same start, records where the request resumed (`Sequence.replay`, carried on `ScheduledBatch.replaying`), and the reported hit stays there; prefix-hit metrics and block publication count from there too.

Independently of the transfer, a model may ask that the forward finishing a prompt run at least `Config.min_final_prefill_rows` rows (DeepSeek-V4.1's decoder bounded replay); `replay_start` moves a resume closer to the prompt's end back onto the hash-block grid to give it them, on a resume that keeps its state too (a later chunk, a checkpoint hit). A forward that backs off counts its long-prefill cap from where it resumed, and waits rather than end at or below that point (`Scheduler._waits_below_resume`; a DeepSeek-V4 bounded replay excepted, below).

*Bounded replay* (DeepSeek-V4 under `ATOM_DSV4_STATE_REPLAY=1`, with its copy transfer). A V4 window is local: layer l's window at H depends only on layer l-1 over the last W positions, so recomputing `Config.state_replay_tokens` = `W + (L-1)(W-1)` tokens below a hit, with the compressed history read from the cache, rebuilds every layer's window exactly. `can_allocate` keeps a hit that reaches past the nearest checkpoint by more than that (`_replay_hit`, `Sequence.replays_hit`) and restores nothing; `replay_start` starts the forward that far below it, and the forward is a `Replay` as above, so nothing below `until` is written, published or checkpointed. Unlike V4.1's, it may span forwards: a forward picking up where one inside it ended continues it (`_resume_prefill`, keeping `until` and `Replay.start`, below which no window row is read), and admission does not hold it back for a step that can pass the hit, which a budget narrower than the replay never gives. By the hit the replay has rebuilt the state whole, so the prompt-end anchor or a rung may land right on it (`scheduler._cut_floor`): a prompt sent again, whose anchor is its hit, restores instead of replaying again. A replayed hit records no demand, which would cost every replay admission a forward and a checkpoint write for a branch at that exact hit; such a branch replays again. The rows a replay recomputes are reported as reuse lost for want of a checkpoint, not as a hit (`prefix_cache_hit_tokens`, the cache stats). Under LMCache MP offload (the one KV connector a replay runs beside) a replay may end past the HBM prefix, at the PAGE KV LMCache holds: the request parks while that KV alone is loaded (`Sequence.replay_kv_load`), then resumes as a replayed hit below it, or below the HBM hit if the load did not run.

*Rebuilt boundary* (a per-request state that holds only a request's trailing positions: the DSpark draft's window ring under `--dspark-config '{"draft_window_state": true}'`, which its state provider declares as a `StateRebuild`, `Config.state_rebuild`; None for every other config). Such a state is not the request's history: it holds the last `StateRebuild.tokens` positions (the ring's `ring_tokens`), and a prefill writes them from the target's hidden states row by row, so a forward starting at least that far before the prompt's end has written all of it by that end, with no image restored. An offload joint boundary (`BlockManager._joint_kv_boundary`) takes such a boundary in place of the furthest rung when it reaches further: `_rebuild_boundary` is the furthest boundary on the joint chunk grid that is `StateRebuild.tokens` or more before the end and past the blocks the HBM hit still holds, so every block the forward writes is the request's own. The request loads the tier's KV up to it and resumes there on a fresh state slot: the resume hash is none, the state leg is the forward itself (`OffloadJointRecord.rebuilds_state`), and the joint funnel and the `joint kv:` log line count it as `state_rebuilt`. Until the forward has passed the boundary plus `StateRebuild.resume_read_tokens` (the rows a resume from a checkpoint reads back: the draft's window), a resume would still read the fresh slot's previous occupant's rows, so no checkpoint is cut or kept below that point (`OffloadJointRecord.state_floor`, which `checkpoint_cut` and `checkpointers_at` read through `BlockManager.state_floor`); a cut may land on it. The floor outlives the boundary when the load lands and goes with it everywhere else (`drop_boundary`, `reset_joint`). A target's own state (`STATE_MODEL_TYPES`: GDN, KDA, the V4 compressor ring) is the request's history and is never rebuilt this way.

An image holds part of a slot, not all of it (`PagedStateCheckpointSpec.image_bytes`, sized from `AttentionMetadataBuilder.checkpoint_image_bytes`). A resumer starts at the boundary the checkpoint was taken on, and a compressor that pools `ratio` tokens with no overlap begins its first pool exactly there — so every row it reads is one it writes, and the checkpoint owes it nothing. DeepSeek-V4's HCA state is 52% of a slot and entirely dead on that argument, which is what `EntryField.in_checkpoint=False` declares; the sliding windows next to it are a sliding window, so every row a window position reaches is carried. The rows *between* them are not: a class interleaves its layers' windows so one index formula can serve every layer of it, and the rows that construction skips are reachable by no `(layer, position)` pair at all, so nothing writes or reads them (`UnifiedPoolGeometry.entry_row_runs`). Leaving them out costs 17.3% of the entry on the DSpark configuration and makes the image no longer a subsequence of the slot's rows — which is why a reader at the wrong version would gather every window row shifted. Both rules are named in `layout_id` (`nocopy=`, `entry=packed`) and fenced by its version, because two workers disagreeing about either would read one image at two layouts. It holds only while every ratio the model declares divides the quantity a checkpoint is aligned to -- `kv_cache_block_size * decode_context_parallel_size`, not `block_size` -- which `_assert_ratios_divide_the_alignment` enforces at startup against `hf_config.compress_ratios`. Nothing downstream has to cooperate, which is what makes a decode boundary checkpointable at all — see below. The bytes still need a forward to move them, so `checkpoint` records the intent and keeps the record invisible in `COPYING` state. When the next real batch is built, `BlockManager.take_state_maintenance_ops` is the only drain: it returns one typed `StateMaintenanceOps` containing Active Slot relocations, checkpoint stores and checkpoint restores. `ScheduledBatch.state_maintenance_ops` carries that bundle, and `AttentionMetadataBuilder.build` issues every operation except the post-forward stores on the compute stream before the forward — one place every execution path passes through exactly once per batch. The post-forward stores (`StateMaintenanceOps.post_forward_stores`, a P/D producer's late prompt-end anchor) run on the same stream right after the forward and its draft KV writes (`ModelRunner._run_post_forward_state_stores`). An empty batch does not drain the bundle. Publishing the checkpoint only after its store has ridden a real batch stops a resumer claiming bytes that do not exist yet.

Under fork, when no second group is free the request can adopt the checkpoint group, spending it rather than sharing it. Copy never adopts PAGE fragments as an Active Slot: a hit first obtains a complete contiguous Active Slot and then gathers the checkpoint into it; without a free Active Slot, admission waits.

**Where checkpoints land.** One ladder for every state class: a rung every `--state-checkpoint-interval-tokens` (default 8192) of context. Whether a class takes a given rung comes down to one comparison — how many tokens the *next* forward carries, against that class's `successor_room`. `BlockManager.checkpointers_at` takes the first as an argument (prefill passes what is left of the prompt, decode passes one token) and returns the classes that qualify; `checkpoint_limit` is the same rule solved for prefill's last qualifying rung and `checkpoint_cut` turns it into a chunk boundary, which the scheduler needs up front (`_finalize_prefill_chunk`). Everything else follows from the one comparison: GDN's `fork(1)` always qualifies — its `causal_conv1d` write paths all store the full window to the output slot — V4's `copy(layout_id)` reports 0 and so does too, and a rolling class needing a long hand-over simply never qualifies mid-generation. A backend with no transferable state at all declares `StateTransfer.none()`, which is `inf` on this scale; it is a separate kind rather than a token count precisely because `copy(layout_id)` has to report a real 0 and the two would otherwise be the same number. `hash_blocks` calls `checkpoint` only on an exact position match: a forward that overshoots a rung holds state ahead of the hash it would be filed under. An interval off the hash-block grid is snapped down in `BlockManager.__init__` so every rung has a block hash.


**Checkpoints past the prompt.** A long answer crosses rungs the prompt never reached, and a follow-up turn replaying the conversation wants to resume from them — which is also why generated blocks enter the prefix cache at all (`hash_decode_blocks`, bounded by the committed KV length). The room test gates this with no special case: one decode token satisfies GDN's `fork(1)` and V4's `copy()` alike. Two things are gated explicitly in `Scheduler._checkpoint_room` — a request stopping on this step (nothing follows it: no forward to fork into, no batch to copy on) and speculative decode *for a forking class*. The spec exclusion has two independent reasons and either alone is decisive: the spec path's state index tensor has no read-side counterpart, so a fork must never reach it; and a spec step commits `1 + accepted_drafts` tokens, which is what a fork's successor actually gets — the rest is rolled back and re-forwarded — so no promise made when the checkpoint is decided can be kept, and by the time acceptance is known the state is already split across two groups that no single read index spans. That second reason is why DeepSeek-V4 copies rather than forks: it is the only way to checkpoint a decode boundary, which is exactly the boundary multi-turn reuse resumes from. Prefill checkpointing stays live on forking models because `min_fork_tokens` keeps prompt behind every rung and prompt always forwards down the non-spec path. Arithmetic for both compressor rings, replayed from `compress_plan.py`: `logs_claude/verify_v4_min_fork.py`.

**Checkpoints where someone asked for one.** The grid is a guess about where reuse will want to resume; the requests themselves know. Whenever the state gates cut a hit short, `can_allocate` asks the same question a second time with every ladder assumed dense (`resumable_hit(..., assume_checkpointed=True)`), and the gap between the two answers is reuse that exists and is being declined only for want of a checkpoint. `BlockManager._record_checkpoint_demand` turns that into one extra rung for that seq (`Sequence.checkpoint_demand_pos`), which `checkpoint_cut` cuts a chunk at and `checkpointers_at` accepts — off the same field, so the cut and the keep cannot drift. It is decided at admission, where the counterfactual and the admitted hit are both in hand: the hit survives only as `num_cached_tokens`, which the scheduler advances as chunks land, and under pipeline parallelism is already past the chunk by the time `hash_blocks` runs. The request that discovers the gap is the one that pays for it, which is the right way round: it collects none of that reuse and has to compute the prefix anyway. The counterfactual must keep every *other* class's gate applied — a boundary some other class cannot resume from either is not worth checkpointing this one at — and demand below one interval is dropped, so a workload that keeps no checkpoints today gains no chunk cuts from this. The property is self-limiting: the first request finds nothing cached, the second finds the gap and pays one cut, and the third hits outright and finds no gap. `Lost-to-checkpoint` in the cache-stats line is the gap, measured; it falling to zero is the feature working.

**What the interval is pacing.** A checkpoint costs the request that takes it a forward: its prompt gets cut at the rung, and the extra forward is paid whether or not anyone ever resumes from it. That cost is the same under both mechanisms — a checkpoint holds the state as of the end of a forward, so the forward has to end on the boundary either way. Copy additionally consumes PAGE capacity and runs one descriptor-driven scatter or gather per checkpoint or resume; the physical PAGE ids need not be contiguous. That is why the interval counts tokens rather than blocks, and why a prompt shorter than one interval checkpoints nothing at all — on a workload of short, mutually-distinct prompts the hit rate is 0 by construction, so the feature has to be free there. Measured on Qwen3.5-27B tp2 at ISL/OSL 1024/1024, checkpointing unconditionally at the last eligible boundary cost 17.5% of total throughput for zero resumes.

### Allocation (`allocate`)

Called during prefill scheduling for new sequences:

```python
def allocate(self, seq: Sequence):
```

**KV Cache allocation:**

1. Claims the hit blocks `can_allocate` found. On the fast walk (`ATOM_PREFIX_FAST_WALK`) it takes the ids of the seq's last walk as one run (`kv.claim_many`), after checking only that their hashes still resolve to them (no check while `kv.index_version` is unchanged). Otherwise, and for a joint tail past that run, it names each block from the prompt chain (`_prompt_hashes`) and claims `kv.lookup(h)`. It compares no tokens: the walk did (the last hit block on the fast walk, every hit block on the per-block walk).
   - `kv.claim(block_id)`: `ref_count += 1` if live, otherwise take it off the free list with its contents intact. Deliberately not `kv.allocate`, whose reset would drop the hash and destroy the entry for everyone else.
   - A hash evicted since the probe stops the claim there and lowers the cached count to what was claimed.
2. The rest of the block table is fresh blocks (`_fresh_block`: `kv.pop()` then `kv.allocate()`), and `seq.num_cached_tokens` is the cached blocks times the hash block size.
3. Full blocks are registered after their forward by `hash_blocks` (`kv.publish(block_id, h, token_ids)`), which also revokes another hash the block was still indexed under: indexed content never changes.

**Per-request cache allocation (if `seq.has_per_req_cache`):**

Pops `state_slots_per_req` indices from the state pool's free list into `seq.state_slots` — one committed state plus a rollback slot per speculated token. They need not be adjacent, and nothing downstream may reconstruct the set by arithmetic on a base. `seq.state_slot` is a property over element 0: the one every non-speculative path reads and writes, and the one a checkpoint is. The resident Active Slot's bytes were already taken out of the budget at sizing time.

On a fork checkpoint hit, the slot holding the checkpoint is claimed as `seq.state_fork_src` and the request writes a fresh slot for one forward. On a copy checkpoint hit, the request keeps its newly allocated Active Slot and queues a PAGE gather into it in the batch's `StateMaintenanceOps`. Either way the checkpoint is **one** slot wide — a resumed prefix has no speculation to roll back — so a resume costs the pool exactly what a cold start does.

### Deallocation (`deallocate`)

Called when a sequence finishes or is preempted:

```python
def deallocate(self, seq: Sequence):
    self.kv.free_many(reversed(seq.block_table))
    seq.num_cached_tokens = 0
    # ... checkpoint intents that describe this slot's bytes die with it:
    # `forget_pending` for a queued PAGE store, `cancel_midstep` for a
    # reservation whose forward is not going to run.
    del seq.block_table[:]
    if seq.has_per_req_cache and seq.state_slots:
        self.state.release_many(seq.state_slots)
        self.state.drop_reader(seq.state_fork_src)
        seq.state_slots = []
        seq.state_fork_src = -1
```

**KV Cache deallocation:** Blocks are released in reverse order. Shared blocks (with `ref_count > 1` from prefix caching) are not freed until all referencing sequences release them.

**Per-request cache deallocation (if `seq.has_per_req_cache`):**

1. Returns **every** slot the seq held — `release_many`, not one `release`. The committed slot and its speculation scratch go back together; the scratch is this request's alone and means nothing to the next one. Releasing only `state_slots[0]` leaks `num_spec` slots per request, which admission then cannot see. With transfer slots, `BlockManager.__init__` binds the pool's `release_many` to one that hands a transfer slot back to its own list.
2. Drops the pending fork source: no next forward is going to read it, so it should not sit out a pass for a reader that no longer exists.
3. Clears `state_slots` and `state_fork_src`.

A checkpoint the seq resumed from is not released here — it went back to the free list under the state index when it was taken, and it is read-only.

#### P/D producer: state transfer slots

A P/D producer keeps a finished request's KV blocks until the decode takes them, which can be seconds when the decode is full. Without transfer slots it keeps the request's state slots for that time too, and those requests can fill the state pool (`max_num_seqs` x slots per request) and block new prefills.

`"state_transfer_slots": N` in a MoRIIO producer's `--kv-transfer-config` adds N slots at the top of the state pool, which admission never hands out:

- **Finish.** When a request finishes with a hand-off, `Scheduler._stage_state_for_send` moves it to a free transfer slot (`BlockManager.move_state_to_transfer_slot`) before `request_finished` advertises the slot to the decode. Its live slots go back to admission at once; its KV blocks stay deferred as before.
- **Copy.** `MoRIIOConnectorMetadata.state_stages` carries the (live slot, transfer slot) pair to the workers on the next step or idle tick. `ModelRunner._process_kvconnector_output_relocating` (bound over `process_kvconnector_output` at sizing) copies it with the builder's `relocate_state_slots`, ahead of the next forward on the same stream, and hands the pairs to the connector (`note_state_stages`), which records a CUDA event after the copy and pushes from the transfer slot only once it has fired. Without transfer slots none of this runs: the metadata is a plain `ConnectorMetadata` and the runner never reads `state_stages`.
- **Fallback.** A request keeps its live slot when every transfer slot is taken.
- **Sizing.** Each transfer slot costs one state slot's bytes per rank, taken from the KV budget (Kimi-K3 TP8 at DSpark size 2, with an fp32 SSM state: 57.4 MB, or 71.0 MB under ReplaySSM, whose records are part of the slot). A request uses one whatever its DSpark size. Size N for the finished prefills that wait for the decode at once; P's `max_num_seqs` is a reasonable start.
- **Scope.** The KDA/GDN builder sizes them only for MoRIIO as the producer's only connector. Set anywhere else (a consumer, Mooncake, `kv_connector: multi`, a model other than KDA/GDN), the key sizes nothing and the runner logs a warning. A value that is not a non-negative integer is refused at startup. The split is logged at startup, and a `[Transfer Slots]` line after `[Pool Pressure]` reports `used/total, moved, found full`.

### Can-allocate and can-append checks

```python
def can_allocate(self, seq: Sequence, record: bool = True, *,
                 block_hashes: list[int] | None = None) -> int:
    """Return cache-hit hash blocks (>=0) if seq fits, else -1."""

def can_allocate_memoized(self, seq: Sequence) -> int:
    """can_allocate(seq, record=False) over a walk memoised per seq."""

def record_allocation(self, seq: Sequence, num_cached_blocks: int,
                      block_hashes: list[int]) -> None:
    """Commit the joint boundary after the scheduler accepts the fit probe."""

def append_blocks_needed(self, seq: Sequence, num_new_tokens: int = 1,
                         lookahead: int = 0) -> int:
    """Page demand for the selected decode extension."""
```

`can_allocate` checks the full per-request state-slot reservation and PAGE-unit
capacity. Its cache hit incorporates KV, SWA and state-checkpoint availability.
With `record=False`, it leaves joint-load fields and joint-boundary counters
uncommitted; checkpoint demand/end and hit instrumentation still refresh.
Checkpoint demand counters deduplicate per request.

A probe is a walk followed by an evaluation. The walk (`_walk_prefix`) finds
the contiguous run of prompt blocks in the KV index. It reads the seq's prompt
chain (`_prompt_hashes`): the chain the frontend shipped, adopted once its block
size, seed, length and prompt-token fingerprint match and three of its links
rehash equal here, or else hashes the engine computed, up to a little past the
first miss. `hash_blocks` publishes prompt blocks under the chain's hashes and
hashes only the blocks it does not cover (the rest of a cold prompt with no
shipped chain, and completion tokens, which never enter the chain). So a
prefill hashes each prompt block at most once on the scheduler thread, and none
when the shipped chain is adopted (`register_received_prefix` and
`acquire_offload_prefix` still hash the blocks they handle). The evaluation applies the SWA and state
gates, the bounded replay, the checkpoint demand/end, the count of hit blocks
already in use, and the fit. `allocate` claims the block ids the seq's last
walk found, unless the index changed under them.

A P/D receive skips the state gate: its producer writes the per-request state
whole (`supplies_state`). Admission then lowers its hit to the prefix the receive
keeps (`pd_receive_block_offset`), and it gets private blocks for the rest. A
Mooncake receive keeps the whole hit when the producer's paging allows it. So
does a MoRIIO push over RDMA of an MLA model (dense, or Kimi-K3's hybrid) or of
MiniMax-M3 to a decode without DCP, from a producer with the same `block_size` and
`dcp_size`.
Any other MoRIIO receive keeps none.

The probes that run every tick (the delayer's head check and probe, the DP
chunk-cost estimate, with `ATOM_PREFILL_SHORT_FIRST_ROWS` the prefill
order's walk of the waiting queue, with `ATOM_SCHED_SHORTEST_FIRST_AGE_S` the
shortest-first sort, and with `ATOM_SCHED_PARTIAL_RESERVE_TOKENS` the
partial-reserve count) call `can_allocate_memoized`. It reuses a seq's walk until
a hash the walk read leaves the index or is remapped, or the hash at its first
miss is published (`ATOM_PREFIX_WALK_MEMO` lists every trigger), and runs the
same evaluation on every call, so it returns what `can_allocate` would. `allocate` revalidates only the ids it claims.

Decode checks `_has_page_units(append_blocks_needed(...))`, using the same
demand calculation as mixed admission, including speculative lookahead and
the active cache layout.

### May-append (decode extension)

```python
def may_append(self, seq: Sequence, num_new_tokens: int = 1):
```

Called during decode scheduling to extend a sequence's block table:

1. If the sequence length modulo `block_size` falls within `(0, num_new_tokens]`, or `block_size == 1`, a new block is needed:
   - Takes a block via `kv.pop()` + `kv.allocate()` and appends to `block_table`.
   - For `block_size == 1`, immediately computes and stores the hash.
2. If `seq_len % block_size == 0`, the last block is now full — computes and stores its hash using the chained prefix.
3. Otherwise the last block is partially filled with `hash = -1` (hash deferred until full).

## Prefix caching

Prefix caching enables sharing KV cache blocks across sequences that share a common prompt prefix, avoiding redundant computation.

### Hash function

ATOM uses `xxhash64` (via the `xxhash` Python library) for fast, collision-resistant block hashing:

```python
@classmethod
def compute_hash(cls, token_ids: list[int], prefix: int = -1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))
    h.update(np.array(token_ids).tobytes())
    return h.intdigest()
```

### Hash chaining

Blocks form a hash chain: each block's hash incorporates the previous block's hash as a prefix. This ensures that two blocks with identical token content but different preceding context produce different hashes.

- First block: `compute_hash(token_ids, prefix=-1)` (no prefix).
- Subsequent blocks: `compute_hash(token_ids, prefix=prev_block.hash)`.
- Only **full** blocks (where `len(token_ids) == block_size`) receive a hash. Partial blocks have `hash = -1` and are not cached.

### Cache lookup during allocation

`can_allocate` walks the prompt's hash chain against the KV index once; `allocate()` then:

1. **Hit:** claims the block ids that walk found (`kv.claim_many`), unless the index changed since. Otherwise it looks each block's hash up again (`kv.lookup(h)`, -1 on a miss).
2. **Miss (or first miss in chain):** once a block misses, all later blocks miss too (the hash is chained). Fresh blocks come from the free list.

Hash collisions: by default (`ATOM_PREFIX_FAST_WALK=1`) the walk compares tokens only on the last hit block (`kv.block(block_id).token_bytes == token_ids.tobytes()`), and every block if that one differs. A collision on an interior block alone is not caught, and the request reuses another prompt's KV. `ATOM_PREFIX_FAST_WALK=0` compares every hit block's tokens.

### Reference counting

- On allocation: `block.reset()` sets `ref_count = 1`.
- On cache hit for an in-use block: `ref_count += 1`.
- On deallocation: `ref_count -= 1`. Block returns to free list only when `ref_count == 0`.
- Shared blocks (prefix cache hits) have `ref_count > 1`.

### Enabling prefix caching

Set `enable_prefix_caching=True` in `Config`. When disabled, the hash lookup in `allocate()` is skipped entirely (`block_id` is always `-1`).

## Postprocessing

`Scheduler.postprocess()` is called after the model forward pass to update sequences with sampled tokens, check stop conditions, generate streaming output, and clean up finished sequences.

### Signature

```python
def postprocess(
    self,
    seqs: list[Sequence],
    fwd_output: ScheduledBatchOutput,
    stream_output_queue=None,
) -> list[Sequence]:
```

### Token appending

For each running sequence whose ID appears in `fwd_output.req_ids`:

- **Deferred output or speculative decode with EOS:** Replaces placeholder tokens in-place:
  ```python
  seq.token_ids[-num_placeholder:] = token_ids
  seq.output_tokens[-num_placeholder:] = token_ids
  ```
- **Normal path:** Calls `seq.append_token(token_id)` for each accepted token, which appends to `token_ids`, updates `output_tokens`, `last_token`, and `num_tokens`.

### Stop condition checking

The postprocessor checks stop conditions in priority order:

1. **Stop token sequences:** Compares the tail of `seq.token_ids` against each entry in `seq.stop_token_sequences`. Also checks the MTP-adjusted position for speculative decode. Sets `leave_reason = "stop_sequence"`.
2. **EOS token:** If `self.eos_token_id` appears in the accepted tokens and `seq.ignore_eos` is `False`. Sets `leave_reason = "eos"`.
3. **Stop token IDs:** If any accepted token is in `self.stop_token_ids` (from `Config.stop_token_ids`, derived from the model's generation config). Sets `leave_reason = "stop_{token_id}"`.
4. **Max tokens:** If `seq.num_completion_tokens >= seq.max_tokens`. Sets `leave_reason = "max_tokens"`.

### Stream output

When `stream_output_queue` is provided, the scheduler creates a `RequestOutput` for each processed sequence:

```python
request_output = RequestOutput(
    request_id=seq.id,
    output_tokens=output_tokens_list,
    finished=(leave_reason is not None),
    finish_reason=leave_reason,
)
```

`RequestOutput` fields:

| Field | Type | Description |
|---|---|---|
| `request_id` | `int` | Sequence ID |
| `output_tokens` | `list[int]` | Newly generated tokens since last callback |
| `finished` | `bool` | Whether the sequence is done |
| `finish_reason` | `Optional[str]` | One of: `"eos"`, `"max_tokens"`, `"stop_sequence"`, `"stop_{token_id}"`, or `None` |

Stream outputs are batched and put onto `stream_output_queue` via `put_nowait`.

### Sequence cleanup

For finished sequences:
1. Set `seq.status = SequenceStatus.FINISHED`.
2. Call `block_manager.deallocate(seq)` to free KV cache blocks.
3. Remove from the `running` deque.
4. Return in the `finished_seqs` list.

### Placeholder insertion

When speculative decoding or deferred output is active, placeholder EOS tokens are appended to still-running sequences to reserve KV cache slots for the next step:

```python
if need_placeholder:
    for seq in seqs:
        if seq.status == SequenceStatus.RUNNING:
            for _ in range(seq.num_placeholder):
                seq.append_token(self.eos_token_id)
```

The placeholder count is determined as follows:

- **For sequences processed in this step** (had output in `fwd_output`): always `1 + mtp_k`, regardless of mode.
- **For sequences not processed** (skipped in this step): the count depends on the batch-level mode:
  - Deferred output + speculative: `mtp_k + 1`
  - Deferred output only: `1`
  - Speculative only: `mtp_k`

## Speculative decoding integration

ATOM supports Multi-Token Prediction (MTP) speculative decoding, where a draft model proposes `mtp_k` additional tokens per step.

### Scheduler tracking

```python
self.use_spec = config.speculative_config is not None
self.mtp_k: int = config.speculative_config.num_speculative_tokens if self.use_spec else 0
self.total_draft_tokens = 0
self.total_accepted_tokens = 0
```

Note: `SpeculativeConfig` currently enforces `num_speculative_tokens == 1`.

### Draft tokens in scheduling

During decode scheduling:
- If `seq.spec_token_ids` is non-empty, the draft tokens are recorded in `scheduled_spec_decode_tokens[seq.id]`.
- `num_new_tokens = mtp_k + 1` (1 target + `mtp_k` draft tokens), so `may_append` reserves enough block space.
- The `ScheduledBatch` carries `num_spec_step = mtp_k` and the `scheduled_spec_decode_tokens` dict.

### Acceptance statistics

```python
def update_spec_stats(self, num_accepted_tokens):
    self.total_draft_tokens += self.mtp_k
    self.total_accepted_tokens += num_accepted_tokens - self.mtp_k
```

Every 1000 draft tokens, the acceptance rate is logged:

```
[MTP Stats] Total draft tokens: 5000, Accepted: 3750, Acceptance rate: 75.00%
```

### Draft token storage on sequences

After postprocessing, accepted draft token IDs for the next step are stored on the sequence:

```python
if draft_token_ids and seq.id in draft_token_ids:
    seq.spec_token_ids = draft_token_ids[seq.id]
```

These are picked up by the scheduler on the next `schedule()` call.

## Sequence management

The `Sequence` class represents a single request throughout its lifecycle.

### Constructor

```python
class Sequence:
    def __init__(
        self,
        token_ids: list[int],
        block_size: int,
        sampling_params=SamplingParams(),
        stop_token_sequences: list[list[int]] = None,
        stream_callback: Optional[Callable[[Any], None]] = None,
        id=None,
    ):
```

### Core fields

| Field | Type | Description |
|---|---|---|
| `id` | `int` | Auto-incrementing unique ID (from `itertools.count`) |
| `token_ids` | `list[int]` | Full token sequence (prompt + completion) |
| `block_size` | `int` | KV cache block size (from config) |
| `status` | `SequenceStatus` | Current lifecycle state |
| `type` | `SequenceType` | Current step type (`DUMMY`, `PREFILL`, `DECODE`) |
| `num_tokens` | `int` | Total tokens (prompt + completion); property with setter that also updates `num_blocks` and `last_block_num_tokens` |
| `num_prompt_tokens` | `int` | Number of prompt tokens (fixed at init) |
| `num_cached_tokens` | `int` | Tokens served from prefix cache |
| `block_table` | `BlockTable` | Ordered block IDs assigned to this sequence. An `array("i")` subclass carrying a `version` that every non-append mutation redraws, so the forward RPC can ship only the ids appended since the previous step |
| `has_per_req_cache` | `bool` | Whether the model's attention type maintains per-request state outside the paged KV pool (set at sequence init; True for GDN-based models, future stateful attentions) |
| `state_slots` | `list[int]` | Every stateful-attention slot the sequence holds, in allocation order: `[0]` is the committed state, `[1:]` is speculation rollback. Not adjacent, and no backend may rebuild the set by arithmetic on a base. Assigned by BlockManager during allocation, `[]` if unallocated |
| `state_slot` | `int` | Property over `state_slots[0]` — the slot the forward reads and writes, the one a fork gives away, the one a checkpoint is. `-1` when the sequence holds none |
| `state_fork_src` | `int` | Slot the next forward READS its incoming state from when a state fork is pending; `-1` (read == write) otherwise. Always a single slot: a checkpoint is one slot wide. Set by BlockManager on publish/resume, cleared by the scheduler once a batch has carried it |
| `last_token` | `int` | Most recently appended token ID |
| `temperature` | `float` | Sampling temperature (from `SamplingParams`) |
| `max_tokens` | `int` | Max completion tokens (from `SamplingParams`, default 64) |
| `ignore_eos` | `bool` | Whether to ignore EOS tokens (from `SamplingParams`) |
| `stop_strings` | `Optional[list[str]]` | Stop strings (from `SamplingParams`) |
| `stop_token_sequences` | `list[list[int]]` | Token-level stop sequences |
| `stream_callback` | `Optional[Callable]` | Per-sequence stream callback |
| `output_tokens` | `list[int]` | Cache of newly generated tokens |
| `spec_token_ids` | `list[int]` | Speculative draft token IDs for next step |
| `num_placeholder` | `int` | Number of placeholder tokens inserted for speculative/deferred output |

### Timing fields

| Field | Type | Description |
|---|---|---|
| `arrive_time` | `float` | Timestamp when the sequence entered the scheduler |
| `first_token_time` | `float` | Timestamp of the first completion token (TTFT measurement) |
| `leave_time` | `float` | Timestamp when the sequence finished |
| `leave_reason` | `str` | Reason for finishing (e.g., `"eos"`, `"max_tokens"`, `"stop_sequence"`) |

### Computed properties

| Property | Returns |
|---|---|
| `num_completion_tokens` | `num_tokens - num_prompt_tokens` |
| `prompt_token_ids` | `token_ids[:num_prompt_tokens]` |
| `completion_token_ids` | `token_ids[num_prompt_tokens:]` |
| `num_cached_blocks` | `num_cached_tokens // block_size` |
| `is_finished` | `status == SequenceStatus.FINISHED` |

### num_tokens setter

Setting `num_tokens` triggers derived field updates:

```python
@num_tokens.setter
def num_tokens(self, value):
    self._num_tokens = value
    self.num_blocks = (value + self.block_size - 1) // self.block_size
    self.last_block_num_tokens = self._num_tokens - (self.num_blocks - 1) * self.block_size
```

### Lifecycle

```
                          allocate blocks
   add(seq) ---------> WAITING ---------> RUNNING (PREFILL)
                          ^                    |
                          |                    | next schedule() step
                     preempt()                 v
                          |              RUNNING (DECODE) <--+
                          +--- can't append    |             |
                                               | stop condition met
                                               v
                                           FINISHED
                                               |
                                               | deallocate blocks
                                               v
                                         (removed from running)
```

### SequenceStatus enum

| Value | Meaning |
|---|---|
| `WAITING` | In the waiting queue, pending prefill |
| `RUNNING` | Actively being processed (prefill or decode) |
| `FINISHED` | Stop condition met, blocks deallocated |
| `EXIT_ENGINE` | Sentinel for engine shutdown |

### SequenceType enum

| Value | Meaning |
|---|---|
| `DUMMY` | Initial state before scheduling |
| `PREFILL` | Currently in prefill phase |
| `DECODE` | Currently in decode phase |

## Source files

| File | Description |
|---|---|
| `atom/model_engine/scheduler.py` | `Scheduler`, `ScheduledBatch`, `ScheduledBatchOutput` — scheduling algorithm, postprocessing |
| `atom/model_engine/engine_stats.py` | `EngineStats` — speculative-decode acceptance, prefix-cache hit, and throughput statistics |
| `atom/model_engine/mixed_profile.py` | Real mixed attention workspace profiling before KV sizing |
| `atom/spec_decode/aux_capture.py` | Runtime aux capture for compiled target forwards |
| `atom/model_engine/block_manager.py` | `Block`, `BlockManager` — paged KV cache block pool, allocation/deallocation, prefix caching with xxhash64 |
| `atom/model_engine/sequence.py` | `Sequence`, `SequenceStatus`, `SequenceType` — request lifecycle, token management, timing |
| `atom/model_engine/request.py` | `RequestOutput` — streaming output dataclass with `request_id`, `output_tokens`, `finished`, `finish_reason` |
| `atom/config.py` | `Config` — scheduling-related fields (`max_num_seqs`, `max_num_batched_tokens`, `kv_cache_block_size`, `enable_prefix_caching`, `scheduler_delay_factor`), `SpeculativeConfig` |
| `atom/sampling_params.py` | `SamplingParams` — `temperature`, `max_tokens`, `ignore_eos`, `stop_strings` |

## Mixed prefill and decode on DeepSeek V4

`--enable-mixed-prefill-decode` packs a batch as `[prefill | decode]`.
The feature requires chunked prefill and supports DSpark and prefill TBO
(`--enable-tbo`). Decode TBO (`--enable-tbo all`) remains refused.
Other attention families, chunked prefill off, M-RoPE, PCP, DCP, EPLB,
TR_HYBRID graph modes, speculative methods other than
DSpark, and speculative decoding with pipeline parallelism are rejected at
startup. RapidServe and P/D producer transports also reject the flag. For
speculative decoding, any `kv_producer` role (including offload and nested
MultiConnector entries) is refused using the scheduler's producer predicate:
profiling must not size a speculative workload that the scheduler disables.
Save-only offload without speculation remains eligible; its scheduler and
profile both use one token per decode row. Other backend compatibility checks
still apply. A lossless draft that would otherwise arm is also rejected with mixed
scheduling. Merely setting `ATOM_SPEC_LOSSLESS_SAMPLING` does not reject a model
that keeps greedy drafting or has no drafter; its existing fallback remains.
Expert parallelism alone does not enable EPLB.

### Scheduling

Prefill and decode share `max_num_batched_tokens`. A decode row costs
`mtp_k + 1` (the scheduler's effective speculative width) tokens, including speculative verification. The
scheduler reserves that demand for running decodes. When their append pages
fit, at least one eighth of the token budget remains for prefill progress;
otherwise the prefill budget is zero. At high decode load,
decode admission follows FCFS order. Tail requests may wait until earlier
decodes finish or the long prefill ends; this policy does not rotate them.

Mixed scheduling separates transfer completion from prefill execution. Before
selecting any chunk, it resolves ready P/D receives and adds their first-decode
demand to the existing decodes' reservation, even when the prefill budget is
zero. Requests that have no running slot retain their KV ownership and remain
eligible for pressure reclamation once their transfer is complete. Offload
completion instead makes a suffix prefill eligible; it does not skip that
prefill. Parked-transfer counts describe lifecycle accounting, not the presence
of admissible prefill work.

The scheduler snapshots existing decodes once, extends the snapshot for those
P/D promotions, and finalizes the budget before early loads, the delayer,
pending/cost/head probes, or actual admission. Partial prefills are excluded
from decode demand; completed prefills awaiting first decode are included.
New admission preserves the reserved append pages, including speculative
lookahead. This reservation does not allocate pages and covers only the current
tick. BlockManager holds the reservation before completion prioritization,
updates it after P/D promotion, and clears it when admission finishes. The
outer scheduling entry also clears it on early return or exception. Each
subsequent chunk therefore checks the current demand again.

If available page capacity, including reclaimable checkpoints, cannot cover
that demand, the prefill budget is zero. Continuation and new admission skip
chunk sizing and execution; transfer completion and decode scheduling continue.
Pressure reclamation considers settled waiting owners as well as running
requests, comparing arrival time before reclaiming a waiting owner ahead of a
running victim. Skipping a partial prefill preserves its position for subsequent
ticks. Reclaiming an offload resume also clears its parked accounting,
early-load entry and completed-load flags before readmission. The one-eighth
prefill token floor applies only when the page-capacity check passes.

### Attention execution

Dense and indexer projections, QK normalization, RoPE, and the output projection
run on the combined token tensor. The indexer consumes the intact quantized
Q-latent scale layout before its token-major outputs are sliced. The attention
tail dispatches the prefill and decode segments to their respective compressors,
indexer scoring, and sparse kernels.
The combined QK/RoPE kernel fuses decode SWA stores. Prefill tokens carry a
negative store mask, so their window is written only after prefill attention
has consumed the preceding chunk's KV.
BF16 attention writes each segment's output into its consumed query slice;
FP8 attention allocates a separate BF16 output buffer.

`ScheduledBatch.slice_rows` owns the distinction between request fields,
token fields, request-keyed maps, and filtered state/page rows. It rejects
unclassified fields rather than passing parent data through to a segment.
The V4 builder passes resolved rejection counts explicitly to decode
preparation, which calls `verify_ctx_lens` with decode-local counts even
when DSpark shrinks the query width to one. The V4 carrier
owns segment boundaries and a sampled-token row map shared by the LM head,
draft verification, and anchor settlement; Context does not duplicate them.

DSpark confidence scheduling on a mixed step computes and records verify lengths
only for decode requests. Prefill rows do not consume the decode throughput
budget; their drafts retain full width until their first decode proposal.

V4 owns separate publication banks for prefill metadata and decode metadata.
Each bank has its own host sources, device destinations, and H2D ownership.
They are allocated before memory profiling and follow forward-slot reuse.
The common builder exposes query lengths and decode spans. On a mixed step,
the runner publishes decode-local query metadata in the main bank; V4 publishes
the prefill spans independently in its private bank.

TBO splits mixed batches only when the cut lies inside prefill. Its first
microbatch is pure prefill and the second holds the remaining prefill tokens
and every decode token. Both use the same carrier construction and SWA-mask
rules as an unsplit mixed batch. Segment state is checked when that carrier
is built, rather than repeatedly in every model layer.
The builder stages, publishes, and finishes both segments before launching
the TBO workers. Prefill microbatch metadata lives in the private prefill
bank; the last mixed microbatch reuses the already-built decode metadata.
DSpark aux hooks share one live-context rule for draft suppression, offsets,
and token permutations. Eager fixed-buffer taps write directly; compiled
target regions use an opaque operation so replay reads the current destination.

### Startup memory profiling

Dummy warmup does not exercise V4 attention because KV has not been bound.
Mixed startup therefore binds a temporary KV pool and runs real forwards
before the serving pool is sized. It samples prefill-heavy, balanced, and
decode-heavy shapes within the configured token and sequence limits, at
short contexts, then with one prefill request and one decode request at the
maximum valid context. The remaining histories stay short, bounding logical
KV work instead of multiplying the context limit by maximum concurrency.
Both sweeps retain the full scheduled token and sequence shapes; the persistent
decode logits workspace is already included in the memory baseline.
Mixed DSpark shapes cover both full-width verification and q=1, retaining the
full draft width in both cases. With multiple DP ranks, both sweeps also run a
DP-unified pure decode batch on every rank. This covers the DP-sharded LM head and its
collective buffers when the head's own eligibility checks pass: native mode,
head TP size 1, a sharded `ATOM_DP_LM_HEAD_MODE`, and a vocabulary divisible
by a DP group larger than one; under `all2all` / `allgather`, a decode above
the mode's token bound (`ATOM_DP_LM_HEAD_MAX_TOKENS`; unset, measured at
warmup before this profile) tokens per rank runs the replicated head instead. When
the maximum decode is above that bound, the profile also runs the largest
decode at the bound, so the sharded head's buffers are still measured.
With mixed scheduling off, KV is sized from the dummy warmup's peak, and that
warmup runs the same DP-unified decodes (the maximum, and the one at the bound
when the maximum is above it) after its prefill.
Enabling DPA alone does not select that head.
The decode request count is bounded by both the sequence limit and the per-engine
`max_num_batched_tokens` divided by the full verification width (K+1 with DSpark,
1 without speculation). Each phase retains allocator cache across its own sampled shapes.
With or without DPA, bounded intermediate mixed and decode layouts also
contribute to the live and non-PyTorch peaks. All workspace layouts run at
short context. Intermediate layouts with prefill also run at long context:
their context-sized paged-index metadata remains live during the decode
segment. The maximum layouts run at long context in a separate cold-cache
pass that measures retained priming cache. Intermediate pure-decode probes
run only at short context; their transient workspace does not scale with
history length.
When TBO is enabled, each profiling and serving-priming sequence runs both the
configured mode and its unsplit fallback: a decode-only DP peer can veto
splitting without reducing the token budget. Both modes retain cache in the
same cold-cache priming pass, so their combined retained cache is budgeted.
Both TBO flags are restored on exit, including when a forward fails.

Old history can share a read-only zero page during this allocation profile;
current writes use private pages and state slots. Temporary KV bindings are
released before allocating the serving pool. The budget takes the larger of
the measured live peak and the cache retained by a separate cold-cache run
of the same ordered shapes used for serving priming, with temporary KV subtracted.
It also includes
the non-PyTorch and safety allowances. The graph estimate is saved from
ordinary warmup before the eager mixed sweep; mixed workspace is counted
once, without increasing graph-pool estimates. The sweep returns its peak
and non-PyTorch usage to a single final KV budget calculation. There is no fixed
5% mixed reserve. The sampled peak is configuration-dependent; it does not
prove that every future allocator fragmentation pattern is bounded. The graph
pool is separate from the retained eager cache; its existing estimate remains
an estimate, not a measured upper bound. Retained eager blocks cannot supply
the graph pool during capture, so capture-time headroom still needs validation
for the configured graph buckets and memory utilization.

With multiple DP ranks, warmup also forwards a maximum schedulable pure decode
batch before KV sizing, even with mixed disabled. Dummy decode does not access
the serving KV pool or recurrent state: GDN/KDA omit state metadata, and
Qwen4Exp QSA uses its scratch profiling path. The LM head and sampler execute
their decode path. Prefill and decode share one peak-memory measurement. The
head's eligibility checks still determine whether the DP-sharded collective
is selected. This includes ordinary
DP (`-dp N -tp 1`), not only `--enable-dp-attention`.
The decode shape uses the scheduler's full per-engine token and sequence bounds,
not the DP-divided prefill warmup budget. P/D producers use one token per request
without verification, even when a drafter is configured.

After allocating serving KV, mixed startup discards free cache left by KV
initialization, matching the profile's cold-cache priming pass. It then primes
the allocator on that pool before recording graphs, retaining the cache between
priming steps and through capture. It covers the largest prefill and decode segments,
including full-width DP-unified pure decode and both full-width and q=1 mixed
verification under DSpark. KV is allocated first so long-lived KV tensors do not split the large
free blocks intended for eager forwards. Native `ReqGraph` and `DraftGraph`
captures retain this cache in a scoped capture mode; native prefill recording
also keeps it. Direct model-owned `torch.cuda.graph` captures are outside this
retention scope.
There is no additional post-capture warmup, persistent mixed attention
workspace, or change to capture behavior with mixed disabled. Eager mode
performs the same priming without graph capture. Synthetic request history
and writes into KV/state are cleared in place. If the serving pool cannot back
all synthetic layouts, all ranks skip priming together and log the constraint.
Skipped priming uses ordinary cache-clearing capture behavior. Cache retention
is selected by successful priming, rather than by the mixed flag alone.
Rollout wake repeats priming when released graphs are recaptured: sleep may
have released serving KV and allocator cache. This adds the same synthetic
forward work to wake as to startup.

The workspace probes' cache high-water mark is reported separately: that history
is discarded, while the measured priming cache is included in the budget. The
largest-first ordering is a warmup policy, not a guarantee that every possible
request history will run without cache growth or allocation retries.
