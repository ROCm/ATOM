# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import array
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from itertools import count
from typing import Any, NamedTuple

import numpy as np

from atom.sampling_params import UNCONSTRAINED, SamplingParams


def new_token_ids(token_ids=()) -> array.array:
    """A sequence's token ids.

    An `array("i")` rather than a list for two reasons that both scale with
    context. The scheduler copies a slice of this into the flat
    `scheduled_tokens` buffer every step -- a whole chunk of it on a prefill --
    and from a list that is one CPython int unboxing per token, 0.28 ms for a
    16k chunk against 0.001 ms from an array. And a list of 100k ids costs
    3.4 MiB of boxed ints where the array costs 0.38.

    Behaves as a list for append/pop/index/len/iterate/slice-delete, and holds
    negative ids (the exit sentinel is -1). It does NOT compare equal to a
    list, which is why `stop_token_sequences` below is converted too, and why
    `BlockManager.compute_hash` pins its dtype.
    """
    return array.array("i", token_ids)


# Drawn once per table and once per non-append mutation of one, never reused.
# A `version` therefore names an epoch during which one specific table only
# ever grew, which is what `block_table_codec` needs to ship a forward's block
# tables as appends alone -- see `BlockTable`.
_block_table_versions = count()


class BlockTable(array.array):
    """A sequence's physical block ids, tagged with a mutation `version`.

    An `array("i")` rather than a list because every forward marshals these
    into the int32 `block_tables` buffer, where a list costs one CPython int
    unboxing per block (~17k per step at 50 seqs x 100k ctx) and an array is a
    memcpy. It behaves as a list for append/pop/index/len/iterate; it has no
    `.clear()` (use `del bt[:]`) and no `.copy()` (use `list(bt)`).

    `version` is what makes the table's own growth self-describing: it is
    redrawn by every mutation that is *not* an append, so

        same version and a length of at least n  =>  the first n ids are the
        same ids they were when that version was last observed

    with no need to re-read the prefix. `BlockTableDeltaEncoder` turns that
    into "send only the ids appended since the last step". Appends deliberately
    do not redraw it, so the hot path (`BlockManager.allocate` appending one
    block per decode step) keeps the inherited C `array.append` with no Python
    frame on top -- 40 ns against 36 for a plain `array`, which is the subclass
    method lookup and nothing else.

    A version is a global draw rather than a per-table counter so that a fresh
    table for a recycled request id can never look like a known one:
    independent tables never share a version. The RPC decoder may retain
    a version when it copies a row to append: those immutable snapshots share
    one prefix lineage, and equal lengths still identify identical contents.
    """

    __slots__ = ("version",)

    def __new__(cls, block_ids=()):
        return super().__new__(cls, "i", block_ids)

    def __init__(self, block_ids=()):
        self.version = next(_block_table_versions)

    # A copy is a different table and must draw its own version, or two tables
    # would answer for one. All three hooks are needed: `array` supplies its
    # own `__copy__`/`__deepcopy__`, which hand back a bare `array` and drop
    # the version silently, and its reconstructor leaves the attribute unset,
    # which surfaces much later as an AttributeError in whoever reads it.

    def __reduce_ex__(self, protocol):
        return _rebuild_block_table, (self.tobytes(),)

    def __copy__(self):
        return _rebuild_block_table(self.tobytes())

    def __deepcopy__(self, memo):
        return _rebuild_block_table(self.tobytes())


def _rebuild_block_table(raw: bytes) -> "BlockTable":
    table = BlockTable()
    table.frombytes(raw)
    return table


def _revises_block_table(name: str) -> Callable:
    """Wrap `array.array.<name>` so it redraws the table's version first."""
    inherited = getattr(array.array, name)

    def revise(self, *args):
        self.version = next(_block_table_versions)
        return inherited(self, *args)

    revise.__name__ = name
    revise.__qualname__ = f"BlockTable.{name}"
    revise.__doc__ = f"`array.array.{name}`, plus a new version."
    return revise


# Every `array` mutator that can disturb ids already in the table. The ones
# left out -- `append`, `extend`, `frombytes`, `fromfile`, `fromlist` and
# `__iadd__` -- only ever add past the end, which is exactly the case the
# version is defined to survive. Assigned in a loop so the reviewable artifact
# is this list rather than eight near-identical bodies.
for _mutator in (
    "__setitem__",
    "__delitem__",
    "__imul__",
    "byteswap",
    "insert",
    "pop",
    "remove",
    "reverse",
):
    setattr(BlockTable, _mutator, _revises_block_table(_mutator))
del _mutator


def new_block_table(block_ids=()) -> BlockTable:
    """A sequence's physical block ids. See `BlockTable`."""
    return BlockTable(block_ids)


class Replay(NamedTuple):
    """A prefill forward starting below the point its seq resumed at: that
    point -- the cache holds every row below it --, whether the rows below are
    the seq's state (a `replay` state transfer brought none; otherwise the
    state is the one at `until`), the tokens just before the forward, for
    state a backend derives from the preceding tokens (V4.1's Engram n-gram
    history, `Config.replay_history_tokens` of them), and where the replay's
    first forward started: a DeepSeek-V4 bounded replay may span forwards, and
    no row below that start is in the state it rebuilds. `Scheduler.
    _resume_prefill` always records it; 0 (no floor) is for a record built
    elsewhere, which no V4 forward reads."""

    until: int
    rebuilds: bool
    history_ids: tuple[int, ...]
    start: int = 0


class SequenceStatus(Enum):
    WAITING_FOR_REMOTE_KVS = auto()
    WAITING = auto()
    RUNNING = auto()
    # Client disconnected: the seq is still live (its KV must be freed via the
    # normal stop path). The scheduler finishes it at the next step (running) or
    # drops it when popped from `waiting`. Distinct from FINISHED so it still
    # rides one cleanup pass; is_finished() stays False until then.
    ABORTED = auto()
    FINISHED = auto()
    EXIT_ENGINE = auto()


class SequenceType(Enum):
    DUMMY = auto()
    PREFILL = auto()
    DECODE = auto()


def get_exit_sequence():
    exit_seq = Sequence([-1], 1)
    exit_seq.status = SequenceStatus.EXIT_ENGINE
    return exit_seq


def resumes_offload_prefill(seq) -> bool:
    """True when an offload load already settled and `seq` keeps its blocks.

    Such a request resumes its suffix prefill without matching the prefix
    again. Shared by the scheduler's admission and the offload connector's
    lookup prefetch, which must agree: a lookup sent for a request that skips
    the match is never consumed and only holds read locks.
    """
    return (seq.offload_loaded or seq.offload_load_failed) and len(seq.block_table) > 0


def leaves_media_on_prefill(kv_transfer_params: dict | None) -> bool:
    """True for a remote-prefill decode leg whose prefill kept the media.

    Such a leg runs on its prefill's expanded prompt ids with the `cache_seed`
    and `mrope_position_delta` the prefill returned, and cannot prefill
    locally: it has no media to put in the placeholders.
    """
    handoff = kv_transfer_params or {}
    return bool(handoff.get("do_remote_prefill")) and "cache_seed" in handoff


@dataclass
class OffloadJointRecord:
    """The KV-transfer offload/joint-load protocol state for one sequence.

    These six values were six flat attributes on `Sequence`, written from
    `BlockManager` and `Scheduler` and read back by the offload connector, with
    the joint subset re-initialised by hand in several places -- so a reset that
    forgot one field left a stale span the connector would then act on. Grouped
    here so the whole protocol state is one field (`Sequence.offload_joint`) and
    the joint boundary has one place to be dropped from (`reset_joint`).
    """

    # Content hash of a checkpoint the tier was asked to fetch back into
    # `state_slot`, or -1. Tells the scheduler to park, and tells the failure
    # path that `num_cached_tokens` is claiming undelivered state.
    load_hash: int = -1
    # The LMCache-resident KV prefix in tokens, as this admission's lookup
    # reported it -- the KV leg's ceiling. Written before `can_allocate`, which
    # is where the two legs agree on one boundary. 0 = no lookup.
    kv_prefix_tokens: int = 0
    # The LMCache-resident KV prefix with no regard for window state, in
    # tokens: how far the full-attention KV alone reaches, at or past
    # `kv_prefix_tokens`. Asked only where a bounded replay could use it
    # (`Sequence.replay_kv_load`). 0 = not asked or not answered.
    kv_only_tokens: int = 0
    # The boundary both legs of a joint load are aimed at, or 0. Chosen by
    # `can_allocate`: the rightmost checkpoint rung the LMCache KV prefix
    # covers. An aligned hit leaves `num_cached_tokens` at the HBM prefix
    # until both legs report. An unaligned hit lowers it to the chunk floor
    # at allocate time and refills `[floor, hbm)` privately. A failed leg
    # returns to that HBM hit (`hbm_hit_tokens`) when the hit's blocks and
    # state are still recoverable, and disowns to token 0 only when they
    # are not.
    boundary_tokens: int = 0
    # Content hash of that boundary's last block, for the state leg.
    boundary_hash: int = -1
    # Non-zero when the state leg is the forward itself
    # (`per_request_state.StateRebuild`): the request resumes at the boundary
    # on a fresh state slot, restoring or loading no checkpoint, and this is
    # the first position its state is whole for a resume, the boundary plus
    # `StateRebuild.resume_read_tokens`. Below it a resume would read the fresh
    # slot's previous occupant's rows, so no checkpoint is cut or kept there
    # (`BlockManager.state_floor`). Outlives the boundary when the load
    # lands, which clears only the boundary; goes with it everywhere else.
    state_floor: int = 0
    # How far the KV leg transfers, in tokens: the LMCache chunk that *covers*
    # the boundary above, which is at or past it. The request still only claims
    # the boundary -- see `_claim_after_load`.
    kv_tokens: int = 0
    # How far `allocate` claimed out of the HBM prefix cache, in tokens, and
    # where the KV leg starts. After allocate this is at or above
    # `num_cached_tokens`. A compressed hit past the gated hit claims resident
    # blocks above the HBM prefix. An unaligned hit lowers `num_cached_tokens`
    # to this floor, so the partial chunk is private rather than shared. The
    # blocks in `(hit, compressed_hit]` still hold this prompt's KV; claiming
    # them is what keeps the KV leg from paying LMCache to resend what the
    # pool already has.
    claim_tokens: int = 0
    # The gated HBM hit, in tokens, when `allocate` lowered
    # `num_cached_tokens` below it to refill a partial chunk. 0 when the hit
    # was not lowered. A failed joint resumes here instead of at token 0.
    hbm_hit_tokens: int = 0

    def reset_joint(self) -> None:
        """Drop the joint boundary and both of its transfer spans.

        The joint fields move together -- a boundary is meaningless without
        the KV span aimed at it and the prefix claimed below it -- so the
        sites that abandon a joint load in full clear them through here
        rather than by hand. Leaves `load_hash` and `kv_prefix_tokens`
        untouched: they are set on their own paths and are not part of the
        boundary this drops.
        """
        self.drop_boundary()
        self.kv_tokens = 0
        self.claim_tokens = 0
        self.hbm_hit_tokens = 0

    def drop_boundary(self) -> None:
        """Give the boundary up and leave the transfer spans as they are: the
        partial reset of a failed leg, a clamped claim or a boundary with no
        state behind it, whose callers settle the spans themselves."""
        self.boundary_tokens = 0
        self.boundary_hash = -1
        self.state_floor = 0

    @property
    def rebuilds_state(self) -> bool:
        """Whether the forward from the boundary rebuilds the state
        (`state_floor`) instead of a checkpoint restoring it."""
        return self.state_floor > 0


class Sequence:
    counter = count()
    # True only for a decode leg whose prefill kept the media, set in __init__.
    media_on_prefill_instance = False
    # ATOM_PD_EARLY_HANDOFF: the DP rank `CoreManager` dispatched the request
    # to, set on the front end's copy after its add frame is pickled. A class
    # default, so an unset rank adds nothing to the pickled state.
    pd_routed_dp_rank: int | None = None

    # Routed-expert replay state. Class defaults, assigned on an instance only
    # by the R3 paths, so with R3 off none of it is in a pickled sequence.
    # MoE routes: int16 [seq_len-1, layers, top_k], in a buffer whose capacity
    # doubles as it grows; a patch is written at its absolute position.
    # `_routed_expert_rows` is the live length; the tail is unused.
    _routed_expert_buf: np.ndarray | None = None
    _routed_expert_rows: int = 0
    # Positions some scheduled forward already returns routes for since the
    # last preemption; a prefix-cache hit past it has its rows read from the
    # cache.
    routed_forwarded_end: int = 0
    # First position whose routes a scheduled forward still owes (its patch
    # not yet received), or None. A request finishing early can be that
    # short; one finishing with nothing owed must hold every row.
    routed_owed_from: int | None = None
    # First position of a pure middle chunk whose routes are still on the
    # device, waiting for the next step's copy (`add_held_routed_experts`),
    # or None. They stay owed one output past that step.
    routed_held_from: int | None = None
    # Preemptions so far. A patch segment scheduled under an older epoch is
    # from a forward the resumed request no longer owes, and is dropped.
    routed_epoch: int = 0

    def __init__(
        self,
        token_ids: list[int],
        block_size: int,
        sampling_params: SamplingParams | None = None,
        stop_token_sequences: list[list[int]] | None = None,
        stream_callback: Callable[[Any], None] | None = None,
        id=None,
        kv_transfer_params: dict | None = None,
        num_draft_tokens: int = 0,
        has_per_req_cache: bool = False,
        needs_independent_noise: bool = False,
        parent_request_id: str | None = None,
        sibling_index: int = 0,
        request_id: str | None = None,
        multimodal_data: dict | None = None,
        mrope_positions: np.ndarray | None = None,
        mrope_position_delta: int = 0,
        data_parallel_rank: int | None = None,
        dp_session_id: str | None = None,
        dp_parent_session_id: str | None = None,
    ):
        # Built here rather than as a default argument: one instance shared by
        # every defaulting Sequence would be a mutable default in all but name.
        if sampling_params is None:
            sampling_params = SamplingParams()
        self.block_size = block_size
        # 0 is a valid id (engine_v1.proto, REQUESTS); only None takes the counter's.
        self.id = id if id is not None else next(Sequence.counter)
        self.external_request_id = request_id
        self.status = SequenceStatus.WAITING
        self.type = SequenceType.DUMMY
        self.token_ids = new_token_ids(token_ids)
        self.last_token = token_ids[-1]
        self.num_draft_tokens = num_draft_tokens
        # `has_per_req_cache=True` means this seq's attention type maintains
        # a per-request stateful buffer outside the paged KV pool (e.g. GDN
        # recurrent state, future DeepseekV4 ring-buffer + compressor state).
        # Triggers BlockManager to allocate a per-req cache slot in
        # allocate() / free it in deallocate().
        self.has_per_req_cache = has_per_req_cache
        self.multimodal_data = multimodal_data
        self.multimodal_cache_ready = False
        # Immutable content identity survives payload release and preemption.
        self.cache_seed = -1
        if multimodal_data is not None:
            from atom.model_engine.multimodal_runtime import multimodal_cache_seed

            self.cache_seed = multimodal_data.get("cache_seed")
            if self.cache_seed is None:
                self.cache_seed = multimodal_cache_seed(multimodal_data)
        self.mrope_positions = mrope_positions
        self.mrope_position_delta = mrope_position_delta
        if (
            kv_transfer_params is not None
            and multimodal_data is None
            and leaves_media_on_prefill(kv_transfer_params)
        ):
            # A decode leg whose prefill kept the media keeps what the prefill
            # derived from it; the scheduler never prefills it locally.
            self.media_on_prefill_instance = True
            self.cache_seed = kv_transfer_params["cache_seed"]
            self.mrope_position_delta = kv_transfer_params.get(
                "mrope_position_delta", 0
            )
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        # Host-known prefix, excluding deferred outputs and draft placeholders.
        # Read by the DSpark state audit and the runtime benchmark; the width
        # preemption strips is `num_placeholder_tokens`, which is recorded
        # where the placeholders are appended.
        self.num_finalized_tokens = len(token_ids)
        # Initial local prefill telemetry; kept across preemption/recomputation.
        self.prefill_gpu_chunks = 0
        self.prefill_gpu_complete = False
        self.num_rejected = 0
        self.num_cached_tokens = 0
        # The prefill forward scheduled last, where it backed off below the
        # point it resumed at (`BlockManager.replay_start`); None when it did
        # not.
        self.replay: Replay | None = None
        # Tokens whose blocks are registered in the prefix cache: through the
        # prompt as chunks finalize, then on through decode as generated blocks
        # fill (BlockManager.hash_decode_blocks). Distinct from
        # `num_cached_tokens`, which means "KV computed" and stops at the
        # prompt; this means "content hash published". They part ways the moment
        # generation starts.
        self.num_hashed_tokens = 0
        self.num_compressed_hit_blocks = 0
        # The same hit asked counterfactually: how far it would have reached
        # with a state checkpoint at every boundary. Equal to the admitted hit
        # when nothing was lost to a missing checkpoint, so the difference is
        # the reuse a checkpoint would have delivered — what the EngineStats
        # cache section reports as recoverable.
        self.num_wanted_hit_blocks = 0
        # DeepSeek-V4 bounded replay: whether the hit `BlockManager.can_allocate`
        # admitted last has no checkpoint behind its state, so its prefill
        # starts `Config.state_replay_tokens` below it and rebuilds the state
        # there (`BlockManager.replay_start`; the forward is a `Replay`).
        self.replays_hit = False
        # That replay ends past the HBM hit, at LMCache MP's KV-only reach
        # (`OffloadJointRecord.kv_only_tokens`): the connector loads that KV
        # alone first, and once it lands the forward replays below the reach.
        self.replay_kv_load = False
        # That gap as a prompt position, once it is worth a forward: the one
        # place off the checkpoint grid where this seq's prefill is cut so a
        # checkpoint can be kept. 0 = nowhere. Both written by
        # `BlockManager._record_checkpoint_demand` at admission; this one is
        # read by `checkpoint_cut` and `checkpointers_at`, which must agree.
        self.checkpoint_demand_pos = 0
        # Which of the three demand counters this seq has already been put
        # against. `can_allocate` re-runs for a sequence the queue keeps
        # deferring, and the position above cannot serve as the marker for any
        # of them: a declined or dropped demand writes 0 back, so it does not
        # remember why, and a decline retracts a demand the recorded counter
        # had already taken. All are cleared by `deallocate`, so a re-admitted
        # request counts again, which it should.
        self.checkpoint_demand_counted = False
        self.checkpoint_demand_declined = False
        self.checkpoint_demand_dropped = False
        # The demand's sibling: this prompt's own end, floored to the hash
        # grid. 0 = nowhere.
        #
        # The demand is reactive — it only exists once a hit has already been
        # refused for want of a checkpoint, which is one request too late for
        # the position that serves the *next* turn of a conversation. On
        # agentic traffic that position is where nearly all the reuse is (see
        # `BlockManager._record_checkpoint_end`), so it is reserved up front
        # rather than waited for.
        #
        # Written by `BlockManager._record_checkpoint_end` at admission, read
        # by `checkpoint_cut` and `checkpointers_at` — which must agree, the
        # same contract `checkpoint_demand_pos` is held to.
        self.checkpoint_end_pos = 0
        # The chained content hash of every block of this prompt, not just the
        # ones that hit. Empty unless the state backend reserves checkpoints
        # midstep (`StateTransfer.readable_midstep`), which is the only caller
        # that needs to name a position the forward has not reached yet — see
        # `BlockManager._extend_hash_chain` for why it cannot simply be the
        # `block_hashes` the admission scan built.
        self.block_hashes: list[int] = []
        # `prefix_hash.ShippedChain`, consumed by
        # `BlockManager._adopt_shipped_chain`; None = the engine hashes it. It
        # rides beside the seq in the ADD frame (`take_shipped_chains`), never
        # inside a pickled seq (`__getstate__`).
        self.prompt_hash_chain: tuple | None = None
        # Slots taken for midstep checkpoints of the forward now in flight,
        # as `(slot, position, hash)` — one slot each, since a checkpoint never
        # carries speculation scratch. Filled by `BlockManager.plan_midstep`
        # before the batch is built, drained by `commit_midstep` after it, and
        # handed back by `cancel_midstep` if that forward never runs. Non-empty
        # only between those two points.
        self.midstep_reservations: list[tuple] = []
        # `checkpoint_end_pos` as the forward holding these reservations files
        # it: moved back onto that forward's snapshot grid. 0 when the forward
        # does not reach the anchor. Read by `StateSlotPool._anchor_of`.
        # Without a reservation, a PAGE forward ending here uses a boundary
        # copy from the runtime slot because shared scratch was exhausted.
        self.midstep_anchor_pos = 0
        # Where this seq last kept a checkpoint. Prefill lands on the grid so
        # this tracks it, but a speculative decode step lands wherever
        # `1 + accepted` puts it, and there the grid is unreachable — see
        # `BlockManager.checkpointers_at`, which measures spacing from here.
        self.last_checkpoint_pos = 0
        # The furthest prompt position whose checkpoint was decided when its
        # chunk was scheduled (`BlockManager.checkpoint_when_scheduled`) rather
        # than when it retired. Retire files nothing at or before it: with
        # forwards in flight the slot has moved on by then.
        self.scheduled_checkpoint_pos = 0
        self.prefix_cache_hit_tokens = 0
        # True iff this seq is mid-prefill (chunked prefill produced KV for
        # some prompt tokens but not all). Maintained by the scheduler:
        # set in postprocess when an advance leaves prompt tokens remaining,
        # cleared when prefill completes or seq is preempted. Used to discard
        # garbage sampled tokens from intermediate chunks and to skip the
        # scheduler's Phase 1 scan when no partials exist.
        self.is_partial_prefill = False
        # Set after the local prompt forward completes, or when P/D admission
        # confirms the producer's completed prompt KV. The router uses this
        # even for an abort with no sampled output.
        self.prefill_completed = False
        # `new_block_table` is main's: an array("i") rather than a list,
        # because every forward marshals these into the int32 buffer.
        self.block_table = new_block_table()
        # Per-request state slots (filled by BlockManager.allocate()), indexing
        # the per-req cache tensors owned by ModelRunner (e.g. mamba_k_cache for
        # GDN). Empty = unallocated.
        #
        # `[0]` is the committed state, which every path reads and writes;
        # `[1:]` is one rollback slot per speculated token, which only the
        # spec-decode path touches. Held as a list rather than a base index
        # because the slots are allocated one at a time and need not be
        # adjacent — see `StateSlotPool`.
        self.state_slots: list[int] = []
        # Batches scheduled with this seq. A checkpoint filed before another
        # one describes a slot that has moved on; see `take_checkpoint_ops`.
        self.num_forwards: int = 0
        # Slot the NEXT forward reads its incoming state from, when that is not
        # the slot it writes (`state_slot`). Set by BlockManager on a state fork
        # — resuming from a checkpoint, or taking one — and cleared by the
        # scheduler once a batch has carried it, so it describes exactly one
        # forward. -1 = read and write the same slot, the case for every step in
        # between. Always a single slot: a checkpoint is one slot wide.
        self.state_fork_src = -1
        # The KV-transfer offload/joint-load protocol state -- six values that
        # move together through admission and load. Grouped so a joint reset
        # cannot forget a field; see `OffloadJointRecord`.
        self.offload_joint = OffloadJointRecord()
        self.offload_loaded = False
        self.offload_load_failed = False
        # Counted in the scheduler's parked remote-load seats while its load
        # is in flight.
        self._counted_as_inflight_load = False
        # Tokens its tier load covers once the connector planned it.
        self.offload_loaded_tokens = 0
        # `hbm_cached_tokens` the planned load started from (P/D / early load
        # publication); None until a connector plans one.
        self.offload_load_start_tokens = None
        # Prefix tokens `share_cache` routing credited this request when it
        # placed it, until its rank reports what it really reused.
        self.dp_est_cached_tokens = 0
        self.temperature = sampling_params.temperature
        self.top_k = sampling_params.top_k
        self.top_p = sampling_params.top_p
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.stop_strings = sampling_params.stop_strings
        # Same type as `token_ids`, because the stop check compares a slice of
        # that against these and an `array("i")` never equals a list.
        self.stop_token_sequences = [
            new_token_ids(s) for s in (stop_token_sequences or [])
        ]
        self.is_first_decode = False
        # Set to True by Scheduler.postprocess after BlockManager.hash_blocks
        # has registered the prompt blocks for prefix caching. The trigger has
        # to be per-seq because in deferred-output mode the prefill step's
        # postprocess has no fwd_output entry for the seq (idx is None) — the
        # prefill output surfaces one step later, at which point seq.type has
        # already been flipped to DECODE. A seq.type / len(output_tokens) gate
        # would never fire for the prefill blocks; this flag does.
        self.prefix_hashes_published = False
        self.return_logprobs = bool(getattr(sampling_params, "logprobs", False))
        # The channel `tool_choice="required"` must open, and how far the
        # committed output has got towards it (see `RequiredChannel`). Advanced
        # by the scheduler over each token it commits, so on a deferred step it
        # trails the GPU's copy by one forward; the runner reads this one only
        # for rows whose last tokens the host already has.
        self.required_channel = sampling_params.required_channel
        self.required_channel_state = (
            UNCONSTRAINED if self.required_channel is None else 0
        )
        # One entry per completion token, so the same reason `token_ids` is an
        # array applies: a list would box a PyFloat per token and hand the
        # collector a slot to walk for each one. `json.dumps` is the only
        # consumer that needs a list, and it converts at its own boundary.
        self.logprobs: array.array = array.array("d")
        self.top_logprobs = sampling_params.top_logprobs
        self.structured_cursor = 0
        self.structured_started = False
        self.json_schema = sampling_params.json_schema
        self.structured_reasoning_end = sampling_params.structured_reasoning_end
        self.structured_tool_format = sampling_params.structured_tool_format
        # stream callback
        self.stream_callback = stream_callback
        # The completion half of `token_ids`, kept in step with it by every
        # writer, so it is the same array type for the same reasons.
        self.output_tokens = new_token_ids()
        # Placeholders from previous postprocess; overwritten in place.
        self.num_placeholder_tokens: int = 0

        # save speculative tokens if is_deferred_output = False or prefill is inter
        self.spec_token_ids: np.ndarray = np.array([], dtype=np.int32)

        # DSpark Phase 2: scheduler-chosen verify length from the previous
        # decode step's propose(). None = no schedule yet -> verify mtp_k (full).
        # Next decode step sizes this seq's verification to dspark_next_ell+1.
        self.dspark_next_ell: int | None = None

        # statistics fields
        self.arrive_time = 0.0
        self.first_token_time = 0.0
        self.leave_time = 0.0
        self.leave_reason = ""

        # kv_transfer params
        self.kv_transfer_params = kv_transfer_params
        self.kv_transfer_params_output = None
        if kv_transfer_params:
            self.prefix_cache_hit_tokens = kv_transfer_params.get(
                "prefix_cache_hit_tokens", 0
            )

        self.prefix_cache_hit_tokens = (kv_transfer_params or {}).get(
            "prefix_cache_hit_tokens", 0
        )

        # accepted tokens for spec decode
        self.num_bonus_tokens = 0

        # Fan-out bookkeeping for SamplingParams.n > 1. When True, the sampler
        # must produce fresh, per-row random noise for this sequence instead
        # of reusing the cached shared exponential tensor, otherwise sibling
        # sequences with identical logits would emit identical tokens.
        self.needs_independent_noise = needs_independent_noise
        # Parent request id (user-facing id from the API layer) and this
        # sequence's index within the fan-out group [0, n). Both default
        # to safe values for single-sample requests.
        self.parent_request_id = parent_request_id
        self.sibling_index = sibling_index
        # Explicitly requested DP rank, e.g. for cache aware DP routing.
        # Consumed by CoreManager._dispatch_to_dp_ranks as a routing hint.
        self.data_parallel_rank = data_parallel_rank
        # Optional client session lineage used by CoreManager's cache-aware,
        # token-load-aware DPA router.  These are routing metadata only; they
        # are deliberately kept out of the model-facing request payload.
        self.dp_session_id = dp_session_id
        self.dp_parent_session_id = dp_parent_session_id

    def __len__(self):
        return self._num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def replay_until(self) -> int:
        """Where the prefill forward scheduled last resumed, 0 when it did not
        back off below it."""
        return 0 if self.replay is None else self.replay.until

    @property
    def num_tokens(self):
        """The total number of tokens in the sequence. i.e. prompt + completion"""
        return self._num_tokens

    @num_tokens.setter
    def num_tokens(self, value):
        self._num_tokens = value
        self.num_blocks = (value + self.block_size - 1) // self.block_size
        self.last_block_num_tokens = (
            self._num_tokens - (self.num_blocks - 1) * self.block_size
        )

    @property
    def state_slot(self) -> int:
        """The committed state slot, or -1 if this seq holds none.

        What every non-speculative path means by "the" slot: the one the
        forward reads and writes, the one a fork gives away, the one a
        checkpoint is. The rollback slots are `state_slots[1:]` and only the
        spec-decode path has any use for them.
        """
        return self.state_slots[0] if self.state_slots else -1

    @state_slot.setter
    def state_slot(self, slot: int) -> None:
        """Re-point the committed slot, keeping the rollback set.

        A fork moves where the request writes without disturbing its scratch:
        the speculation slots persist across forwards (step N's accepted slot
        is step N+1's initial state), so they belong to the request rather than
        to whichever slot it currently commits into.
        """
        if self.state_slots:
            self.state_slots[0] = slot
        else:
            self.state_slots = [slot]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def routed_expert_rows(self) -> int:
        """How many MoE-route rows have already been accumulated."""
        return self._routed_expert_rows

    @property
    def routed_experts(self) -> np.ndarray | None:
        """int16 [rows, layers, top_k], or None if no patch ever arrived.

        A view of the live rows, read-only once ``finish_routed_experts`` has
        run. A finished request has ``num_tokens - 1`` rows, except:

        - one that finished from ``running`` (aborted, a structured-output or
          logprob error) while a scheduled forward still owed it routes, or
          while still mid-prefill / mid-recompute after a preemption: it
          holds the rows that arrived (short of ``num_tokens - 1``), since
          the rest never ran or their patch has not landed;
        - one finished from ``waiting`` (``_finish_rejected_waiting``): it
          keeps the rows it had, unchecked -- 0 after a preemption (which
          clears the buffer), ``None`` if it was never scheduled.
        """
        buf = self._routed_expert_buf
        # Zero rows is still [0, layers, top_k]; only a request no patch ever
        # reached has no shape to report.
        if buf is None:
            return None
        return buf[: self._routed_expert_rows]

    def _ensure_routed_expert_capacity(
        self, need: int, layers: int, top_k: int
    ) -> None:
        buf = self._routed_expert_buf
        if buf is None:
            self._routed_expert_buf = np.empty((need, layers, top_k), dtype=np.int16)
            return
        if need <= buf.shape[0]:
            return
        cap = max(buf.shape[0], 1)
        while cap < need:
            cap *= 2
        grown = np.empty((cap, buf.shape[1], buf.shape[2]), dtype=np.int16)
        n = self._routed_expert_rows
        if n:
            grown[:n] = buf[:n]
        self._routed_expert_buf = grown

    def apply_routed_expert_patch(self, start: int, rows: np.ndarray | None) -> None:
        """Merge an absolute-range patch; overlap overwrites.

        A patch starting past the rows already held would leave positions no
        step returned, so it raises rather than handing the trainer -1 rows.
        """
        if rows is None or self.is_finished:
            return
        arr = np.ascontiguousarray(rows, dtype=np.int16)
        n = int(arr.shape[0])
        if n == 0:
            return
        start = int(start)
        held_rows = self._routed_expert_rows
        if start > held_rows:
            raise RuntimeError(
                f"routed experts: request {self.id} got rows from position "
                f"{start} but holds only {held_rows}; positions "
                f"{held_rows}..{start - 1} were never returned"
            )
        end = start + n
        self._ensure_routed_expert_capacity(end, arr.shape[1], arr.shape[2])
        self._routed_expert_buf[start:end] = arr
        # A repeated range (stale deferred output, a resumed prefill) only
        # overwrites; dropping rows is `truncate_routed_experts`'s job.
        self._routed_expert_rows = max(held_rows, end)

    def truncate_routed_experts(self, keep_rows: int) -> None:
        """Drop trailing route rows (spec reject, stop trim, or preemption)."""
        keep = max(int(keep_rows), 0)
        if keep >= self._routed_expert_rows:
            return
        self._routed_expert_rows = keep

    def finish_routed_experts(self, keep_rows: int) -> None:
        """Trim to ``keep_rows`` and freeze, so the pickle carries the live rows
        rather than the growable buffer's spare capacity."""
        self.truncate_routed_experts(keep_rows)
        buf = self._routed_expert_buf
        if buf is None:
            return
        buf = buf[: self._routed_expert_rows]
        buf.flags.writeable = False
        self._routed_expert_buf = buf

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens : self.num_tokens]

    # @property
    # def num_blocks(self):
    #     return (self.num_tokens + self.block_size - 1) // self.block_size

    # @property
    # def last_block_num_tokens(self):
    #     return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.output_tokens.append(token_id)
        self.num_tokens += 1

    def __getstate__(self):
        # The shipped prompt chain rides beside the seq (`prompt_hash_chain`).
        state = self.__dict__.copy()
        state["prompt_hash_chain"] = None
        return state

    # def __getstate__(self):
    #     return (
    #         self.num_tokens,
    #         self.num_prompt_tokens,
    #         self.num_cached_tokens,
    #         self.block_table,
    #         self.token_ids if self.num_completion_tokens == 0 else self.last_token,
    #     )

    # def __setstate__(self, state):
    #     (
    #         self.num_tokens,
    #         self.num_prompt_tokens,
    #         self.num_cached_tokens,
    #         self.block_table,
    #     ) = state[:-1]
    #     if self.num_completion_tokens == 0:
    #         self.token_ids = state[-1]
    #     else:
    #         self.last_token = state[-1]
