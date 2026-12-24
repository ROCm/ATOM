# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""
Scheduling logic for batching prefill and decode requests.

This module provides:

- :class:`ScheduledBatch`: A frozen snapshot of sequences selected for the
  next forward pass, together with their block tables and metadata.
- :class:`ScheduledBatchOutput`: Token-level outputs from a completed batch.
- :class:`Scheduler`: The main scheduling loop that manages *waiting* and
  *running* queues, coordinates block allocation, and integrates with the
  KV disaggregation connector for remote prefill/decode.

Every scheduler here owns an :class:`~atom.model_engine.engine_stats.EngineStats`
(``self.engine_stats``); the class itself lives in ``engine_stats.py``.
"""

from __future__ import annotations

import enum
import functools
import itertools
import logging
import math
import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Iterable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from atom.config import Config
from atom.kv_transfer.disaggregation import KVConnectorOutput, kv_config_has_producer
from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController
from atom.kv_transfer.disaggregation.types import produced_no_handoff
from atom.metrics.scheduler import SchedulerMetrics
from atom.model_engine.block_manager import (
    AdmissionProbe,
    BlockManager,
    draft_kv_lookahead,
)
from atom.model_engine.dynamic_chunking import (
    CALIBRATION_SWEEP_RATIO,
    USEFUL_SHRINK_REFERENCE_CHUNKS,
    ChunkSizePredictor,
    chunk_alignment,
    has_sole_prefill,
)
from atom.model_engine.early_load import EarlyLoadState
from atom.model_engine.engine_stats import EngineStats
from atom.model_engine.mixed_budget import decode_seats, prefill_floor
from atom.model_engine.multimodal_runtime import prefill_media_payload
from atom.model_engine.prefill_delayer import PrefillDecision, PrefillProbe
from atom.model_engine.request import RequestOutput
from atom.model_engine.sequence import (
    Replay,
    Sequence,
    SequenceStatus,
    SequenceType,
    new_block_table,
    new_token_ids,
    resumes_offload_prefill,
)
from atom.model_engine.state_runtime import (
    DEFAULT_STATE_RUNTIME,
    StateMaintenanceOps,
    StateRuntime,
)
from atom.observability import tracing
from atom.sampling_params import RequiredChannel
from atom.structured_output import StructuredRequest, is_structured
from atom.utils import envs, get_hf_text_config
from atom.utils.selector import attn_family

if TYPE_CHECKING:
    from atom.model_engine.prefill_delayer import PrefillDelayer

logger = logging.getLogger("atom")

_DYNAMIC_CHUNKING_SUPPLY_WINDOW = 16


class PrefillLimits(NamedTuple):
    tokens: int
    reserved_decode_blocks: int = 0
    num_decodes: int = 0


# What the prefill probe counts: (prefillable, tokens, fresh, budget_stopped),
# `PrefillProbe`'s fields as a plain tuple; only the initial ramp names them.
ProbedWork = tuple[bool, int, int, bool]

# `ProducerHoldWatch`: a held request's output normally lands one step after
# the forward that sampled it, so a hold this old means a lost step output or
# flush. Reported only; the hold itself is unchanged.
# How often a rank capping its decode batch says so
# (ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP). Rate-limited: the cap engages for as
# long as a prefill chunk is on the paired GPU, which is most ticks under load.
_DECODE_CAP_REPORT_EVERY = 500

_HOLD_WARN_S = 30.0
# How often the held set is scanned.
_HOLD_SCAN_S = 1.0
# Each `[PD-PRODUCER-DEFER]` warning repeats at most this often.
_PD_DEFER_WARN_INTERVAL_S = 60.0


def defers_output(config, family=None) -> bool:
    """Whether each step's sampled ids reach the host a step late, read on
    device by the next forward. The scheduler and the runner's
    `tokenIDProcessor` both take it from here: the two modes leave different
    trailing placeholder counts, so they must agree.

    Not under PP, where the ids cross stages on the host. Not, by default,
    for a P/D producer whose attention keeps recurrent state (Kimi-K3, the
    GDN hybrids, DeepSeek-V4.1 CSA2): it hands off prompt-end state plus the
    first sampled token, and runs undeferred. A paged producer defers.

    `ATOM_PD_PRODUCER_DEFER_OUTPUT=1` makes every PP=1 producer defer, also
    with recurrent state: its scheduler then never decodes a request to
    surface T0 (its `max_tokens` is 1, so the in-flight hold keeps it;
    `Scheduler._inflight_token_block`), so the state is advanced once, on the
    consumer. Opt-in because, on DeepSeek-V4.1-Flash P/D with a Mooncake
    Store at c2048, it cut the producer's Store hits and throughput.
    `family` is the config's `attn_family`, resolved here when not given.
    """
    if getattr(config, "pipeline_parallel_size", 1) > 1:
        return False
    if not kv_config_has_producer(getattr(config, "kv_transfer_config", {}) or {}):
        return True
    if envs.ATOM_PD_PRODUCER_DEFER_OUTPUT:
        return True
    if family is None:
        family = attn_family(get_hf_text_config(config.hf_config))
    return not family.has_recurrent_state


def is_deferred_pd_producer(config, family=None) -> bool:
    """A P/D producer under deferred output (`defers_output`). The scheduler
    watches its handoff requests' holds (`Scheduler.__init__`), and the runner orders each state copy behind its own final chunk
    (`ModelRunner._final_chunk_ready`); both read it from here."""
    kv_config = getattr(config, "kv_transfer_config", {}) or {}
    return kv_config_has_producer(kv_config) and defers_output(config, family)


class ProducerHoldWatch:
    """Observes a deferred P/D producer's in-flight holds; bound once at
    `Scheduler` init (`_producer_watch`, None on every other engine).

    Reports only, the hold and its release are unchanged: a request held past
    `_HOLD_WARN_S` (a lost step output or flush would otherwise hold it
    silently forever), and a handoff request decoded on P (must not happen:
    its T0 is handed off, not decoded). Each warning is rate-limited to one
    per `_PD_DEFER_WARN_INTERVAL_S` and carries its running count.
    """

    def __init__(self) -> None:
        # When each held id was first seen by a scan.
        self.held_since: dict[int, float] = {}
        # Held past `_HOLD_WARN_S` at the last scan.
        self.holds_stuck: int = 0
        # Handoff requests decoded on P (must stay 0).
        self.handoff_decodes: int = 0
        self._scan_at: float = 0.0
        self._stuck_warn_at: float = 0.0
        self._decode_warn_at: float = 0.0

    def observe(self, held: set[int], now: float | None = None) -> None:
        """Scan the held ids at most once per `_HOLD_SCAN_S`, so an id's age
        runs from the first scan that saw it held."""
        since = self.held_since
        if not held:
            if since:
                since.clear()
            self.holds_stuck = 0
            return
        if now is None:
            now = time.monotonic()
        if now < self._scan_at:
            return
        self._scan_at = now + _HOLD_SCAN_S
        for seq_id in [s for s in since if s not in held]:
            del since[seq_id]
        stuck, oldest_id, oldest_age = 0, None, 0.0
        for seq_id in held:
            age = now - since.setdefault(seq_id, now)
            if age >= _HOLD_WARN_S:
                stuck += 1
                if age > oldest_age:
                    oldest_id, oldest_age = seq_id, age
        self.holds_stuck = stuck
        if stuck and now >= self._stuck_warn_at:
            self._stuck_warn_at = now + _PD_DEFER_WARN_INTERVAL_S
            logger.warning(
                "[PD-PRODUCER-DEFER] %d of %d held request(s) waiting for their "
                "output over %.0f s; oldest %s for %.1f s",
                stuck,
                len(held),
                _HOLD_WARN_S,
                oldest_id,
                oldest_age,
            )

    def note_decodes(self, seqs: Iterable[Sequence], now: float | None = None):
        """The decodes one step scheduled: each handoff request among them is
        counted, warned about at most once per `_PD_DEFER_WARN_INTERVAL_S`."""
        for seq in seqs:
            if not (seq.kv_transfer_params or {}).get("do_remote_decode"):
                continue
            self.handoff_decodes += 1
            if now is None:
                now = time.monotonic()
            if now < self._decode_warn_at:
                continue
            self._decode_warn_at = now + _PD_DEFER_WARN_INTERVAL_S
            logger.warning(
                "[PD-PRODUCER-DEFER] decoding handoff request %s (%d so far)",
                seq.id,
                self.handoff_decodes,
            )


class ChunkKind(enum.Enum):
    """Which prefill chunk a sizing call is for, as dynamic chunking sees it.

    Required at every sizing call rather than defaulted, so a new call site has
    to say which one it is.
    """

    # A new request's first chunk: takes the next calibration sweep arm.
    FIRST = enum.auto()
    # A later chunk of a request already admitted: keeps the current arm.
    NEXT = enum.auto()
    # A prefill that must go whole (`_requires_atomic_prefill`): never limited.
    WHOLE = enum.auto()


# How often the stalled-save reconciler actually scans deferred_free_blocks. The
# engine polls KV progress every millisecond (KV_IDLE_DRAIN_INTERVAL_S), so the
# reconciler no-ops until this interval has passed.
_SAVE_RECONCILE_INTERVAL_S = 5.0

# Release attempts a deferred request may fail after its save was abandoned
# before `_reconcile_stalled_deferred_saves` calls it wedged. The reclaimer
# retries rather than force-freeing (a claimed source may be under a live RDMA
# read), so a claim nobody will ever retire no longer has a way out -- it has
# to be visible instead. Deliberately well past the abandon timeout: a P/D send
# that is merely slow must not trip it.
_RELEASE_WEDGE_ATTEMPTS = 12

# Memoised result of `_offload_max_pending_saves`, a process constant likewise.
_MAX_PENDING_OFFLOAD: int | None = None


def _offload_max_pending_saves() -> int:
    """How many offload transfers may be outstanding at once, engine-side.

    Shared with the KV leg's `OFFLOAD_MAX_PENDING_SAVES` rather than given a
    knob of its own: a KV save and a state store both hold the bytes they are
    reading out of the same pool while they run, so the queue depth is one
    question about one resource. Two independent numbers would let an operator
    raise one and unknowingly double what a slow backend can pin.
    """
    global _MAX_PENDING_OFFLOAD
    if _MAX_PENDING_OFFLOAD is not None:
        return _MAX_PENDING_OFFLOAD
    try:
        value = envs.OFFLOAD_MAX_PENDING_SAVES
    except ValueError as exc:
        logger.warning("%s; using 2 for the state tier", exc)
        value = None
    if value is None:
        value = 2
    _MAX_PENDING_OFFLOAD = max(1, value)
    return _MAX_PENDING_OFFLOAD


def _prompt_tokens_of(result) -> int:
    """Prompt tokens in whatever a `_schedule()` returned.

    The three schedulers disagree on the empty shape — bare `None` from
    `Scheduler` and `DecodeScheduler` —
    so normalize here rather than at each caller. `total_tokens_num_prefill`
    is 0 on a decode batch, which is what the throughput window wants: its
    generation side is counted in `postprocess`, from tokens actually
    committed.
    """
    batch = result[0] if isinstance(result, tuple) else result
    return 0 if batch is None else batch.total_tokens_num_prefill


def _optimal_cu_fraction(
    decode_batch: int, prefill_pending_tokens: int
) -> float | None:
    """Return the prefill CU fraction for the current workload, or None for no mask.

    Called once per dispatched prefill batch from
    `DecodeEngineCore._process_engine_step_inner`, with both operands reduced across
    the decode group so every rank reaches the same answer.

    Masking only ever pays when BOTH halves have work. The split is
    complementary -- prefill gets CUs `[0, split)` and decode `[split, total)`
    -- so whichever side has nothing to run is holding CUs the other side
    could have used:

    - no prefill pending: decode would be masked against an idle half;
    - no decode batch: prefill would be, which is the expensive direction.
      An agentic warmup runs for many minutes with `Running: 0` on every
      decode rank because every request is still mid-prefill. Masking there
      halves prefill throughput for the whole phase, and prefill is the only
      thing happening.

    Lookup table derived from empirical benchmarking across CU splits
    (30/50/60/70/80% prefill) on DeepSeek-R1 tp=8.  Prefill latency
    dominates in nearly all cases; decode tolerates CU reduction well
    at typical batch sizes.

    `decode_batch` is a token count, not a request count -- `mtp_k + 1` per
    scheduled sequence, matching what `_schedule` reports -- and it is a MAX
    across the decode group, so its MAGNITUDE matters. One decoding request on
    one rank is `mtp_k + 1` tokens, and treating any non-zero value as "mask"
    pinned all eight prefill ranks to half their CUs for a whole agentic
    warmup, on the strength of a continuous trickle of seven tokens.
    `ATOM_CU_MASK_MIN_DECODE_TOKENS` is the floor below which the decode side
    is not worth protecting.

    Any value returned must be in `ATOM_CU_POOL_FRACTIONS`, or no masked
    stream was built for it.
    """
    assert prefill_pending_tokens >= 0
    assert decode_batch >= 0
    if prefill_pending_tokens == 0:
        return None
    if decode_batch < envs.ATOM_CU_MASK_MIN_DECODE_TOKENS:
        return None
    return 0.5


class ScheduledBatch:
    """Immutable snapshot of sequences selected for a single forward pass.

    Holds per-sequence metadata (block tables, context lengths, temperatures)
    and the flattened token array ready for the model runner.

    Args:
        seqs: Mapping from request ID to :class:`Sequence`.
        num_scheduled_tokens: Number of new tokens per sequence.
        total_tokens_num: Sum of all scheduled tokens (prefill + decode).
        connector_meta_output: Optional KV connector metadata for this batch.
        num_spec_step: Number of speculative decode steps (0 = disabled).
        scheduled_spec_decode_tokens: Draft token IDs per request for
            speculative decoding (must not use a mutable default).
        state_maintenance_ops: State moves that must execute before this batch.
    """

    scheduled_spec_decode_tokens: np.ndarray | None = None
    # Set by the scheduler while a held request's output is owed
    # (`Scheduler._inflight_token_block`, deferred): a step of pure middle
    # chunks then hands back the previous step's output.
    flush_prev: bool = False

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
        connector_meta_output=None,
        is_dummy_run: bool = False,
        num_spec_step: int = 0,
        scheduled_spec_decode_tokens: dict[int, np.ndarray] | None = None,
        cu_stream_fraction: float | None = None,
        remote_kv_block_ids: list[int] | None = None,
        remote_kv_seq_blocks: dict[int, list[int]] | None = None,
        num_cached_tokens: list[int] | None = None,
        is_final_chunk: list[bool] | None = None,
        next_token_ids: list[int] | None = None,
        state_maintenance_ops: StateMaintenanceOps | None = None,
        is_deferred_out: bool = True,
    ):
        if scheduled_spec_decode_tokens is None:
            scheduled_spec_decode_tokens = {}
        self.remote_kv_block_ids = remote_kv_block_ids or []
        self.remote_kv_seq_blocks = remote_kv_seq_blocks or {}

        self.req_ids = list(seqs.keys())
        self.num_scheduled_tokens = np.asarray(num_scheduled_tokens, dtype=np.int32)
        self.temperatures = np.asarray(
            [seq.temperature for seq in seqs.values()], dtype=np.float32
        )
        self.return_logprobs = [seq.return_logprobs for seq in seqs.values()]
        self.any_logprobs = any(self.return_logprobs)
        self.top_logprobs = None
        self.logprob_requested = ()
        if self.any_logprobs:
            self.top_logprobs = [seq.top_logprobs for seq in seqs.values()]
            self.logprob_requested = tuple(
                i for i, enabled in enumerate(self.return_logprobs) if enabled
            )
        self.structured_requests = {}
        for i, seq in enumerate(seqs.values()):
            if not is_structured(seq):
                continue
            self.structured_requests[i] = StructuredRequest.capture(seq)
        # `context_lens` is set further down, once `num_cached_tokens` is known:
        # a chunked prefill's context ends at this chunk, not at the whole
        # prompt, so `seq.num_tokens` is only right for decode.
        # Kept as a list too: the offset loop below reads it per sequence, and
        # `arr[i]` builds a numpy scalar where a list index does not. The list
        # is what `np.asarray` consumes anyway, so holding onto it is free.
        num_rejected = [seq.num_rejected for seq in seqs.values()]
        self.num_rejected = np.asarray(num_rejected, dtype=np.int32)
        self.num_bonus = np.asarray(
            [seq.num_bonus_tokens for seq in seqs.values()], dtype=np.int32
        )
        # By batch index, the seqs whose forward starts below where they
        # resumed; empty in almost every batch.
        self.replaying = {
            i: seq.replay
            for i, seq in enumerate(seqs.values())
            if seq.replay is not None and seq.num_cached_tokens < seq.replay.until
        }
        # One entry per state-holding seq: that seq's whole slot set, in
        # allocation order. `[0]` is the committed state and `[1:]` is
        # speculation rollback, one slot per speculated token. The sets are not
        # adjacent and no backend may reconstruct them by arithmetic on a base
        # — see `StateSlotPool`.
        # Gated on `state_slot >= 0`, not on the list being non-empty: a seq
        # whose committed slot was never claimed carries the -1 sentinel in a
        # one-element list, which is truthy, and letting it through would shift
        # every list positionally aligned with this one.
        state_rows: list[int] = []
        state_seqs: list[Sequence] = []
        for row, seq in enumerate(seqs.values()):
            if seq.has_per_req_cache and seq.state_slot >= 0:
                state_rows.append(row)
                state_seqs.append(seq)
        # Batch row of each state-holding seq. Every list below is indexed by
        # state-holding seq; the token counts, `cu_seqlens` and the kernels'
        # rows are indexed by batch row. The two coincide only when every row
        # holds state, so a backend translating between them goes through this.
        self.state_rows = state_rows
        self.state_slots = [seq.state_slots for seq in state_seqs]
        # Column 0 broken out, because it is what every non-speculative backend
        # wants and rebuilding it per step in each of them would cost the same
        # Python loop several times over.
        self.state_slots_committed = [seq.state_slot for seq in state_seqs]
        # Read-side twin of the committed column, positionally aligned with it:
        # the slot this forward takes its incoming state from. Differs only on
        # the one forward after a state fork; -1 elsewhere, which attention
        # backends read as "same as the write slot".
        self.state_fork_srcs = [seq.state_fork_src for seq in state_seqs]
        # Midstep checkpoints this forward must write, `[(slot, position)]` per
        # seq, positionally aligned with `state_slots` like the fork sources
        # above. A list per seq, not one entry: a readable backend takes every
        # position the chunk covers rather than only the one it ends on.
        # Positions are absolute prompt offsets; the backend rebases them onto
        # the step's own tokens, which is the only frame its intermediates are
        # in. Empty everywhere except a `readable_midstep` prefill.
        self.state_save_all = [
            [(g, p) for g, p, _h in seq.midstep_reservations] for seq in state_seqs
        ]
        # Physical moves are drained once per real batch.
        self.state_maintenance_ops = (
            state_maintenance_ops
            if state_maintenance_ops is not None
            else StateMaintenanceOps()
        )
        self.top_ks = np.asarray([seq.top_k for seq in seqs.values()], dtype=np.int32)
        self.top_ps = np.asarray([seq.top_p for seq in seqs.values()], dtype=np.float32)
        # True if any seq in the batch is a fan-out child (SamplingParams.n>1)
        # and therefore requires fresh per-row random noise at the sampler
        # rather than the cached shared exponential tensor.
        self.needs_independent_noise = np.asarray(
            [getattr(seq, "needs_independent_noise", False) for seq in seqs.values()],
            dtype=bool,
        )
        # The channel the batch's requests must still open, when any row has
        # one left to open (a request whose channel is open is
        # `UNCONSTRAINED`), and then each row's committed state towards it.
        # A batch with none stages no states and runs no channel kernels. One
        # per engine: `InputOutputProcessor` refuses a request naming another
        # at admission, so the engine loop never meets two.
        channels = {
            seq.required_channel
            for seq in seqs.values()
            if seq.required_channel_state >= 0
        }
        assert len(channels) <= 1, f"one batch holds {len(channels)} channels"
        self.required_channel: RequiredChannel | None = (
            channels.pop() if channels else None
        )
        self.required_channel_states = (
            None
            if self.required_channel is None
            else np.asarray(
                [seq.required_channel_state for seq in seqs.values()], dtype=np.int32
            )
        )

        self.is_first_decode_without_local_prefill = [
            seq.is_first_decode for seq in seqs.values()
        ]
        self.mrope_positions_by_req = {
            seq.id: seq.mrope_positions
            for seq in seqs.values()
            if seq.mrope_positions is not None
        }
        # A decode leg has no positions, only the delta its prefill handed it.
        self.mrope_position_deltas = {
            seq.id: seq.mrope_position_delta
            for seq in seqs.values()
            if seq.mrope_positions is not None or seq.mrope_position_delta
        }

        # num_cached_tokens for chunked prefill support
        self.num_cached_tokens = (
            num_cached_tokens
            if num_cached_tokens is not None
            else [seq.num_cached_tokens for seq in seqs.values()]
        )

        self.is_final_chunk = is_final_chunk
        # Per seq, the token following this forward where the scheduler knows it
        # (a middle prefill chunk's successor prompt token), -1 where sampling
        # supplies it. A drafter runs one position ahead of the target, so this
        # is its anchor on the chunks that never reach sampling.
        self.next_token_ids = next_token_ids

        # context_lens: for prefill seqs, use num_cached_tokens + num_scheduled_tokens
        self.context_lens = np.asarray(
            [
                (
                    self.num_cached_tokens[i] + num_scheduled_tokens[i]
                    if seq.type == SequenceType.PREFILL
                    else seq.num_tokens
                )
                for i, seq in enumerate(seqs.values())
            ],
            dtype=np.int32,
        )

        # Each sequence's window, staged into one array rather than assigned
        # per sequence: a numpy slice-assign costs ~245ns of dispatch whatever
        # its length, and at decode a window is a single token. `extend`
        # between two `array("i")` is a memcpy. 4x at bs=256.
        staged = new_token_ids()
        # Whether any request prefills. A batch with none (an idle DP rank's
        # dummy) has no phase of its own: `ForwardMode.decide` gives it the
        # group's.
        self.has_prefill = False
        for i, (seq, num) in enumerate(zip(seqs.values(), num_scheduled_tokens)):
            if seq.type == SequenceType.PREFILL:
                self.has_prefill = True
                offset = self.num_cached_tokens[i]
            elif is_deferred_out or num_spec_step == 0:
                offset = seq.num_tokens - num_rejected[i] - num
            else:
                # Undeferred: the tail is the one placeholder run postprocess
                # recorded (rejects already refilled); the anchor is before it.
                offset = seq.num_tokens - seq.num_placeholder_tokens - 1
            staged.extend(seq.token_ids[offset : offset + num])
        # Checked here because nothing downstream will: the array below wraps
        # whatever length was staged, and a sequence too short to fill its
        # window would otherwise leave the batch quietly short.
        if len(staged) != total_tokens_num:
            raise ValueError(
                f"staged {len(staged)} tokens for a batch of {total_tokens_num}: "
                "a sequence is shorter than the window scheduled for it"
            )
        # Wrapped, not copied into a fresh array: consumers only ever read this
        # or rebind it, so the staging buffer can be the buffer.
        self.scheduled_tokens = np.frombuffer(staged, dtype=np.int32)

        if num_spec_step > 0 and scheduled_spec_decode_tokens is not None:
            # One row per sequence, in batch order. The caller's dict is keyed
            # by request id and holds only sequences that DO have drafts, so
            # densifying it with `list(...values())` drops the others and
            # shifts every later row onto the wrong sequence — consumers index
            # this by batch position (`prepare_input_ids`), which turns that
            # shift into one sequence silently reading another's drafts.
            #
            # Rows are collected and written in one assign: a per-row write
            # costs ~245ns of dispatch against a row this short, so the marshal
            # was mostly dispatch (3.7x at bs=256). Rows that are not
            # full width are padded rather than dropping the batch back to the
            # per-row form, because at a large batch a sequence joins decode
            # nearly every step and would take every other sequence with it.
            no_drafts = np.zeros(num_spec_step, dtype=np.int32)
            rows = []
            for req_id in self.req_ids:
                drafts = scheduled_spec_decode_tokens.get(req_id)
                if drafts is not None and drafts.size == num_spec_step:
                    rows.append(drafts)
                elif drafts is None or drafts.size == 0:
                    rows.append(no_drafts)
                else:  # short or long: onto a row of its own, never the shared one
                    padded = no_drafts.copy()
                    padded[: min(drafts.size, num_spec_step)] = drafts[:num_spec_step]
                    rows.append(padded)
            # `concatenate` rejects an empty list, which a warmup batch is.
            flat = (
                np.concatenate(rows, dtype=np.int32)
                if rows
                else np.empty(0, dtype=np.int32)
            )
            self.scheduled_spec_decode_tokens = flat.reshape(len(seqs), num_spec_step)
        self.block_tables = [
            seq.block_table for seq in seqs.values() if seq.block_table
        ]
        # Only mixed attention splits this filtered table into row segments.
        if total_seqs_num_prefill and total_seqs_num_decode:
            self.block_table_rows = [
                i for i, seq in enumerate(seqs.values()) if seq.block_table
            ]
        self.last_block_num_tokens = [
            _seq.last_block_num_tokens for _seq in seqs.values()
        ]

        # Total number of tokens scheduled for all requests.
        self.total_tokens_num = total_tokens_num
        self.total_tokens_num_prefill = total_tokens_num_prefill
        self.total_tokens_num_decode = total_tokens_num_decode

        # Total number of reqs scheduled for all requests.
        self.total_seqs_num = total_seqs_num
        self.total_seqs_num_prefill = total_seqs_num_prefill
        self.total_seqs_num_decode = total_seqs_num_decode
        self.is_mixed = total_seqs_num_prefill > 0 and total_seqs_num_decode > 0

        self.connector_meta_output = connector_meta_output
        self.finished_recving_kv_req_ids: list[int] = []

        self.is_dummy_run = is_dummy_run
        self.num_spec_step = num_spec_step
        # Set by the PP head on a batch whose completion it waits for although
        # the batch produces no output. It travels with the metadata, so the
        # last stage acks exactly the batches the head waits on.
        self.pp_completion_ack = False

        # Detailed attention aggregates (set by Scheduler.compute_detailed_aggregates
        # when profiling is active and ATOM_ENABLE_DETAILED_ANNOTATION is set).
        # None on the normal path; consumed by ModelRunner.run_model to extend
        # the prefill[]/decode[] trace labels.
        self.detailed_sqsq: int | None = None  # sum N_Q^2
        self.detailed_sqsk: int | None = None  # sum N_Q*N_KV
        self.detailed_sk: int | None = None  # sum N_KV

        # Key into ModelRunner's stream pool for CU-masked disagg streams.
        # None means full-CU fallback (no mask).
        self.cu_stream_fraction = cu_stream_fraction
        # RapidServe: was a prefill forward running beside this decode step?
        # Set after construction by `DecodeEngineCore._process_engine_step_inner`
        # from the all-reduced `group.busy`, exactly as the prefill engine sets
        # `cu_stream_fraction` on the batch it is handed. Consumed only by the
        # `decode[]` trace label (`ov=`).
        #
        # NOT derivable from `cu_stream_fraction`: that is None whenever
        # masking is off, which is the default (`--disagg-constrained`
        # unset), so it answers "was this step masked", not "did it overlap".
        # None means nobody stamped it -- every non-rapidserve path -- and the
        # label omits the field entirely rather than claiming a solo step.
        self.prefill_overlap: bool | None = None
        # Explicit spans support arbitrary chunks. Retain the CPU payload on
        # the request for retry, and omit pixels after workers acknowledge it.
        self.multimodal_data = {}
        for seq in seqs.values():
            data = getattr(seq, "multimodal_data", None)
            if data is None or seq.type != SequenceType.PREFILL:
                continue
            if "embedding_spans" in data:
                self.multimodal_data[seq.id] = prefill_media_payload(
                    data, seq.cache_seed, cache_ready=seq.multimodal_cache_ready
                )
            else:
                self.multimodal_data[seq.id] = data
                seq.multimodal_data = None
        self.external_request_ids = [seq.external_request_id for seq in seqs.values()]

        # Metrics reporting only: per-request prefill chunks for GPU timing.
        # Device timing is opt-in because recording GPU events adds overhead,
        # especially for short decode forwards; skip this bookkeeping when off.
        # Freeze request chunk boundaries before schedule-time advancement.
        # Workers receive copies of the batch, not the mutable Sequence objects.
        self.prefill_gpu_requests = []
        if (
            not is_dummy_run
            and total_seqs_num_prefill
            and envs.ATOM_ENABLE_METRICS_DEVICE_TIMER
        ):
            for i, seq in enumerate(seqs.values()):
                # Prefill rows lead (`[prefill | decode]`); a mixed batch's
                # decode rows trail them.
                if i >= total_seqs_num_prefill or seq.prefill_gpu_complete:
                    continue
                # Re-prefill after generation has started is not initial prefill
                # (also excludes D recomputation following a remote prefill).
                if seq.num_tokens > seq.num_prompt_tokens:
                    continue
                final = (
                    bool(is_final_chunk[i])
                    if is_final_chunk is not None
                    else self.num_cached_tokens[i] + int(num_scheduled_tokens[i])
                    >= seq.num_prompt_tokens
                )
                seq.prefill_gpu_chunks += 1
                seq.prefill_gpu_complete = final
                self.prefill_gpu_requests.append(
                    (seq.id, seq.prefill_gpu_chunks, final)
                )

        # logger.info(f"{[el for el in scheduled_spec_decode_tokens.keys()]=}")
        # logger.info(f"{self.num_scheduled_tokens=}")
        # logger.info(f"{self.context_lens=}")
        # logger.info(f"{[len(blk)*16 for blk in self.block_tables]=}")
        # logger.info(f"{self.block_tables=}")

    # Field axes belong to the batch that creates them. New fields must name
    # their axis here before a segment can use them; never infer it from length.
    _ROW_FIELDS = frozenset(
        (
            "req_ids",
            "num_scheduled_tokens",
            "temperatures",
            "return_logprobs",
            "top_logprobs",
            "num_rejected",
            "num_bonus",
            "top_ks",
            "top_ps",
            "needs_independent_noise",
            "required_channel_states",
            "is_first_decode_without_local_prefill",
            "num_cached_tokens",
            "is_final_chunk",
            "next_token_ids",
            "context_lens",
            "scheduled_spec_decode_tokens",
            "last_block_num_tokens",
            "external_request_ids",
        )
    )
    _STATE_FIELDS = frozenset(
        (
            "state_slots",
            "state_slots_committed",
            "state_fork_srcs",
            "state_save_all",
        )
    )
    _REQUEST_MAPS = frozenset(
        (
            "mrope_positions_by_req",
            "mrope_position_deltas",
            "multimodal_data",
            "remote_kv_seq_blocks",
        )
    )
    _SHARED_FIELDS = frozenset(
        (
            "required_channel",
            "is_dummy_run",
            "num_spec_step",
            "cu_stream_fraction",
            "flush_prev",
        )
    )
    _SEGMENT_FIELDS = frozenset(
        (
            "has_prefill",
            "is_mixed",
            "any_logprobs",
            "logprob_requested",
            "logprob_request_indices",
            "logprob_rows",
            "scheduled_tokens",
            "block_tables",
            "block_table_rows",
            "state_rows",
            "replaying",
            "structured_requests",
            "total_tokens_num",
            "total_tokens_num_prefill",
            "total_tokens_num_decode",
            "total_seqs_num",
            "total_seqs_num_prefill",
            "total_seqs_num_decode",
            "connector_meta_output",
            "state_maintenance_ops",
            "finished_recving_kv_req_ids",
            "remote_kv_block_ids",
            "pp_completion_ack",
            "prefill_gpu_requests",
            "detailed_sqsq",
            "detailed_sqsk",
            "detailed_sk",
        )
    )

    def slice_rows(self, start: int, stop: int) -> ScheduledBatch:
        """A mixed batch's attention segment; transfers/metrics stay on the parent."""
        if "block_table_rows" not in vars(self):
            raise ValueError("slice_rows requires mixed-batch row metadata")
        if not 0 <= start <= stop <= self.total_seqs_num:
            raise ValueError(f"invalid batch row slice [{start}:{stop}]")
        known = (
            self._ROW_FIELDS
            | self._STATE_FIELDS
            | self._REQUEST_MAPS
            | self._SHARED_FIELDS
            | self._SEGMENT_FIELDS
        )
        unknown = self.__dict__.keys() - known
        if unknown:
            raise ValueError(
                f"ScheduledBatch fields need a slice policy: {sorted(unknown)}"
            )
        result = object.__new__(ScheduledBatch)
        for name in self._ROW_FIELDS:
            if name not in self.__dict__:
                continue
            value = getattr(self, name)
            if value is not None and len(value) != self.total_seqs_num:
                raise ValueError(f"{name} is not aligned with batch rows")
            setattr(result, name, None if value is None else value[start:stop])
        for name in self._SHARED_FIELDS:
            setattr(result, name, getattr(self, name))
        ids = set(result.req_ids)
        for name in self._REQUEST_MAPS:
            setattr(
                result, name, {k: v for k, v in getattr(self, name).items() if k in ids}
            )
        for rows_name, fields in (
            ("state_rows", self._STATE_FIELDS),
            ("block_table_rows", ("block_tables",)),
        ):
            rows = getattr(self, rows_name)
            indices = [i for i, row in enumerate(rows) if start <= row < stop]
            setattr(result, rows_name, [rows[i] - start for i in indices])
            for name in fields:
                values = getattr(self, name)
                if len(values) != len(rows):
                    raise ValueError(f"{name} is not aligned with {rows_name}")
                setattr(result, name, [values[i] for i in indices])
        token_start = int(self.num_scheduled_tokens[:start].sum())
        token_stop = int(self.num_scheduled_tokens[:stop].sum())
        result.scheduled_tokens = self.scheduled_tokens[token_start:token_stop]
        result.replaying = {
            i - start: v for i, v in self.replaying.items() if start <= i < stop
        }
        result.structured_requests = {
            i - start: v
            for i, v in self.structured_requests.items()
            if start <= i < stop
        }
        result.any_logprobs = any(result.return_logprobs)
        result.logprob_requested = tuple(
            i for i, enabled in enumerate(result.return_logprobs) if enabled
        )
        # Sampling belongs to the parent step. Device indices address its
        # compact logits and must not be inherited by an attention segment.
        result.logprob_request_indices = None
        result.logprob_rows = None
        result.total_seqs_num = stop - start
        result.total_seqs_num_prefill = max(
            0, min(stop, self.total_seqs_num_prefill) - start
        )
        result.total_seqs_num_decode = (
            result.total_seqs_num - result.total_seqs_num_prefill
        )
        result.has_prefill = result.total_seqs_num_prefill > 0
        result.is_mixed = result.has_prefill and result.total_seqs_num_decode > 0
        result.total_tokens_num = token_stop - token_start
        result.total_tokens_num_prefill = int(
            result.num_scheduled_tokens[: result.total_seqs_num_prefill].sum()
        )
        result.total_tokens_num_decode = (
            result.total_tokens_num - result.total_tokens_num_prefill
        )
        result.connector_meta_output = None
        result.state_maintenance_ops = StateMaintenanceOps()
        result.finished_recving_kv_req_ids = []
        result.remote_kv_block_ids = sorted(
            {b for blocks in result.remote_kv_seq_blocks.values() for b in blocks}
        )
        result.pp_completion_ack = False
        result.prefill_gpu_requests = []
        result.detailed_sqsq = result.detailed_sqsk = result.detailed_sk = None
        return result

    def produces_output(self) -> bool:
        """True if this batch yields a token the head must consume.

        Decode batches always do. A pure-prefill batch yields a token only
        when at least one seq is on its final chunk; a batch of middle chunks
        produces nothing.

        A DP-sync dummy answers True and must: reporting lags a step, so the
        dummy is what flushes the last real one. Skip its `postprocess` and
        the request waking up after it has an anchor on neither side.
        """
        if self.total_seqs_num_decode > 0:
            return True
        if self.is_final_chunk is None:
            return True
        return any(self.is_final_chunk)

    def final_prefill_requests(self) -> int:
        """The requests whose prompt this batch's prefill finishes; none for a
        dummy batch, whose rows belong to no request."""
        if self.is_dummy_run or not self.total_seqs_num_prefill:
            return 0
        finals = self.is_final_chunk
        return sum(
            1
            for i, n in enumerate(self.num_scheduled_tokens)
            if n and (finals is None or finals[i])
        )


def _cut_floor(seq: Sequence, start: int, resume: int) -> int:
    """Where a checkpoint cut of a forward from `start` must land above: where
    the seq resumed (`resume`, or the `until` of the replay the forward
    continues), since below it a forward recomputing cached rows
    (`BlockManager.replay_start`) holds no state worth keeping. A DeepSeek-V4
    bounded replay has rebuilt the state whole by that point, so a cut may land
    right on it, and a later branch at the same hit restores from there instead
    of replaying again."""
    floor = max(start, resume, seq.replay_until)
    if seq.replays_hit and floor > start:
        floor -= 1
    return floor


def _scheduled_replay_until(batch, i: int) -> int:
    """Where batch entry `i`'s forward resumed if it started below that point
    (`ScheduledBatch.replaying`), as scheduled, 0 otherwise. Under pipeline
    parallelism a later chunk's scheduling may already have moved the live
    `Sequence.replay` by the time this batch is post-processed."""
    replay = (getattr(batch, "replaying", None) or {}).get(i)
    return 0 if replay is None else replay.until


class ScheduledBatchOutput:
    """Token-level results from a single forward pass.

    Attributes:
        token_ids: Mapping of request ID -> accepted token IDs.
        draft_token_ids: Speculative draft tokens (one row per request).
        num_rejected: Per-request count of rejected speculative tokens.
        num_bonus: Per-request count of bonus accepted tokens.
        is_deferred_out: Whether output was deferred from a previous step.

    NumPy views are copied before the result enters the output queue. Views
    returned by asynchronous D2H copies otherwise keep pinned tensor storage
    alive until the transport thread replaces its previous result, putting
    pinned-memory allocator work on the next result's serialization path.
    """

    def __init__(
        self,
        req_ids: list[int],
        token_ids: list[tuple[int, ...]],
        num_rejected: np.ndarray | None,
        num_bonus: np.ndarray | None,
        draft_token_ids: np.ndarray | None,
        is_deferred_out: bool = False,
        is_prev_prefill=False,
        logprobs=None,
        dspark_ell: np.ndarray | None = None,
        constraint_errors: dict[int, str] | None = None,
    ):
        self.req_ids = req_ids
        self.constraint_errors = constraint_errors or {}
        self.token_ids = token_ids
        self.draft_token_ids = self._copy_array_view(draft_token_ids)
        self.num_rejected = self._copy_array_view(num_rejected)
        self.num_bonus = self._copy_array_view(num_bonus)
        self.is_deferred_out = is_deferred_out
        self.is_prev_prefill = is_prev_prefill
        self.logprobs = logprobs
        # DSpark Phase 2: {req_id: ell_r} from this step's propose() — the
        # scheduler-chosen verify length per request. Rides back to the
        # (main-process) scheduler so the NEXT step can size each request's
        # verification to ell_r+1. None when DSpark scheduling is off.
        self.dspark_ell = dspark_ell
        # O(1) lookup: req_id -> index (lazy-built on first access)
        self._req_id_to_idx: dict[int, int] | None = None

    @staticmethod
    def _copy_array_view(value):
        # Keep already-owned arrays and non-array values unchanged. In
        # particular, this does not allocate anything for output-less batches.
        if isinstance(value, np.ndarray) and not value.flags.owndata:
            return value.copy()
        return value

    def get_idx(self, req_id: int) -> int | None:
        """O(1) lookup of request index by id."""
        if self._req_id_to_idx is None:
            self._req_id_to_idx = {rid: i for i, rid in enumerate(self.req_ids)}
        return self._req_id_to_idx.get(req_id)


def _sched_role(config) -> str:
    """Which scheduler produced a batch: single / prefill / decode.

    Module-level, NOT a method: `PrefillExecutor` does not inherit from
    `Scheduler` (it has no BlockManager and shares none of its scheduling), so
    a helper defined on `Scheduler` and called from all three is an
    `AttributeError` on exactly one of them -- found the hard way.

    Three answers, not two. `single` is a non-disagg engine, and it is the
    BASELINE every rapidserve measurement is read against; folding it into
    `decode` makes a filter on one silently include the other.
    """
    if getattr(config, "disagg_is_decode", False):
        return "decode"
    if getattr(config, "enable_rapidserve", False):
        return "prefill"
    return "single"


def _log_sched_batch(config, kind: str, seqs, num_scheduled_tokens) -> None:
    """One line per scheduled batch, identical in shape on all three paths.

    `seqs` is the id->Sequence mapping the batch was built from and
    `num_scheduled_tokens` is positionally aligned with it -- the same pairing
    `ScheduledBatch` relies on, so a mismatch surfaces here as `?` instead of
    being silently absorbed.

    `kind` separates a prefill batch from a decode one on the engine that can
    produce both (`Scheduler`), where `role` alone cannot.
    """
    from atom.utils import envs as _envs

    if not getattr(_envs, "ATOM_LOG_SCHED_BATCHES", False):
        return
    try:
        ids = list(seqs.keys()) if hasattr(seqs, "keys") else list(seqs)
        toks = list(num_scheduled_tokens or [])
        pairs = ",".join(
            f"{ids[i]}:{toks[i] if i < len(toks) else '?'}" for i in range(len(ids))
        )
        pc = getattr(config, "parallel_config", None)
        logger.info(
            "[sched] role=%s kind=%s dp=%s seqs=%d tokens=%d [%s]",
            _sched_role(config),
            kind,
            getattr(pc, "data_parallel_rank", 0),
            len(ids),
            sum(toks),
            pairs,
        )
    except Exception:
        # A probe must not break scheduling.
        logger.warning("[sched] log failed", exc_info=True)


class Scheduler:
    """Manages the lifecycle of inference requests through prefill and decode.

    The scheduler maintains two primary queues:

    - **waiting**: Newly arrived requests pending their first prefill.
    - **running**: Active requests that have completed prefill and are
      being decoded token-by-token.

    On each :meth:`schedule` call it selects a batch of sequences that
    fit within the token and sequence budget, allocates KV cache blocks
    via :class:`BlockManager`, and returns a :class:`ScheduledBatch`.

    Integration with the KV disaggregation connector is handled through
    :meth:`_update_waiting_for_remote_kv` (decode side) and
    :meth:`_update_from_kv_xfer_finished` (both sides).
    """

    _ENGINE_LABEL = ""
    _METRICS_ROLE = ""
    # A preempted sequence recomputes its prompt here, which a KV change relies
    # on to keep what was running (see `preempt_running`); an image decode leg
    # whose media its prefill kept cannot, and is finished instead.
    can_recompute_prompts = True
    pd_admission: PdAdmissionController | None = None
    # A PP=1 P/D producer's, deferred or not: `max_tokens` capped at 1 for
    # each handoff request (`_cap_handoff_output`). A deferred one's: the
    # in-flight holds' watchdog.
    caps_handoff_output: bool = False
    _producer_watch: ProducerHoldWatch | None = None
    # Deferred output: hold a seq whose in-flight tokens reach its budget
    # (`_settle_deferred_holds`). Needs a decode loop that skips the held
    # seqs and an engine that flushes owed output when idle.
    holds_inflight_budget: bool = True

    def __init__(
        self,
        config: Config,
        *,
        state_runtime: StateRuntime = DEFAULT_STATE_RUNTIME,
        prefill_token_graphs: bool = False,
    ):
        # Separate phases yield decode only for buckets the runners recorded.
        self._yields_decode_to_group_prefill = (
            prefill_token_graphs and not config.enable_mixed_prefill_decode
        )
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self._unreserved_prefill_limits = PrefillLimits(self.max_num_batched_tokens)
        # DP prefill cost balancing, on whenever DP attention runs more than
        # one rank: every rank estimates the cost of its chunk at the whole
        # batch budget; the ranks then aim at one cost target, a costlier rank
        # shrinking its chunk. The costs ride the PrefillDelayer's all_reduce,
        # so balancing needs the delayer (ATOM_ENABLE_PREFILL_DELAYER).
        dp_size = getattr(
            getattr(config, "parallel_config", None), "data_parallel_size", 1
        )
        self.cost_balance = (
            getattr(config, "enable_dp_attention", False) and dp_size > 1
        )
        self._balance_token_weight = envs.ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT
        self._balance_slack = envs.ATOM_DP_PREFILL_BALANCE_SLACK
        self._balance_min_tokens = envs.ATOM_DP_PREFILL_BALANCE_MIN_TOKENS
        # This tick's prefill cost limit and what admission has spent of it;
        # see `_prefill_room`.
        self._tick_cost_limit = math.inf
        self._tick_cost = 0.0
        # steps, tokens, own cost, target, steps shrunk
        self._balance_stats = [0, 0, 0.0, 0.0, 0]
        self.long_prefill_token_threshold = config.long_prefill_token_threshold
        self.max_model_len = config.max_model_len
        self.bos_token_id = config.bos_token_id
        self.eos_token_id = config.eos_token_id
        self.stop_token_ids = config.stop_token_ids
        # Built before the block manager: a connector may provide its pool.
        from atom.utils.forward_context import get_kvconnector

        self.kv_connector = get_kvconnector("scheduler", config)
        self.block_manager = BlockManager(
            config,
            state_runtime=state_runtime,
            kv_connector=self.kv_connector,
        )
        self.stages_state_on_finish = self.block_manager.num_state_transfer_slots > 0
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.config = config
        # tokens a replaying forward carries from before it (`Replay.history_ids`)
        self.replay_history_tokens = getattr(config, "replay_history_tokens", 0)
        pc = getattr(config, "parallel_config", None)
        self.metrics = SchedulerMetrics(
            getattr(pc, "data_parallel_rank", 0)
            * getattr(config, "pipeline_parallel_size", 1)
            + getattr(pc, "pipeline_parallel_rank", 0),
            self._METRICS_ROLE or "default",
            request_context_enabled=getattr(
                config, "enable_request_context_metrics", False
            ),
        )

        # Admit-rejected seqs (those `_unschedulable_reason` flags). Drained
        # by `take_rejected` each EngineCore step; routed through the same
        # output_queue path as forward-finished seqs.
        self._rejected: list[Sequence] = []

        # KV transfer bookkeeping
        self.finished_recving_kv_req_ids: list[int] = []
        self.failed_recving_kv_req_ids: list[int] = []
        self.deferred_free_blocks: dict[int, Sequence] = {}
        # Reclamation bookkeeping for offload saves whose completion is never
        # reported (see `_reconcile_stalled_deferred_saves`).
        self._abandoned_saves: int = 0
        # Set by the PP head: a lost stage report leaves a partial quorum in
        # its `PPKVAggregator`, which the scheduler owns no handle on. A direct
        # callback rather than a buffer -- under `pp_size == 1` nobody sets it,
        # and an unread buffer is its own slow leak.
        self.on_save_abandoned = None
        self._next_save_reconcile_at: float = 0.0

        # Scheduling delay for batching efficiency
        self.prev_time = 0.0
        # Did we schedule a prompt at previous step?
        self.prev_prompt = False
        # Latency of the last prompt step
        self.last_prompt_latency = 0.0
        self.delay_factor = config.scheduler_delay_factor

        # Speculative decoding. A P/D producer is excluded for the same reason
        # `PrefillExecutor` is: it prefills, samples T0 and hands the request
        # off, so it never proposes. That holds for every producer, so this
        # does not follow the deferred-output decision (`defers_output`): a
        # deferred producer (every paged one; one with recurrent state only
        # under `ATOM_PD_PRODUCER_DEFER_OUTPUT`) holds a handoff request
        # (`max_tokens` 1, `add`) while its T0 is in flight, never decoding it
        # on P (`_inflight_token_block`).
        # Leaving speculation on here would still pad every sequence with
        # `mtp_k` placeholders and size its decode window to `mtp_k + 1`, and
        # the padding holds `num_tokens` `mtp_k` short of `max_tokens` so the
        # handoff never fires -- the producer keeps decoding a request whose
        # drafts do not exist. The drafter itself stays loaded: the producer
        # still writes the draft's context KV into the shared pool at prefill.
        is_pd_producer = kv_config_has_producer(
            getattr(config, "kv_transfer_config", {}) or {}
        )
        has_spec = config.speculative_config is not None
        self.use_spec = has_spec and not is_pd_producer
        self.mtp_k: int = (
            config.speculative_config.num_speculative_tokens if self.use_spec else 0
        )  # type: ignore
        # Successor-token metadata belongs to the drafter, not to whether this
        # engine verifies drafts. A P/D producer keeps the drafter loaded and
        # still writes its context KV, but `use_spec` stays off so it never
        # pads or verifies. Gating this on `use_spec` left EAGLE's middle
        # chunks without `next_token_ids`: compute_draft_kv returned without
        # writing draft KV, and the DP alignment pass kept its dummy anchor.
        # DSpark drafts from aux hidden states and does not read the successor.
        self.drafter_needs_next_token = has_spec and not (
            config.speculative_config.use_dspark()
        )
        pp_size = getattr(config, "pipeline_parallel_size", 1)
        # Positions past `len(seq)` each forward's draft round writes KV to.
        # Allocated before the forward, with the step's own blocks: see
        # `draft_kv_lookahead` for the arithmetic and what an unallocated one
        # costs.
        self.draft_lookahead = draft_kv_lookahead(
            self.mtp_k,
            block_drafter=(has_spec and config.speculative_config.use_dspark()),
        )
        self.block_manager.draft_lookahead = self.draft_lookahead
        self.is_deferred_out = defers_output(config)
        # A P/D producer hands each request off after its first token (`add`
        # caps `max_tokens` at 1), deferred or not: undeferred (a recurrent
        # state producer by default) the request finishes on T0, and a decode
        # on P would advance the state it hands off past T0. PP is left as it
        # was.
        if is_pd_producer and pp_size <= 1:
            self.caps_handoff_output = True
        if is_deferred_pd_producer(config):
            # Deferred, the in-flight hold keeps every handoff request from a
            # decode on P. Its watchdog and counters are bound here, once; the
            # class default leaves it off.
            self._producer_watch = ProducerHoldWatch()
        if self.use_spec and pp_size > 1:
            logger.info(
                "Speculative decoding: verifying locally under pipeline "
                "parallelism (pipeline_parallel_size=%d).",
                pp_size,
            )
        # `engine_stats` (spec / cache / throughput sections) is constructed
        # below, once `dp_rank` — the throughput section's engine index — is
        # known.
        # Dashboard counters update only at request lifecycle boundaries.
        self.total_prompt_tokens = 0
        self.total_generation_tokens = 0
        self.total_finished_requests = 0
        self.total_preemptions = 0
        # Set by `CoreManager.drained`: requests that have not started stay queued.
        self.admission_closed = False
        self.profile_active = False
        # Cache the env flag once (env vars are fixed at process start) so the
        # per-iteration compute_detailed_aggregates never pays an os.getenv.
        self._detailed_annotation_enabled = envs.ATOM_ENABLE_DETAILED_ANNOTATION

        self.enable_chunked_prefill = config.enable_chunked_prefill
        self.enable_mixed_prefill_decode = config.enable_mixed_prefill_decode
        self.dynamic_chunking_smooth_factor = config.dynamic_chunking_smooth_factor
        self.dynamic_chunking_min_chunk_size = config.dynamic_chunking_min_chunk_size
        self.enable_dynamic_chunking = config.enable_dynamic_chunking
        # Installed after runtime calibration; None keeps fixed/sweep chunking.
        self.dynamic_chunk_predictor: ChunkSizePredictor | None = None
        self._calibrating = self.enable_dynamic_chunking
        # Sweep arm of the request admitted last; a new request takes the other.
        self._calibration_small_arm = False
        # Whether the latest first-chunk sizing drew a sweep arm, so that
        # admitting that request moves the sweep on (see _commit_calibration_arm).
        self._calibration_arm_drawn = False
        # Per-step prefill census (`_record_prefill_supply`); dynamic sizing
        # needs at most one prefill source over the whole window.
        self._recent_prefill_supply: deque[int] = deque(
            maxlen=_DYNAMIC_CHUNKING_SUPPLY_WINDOW
        )
        # Sizing decisions by outcome, reported beside the engine-status line.
        self._dynamic_chunking_counts: Counter[str] = Counter()
        if self._calibrating and self._calibration_arms_collapsed():
            # The two sweep arms are the same aligned size, so the fit can
            # never see MIN_CALIBRATION_CHUNK_SIZES distinct chunks. Give up
            # now instead of polling for a model that cannot be identified.
            logger.warning(
                "Dynamic chunking calibration sweep has only one chunk size "
                "at max_num_batched_tokens=%d, min_chunk_size=%d; chunking "
                "stays fixed. Set --dynamic-chunking-min-chunk-size below "
                "--max-num-batched-tokens to enable it",
                self.max_num_batched_tokens,
                self.dynamic_chunking_min_chunk_size,
            )
            self._calibrating = False
        # Running seqs currently mid-prefill. Excludes `waiting`. The counter
        # lets schedule() skip the running-queue scan on pure-decode steps, and
        # `_record_prefill_supply` adds the admittable waiting seqs to it.
        self._partial_prefill_count: int = 0
        self._schedule_tick: int = 0

        self._num_parked_remote_kv: int = 0

        # Under PP the head keeps several batches in flight, so schedule() must
        # advance chunked-prefill progress itself rather than defer it to
        # postprocess, else back-to-back schedules re-issue the same chunk.
        self.advance_on_schedule: bool = (
            getattr(config, "pipeline_parallel_size", 1) > 1
        )
        # Seq ids held while their sampled tokens are in flight: never decoded
        # (the decode scheduler skips them) and never preempted until those
        # tokens land. Two modes fill it, never both on one engine:
        # - PP: every seq whose token is in the pipeline, so none is decoded
        #   against a token not yet appended (`mark_pp_inflight`, released by
        #   the head after postprocess, `release_pp_inflight`).
        # - Deferred output: a seq whose in-flight tokens already reach its
        #   output budget (`_settle_deferred_holds`), so it is not decoded once
        #   more for tokens it can never emit -- on a P/D producer that decode
        #   would write T0 into the state it hands off. Released when its
        #   output lands, on the next step or an idle flush (`owes_output`).
        self._inflight_token_block: set[int] = set()
        # Seqs whose last chunk ended on a state-checkpoint rung not yet filed,
        # by that chunk's end; prefill skips them. Under PP the next chunk would
        # otherwise overwrite the state slot before it is filed under the rung's
        # hash. Keyed on advance_on_schedule, which only PP sets. Only a class
        # that must file at retire lands here; see `_finalize_prefill_chunk`.
        self._checkpoint_holds: dict[int, int] = {}

        if self._connector_flag("cancels_undispatched_loads"):
            # Only such a connector changes the abort path; any other keeps
            # the class's `_finish_rejected_waiting` as is.
            self._finish_rejected_waiting = self._finish_rejected_waiting_cancelling
        # What a P/D receive's first decode takes past its prompt: T0 and the
        # `mtp_k` verify slots its handoff appends, then the reach past them
        # that `append_blocks_needed` sizes before the step runs, as decode does below.
        decode_reach = max(1 + self.mtp_k, self.draft_lookahead)
        self.pd_admission = PdAdmissionController.from_config(
            config,
            self.kv_connector,
            self.block_manager,
            first_decode_tokens=1 + self.mtp_k + decode_reach,
        )
        bind_block_manager = getattr(self.kv_connector, "bind_block_manager", None)
        if callable(bind_block_manager):
            bind_block_manager(self.block_manager)

        from atom.distributed.kv_events import (
            EventPublisher as _EventPublisher,
        )
        from atom.distributed.kv_events import (
            make_publisher as _make_publisher,
        )

        kv_events_cfg = getattr(config, "kv_events_config", None)
        parallel_cfg = getattr(config, "parallel_config", None)
        dp_rank = (
            getattr(parallel_cfg, "data_parallel_rank", None)
            if parallel_cfg is not None
            else None
        )
        self.engine_stats = EngineStats(
            engine_index=dp_rank or 0,
            label=self._ENGINE_LABEL,
            use_spec=self.use_spec,
            mtp_k=self.mtp_k,
            enable_prefix_caching=config.enable_prefix_caching,
            enable_log_stats=config.enable_log_stats,
            throughput_log_interval_s=config.throughput_log_interval,
            throughput_log_interval_steps=config.throughput_log_interval_steps,
            cache_hit_rate_window=config.cache_hit_rate_window,
            pool_pressure=self.block_manager.pool_pressure,
            transfer_slot_occupancy=(
                self.block_manager.transfer_slot_occupancy
                if self.stages_state_on_finish
                else None
            ),
        )
        if config.enable_prefix_caching:
            self.engine_stats.block_manager = self.block_manager
        # Under pipeline parallelism every stage builds a Scheduler, but only
        # the head stage schedules and hashes blocks; the others never produce
        # events. Give them the null publisher so they neither bind the
        # per-DP-rank endpoints (a downstream stage on the same host would
        # collide with the head) nor emit duplicate streams.
        pp_rank = (
            getattr(parallel_cfg, "pipeline_parallel_rank", 0)
            if parallel_cfg is not None
            else 0
        )
        kv_events_on = kv_events_cfg is not None and kv_events_cfg.enable
        if kv_events_on and pp_rank:
            logger.info(
                "KV event publisher disabled on PP stage %s: only the head "
                "stage publishes",
                pp_rank,
            )
        if kv_events_on and not pp_rank:
            self.kv_event_publisher: _EventPublisher = _make_publisher(
                enabled=True,
                publisher_kind=kv_events_cfg.publisher,
                endpoint=kv_events_cfg.endpoint,
                topic=kv_events_cfg.topic,
                hwm=kv_events_cfg.hwm,
                buffer_steps=kv_events_cfg.buffer_steps,
                replay_endpoint=kv_events_cfg.replay_endpoint,
                replay_buffer_steps=kv_events_cfg.replay_buffer_steps,
                data_parallel_rank=dp_rank,
            )
            logger.info(
                "KV event publisher enabled: kind=%s endpoint=%s "
                "replay_endpoint=%s dp_rank=%s",
                kv_events_cfg.publisher,
                # The zmq publisher offsets its bind addresses per DP rank;
                # log what was actually bound, not the shared config value.
                getattr(self.kv_event_publisher, "endpoint", kv_events_cfg.endpoint),
                getattr(
                    self.kv_event_publisher,
                    "replay_endpoint",
                    kv_events_cfg.replay_endpoint,
                ),
                dp_rank,
            )
        else:
            self.kv_event_publisher = _make_publisher(
                enabled=False,
                publisher_kind="null",
                endpoint="",
            )

        # Set by EngineCore for cross-DP alignment or opt-in TP decode protection.
        self.prefill_delayer: PrefillDelayer | None = None
        # requests added since the previous schedule, the delayer's to weigh
        self._arrived_requests = 0
        self._local_prefill_coalescing = False
        self._inflight_prefix_wait: dict[int, int] = {}
        # Tier loads started early, and the skip reasons of those not started.
        self._early_load = EarlyLoadState()
        # seq id -> when `has_forward_work` first saw it blocked on a tier lookup
        # (ATOM_DP_IDLE_WHEN_BLOCKED). Bounded by the waiting queue.
        self._forward_blocked_since: dict[int, float] = {}
        # (seq id, prompt tokens reused) of requests `share_cache` routing placed
        # on an estimated prefix, for the CoreManager (`_note_dp_reuse`).
        self.dp_reuse_reports: list[tuple] = []

    def _should_yield_decode_to_group_prefill(self, decision: PrefillDecision) -> bool:
        """Whether a decode-only rank yields to a group prefill this tick.

        Separate phases yield for a peer's prefill graph. Mixed scheduling
        lets the rank decode alongside that peer and pads its rows to the
        group's bucket when the step replays a prefill graph.
        """
        # No delayer reports no prefillable rank.
        return bool(
            self._yields_decode_to_group_prefill
            and decision.allow
            and decision.prefillable_ranks > 0
            and not self.prefill_delayer.is_local
        )

    def set_prefill_delayer(self, delayer: PrefillDelayer | None) -> None:
        self.prefill_delayer = delayer
        self._local_prefill_coalescing = delayer is not None and delayer.is_local
        self._inflight_prefix_wait = {}

    def _wait_for_inflight_prefix(self, seq: Sequence, cached_tokens: int) -> bool:
        """Bounded wait for a hybrid producer's planned prompt-end checkpoint."""
        if not self._waits_for_inflight_prefix(seq, cached_tokens):
            return False
        self._inflight_prefix_wait.setdefault(
            seq.id, self._schedule_tick + self.prefill_delayer.ttft_max_ticks
        )
        return True

    def _waits_for_inflight_prefix(self, seq: Sequence, cached_tokens: int) -> bool:
        """Whether `_wait_for_inflight_prefix` would wait; starts no deadline."""
        bm = self.block_manager
        if (
            not bm.enable_prefix_caching
            or not bm.state.enabled
            or bm.state_checkpoint_interval_tokens == 0
            or not seq.has_per_req_cache
            or seq.multimodal_data is not None
        ):
            return False
        deadline = self._inflight_prefix_wait.get(seq.id)
        if deadline is not None and self._schedule_tick >= deadline:
            return False
        for producer in self.running:
            anchor = producer.checkpoint_end_pos
            if (
                producer.status != SequenceStatus.RUNNING
                or producer.num_cached_tokens >= anchor
                or anchor - cached_tokens < self.max_num_batched_tokens
                or anchor >= seq.num_prompt_tokens
                or producer.multimodal_data is not None
                or producer.cache_seed != seq.cache_seed
            ):
                continue
            keepers = bm.checkpointers_at(
                producer,
                anchor,
                # A fork needs room both to preserve the producer's state and
                # to restore it in the consumer's first forward.
                min(producer.num_prompt_tokens - anchor, seq.num_tokens - anchor),
            )
            if not keepers or any(
                cache.applies(seq) and cache not in keepers for cache in bm.state_caches
            ):
                continue
            # Reject divergent heads cheaply; equal long buffers stay in NumPy.
            head = min(anchor, 64)
            if (
                memoryview(seq.token_ids)[:head]
                != memoryview(producer.token_ids)[:head]
            ):
                continue
            if np.array_equal(
                np.frombuffer(seq.token_ids, dtype=np.int32, count=anchor),
                np.frombuffer(producer.token_ids, dtype=np.int32, count=anchor),
            ):
                return True
        return False

    def _is_admittable_prefill(self, seq: Sequence) -> bool:
        """Whether `seq` is prefill work admission can take this tick: the one
        predicate behind the supply of prefill, its token count, the
        prefillable probe, the chunk-cost estimate and the queue-age signal.

        An aborted request or a statically rejected one is not. Nor is one
        parked for a tier load: `_prioritize_ready_remote_kv_requests` resolves
        a finished load before the tick sizes any work, so a request still
        parked is in flight or failed and not yet resolved
        (`_consume_failed_remote_kv` may free and reallocate its blocks, or
        park it again).
        """
        if self._held_back(seq) or seq.status in (
            SequenceStatus.ABORTED,
            SequenceStatus.WAITING_FOR_REMOTE_KVS,
        ):
            return False
        return self._unschedulable_reason(seq) is None

    def _waiting_prefills(self):
        for seq in self.waiting:
            if self._is_admittable_prefill(seq):
                yield seq

    def _tier_loaded_tokens(self, seq: Sequence) -> int:
        """Tokens of `seq` its tier load covers: the planned load boundary, or 0
        once the load failed (the request then falls back to what HBM held)."""
        if self._has_req_id(self.failed_recving_kv_req_ids, seq.id):
            return 0
        return int(seq.offload_loaded_tokens)

    def pending_prefill_tokens(self, seq: Sequence, *, estimate: bool = False) -> int:
        """Prefill tokens `seq` still has to compute on this rank (no side
        effects): what follows its HBM hit and, for a request whose tier load is
        in flight or done, what follows the loaded prefix. With `estimate`, a
        request not allocated yet also counts the router's estimate of its
        cached prefix (`dp_est_cached_tokens`)."""
        cached = seq.num_cached_tokens
        if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
            # Admission resumes at the replay-adjusted start of the loaded
            # boundary, or of the HBM hit once the load failed
            # (`_resume_start_after_tier_load`).
            boundary = max(cached, self._tier_loaded_tokens(seq))
            if boundary > 0:
                return max(
                    0,
                    seq.num_tokens - self._resume_start_after_tier_load(seq, boundary),
                )
        elif estimate and not seq.block_table:
            cached = max(cached, seq.dp_est_cached_tokens)
        return max(0, seq.num_tokens - cached)

    def _still_loading(self, seq: Sequence) -> bool:
        """A remote/tier KV load still in flight: nothing to prefill yet."""
        return seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS and not (
            self._has_req_id(self.finished_recving_kv_req_ids, seq.id)
            or self._has_req_id(self.failed_recving_kv_req_ids, seq.id)
        )

    def _local_prefill_pending_work(self, limits: PrefillLimits) -> ProbedWork:
        """Count probed work; a bounded scan never invents fill for unseen work."""
        # The probe sizes the chunks admission is about to size; only
        # admission's outcomes belong in the sizing report.
        counts = self._dynamic_chunking_counts.copy()
        try:
            return self._probe_local_prefill_work(limits)
        finally:
            self._dynamic_chunking_counts = counts

    def _prefill_probe(
        self, limits: PrefillLimits, found: ProbedWork | None
    ) -> PrefillProbe:
        """Admission's probe for the delayer: the one this tick already ran, else
        a fresh one."""
        return PrefillProbe._make(
            self._local_prefill_pending_work(limits) if found is None else found
        )

    def _probe_local_prefill_work(self, limits: PrefillLimits) -> ProbedWork:
        budget = limits.tokens
        pending = 0
        fresh = 0
        if self._partial_prefill_count:
            for seq in self.running:
                if not seq.is_partial_prefill:
                    continue
                # Phase 1 skips a held seq, so its chunk is not pending work.
                if seq.id in self._checkpoint_holds:
                    continue
                resume = seq.num_cached_tokens
                start = self.block_manager.replay_start(seq, resume, hit=False)
                chunk = self._partial_prefill_chunk(
                    seq,
                    start,
                    resume,
                    pending,
                    cap_from=max(resume, seq.replay_until),
                    budget=budget,
                )
                if not chunk:
                    break
                chunk = self._preview_prefill_chunk(seq, start, resume, chunk)
                pending += chunk
                if pending >= budget:
                    break
        prefillable = pending > 0
        if pending >= budget or len(self.running) >= self.max_num_seqs:
            return prefillable, min(pending, budget), 0, False
        # A chunk counts the rows its forward computes, not the reused prefix.
        slots = self.max_num_seqs - len(self.running)
        parked = self._num_parked_remote_kv
        for seq in self._waiting_prefills():
            tier_waiter = self._tier_waiter_resume(seq)
            offload_resume = tier_waiter is not None
            if tier_waiter is not None:
                # It owns its blocks: nothing to allocate or probe. A replayed
                # hit resumes as one, as admission starts it.
                resume, cached = tier_waiter
            else:
                # The exact probe's answer; the walk is memoised across ticks.
                cached_blocks = self.block_manager.can_allocate_memoized(seq)
                if cached_blocks < 0:
                    break  # Phase 2 also stops at the first allocation refusal.
                if slots <= parked:
                    # A connector query can pin remote KV, so leave it to
                    # admission. Do not count uncertain remote-slot fit as
                    # fill or mistake an individually fitting request for idle.
                    prefillable = True
                    break
                resume = cached_blocks * self.block_manager.hash_block_size
                # Admission waits there only under the local coalescer (Phase 2);
                # on DP>1 it admits the request, so the probe counts it.
                if self._local_prefill_coalescing and self._waits_for_inflight_prefix(
                    seq, max(resume, seq.offload_joint.kv_prefix_tokens)
                ):
                    break  # Admission defers it; the seqs behind it go uncounted.
                cached = self.block_manager.replay_start(seq, resume, hit=True)
            remaining = (
                seq.num_tokens - cached
                if offload_resume
                else self._new_prefill_tokens(seq, cached, resume)
            )
            atomic = self._requires_atomic_prefill(seq)
            if atomic:
                kind = ChunkKind.WHOLE
            else:
                kind = ChunkKind.NEXT if offload_resume else ChunkKind.FIRST
            chunk = self._prefill_chunk_for_budget(
                remaining, budget - pending, pending, history_len=cached, kind=kind
            )
            if chunk is None or (atomic and chunk < remaining):
                # What the batch budget has left cannot take this request.
                return prefillable, pending, fresh, True
            if self._waits_below_resume(seq, cached, chunk, resume):
                break
            chunk = self._preview_prefill_chunk(seq, cached, resume, chunk)
            prefillable = True
            pending += chunk
            fresh += 1
            slots -= 1
            # The resume just consumed its virtual running slot; do not also
            # reserve that same request in the fresh-admission parked count.
            if offload_resume and getattr(seq, "_counted_as_inflight_load", False):
                parked -= 1
            if pending >= budget:
                return True, budget, fresh, False
            if slots == 0:
                break
        return prefillable, pending, fresh, False

    @staticmethod
    def _waits_below_resume(seq: Sequence, start: int, chunk: int, resume: int) -> bool:
        """Whether a forward of `chunk` rows from `start` waits for a step
        that lets it pass `resume`, the point its seq resumed at: one ending
        there or below only recomputes rows the cache holds. A DeepSeek-V4
        bounded replay does not wait: it continues in the next forwards
        (`_resume_prefill`), and a budget narrower than the replay would
        otherwise hold it, and everything queued behind it, forever."""
        return start + chunk <= resume and not seq.replays_hit

    def _offload_prefill_start(self, seq: Sequence, cached: int | None = None) -> int:
        """Where the suffix prefill of a request that owns its blocks resumes;
        `cached` stands in for `seq.num_cached_tokens` (a completed tier load
        not resolved by admission yet)."""
        cached = seq.num_cached_tokens if cached is None else cached
        if cached < seq.num_tokens:
            return cached
        hbs = self.block_manager.hash_block_size
        return max(0, (seq.num_tokens - 1) // hbs * hbs)

    def _resume_start_after_tier_load(self, seq: Sequence, loaded: int) -> int:
        """Where the prefill of `seq` starts once its tier load, covering `loaded`
        tokens, is resolved: the load boundary, moved down by the replay a
        resume at a hit does (`BlockManager.replay_start`)."""
        return self.block_manager.replay_start(
            seq,
            self._offload_prefill_start(seq, loaded),
            hit=self.block_manager.tier_resume_replays(seq),
        )

    def _tier_waiter_resume(self, seq: Sequence) -> tuple[int, int] | None:
        """`(resume, start)` of a request that owns its blocks and resumes
        without a new allocation: one resumed from a tier load, or one whose
        completed load admission has not resolved yet. `resume` is where its
        cached prefix ends and `start` where the forward begins (replay-adjusted).
        None for any other request."""
        if not self._is_offload_prefill_resume(seq):
            return None
        cached = seq.num_cached_tokens
        return (
            self._offload_prefill_start(seq, cached),
            self._resume_start_after_tier_load(seq, cached),
        )

    def _new_prefill_tokens(
        self, seq: Sequence, cached_tokens: int, resume: int | None = None
    ) -> int:
        """Rows a prefill from `cached_tokens` asks for. `resume`: where it
        resumed, at or above `cached_tokens` (`BlockManager.replay_start`); the
        long-prefill cap counts from there, the recomputed rows riding on top."""
        resume = cached_tokens if resume is None else resume
        remaining = seq.num_tokens - cached_tokens
        if (
            not self._requires_atomic_prefill(seq)
            and self.enable_chunked_prefill
            and 0 < self.long_prefill_token_threshold < seq.num_tokens - resume
        ):
            remaining = self.long_prefill_token_threshold + resume - cached_tokens
        return remaining

    def _resume_prefill(self, seq: Sequence, start: int, *, hit: bool) -> None:
        """Start `seq`'s prefill forward at `start`, where `BlockManager.
        replay_start` puts it for the point it resumes at, which `seq.replay`
        keeps when the two differ. `hit`: it resumes at a prefix hit, whose
        state a `replay` transfer never brings and a DeepSeek-V4 bounded replay
        (`Sequence.replays_hit`) did not. A DeepSeek-V4 bounded replay may span
        chunks: a forward picking up where one inside it ended continues it,
        writing nothing below the point it resumed at and reading no window row
        below where the replay started."""
        resume = seq.num_cached_tokens
        replay = seq.replay
        if replay is not None and not hit and start == resume < replay.until:
            until, rebuilds, first = replay.until, replay.rebuilds, replay.start
        else:
            until, first = resume, start
            rebuilds = hit and (
                self.block_manager.state.transfer.replays or seq.replays_hit
            )
        seq.replay = (
            Replay(
                until,
                rebuilds,
                tuple(
                    seq.token_ids[max(0, start - self.replay_history_tokens) : start]
                ),
                first,
            )
            if start < until
            else None
        )
        if seq.replay is not None:
            # Wrapped, like the other probes: this method is exercised with
            # stubs carrying only the fields the replay arithmetic reads
            # (`test_resuming_records_where_the_forward_resumed`), and a
            # diagnostic must not dictate what a caller has to provide --
            # still less break the scheduling it was added to observe.
            try:
                logger.info(
                    "[replay] role=%s seq=%s REQUIRED: forward starts at %d but "
                    "the seq resumed at %d (%d rows recomputed) "
                    "rebuilds_state=%s history=%d",
                    _sched_role(getattr(self, "config", None)),
                    getattr(seq, "id", "?"),
                    start,
                    resume,
                    resume - start,
                    seq.replay.rebuilds,
                    len(seq.replay.history_ids),
                )
            except Exception:
                logger.warning("[replay] log failed", exc_info=True)
        seq.num_cached_tokens = start

    def _chunk_cost(self, start: int, chunk: int) -> float:
        """Estimated prefill cost of `chunk` new tokens after `start` cached
        ones: a per-token term plus the context each new token attends."""
        return chunk * (self._balance_token_weight + start + chunk / 2)

    def _prefill_room(self, batched_tokens: int, start: int, budget: int) -> int:
        """New tokens a seq whose chunk starts at `start` may still add this
        tick: the batch budget, and under cost balancing the cost left to the
        step's target (largest k with `_chunk_cost(start, k)` <= what is left),
        but never below the balancing floor of `_balance_min_tokens`.

        `budget` replaces `max_num_batched_tokens` as the batch budget when
        decode-first reservation has held back the in-flight decodes' share."""
        cap_room = budget - batched_tokens
        if self._tick_cost_limit == math.inf:
            return max(cap_room, 0)
        left = self._tick_cost_limit - self._tick_cost
        room = 0
        if left > 0:
            a = self._balance_token_weight + start
            room = int(math.sqrt(a * a + 2.0 * left) - a)
        room = max(room, self._balance_min_tokens - batched_tokens)
        return max(min(room, cap_room), 0)

    def _decode_candidates(self):
        """Running rows eligible for decode in this step, in scheduling order."""
        return (
            seq
            for seq in self.running
            if not seq.is_partial_prefill and seq.id not in self._inflight_token_block
        )

    def _budget_for_decodes(self, n_decode, reserved_blocks):
        # Zero prevents prefill execution, not transfer completion or reclaiming
        # a settled KV owner. Decode demand is finalized before selecting chunks.
        if reserved_blocks and not self.block_manager._has_page_units(reserved_blocks):
            return 0
        budget = self.max_num_batched_tokens
        n_decode = min(n_decode, self.max_num_seqs)
        floor = prefill_floor(budget)
        reserve = min(n_decode * (self.mtp_k + 1), budget - floor)
        return budget - reserve

    def _mixed_decode_seats(self):
        """Maximum decodes beside a one-token, one-row prefill."""
        return decode_seats(
            self.max_num_batched_tokens, self.max_num_seqs, self.mtp_k + 1
        )

    def _prefill_limits(self) -> PrefillLimits:
        """Reserve existing decodes; P/D promotions extend this before admission."""
        candidates = list(self._decode_candidates())
        width = self.mtp_k + 1
        # Prefill may use less than its token budget. Protect every decode
        # that could join even a one-token, one-row prefill; the decode loop
        # can spend all remaining tokens. Without prefill, no pages are spent
        # on its admission and the ordinary decode checks govern the step.
        seats = self._mixed_decode_seats()
        blocks = sum(
            self.block_manager.append_blocks_needed(seq, width, self.draft_lookahead)
            for seq in candidates[:seats]
        )
        return PrefillLimits(
            self._budget_for_decodes(len(candidates), blocks), blocks, len(candidates)
        )

    def _promote_mixed_remote_decodes(self, limits: PrefillLimits) -> PrefillLimits:
        """Promote ready P/D receives with running slots before selecting prefill.

        Promotion executes no prefill, but its decode reserve reduces the prefill
        budget. A receive without a running slot remains a possible KV victim.
        """
        if self._connector_flag("is_offload") or not self.finished_recving_kv_req_ids:
            return limits
        ready = {str(req_id) for req_id in self.finished_recving_kv_req_ids}
        count = limits.num_decodes
        blocks = limits.reserved_decode_blocks
        seats = self._mixed_decode_seats()
        width = self.mtp_k + 1
        for _ in range(len(self.waiting)):
            seq = self.waiting.popleft()
            if (
                seq.status != SequenceStatus.WAITING_FOR_REMOTE_KVS
                or str(seq.id) not in ready
                or len(self.running) >= self.max_num_seqs
                # a drain holds it: it starts after the drain
                or self._held_back(seq)
            ):
                self.waiting.append(seq)
                continue
            reason = self._unschedulable_reason(seq)
            if reason is not None:
                self._finish_rejected_waiting(seq, reason=f"unschedulable: {reason}")
                continue
            remote_ready = self._resolve_waiting_remote_kv(seq, self.waiting)
            if remote_ready:
                self._schedule_first_decode_after_remote_kv(seq)
                if count < seats:
                    blocks += self.block_manager.append_blocks_needed(
                        seq, width, self.draft_lookahead
                    )
                count += 1
            elif remote_ready is False:
                self.waiting.append(seq)
        return PrefillLimits(limits.tokens, blocks, count)

    def _estimate_prefill_chunk_cost(self, limits: PrefillLimits) -> float:
        """Cost of the chunk this rank would prefill with its prefill budget
        (`_prefill_limits().tokens`, after reserving mixed decode tokens):
        resumable partials first, then the head of `waiting`, probing the
        prefix cache without recording (`can_allocate_memoized`). An estimate
        -- the real admission may park or skip some of these seqs."""
        token_cap = limits.tokens
        tokens, cost = 0, 0.0
        if self._partial_prefill_count > 0:
            for seq in self.running:
                if not seq.is_partial_prefill:
                    continue
                remaining = seq.num_tokens - seq.num_cached_tokens
                # A continued replay's rows below its `until` ride on top.
                cap_from = max(seq.num_cached_tokens, seq.replay_until)
                if 0 < self.long_prefill_token_threshold < seq.num_tokens - cap_from:
                    remaining = (
                        self.long_prefill_token_threshold
                        + cap_from
                        - seq.num_cached_tokens
                    )
                k = min(remaining, token_cap - tokens)
                if k <= 0:
                    return cost
                cost += self._chunk_cost(seq.num_cached_tokens, k)
                tokens += k
        for seq in itertools.islice(self._waiting_prefills(), self.max_num_seqs):
            if tokens >= token_cap:
                break
            tier_waiter = self._tier_waiter_resume(seq)
            if tier_waiter is not None:
                resume, start = tier_waiter
            else:
                # Runs on every tick with prefill work, holds included: reuse
                # the walk across ticks; the answer is the exact probe's.
                cached_blocks = self.block_manager.can_allocate_memoized(seq)
                if cached_blocks < 0:
                    break
                # From where the forward will really start, as admission
                # budgets it: a replayed hit starts below itself.
                resume = cached_blocks * self.block_manager.hash_block_size
                start = self.block_manager.replay_start(seq, resume, hit=True)
            k = min(self._new_prefill_tokens(seq, start, resume), token_cap - tokens)
            if k > 0:
                cost += self._chunk_cost(start, k)
                tokens += k
        return cost

    def _balance_prefill_step(self, own: float) -> None:
        """Set this prefill step's cost target from every DP rank's chunk cost.

        The costs rode the delayer's all_reduce this tick (`own` is this rank's,
        0 when it estimated none), so every rank sees the same list. The target
        is the costliest chunk, lowered to `1 + slack` times the mean over the
        ranks that prefill: a rank above it shrinks its chunk. No rank
        reporting a cost means no rank has prefill work: nothing to balance."""
        costs = [c for c in self.prefill_delayer.rank_prefill_costs if c > 0]
        if not costs:
            return
        target = min(max(costs), sum(costs) / len(costs) * (1 + self._balance_slack))
        self._tick_cost_limit = target
        st = self._balance_stats
        st[0] += 1
        st[2] += own
        st[3] += target
        st[4] += own > target

    def _log_prefill_balance(self, tokens: int) -> None:
        st = self._balance_stats
        st[1] += tokens
        if st[0] and st[0] % 50 == 0:
            logger.info(
                "prefill cost balance: steps=%d mean_tokens=%.0f "
                "own/target cost=%.3f shrunk=%d (cap %d tokens)",
                st[0],
                st[1] / st[0],
                st[2] / st[3] if st[3] else 0.0,
                st[4],
                self.max_num_batched_tokens,
            )

    def _partial_prefill_chunk(
        self,
        seq: Sequence,
        start: int,
        resume: int,
        batched_tokens: int,
        *,
        cap_from: int | None = None,
        budget: int,
    ) -> int:
        """The next chunk of a running prefill that resumes at `resume` and
        starts at `start`, or 0. A chunk ending at or below `resume` only
        recomputes rows the cache holds, and the next pass would back off the
        same way again, forever: it waits for a step with room instead.
        `cap_from`: where the long-prefill cap counts from, `resume` unless the
        forward continues a bounded replay, whose rows below its `until` ride
        on top as its first forward's did.

        `budget` is what prefill may spend this step: the whole
        `max_num_batched_tokens` unless decode-first reservation has held back
        the in-flight decodes' share."""
        cap_from = resume if cap_from is None else cap_from
        remaining = seq.num_tokens - start
        if 0 < self.long_prefill_token_threshold < seq.num_tokens - cap_from:
            remaining = self.long_prefill_token_threshold + cap_from - start
        chunk = self._chunked_prefill_size(
            remaining,
            self._prefill_room(batched_tokens, start, budget),
            batched_tokens,
            history_len=start,
            kind=ChunkKind.NEXT,
        )
        return chunk if start + chunk > resume else 0

    def _preview_prefill_chunk(
        self, seq: Sequence, start: int, resume: int, chunk: int
    ) -> int:
        # Estimation must not cancel a state fork. Only the actual admission
        # finalizes that decision after the delayer releases the batch.
        if self._requires_atomic_prefill(seq):
            return chunk
        target = self.block_manager.checkpoint_cut(
            seq, _cut_floor(seq, start, resume), start + chunk, record=False
        )
        if target:
            return target - start
        return self.block_manager.align_midstep_chunk(seq, start, chunk)

    def _can_admit_head_prefill(self) -> bool:
        """Match SGL's `local_prefillable=True` semantics: report True iff
        this rank would *actually* admit a new prefill this tick.

        Just having `self.waiting` non-empty is too coarse — during a
        concurrent-burst workload (e.g. 1k/1k @ high concurrency) every
        DP rank has a full waiting queue, so `bool(self.waiting)` is
        ALWAYS True on all ranks → status="all" → delayer never engages.
        But only the 1-2 ranks with free KV blocks actually admit a
        prefill that tick; the other 6-7 ranks decode. That's the real
        "mixed" we need to delay.

        We peek the front of `waiting` (skipping a few unschedulable
        entries) and check `can_allocate` + token-budget, mirroring the
        same checks the admission while-loop runs below.
        """
        if self._partial_prefill_count > 0:
            return True
        if not self.waiting:
            return False
        # Same reach as Phase 2: it walks past heads whose tier lookup is in
        # flight (`prefix_waiters`), up to `prefix_bypass_left` of them, and
        # admits what follows. Stopping at the first four entries instead
        # reported "not prefillable" while Phase 2 could admit a later
        # request, which then ran alone after a vacuous FIRE.
        examined = 0
        lookup_skips = self._prefix_bypass_limit()
        for seq in self.waiting:
            if examined >= 4:
                break
            if self._held_back(seq):
                continue
            if self._unschedulable_reason(seq) is not None:
                examined += 1
                continue
            if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                # A finished load was resolved at the start of the tick and is
                # WAITING again, below.
                if seq.id in self._early_load.entries:
                    # Phase 2 walks past an early load in flight without
                    # counting it (`early_waiting`), so neither does this probe.
                    continue
                examined += 1
                continue
            if seq.status == SequenceStatus.ABORTED:
                examined += 1
                continue
            if self.block_manager.shared_prefix_pending(seq):
                # Phase 2 parks it among the prefix waiters until its prefix
                # lands from another rank's pool. Asking starts that copy, as
                # a walk below would, so the probe reports what Phase 2 does.
                lookup_skips -= 1
                if lookup_skips < 0:
                    break
                continue
            if self._head_waits_on_tier_lookup(seq):
                # Phase 2 skips it until its lookup answers (`prefix_waiters`),
                # so reporting it prefillable would make the delayer count a
                # rank that then runs a dummy prefill.
                lookup_skips -= 1
                if lookup_skips < 0:
                    break
                continue
            examined += 1
            num_new_tokens = seq.num_tokens - seq.num_cached_tokens
            if (
                not self.enable_chunked_prefill
                and num_new_tokens > self.max_num_batched_tokens
            ):
                continue
            if self._is_offload_prefill_resume(seq):
                # Holds its blocks since before its load: nothing to allocate,
                # and a probe would recompute the hit flags it was admitted
                # with (`replays_hit`), which decide how it resumes.
                return True
            # KV-pressured requests definitely cannot prefill. A fit probe, not
            # an admission: it records nothing, and runs every tick, so the
            # walk is memoised across ticks.
            return self.block_manager.can_allocate_memoized(seq) >= 0
        return False

    def _prefix_bypass_limit(self) -> int:
        """How many heads whose tier lookup is in flight Phase 2 walks past; the
        prefillable-work probe must reach as far as Phase 2 does."""
        return min(16, self.max_num_seqs)

    def _head_waits_on_tier_lookup(self, seq: Sequence) -> bool:
        """Whether Phase 2 would skip `seq` for its in-flight tier lookup
        (`prefix_waiters`): same conditions, same order of the cheap checks. A
        probe: it never starts the lookup's defer window, which Phase 2 starts
        (or `has_forward_work`, at the first vote that sees `seq` blocked)."""
        if (
            self.kv_connector is None
            or self._is_offload_prefill_resume(seq)
            or not self.kv_connector.lookup_would_defer(seq)
        ):
            return False
        return not (
            self._lookup_detach_enabled(seq)
            and self._can_detach_tier_lookup(
                seq,
                self.block_manager.can_allocate_memoized(seq),
            )
        )

    def _kv_usage(self) -> float:
        """Fraction of KV-cache blocks currently in use ∈ [0, 1].

        The `kv_usage` signal for PrefillDelayer's KV watermark bounds — both the
        high watermark (near-full → release, can't accumulate more) and the
        optional low watermark (GPU starving → release, feed it). Derived from
        BlockManager bookkeeping; cheap (no traversal of seq tables).
        """
        bm = self.block_manager
        total = bm.kv.num_usable_blocks
        if total <= 0:
            return 0.0
        return bm.kv.num_used / total

    def _record_throughput(
        self, num_prompt_tokens: int = 0, num_generation_tokens: int = 0
    ) -> None:
        """Feed this tick's token counts into the throughput section of
        `engine_stats` and emit the periodic engine-status log line once
        `throughput_log_interval_s` has elapsed.

        No-op when `--no-enable-log-stats` disabled the section.

        The token counts must be accumulated on every call — they are what the
        line reports — but the three arguments below it are read fresh and then
        discarded on all but one call in `interval / step_time`, which at a 10s
        interval is about one in ten thousand. `window_expired` is a subtract
        and a compare, so gating on it keeps the per-step cost to the counter
        update.
        """
        stats = self.engine_stats
        if not stats.throughput_enabled:
            return
        stats.update_throughput(num_prompt_tokens, num_generation_tokens)
        if not stats.window_expired(time.monotonic()):
            return
        num_running_reqs, num_waiting_reqs = self.get_request_counts()
        stats.maybe_log_throughput(
            num_running_reqs=num_running_reqs,
            num_waiting_reqs=num_waiting_reqs,
            kv_usage=self._kv_usage(),
        )
        if self._dynamic_chunking_counts:
            self._log_dynamic_chunking_counts()

    def heartbeat_throughput(self, now: float) -> None:
        """Close the throughput window on time while the engine sits idle."""
        if self.engine_stats.window_expired(now):
            self._record_throughput()

    def correct_prefix_estimates(self, updates):
        """Correct only unallocated waiting hints; resident KV remains authoritative."""
        by_id = {seq.id: seq for seq in self.waiting}
        for sid, credit in updates:
            seq = by_id.get(sid)
            if (
                seq is not None
                and seq.status == SequenceStatus.WAITING
                and not seq.block_table
            ):
                seq.dp_est_cached_tokens = min(
                    seq.dp_est_cached_tokens, max(0, int(credit))
                )

    def _waiting_new_token_count(self) -> int:
        """Sum of new (uncached) tokens across the ADMITTABLE waiting queue,
        saturated at `max_num_batched_tokens`.

        Feeds PrefillDelayer's coalescer fill signal (accumulate a full prefill
        batch before releasing, instead of firing many tiny fragments). The cap
        early-exits the scan: one batch's worth is all the coalescer compares
        against, so there's no point summing a deep queue.

        Skips unschedulable, ABORTED, in-flight WAITING_FOR_REMOTE_KVS, and
        oversized-when-chunking-off sequences —
        so the "queued work" signal counts only tokens this rank could actually
        prefill this step. Counting remote-KV / unschedulable tokens here would
        inflate the cross-rank aggregate and reach the fill target before a real
        batch has accumulated. A request whose tier load has finished was
        resolved at the start of the tick
        (`_prioritize_ready_remote_kv_requests`) and is prefill work the
        admission pass resumes: it counts what follows its loaded prefix, like
        any waiting prefill; left out, the group's fill stays under target and
        the delayer waits out its stall bound instead. The
        `num_cached_tokens` discount is best-effort:
        an un-admitted seq has not been probed against the prefix cache yet, so
        this is an upper bound on new tokens for cache-hit prompts.
        """
        cap = self.max_num_batched_tokens
        total = 0
        for seq in self._waiting_prefills():
            num_new_tokens = self.pending_prefill_tokens(seq)
            if (
                not self.enable_chunked_prefill
                and num_new_tokens > self.max_num_batched_tokens
            ):
                continue
            total += max(0, num_new_tokens)
            if total >= cap:
                return cap
        return total

    def _partial_prefill_remaining_tokens(self) -> int:
        """Sum of remaining (not-yet-computed) tokens across mid-chunked-prefill
        seqs in `running`, saturated at `max_num_batched_tokens`.

        Folded into the coalescer's pending-token signal so a small partial tail
        chunk does not force its own tiny prefill forward — it accumulates with
        fresh prefills instead, bounded by the coalescer's partial deadline.
        Skipped entirely in the common steady-state (no partial) via the
        `_partial_prefill_count` counter, and stops scanning once all
        `_partial_prefill_count` partials have been summed.

        This is an UPPER BOUND on what a partial can actually contribute in one
        forward: `remaining = num_tokens - num_cached_tokens` does NOT apply the
        per-step `long_prefill_token_threshold` chunk clamp that Phase-1
        scheduling uses, so when that threshold is set the coalescer fill signal
        may read slightly high. Acceptable for a coalescing heuristic; consistent
        with `_waiting_new_token_count`'s best-effort estimate.
        """
        if self._partial_prefill_count == 0:
            return 0
        cap = self.max_num_batched_tokens
        total = 0
        seen = 0
        for seq in self.running:
            if not seq.is_partial_prefill:
                continue
            total += max(0, seq.num_tokens - seq.num_cached_tokens)
            if total >= cap:
                return cap
            seen += 1
            if seen >= self._partial_prefill_count:
                break  # all partials summed; skip the rest of the decode tail
        return total

    def _next_decode_completion_steps(self) -> int | None:
        """Decode steps until the first running decode reaches max_tokens if
        every step accepts all its draft tokens; None without decode. EOS can
        come sooner, rejected drafts make it later. Only an engine that
        verifies drafts (`use_spec`) gains more than a token a step."""
        fewest = None
        for seq in self.running:
            if seq.is_partial_prefill:
                continue
            left = seq.max_tokens - seq.num_completion_tokens
            if fewest is None or left < fewest:
                fewest = left
        if fewest is None:
            return None
        tokens_per_step = 1 + self.mtp_k
        return -(-fewest // tokens_per_step)

    def _oldest_waiting_prefill_age_ms(self) -> float:
        """Age in ms (since arrival) of the oldest ADMITTABLE waiting prefill,
        or 0.0 if none.

        After decode protection, max_queue_ms releases extra coalescing based
        on time since arrival, including backlog. This does not bound resource
        or checkpoint waits. Only what `_is_admittable_prefill` accepts
        contributes: not ABORTED, in-flight or failed tier loads, or statically
        rejected requests, but a request whose tier load finished does.
        """
        oldest_arrive = None
        for seq in self._waiting_prefills():
            if oldest_arrive is None or seq.arrive_time < oldest_arrive:
                oldest_arrive = seq.arrive_time
        if oldest_arrive is None:
            return 0.0
        return max(0.0, (time.time() - oldest_arrive) * 1000.0)

    def publish_kv_events(self) -> None:
        """Drain BlockManager's event log and publish as one EventBatch. Called
        by EngineCore at the end of each scheduler step. No-op when events are
        disabled (NullEventPublisher swallows the publish call)."""
        events = self.block_manager.take_events()
        if events:
            self.kv_event_publisher.publish(events)

    def shutdown_kv_events(self) -> None:
        """Tear down the publisher background thread and ZMQ socket. Called
        by EngineCore on engine shutdown."""
        try:
            self.kv_event_publisher.shutdown()
        except Exception:
            logger.exception("KV event publisher shutdown failed")

    def close_kv_connector(self) -> None:
        """Close the scheduler-side KV connector, if it holds threads or
        sockets (the Mooncake Store's lookup executor). Called by EngineCore on
        engine shutdown."""
        if self.kv_connector is None:
            return
        try:
            self.kv_connector.close()
        except Exception:
            logger.exception("KV connector close failed")

    def is_finished(self):
        # `_rejected` must be considered too: if a batch of seqs is all
        # oversized, schedule() moves them straight from `waiting` to
        # `_rejected`, leaving both `waiting` and `running` empty. Without
        # this check, busy_loop's `is_finished()` short-circuits to True
        # before EngineCore drains `_rejected` via take_rejected(), and
        # llm.generate() blocks forever.
        return (
            (
                not self.waiting
                or (self.admission_closed and all(map(self._held_back, self.waiting)))
            )
            and not self.running
            and not self._rejected
            and not self.deferred_free_blocks
        )

    def _held_back(self, seq: Sequence) -> bool:
        """Whether ``seq`` waits for the drain to end (``admission_closed``): it has
        produced no token (an aborted one is reclaimed as always). A remote-KV receive in
        flight is not held back: it is already admitted (its blocks are allocated and the
        transfer writes into them), so the drain lets it land; once it has landed it is
        held back like the rest and starts after the drain."""
        return (
            self.admission_closed
            and seq.status != SequenceStatus.ABORTED
            and seq.num_tokens == seq.num_prompt_tokens
            and not self._still_loading(seq)
        )

    def has_running_decode(self) -> bool:
        """Whether `running` holds anything besides partial prefills."""
        return len(self.running) > self._partial_prefill_count

    def has_forward_work(self) -> bool:
        """Whether a scheduling pass on this rank may produce a batch now.

        `is_finished` with four kinds of waiting taken out, none of which a
        forward advances (`ATOM_DP_IDLE_WHEN_BLOCKED`):
        - `deferred_free_blocks`: finished requests whose KV a peer (D) or the
          tier still reads; the idle drain polls them;
        - a waiting request whose remote/tier load is in flight
          (`_still_loading`; once it lands or fails, a pass takes it);
        - a P request held at the P/D admission gate until D reserved its
          pages (`admission_ready`, as Phase 2 checks it);
        - a waiting request Phase 2 would pass over for its in-flight tier
          lookup (`_head_waits_on_tier_lookup`), for at most
          `OFFLOAD_LOOKUP_DEFER_S` from when it was first seen here.
        Sends this rank's waiting lookups first (`prefetch_lookups`, as
        `_schedule` does), so a fresh request blocks on its lookup instead of
        costing a pass, and starts the connector's defer window when it first
        sees a request blocked (`lookup_pending`, where the first pass would
        have started it), so the two bounds run together, not back to back.
        Local: no collective. A wrong True costs what the pass cost before (a
        dummy forward); False only while every waiting request is blocked on
        something that completes without a forward.
        """
        blocked_since = self._forward_blocked_since
        if len(blocked_since) > len(self.waiting):
            # Entries of requests that left `waiting` while the vote returned
            # early (runnable work) are dropped here, so the map never holds
            # more entries than `waiting` has requests.
            waiting_ids = {seq.id for seq in self.waiting}
            for sid in [sid for sid in blocked_since if sid not in waiting_ids]:
                del blocked_since[sid]
        if self.running or self._rejected:
            return True
        if not self.waiting or (
            self.admission_closed and all(map(self._held_back, self.waiting))
        ):
            return False
        conn = self.kv_connector
        if conn is not None:
            prefetch = getattr(conn, "prefetch_lookups", None)
            if prefetch is not None:
                prefetch(
                    itertools.islice(self.waiting, 0, envs.OFFLOAD_ASYNC_LOOKUP_DEPTH)
                )
        admission_ready = getattr(conn, "admission_ready", None)
        now = time.monotonic()
        live = set()
        # Phase 2's order: rejection first, then the load, the P/D admission
        # gate and the lookup.
        for seq in self.waiting:
            if self._held_back(seq):
                continue
            if seq.status == SequenceStatus.ABORTED:
                return True  # reclaimed by a pass
            if self._unschedulable_reason(seq) is not None:
                return True  # rejected by a pass at once, whatever it waits on
            loading = seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
            if loading and self._still_loading(seq):
                continue
            if callable(admission_ready) and not admission_ready(seq):
                # Held at the P/D admission gate until D reserved its pages
                # (chunked transfer, ATOM_PD_EARLY_HANDOFF): Phase 2 skips it
                # too. The idle drain ships its admission metadata and polls
                # D's answer; an admission that expires aborts the request,
                # which the next vote counts.
                continue
            if loading:
                return True  # landed or failed: a pass resumes or recomputes it
            if self._head_waits_on_tier_lookup(seq):
                first = blocked_since.get(seq.id)
                if first is None:
                    first = blocked_since[seq.id] = now
                    conn.lookup_pending(seq)
                live.add(seq.id)
                if now - first <= envs.OFFLOAD_LOOKUP_DEFER_S:
                    continue
            return True
        for sid in list(blocked_since):
            if sid not in live:
                del blocked_since[sid]
        return False

    def add(self, seq: Sequence):
        if self.caps_handoff_output:
            self._cap_handoff_output(seq)
        tracing.enqueue(seq)
        self.metrics.enqueue(seq)
        self._warn_if_unschedulable(seq)
        self._register_connector_admission(seq)
        self.waiting.append(seq)
        self._arrived_requests += 1

    def extend(self, seqs: list[Sequence]):
        tracing.enqueue_many(seqs)
        for seq in seqs:
            if self.caps_handoff_output:
                self._cap_handoff_output(seq)
            self.metrics.enqueue(seq)
            self._warn_if_unschedulable(seq)
            self._register_connector_admission(seq)
        self.waiting.extend(seqs)
        self._arrived_requests += len(seqs)

    @staticmethod
    def _cap_handoff_output(seq: Sequence) -> None:
        """A P/D producer emits one token per handoff request (T0) and the
        consumer generates the rest. ATOMesh already sends `max_tokens` 1 on
        the prefill leg (`AtomPairPlan::PREFILL_MAX_TOKENS`), as does the
        in-process P/D pair; any other front end gets it here, at
        admission, so T0 is never followed by a decode on P (which would
        advance the handed-off state past it): deferred, the in-flight hold
        keeps it; undeferred, the request finishes on T0."""
        if seq.max_tokens > 1 and (seq.kv_transfer_params or {}).get(
            "do_remote_decode"
        ):
            seq.max_tokens = 1

    def _register_connector_admission(self, seq: Sequence) -> None:
        # Register every logical P request, including those behind a capacity
        # blocked head. Workers must not expire their D metadata as orphaned.
        admission_ready = getattr(self.kv_connector, "admission_ready", None)
        if callable(admission_ready) and self._unschedulable_reason(seq) is None:
            admission_ready(seq)

    def _deferred_sequence(self, req_id) -> Sequence | None:
        seq = self.deferred_free_blocks.get(req_id)
        if seq is not None:
            return seq
        try:
            return self.deferred_free_blocks.get(int(req_id))
        except (TypeError, ValueError):
            return None

    def _connector_should_defer_free(self, seq: Sequence) -> bool:
        callback = getattr(self.kv_connector, "should_defer_free", None)
        return bool(callable(callback) and callback(seq))

    def _connector_protected_block_ids(self, seq: Sequence) -> frozenset | None:
        """Exact block IDs a pending save still reads, or None if unsupported.

        None means the connector cannot narrow the protection (feature off, no
        offload connector, or this predicate not implemented, e.g. DSV4/K3) --
        the caller must fall back to deferring the whole request. See
        `DenseOffloadScheduler.protected_block_ids`.
        """
        callback = getattr(self.kv_connector, "protected_block_ids", None)
        if not callable(callback):
            return None
        return callback(seq)

    def _connector_can_partially_deallocate_state(self, seq: Sequence) -> bool:
        """Require an explicit connector guarantee before releasing state.

        A PAGE block lease alone says nothing about a recurrent-state source.
        Connectors without this capability therefore remain on the original
        whole-request deferred-free path.
        """
        callback = getattr(self.kv_connector, "can_partially_deallocate_state", None)
        return callable(callback) and callback(seq) is True

    def _drain_source_safe_releases(self) -> None:
        """Free block IDs the offload connector reports as newly source-safe.

        Polled after every `finished_saving` batch and by the stall
        reconciler. No-op for a connector without early block release (the
        method is simply absent).
        """
        take = getattr(self.kv_connector, "take_source_safe_releases", None)
        if not callable(take):
            return
        for block_ids in take():
            if block_ids:
                self.block_manager.free_leased_blocks(block_ids)

    def _connector_release_stalled_save(self, seq: Sequence) -> None:
        """Let the connector drop a stall-escaped save this free surrenders.

        `preempt` frees blocks with `block_manager.deallocate` and no
        `request_finished`, so a K3 request whose `should_defer_free` returned
        False via its stall escape would keep its `_save_tracker` entry -- the
        base save loop could later emit a save reading those now-freed blocks.
        The connector's `should_defer_free` is a pure predicate, so this mutator
        does the cleanup exactly at the free. Guarded because not every connector
        offloads saves.
        """
        callback = getattr(self.kv_connector, "release_stalled_save", None)
        if callable(callback):
            callback(seq)

    def _connector_waits_for_report(self, seq: Sequence) -> bool:
        """Whether the connector refuses clock-based reclaim for this request.

        A connector that cannot prove a stalled transfer stopped touching the
        blocks keeps them until a terminal report and bounds a missing report
        itself (LMCache MP fails stop at its transfer deadline). Abandoning it
        here would release nothing and only log a misleading wedge.
        """
        callback = getattr(self.kv_connector, "waits_for_transfer_report", None)
        return bool(callback(seq)) if callable(callback) else False

    def _connector_abandon_save(self, seq: Sequence) -> None:
        """Tell the connector to drop a save this reclaim just abandoned.

        Without it the connector's `_save_inflight` (and, on K3, the stall
        latch) keeps the reclaimed request forever: `should_defer_free` stays
        True and `has_pending_kv_work()` never goes False, so the engine
        busy-loops. Guarded because not every connector implements offload
        saves.
        """
        callback = getattr(self.kv_connector, "abandon_save", None)
        if callable(callback):
            callback(str(seq.id))

    def _stage_state_for_send(self, seq: Sequence) -> None:
        """Move a finished P/D request's state to a transfer slot, if one is free.

        Its live slots go back to admission now; the runner copies the state
        before the next forward, and the connector pushes it from the transfer slot.
        """
        if produced_no_handoff(seq):
            return
        moved = self.block_manager.move_state_to_transfer_slot(seq)
        if moved is not None:
            self.kv_connector.stage_state_for_send(seq, *moved)

    def _connector_send_finished(self, req_id) -> None:
        """Drop the connector's send claim on a request's source blocks.

        The mutator half of `should_defer_free` for the send leg, as
        `_connector_abandon_save` is for the save leg. Guarded: only a producer
        connector tracks sends.
        """
        callback = getattr(self.kv_connector, "send_finished", None)
        if callable(callback):
            callback(req_id)

    def _connector_abort_send(self, seq: Sequence) -> None:
        """Let the send owner decide whether cancellation can retire its claim."""
        callback = getattr(self.kv_connector, "abort_send", None)
        if callable(callback):
            callback(seq)
        else:
            self._connector_send_finished(seq.id)

    def _connector_source_blocks_released(self, seq: Sequence) -> None:
        """Tell the connector its source blocks are back in the pool.

        The terminal half of `request_finished` for a connector that deferred
        the free. Not `request_finished` a second time: that one also takes the
        P/D send claim, so re-invoking it would re-arm the claim this release
        just cleared. The base requires an explicit implementation; the guard
        also supports an absent connector and minimal scheduler test doubles.
        """
        callback = getattr(self.kv_connector, "source_blocks_released", None)
        if callable(callback):
            callback(seq)

    def _maybe_release_deferred(self, seq: Sequence) -> None:
        """Release once every connector has let go of the source blocks.

        `should_defer_free` is the one predicate; `MultiConnector` ORs it across
        its subs. It must stay a predicate rather than a tally of completion
        reports, because offload also owns chunks it has computed but not yet
        dispatched a save for.

        Deliberately does not call `request_finished` -- callers arrive with the
        request already finished, and a second call re-arms the P/D send claim
        this check just cleared. The block-lifetime cleanup that the second call
        used to carry is now its own hook, `source_blocks_released`, invoked
        below once the free has actually happened.
        """
        if (
            seq.id not in self.deferred_free_blocks
            or getattr(seq, "_awaiting_aborted_load_cleanup", False)
            or self._connector_should_defer_free(seq)
        ):
            return

        self.deferred_free_blocks.pop(seq.id, None)
        self.block_manager.deallocate(seq)
        if self.pd_admission is not None:
            self.pd_admission.release(seq)
        # After the free, not before: the connector may only forget the state
        # keyed on these blocks once nothing can read them again.
        self._connector_source_blocks_released(seq)

    def _save_abandon_timeout_s(self) -> float:
        """Seconds a deferred save may sit before reclamation, or 0 to disable.

        Sourced from the offload connector (`save_abandon_timeout_s`), not
        re-derived here: the window is a function of LMCache's own pin timeout,
        which is the connector's knowledge, and keeping the derivation in one
        place is what stops the safety ordering (reclaim strictly after LMCache
        force-unpins) from silently drifting. Returns 0 when no offload connector
        is attached, which disables reclamation -- there is nothing to reclaim.
        """
        callback = getattr(self.kv_connector, "save_abandon_timeout_s", None)
        return callback() if callable(callback) else 0.0

    def _reconcile_stalled_deferred_saves(self) -> int:
        """Reclaim blocks whose offload save has stalled past the abandon timeout.

        `_maybe_release_deferred` cannot do this: the connector still reports the
        save as pending (`should_defer_free` stays True), which is exactly why
        the blocks were never released. Once the save has been deferred longer
        than `_save_abandon_timeout_s()` -- set above LMCache's pin
        timeout, so upstream has force-unpinned and released the source bytes --
        the save's own hold on the blocks can go. Without this, a single
        never-reported save keeps `has_pending_kv_work()` True forever and the
        engine busy-loops with every GPU idle.

        Abandoning the save is not the same as freeing the blocks: the release
        still goes through `should_defer_free`, so an unreported P/D send keeps
        its source alive and `finished_sending` frees it later -- which is why
        the release attempt repeats every interval while the abandon happens
        once (`_save_abandoned`). The flip side is that this is no longer an
        unconditional escape: if `abandon_save` does not clear every claim (an
        active load does not go through it), the retry never succeeds, so
        `_RELEASE_WEDGE_ATTEMPTS` makes that state loud rather than silent.
        Reclamation does not re-invoke `request_finished`: it was already called
        when the request finished. It does notify the connector via
        `abandon_save` -- freeing the blocks here is not enough on its own: the
        connector holds the save in `_save_inflight` (and, on K3, in the stall
        latch), so `should_defer_free` would stay True and
        `has_pending_kv_work()` would never clear without that drop.

        The complement of the K3 connector's stall escape
        (`kimi_k3.connector.save_stall_seconds()`), not a duplicate of it: that
        one releases the blocks of a save the backend never took, on a shorter
        clock, and leaves a save already handed out alone -- precisely the case
        this reclaims once the report is not coming. Between them every deferred
        save has a way out -- as long as dropping the save drops the last claim.
        """
        timeout = self._save_abandon_timeout_s()
        if timeout <= 0:
            return 0
        now = time.monotonic()
        if now < self._next_save_reconcile_at:
            return 0
        self._next_save_reconcile_at = now + _SAVE_RECONCILE_INTERVAL_S
        # Early-release leases (see `deallocate_partial`) live entirely on the
        # connector, keyed by save generation rather than by seq -- reclaim
        # those first since they are independent of `deferred_free_blocks`
        # below (an early-released request is never parked there).
        reclaim_leases = getattr(self.kv_connector, "reclaim_stale_leases", None)
        lease_reclaims = 0
        if callable(reclaim_leases):
            for block_ids in reclaim_leases(timeout):
                if block_ids:
                    self.block_manager.free_leased_blocks(block_ids)
                    lease_reclaims += len(block_ids)
        if lease_reclaims:
            logger.warning(
                "Reclaimed %d offload save-lease block(s) whose save never "
                "reported after %.0fs.",
                lease_reclaims,
                timeout,
            )
        if not self.deferred_free_blocks:
            return lease_reclaims
        stalled = [
            seq
            for seq in list(self.deferred_free_blocks.values())
            if getattr(seq, "_deferred_save_at", None) is not None
            and now - seq._deferred_save_at >= timeout
        ]
        released = 0
        abandoned = 0
        wedged: list = []
        for seq in stalled:
            if self._connector_waits_for_report(seq):
                continue
            # The save is abandoned once; the release attempt is not. Whether
            # the blocks come back is a separate question -- a send that has
            # not reported still claims them -- and giving up on the first
            # attempt (by clearing the stamp) was how an unanswerable claim,
            # an abort's above all, lost its blocks for good. Retry each
            # interval instead, so a late `finished_sending`, or an explicit
            # retirement, is enough to collect them.
            if not getattr(seq, "_save_abandoned", False):
                self._connector_abandon_save(seq)
                seq._save_abandoned = True
                self._abandoned_saves += 1
                observer = getattr(self, "on_save_abandoned", None)
                if callable(observer):
                    observer(seq.id)
                abandoned += 1
            self._maybe_release_deferred(seq)
            if seq.id not in self.deferred_free_blocks:
                seq._deferred_save_at = None
                released += 1
            else:
                seq._release_attempts = getattr(seq, "_release_attempts", 0) + 1
                if seq._release_attempts == _RELEASE_WEDGE_ATTEMPTS:
                    wedged.append(seq.id)
        if wedged:
            # Once: `_release_attempts` only equals the threshold on one pass.
            logger.error(
                "Blocks for request(s) %s survived %d release attempts (%.0fs) "
                "after their save was abandoned -- a connector still claims the "
                "source and no completion report is coming to retire that "
                "claim. These blocks will not return to the pool and "
                "has_pending_kv_work() stays True. Check the P/D backend's "
                "send completions.",
                wedged,
                _RELEASE_WEDGE_ATTEMPTS,
                _RELEASE_WEDGE_ATTEMPTS * _SAVE_RECONCILE_INTERVAL_S,
            )
        if abandoned or released:
            logger.warning(
                "Abandoned %d offload save(s) still deferred after %.0fs with no "
                "completion report (LMCache force-unpins a stalled save without "
                "reporting it); released %d of %d stalled allocation(s), retrying "
                "the rest while a P/D send still owns the source. "
                "total abandoned_saves=%d",
                abandoned,
                timeout,
                released,
                len(stalled),
                self._abandoned_saves,
            )
        return released + lease_reclaims

    @staticmethod
    def _requires_atomic_prefill(seq):
        data = getattr(seq, "multimodal_data", None)
        return data is not None and "embedding_spans" not in data

    def _unschedulable_reason(self, seq: Sequence) -> str | None:
        """Return a human-readable reason if `seq` is permanently unschedulable.

        Only checks static (configuration-time) capacity. Dynamic conditions
        that can clear up as other seqs finish (e.g. transiently full
        per-req-cache pool) are NOT checked here — they're warned at submit
        time (`_warn_if_unschedulable`) but not eligible for permanent drop
        at schedule time, since the prefill loop's existing `can_allocate`
        check will retry them later.

        Permanent failure modes (each leaves the seq stuck in `waiting`
        forever and would head-of-line block the prefill loop, which
        `break`s on the first oversized seq):
          - prompt longer than `max_model_len` → exceeds per-seq KV cache
            geometry; attention backends size `block_tables` as
            `max_model_len // block_size` cols and would crash with a
            broadcast error at prepare-time. (Checked first since it's the
            usual actionable cause.)
          - prompt longer than `max_num_batched_tokens` AND chunked prefill
            disabled → no single prefill forward can ever fit it (with chunked
            prefill enabled, the prompt is split across steps and this is fine)
          - prompt's KV blocks exceed the total pool size → never fits even on
            a fully empty pool. Counted per-rank (dcp-local, via
            `BlockManager.num_pool_blocks`) to match how the pool is sized and
            drawn, so a dcp>1 deployment admits prompts `dcp_world_size` times
            longer than the global block count alone would suggest.

        Called at submit time (`_warn_if_unschedulable`, which logs the
        reason and adds extra dynamic warnings) and at schedule time
        (drops the seq before it reaches the attention backend).
        """
        num_tokens = seq.num_tokens
        if num_tokens > self.max_model_len:
            return (
                f"input tokens={num_tokens} > max_model_len={self.max_model_len}. "
                f"Increase --max-model-len or shorten the prompt."
            )
        # Only processors with explicit spans and request leases can chunk.
        is_multimodal = self._requires_atomic_prefill(seq)
        if (
            not self.enable_chunked_prefill or is_multimodal
        ) and num_tokens > self.max_num_batched_tokens:
            remedy = (
                "Increase --max-num-batched-tokens or shorten the prompt "
                "(multimodal prompts without embedding spans are never chunked)."
                if is_multimodal
                else "Increase --max-num-batched-tokens, enable chunked "
                "prefill, or shorten the prompt."
            )
            return (
                f"input tokens={num_tokens} > max_num_batched_tokens="
                f"{self.max_num_batched_tokens}. {remedy}"
            )
        bm = self.block_manager
        total_blocks = bm.kv.num_usable_blocks
        # `num_pool_blocks`, not `seq.num_blocks`: the latter counts global
        # blocks, while the pool is sized and drawn per-rank. Under dcp>1 the
        # two differ by `dcp_world_size`.
        pool_blocks = bm.num_pool_blocks(num_tokens)
        if pool_blocks > total_blocks:
            scope = (
                f" (per-rank, dcp={bm.dcp_world_size})" if bm.dcp_world_size > 1 else ""
            )
            return (
                f"needs {pool_blocks} KV blocks{scope} for {num_tokens} input "
                f"tokens > total pool blocks={total_blocks}. Reduce prompt length "
                f"or raise --gpu-memory-utilization. (Per-req state cache lives in "
                f"its own pre-allocated tensor and does not consume pool blocks.)"
            )
        return None

    def _warn_if_unschedulable(self, seq: Sequence) -> None:
        """Log a single warning at submit time for permanently-unschedulable
        sequences. The seq still enters `waiting`; the prefill scheduler drops
        it later (see `schedule`).

        Also surfaces a dynamic configuration-time-only warning when the
        model was started with zero per-req-cache slots (max_num_seqs=0) —
        this is permanent if it holds at submit time, but is NOT eligible
        for schedule-time drop (a future config change could create slots).
        """
        reason = self._unschedulable_reason(seq)
        if reason is not None:
            logger.warning("Request %s will never be scheduled: %s", seq.id, reason)
            return
        bm = self.block_manager
        # No slots ever allocated (max_num_seqs=0 effectively) AND no slots
        # currently in use → seq with has_per_req_cache=True can never enter.
        # "No slots ever existed" is the permanent case, distinguished from
        # "all busy" by the pool's total capacity.
        # An empty free list means either "all slots in use" — which the
        # schedule loop handles by waiting — or "the pool can never hold one
        # request", the permanent case, and only that one is worth warning
        # about.
        #
        # Measured against what one request needs, not against zero. A pool of
        # 3 slots where a request takes `1 + num_spec` = 4 is as permanently
        # unschedulable as an empty one; `== 0` would let it wait forever in
        # silence. The group-shaped predicate this replaced divided before
        # comparing, so it caught that case for free.
        if (
            seq.has_per_req_cache
            and not bm.state.has_free(bm.state_slots_per_req)
            and bm.num_state_slots < bm.state_slots_per_req
        ):
            logger.warning(
                "Request %s will never be scheduled: needs %d per-req cache "
                "slot(s) but the pool holds %d (max_num_seqs=0 for this model "
                "type, or --num-speculative-tokens too high for it).",
                seq.id,
                bm.state_slots_per_req,
                bm.num_state_slots,
            )

    def take_rejected(self) -> list[Sequence]:
        """Pop and return any seqs the prefill scheduler dropped because
        `_unschedulable_reason` flagged them (oversized prompt, exhausted
        pool, etc.). Caller (EngineCore) pushes them onto the same
        output_queue as forward-finished seqs so `llm.generate()` returns
        an output for them instead of blocking forever.
        """
        if not self._rejected:
            return []
        out = self._rejected
        self._rejected = []
        return out

    def schedule(self) -> tuple[ScheduledBatch, dict[int, Sequence]] | None:
        """Run a scheduling pass and close the throughput window.

        **Override `_schedule`, not this.** The window's 10s cadence is a
        whole-program invariant, and putting the tick here makes it depend on
        one call rather than on a `_record_throughput()` hand-placed at every
        early return inside `_schedule`. There are already several such
        returns; the next one added would otherwise stall the status line for
        as long as it fires, and nothing would fail — the log would just go
        quiet, which is indistinguishable from an idle engine.
        """
        # Prefixes other pools copied in since the last pass become hits now,
        # before any walk of this one.
        self.block_manager.poll_shared_fetches()
        try:
            result = self._schedule()
        finally:
            self.block_manager.reserved_decode_blocks = 0
        if self.pd_admission is not None and result is not None:
            batch, seqs = result
            if not batch.is_dummy_run:
                self.pd_admission.scheduled(seqs.values())
        # Here for the same reason as the tick: what this pass decided about
        # blocks reaches the pool's backend once, whichever return was taken.
        self.block_manager.kv.flush()
        self._record_throughput(num_prompt_tokens=_prompt_tokens_of(result))
        return result

    def _schedule(self) -> tuple[ScheduledBatch, dict[int, Sequence]] | None:
        """Select the next batch of sequences for a forward pass.

        Select prefill chunks first. Mixed scheduling fills the remaining batch
        with decodes; otherwise a prefill batch returns before decode selection.
        """
        self._schedule_tick += 1
        # Sources borrowed by the previous batch: its forward has been issued,
        # so they can go back on the free list.
        self.block_manager.complete_previous_state_batch()
        scheduled_seqs = {}
        num_seqs_prefill = 0
        num_batched_tokens = 0
        # Before anything sizes a chunk this tick: the local coalescer's
        # pending-work probe (`_partial_prefill_chunk`) runs ahead of the
        # balancing decision and must not see the previous step's cost limit.
        self._tick_cost_limit = math.inf
        self._tick_cost = 0.0
        skipped_waiting_requests: deque[Sequence] = deque()
        num_scheduled_tokens: list[int] = []
        scheduled_spec_decode_tokens: dict[int, np.ndarray] = {}

        limits = (
            self._prefill_limits()
            if self.enable_mixed_prefill_decode
            and (
                self._partial_prefill_count
                or next(self._waiting_prefills(), None) is not None
                or self.finished_recving_kv_req_ids
                or self.failed_recving_kv_req_ids
            )
            else self._unreserved_prefill_limits
        )
        if self.enable_mixed_prefill_decode:
            self.block_manager.reserved_decode_blocks = limits.reserved_decode_blocks
        self._prioritize_ready_remote_kv_requests()
        self._park_ready_offload_partial_prefills()
        # Reclaim aborted heads even when decode protection vetoes Phase 2.
        while self.waiting and self.waiting[0].status == SequenceStatus.ABORTED:
            self._finish_rejected_waiting(self.waiting.popleft())
        if self.enable_mixed_prefill_decode:
            limits = self._promote_mixed_remote_decodes(limits)
            self.block_manager.reserved_decode_blocks = limits.reserved_decode_blocks
            # Offload resolution may also change page availability. Finalize
            # after every completion, before early loads, probes or chunks.
            limits = limits._replace(
                tokens=self._budget_for_decodes(
                    limits.num_decodes, limits.reserved_decode_blocks
                )
            )
        if self.enable_dynamic_chunking:
            self._record_prefill_supply()
        # Start tier loads for waiting requests whose lookup answered, on this
        # tick whatever the delayer decides. Before the delayer so a request
        # whose load is in flight is not counted as prefillable work (and so a
        # FIRE is not spent on nothing). Local to this rank: no collective, and
        # nothing is scheduled for prefill here. Skipped, with the lookup
        # prefetch before it, when this tick's pass already ran ahead of
        # `schedule()` (`EarlyLoadState.take_tick_pass`), so the per-tick bounds
        # stay per step.
        if self._early_load.take_tick_pass():
            self._prefetch_waiting_lookups()
            self._early_load_tier_prefixes()

        # should_allow_prefill() runs a cross-DP all_reduce and MUST be called
        # every tick on every rank for lockstep — hence before the early-return.
        if self.prefill_delayer is not None:
            # pending = fresh waiting new-tokens + resumable partials' remaining,
            # capped at this tick's prefill budget: the accumulation signal.
            running_decode_batch = len(self.running) - self._partial_prefill_count
            if self.is_deferred_out:
                # A held request (`_inflight_token_block`) is never decoded.
                running_decode_batch -= len(self._inflight_token_block)
            running_decode_batch = max(0, running_decode_batch)
            protects_decode = self.prefill_delayer.protects_decode(running_decode_batch)
            found = None
            queued_prefill_tokens = None
            if protects_decode or (
                self._local_prefill_coalescing and not running_decode_batch
            ):
                # Existence is sufficient during the hard protection window:
                # fit probes cannot change its decision. Coalescer hold bounds
                # start afterwards. With no decode, admission proceeds directly.
                prefillable = (
                    self._partial_prefill_count > 0
                    or next(self._waiting_prefills(), None) is not None
                )
                pending_tokens = 0
            elif self._local_prefill_coalescing:
                found = self._local_prefill_pending_work(limits)
                prefillable, pending_tokens, _, _ = found
            else:
                prefillable = limits.tokens > 0 and self._can_admit_head_prefill()
                # Retiring decodes free capacity without adding queued work.
                # Only the fill target uses the budget left after reservation.
                queued_prefill_tokens = min(
                    self._waiting_new_token_count()
                    + self._partial_prefill_remaining_tokens(),
                    self.max_num_batched_tokens,
                )
                pending_tokens = min(queued_prefill_tokens, limits.tokens)
            # DP prefill cost balancing: this rank's chunk cost rides the same
            # all_reduce, estimated only when this rank has prefill work. Not
            # skipped inside the decode-protection window: whether the delayer
            # holds there depends on every rank's decode load, known only after
            # the reduce (with no decode anywhere it fires through that window).
            prefill_cost = (
                self._estimate_prefill_chunk_cost(limits)
                if self.cost_balance and prefillable
                else 0.0
            )
            admittable_waiting = (
                sum(not self._held_back(seq) for seq in self.waiting)
                if self.admission_closed
                else len(self.waiting)
            )
            waiting_requests = admittable_waiting + self._partial_prefill_count
            free_slots = max(0, self.max_num_seqs - len(self.running))
            decision = self.prefill_delayer.should_allow_prefill(
                prefillable=prefillable,
                pending_tokens=pending_tokens,
                queued_prefill_tokens=queued_prefill_tokens,
                # decode-only: self.running also holds mid-chunked-prefill seqs,
                # which are NOT decode load — counting them would defeat the
                # coalescer's "no decode → fire" fast path.
                running_decode_batch=running_decode_batch,
                kv_usage=0.0 if protects_decode else self._kv_usage(),
                has_partial=self._partial_prefill_count > 0,
                oldest_waiting_age_ms=(
                    self._oldest_waiting_prefill_age_ms()
                    if not protects_decode
                    and self.prefill_delayer.max_queue_ms is not None
                    else 0.0
                ),
                prefill_cost=prefill_cost,
                waiting_requests=waiting_requests,
                arrived_requests=self._arrived_requests,
                # read only by a rank with no prefill and nothing waiting
                next_completion_steps=(
                    self._next_decode_completion_steps()
                    if not prefillable and not waiting_requests
                    else None
                ),
                # prefill_admit_policy adaptive: what a FIRE could add to the
                # decode batch -- partials plus waiting heads up to free slots
                admittable_requests=self._partial_prefill_count
                + min(admittable_waiting, free_slots),
                # the partials in waiting_requests: the backlog flag counts
                # only the fresh requests beyond them
                partial_requests=self._partial_prefill_count,
                # read by the delayer's initial ramp only
                free_slots=free_slots,
                probe=functools.partial(self._prefill_probe, limits, found),
                read_kv_usage=self._kv_usage,
                prefill_budget=limits.tokens,
            )
        else:
            decision = PrefillDecision(allow=True, prefillable_ranks=0)
            prefill_cost = 0.0
        self._arrived_requests = 0
        delayer_allows = decision.allow

        yield_decode = self._should_yield_decode_to_group_prefill(decision)

        if self.cost_balance and delayer_allows and self.prefill_delayer is not None:
            self._balance_prefill_step(prefill_cost)

        # Rejections may still need an empty batch to dispatch connector cleanup.
        if not self.running and not self.waiting and not self._rejected:
            return None

        # Prefill and its probes share the tick's token and KV reservation.
        # The 1/8 prefill floor can truncate decode; FCFS tails wait until
        # preceding requests finish or the prefill demand falls.
        prefill_budget = limits.tokens

        # ---- Phase 1: resume partial prefills from running ----
        # Gated by `delayer_allows` so cross-DP alignment still holds when one
        # rank is mid-chunked-prefill: a delayer veto skips both Phase 1 and
        # Phase 2 in lockstep. Inside that, skip the running-queue scan entirely
        # when no seq is mid-prefill — the common steady-state decode case —
        # using the counter maintained by postprocess / preempt / finished-removal.
        if delayer_allows and prefill_budget > 0 and self._partial_prefill_count > 0:
            for seq in self.running:
                if num_seqs_prefill >= self.max_num_seqs:
                    break
                if not seq.is_partial_prefill:
                    continue
                if seq.id in self._checkpoint_holds:
                    continue
                resume = seq.num_cached_tokens
                start = self.block_manager.replay_start(seq, resume, hit=False)
                chunk = self._partial_prefill_chunk(
                    seq,
                    start,
                    resume,
                    num_batched_tokens,
                    cap_from=max(resume, seq.replay_until),
                    budget=prefill_budget,
                )
                if chunk:
                    self._resume_prefill(seq, start, hit=False)
                    chunk = self._finalize_prefill_chunk(seq, start, chunk)
                if chunk <= 0:
                    break
                self._tick_cost += self._chunk_cost(seq.num_cached_tokens, chunk)
                num_batched_tokens += chunk
                num_seqs_prefill += 1
                seq.type = SequenceType.PREFILL
                scheduled_seqs[seq.id] = seq
                num_scheduled_tokens.append(chunk)

        # ---- Phase 2: new requests from waiting ----
        prefix_waiters: deque[Sequence] = deque()
        prefix_bypass_left = self._prefix_bypass_limit()
        # Early-loading requests held in `prefix_waiters` (they keep their place
        # but bound nothing: they are not waiting on a lookup).
        early_waiting = 0
        while (
            delayer_allows
            and (self.delay_factor <= 0 or self._passed_delay(time.time()))
            and self.waiting
            and num_seqs_prefill < self.max_num_seqs
            and num_batched_tokens < prefill_budget
            and self._tick_cost < self._tick_cost_limit
        ):
            if len(prefix_waiters) > early_waiting:
                # A lookup waiter is parked, so each further head spends the
                # bypass budget -- except an early load in flight, which is
                # walked past for free, as `_can_admit_head_prefill` does.
                head = self.waiting[0]
                if not (
                    head.id in self._early_load.entries and self._still_loading(head)
                ):
                    if prefix_bypass_left == 0:
                        break
                    prefix_bypass_left -= 1
            seq = self.waiting.popleft()

            # Client disconnected before this seq ever ran: it holds no KV yet
            # and needs no forward pass, so finish it outright and route via
            # `_rejected` (emits a finished RequestOutput through the same
            # output_queue). Must intercept here BEFORE the waiting->running
            # promotion below, which would overwrite ABORTED with RUNNING and
            # lose the abort intent.
            #
            # It does not follow that it holds nothing: a sequence parked for
            # a transfer was allocated before it parked, and holds a full block
            # table plus, for a hybrid, a state group. Leaking the group wedges
            # every hybrid request once enough disconnects accumulate, since
            # `can_allocate` refuses one outright with the pool empty.
            # `deallocate` is a no-op for a seq that really held nothing.
            if seq.status == SequenceStatus.ABORTED:
                self._finish_rejected_waiting(seq)
                continue

            if self._held_back(seq):
                prefix_waiters.append(seq)  # keeps its place, bounds nothing
                early_waiting += 1
                continue

            # Drop seqs the static-capacity check at submit-time flagged as
            # permanently unschedulable (oversized prompt, exhausted pool,
            # etc.). They've already been warned; mark FINISHED + record the
            # rejection reason and route them to `_rejected` so EngineCore
            # surfaces them through the same output_queue as forward-finished
            # seqs. Without this they'd reach the attention backend (where an
            # oversized prompt crashes with a broadcast error) AND
            # `llm.generate()` would block forever waiting for an output.
            # Re-check here (not just at submit) since pool state may change.
            unschedulable = self._unschedulable_reason(seq)
            if unschedulable is not None:
                # Use the abort teardown for any blocks and pending transfers
                # it holds. A P/D producer hands nothing off
                # (`produced_no_handoff`), even for a preempted request whose
                # prefill had completed.
                self._finish_rejected_waiting(
                    seq, reason=f"unschedulable: {unschedulable}"
                )
                continue

            if len(self.running) >= self.max_num_seqs:
                self.waiting.appendleft(seq)
                break

            if seq.id in self._early_load.entries and self._still_loading(seq):
                # Its early load is in flight: nothing to prefill yet. Keep its
                # place in line (the tail would let later arrivals pass it once
                # it lands) and let the requests behind it go first.
                prefix_waiters.append(seq)
                early_waiting += 1
                continue

            # Its prefix is still being copied in from another rank's pool:
            # admitting it now would recompute what is about to land.
            if self.block_manager.shared_prefix_pending(seq):
                prefix_waiters.append(seq)
                continue

            admission_ready = getattr(self.kv_connector, "admission_ready", None)
            if callable(admission_ready) and not admission_ready(seq):
                # D may reserve a later request first. Unready P requests own no
                # source blocks and must not block those that already have D space.
                skipped_waiting_requests.append(seq)
                continue

            remote_ready_for_decode = self._resolve_waiting_remote_kv(
                seq, skipped_waiting_requests
            )
            if remote_ready_for_decode is None:
                continue

            offload_resume = self._is_offload_prefill_resume(seq)
            # Side-effect free: the lookup is detached only after `allocate`
            # below, so a request held back by the budget or the pool keeps
            # its prefetched lookup for the next pass. The HBM probe it needs
            # is kept and reused by the admission probe below.
            hbm_probe, probed_tier_kv, lookup_detachable = (
                (None, (0, 0), False)
                if remote_ready_for_decode or offload_resume
                else self._admission_probe(seq)
            )
            if (
                not remote_ready_for_decode
                and not offload_resume
                and not lookup_detachable
                and self.kv_connector is not None
                and self.kv_connector.lookup_pending(seq)
            ):
                prefix_waiters.append(seq)
                continue
            needs_remote_load = self._query_connector_prefill_match(
                seq,
                skip=remote_ready_for_decode or offload_resume or lookup_detachable,
            )

            if remote_ready_for_decode:
                self._schedule_first_decode_after_remote_kv(seq)
                continue

            # Without a load, every way on from here prefills locally: no
            # connector, a failed receive, a requeue after its receive was
            # queued, a preempted decode, an offload tier's resume on an
            # instance with no P/D connector.
            if (
                seq.kv_transfer_params is not None
                and not needs_remote_load
                and self._refuse_prefill_without_media(seq)
            ):
                continue

            if offload_resume:
                # Blocks already held from the pre-park allocate; only re-check
                # the batch budget. No re-match / re-allocate / re-park.
                #
                # `num_tokens`, like Phase 1 above and the non-offload branch
                # below. A seq re-admitted after `preempt` owes KV for the
                # tokens it had already generated, and the offload load can
                # come back covering some of them -- `_mark_offload_load_ready`
                # sets `num_cached_tokens` to whatever the tier returned, which
                # is not bounded by the prompt. Sized against
                # `num_prompt_tokens` that is a non-positive width:
                # `_prefill_chunk_for_budget` answers None, the seq goes back
                # to the head of `waiting`, and the loop breaks -- every tick,
                # forever, starving everything queued behind it. With chunked
                # prefill off it is `_assert_positive_prefill_chunk` that fires
                # instead, in the engine loop.
                tier_hit = seq.num_cached_tokens
                if seq.num_tokens <= tier_hit:
                    # The tier can cover the request whole: its lookup runs
                    # over the entire prompt and is not bounded below it, where
                    # `can_allocate`'s HBM match stops one hash block short so
                    # that a prefill always has something to forward. A wholly
                    # resident request reaches here with nothing to size, which
                    # is the same non-positive width by another route.
                    #
                    # Hand back the trailing block, the one the HBM match would
                    # never have offered. Its KV is present, so recomputing it
                    # costs one block of forward, and the forward has to happen
                    # regardless: the first decode samples from the logits this
                    # prefill produces, and there is nowhere else to get them.
                    seq.num_cached_tokens = self._offload_prefill_start(seq)
                # A replayed hit resumes as one: its state slot is fresh, so
                # the forward replays below where the load left
                # `num_cached_tokens` -- the KV-only reach, or the HBM hit if
                # the load did not run (`Sequence.replay_kv_load`).
                replayed = self.block_manager.tier_resume_replays(seq)
                start = self.block_manager.replay_start(
                    seq, seq.num_cached_tokens, hit=replayed
                )
                num_new_tokens = seq.num_tokens - start
                # Within the decode-first reservation, like the admission below.
                budget_remaining = self._prefill_room(
                    num_batched_tokens, start, prefill_budget
                )
                chunk = self._prefill_chunk_for_budget(
                    num_new_tokens,
                    budget_remaining,
                    num_batched_tokens,
                    history_len=start,
                    # Admitted (and sized as FIRST) before it parked for the load.
                    kind=(
                        ChunkKind.WHOLE
                        if self._requires_atomic_prefill(seq)
                        else ChunkKind.NEXT
                    ),
                )
                if chunk is None or self._waits_below_resume(
                    seq, start, chunk, seq.num_cached_tokens
                ):
                    self.waiting.appendleft(seq)
                    break
                self._resume_prefill(seq, start, hit=replayed)
                chunk = self._finalize_prefill_chunk(seq, start, chunk)
                self._assert_positive_prefill_chunk(
                    chunk, num_new_tokens, budget_remaining
                )
                # This branch `continue`s past both assignments below, so the
                # refresh happens here too: `_mark_offload_load_ready` raised
                # `num_cached_tokens` to the post-load hit, and the stale field
                # is what reaches the API as `cached_tokens` -- the tier would
                # look like it returned nothing. Unconditional, because a seq
                # re-admitted after `preempt()` keeps the field.
                #
                # The tier's own figure, not the possibly-rolled-back one: what
                # it returned is what the API should report, and giving the
                # trailing block back to the forward is this scheduler's
                # decision rather than a smaller hit. A replay recomputes the
                # rows below the tier's figure: they are not a hit.
                seq.prefix_cache_hit_tokens = (
                    seq.num_cached_tokens if replayed else tier_hit
                )
                num_seqs_prefill, num_batched_tokens = self._schedule_prefill_seq(
                    seq,
                    chunk,
                    scheduled_seqs,
                    num_scheduled_tokens,
                    num_seqs_prefill,
                    num_batched_tokens,
                )
                self._uncount_inflight_load(seq)
                continue

            if (
                needs_remote_load
                and len(self.running) + self._num_parked_remote_kv >= self.max_num_seqs
            ):
                self.waiting.appendleft(seq)
                break

            # Probe cache hits FIRST so budget check sees the real
            # (post-prefix-cache) remaining token count. V4 SWA correctness is
            # enforced inside can_allocate (_swa_bounded_hit bounds the hit to
            # where the trailing-window SWA is present); no post-hoc warmup trim.
            hbm_probe = self._reprobe_after_tier_answer(seq, hbm_probe, probed_tier_kv)
            num_cached_blocks = hbm_probe.num_cached_blocks
            if num_cached_blocks < 0:
                self.waiting.appendleft(seq)
                break
            if (
                needs_remote_load
                and num_cached_blocks > 0
                and self._lower_hbm_hit_for_tier(seq, hbm_probe)
            ):
                num_cached_blocks = hbm_probe.num_cached_blocks
            if needs_remote_load and num_cached_blocks > 0:
                # Before the budget and `pd_admission`: a receive that rewrites
                # part of the hit takes private pages for it.
                if not self._lower_hbm_hit_for_receive(seq, hbm_probe):
                    self.waiting.appendleft(seq)
                    break
                num_cached_blocks = hbm_probe.num_cached_blocks
            if (
                seq.replay_kv_load
                and not needs_remote_load
                and len(self.running) + self._num_parked_remote_kv >= self.max_num_seqs
            ):
                # A replay that loads its KV first parks for that load like any
                # remote load (`needs_remote_load` knew only the state-carrying
                # hit), so it needs a parked slot too.
                self.waiting.appendleft(seq)
                break

            # Use num_tokens (not num_prompt_tokens) so preempted seqs re-forward
            # their decoded tokens — preempt() frees their KV blocks but keeps
            # the token_ids, so num_tokens > num_prompt_tokens and those tokens
            # still need KV recomputed.
            # From where the forward will really start: a replayed hit starts
            # below itself (`BlockManager.replay_start`), and its budget counts
            # the rows it recomputes.
            resume = num_cached_blocks * self.block_manager.hash_block_size
            start = self.block_manager.replay_start(seq, resume, hit=True)
            num_new_tokens = self._new_prefill_tokens(seq, start, resume)
            if (
                self._local_prefill_coalescing
                and (not needs_remote_load or self._connector_flag("is_offload"))
                and self._wait_for_inflight_prefix(
                    seq,
                    max(
                        num_cached_blocks * self.block_manager.hash_block_size,
                        seq.offload_joint.kv_prefix_tokens,
                    ),
                )
            ):
                prefix_waiters.append(seq)
                continue
            atomic_prefill = self._requires_atomic_prefill(seq)
            # The decode reserve leaves a 1/8 prefill floor when pages fit;
            # insufficient decode page capacity instead sets the budget to zero.
            budget_remaining = self._prefill_room(
                num_batched_tokens, start, prefill_budget
            )
            # `start` comes from the hit `can_allocate` offered, before
            # `allocate` may disown the boundary. The worker fits
            # `batch.num_cached_tokens`, which `_resume_prefill` sets from the
            # hit kept after that. Sizing has to happen before allocate, so a
            # cache-hit's first chunk is solved against an upper bound on the
            # prefix it will actually run.
            chunk = self._prefill_chunk_for_budget(
                num_new_tokens,
                budget_remaining,
                num_batched_tokens,
                history_len=start,
                kind=ChunkKind.WHOLE if atomic_prefill else ChunkKind.FIRST,
            )
            if (
                chunk is None
                or (atomic_prefill and chunk < num_new_tokens)
                or self._waits_below_resume(seq, start, chunk, resume)
            ):
                self.waiting.appendleft(seq)
                break
            # Before the allocation commits the probe's joint boundary: a
            # request deferred here must leave nothing committed.
            pd_plan = None
            if self.pd_admission is not None and needs_remote_load:
                admitted, pd_plan = self.pd_admission.check(
                    seq, hbm_probe, running=self.running
                )
                if not admitted:
                    self.waiting.appendleft(seq)
                    break

            allocated = self._allocate_admitted_prefill(
                seq, hbm_probe, num_cached_blocks
            )
            if allocated is None:
                # Held a pass for the state offload's verdict on the image it
                # would load; a gone image is forgotten and the retry plans
                # without it. Base scheduler only: DecodeScheduler's
                # `allocate_waiting` never passes `defer_unverified`, so it
                # never holds.
                prefix_waiters.append(seq)
                continue
            if not allocated:
                # A state-less joint boundary could not be privatised without
                # risking a shared decoding sequence's blocks (finding #2).
                # Return the seq to waiting for a clean recompute once the pool
                # has room, and stop admitting this pass.
                self.waiting.appendleft(seq)
                break

            # Detached before the alloc notification, which reads the save
            # floor `detach_lookup` sets.
            if lookup_detachable and not self.kv_connector.detach_lookup(
                seq, int(seq.num_cached_tokens)
            ):
                # `allocate` kept less HBM prefix than the probe offered (e.g.
                # it disowned a boundary whose state checkpoint was lost), so
                # a tier load may now be worth it. Undo the admission and let
                # the next pass take the ordinary path, whose lookup and
                # remote-load capacity check run before `allocate`.
                self._decline_lookup_detach(seq)
                self.block_manager.deallocate(seq)
                self.waiting.appendleft(seq)
                break

            self._finish_prefill_admission(seq, pd_plan)
            # From here the connector has been told of the allocation: every
            # take-back below goes through `_take_back_admission`.

            # A replay that loads its KV first parks for that load whatever the
            # lookup answered: the answer was the state-carrying hit, which a
            # KV-only reach can exceed. Running the forward instead would start
            # under the replay's floors before the KV below them arrived.
            needs_remote_load = self._confirm_remote_load_after_alloc(
                seq, needs_remote_load or seq.replay_kv_load
            )

            if needs_remote_load:
                if not self._drop_state_leg_of_kv_load(seq):
                    # Disown could not be backed; requeue for a
                    # clean recompute instead of parking a load into shared
                    # blocks.
                    self._take_back_admission(seq)
                    self.waiting.appendleft(seq)
                    break
                self._park_for_remote_load(seq, skipped_waiting_requests)
                self._inflight_prefix_wait.pop(seq.id, None)
                continue
            # A load an offload tier declines after `allocate` prefills
            # locally too.
            if seq.kv_transfer_params is not None and (
                self._refuse_prefill_without_media(seq)
            ):
                continue

            if seq.offload_joint.boundary_tokens:
                # The KV leg was refused after the state leg was aimed at the
                # joint boundary. An unaligned joint resumes at the HBM hit
                # when that hit is still recoverable; otherwise disown to 0.
                # `_decide_load_after_alloc` logs why the leg was refused.
                if self.block_manager.retreat_joint_to_hbm(seq):
                    logger.debug(
                        "[JOINT-RETREAT] seq %s: KV leg refused; resuming at %d",
                        seq.id,
                        seq.num_cached_tokens,
                    )
                else:
                    logger.debug(
                        "[JOINT-DISOWN] seq %s: KV leg refused at boundary %d; "
                        "recomputing from %d",
                        seq.id,
                        seq.offload_joint.boundary_tokens,
                        seq.num_cached_tokens,
                    )
                    # Privatise the claimed prefix (finding #2) so
                    # recompute-from-0 cannot tear a shared decode.
                    # cancel_state_load does it when a CPU state load was
                    # pending; otherwise disown directly.
                    if seq.offload_joint.load_hash != -1:
                        disowned = self.block_manager.cancel_state_load(seq)
                    else:
                        disowned = self.block_manager.disown_claimed_prefix(seq)
                    if not disowned:
                        self._take_back_admission(seq)
                        self.waiting.appendleft(seq)
                        break
                    seq.num_cached_tokens = 0
                    # Partial reset by design: the KV/claim spans are left
                    # as-is, matching the pre-record code -- not a full
                    # `reset_joint`.
                    seq.offload_joint.drop_boundary()
                    seq.offload_joint.hbm_hit_tokens = 0

            if seq.offload_joint.load_hash != -1:
                # The kept state boundary is in LMCache, not HBM. It parks
                # exactly as a KV load does -- same queue, same backpressure,
                # same wake-up -- because to the scheduler both are one event:
                # a transfer into blocks this request already holds.
                self._park_for_remote_load(seq, skipped_waiting_requests)
                self._inflight_prefix_wait.pop(seq.id, None)
                continue

            # Refresh, not a duplicate of the set above: that one is guarded
            # on the field being empty, so a seq re-admitted after `preempt()`
            # would keep its previous admission's hit. Unconditional here, where
            # the request is certain to prefill locally. The only path reaching
            # this with an inherited PD hit is a *failed* remote recv, and there
            # the local hit is the truthful number.
            seq.prefix_cache_hit_tokens = seq.num_cached_tokens
            self._resume_prefill(
                seq,
                self.block_manager.replay_start(seq, seq.num_cached_tokens, hit=True),
                hit=True,
            )
            if seq.replays_hit:
                # A DeepSeek-V4 bounded replay recomputes the rows below its
                # hit: they are not served from the cache.
                seq.prefix_cache_hit_tokens = seq.num_cached_tokens

            chunk = self._adjust_prefill_chunk_after_alloc(seq, chunk)
            chunk = self._finalize_prefill_chunk(seq, seq.num_cached_tokens, chunk)

            # Re-assert the atomic-prefill invariant against the *final* chunk.
            # The guard above ran on the pre-allocation size, but the two
            # adjusters just above can both shorten the chunk after the fact --
            # `_adjust_prefill_chunk_after_alloc` defers part of a prefill for an
            # offload load, and `_finalize_prefill_chunk` lands the chunk on a
            # state-checkpoint rung. Either can leave a multimodal prompt split
            # even though it passed the pre-alloc check, which would scatter the
            # vision embeddings against the wrong positions (or, on a later
            # chunk once `multimodal_data` is cleared, embed raw `<|media_pad|>`
            # into the KV cache). Take it whole or not at all: undo this
            # admission and wait for a step that can, exactly as the joint-disown
            # path above requeues. `num_cached_tokens` is post-allocation, so
            # this stays correct even if the prefix was disowned.
            if (
                atomic_prefill and chunk < seq.num_tokens - seq.num_cached_tokens
            ) or self._waits_below_resume(
                seq, seq.num_cached_tokens, chunk, seq.replay_until
            ):
                # A replayed hit that cannot pass its hit this step waits too.
                self._take_back_admission(seq)
                self.waiting.appendleft(seq)
                break

            self._assert_positive_prefill_chunk(chunk, num_new_tokens, budget_remaining)
            num_seqs_prefill, num_batched_tokens = self._schedule_prefill_seq(
                seq,
                chunk,
                scheduled_seqs,
                num_scheduled_tokens,
                num_seqs_prefill,
                num_batched_tokens,
            )
            # Commit only once the request is on the batch, so a requeue above
            # leaves the next sizing drawing the same arm.
            self._commit_calibration_arm()
            self._inflight_prefix_wait.pop(seq.id, None)

        # Admission is complete; decode spends the pages protected above.
        self.block_manager.reserved_decode_blocks = 0
        if skipped_waiting_requests:
            logger.debug(
                "Re-adding %d skipped requests back to waiting queue.",
                len(skipped_waiting_requests),
            )
            self.waiting.extend(skipped_waiting_requests)
        if prefix_waiters:
            # Keep deferred requests in arrival order while bounded lookahead
            # admits independent work without extending their deadlines.
            self.waiting.extendleft(reversed(prefix_waiters))

        if self._num_parked_remote_kv > 0 and self._schedule_tick % 1000 == 0:
            logger.info(
                "PD backpressure: parked=%d, waiting=%d, running=%d, "
                "resident=%d/%d, kv_usage=%.2f",
                self._num_parked_remote_kv,
                len(self.waiting),
                len(self.running),
                len(self.running) + self._num_parked_remote_kv,
                self.max_num_seqs,
                self._kv_usage(),
            )

        if self._schedule_tick % 100 == 0:
            fates = self.block_manager.state_checkpoint_fates()
            if any(fates.values()):
                logger.info(
                    "state checkpoints: %s",
                    " ".join(f"{k}={v}" for k, v in sorted(fates.items())),
                )
            # Its own line rather than a key in the one above: those are what
            # became of a checkpoint, this is whether a prefix in LMCache could
            # be paired with one at all. Silent unless the joint load is on,
            # since both counters stay 0 without it.
            chosen = self.block_manager.joint_boundaries
            skips = self.block_manager.joint_skips
            if chosen or skips:
                # The hbm/tier split is the actionable half: both are reuse,
                # but only `tier` costs an image-sized H2D and a park. Under
                # #2045 a ratio dominated by `tier` says the PAGED pool is too
                # small for this concurrency -- checkpoints are being squeezed
                # out by the KV write stream they now share a pool with -- and
                # that is a diagnosis the fork-era split could not make.
                logger.info(
                    "joint kv: boundaries=%d (state_hbm=%d state_tier=%d "
                    "state_rebuilt=%d) | %s",
                    chosen,
                    self.block_manager.state_hbm_boundaries,
                    self.block_manager.state_tier_boundaries,
                    self.block_manager.state_rebuilt_boundaries,
                    " ".join(f"{k}={v}" for k, v in sorted(skips.items())),
                )

        # Admission has finished, so scratch cannot take a request's slot.
        # Settle anchor cuts before totals, connector metadata and final flags.
        if self.block_manager.plans_midstep:
            for i, seq in enumerate(scheduled_seqs.values()):
                start = seq.num_cached_tokens
                end = start + int(num_scheduled_tokens[i])
                planned_end = self.block_manager.plan_midstep(
                    seq,
                    start,
                    end,
                    cut_floor=(
                        end
                        if self._requires_atomic_prefill(seq)
                        else _cut_floor(seq, start, start)
                    ),
                )
                num_scheduled_tokens[i] = planned_end - start
                if (
                    self.advance_on_schedule
                    and seq.midstep_anchor_pos == planned_end
                    and not seq.midstep_reservations
                ):
                    self.block_manager.checkpoint_when_scheduled(seq, planned_end)

        total_tokens_num_prefill = sum(num_scheduled_tokens)
        if self._tick_cost_limit < math.inf:
            self._log_prefill_balance(total_tokens_num_prefill)

        if num_seqs_prefill > 0 and not self.enable_mixed_prefill_decode:
            return self._build_prefill_batch(
                scheduled_seqs,
                num_scheduled_tokens,
                num_seqs_prefill,
                total_tokens_num_prefill,
            )

        if yield_decode:
            return None

        # P/D demand was included before selecting these prefills, and admission
        # preserved its append pages. Prefill rows must not also decode. Unselected
        # owners in running AND waiting remain available to pressure preemption.
        mixed_order = ()
        if self.enable_mixed_prefill_decode and (
            num_seqs_prefill or self._partial_prefill_count
        ):
            # A zero-budget tick skips prefill execution, not its queue position.
            mixed_order = tuple(self.running)
            if num_seqs_prefill:
                self.running = deque(
                    seq for seq in self.running if seq.id not in scheduled_seqs
                )
        max_decode_seqs = self.max_num_seqs - num_seqs_prefill

        # --- Decode scheduling ---
        num_seqs_decode = 0
        num_decode_tokens = total_tokens_num_prefill
        # anchor + drafts if verifying locally, anchor alone otherwise.
        spec_width = self.mtp_k
        tokens_per_decode_seq = spec_width + 1
        num_new_tokens = spec_width + 1
        remote_kv_blocks: set[int] = set()
        remote_kv_seq_blocks: dict[int, list[int]] = {}
        skipped_partial_prefills: list[Sequence] = []
        # Seqs whose sampled tokens are still in flight (PP, or a deferred
        # budget hold; `_inflight_token_block`) cannot be decoded yet. Re-queue
        # them at the tail (like partial prefills) so they are reconsidered
        # once their tokens land.
        skipped_inflight: list[Sequence] = []
        _inflight_block = self._inflight_token_block
        while self.running and num_seqs_decode < max_decode_seqs:
            if num_decode_tokens + tokens_per_decode_seq > self.max_num_batched_tokens:
                break
            seq = self.running.popleft()
            if seq.is_partial_prefill:
                skipped_partial_prefills.append(seq)
                continue
            if _inflight_block and seq.id in _inflight_block:
                skipped_inflight.append(seq)
                continue
            blocked_by_pinned_save = False
            preempted_current = False
            while not self.block_manager._has_page_units(
                self.block_manager.append_blocks_needed(
                    seq, num_new_tokens, self.draft_lookahead
                )
            ):
                if self._preempt_one_running(seq):
                    continue
                if self.preempt(seq):
                    preempted_current = True
                    break
                self.running.appendleft(seq)
                blocked_by_pinned_save = True
                break
            if blocked_by_pinned_save:
                break
            if not preempted_current:
                if self.use_spec and seq.spec_token_ids.size > 0:
                    scheduled_spec_decode_tokens[seq.id] = seq.spec_token_ids
                num_seqs_decode += 1
                num_decode_tokens += num_new_tokens
                # For PD first-decode: if T0 was injected, may_append is
                # needed for the new position N. Without T0 injection,
                # blocks were already allocated during prefill.
                is_first = getattr(seq, "is_first_decode", False)
                if is_first and seq.block_table:
                    remote_kv_blocks.update(seq.block_table)
                    remote_kv_seq_blocks[seq.id] = list(seq.block_table)
                has_injected_t0 = (
                    is_first
                    and (seq.kv_transfer_params or {}).get("first_token_id") is not None
                )
                # The draft lookahead either way: the transfer filled the
                # prompt's blocks, not the positions past it the draft writes.
                self.block_manager.may_append(
                    seq,
                    num_new_tokens if not is_first or has_injected_t0 else 0,
                    lookahead=self.draft_lookahead,
                )
                if is_first:
                    logger.debug(
                        "[PD-FIRST-DECODE] seq %s: num_tokens=%d, "
                        "blocks=%d, injected_t0=%s, "
                        "last_block_num=%d, context_will_be=%d",
                        seq.id,
                        seq.num_tokens,
                        len(seq.block_table),
                        has_injected_t0,
                        seq.last_block_num_tokens,
                        seq.num_tokens,
                    )
                scheduled_seqs[seq.id] = seq
                seq.type = SequenceType.DECODE
                num_scheduled_tokens.append(num_new_tokens)
                seq.is_first_decode = False

        total_tokens_num_decode = sum(num_scheduled_tokens)

        if scheduled_seqs:
            self.running.extendleft(reversed(scheduled_seqs.values()))
        if skipped_partial_prefills:
            # The default path retains its tail requeue. Mixed scheduling
            # restores survivor order even when no prefill could run this tick.
            self.running.extend(skipped_partial_prefills)
        if skipped_inflight:
            self.running.extend(skipped_inflight)
        if self._producer_watch is not None and num_seqs_decode:
            # Once a step: a handoff request decoded on P must not happen.
            self._producer_watch.note_decodes(
                seq
                for seq in scheduled_seqs.values()
                if seq.type == SequenceType.DECODE
            )

        if mixed_order:
            retained = {seq.id for seq in self.running}
            original = {seq.id for seq in mixed_order}
            promoted = [seq for seq in self.running if seq.id not in original]
            self.running.clear()
            self.running.extend(seq for seq in mixed_order if seq.id in retained)
            self.running.extend(promoted)
        if num_seqs_prefill:
            return self._build_prefill_batch(
                scheduled_seqs,
                num_scheduled_tokens,
                num_seqs_prefill,
                total_tokens_num_prefill,
                num_seqs_decode,
                scheduled_spec_decode_tokens,
                remote_kv_blocks,
                remote_kv_seq_blocks,
            )

        connector_meta_output = None
        if self.kv_connector is not None:
            self._publish_state_loads()
            self._publish_state_stores()
            self._note_connector_scheduled_tokens(scheduled_seqs, num_scheduled_tokens)
            connector_meta_output = self.kv_connector.build_connector_meta()

        _log_sched_batch(self.config, "decode", scheduled_seqs, num_scheduled_tokens)
        self._check_draft_writes_allocated(scheduled_seqs.values())
        decode_batch = ScheduledBatch(
            seqs=scheduled_seqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_tokens_num=total_tokens_num_decode,
            total_tokens_num_decode=total_tokens_num_decode,
            total_seqs_num=num_seqs_prefill + num_seqs_decode,
            total_seqs_num_prefill=num_seqs_prefill,
            total_seqs_num_decode=num_seqs_decode,
            connector_meta_output=connector_meta_output,
            num_spec_step=self.mtp_k,
            is_deferred_out=self.is_deferred_out,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            remote_kv_block_ids=sorted(remote_kv_blocks) if remote_kv_blocks else [],
            remote_kv_seq_blocks=remote_kv_seq_blocks,
            # An empty batch cannot execute queued maintenance.
            # For spills that is not merely wasted work: a drained spill is
            # released only once its copy reaches a forward, so draining into a
            # batch that is never forwarded strands every slot it drained.
            state_maintenance_ops=(
                self.block_manager.take_state_maintenance_ops()
                if scheduled_seqs
                else None
            ),
        )
        self._consume_state_forks(scheduled_seqs)
        return (decode_batch, scheduled_seqs)

    def _build_prefill_batch(
        self,
        scheduled_seqs,
        num_scheduled_tokens,
        num_seqs_prefill,
        total_tokens_num_prefill,
        num_seqs_decode=0,
        scheduled_spec_decode_tokens=None,
        remote_kv_blocks=None,
        remote_kv_seq_blocks=None,
    ) -> tuple[ScheduledBatch, dict[int, Sequence]]:
        """Publish transfers, settle chunks and snapshot a prefill-bearing step.

        The default prefill path passes its already computed token total and
        uses the original row lists; only mixed steps need segment slices.
        """
        num_cached_tokens_list = [
            seq.num_cached_tokens for seq in scheduled_seqs.values()
        ]
        if num_seqs_decode:
            total_tokens_num_decode = sum(num_scheduled_tokens[num_seqs_prefill:])
            prefill_seqs = list(scheduled_seqs.values())[:num_seqs_prefill]
            prefill_tokens = num_scheduled_tokens[:num_seqs_prefill]
            prefill_cached = num_cached_tokens_list[:num_seqs_prefill]
            logger.info(
                f"Scheduled mixed batch: {num_seqs_prefill} prefill + "
                f"{num_seqs_decode} decode, "
                f"{total_tokens_num_prefill}+{total_tokens_num_decode} tokens"
            )
        else:
            total_tokens_num_decode = 0
            prefill_seqs = scheduled_seqs.values()
            prefill_tokens = num_scheduled_tokens
            prefill_cached = num_cached_tokens_list
            # done is the chunk cursor, not a growing prefix-cache hit count.
            logger.info(
                f"Scheduled prefill batch: {num_seqs_prefill} reqs, "
                f"{total_tokens_num_prefill} new tokens "
                f"(done: {num_cached_tokens_list}, new: {num_scheduled_tokens}), "
                f"req_ids: {tuple(scheduled_seqs.keys())}"
            )
        # "mixed" where this step also carries decode rows: the three
        # schedulers are told apart by `role`, but on the engine that can
        # produce both a prefill-only and a mixed step `kind` is what separates
        # them -- and calling a mixed batch "prefill" is how "rapidserve chunks
        # and baseline does not" survives a log comparison again.
        _log_sched_batch(
            self.config,
            "mixed" if num_seqs_decode else "prefill",
            scheduled_seqs,
            num_scheduled_tokens,
        )
        self.prev_prompt = True
        connector_meta_output = None
        if self.kv_connector is not None:
            self._publish_state_loads()
            self._publish_state_stores()
            self._note_connector_scheduled_tokens(scheduled_seqs, num_scheduled_tokens)
            connector_meta_output = self.kv_connector.build_connector_meta()

        # Admission already settled anchor cuts and checkpoint destinations
        # before totals and connector metadata. Freeze the final row markers.
        is_final_chunk, next_token_ids = self._settle_prefill_chunks(
            prefill_seqs, prefill_tokens, prefill_cached
        )
        if num_seqs_decode:
            # Row-aligned markers: a decode never completes a prompt chunk.
            is_final_chunk += [False] * num_seqs_decode
            if next_token_ids is not None:
                next_token_ids += [-1] * num_seqs_decode
        self._check_draft_writes_allocated(scheduled_seqs.values())
        batch = ScheduledBatch(
            seqs=scheduled_seqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_tokens_num=total_tokens_num_prefill + total_tokens_num_decode,
            total_tokens_num_prefill=total_tokens_num_prefill,
            total_tokens_num_decode=total_tokens_num_decode,
            total_seqs_num=num_seqs_prefill + num_seqs_decode,
            total_seqs_num_prefill=num_seqs_prefill,
            total_seqs_num_decode=num_seqs_decode,
            connector_meta_output=connector_meta_output,
            # A pure-prefill rank must not widen a DP peer's verify window.
            num_spec_step=self.mtp_k if num_seqs_decode else 0,
            is_deferred_out=self.is_deferred_out,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            num_cached_tokens=num_cached_tokens_list,
            is_final_chunk=is_final_chunk,
            next_token_ids=next_token_ids,
            remote_kv_block_ids=sorted(remote_kv_blocks) if remote_kv_blocks else [],
            remote_kv_seq_blocks=remote_kv_seq_blocks,
            state_maintenance_ops=self.block_manager.take_state_maintenance_ops(),
        )
        if (
            self._inflight_token_block
            and self.is_deferred_out
            and not batch.produces_output()
        ):
            # A held request's output is owed and this step samples nothing
            # of its own (pure middle chunks): it hands the owed ids back now
            # instead of after the next sampling step
            # (`ModelRunner._take_prev_output`). A sampling step hands them
            # back anyway.
            batch.flush_prev = True
        self._consume_state_forks(scheduled_seqs)
        if self.advance_on_schedule:
            # Advance only after the batch snapshots the old token cursors.
            self._advance_prefill_on_schedule(
                prefill_seqs, prefill_tokens, is_final_chunk
            )
        return batch, scheduled_seqs

    @staticmethod
    def _consume_state_forks(scheduled_seqs: dict[int, Sequence]) -> None:
        """Clear the fork flags the batch just snapshotted, and count its forward.

        A fork describes one forward: the batch carries `state_fork_src`, and
        every later batch for the same seq must read and write the same slot
        again. Cleared here rather than in the batch constructor so the snapshot
        stays free of side effects on Sequence.
        """
        for seq in scheduled_seqs.values():
            seq.state_fork_src = -1
            seq.num_forwards += 1

    @staticmethod
    def _consume_first_decode(scheduled_seqs: dict[int, Sequence]) -> None:
        """Clear the first-decode flags the batch just snapshotted, and count
        its forward.

        Same contract as `_consume_state_forks`: the flag describes one
        forward, and the batch constructor reads it off `Sequence`, so it can
        only be cleared once that read has happened.
        """
        for seq in scheduled_seqs.values():
            seq.is_first_decode = False
            seq.num_forwards += 1

    # -- Remote KV / offload admission helpers ------------------------------
    def _resolve_waiting_remote_kv(
        self, seq: Sequence, skipped_waiting_requests: deque[Sequence]
    ) -> bool | None:
        """Resolve a P/D consumer's ``WAITING_FOR_REMOTE_KVS`` request before
        admission.

        With an offload tier every receive is resolved once, at the top of the
        tick (`_prioritize_ready_remote_kv_requests`): one still waiting here is in
        flight and is requeued, never taken down the P/D first-decode path
        (which would skip its suffix prefill).

        Returns:
          - ``None`` when the request is still blocked and has been requeued.
          - ``True`` when the request should jump to first decode.
          - ``False`` when normal prefill admission should continue.
        """
        if seq.status != SequenceStatus.WAITING_FOR_REMOTE_KVS:
            return False
        if self._connector_flag("is_offload"):
            skipped_waiting_requests.append(seq)
            return None

        if self._consume_failed_remote_kv(seq):
            return False

        if not self._update_waiting_for_remote_kv(seq):
            skipped_waiting_requests.append(seq)
            return None

        seq.status = SequenceStatus.WAITING
        self._uncount_inflight_load(seq)
        # Its prompt was prefilled on the producer.
        seq.prefill_completed = True
        return True

    def _consume_failed_remote_kv(self, seq: Sequence) -> bool:
        if not self._pop_req_id(self.failed_recving_kv_req_ids, seq.id):
            return False

        seq.status = SequenceStatus.WAITING
        if not self._connector_flag("is_offload"):
            self._uncount_inflight_load(seq)
        if seq.offload_joint.load_hash != -1 or seq.offload_joint.boundary_tokens:
            # The state or the joint KV never arrived. An unaligned joint
            # resumes at the HBM hit when that hit is still recoverable.
            # Otherwise disown exactly as `BlockManager.allocate` does:
            # `num_cached_tokens > 0` would tell `has_initial_state` the
            # recurrence continues over a group nobody filled. Privatise the
            # claimed prefix (finding #2): the offload resume path reuses this
            # block_table, so recompute-from-0 would tear a shared decode.
            if self.block_manager.retreat_joint_to_hbm(seq):
                seq.offload_loaded = False
                seq.offload_loaded_tokens = seq.num_cached_tokens
                seq.offload_load_start_tokens = None
                if seq.offload_joint.load_hash != -1:
                    # The hit's own state is a tier load. Stay parked for it;
                    # this failure was the joint, not that load.
                    seq.offload_load_failed = False
                    seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
                    return False
                # The HBM hit's blocks are already in the table. Mark the
                # load failed so admission resumes that prefill instead of
                # calling allocate on a non-empty block table.
                seq.offload_load_failed = True
                return True
            disowned = self.block_manager.disown_claimed_prefix(seq)
            seq.num_cached_tokens = 0
            seq.offload_joint.load_hash = -1
            # Partial reset by design: the KV/claim spans are left as-is.
            seq.offload_joint.drop_boundary()
            seq.offload_joint.hbm_hit_tokens = 0
            if not disowned:
                # Cannot back private copies; drop the whole table so the
                # re-admission rebuilds a clean one via can_allocate/allocate
                # (empty block_table disqualifies the offload-resume shortcut).
                self.block_manager.deallocate(seq)
        seq.offload_loaded = False
        seq.offload_loaded_tokens = seq.num_cached_tokens
        seq.offload_load_start_tokens = None
        seq.offload_load_failed = True
        if self._connector_flag("is_offload") and not seq.block_table:
            # A failed disown dropped the whole table: no resume runs for it
            # (an offload request with blocks is counted until it does), so
            # its parked count is released here.
            self._uncount_inflight_load(seq)
        return True

    def _note_connector_scheduled_tokens(
        self,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
    ) -> None:
        """Tell the connector how many tokens this step's forward computes.

        lmcache_mp emits a chunk's save in the step that computes it. Mooncake
        publishes an early handoff only at the first positive prefill commit;
        MultiConnector forwards this callback to its participating connectors.
        """
        note = getattr(self.kv_connector, "note_scheduled_tokens", None)
        if callable(note):
            note(scheduled_seqs, num_scheduled_tokens)

    @staticmethod
    def _note_prefill_complete(seq: Sequence) -> None:
        """A prefill this scheduler ran completed (the tracing span and the DP
        router's `Sequence.prefill_completed`). A P/D consumer's prompt was
        prefilled elsewhere and is marked where its receive resolves."""
        seq.prefill_completed = True
        tracing.prefill_complete(seq)

    def _finish_rejected_waiting(self, seq: Sequence, reason: str = "aborted") -> None:
        """Finish a waiting request that is aborted, unschedulable or ended by
        the server (`abort_waiting`).

        A preempted request may already have run before this rejection.
        """
        self._early_load.note_gone(seq.id, aborted=True)
        if self.pd_admission is not None:
            self.pd_admission.cancel(seq)
        self._inflight_prefix_wait.pop(seq.id, None)
        self._lookup_detach_declined.discard(seq.id)
        has_inflight_load = bool(getattr(seq, "_counted_as_inflight_load", False))
        seq.status = SequenceStatus.FINISHED
        seq.leave_reason = reason
        seq.multimodal_data = None
        tracing.finish(seq, reason=reason)
        self._rejected.append(seq)
        if not has_inflight_load:
            # A lookup can pin CPU KV before HBM allocation succeeds.
            if self._connector_flag("is_offload"):
                self.kv_connector.cancel_pending_load(seq)
            self.deferred_free_blocks[seq.id] = seq
            self._cleanup_aborted_load(seq)
            return

        self.deferred_free_blocks[seq.id] = seq
        terminal_queued = self._pop_req_id(
            self.finished_recving_kv_req_ids, seq.id
        ) or self._pop_req_id(self.failed_recving_kv_req_ids, seq.id)
        terminal_consumed = bool(seq.offload_loaded or seq.offload_load_failed)
        if terminal_queued or terminal_consumed:
            self._cleanup_aborted_load(seq)
            return
        seq._awaiting_aborted_load_cleanup = True

    def _finish_rejected_waiting_cancelling(
        self, seq: Sequence, reason: str = "aborted"
    ) -> None:
        """`_finish_rejected_waiting` behind a connector that cancels undispatched loads.

        Parking counts a reservation before metadata reaches workers. A load
        still pending (a renewal not yet finished) is cancelled now and the
        request leaves as one with no load; a load workers own keeps its
        blocks until its exact terminal report.
        """
        if getattr(
            seq, "_counted_as_inflight_load", False
        ) and self.kv_connector.cancel_undispatched_load(seq):
            self._uncount_inflight_load(seq)
        type(self)._finish_rejected_waiting(self, seq, reason)

    def abort_request(self, req_id: int) -> bool:
        """Reclaim waiting cancellations on the event, independent of admission."""
        for seq in self.waiting:
            if seq.id == req_id:
                self.waiting.remove(seq)
                seq.status = SequenceStatus.ABORTED
                self._finish_rejected_waiting(seq)
                return True
        for seq in self.running:
            if seq.id == req_id:
                seq.status = SequenceStatus.ABORTED
                return True
        return False

    def abort_waiting(self, reason: str) -> int:
        """Finish every waiting request as ``reason``; how many. After
        `preempt_running` those are every request the scheduler has."""
        ended = 0
        while self.waiting:
            seq = self.waiting.popleft()
            seq.status = SequenceStatus.ABORTED
            self._finish_rejected_waiting(seq, reason)
            ended += 1
        return ended

    def _abort_failed_remote_receive(self, req_id) -> None:
        """End a request whose P/D KV receive failed, as aborted.

        Decode is sized and compiled for decode, so a failed P/D transfer must
        not turn into a potentially unbounded local prefill. This also applies
        to chunked admission timeouts. The connector reports failure only after
        all expected writers finish and the failed-write safety hold elapses
        (``ATOM_PD_FAILED_WRITE_HOLD_S``), unless every failed producer rank
        reported it never started writing (Mooncake), so the reservation can now be freed.
        Offload load failures (``failed_loading``) still resume local prefill.
        """
        seq = next(
            (
                s
                for s in self.waiting
                if s.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
                and self._has_req_id([s.id], req_id)
            ),
            None,
        )
        if seq is None:
            logger.error(
                "KV receive failed for request %s, which is not waiting for it; "
                "nothing to abort",
                req_id,
            )
            return
        logger.error("KV receive failed for request %s; aborting it", req_id)
        self.waiting.remove(seq)
        seq.status = SequenceStatus.ABORTED
        self._finish_rejected_waiting(seq)
        # This failure is the terminal report the abort waits for.
        self._finish_aborted_load_cleanup(seq.id)

    def _cleanup_aborted_load(self, seq: Sequence) -> None:
        if hasattr(seq, "_awaiting_aborted_load_cleanup"):
            delattr(seq, "_awaiting_aborted_load_cleanup")
        self._uncount_inflight_load(seq)
        if self.pd_admission is not None:
            self.pd_admission.release(seq)
        # This rejection does not go through forward postprocess, so finish
        # the connector lifecycle here, including requests that ran before
        # preemption and are now rejected during readmission.
        callback = getattr(self.kv_connector, "request_finished", None)
        if callable(callback):
            callback(seq)
        self._connector_abort_send(seq)
        self._maybe_release_deferred(seq)

    def _finish_aborted_load_cleanup(self, req_id) -> bool:
        seq = self._deferred_sequence(req_id)
        if seq is None or not getattr(seq, "_awaiting_aborted_load_cleanup", False):
            return False
        self._cleanup_aborted_load(seq)
        return True

    def _mark_offload_load_ready(self, seq: Sequence) -> None:
        """Turn a completed offload load into a suffix-prefill resume."""
        loaded = seq.offload_loaded_tokens
        load_start = seq.offload_load_start_tokens
        logger.debug(
            "[OFFLOAD-WAKE] seq %s: loaded=%s prev_cached=%d num_tokens=%d",
            seq.id,
            loaded,
            seq.num_cached_tokens,
            seq.num_tokens,
        )
        if loaded > seq.num_cached_tokens:
            promoted = 0
            if load_start is not None and load_start < loaded:
                promoted = self.block_manager.publish_loaded_prefix(
                    seq,
                    start_token=load_start,
                    end_token=loaded,
                )
                logger.info(
                    "[OFFLOAD-PROMOTE] seq=%s loaded_range=%d:%d gpu_indexed_tokens=%d",
                    seq.id,
                    load_start,
                    loaded,
                    promoted,
                )
            seq.num_cached_tokens = loaded
            # Report the extended CPU-offload hit without reducing any
            # prefix-cache hit inherited from an upstream prefill node.
            seq.prefix_cache_hit_tokens = max(seq.prefix_cache_hit_tokens, loaded)
        seq.offload_load_start_tokens = None
        seq.offload_loaded = True
        # A state load moves no KV, so the block above does nothing for it --
        # `num_cached_tokens` is already the boundary the state covers, and all
        # that is left is to stop calling the load pending. A joint load is the
        # one case where both halves fire, and `_JointPark` held the wake until
        # both legs reported.
        # Partial reset by design: the KV/claim spans are left as-is, as the
        # pre-record code did -- not a full `reset_joint`.
        seq.offload_joint.load_hash = -1
        # The boundary only: a rebuilt state's floor stays until the next
        # `reset_joint` or deallocate (`OffloadJointRecord.state_floor`), and
        # decides nothing once the prefill is past it.
        seq.offload_joint.boundary_tokens = 0
        seq.offload_joint.boundary_hash = -1

    def _is_offload_prefill_resume(self, seq: Sequence) -> bool:
        """True when offload already owns blocks and should resume suffix prefill.

        This avoids a second prefix lookup and, more importantly, avoids calling
        ``BlockManager.allocate`` again for a sequence whose block table was
        allocated before it parked for the LMCache load.
        """
        return self._connector_flag("is_offload") and resumes_offload_prefill(seq)

    def _lookup_detach_enabled(self, seq: Sequence) -> bool:
        """Whether `seq`'s tier lookup is a candidate for detaching at all.

        False when the feature is off, an earlier detach of this request was
        invalidated by `allocate`, the connector has no offload tier or no
        detach support, joint KV/state offload is active (a tier hit can
        change where it resumes), or the request loads remotely.
        """
        conn = self.kv_connector
        return not (
            not envs.OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT
            or seq.id in self._lookup_detach_declined
            or conn is None
            or not self._connector_flag("is_offload")
            or getattr(conn, "can_detach_lookup", None) is None
            or getattr(conn, "detach_lookup", None) is None
            or getattr(self.block_manager, "state_offload", None) is not None
            or (seq.kv_transfer_params or {}).get("do_remote_prefill")
        )

    def _lower_hbm_hit_for_tier(self, seq: Sequence, probe: AdmissionProbe) -> bool:
        """Lower an unaligned HBM hit to the tier's chunk floor, so the tier's
        load starts there (`BlockManager.lower_hit_to_chunk`). Only for a tier
        that declares it (`lowers_hbm_hit_to_chunk`), once its answer is held."""
        conn = self.kv_connector
        if conn is None or not conn.lowers_hbm_hit_to_chunk or not conn.chunk_size:
            return False
        return self.block_manager.lower_hit_to_chunk(
            seq,
            probe,
            int(conn.chunk_size),
            int(conn.held_tier_hit(seq)),
        )

    def _lower_hbm_hit_for_receive(self, seq: Sequence, probe: AdmissionProbe) -> bool:
        """Lower a P/D receive's HBM hit to the prefix the receive keeps
        (`pd_receive_block_offset`), charging the hit blocks past it that
        other requests hold as new ones (`BlockManager.lower_hit_to_receive`),
        so admission and `pd_admission` see the pages the receive really takes.
        `allocate` then claims only the kept prefix. False when the lowered
        demand no longer fits beside the decode reserve: the caller waits."""
        conn = self.kv_connector
        if conn is None or probe.num_cached_blocks <= 0:
            return True
        bm = self.block_manager
        keep = conn.pd_receive_block_offset(
            seq, bm.num_pool_blocks(len(seq)), probe.num_cached_blocks
        )
        if keep is None:
            return True
        return bm.lower_hit_to_receive(probe, keep)

    def _admission_probe(
        self, seq: Sequence
    ) -> tuple[AdmissionProbe | None, tuple[int, int], bool]:
        """`(hbm_probe, probed_tier_kv, detachable)` for a request about to be
        admitted: the HBM probe and tier answer the detach decision was made on,
        and whether its lookup may be left unanswered. `(None, (0, 0), False)`
        when detaching is off, for the admission to probe once it has the
        connector's answer (`_reprobe_after_tier_answer`)."""
        if not self._lookup_detach_enabled(seq):
            return None, (0, 0), False
        probe = self._probe_hbm_prefix(seq)
        return (
            probe,
            self._tier_hit(seq),
            self._can_detach_tier_lookup(seq, probe.num_cached_blocks),
        )

    def _reprobe_after_tier_answer(
        self,
        seq: Sequence,
        probe: AdmissionProbe | None,
        probed_tier_kv: tuple[int, int],
    ) -> AdmissionProbe:
        """The admission's HBM probe. The detach probe predates the connector's
        answer, which `can_allocate` reads for a replaying model (a replaying
        hit resumes at the tier hit or extends to its KV-only reach) and records
        on `seq`: probe again if that answer moved."""
        bm = self.block_manager
        if probe is None or (
            bm.state_replay_tokens
            and seq.has_per_req_cache
            and self._tier_hit(seq) != probed_tier_kv
        ):
            return self._probe_hbm_prefix(seq)
        return probe

    def _probe_hbm_prefix(self, seq: Sequence) -> AdmissionProbe:
        """Probe the same reserved KV fit used by the delayer and cost estimator."""
        probe = AdmissionProbe()
        probe.num_cached_blocks = self.block_manager.can_allocate(
            seq,
            record=False,
            probe=probe,
        )
        return probe

    @staticmethod
    def _tier_hit(seq: Sequence) -> tuple[int, int]:
        """The tier's answer as `can_allocate` reads it: the LMCache MP hit and
        its KV-only reach (`kv_prefix_tokens`, `kv_only_tokens`)."""
        joint = getattr(seq, "offload_joint", None)
        return (
            int(getattr(joint, "kv_prefix_tokens", 0) or 0),
            int(getattr(joint, "kv_only_tokens", 0) or 0),
        )

    def _can_detach_tier_lookup(self, seq: Sequence, hit_blocks: int) -> bool:
        """Whether admission may proceed without waiting for `seq`'s lookup.

        Side-effect free. Requires an HBM hit (`hit_blocks`, from the probe
        admission uses, so it is the prefix `_decide_load_after_alloc` will see)
        and the connector's consent (`can_detach_lookup`, which applies
        `OFFLOAD_MIN_LOAD_TOKENS`).
        """
        if hit_blocks <= 0:
            return False
        num_hbm_tokens = hit_blocks * self.block_manager.hash_block_size
        return bool(self.kv_connector.can_detach_lookup(seq, num_hbm_tokens))

    @property
    def _lookup_detach_declined(self) -> set:
        """Requests whose detach `allocate` invalidated; they take the
        ordinary lookup path until admitted or aborted. Created on first use,
        so schedulers built without `__init__` (test doubles) work."""
        return self.__dict__.setdefault("_lookup_detach_declined_ids", set())

    def _decline_lookup_detach(self, seq: Sequence) -> None:
        self._lookup_detach_declined.add(seq.id)

    def _query_connector_prefill_match(self, seq: Sequence, *, skip: bool) -> bool:
        """Ask the connector whether this prefill should park for remote KV."""
        if skip or self.kv_connector is None:
            return False
        ext_tokens, needs_remote_load = self.kv_connector.get_num_new_matched_tokens(
            seq
        )
        # Keep the lookup's answer, not just the park flag: `can_allocate` runs
        # next and a hybrid's two legs have to be aimed at one boundary, for
        # which this is the KV leg's ceiling. In tokens, and absolute -- the
        # connector reports what it found *beyond* what the seq already has.
        seq.offload_joint.kv_prefix_tokens = int(ext_tokens) + int(
            seq.num_cached_tokens
        )
        return needs_remote_load

    def _refuse_prefill_without_media(self, seq: Sequence) -> bool:
        """Finish `seq` instead of prefilling it locally when it is a decode
        leg whose media its prefill kept: its image placeholders would run as
        text. True when it was finished."""
        if not seq.media_on_prefill_instance:
            return False
        self._finish_rejected_waiting(
            seq, reason="unschedulable: image decode leg has no media"
        )
        return True

    def _schedule_first_decode_after_remote_kv(self, seq: Sequence) -> None:
        """P/D path: a remote prefill completed, so schedule first decode."""
        # num_cached_tokens still describes this consumer's pre-existing prefix.
        # Received suffix blocks and the producer's inherited API hit are not
        # local hits. Record before appending the producer's first output token.
        self._record_cache_reuse(seq)
        seq.status = SequenceStatus.RUNNING
        seq.is_first_decode = True
        first_token_id = (seq.kv_transfer_params or {}).get("first_token_id")
        if first_token_id is not None:
            seq.append_token(first_token_id)
            seq._injected_t0 = first_token_id
            if seq.required_channel is not None:
                seq.required_channel_state = seq.required_channel.step(
                    seq.required_channel_state, first_token_id
                )
            if self.mtp_k > 0:
                drafts = list(
                    (seq.kv_transfer_params or {}).get("draft_token_ids") or []
                )[: self.mtp_k]
                for d in drafts:
                    seq.append_token(int(d))
                # Pad to the full verify window regardless of what the producer
                # sent -- normally nothing, since a producer does not
                # speculate. The first decode slices the trailing `mtp_k + 1`
                # tokens, so a short seq makes that slice reach back into the
                # prompt: T0 lands at the end of the window instead of at its
                # head and the consumer verifies prompt tokens as drafts.
                # Placeholders are what postprocess leaves on every other
                # running seq, and the target rejects any the drafter's absence
                # left it disagreeing with.
                for _ in range(self.mtp_k - len(drafts)):
                    seq.append_token(self.eos_token_id)
                seq.spec_token_ids = np.asarray(drafts, dtype=np.int32)
                # These trailing slots await verification by the first local
                # decode -- the same contract as postprocess's placeholders, so
                # record the same width. `preempt()` reads it to decide what to
                # strip, and the window is always `mtp_k` wide however few
                # drafts the remote sent: the padding above is `eos_token_id`,
                # so counting only `len(drafts)` would leave that EOS behind as
                # real context. T0 is excluded: it is a real generated token.
                seq.num_placeholder_tokens = self.mtp_k
        logger.debug(
            "[PD-TRANSITION] seq %s: num_tokens=%d, "
            "num_prompt=%d, blocks=%d, first_token=%s, "
            "last_5_tids=%s",
            seq.id,
            seq.num_tokens,
            seq.num_prompt_tokens,
            len(seq.block_table),
            first_token_id,
            seq.token_ids[-5:],
        )
        self.running.append(seq)

    def install_chunk_latency_model(self, predictor: ChunkSizePredictor) -> bool:
        """Install a useful calibrated model and end the calibration sweep.

        One-shot. A model that cannot shrink over a prefix several base chunks
        deep is rejected, leaving fixed chunking enabled. There is no refresh:
        the workers stop timing once they have answered with a fit.
        """
        self._calibrating = False
        reference_len = self.max_num_batched_tokens * USEFUL_SHRINK_REFERENCE_CHUNKS
        if self.max_model_len:
            reference_len = min(self.max_model_len, reference_len)
        if not predictor.predicts_useful_shrink(
            base_chunk_size=self.max_num_batched_tokens,
            history_len=reference_len,
        ):
            logger.warning(
                "Ignoring dynamic chunking calibration a=%.3e b=%.3e gamma=%.3e: "
                "it predicts no useful shrink after a %d-token prefix, so "
                "chunking stays fixed",
                predictor.quadratic_coeff,
                predictor.linear_coeff,
                predictor.prefix_coeff,
                reference_len,
            )
            return False
        self.dynamic_chunk_predictor = predictor
        logger.info(
            "Dynamic chunking latency model installed: a=%.3e b=%.3e c=%.3e gamma=%.3e",
            predictor.quadratic_coeff,
            predictor.linear_coeff,
            predictor.constant_coeff,
            predictor.prefix_coeff,
        )
        return True

    def abandon_chunk_latency_calibration(self) -> None:
        """End the calibration sweep without a model, leaving chunking fixed."""
        self._calibrating = False
        logger.warning(
            "Dynamic chunking calibration gave up; chunking stays fixed at %d tokens",
            self.max_num_batched_tokens,
        )

    @property
    def dynamic_chunking_active(self) -> bool:
        """Whether chunk sizes can still differ from the fixed budget."""
        return self.enable_dynamic_chunking and (
            self._calibrating or self.dynamic_chunk_predictor is not None
        )

    def _record_prefill_supply(self) -> None:
        """Sample this step's prefill sources into the sole-prefill window.

        Counts the requests mid-prefill plus the waiting ones admission could
        take, before this step admits any. Capped at 2: only "at most one"
        matters, and the cap keeps a long queue from costing a full scan.
        """
        sources = self._partial_prefill_count
        if sources < 2:
            waiting = itertools.islice(self._waiting_prefills(), 2 - sources)
            sources += sum(1 for _ in waiting)
        self._recent_prefill_supply.append(min(sources, 2))

    def _dynamic_chunk_limit(self, history_len: int, kind: ChunkKind) -> int | None:
        """Return the dynamic chunk ceiling, or None for fixed chunking.

        Dynamic sizing requires a single prefill source over the whole census
        window. Before calibration completes, it returns the sweep size.
        """
        if kind is not ChunkKind.NEXT:
            # A new request is being sized: forget any arm an earlier query drew.
            self._calibration_arm_drawn = False
        if kind is ChunkKind.WHOLE or not self.dynamic_chunking_active:
            return None
        if not has_sole_prefill(self._recent_prefill_supply):
            self._dynamic_chunking_counts["multi_prefill"] += 1
            return None
        if self.dynamic_chunk_predictor is None:
            self._dynamic_chunking_counts["sweep"] += 1
            return self._calibration_sweep_chunk(kind)
        try:
            limit = self.dynamic_chunk_predictor.predict(
                history_len=history_len,
                base_chunk_size=self.max_num_batched_tokens,
                smooth_factor=self.dynamic_chunking_smooth_factor,
                alignment=self._chunk_alignment(),
                max_chunk_size=self.max_num_batched_tokens,
                min_chunk_size=self.dynamic_chunking_min_chunk_size,
            )
        except ValueError:
            logger.exception(
                "Dynamic chunking prediction failed; chunking stays fixed at %d tokens",
                self.max_num_batched_tokens,
            )
            self.dynamic_chunk_predictor = None
            return None
        outcome = "unreachable" if limit is None else "solved"
        self._dynamic_chunking_counts[outcome] += 1
        return limit

    def _log_dynamic_chunking_counts(self) -> None:
        counts = self._dynamic_chunking_counts
        logger.info(
            "Dynamic chunking since last report: %d chunk(s) from the latency "
            "model, %d calibration-sweep chunk(s); fixed budget kept for %d "
            "unreachable, %d alongside other prefills",
            counts["solved"],
            counts["sweep"],
            counts["unreachable"],
            counts["multi_prefill"],
        )
        counts.clear()

    def _chunk_alignment(self) -> int:
        return chunk_alignment(self.block_manager.block_size)

    def _align_chunk_down(self, chunk: int) -> int:
        alignment = self._chunk_alignment()
        return max((chunk // alignment) * alignment, alignment)

    def _calibration_arms_collapsed(self) -> bool:
        """True when the two sweep arms are not two distinct aligned sizes."""
        budget = self.max_num_batched_tokens
        full = self._align_chunk_down(budget)
        small = self._align_chunk_down(
            max(
                budget // CALIBRATION_SWEEP_RATIO,
                self.dynamic_chunking_min_chunk_size,
            )
        )
        return small >= full

    def _commit_calibration_arm(self) -> None:
        """The request just admitted is the one last sized; its arm is now current."""
        if self._calibration_arm_drawn:
            self._calibration_small_arm = not self._calibration_small_arm
            self._calibration_arm_drawn = False

    def _calibration_sweep_chunk(self, kind: ChunkKind) -> int | None:
        """Select one of two per-request chunk sizes for an identifiable fit.

        Requests alternate between the full budget (None) and its
        ``CALIBRATION_SWEEP_RATIO`` fraction, aligned down the same way the
        full arm is. A first chunk takes the arm the last admitted request did
        not; sizing only reads that state, and `_commit_calibration_arm` moves
        it when the request is admitted. So a requeued request, or a fit
        probe, draws the same arm again rather than burning the other one.
        Later chunks keep the current arm, which is their own: the sole-prefill
        gate keeps a second request from being swept while one is mid-prefill.
        """
        small = self._calibration_small_arm
        if kind is ChunkKind.FIRST:
            small = not small
            self._calibration_arm_drawn = True
        if not small:
            return None
        return self._align_chunk_down(
            max(
                self.max_num_batched_tokens // CALIBRATION_SWEEP_RATIO,
                self.dynamic_chunking_min_chunk_size,
            )
        )

    def _chunked_prefill_size(
        self,
        num_new_tokens: int,
        budget_remaining: int,
        num_batched_tokens: int,
        *,
        history_len: int,
        kind: ChunkKind,
    ) -> int:
        """Tokens to forward this step, or 0 to leave the request for the next.

        A chunk cut short by the budget is floored onto the block grid. When
        what's left is under one aligned unit the answer is 0: that sliver buys
        the request nothing — it needs a later step to finish either way — so
        all it does is split the prefill into an extra forward, off the grid.
        Flooring is also what frees the remainder the sliver is made of, so
        without the 0 case the alignment manufactures its own tail; a
        16384-token budget was going out as `..., 640, 10`.

        Never 0 for an empty batch: something has to go out each step, or a
        `max_num_batched_tokens` below the alignment would stall forever.
        """
        dynamic_limit = self._dynamic_chunk_limit(history_len, kind)
        # None means the equal-latency chunk is unreachable for this prefix, so
        # the fixed budget stands. A reachable limit is the equal-latency or
        # sweep chunk size; the feature-off path is also None.
        chunk = min(
            num_new_tokens,
            budget_remaining,
            dynamic_limit if dynamic_limit is not None else num_new_tokens,
        )
        if chunk >= num_new_tokens:
            return chunk
        aligned = chunk - chunk % self._chunk_alignment()
        return aligned or (0 if num_batched_tokens else chunk)

    def _prefill_chunk_for_budget(
        self,
        num_new_tokens: int,
        budget_remaining: int,
        num_batched_tokens: int,
        *,
        history_len: int,
        kind: ChunkKind,
    ) -> int | None:
        if self.enable_chunked_prefill:
            return (
                self._chunked_prefill_size(
                    num_new_tokens,
                    budget_remaining,
                    num_batched_tokens,
                    history_len=history_len,
                    kind=kind,
                )
                or None
            )
        if num_new_tokens > budget_remaining and num_batched_tokens > 0:
            return None
        return num_new_tokens

    def _finalize_prefill_chunk(self, seq: Sequence, start: int, chunk: int) -> int:
        """Align a prefill chunk to the state checkpoint boundary and vet forks.

        Two jobs, both about `BlockManager`'s state checkpoints:

        1. A checkpoint can only be kept where a forward ends exactly on a rung
           of the ladder — otherwise the state is ahead of the hash it would be
           filed under. So land chunks on that grid (plus, at most once, a
           position this seq itself was seen to want), shortening to the
           previous rung; `BlockManager.checkpoint_cut` owns the arithmetic, so
           that it cannot drift from the rule deciding what actually gets kept.
        2. The forward carrying a fork has to fill the request's new slot by
           itself. If the budget left a chunk too short for that, drop the fork
           rather than the request — unless the source is shared with another
           request forking off it this step, which rules out taking it over. Then
           the fork stays and the chunk is held at `min_fork_tokens` instead;
           `can_allocate` only offered a resumable boundary with that many
           prompt tokens behind it, so the tokens are there to forward. Only the
           rolling state class forks, so this job asks it directly.

        No-op for models without per-request state, and for any prompt shorter
        than one checkpoint interval.
        """
        bm = self.block_manager
        if self._requires_atomic_prefill(seq):
            return chunk
        target = bm.checkpoint_cut(seq, _cut_floor(seq, start, start), start + chunk)
        if target:
            # Same event rapidserve reports as `[prefill-cut]`, which until now
            # had no counterpart here -- so a baseline log showed ZERO cuts
            # while cutting every prompt, and "rapidserve chunks, baseline does
            # not" read as a topology difference when both call this same
            # `checkpoint_cut`. Logged per cut rather than per prompt, because
            # this path discovers rungs one chunk at a time instead of
            # enumerating the ladder up front.
            logger.info(
                "[prefill-cut] seq %s: rung %d (chunk %d -> %d) prompt=%d cached=%d",
                seq.id,
                target,
                chunk,
                target - start,
                seq.num_prompt_tokens,
                seq.num_cached_tokens,
            )
            chunk = target - start
        else:
            # Keep the next chunk on the block grid for interior snapshots.
            # Post-admission planning handles PAGE anchors without scratch.
            chunk = bm.align_midstep_chunk(seq, start, chunk)
        on_rung = bool(target)
        # `cancel_state_fork` runs only when the first two hold, and returning
        # False is what leaves the fork in place — hence holding the chunk open.
        if (
            seq.state_fork_src >= 0
            and chunk < bm.state.min_fork_tokens
            and not bm.cancel_state_fork(seq)
        ):
            chunk = bm.state.min_fork_tokens
            on_rung = False
        # With several forwards in flight, the next chunk would write the slot
        # before this one retires. File the checkpoint now where the class
        # allows it, else hold the next chunk until it is filed. A rung at
        # prompt end needs neither: the first decode is already held by
        # `_inflight_token_block` (`mark_pp_inflight`).
        if (
            on_rung
            and self.advance_on_schedule
            and bm.enable_prefix_caching
            and start + chunk < seq.num_prompt_tokens
            and not bm.checkpoint_when_scheduled(seq, start + chunk)
        ):
            self._checkpoint_holds[seq.id] = start + chunk
        return chunk

    def _checkpoint_room(self, seq: Sequence, finished: bool) -> int:
        """Tokens the forward after this one carries, for `hash_decode_blocks`.

        0 means "do not checkpoint here", for any of three reasons:

        - the request stops on this step, so there is nothing after it: no
          forward to fork into the slot a checkpoint would hand away, and no
          batch to issue a copy on either;
        - the seq is still on its prompt, where the prefill call site has
          already decided using the prompt's own remainder;
        - speculative decode, for a class that checkpoints by forking. A spec
          step commits `1 + accepted_drafts` tokens, which is what a fork's
          successor actually gets — the rest is rolled back and re-forwarded —
          so no promise made here can be kept.
          Checkpointing during *prefill* stays safe on the same models:
          `min_fork_tokens` guarantees prompt is left over, and prompt always
          forwards down the non-spec path.

        Otherwise plain decode carries exactly one token, and whether that is
        enough to fill a fresh slot is the backend's `min_fork_tokens` to say.
        """
        if finished or seq.type != SequenceType.DECODE:
            return 0
        if self.mtp_k and self.block_manager.state.transfer.forks:
            return 0
        return 1

    @staticmethod
    def _assert_positive_prefill_chunk(
        chunk: int, num_new_tokens: int, budget_remaining: int
    ) -> None:
        assert (
            chunk > 0
        ), f"chunk must be positive: {chunk=}, {num_new_tokens=}, {budget_remaining=}"

    def _record_cache_reuse(self, seq: Sequence) -> None:
        """Account local prefix reuse at prefill or first PD decode admission.

        Three callers, one per way a request can first be charged for its
        prompt: `_schedule_prefill_seq` for an ordinary engine,
        `_schedule_first_decode_after_remote_kv` for a Mooncake/MORI-IO decode,
        and `DecodeScheduler.build_prefill_batch` for a rapidserve one.

        The last is decode's because it is decode's BlockManager that does the
        lookup: rapidserve's prefill process runs a `PrefillExecutor` with no
        BlockManager at all, and is handed the span to run rather than
        discovering anything about it. Accounting
        it there as well would double-count, which is the same reason
        `PrefillExecutor` carries `_METRICS_ROLE = "prefill"` and the
        aggregator drops its counts.
        """
        if self.engine_stats.cache_enabled:
            # Hit counts are in hash blocks — one block_table entry spans
            # `block_size * dcp_world_size` tokens — so scaling by block_size
            # would under-report by the DCP factor.
            hbs = self.block_manager.hash_block_size
            # The reuse ceiling, mirroring `can_allocate`'s match loop, which
            # runs over `range(n_hash_blocks - 1)`: prefill must forward at
            # least one block to produce sampler logits, so the trailing block
            # is never a reuse candidate and no cache can be charged for it.
            # Floored at 0 for a sequence shorter than one hash block, whose
            # ceiling is genuinely zero — nothing about it is reusable.
            n_hash_blocks = (seq.num_tokens + hbs - 1) // hbs
            num_reusable_tokens = min(max(n_hash_blocks - 1, 0) * hbs, seq.num_tokens)
            # `num_cached_tokens` sits above the HBM walk once a load landed
            # -- that is the feature. Those tokens are not paged-pool reuse, so
            # they go in their own series rather than inflating `cached` and
            # making `wanted - cached` negative. `seq.num_cached_tokens` is
            # deliberately NOT clamped: the forward must skip what was loaded.
            wanted_tokens = seq.num_wanted_hit_blocks * hbs
            # Where it resumed, not where a replaying forward starts below it
            # -- unless it is a DeepSeek-V4 bounded replay, standing in for a
            # checkpoint the gates found missing: the rows it recomputes are
            # reuse lost for want of one (`wanted - cached`), not a hit.
            cached_tokens = (
                seq.num_cached_tokens
                if seq.replays_hit
                else max(seq.num_cached_tokens, seq.replay_until)
            )
            hbm_cached_tokens = min(cached_tokens, wanted_tokens)
            offload_tokens = cached_tokens - hbm_cached_tokens
            self.engine_stats.update_cache(
                hbm_cached_tokens,
                seq.num_tokens,
                seq.num_compressed_hit_blocks * hbs,
                wanted_tokens,
                num_reusable_tokens,
                num_offload_tokens=offload_tokens,
            )

    def _schedule_prefill_seq(
        self,
        seq: Sequence,
        chunk: int,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
    ) -> tuple[int, int]:
        num_seqs_prefill += 1
        self._early_load.note_prefill(seq.id)
        self._record_cache_reuse(seq)
        self._note_dp_reuse(seq)
        self._tick_cost += self._chunk_cost(seq.num_cached_tokens, chunk)
        num_batched_tokens += chunk
        seq.status = SequenceStatus.RUNNING
        seq.type = SequenceType.PREFILL
        self.running.append(seq)
        scheduled_seqs[seq.id] = seq
        num_scheduled_tokens.append(chunk)
        return num_seqs_prefill, num_batched_tokens

    def _allocate_admitted_prefill(
        self, seq: Sequence, hbm_probe: AdmissionProbe, num_cached_blocks: int
    ) -> bool | None:
        """Admission's allocation (Phase 2 and early load): commit the probe,
        allocate keeping `num_cached_blocks` of HBM hit, and the draft round's
        lookahead. A fresh allocation also resets the restore fields an earlier
        tier load left on `seq`. None, with nothing committed, when the state
        offload holds the admission for a verdict on the image it would load
        (`record_allocation(defer_unverified=True)`); retry a pass later. False,
        with the seq deallocated, when `allocate` refused."""
        if not self.block_manager.record_allocation(
            seq, hbm_probe, defer_unverified=True
        ):
            return None
        if not self.block_manager.allocate(seq, num_cached_blocks):
            self.block_manager.deallocate(seq)
            return False
        # A fresh allocation starts from nothing restored. An earlier tier load
        # (restore, then preempt; or a failed load that re-parked) leaves these
        # behind: a stale `offload_loaded_tokens` makes the wake mark rows the
        # new load never filled as cached, and a stale `offload_loaded` (set by
        # the wake) / `offload_load_failed` (set by the failure path) makes an
        # abort free the blocks the new load is still writing into. Reset before
        # the connector is told of the allocation, which may set the token
        # fields again. Only a connector's load sets them (planned by the
        # connector, woken or failed by the scheduler), so no connector means
        # nothing to reset.
        if self.kv_connector is not None:
            seq.offload_loaded = seq.offload_load_failed = False
            seq.offload_loaded_tokens = 0
            seq.offload_load_start_tokens = None
        self._allocate_prefill_draft_lookahead(seq)
        return True

    def _finish_prefill_admission(self, seq: Sequence, pd_plan=None) -> None:
        """After `_allocate_admitted_prefill`: record the prefix hit, commit the
        P/D admission plan (if any) and tell the connector about the
        allocation."""
        # The hit the request kept, not the one `can_allocate` offered:
        # `allocate` may disown the boundary, and the probe's block count is the
        # pre-disown count. `seq.num_cached_tokens` also gets the unit right
        # under DCP, and is what EngineStats uses, so the user-visible number
        # and the internal hit rate cannot disagree.
        #
        # Guard: PD decode consumer inherits hit from prefill node;
        # don't clobber with the local hit (always 0 on consumer).
        if not seq.prefix_cache_hit_tokens:
            # The gated HBM hit, not the chunk floor `allocate` may have
            # lowered `num_cached_tokens` to. `[floor, hbm)` is refilled
            # from CPU but was already resident; recording the floor makes
            # that slice look like a CPU-tier load.
            recorded = seq.num_cached_tokens
            if (
                seq.offload_joint.boundary_tokens
                and seq.offload_joint.hbm_hit_tokens > recorded
            ):
                recorded = seq.offload_joint.hbm_hit_tokens
            seq.prefix_cache_hit_tokens = recorded
        self._lookup_detach_declined.discard(seq.id)
        if pd_plan is not None:
            self.pd_admission.commit(seq, pd_plan)
        self._notify_connector_after_prefill_alloc(seq)

    def _drop_state_leg_of_kv_load(self, seq: Sequence) -> bool:
        """For a request about to park for a KV load: drop a state load pending
        beside it with no joint boundary. Two transfers but one report: the
        first completion would unpark the request while the other is still
        writing. Only reachable when the legs were decided separately -- a
        joint load arrives as one event via `_JointPark`. False when the state
        load could not be cancelled (its disown could not be backed); the
        caller must not park then."""
        oj = seq.offload_joint
        if oj.load_hash == -1 or oj.boundary_tokens:
            return True
        logger.warning(
            "seq %s has both a remote KV load and a state load pending, with no "
            "joint boundary; dropping the state load.",
            seq.id,
        )
        return bool(self.block_manager.cancel_state_load(seq))

    def _note_dp_reuse(self, seq: Sequence) -> None:
        """Report, once, how much of its prompt `seq` reused, if `share_cache`
        routing placed it on an estimated prefix (`dp_est_cached_tokens`): the
        router drops index entries this rank did not find
        (`ShareCacheRouter.note_reuse`)."""
        est = seq.dp_est_cached_tokens
        if est:
            seq.dp_est_cached_tokens = 0
            # `_resume_prefill` rewound `num_cached_tokens` to the replay start;
            # the hit itself is where the replay ends.
            hit = seq.replay.until if seq.replay is not None else seq.num_cached_tokens
            self.dp_reuse_reports.append((seq.id, int(hit)))

    def _allocate_prefill_draft_lookahead(self, seq: Sequence) -> None:
        """Allocate the blocks past the prompt that its draft round writes.

        Right after `allocate`, which sized the table on the prompt alone.
        `can_allocate` already charged these blocks (`draft_lookahead_blocks`),
        so the units are there. Skipped for a P/D remote prefill: the transfer
        pairs this table block for block with the producer's, and nothing
        prefills here; its first decode allocates the lookahead instead.
        """
        if not self.draft_lookahead or (seq.kv_transfer_params or {}).get(
            "do_remote_prefill"
        ):
            return
        self.block_manager.may_append(seq, 0, lookahead=self.draft_lookahead)

    def _check_draft_writes_allocated(self, seqs) -> None:
        """Refuse a batch whose draft round would write past a row's blocks.

        A position past the last allocated block reads block id 0 from the
        zeroed block-table tail, overwriting reserved padding or unrelated
        live KV at physical block 0. Every path
        that schedules a forward has to have allocated through
        `len(seq) + draft_lookahead` (`may_append(..., lookahead=)`); this is
        where one that did not fails loudly. Remote-prefill rows are skipped:
        nothing runs a forward for them here.
        """
        if not self.draft_lookahead:
            return
        bm = self.block_manager
        for seq in seqs:
            if bm.draft_writes_allocated(seq) or (seq.kv_transfer_params or {}).get(
                "do_remote_prefill"
            ):
                continue
            raise RuntimeError(
                f"seq {seq.id}: {len(seq.block_table)} blocks of "
                f"{bm._effective_block_size()} tokens do not reach position "
                f"{len(seq) + self.draft_lookahead - 1}, the end of this "
                f"forward's draft round (len(seq)={len(seq)}, draft lookahead "
                f"{self.draft_lookahead}); its KV write would land in block 0"
            )

    def _notify_connector_after_prefill_alloc(self, seq: Sequence) -> None:
        if self.kv_connector is not None:
            self.kv_connector.update_state_after_alloc(seq)

    def _confirm_remote_load_after_alloc(
        self, seq: Sequence, needs_remote_load: bool
    ) -> bool:
        if not needs_remote_load:
            return False
        if hasattr(self.kv_connector, "should_park_for_load_after_alloc"):
            return self.kv_connector.should_park_for_load_after_alloc(seq)
        return True

    def _settle_state_load(self, req_id, ok: bool) -> None:
        """Release the state group a load reserved. No-op for an id the state
        index never issued, and for a scheduler built without a block manager
        (the connector test doubles)."""
        settle = getattr(
            getattr(self, "block_manager", None), "settle_state_load", None
        )
        if settle is not None:
            settle(req_id, ok=ok)

    def _abandon_state_load(self, req_id) -> None:
        """Release a state group a load reserved *without* voting the outcome.

        The 'neither outcome' release, for a joint load whose state H2D landed
        intact but whose KV leg failed (an LMCache LRU miss on the KV chunk).
        Settling that as a failure would call `StateOffloadIndex.fail_load` and
        `forget(h)`, permanently un-advertising a state image whose bytes are
        still present -- the next request over that prefix could have reloaded
        it. `abandon_load` pops the pending reservation and releases the orphan
        slot but keeps the hash loadable. Same guards as `_settle_state_load`:
        no-op for an id the state index never issued and for a scheduler built
        without a block manager (the connector test doubles)."""
        abandon = getattr(
            getattr(self, "block_manager", None), "abandon_state_load", None
        )
        if abandon is not None:
            abandon(req_id)

    def _state_store_pending_cap(self) -> int:
        """The running-plus-queued cap for state-tier stores.

        Read off the connector's public `max_pending_saves` -- the canonical
        `_offload_common.max_pending_saves` value it computed from the
        process-wide `OFFLOAD_MAX_PENDING_SAVES` setting and
        `OFFLOAD_COPY_WORKERS`, and the exact bound the KV leg's
        `_may_emit_save` enforces. Falls back to the env reader for a connector
        (or test double) that never bounded its save queue (`max_pending_saves`
        is None, as on dense) and, under `kv_connector: multi`, reaches the
        bound through the state-tier sub -- `MultiConnectorScheduler` bounds
        nothing of its own, so without the sub probe the composite can silently
        use a different default from the state-tier implementation. The public
        accessor means neither read reaches through the delegating shell's
        `_impl` any more.
        """
        conn = self.kv_connector
        cap = getattr(conn, "max_pending_saves", None)
        if cap is None:
            # Under `multi` the bound lives on the state-tier sub (itself a
            # delegating shell), reached the same way the state face is routed.
            sub = getattr(conn, "_state_tier_sub", None)
            tier = sub() if callable(sub) else None
            if tier is not None:
                cap = getattr(tier, "max_pending_saves", None)
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            return cap
        return _offload_max_pending_saves()

    def _publish_state_stores(self) -> None:
        """Hand this pass's ready checkpoints to the connector for the CPU tier.

        Beside `_publish_state_loads` and on the same schedule, so one pass
        makes one decision about the tier. The cap is the connector's public
        `max_pending_saves` (see `_state_store_pending_cap`) -- the same bound
        the KV leg's `_may_emit_save` enforces, and for the same reason: each
        outstanding transfer holds the bytes it is reading out of the pool, so
        the queue depth is also how much of the pool a slow backend can pin.

        `take_state_stores` pins as it hands over, so anything the connector
        will not carry has to be settled here rather than left to the
        reconciler's full timeout -- the units are already held.
        """
        if self.kv_connector is None:
            return
        take = getattr(getattr(self, "block_manager", None), "take_state_stores", None)
        if take is None:
            return
        stores = take(self._state_store_pending_cap())
        if not stores:
            return
        accepted = False
        enqueue = getattr(self.kv_connector, "enqueue_state_stores", None)
        if enqueue is not None:
            accepted = bool(enqueue(stores))
        if accepted:
            return
        offload = getattr(getattr(self, "block_manager", None), "state_offload", None)
        if offload is not None:
            offload.stores_refused += len(stores)
        logger.warning(
            "state offload: %s did not carry %d state store(s); releasing "
            "their units now. Either this connector has no state tier (the "
            "index should not have been installed against it), or the "
            "delegating shell is missing an `enqueue_state_stores` forwarder "
            "to the implementation that does -- check both before assuming "
            "the configuration is wrong.",
            type(self.kv_connector).__name__,
            len(stores),
        )
        for op, _units in stores:
            # `attempted=False`: this refusal is already counted once above as
            # `stores_refused`; the units must still be released, but the store
            # never reached a worker, so it is not a `stores_failed`.
            self.block_manager.settle_state_store(op, ok=False, attempted=False)

    def _publish_state_loads(self) -> None:
        """Hand this pass's state-tier loads to the connector, before it builds
        its metadata.

        Drained here rather than at the park, because the connector publishes
        once per pass and a load handed over twice would write the same entry
        into a group the first transfer is already filling.
        """
        if self.kv_connector is None:
            return
        # Guarded like the `_settle_state_load` / `_publish_state_stores`
        # siblings: a scheduler built without a block manager (the connector
        # test doubles) would otherwise AttributeError on the bare deref.
        offload = getattr(getattr(self, "block_manager", None), "state_offload", None)
        if offload is not None:
            offload.publish_touches(self.kv_connector)
        take = getattr(getattr(self, "block_manager", None), "take_state_loads", None)
        if take is None:
            return
        loads = take()
        if not loads:
            return
        accepted = False
        if hasattr(self.kv_connector, "enqueue_state_loads"):
            accepted = bool(self.kv_connector.enqueue_state_loads(loads))
        if accepted:
            return
        # Nothing will carry them and the requests are parked against a report
        # that would never come, so wake them for recompute -- `failed_loading`
        # means "recompute over the blocks already allocated".
        #
        # `abandon_state_load`, not `settle(ok=False)`: nothing was attempted,
        # so this is not a miss to count against the index.
        logger.warning(
            "state offload: %s did not carry %d state load(s); waking those "
            "requests to recompute. Either this connector has no state tier, "
            "or the delegating shell is missing an `enqueue_state_loads` "
            "forwarder -- the class named here is the shell, not the "
            "implementation behind it.",
            type(self.kv_connector).__name__,
            len(loads),
        )
        for req_id, _h, _group in loads:
            self.block_manager.abandon_state_load(req_id)
            self.failed_recving_kv_req_ids.append(req_id)

    # How deep into `waiting` the early tier load looks, and how many requests it
    # may admit in one tick (each runs an HBM probe and an allocation).
    _EARLY_LOAD_SCAN = 64
    _EARLY_LOAD_PER_TICK = 8
    # Ticks before a request skipped for KV pressure is looked at again.
    _EARLY_LOAD_RETRY_TICKS = 8

    def _early_load_sweep(self, state: EarlyLoadState) -> None:
        """Drop early-load entries whose request is gone from `waiting`, and
        reclaim an aborted one at once: Phase 2 only pops it on a FIRE tick, and
        until then it would hold its blocks."""
        for seq_id, (seq, _) in list(state.entries.items()):
            if seq.status == SequenceStatus.ABORTED:
                try:
                    self.waiting.remove(seq)
                except ValueError:
                    state.note_gone(seq_id, aborted=True)
                else:
                    self._finish_rejected_waiting(seq)
            elif seq.status not in (
                SequenceStatus.WAITING,
                SequenceStatus.WAITING_FOR_REMOTE_KVS,
            ):
                state.note_gone(seq_id)

    def _early_load_candidate(self, seq: Sequence, state: EarlyLoadState) -> bool:
        """Cheap filters before `_early_load_tier_prefixes` touches the connector.

        A request that fails one for good is remembered (`settled`) so the next
        ticks do not look at it again.
        """
        if (
            seq.status != SequenceStatus.WAITING
            or seq.id in state.settled
            or self._held_back(seq)
        ):
            return False
        retry = state.retry_at.get(seq.id)
        if retry is not None and state.tick < retry:
            return False
        if seq.multimodal_data is not None:
            state.skip(seq.id, "multimodal")
            state.settled.add(seq.id)
            return False
        if seq.num_tokens < self.config.offload_min_load_tokens:
            # No tier hit can be worth loading (`_load_ruled_out`).
            state.skip(seq.id, "below_min_load")
            state.settled.add(seq.id)
            return False
        if self._is_offload_prefill_resume(seq):
            state.settled.add(seq.id)
            return False
        if self._unschedulable_reason(seq) is not None:
            return False
        if not self.kv_connector.admission_ready(seq):
            state.skip(seq.id, "admission_not_ready")
            return False
        # Never block the scheduler thread -- and every DP rank with it -- on a
        # synchronous lookup: only an answered async lookup qualifies. A scan
        # advances the lookup but starts no defer window (that is Phase 2's,
        # `lookup_pending`).
        if self.kv_connector.lookup_would_defer(
            seq
        ) or not self.kv_connector.lookup_ready(seq):
            state.skip(seq.id, "lookup_not_ready")
            return False
        return True

    def _early_load_tier_prefixes(self) -> int:
        """Admit-and-park waiting requests that must load a prefix from the
        tier, as soon as their lookup answers. Returns how many parked.

        Without this the only admission is Phase 2, which runs on the prefill
        delayer's FIRE ticks, and only at the head of `waiting`: a request that
        needs a tier load spends one FIRE parking (that is when its load is
        issued) and prefills at a later one, a whole delayer cycle on, although
        the load takes milliseconds.

        Here the blocks are allocated and the load submitted on any tick (HOLD
        or FIRE), wherever the request waits; its load leaves with this tick's
        batch (`build_connector_meta`) or the idle-dispatch path. Nothing else
        moves earlier:
          - the request stays where it is in `waiting`, and Phase 2 reaches it
            in arrival order (`_prioritize_ready_remote_kv_requests` moves a
            finished load up only when the head is blocked, a load in flight
            does not push it to the tail);
          - it is not prefillable while its load is in flight (`_still_loading`),
            and once loaded it prefills only when a FIRE admits it;
          - no collective runs and no step type changes, so DP lockstep holds.

        Bounded by KV pressure: no early allocation once the pool would pass
        `ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK`, nor once early-loaded requests
        would hold more than `ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC` of the pool.
        Such a request is left to Phase 2, as before. So is anything the park
        path cannot take (an unaligned HBM hit, a multimodal prompt, a load the
        connector refuses after `allocate`, which is handed back unadmitted).
        """
        state = self._early_load
        bm = self.block_manager
        if (
            self.kv_connector is None
            or not self._connector_flag("is_offload")
            or not self.kv_connector.supports_early_load
        ):
            return 0
        total_blocks = int(bm.kv.num_usable_blocks) if bm is not None else 0
        state.maybe_log(total_blocks)
        state.tick += 1
        if state.entries:
            self._early_load_sweep(state)
        if state.tick % state.PRUNE_TICKS == 0:
            state.prune({seq.id for seq in self.waiting})
        if not self.waiting:
            return 0

        watermark = envs.ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK
        max_frac = envs.ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC
        chunk = int(self.kv_connector.chunk_size or 0)
        hbs = bm.hash_block_size
        parked = 0
        for seq in list(itertools.islice(self.waiting, 0, self._EARLY_LOAD_SCAN)):
            if parked >= self._EARLY_LOAD_PER_TICK:
                break
            if not self._early_load_candidate(seq, state):
                continue
            if len(self.running) + self._num_parked_remote_kv >= self.max_num_seqs - 1:
                # The last slot is the head's: Phase 2 parks the head there, so
                # early loads behind it can never fill every slot first.
                state.skip(seq.id, "seq_slots")
                break
            hbm_probe, probed_tier_kv, detachable = self._admission_probe(seq)
            if detachable:
                state.skip(seq.id, "detach_no_load")
                state.settled.add(seq.id)
                continue  # no load possible: it prefills when a FIRE admits it
            needs_remote_load = self._query_connector_prefill_match(seq, skip=False)
            hbm_probe = self._reprobe_after_tier_answer(seq, hbm_probe, probed_tier_kv)
            if hbm_probe.num_cached_blocks < 0:
                state.skip(seq.id, "pool_full")
                break  # the pool cannot take it now; neither could Phase 2
            if not (needs_remote_load or seq.replay_kv_load):
                state.skip(seq.id, "no_tier_load")
                state.settled.add(seq.id)
                continue
            if (
                chunk
                and (hbm_probe.num_cached_blocks * hbs) % chunk
                and not self._lower_hbm_hit_for_tier(seq, hbm_probe)
            ):
                # Hand-off prefill runs first (`_maybe_start_unaligned_handoff`).
                state.skip(seq.id, "unaligned_hbm")
                state.settled.add(seq.id)
                continue
            if self._local_prefill_coalescing and self._wait_for_inflight_prefix(
                seq,
                max(
                    hbm_probe.num_cached_blocks * hbs,
                    seq.offload_joint.kv_prefix_tokens,
                ),
            ):
                # Phase 2 waits for the same producer's checkpoint.
                state.skip(seq.id, "inflight_prefix")
                continue
            # KV pressure. Counted only for a request that would load: one that
            # would not load never reached here.
            need = bm.num_pool_blocks(len(seq))
            if total_blocks > 0:
                if (bm.kv.num_used + need) / total_blocks > watermark:
                    state.skip(seq.id, "watermark")
                    state.retry_at[seq.id] = state.tick + self._EARLY_LOAD_RETRY_TICKS
                    continue
                if (state.held_blocks() + need) / total_blocks > max_frac:
                    state.skip(seq.id, "max_frac")
                    state.retry_at[seq.id] = state.tick + self._EARLY_LOAD_RETRY_TICKS
                    continue
            admitted = self._early_load_admit(seq, hbm_probe, needs_remote_load)
            if admitted is None:
                continue  # held for a state verdict; retried later
            if admitted:
                parked += 1
            else:
                break  # the pool refused the allocation
        if parked:
            logger.debug("[EARLY-LOAD] parked %d tier load(s)", parked)
        return parked

    def _prefetch_waiting_lookups(self) -> None:
        """Submit the async tier lookups of the head of `waiting`, once per
        tick, with that tick's early tier load (`_schedule`, unless the pass
        already ran ahead of it: `EarlyLoadState.take_tick_pass`)."""
        if self.kv_connector is None or not self.waiting:
            return
        prefetch = getattr(self.kv_connector, "prefetch_lookups", None)
        if prefetch is not None:
            # Includes requests whose lookup will be detached: the lookup
            # still refreshes the tier's LRU (`_can_detach_tier_lookup`).
            prefetch(itertools.islice(self.waiting, 0, envs.OFFLOAD_ASYNC_LOOKUP_DEPTH))

    def _early_load_admit(
        self,
        seq: Sequence,
        hbm_probe: AdmissionProbe,
        needs_remote_load: bool,
    ) -> bool | None:
        """Phase 2's admission up to the park, for a request not at its turn.

        Returns False when the pool could not take the request (nothing is
        changed); None when the state offload holds it for a verdict (nothing is
        changed; retried after `_EARLY_LOAD_RETRY_TICKS`); True otherwise,
        whether the request parked or was taken back.
        Phase 2's steps, through the same helpers (`_allocate_admitted_prefill`,
        `_finish_prefill_admission`, `_confirm_remote_load_after_alloc`,
        `_drop_state_leg_of_kv_load`); what differs is that a result that would
        prefill locally (a refused load) is undone instead.
        """
        state = self._early_load
        prev_hit = seq.prefix_cache_hit_tokens
        allocated = self._allocate_admitted_prefill(
            seq, hbm_probe, hbm_probe.num_cached_blocks
        )
        if allocated is None:
            state.skip(seq.id, "state_unverified")
            state.retry_at[seq.id] = state.tick + self._EARLY_LOAD_RETRY_TICKS
            return None
        if not allocated:
            seq.prefix_cache_hit_tokens = prev_hit
            return False
        self._finish_prefill_admission(seq)
        parks = self._confirm_remote_load_after_alloc(
            seq, needs_remote_load or seq.replay_kv_load
        )
        oj = seq.offload_joint
        if parks:
            if not self._drop_state_leg_of_kv_load(seq):
                self._early_load_take_back(seq, prev_hit, cancel_state=False)
                return True
        elif oj.boundary_tokens or oj.load_hash == -1:
            # Nothing to wait for, or a joint boundary Phase 2 resolves by
            # prefilling: this request prefills locally, at its turn.
            self._early_load_take_back(seq, prev_hit)
            return True
        # else: a state-only load, which parks like a KV load (as in Phase 2).
        # Stays where it is in `waiting`.
        self._park_for_remote_load(seq, deque())
        self._inflight_prefix_wait.pop(seq.id, None)
        state.note_submitted(seq)
        state.retry_at.pop(seq.id, None)
        return True

    def _take_back_admission(
        self, seq: Sequence, *, cancel_state: bool = False
    ) -> None:
        """Undo `allocate` and the connector's notification of it
        (`_finish_prefill_admission`) for a request that does not go ahead this
        tick. The connector forgets what the allocation armed -- a pending
        load, a save frontier, a producer's queued block ids -- before the
        blocks are freed, so nothing it dispatches names them."""
        if self.kv_connector is not None:
            self.kv_connector.cancel_preadmission(seq)
        if cancel_state and seq.offload_joint.load_hash != -1:
            self.block_manager.cancel_state_load(seq)
        self.block_manager.deallocate(seq)

    def _early_load_take_back(
        self, seq: Sequence, prev_hit: int, *, cancel_state: bool = True
    ) -> None:
        """Undo an early admission that turned out not to park; the request is
        back in `waiting` exactly as unadmitted, and is not tried again."""
        self._take_back_admission(seq, cancel_state=cancel_state)
        seq.prefix_cache_hit_tokens = prev_hit
        state = self._early_load
        state.settled.add(seq.id)
        state.skip(seq.id, "taken_back")

    def _park_for_remote_load(
        self, seq: Sequence, skipped_waiting_requests: deque[Sequence]
    ) -> None:
        skipped_waiting_requests.append(seq)
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        self._count_inflight_load(seq)

    def _count_inflight_load(self, seq: Sequence) -> None:
        if not getattr(seq, "_counted_as_inflight_load", False):
            if metrics := getattr(self, "metrics", None):
                metrics.start_kv_wait(seq)
            self._num_parked_remote_kv += 1
            seq._counted_as_inflight_load = True

    def _uncount_inflight_load(self, seq: Sequence) -> None:
        if getattr(seq, "_counted_as_inflight_load", False):
            # Normal completions already closed the timer when worker quorum
            # arrived. Abort/rejection must also release its bookkeeping.
            if metrics := getattr(self, "metrics", None):
                metrics.finish_kv_wait(seq.id, succeeded=False)
            self._num_parked_remote_kv -= 1
            seq._counted_as_inflight_load = False

    def _adjust_prefill_chunk_after_alloc(self, seq: Sequence, chunk: int) -> int:
        if self.kv_connector is not None and hasattr(
            self.kv_connector, "adjust_prefill_chunk_after_alloc"
        ):
            return self.kv_connector.adjust_prefill_chunk_after_alloc(seq, chunk)
        return chunk

    def owes_output(self) -> bool:
        """Whether a held request (deferred `_inflight_token_block`) waits for
        output the runner still owes. A step that forwards nothing returns no
        deferred output, so the engine flushes the runner's instead
        (`flush_owed_output`). Never under PP, whose holds the head releases.
        """
        return self.is_deferred_out and bool(self._inflight_token_block)

    def _settle_deferred_holds(
        self,
        fwd_output: ScheduledBatchOutput,
        new_holds: list[int],
        prefill_ids: set[int],
        running_by_id: dict[int, Sequence],
        finished_seqs: list[Sequence],
        flushed_nothing: bool,
    ) -> None:
        """Deferred output only (PP holds are the head's): end the holds
        whose output landed with `fwd_output` or whose request ended, then add
        this step's.

        A seq is held when its in-flight tokens already reach its output
        budget, `landed + 1 >= max_tokens`: each forward yields at least one
        token (a verify step possibly more), so the bound is conservative and
        the seq finishes when they land. Decoded seqs come from postprocess
        (`new_holds`); a final prefill chunk is checked here, so a P/D
        producer's handoff request (`max_tokens` 1) is held for its T0.
        """
        held = self._inflight_token_block
        if held:
            if flushed_nothing:
                # The runner owed nothing, so nothing held is in flight: a
                # hold without its output would otherwise never end.
                logger.warning(
                    "Dropping %d in-flight hold(s) with no output owed: %s",
                    len(held),
                    sorted(held)[:8],
                )
                held.clear()
            else:
                landed = [sid for sid in held if fwd_output.get_idx(sid) is not None]
                if landed:
                    held.difference_update(landed)
        for req_id in prefill_ids:
            seq = running_by_id.get(req_id)
            if (
                seq is not None
                and seq.status == SequenceStatus.RUNNING
                and not seq.is_partial_prefill
                and seq.num_placeholder_tokens > 0
                and seq.num_completion_tokens - seq.num_placeholder_tokens + 1
                >= seq.max_tokens
            ):
                held.add(req_id)
        if new_holds:
            held.update(new_holds)
        if held:
            for seq in finished_seqs:
                held.discard(seq.id)

    def _is_preemptable(self, seq: Sequence) -> bool:
        # A deferred hold is still in flight: preempting would strip its
        # placeholder while the forward that fills it has already run. (Under
        # PP the in-flight set is checked by each caller, as before.)
        if self.is_deferred_out and seq.id in self._inflight_token_block:
            return False
        return not self._connector_should_defer_free(seq)

    def _preempt_one_running(self, current: Sequence) -> bool:
        """Reclaim a running tail or a newer settled waiting KV owner."""
        for index in range(len(self.running) - 1, -1, -1):
            candidate = self.running[index]
            if not self._is_preemptable(candidate):
                continue
            if self.enable_mixed_prefill_decode and self._preempt_waiting_kv_owner(
                candidate
            ):
                return True
            del self.running[index]
            reclaimed = self.preempt(candidate)
            assert reclaimed, "the selected running victim became pinned"
            return True
        # With no running victim, compare against the decode that would
        # otherwise preempt itself. An older waiting owner must survive it.
        return self.enable_mixed_prefill_decode and self._preempt_waiting_kv_owner(
            current
        )

    def _preempt_waiting_kv_owner(self, candidate: Sequence) -> bool:
        """Reclaim a settled waiter only before an equally old or older victim."""
        offload = self._connector_flag("is_offload")
        # Completion prioritization can reorder waiting. Arrival time still
        # defines age; equal timestamps retain the waiting-tail preference.
        owners = sorted(self.waiting, key=lambda seq: seq.arrive_time)
        for seq in reversed(owners):
            if seq.arrive_time < candidate.arrive_time:
                break
            settled = seq.status == SequenceStatus.WAITING and (
                offload and self._is_offload_prefill_resume(seq)
            )
            received = (
                not offload
                and seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
                and self._has_req_id(self.finished_recving_kv_req_ids, seq.id)
            )
            if (
                not (settled or received)
                or not seq.block_table
                or seq.id in self._inflight_token_block
                or not self._is_preemptable(seq)
                # a drain holds a landed remote-KV receive: do not resolve or
                # start it here (a settled offload owner only frees its blocks)
                or (received and self._held_back(seq))
            ):
                continue
            index = self.waiting.index(seq)
            del self.waiting[index]
            if received:
                # Preserve the producer's real T0 and let preempt strip only
                # unverified drafts, just as for an admitted first decode.
                resolved = self._resolve_waiting_remote_kv(seq, self.waiting)
                if resolved is not True:
                    if resolved is False:
                        self.waiting.insert(index, seq)
                    continue
                self._schedule_first_decode_after_remote_kv(seq)
                self.running.pop()
            # Resolving a completed receive starts no send/save, so it cannot
            # pin the owner selected above. Call outside assert (python -O).
            reclaimed = self.preempt(seq)
            assert reclaimed, "the selected waiting KV owner became pinned"
            self._uncount_inflight_load(seq)
            self._early_load.note_gone(seq.id)
            return True
        return False

    def preempt_running(self) -> int:
        """Preempt every running sequence ahead of a KV change; return how many.

        Each recomputes its prompt and tokens once scheduled again, except an
        image decode leg whose media its prefill kept: that one is finished
        when it is next admitted, as it has nothing to recompute from. Raises,
        preempting none, while one's blocks are still in use: remote KV loading
        for a parked request, a KV connector holding the sequence, or its token
        in flight through the pipeline. ``preempt()`` refuses nothing else, so
        the loop does not stop part-way.
        """
        if self._num_parked_remote_kv:
            raise RuntimeError(
                f"cannot preempt while {self._num_parked_remote_kv} request(s) "
                f"wait for remote KV"
            )
        held = [
            seq.id
            for seq in self.running
            if not self._is_preemptable(seq) or seq.id in self._inflight_token_block
        ]
        if held:
            raise RuntimeError(
                f"cannot preempt {len(held)} running sequence(s) whose KV a "
                f"connector holds or whose token is in the pipeline: {held[:8]}"
            )
        preempted = 0
        while self.running:
            if not self._preempt_one_running(self.running[-1]):
                raise RuntimeError(
                    f"{len(self.running)} running sequence(s) could not be preempted"
                )
            preempted += 1
        return preempted

    def preempt(self, seq: Sequence) -> bool:
        if not self._is_preemptable(seq):
            return False
        self.total_preemptions += 1
        # Routing credit describes the old allocation, which is surrendered.
        # A new admission must recheck HBM and tier availability.
        seq.dp_est_cached_tokens = 0
        seq.status = SequenceStatus.WAITING
        # Strip the placeholder tokens postprocess appended, so the recompute
        # restarts from real context only.
        #
        # Deferred output appends its placeholder on every decode step, not
        # only under speculation: it is on unless PP turns it off, so a plain
        # TP-only engine takes that path for every running
        # sequence. The placeholder is `eos_token_id`, and postprocess
        # overwrites it in place one step later -- a step this sequence will
        # never reach, because it is being preempted now. Left in place it
        # stops being a placeholder: the recompute prefills a context ending in
        # `<|endoftext|>` and the model duly starts a new document, and the
        # same token is handed back to the caller as generated output. With
        # `ignore_eos=False` the request just stops there, which reads as a
        # coherent answer that ends before it answers anything.
        #
        # `num_placeholder_tokens` is the only width that describes what is
        # actually there: postprocess records exactly what it appended, which
        # differs between output modes. Re-deriving it
        # here as `mtp_k + num_rejected` agrees only when deferred output is
        # off AND nothing was rejected -- on a TP-only MTP engine it leaves one
        # `eos_token_id` behind (the case above), and with `num_rejected = r`
        # it deletes `2r - 1` real tokens and their logprobs instead.
        strip = seq.num_placeholder_tokens
        # A truncating stop can move `num_tokens` back over the placeholders
        # (postprocess only rewrites the count, not the arrays), so bound the
        # deletion by what is present and by the prompt, which is never a
        # placeholder. Without this, `del token_ids[-strip:]` on an oversized
        # `strip` clears the whole list and drives `num_completion_tokens`
        # negative.
        strip = min(
            strip,
            len(seq.output_tokens),
            max(0, seq.num_tokens - seq.num_prompt_tokens),
        )
        if strip > 0:
            del seq.token_ids[-strip:]
            del seq.output_tokens[-strip:]
            seq.num_tokens -= strip
            # Probabilities contain committed tokens only, never placeholders.
        seq.num_rejected = 0
        seq.num_bonus_tokens = 0
        seq.num_placeholder_tokens = 0
        seq.spec_token_ids = np.array([], dtype=np.int32)
        seq.is_first_decode = False
        if seq.is_partial_prefill:
            seq.is_partial_prefill = False
            self._partial_prefill_count -= 1
        # This free runs no `request_finished`; drop any stall-escaped save
        # tracker now so the connector's save loop cannot later read these
        # surrendered blocks (the mutator half of `should_defer_free`'s escape).
        self._connector_release_stalled_save(seq)
        self.block_manager.deallocate(seq)
        pos = self._behind_settled_resumes()
        self.waiting.insert(pos, seq)
        if self.pd_admission is not None:
            # A ready request preempted before its first batch has discarded
            # its received KV; its subsequent replay is no longer a PD load.
            self.pd_admission.release(seq)
        return True

    def _settle_prefill_chunks(
        self,
        prefill_seqs: Iterable[Sequence],
        num_scheduled_tokens: list[int],
        num_cached_tokens: list[int],
    ) -> tuple[list[bool], list[int] | None]:
        """Per-chunk bookkeeping every batch carrying prefill rows owes.

        Both pure and mixed batches call this after admission has settled
        checkpoint cuts and before snapshotting final-chunk markers.

        All three lists are positionally aligned and cover the prefill rows
        only. The caller passes the leading prefill slice of a mixed batch;
        decode rows do not need chunk-final markers or midstep checkpoints.
        This method does not advance token cursors.

        Returns `(is_final_chunk, next_token_ids)` for the batch to carry.
        """
        # Freeze, per seq, whether this chunk is the last one this prefill
        # owes. Uses the pre-advance offsets so it is correct whether or not
        # schedule-time advancement runs afterwards.
        #
        # Measured against `num_tokens`, for the same reason `next_token_ids`
        # below is: a seq re-admitted after `preempt` re-forwards the tokens it
        # had already generated, so its prefill runs past the prompt boundary.
        # Ending it at `num_prompt_tokens` would call a middle chunk final and
        # leave the rest of the context with no KV -- the sequence would then
        # decode against blocks still holding the text of whichever request
        # owned them last, and carry on writing that request's answer. Equal to
        # `num_prompt_tokens` on a first admission, which is every seq that was
        # never preempted.
        is_final_chunk = [
            (num_cached_tokens[i] + int(num_scheduled_tokens[i])) >= seq.num_tokens
            for i, seq in enumerate(prefill_seqs)
        ]

        next_token_ids = None
        if self.drafter_needs_next_token:
            next_token_ids = []
            for i, seq in enumerate(prefill_seqs):
                end = num_cached_tokens[i] + int(num_scheduled_tokens[i])
                next_token_ids.append(
                    -1 if end >= seq.num_tokens else int(seq.token_ids[end])
                )

        return is_final_chunk, next_token_ids

    def _advance_prefill_on_schedule(
        self,
        prefill_seqs: list[Sequence],
        num_scheduled_tokens: list[int],
        is_final_chunk: list[bool],
    ) -> None:
        """Advance chunked-prefill progress at schedule time (pipeline-parallel).

        Applies the num_cached_tokens / is_partial_prefill bookkeeping that
        postprocess() otherwise does, so the head can schedule the next chunk
        before this one's output returns. Hash registration is NOT done here — it
        stays in postprocess where the forward has computed the KV.
        """
        for i, seq in enumerate(prefill_seqs):
            seq.num_cached_tokens += int(num_scheduled_tokens[i])
            now_partial = not is_final_chunk[i]
            if now_partial != seq.is_partial_prefill:
                self._partial_prefill_count += 1 if now_partial else -1
                seq.is_partial_prefill = now_partial

    @staticmethod
    def _pp_inflight_req_ids(batch: ScheduledBatch):
        """Req_ids that will produce a not-yet-appended token in this batch.

        A whole decode batch, or the final chunk of a chunked prefill, yields a
        token the head has not appended yet. mark_pp_inflight() and
        release_pp_inflight() MUST use this same predicate so every add() has a
        matching discard(); a seq spanning two batches (middle then final chunk)
        is only blocked/released by its final-chunk batch.

        Rows are `[prefill | decode]`: every decode row yields a token, a
        prefill row only on its final chunk. A mixed batch's middle-chunk
        prefill rows are NOT in flight here -- releasing one with this batch
        would unblock it while its final chunk's token is still in flight.
        """
        final = batch.is_final_chunk
        if batch.total_seqs_num_decode > 0:
            n_prefill = batch.total_seqs_num_prefill
            if n_prefill:
                for i, req_id in enumerate(batch.req_ids):
                    if i >= n_prefill or (final is not None and final[i]):
                        yield req_id
            else:
                yield from batch.req_ids
        elif final is not None:
            for i, req_id in enumerate(batch.req_ids):
                if final[i]:
                    yield req_id

    def mark_pp_inflight(self, batch: ScheduledBatch) -> None:
        """Head: block re-scheduling of seqs whose token is now in flight.

        Blocking them until release_pp_inflight() prevents decoding against a
        stale token while the pipeline is filled.
        """
        for req_id in self._pp_inflight_req_ids(batch):
            self._inflight_token_block.add(req_id)

    def release_pp_inflight(self, batch: ScheduledBatch) -> None:
        """Head: release seqs blocked by mark_pp_inflight after postprocess.

        Discards exactly the set mark_pp_inflight() added (see
        _pp_inflight_req_ids) so a middle-chunk batch cannot clear a block that a
        later final-chunk batch set for the same seq.
        """
        for req_id in self._pp_inflight_req_ids(batch):
            self._inflight_token_block.discard(req_id)

    def _batch_seq_lookup(self, seqs: Iterable[Sequence] | None) -> dict[int, Sequence]:
        """Look up batch seqs directly; falls back to ``running`` if None."""
        if seqs is not None:
            return {seq.id: seq for seq in seqs}
        return {seq.id: seq for seq in self.running}

    def register_prefill_hashes(
        self, batch: ScheduledBatch, seqs: Iterable[Sequence] | None = None
    ) -> None:
        """Hash blocks for middle chunked-prefill chunks that skip postprocess.

        Prefill rows only. A batch reaches here only when it produces no
        output, which a mixed batch never does (its decode rows always do), but
        a decode row's tokens are not a prompt chunk and must not be hashed
        whatever the caller."""
        # Before any bail-out or hashing that can raise, so no seq of this
        # batch (preempted, or after a failing one) is held forever.
        for req_id in self._checkpoint_holds_owned_by(batch):
            del self._checkpoint_holds[req_id]
        if not self.block_manager.enable_prefix_caching:
            return
        if batch.is_final_chunk is None:
            return
        seq_by_id = self._batch_seq_lookup(seqs)
        for i, req_id in enumerate(batch.req_ids[: batch.total_seqs_num_prefill]):
            seq = seq_by_id.get(req_id)
            if seq is None or not seq.block_table:
                logger.warning(
                    "register_prefill_hashes: seq %s unavailable "
                    "(possible preemption leak under PP)",
                    req_id,
                )
                continue
            chunk = int(batch.num_scheduled_tokens[i])
            start_tokens = int(batch.num_cached_tokens[i])
            self.block_manager.hash_blocks(
                seq,
                chunk,
                start_tokens=start_tokens,
                replay_until=_scheduled_replay_until(batch, i),
            )

    def carries_held_checkpoint(self, batch: ScheduledBatch) -> bool:
        """Whether `batch` carries the chunk a held seq waits on.

        If so, its prefix hashes must be filed now rather than deferred: a held
        seq is out of the prefill scan until then and would stall.
        """
        return bool(self._checkpoint_holds_owned_by(batch))

    def _checkpoint_holds_owned_by(self, batch: ScheduledBatch) -> list[int]:
        """Held seqs whose held chunk is in `batch`; an earlier chunk of the
        same seq, still in flight, must not release the hold."""
        if not self._checkpoint_holds:
            return []
        return [
            req_id
            for i, req_id in enumerate(batch.req_ids)
            if req_id in self._checkpoint_holds
            and int(batch.num_cached_tokens[i]) + int(batch.num_scheduled_tokens[i])
            >= self._checkpoint_holds[req_id]
        ]

    def postprocess(
        self,
        seqs: list[Sequence],
        fwd_output: ScheduledBatchOutput,
        stream_output_queue=None,
        batch: ScheduledBatch = None,
    ) -> list[Sequence]:
        """Process model outputs: update tokens, check stop conditions, free blocks.

        Also updates num_cached_tokens for prefill seqs and tracks which seqs
        are still mid-prefill (partial chunks) so their sampled tokens can be
        discarded.
        """
        # Remember which seqs were already in the middle of chunked prefill
        # before this postprocess call mutates seq.is_partial_prefill below.
        #
        # In deferred-output mode, fwd_output.token_ids is one step late. If a
        # seq finishes its final prompt chunk in this call, the token we see
        # here is still from the previous partial chunk, not the real first
        # generated token. Keep the old partial state so we can drop that stale
        # token later in this loop.
        prev_partial_ids: set[int] = set()
        # Middle-chunk req_ids whose sampled token must be dropped, frozen from
        # batch.is_final_chunk (a later schedule() may have already flipped the
        # live seq.is_partial_prefill while this batch was in flight).
        pp_middle_chunk_ids: set[int] = set()
        running_by_id = {seq.id: seq for seq in self.running} if batch else {}
        if batch is not None:
            for request_id, data in getattr(batch, "multimodal_data", {}).items():
                seq = running_by_id.get(request_id)
                if seq is not None and "embedding_spans" in data:
                    seq.multimodal_cache_ready = True
        num_prefill = int(getattr(batch, "total_seqs_num_prefill", 0))
        prefill_ids = set(batch.req_ids[:num_prefill]) if num_prefill else set()
        # `seqs` is the batch just run (empty for a DP dummy); `batch` may be None.
        ran_ids = {seq.id for seq in seqs}
        if self._connector_flag("is_offload") and num_prefill:
            for req_id in batch.req_ids[:num_prefill]:
                seq = running_by_id.get(req_id)
                if seq is not None and seq.has_per_req_cache:
                    # StateTransfer.copy runs inside this prefill forward. Mark
                    # the live destination ready only after that forward has
                    # returned, before connector metadata for a later batch.
                    seq._state_initialized_after_alloc = True
        if batch is not None and self.advance_on_schedule:
            # Progress already advanced at schedule time; publish prefix-cache
            # hashes at the chunk's pre-advance offset and record non-final chunks.
            # See _batch_seq_lookup: seq may have left running.
            seq_by_id = self._batch_seq_lookup(seqs)
            final = batch.is_final_chunk
            # Before the loop; see register_prefill_hashes.
            for req_id in self._checkpoint_holds_owned_by(batch):
                del self._checkpoint_holds[req_id]
            # Prefill rows only: a mixed batch is `[prefill | decode]` and pads
            # `is_final_chunk` with False for its decode rows, which would
            # otherwise read as middle chunks and lose their sampled token.
            for i, req_id in enumerate(batch.req_ids[:num_prefill]):
                seq = seq_by_id.get(req_id)
                if seq is None or final is None or not seq.block_table:
                    continue
                is_final = final[i]
                chunk = int(batch.num_scheduled_tokens[i])
                start_tokens = int(batch.num_cached_tokens[i])
                self.block_manager.hash_blocks(
                    seq,
                    chunk,
                    start_tokens=start_tokens,
                    replay_until=_scheduled_replay_until(batch, i),
                )
                if not is_final:
                    pp_middle_chunk_ids.add(req_id)
                else:
                    # Every row here is a prefill row, so a final chunk is a
                    # completed prefill whatever the batch's decode count.
                    self._note_prefill_complete(seq)
        elif batch is not None:
            for i, req_id in enumerate(batch.req_ids):
                seq = running_by_id.get(req_id)
                if seq is None or seq.type != SequenceType.PREFILL:
                    continue
                if seq.is_partial_prefill:
                    prev_partial_ids.add(seq.id)
                chunk = int(batch.num_scheduled_tokens[i])
                # Register prefix-cache hashes for blocks the prefill step
                # just finalized BEFORE advancing num_cached_tokens. Deferred
                # from BlockManager.allocate() so a hash is only published
                # once the block's KV has been computed by the forward —
                # correct under chunked-prefill where one block may span
                # multiple steps (hash_blocks clips to fully-filled blocks).
                self.block_manager.hash_blocks(
                    seq, chunk, replay_until=_scheduled_replay_until(batch, i)
                )
                seq.num_cached_tokens += chunk
                # Ask the scheduler what it decided rather than re-deriving it
                # from lengths here. It froze `is_final_chunk` at pre-advance
                # offsets, against the whole admitted length -- which for a
                # preempted seq runs past the prompt. By the time this runs
                # `num_tokens` may already have grown by this step's sampled
                # token, so no comparison against it is safe either. The length
                # fallback is for callers that hand a batch without the field;
                # the scheduler always sets it.
                final = getattr(batch, "is_final_chunk", None)
                if final is not None:
                    now_partial = not final[i]
                else:
                    now_partial = seq.num_cached_tokens < seq.num_prompt_tokens
                if now_partial != seq.is_partial_prefill:
                    self._partial_prefill_count += 1 if now_partial else -1
                    seq.is_partial_prefill = now_partial
                if not now_partial:
                    self._note_prefill_complete(seq)

        prev_token_ids = fwd_output.token_ids
        draft_token_ids = fwd_output.draft_token_ids
        is_deferred_out = fwd_output.is_deferred_out
        token_logprobs = fwd_output.logprobs
        # update token_ids with the actual sampled token ids

        finished_seqs = []
        stream_outputs = []
        num_new_generation_tokens = 0
        # Deferred: decoded seqs whose in-flight tokens reach their output
        # budget (`_inflight_token_block`), held once this step's landed
        # holds are released below.
        new_holds: list[int] = []

        need_placeholder = is_deferred_out or self.use_spec
        # Drafts occupy trailing slots only on an engine that verifies them; a
        # drafting-only engine's tokens are all real. Undeferred, `num_rejected`
        # alone names the tail.
        num_placeholder_width = self.mtp_k if (self.use_spec and is_deferred_out) else 0
        # Up to `mtp_k` accepted drafts plus one bonus (or, deferred without
        # spec, the one-step lag slot).
        num_placeholder = self.mtp_k + 1

        # Once a step, not once a sequence: the per-sequence f-string below
        # would be built every step whether or not DEBUG is on.
        debug = logger.isEnabledFor(logging.DEBUG)
        for seq in self.running:
            error = fwd_output.constraint_errors.get(seq.id)
            if error is not None:
                logger.error(
                    "Structured decoding failed for request %s: %s", seq.id, error
                )
                self._mark_finished(
                    seq,
                    "structured_output_error",
                    seq.num_tokens - seq.num_placeholder_tokens,
                )
                finished_seqs.append(seq)
                if stream_output_queue is not None:
                    stream_outputs.append(
                        (
                            seq.id,
                            RequestOutput(
                                request_id=seq.id,
                                output_tokens=[],
                                finished=True,
                                finish_reason="structured_output_error",
                            ),
                        )
                    )
                continue
            # Cancellation does not require sampled output. Middle prefill
            # chunks and the first deferred step may have none; waiting for
            # one keeps an aborted request alive without advancing its tokens.
            if seq.status == SequenceStatus.ABORTED:
                self._mark_finished(
                    seq, "aborted", seq.num_tokens - seq.num_placeholder_tokens
                )
                finished_seqs.append(seq)
                continue
            # Update the running status
            idx = fwd_output.get_idx(seq.id)
            if idx is None:
                if (
                    is_deferred_out
                    and seq.id in ran_ids
                    and seq.id not in prefill_ids
                    and seq.num_completion_tokens - seq.num_placeholder_tokens + 1
                    >= seq.max_tokens
                ):
                    # A decode that ran this step with nothing landing for it
                    # (it sat out the step before): the budget rule as for a
                    # final prefill chunk (`_settle_deferred_holds`).
                    new_holds.append(seq.id)
                continue
            # An immediate preempt/resume can retain the same request ID in
            # the runner's deferred output. That result belongs to execution
            # before this prefill and must not advance the replayed request.
            if is_deferred_out and seq.id in prefill_ids:
                continue
            # Partial prefill: KV written but prefill not complete — discard
            # the sampled token. Prefix hashes are also deferred since
            # num_tokens < num_prompt_tokens until the prompt finishes.
            #
            # Under schedule-time advancement seq.is_partial_prefill reflects a
            # possibly-later schedule() and cannot gate THIS batch's output;
            # use the frozen middle-chunk set instead.
            if self.advance_on_schedule:
                if seq.id in pp_middle_chunk_ids:
                    continue
            elif seq.is_partial_prefill:
                continue
            # With deferred output, a token visible after a normal chunked-
            # prefill step belongs to the previous partial chunk and must be
            # dropped. An offload handoff is different: parking removes the
            # request from at least one intervening model-runner batch, which
            # already discards its deferred partial output. The first output
            # after the request resumes is fresh and must be kept.
            if is_deferred_out and seq.id in prev_partial_ids:
                continue
            # Register prefix-cache hashes for blocks the prefill step just
            # finalized. Deferred from BlockManager.allocate() so a hash is
            # only published after the block's KV has actually been computed
            # by the forward — keeps the block manager correct under chunked
            # prefill where one block may span multiple steps. Must run before
            # any seq state update so num_cached_tokens and block_table still
            # reflect the pre-step view.
            #
            # Gate is `not prefix_hashes_published`, not `seq.type ==
            # PREFILL`: ModelRunner runs in deferred-output mode by default
            # (tokenIDProcessor.is_deferred_out), so the prefill step's
            # postprocess sees idx=None and skips this seq (above). By the
            # time the prefill output surfaces, the next step's schedule has
            # already flipped seq.type to DECODE — the old PREFILL gate never
            # fires and the content index stays empty for prompt blocks (HBM
            # prefix cache silently dead). The flag gate fires once per seq
            # at the first postprocess with idx.
            #
            # `num_new` subtracts `num_placeholder` when deferred-output is
            # active: those slots are filled with the real prefill output
            # later in this loop, so they're not part of the prompt hash
            # chain — leaving them in would mint a stale partial-block hash.
            if not seq.prefix_hashes_published:
                # INFO, not DEBUG: `getLogger()` pins both the logger and its
                # handler at INFO on purpose (a DEBUG logger feeding an INFO
                # handler still builds a LogRecord per call -- 10.4% of the API
                # server's CPU at c=2048), so `logger.debug` is never emitted
                # anywhere in ATOM. Once per sequence, the same cadence as the
                # per-request lines the disagg path already logs.
                logger.info(
                    "[prefix-publish] seq %s: batch_is_none=%s pending_start=%d "
                    "cached=%d tokens=%d blocks=%d hashed_before=%d",
                    seq.id,
                    batch is None,
                    seq.pending_hash_start,
                    seq.num_cached_tokens,
                    seq.num_tokens,
                    len(seq.block_table),
                    seq.num_hashed_tokens,
                )
                if batch is None:
                    if seq.pending_hash_start >= 0:
                        # Rapidserve: prefill ran in the other process and
                        # the batch completion already advanced
                        # `num_cached_tokens` past what it computed, so the
                        # default offset points at the END of the prompt and
                        # the range collapses. Publish the range prefill
                        # actually filled instead — from the prefix-cache hit
                        # it was handed, up to the whole prompt.
                        _start = seq.pending_hash_start
                        _num_new = seq.num_cached_tokens - _start
                        self.block_manager.hash_blocks(
                            seq, max(0, _num_new), start_tokens=_start
                        )
                        seq.pending_hash_start = -1
                        # `hash_blocks` sets `num_hashed_tokens` only on the
                        # path that actually publishes, so this is the readout
                        # that separates "published" from "returned early" --
                        # the four numbers above say which term collapsed the
                        # range.
                        logger.info(
                            "[prefix-publish] seq %s: published start=%d "
                            "num_new=%d hashed_after=%d",
                            seq.id,
                            _start,
                            _num_new,
                            seq.num_hashed_tokens,
                        )
                    else:
                        _num_new = seq.num_tokens - seq.num_cached_tokens
                        if need_placeholder:
                            _num_new -= num_placeholder
                        self.block_manager.hash_blocks(seq, max(0, _num_new))
                    # No batch, so no final-chunk fact: the first sampled
                    # output is the only proof the prompt prefill completed.
                    self._note_prefill_complete(seq)
                seq.prefix_hashes_published = True
            token_ids = prev_token_ids[idx]
            num_new_token = len(token_ids)
            # Over the forward's own tokens only: a P/D consumer's T0 joins
            # `new_tokens` below but was counted when it was appended.
            if seq.required_channel is not None:
                seq.required_channel_state = seq.required_channel.advance(
                    seq.required_channel_state, token_ids
                )
            token_logprob = None
            if token_logprobs is not None and seq.return_logprobs:
                token_logprob = token_logprobs.get(seq.id)

            # Check before mutating tokens. A malformed payload must terminate
            # only its request, never escape into the engine's main loop.
            if seq.return_logprobs and (
                getattr(seq, "_injected_t0", None) is not None
                or len(token_logprob or ()) != num_new_token
            ):
                logger.error("Missing or misaligned logprobs for request %s", seq.id)
                self._mark_finished(
                    seq, "logprob_error", seq.num_tokens - seq.num_placeholder_tokens
                )
                finished_seqs.append(seq)
                if stream_output_queue is not None:
                    stream_outputs.append(
                        (
                            seq.id,
                            RequestOutput(
                                request_id=seq.id,
                                output_tokens=[],
                                finished=True,
                                finish_reason="logprob_error",
                            ),
                        )
                    )
                continue

            # In-place overwrite only when placeholders already exist.
            if is_deferred_out or (self.use_spec and seq.num_placeholder_tokens > 0):
                # int() casts strip the np.int32 wrapper coming out of
                # fwd_output's np.ndarray indexing. Without these, the values
                # propagate into seq.num_rejected / seq.num_bonus_tokens, then
                # into seq.num_tokens via `preempt()`'s `-= mtp_k + num_rejected`,
                # contaminating downstream logs and arithmetic with np.int32.
                num_rejected = int(fwd_output.num_rejected[idx])
                num_bonus = int(fwd_output.num_bonus[idx])
                # Deferred: two runs outstanding, this step's starts `mtp_k`
                # further back. Undeferred: only one.
                offset = (
                    self.mtp_k
                    if (is_deferred_out and (num_new_token + num_rejected) != 1)
                    else 0
                )
                # Align stats with vLLM: only count steps that actually ran
                # speculation (drafts proposed and validated). Skip the
                # prefill-only step where no draft tokens were scored against
                # the target — vLLM gates this via
                # `if scheduled_spec_token_ids and generated_token_ids`.
                if (
                    self.engine_stats.spec_enabled
                    and num_new_token > 0
                    and (num_new_token + num_rejected) > 1
                ):
                    self.engine_stats.update_spec(num_new_token)
                seq.num_rejected = num_rejected
                seq.num_bonus_tokens = num_bonus
                # DSpark Phase 2: stash this step's scheduler-chosen ell on the
                # seq so the NEXT decode schedule can size its verification to
                # ell+1. Keyed by req_id (order-safe). Missing -> leave default
                # (mtp_k), so a request never gets under-verified.
                if fwd_output.dspark_ell is not None:
                    ell_r = fwd_output.dspark_ell.get(seq.id)
                    if ell_r is not None:
                        seq.dspark_next_ell = int(ell_r)
                required_placeholders = num_placeholder + offset
                missing_placeholders = required_placeholders - len(seq.output_tokens)
                if missing_placeholders > 0:
                    logger.warning(
                        "Repairing missing deferred-output placeholders for seq %s: "
                        "required=%d, available=%d",
                        seq.id,
                        required_placeholders,
                        len(seq.output_tokens),
                    )
                    for _ in range(missing_placeholders):
                        seq.append_token(self.eos_token_id)
                for i, el in enumerate(token_ids):
                    seq.token_ids[-required_placeholders + i] = el
                    seq.output_tokens[-required_placeholders + i] = el
                # What the write did NOT consume of the window it was given.
                # Those slots are still `eos_token_id`, so they are still
                # placeholders, and on a verify step there are always some: the
                # window is `mtp_k` wider than the run appended for it (the
                # `offset` above) and the step hands back `mtp_k - num_rejected
                # + 1` tokens for it. Recorded rather than left to `preempt` to
                # re-derive -- `num_placeholder_tokens` is the width it reads,
                # and until this line it named only the run appended below.
                # Measured steady state, deferred output and drafts every step:
                # the trailing `eos` run is `2 * mtp_k + 1` while the recorded
                # width was `mtp_k + 1 - num_rejected`, so a preemption left
                # `mtp_k + num_rejected` of them in the recomputed context.
                seq.num_placeholder_tokens = max(
                    0, required_placeholders - len(token_ids)
                )
            else:
                num_rejected = 0
                num_bonus = 0
                for token_id in token_ids:
                    seq.append_token(token_id)
            new_tokens = token_ids

            injected_t0 = getattr(seq, "_injected_t0", None)
            if injected_t0 is not None:
                new_tokens = [injected_t0] + list(new_tokens)
                seq._injected_t0 = None

            # `draft_token_ids` is None whenever the runner skipped propose(),
            # which a P/D producer does on every step: it never speculates, so
            # the consumer consumes T0 exactly once (KDA state would otherwise
            # advance twice). The seq is handed off rather than decoded here,
            # so it keeps its empty spec_token_ids and the consumer proposes
            # for itself.
            if self.mtp_k > 0 and draft_token_ids is not None:
                seq.spec_token_ids = draft_token_ids[idx]

            if seq.num_completion_tokens <= 3 and seq.kv_transfer_params:
                logger.debug(
                    "[PD-DECODE] seq %s: comp_tokens=%d, "
                    "new_token=%s, num_tokens=%d, blocks=%d",
                    seq.id,
                    seq.num_completion_tokens,
                    token_ids,
                    seq.num_tokens,
                    len(seq.block_table),
                )
            num_tokens = seq.num_tokens - num_placeholder_width - num_rejected
            leave_reason = None
            # MTP edge case: `rejection_sampler` does NOT inspect EOS — it
            # only compares draft vs target_argmax for acceptance. So when
            # the verified token is EOS the kernel still emits 1+ accepted
            # bonus tokens after EOS (often BOS, since the model naturally
            # starts a new sentence). Without truncating, those post-EOS
            # tokens leak into the detokenized output (e.g. "...6.<EOS><BOS>").
            # Empirically confirmed via DIAG: `token_ids=[EOS=1, BOS=0]`,
            # `eos_idx=0`, `num_new=2`, `num_rejected=0` for V4-Pro MTP-1.
            # Track the earliest stop position so `num_tokens` can drop the
            # spurious tail below.
            stop_at_idx: int | None = None
            # Check if sequence ends with any stop sequence
            for stop_seq in seq.stop_token_sequences:
                stop_len = len(stop_seq)
                if num_tokens >= stop_len:
                    is_stop = False
                    for i in range(num_new_token):
                        offset = num_tokens - i
                        if seq.token_ids[offset - stop_len : offset] == stop_seq:
                            is_stop = True
                            # `i` counts back from the last sampled token
                            # (i=0 = last). Truncate to include this stop
                            # sequence (drop everything after it).
                            stop_at_idx = num_new_token - 1 - i
                            break
                    if is_stop:
                        leave_reason = "stop_sequence"
                        break
            else:
                # Check the last token in the list for EOS
                if token_ids and not seq.ignore_eos and self.eos_token_id in token_ids:
                    leave_reason = "eos"
                    stop_at_idx = token_ids.index(self.eos_token_id)
                elif not seq.ignore_eos and any(
                    t in self.stop_token_ids for t in token_ids
                ):
                    stop_at_idx = next(
                        i for i, t in enumerate(token_ids) if t in self.stop_token_ids
                    )
                    leave_reason = f"stop_{token_ids[stop_at_idx]}"

            # ``num_tokens`` is the real post-verification length. One MTP
            # forward can accept multiple tokens, so the final batch can cross
            # max_tokens even though the request was below the cap when it was
            # scheduled. Select the earlier boundary between a natural stop
            # above and the output cap, then reuse the common truncation path
            # for both internal and client-visible tokens.
            completion_tokens = num_tokens - seq.num_prompt_tokens
            # Output budget left; only a seq at most one token short of its cap
            # takes the branch.
            room = seq.max_tokens - completion_tokens
            if room <= 0:
                overflow = -room
                # ``stop_at_idx`` indexes this step's model output, excluding
                # an injected P/D T0.  -1 therefore keeps T0 but no model
                # output; when the cap retains no tokens, -2 is the boundary
                # before T0.
                min_stop_at_idx = -1 - (1 if injected_t0 is not None else 0)
                max_stop_at_idx = max(min_stop_at_idx, num_new_token - 1 - overflow)
                if stop_at_idx is None or max_stop_at_idx < stop_at_idx:
                    stop_at_idx = max_stop_at_idx
                    leave_reason = "max_tokens"
            elif (
                room == 1
                and is_deferred_out
                and leave_reason is None
                and seq.id in ran_ids
            ):
                # Deferred and it ran this step: a forward yielding at least
                # one more token is in flight, which reaches the cap. A decode
                # now could only sample tokens it never emits, so it is held
                # until they land (`_inflight_token_block`).
                new_holds.append(seq.id)

            # Drop accepted-draft tokens past the stop position (MTP only —
            # for non-spec the sampler emits exactly 1 token so this is a
            # no-op).
            if stop_at_idx is not None and stop_at_idx < num_new_token - 1:
                num_tokens -= (num_new_token - 1) - stop_at_idx
                # The same truncation MUST apply to the EMITTED tokens, not just
                # the internal seq length. The client-visible text is built from
                # RequestOutput.output_tokens (an accumulation of `new_tokens`) by
                # generate_async / the streaming callback — NOT from
                # completion_token_ids (which the `seq.num_tokens` write above
                # governs). Without trimming `new_tokens` here, the post-stop
                # tokens the rejection sampler emits past EOS (it does not inspect
                # EOS) leak into the response: strict-match still finds the answer,
                # but flexible-extract's last-number picks up the leaked trailing
                # digit. `injected_t0` (if present) prepends one slot not counted
                # in stop_at_idx / num_new_token, so offset the cut by it.
                keep = stop_at_idx + 1 + (1 if injected_t0 is not None else 0)
                new_tokens = new_tokens[:keep]

            committed_logprobs = None
            if seq.return_logprobs:
                committed_logprobs = (token_logprob or [])[: len(new_tokens)]
                seq.logprobs.extend(item[0] for item in committed_logprobs)

            # Record TTFT from the finalized retained length, after rejected
            # speculative tokens and cap/stop overflow have been removed. A
            # terminal response with no completion tokens must keep TTFT zero.
            seq.num_finalized_tokens = num_tokens
            if num_tokens - seq.num_prompt_tokens >= 1 and seq.first_token_time == 0.0:
                seq.first_token_time = time.time()
                tracing.first_token(seq)

            # Counted here, not from `len(token_ids)` above: `new_tokens` is
            # what reaches RequestOutput, and it differs from the forward's
            # raw output in both directions — the truncation just above drops
            # accepted drafts past EOS/stop, and `injected_t0` prepends the
            # token the prefill process sampled. Counting the raw output made
            # the status line disagree with what the client received and with
            # `total_generation_tokens` below, which this same call derives
            # from the post-truncation length.
            num_new_generation_tokens += len(new_tokens)

            # Hash generated blocks. A deferred seq that ran has forwarded every
            # token, starting at the boundary; otherwise its slot holds the
            # forward that sampled these, whose last token is not forwarded yet.
            ran = is_deferred_out and seq.id in ran_ids
            self.block_manager.hash_decode_blocks(
                seq,
                num_tokens - (0 if ran else 1),
                next_forward_tokens=self._checkpoint_room(
                    seq, leave_reason is not None
                ),
                snapshot_step=0 if ran else num_new_token - 1,
            )

            if leave_reason is not None:
                # Publish transfer metadata before constructing the terminal
                # output. Aborts without sampled output use the same helper.
                self._mark_finished(seq, leave_reason, num_tokens)

            # Prepare stream output
            # A terminal event is required even when truncation leaves no
            # tokens (for example max_tokens <= 0). Async consumers wait for
            # this finished RequestOutput and would otherwise block forever.
            if stream_output_queue is not None and (
                new_tokens or leave_reason is not None
            ):
                output_tokens_list = (
                    list(new_tokens)
                    if isinstance(new_tokens, tuple)
                    else new_tokens.copy()
                )
                request_output = RequestOutput(
                    request_id=seq.id,
                    output_tokens=output_tokens_list,
                    logprobs=committed_logprobs,
                    finished=(leave_reason is not None),
                    finish_reason=leave_reason,
                    kv_transfer_params_output=getattr(
                        seq, "kv_transfer_params_output", None
                    ),
                    num_cached_tokens=getattr(seq, "prefix_cache_hit_tokens", 0),
                )

                if request_output.kv_transfer_params_output is not None:
                    logger.debug("KV transfer output present in stream output.")

                stream_outputs.append((seq.id, request_output))
                if debug:
                    logger.debug(
                        f"Scheduler: Created stream output for seq_id={seq.id}, "
                        f"tokens={new_tokens}, finished={leave_reason is not None}"
                    )

            if leave_reason is not None:
                # logger.info(
                #     f"Sequence {seq.id} finished with reason: {leave_reason}, {seq.token_ids[-8:]=}"
                # )
                finished_seqs.append(seq)

        if stream_output_queue is not None and stream_outputs:
            stream_output_queue.put_nowait(stream_outputs)

        if need_placeholder:
            # placeholder for the each decode step
            for seq in seqs:
                # Frozen chunk state under schedule-time advancement, as above.
                mid_prefill = (
                    seq.id in pp_middle_chunk_ids
                    if self.advance_on_schedule
                    else seq.is_partial_prefill
                )
                if seq.status == SequenceStatus.RUNNING and not mid_prefill:
                    # Clamped because `preempt()` strips exactly this many:
                    # `range()` on a negative width appends nothing, so storing
                    # one unclamped would claim placeholders that are not there.
                    if is_deferred_out:
                        num = max(0, num_placeholder - seq.num_rejected)
                    else:
                        # Refill the run to full width; deriving it from rejects
                        # overgrows it by `mtp_k` on a step that scored no drafts.
                        num = max(0, num_placeholder - seq.num_placeholder_tokens)
                    for _ in range(num):
                        seq.append_token(self.eos_token_id)
                    # Added to what the overwrite above left unconsumed, not
                    # replacing it: both runs are trailing `eos_token_id` and
                    # both are what `preempt` has to strip. `=` also undercounted
                    # a sequence that went two steps without a row -- nothing
                    # consumed the first run, and this one appends beyond it.
                    seq.num_placeholder_tokens += num
        if (
            is_deferred_out
            and self.holds_inflight_budget
            and (self._inflight_token_block or new_holds or prefill_ids)
        ):
            self._settle_deferred_holds(
                fwd_output,
                new_holds,
                prefill_ids,
                running_by_id,
                finished_seqs,
                flushed_nothing=batch is None and not seqs and not fwd_output.req_ids,
            )
        if self._producer_watch is not None:
            self._producer_watch.observe(self._inflight_token_block)
        for seq in finished_seqs:
            logger.debug("Freeing blocks for finished seq %s", seq.id)
            if seq.is_partial_prefill:
                seq.is_partial_prefill = False
                self._partial_prefill_count -= 1
            if self.kv_connector is not None:
                # `request_finished` already ran once, above, while the reason
                # was being settled -- it must not run again now that the claim
                # it takes is a side effect.
                if self._connector_should_defer_free(seq):
                    protected = self._connector_protected_block_ids(seq)
                    state_safe = (
                        not seq.has_per_req_cache
                        or self._connector_can_partially_deallocate_state(seq)
                    )
                    if protected is not None and state_safe:
                        # Early block release: only the save's exact source
                        # blocks stay pinned; everything else in this
                        # finished request's block_table -- decode blocks, an
                        # unaligned prompt tail, already-saved ranges -- frees
                        # now instead of waiting behind `deferred_free_blocks`.
                        before = len(seq.block_table)
                        # `state_safe` holds on this branch; restate it so the
                        # block manager's own fail-closed check stays armed.
                        self.block_manager.deallocate_partial(
                            seq, protected, per_request_state_safe=True
                        )
                        activate = getattr(
                            self.kv_connector, "activate_block_leases", None
                        )
                        if callable(activate):
                            activate(seq, protected)
                        released = before - len(protected)
                        record = getattr(
                            self.kv_connector, "record_early_release", None
                        )
                        if callable(record):
                            record(released)
                        logger.debug(
                            "Early-released %d/%d block(s) for seq %s; %d "
                            "still leased to an in-flight save.",
                            released,
                            before,
                            seq.id,
                            len(protected),
                        )
                    else:
                        logger.debug(
                            "Deferring block free for seq %s until every KV "
                            "owner releases it.",
                            seq.id,
                        )
                        # Stamp when the save was deferred so the reconciler
                        # can reclaim it if the completion report never
                        # arrives.
                        seq._deferred_save_at = time.monotonic()
                        self.deferred_free_blocks[seq.id] = seq
                else:
                    self.block_manager.deallocate(seq)
            else:
                self.block_manager.deallocate(seq)
            if self.pd_admission is not None:
                # A request aborted after promotion but before its first batch
                # never reaches `scheduled`, which would otherwise return this.
                self.pd_admission.release(seq)
            self.running.remove(seq)

        self.engine_stats.update_throughput(
            num_generation_tokens=num_new_generation_tokens
        )
        # Blocks this pass filled and released become visible to the pool's
        # backend (and through it to other engine ranks) here.
        # Demoted blocks became readable on this batch's device; publish them
        # now that the forward carrying their copies was issued.
        self.block_manager.kv.settle()
        self.block_manager.kv.flush()
        return finished_seqs

    def _mark_finished(self, seq, reason, num_tokens):
        tracing.finish(seq, reason=reason, num_tokens=num_tokens)
        # Set the reason before the connector decides whether to claim the
        # source blocks. This runs exactly once, including early cancellation
        # without sampled output and requests without a stream queue.
        seq.leave_reason = reason
        if self.kv_connector is not None:
            if self.stages_state_on_finish:
                # Before `request_finished`, which advertises the slot.
                self._stage_state_for_send(seq)
            callback = getattr(self.kv_connector, "request_finished", None)
            if callable(callback):
                callback(seq)
            if reason == "aborted":
                self._connector_abort_send(seq)
        seq.num_tokens = num_tokens
        seq.multimodal_data = None
        seq.status = SequenceStatus.FINISHED
        self.total_finished_requests += 1
        self.total_prompt_tokens += int(seq.num_prompt_tokens)
        self.total_generation_tokens += max(
            0, int(num_tokens) - int(seq.num_prompt_tokens)
        )

    def compute_detailed_aggregates(
        self,
        scheduled_batch: ScheduledBatch,
        seqs: dict[int, Sequence],
    ) -> None:
        """Attach detailed attention aggregates to *scheduled_batch* in place.

        Only the quadratic terms genuinely needed for a downstream attention-FLOP
        estimate are computed here. The request counts and total query tokens are
        already emitted by the ``prefill[]``/``decode[]`` labels in
        :meth:`ModelRunner.run_model`, so this avoids duplicating them.

        The following batch-level sums are stored on the batch and appended to
        those labels by the runner:

            sqsq  — sum of N_Q^2      (per request)
            sqsk  — sum of N_Q*N_KV   (per request)
            sk    — sum of N_KV       (per request)

        where ``N_Q`` is the number of query tokens scheduled for a request and
        ``N_KV`` is its KV length (cached + new tokens for prefill, full
        sequence length for decode). Aggregating over every request in the
        batch gives the total for that single forward, which is exactly the
        quantity a per-iteration attention-FLOP estimate needs. For MTP/spec-decode a
        decode step schedules ``mtp_k + 1`` query tokens, so the scheduled
        token count is used as ``N_Q`` for both branches (rather than a
        hardcoded 1) to avoid undercounting.

        This is a no-op (leaves the fields ``None``) unless profiling is active
        and ``ATOM_ENABLE_DETAILED_ANNOTATION`` is set.
        """
        if not self.profile_active or not self._detailed_annotation_enabled:
            return

        sqsq = 0  # sum N_Q^2
        sqsk = 0  # sum N_Q*N_KV
        sk = 0  # sum N_KV
        for seq, num_tokens in zip(seqs.values(), scheduled_batch.num_scheduled_tokens):
            # Cast to Python int: num_scheduled_tokens is np.int32, so nq*nq /
            # nq*nkv would overflow once a prefill/chunk exceeds ~46341 tokens
            # (e.g. np.int32(65536)**2 == 0), silently corrupting the estimate.
            nq = int(num_tokens)  # query tokens scheduled this forward
            if seq.type == SequenceType.DECODE:
                nkv = int(seq.num_tokens)  # full sequence length
            else:
                # PREFILL: KV length = cached + new tokens.
                nkv = int(seq.num_cached_tokens) + nq
            sqsq += nq * nq
            sqsk += nq * nkv
            sk += nkv

        scheduled_batch.detailed_sqsq = sqsq
        scheduled_batch.detailed_sqsk = sqsk
        scheduled_batch.detailed_sk = sk

    def _connector_flag(self, name: str) -> bool:
        return bool(getattr(self.kv_connector, name, False))

    @staticmethod
    def _has_req_id(req_ids: list, seq_id) -> bool:
        text = str(seq_id)
        try:
            number = int(seq_id)
        except (TypeError, ValueError):
            number = seq_id
        return any(r == seq_id or r == text or r == number for r in req_ids)

    @staticmethod
    def _pop_req_id(req_ids: list, seq_id) -> bool:
        candidates = (seq_id, str(seq_id))
        for candidate in candidates:
            if candidate in req_ids:
                req_ids.remove(candidate)
                return True
        try:
            int_id = int(seq_id)
        except (TypeError, ValueError):
            return False
        if int_id in req_ids:
            req_ids.remove(int_id)
            return True
        return False

    def _update_waiting_for_remote_kv(self, seq: Sequence) -> bool:
        """Check whether a remote KV transfer for *seq* has completed.

        The ``finished_recving_kv_req_ids`` list is populated by
        :meth:`_update_from_kv_xfer_finished` during the previous
        scheduling step.  When ready, the sequence transitions back
        from ``WAITING_FOR_REMOTE_KVS`` to ``WAITING``.
        """
        if not self._pop_req_id(self.finished_recving_kv_req_ids, seq.id):
            return False

        logger.debug("KV transfer finished for seq %s, ready for scheduling.", seq.id)

        # Hash received prompt blocks into prefix cache so the next turn
        # transfers only the delta. Decode never runs prefill forward, so
        # this is the only place these blocks get hashed.
        bm = self.block_manager
        prefix_caching = getattr(bm, "enable_prefix_caching", False)
        kv_events = bm.kv_events_enabled
        if not (prefix_caching or kv_events):
            return True

        # num_cached_tokens is a global-token count. Under DCP each block-table
        # entry spans one virtual hash block, not one rank-local physical block.
        num_cached_blocks = seq.num_cached_tokens // bm.hash_block_size
        # PD consumer only: full prompt KV arrived via RDMA, safe to hash all.
        # Offload/LMCache path skipped — suffix KV not yet computed.
        if prefix_caching and not self._connector_flag("is_offload"):
            bm.register_received_prefix(seq)

        # Emit BlockStored for the delta blocks so external consumers can track
        # the KV that arrived from the producer.
        if kv_events:
            remote_hashes: list[int] = []
            # An `array("i")` built from each block's int32 bytes
            # (`Block.token_bytes`), which `event_encoder` writes (packed
            # from `_PACK_MIN_TOKENS` tokens on).
            remote_tokens = new_token_ids()
            parent_block_hash: int | None = None
            prev_hash: int | None = None
            first_remote_index: int | None = None
            for i, block_id in enumerate(seq.block_table):
                blk = bm.kv.block(block_id)
                if blk.hash == -1:
                    continue
                if i < num_cached_blocks:
                    prev_hash = blk.hash
                    continue
                if not remote_hashes:
                    parent_block_hash = prev_hash
                    # Derive the token offset from the first remote block's
                    # actual block-table index, not num_cached_blocks: an
                    # unhashed block skipped above can push the first remote
                    # block past num_cached_blocks, which would otherwise
                    # undercount the offset by whole blocks.
                    first_remote_index = i
                remote_hashes.append(blk.hash)
                remote_tokens.frombytes(blk.token_bytes)
                prev_hash = blk.hash
            if remote_hashes:
                # first_remote_index is always set when remote_hashes is
                # non-empty; assert it so a future refactor can't silently
                # regress into `None * hash_block_size`.
                assert first_remote_index is not None
                bm.record_remote_store(
                    block_hashes=remote_hashes,
                    token_ids=remote_tokens,
                    parent_block_hash=parent_block_hash,
                    # Block-table index -> global token position: under DCP
                    # each entry spans hash_block_size tokens, not block_size.
                    token_offset=first_remote_index * bm.hash_block_size,
                    cache_seed=seq.cache_seed,
                )
        return True

    def _resolve_offload_load(self, seq: Sequence) -> None:
        """Resolve an admitted tier load before the delayer sizes prefill work."""
        if self._consume_failed_remote_kv(seq):
            return
        if self._update_waiting_for_remote_kv(seq):
            seq.status = SequenceStatus.WAITING
            self._mark_offload_load_ready(seq)

    def _prioritize_ready_remote_kv_requests(self) -> None:
        """Prioritize completed remote requests before sizing prefill work.

        Re-sorts `waiting` in one stable pass, and only on one of two triggers:

        * A receive completed or failed (`finished_recving_kv_req_ids` /
          `failed_recving_kv_req_ids` is non-empty). Offload completions are
          resolved here, and every settled resume that keeps its blocks (not
          only the ones that just completed) moves ahead of the other waiters.
          A settled early load stays where it is unless trigger two holds.
        * The head is blocked while an early load is settled and waiting
          behind it. The head is the first entry Phase 2 would try; it is
          blocked on slots (`len(running) + parked >= max_num_seqs`) or on
          blocks (`can_allocate_memoized(head) < 0`). Then the settled early
          loads move ahead too, so the owner can run and release its
          blocks/slot. This can happen on a later tick than the completion,
          after the completion event was consumed.

        With neither trigger the method returns without copying `waiting`: a
        settled early load behind a head that can run keeps its arrival
        position, and nothing is re-sorted on those ticks. The other ways a
        blocker gets ahead of a resume are `preempt` and parking
        (`_park_ready_offload_partial_prefills`), which both queue behind them.
        A P/D-only receive is only reordered here; admission resolves it before
        its first decode.
        """
        if not self.waiting:
            return
        early = self._early_load.entries
        recving = {
            str(req_id)
            for req_id in itertools.chain(
                self.finished_recving_kv_req_ids, self.failed_recving_kv_req_ids
            )
        }

        def completed(seq: Sequence) -> bool:
            return (
                seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
                and str(seq.id) in recving
            ) or (
                seq.status == SequenceStatus.WAITING
                and self._is_offload_prefill_resume(seq)
            )

        # O(early loads), not O(waiting): an early load in flight leaves the
        # queue as it is.
        settled_early = any(completed(seq) for seq, _ in early.values())
        if not recving and not settled_early:
            return

        # An early load reserves resources without changing arrival order.
        # Keep that order while the head can progress; if it cannot, the ready
        # owner must run to release its blocks/slot, including on later ticks
        # after its completion event has already been consumed.
        head_blocked = False
        if settled_early:
            # The head is the first entry Phase 2 would try: it walks past the
            # loads in flight and the settled resumes this pass promotes.
            head = next(
                (
                    seq
                    for seq in self.waiting
                    if seq.status == SequenceStatus.WAITING and not completed(seq)
                ),
                None,
            )
            slots_full = (
                len(self.running) + self._num_parked_remote_kv >= self.max_num_seqs
            )
            head_blocked = head is not None and (
                slots_full or self.block_manager.can_allocate_memoized(head) < 0
            )
        # A settled early load waiting behind a head that can run stays put.
        if not recving and not head_blocked:
            return
        resolve = self._connector_flag("is_offload")
        queue = list(self.waiting)
        ready: deque[Sequence] = deque()
        blocked: deque[Sequence] = deque()
        for seq in queue:
            is_ready = completed(seq)
            if (
                is_ready
                and resolve
                and seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
            ):
                self._resolve_offload_load(seq)
                # Failed joint restores may drop the block table or repark
                # for their state. Only a settled owner can release resources
                # by running; those fallback paths retain normal queue order.
                is_ready = (
                    seq.status == SequenceStatus.WAITING
                    and self._is_offload_prefill_resume(seq)
                )
            if is_ready and (seq.id not in early or head_blocked):
                ready.append(seq)
            else:
                blocked.append(seq)
        self.waiting.clear()
        self.waiting.extend(ready)
        self.waiting.extend(blocked)

    def _behind_settled_resumes(self) -> int:
        """Queue index behind the last settled offload resume of the leading run.

        Settled resumes at the head hold blocks and are promoted once, when
        their load ends. A preempted head that cannot allocate stops admission,
        so in front of them it would starve the resume holding the blocks it
        needs. In-flight loads inside that run are skipped by admission; they
        stay in front only when a resume sits behind them, so a request put
        back at the head never lands behind more in-flight loads than it must
        (`_can_admit_head_prefill` reads only the first few queue entries).
        """
        pos = 0
        if self._connector_flag("is_offload"):
            for i, queued in enumerate(self.waiting):
                if queued.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                    continue  # in flight
                if not self._is_offload_prefill_resume(queued):
                    break
                pos = i + 1
        return pos

    def _park_ready_offload_partial_prefills(self) -> None:
        if (
            not self.running
            or self.kv_connector is None
            or not hasattr(self.kv_connector, "should_park_partial_prefill_for_load")
        ):
            return

        parked: deque[Sequence] = deque()
        keep_running: deque[Sequence] = deque()
        while self.running:
            seq = self.running.popleft()
            should_park = self.kv_connector.should_park_partial_prefill_for_load(seq)
            if should_park:
                if seq.is_partial_prefill:
                    seq.is_partial_prefill = False
                    self._partial_prefill_count -= 1
                seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
                self._count_inflight_load(seq)
                parked.append(seq)
            else:
                keep_running.append(seq)

        self.running = keep_running
        if parked:
            # Not in front of a settled resume: event-free ticks never re-rank,
            # so four parked loads there would hide it from admission probes.
            pos = self._behind_settled_resumes()
            for offset, seq in enumerate(parked):
                self.waiting.insert(pos + offset, seq)

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """Reconcile scheduler state with completed KV transfers.

        * ``finished_recving``: marks requests as ready for decode scheduling.
        * ``finished_sending``: releases the producer's send ownership; blocks
          remain deferred while the connector still has offload work.
        """
        if kv_connector_output is None:
            return

        is_producer = self._connector_flag("is_producer")
        is_offload = self._connector_flag("is_offload")

        process_pd = getattr(self.kv_connector, "process_pd_completions", None)
        if callable(process_pd):
            kv_connector_output = process_pd(kv_connector_output)
        process_completions = getattr(self.kv_connector, "process_completions", None)
        if callable(process_completions):
            kv_connector_output = process_completions(kv_connector_output)

        for req_id in kv_connector_output.finished_recving or ():
            assert not is_producer, "Only consumer should update recving KV status"
            logger.debug("Finished recving KV transfer for request %s", req_id)
            if self._finish_aborted_load_cleanup(req_id):
                continue
            if self.pd_admission is not None:
                self.pd_admission.received(req_id)
            if metrics := getattr(self, "metrics", None):
                metrics.finish_kv_wait(req_id, succeeded=True)
            self.finished_recving_kv_req_ids.append(req_id)

        for req_id in kv_connector_output.failed_recving or ():
            if metrics := getattr(self, "metrics", None):
                metrics.finish_kv_wait(req_id, succeeded=False)
            assert not is_producer, "Only consumer should update failed KV recv status"
            if self._finish_aborted_load_cleanup(req_id):
                continue
            self._abort_failed_remote_receive(req_id)

        # The two loading channels carry state-tier loads as well as KV ones,
        # which buys the state leg the aggregator's per-request quorum for free.
        # They cannot be confused: a KV load is refused for any sequence with a
        # per-request cache, and a state load exists only for such a sequence.
        for req_id in kv_connector_output.finished_loading or ():
            if metrics := getattr(self, "metrics", None):
                metrics.finish_kv_wait(req_id, succeeded=False)
            assert is_offload, "Only offload connector should update loading KV status"
            logger.debug("Finished offload KV load for request %s", req_id)
            # Ahead of the abort guard: an aborted request's state group has to
            # be released too, and the guard takes the `continue`.
            self._settle_state_load(req_id, ok=True)
            if self._finish_aborted_load_cleanup(req_id):
                continue
            self.finished_recving_kv_req_ids.append(req_id)

        # A joint load can fail on its KV leg alone while its state H2D landed
        # intact (an LMCache LRU miss dropping the KV chunk). The connector
        # advertises those survivors on a failure-dominant, TP-quorumed
        # disposition channel, drained here on the same step the KV failure
        # report arrives: a survivor is *abandoned* (pending released, hash
        # kept loadable) rather than *failed* (hash forgotten). Everything else
        # -- a genuine state-leg miss, or a connector that never advertises the
        # channel -- still settles as a failure.
        state_survived = getattr(self.kv_connector, "take_state_load_survived", None)
        state_survived = state_survived() if state_survived is not None else set()
        for req_id in kv_connector_output.failed_loading or ():
            if metrics := getattr(self, "metrics", None):
                metrics.finish_kv_wait(req_id, succeeded=False)
            assert (
                is_offload
            ), "Only offload connector should update failed KV load status"
            logger.warning(
                "Offload KV load failed for request %s; falling back to prefill.",
                req_id,
            )
            if req_id in state_survived:
                self._abandon_state_load(req_id)
            else:
                self._settle_state_load(req_id, ok=False)
            if self._finish_aborted_load_cleanup(req_id):
                continue
            self.failed_recving_kv_req_ids.append(req_id)

        finished_saving = kv_connector_output.finished_saving or ()
        for req_id in kv_connector_output.finished_sending or ():
            assert (
                self.kv_connector.is_producer
            ), "Only producer should free blocks after sending KV"
            logger.debug("Finished sending KV transfer for request %s", req_id)
            # Before asking, not after: the release below queries the connector.
            self._connector_send_finished(req_id)
            seq = self._deferred_sequence(req_id)
            if seq is None:
                # Already reclaimed by `_reconcile_stalled_deferred_saves` after
                # a stall; a late completion report has nothing left to free.
                continue
            self._maybe_release_deferred(seq)

        for req_id in finished_saving:
            seq = self._deferred_sequence(req_id)
            if seq is not None:
                self._maybe_release_deferred(seq)
        # Early-release requests are never in `deferred_free_blocks` (they were
        # fully torn down, minus their lease, at finish time), so the loops
        # above have nothing to find for them. Drain independently of producer
        # mode because a MultiConnector may contain both a producer and an
        # offload leg.
        self._drain_source_safe_releases()

        # The state-offload store reports, not keyed by request: by the time a
        # store lands its owner is long gone and only the hash remains. They
        # ride the connector's completion channels, so they are drained from the
        # connector with TP quorum already taken.
        #
        # Indexed only on the report, never at submission: a hash advertised
        # before its bytes exist parks the next request over that prefix
        # against a `get` that must miss.
        bm = getattr(self, "block_manager", None)
        offload = getattr(bm, "state_offload", None)
        if offload is not None:
            # Touch verdicts, before the next admission pass reads them.
            offload.collect_touch_verdicts(self.kv_connector)
        take = getattr(self.kv_connector, "take_state_reports", None)
        if offload is not None and take is not None:
            indexed, failed = take()
            # Both settle the pin; only success indexes the hash. A hash whose
            # bytes are not really there must never be voted for, and a pin
            # exists to keep the source still during the copy -- which is over
            # either way.
            # The source release first, and separately: it hands the PAGE
            # units back the moment the GPU stopped reading them, which is
            # before the CPU put has been decided. Waiting for the store
            # report would keep a whole image out of the pool across an
            # operation that cannot touch it.
            release = getattr(self.kv_connector, "take_state_source_releases", None)
            if release is not None:
                for op in release():
                    bm.release_state_store_source(op)
            for op in indexed:
                bm.settle_state_store(op, ok=True)
            for op in failed:
                bm.settle_state_store(op, ok=False)
            # Unit-side twin of `_reconcile_stalled_deferred_saves`, on the same
            # window and for the same reason: the pin lives in this process
            # while the D2H runs in the worker, so a report lost to a crashed
            # worker or a dropped completion would hold a whole image out of
            # the pool forever. Recovery is total -- a leaked pin breaks no
            # `BlockPool` invariant -- so zeroing the count restores the record
            # exactly.
            bm.reclaim_stale_state_store_pins(self._save_abandon_timeout_s())
            # Load-side twin of the same defence: `deallocate` parks a slot when
            # it tears down a request whose state load is still in flight, on the
            # promise that `settle_state_load` will hand it back. A crashed
            # worker or dropped completion breaks that promise and the slot sits
            # off the free list forever, wedging `can_allocate`'s state gate.
            # Same window, same "cannot tell lost from slow" caveat as the pins.
            bm.reconcile_orphan_load_slots(self._save_abandon_timeout_s())

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), len(self.waiting)

    def get_num_unfinished_requests(self) -> int:
        return len(self.waiting) + len(self.running)

    def has_unfinished_requests(self) -> bool:
        """Returns True if there are unfinished requests in the scheduler's
        internal queue."""
        return self.get_num_unfinished_requests() > 0

    def has_requests(self) -> bool:
        """Returns True if there are unfinished requests, or finished requests
        not yet returned in SchedulerOutputs."""
        return self.has_unfinished_requests()

    def get_next_batch_info(self) -> tuple[bool, int, int]:
        # Check for partial prefills in running (chunked prefill resume)
        for seq in self.running:
            if seq.num_cached_tokens < seq.num_tokens:
                remaining = seq.num_tokens - seq.num_cached_tokens
                chunk = min(remaining, self.max_num_batched_tokens)
                return (True, chunk, 1)
        # Only consider waiting seqs that are not blocked on a remote KV
        # transfer (P/D disaggregation) when deciding if we can prefill.
        eligible_waiting = [
            seq
            for seq in self.waiting
            if seq.status
            not in (SequenceStatus.ABORTED, SequenceStatus.WAITING_FOR_REMOTE_KVS)
        ]
        if eligible_waiting:
            # new request is waiting, will do prefill
            num_reqs = 0
            total_tokens = 0
            for seq in eligible_waiting:
                tokens = seq.num_tokens - seq.num_cached_tokens
                if self.enable_chunked_prefill:
                    tokens = min(tokens, self.max_num_batched_tokens - total_tokens)
                if total_tokens + tokens > self.max_num_batched_tokens:
                    break
                if num_reqs >= self.max_num_seqs:
                    break
                total_tokens += tokens
                num_reqs += 1
            return (True, total_tokens, num_reqs)
        elif self.running:
            # decode
            num_tokens = len(self.running)
            return (False, num_tokens, num_tokens)
        else:
            # No requests
            return (False, 0, 0)

    def _passed_delay(self, now: float) -> bool:
        # borrowed from https://github.com/vllm-project/vllm/pull/3279
        # if the earliest arrived request has waited long enough,
        # i.e., > delay_factor * last_prompt_latency (the latency of last prefill in unit of seconds),
        # new prefill should be scheduled immediately
        if self.prev_prompt:
            self.last_prompt_latency = now - self.prev_time
        self.prev_time, self.prev_prompt = now, False
        # Delay scheduling prompts to let waiting queue fill up
        if self.delay_factor > 0 and self.waiting:
            earliest_arrival_time = min([seq.arrive_time for seq in self.waiting])
            passed_delay = (now - earliest_arrival_time) > (
                self.delay_factor * self.last_prompt_latency
            ) or not self.running
        else:
            passed_delay = True
        return passed_delay


class PrefillExecutor:
    """Holds the prefill process's sequences and runs the batches decode sends.

    Not a scheduler, and deliberately named so: it chooses nothing. Decode owns
    the `BlockManager`, so decode decides which sequences prefill runs, how
    wide each chunk is and which checkpoint rung it lands on, and ships that
    decision as a `PrefillBatchMsg`. This class resolves the sequence ids,
    applies the spans and turns them into a `ScheduledBatch`.

    What it still owns is everything that is local to this process by nature:
    the `Sequence` objects themselves -- which arrive from the ADD that
    `DisaggCoreManager` fans out to both members of a pair, prompt tokens
    included, and are why a batch message carries no token ids -- plus this
    rank's metrics and throughput window.

    `block_manager` is None here and stays None: this process allocates
    nothing. `postprocess` is a no-op; prefill's sampled token goes back to
    decode in the batch result instead.
    """

    # Every request here is also held by the decode side, whose queues span
    # the full lifetime; the aggregator drops this rank's counts so an
    # in-flight prefill is not counted on both. See `_METRICS_ROLE` on
    # `Scheduler`.
    _METRICS_ROLE = "prefill"
    # Its KV blocks are the decode engine's, assigned per request.
    can_recompute_prompts = False
    # P/D admission is decode-side Mooncake policy; this prefill side has none.
    pd_admission: PdAdmissionController | None = None

    def __init__(self, config: Config):
        # Kept whole, as `Scheduler` does. This class otherwise picks out
        # individual fields, so helpers shared with the other schedulers had
        # nothing to read -- and it does NOT inherit from `Scheduler`, so it
        # gets none of its attributes for free.
        self.config = config
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.block_manager = None  # blocks managed by decode process
        pc = getattr(config, "parallel_config", None)
        self.metrics = SchedulerMetrics(
            getattr(pc, "data_parallel_rank", 0)
            * getattr(config, "pipeline_parallel_size", 1)
            + getattr(pc, "pipeline_parallel_rank", 0),
            self._METRICS_ROLE or "default",
            request_context_enabled=getattr(
                config, "enable_request_context_metrics", False
            ),
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        # Drain is refused on P/D, so this stays False; defined here so
        # `EngineUtilityHandler._drain_refusal` can read it on any scheduler.
        self.admission_closed: bool = False
        # spec decode not used on prefill side
        self.use_spec = False
        self.mtp_k = 0
        # Only the throughput section applies to the prefill side: it does not
        # speculate, and it has no BlockManager to source prefix-cache hits.
        # Throughput follows config.enable_log_stats (default True), matching
        # the aggregated Scheduler and the decode side.
        parallel_cfg = getattr(config, "parallel_config", None)
        dp_rank = (
            getattr(parallel_cfg, "data_parallel_rank", None)
            if parallel_cfg is not None
            else None
        )
        self.engine_stats = EngineStats(
            engine_index=dp_rank or 0,
            label="Prefill ",
            enable_log_stats=config.enable_log_stats,
            throughput_log_interval_s=config.throughput_log_interval,
            throughput_log_interval_steps=config.throughput_log_interval_steps,
        )
        self.total_prompt_tokens = 0
        self.total_generation_tokens = 0
        self.total_finished_requests = 0
        self.total_preemptions = 0
        # Guards `waiting` / `running` against the socket thread, which removes
        # aborted sequences from them.
        self._pending_lock = threading.Lock()
        # Batches decode has sent and this process has not run yet, oldest
        # first. Filled by the socket thread, drained by the engine thread.
        # Decode keeps one batch outstanding, so this holds at most one in
        # steady state; it is a queue rather than a slot so a batch whose
        # sequences have not arrived yet can be retried without blocking the
        # socket thread.
        self._pending_batches: deque = deque()
        self._batch_lock = threading.Lock()

    def enqueue_batch(self, msg) -> None:
        """Accept a batch from decode. Socket thread."""
        with self._batch_lock:
            self._pending_batches.append(msg)

    def peek_batch(self):
        """The batch to run next, or None. Engine thread."""
        with self._batch_lock:
            return self._pending_batches[0] if self._pending_batches else None

    def drop_batch(self, msg) -> None:
        """Retire a batch that has been run. Engine thread."""
        with self._batch_lock:
            if self._pending_batches and self._pending_batches[0] is msg:
                self._pending_batches.popleft()

    @property
    def pending_batch_count(self) -> int:
        return len(self._pending_batches)

    def is_finished(self) -> bool:
        """Is there anything for this rank to RUN?

        A batch, and only a batch. Holding a `Sequence` is not work here: this
        process schedules nothing, so a sequence decode has not yet sent a
        chunk for is something to wait on, not something to do.

        That distinction is the difference between an idle rank and a busy one,
        and it is expensive to get wrong. `DPEngineCoreProc.busy_loop` answers
        "unfinished but `_process_engine_step` ran nothing" with
        `_execute_dummy_batch()`, to keep the MoE collective matched with ranks
        that did run something. Reporting the queues here made every rank claim
        work for the whole life of a long prompt, so each one burned a dummy
        forward on every tick it spent waiting for decode's next chunk --
        measured at 4.7 dummy forwards per real chunk on a 670k-token prompt,
        about 40% of prefill's GPU time.

        Reading the batch queue instead lets `_sync_dp_state` all-reduce the
        truth: when every rank is waiting on decode, the group skips the step
        entirely and no dummy runs. It is safe precisely because the loop folds
        this into `local_unfinished` BEFORE that all_reduce, so every rank sees
        the same answer. And it cannot wedge: the socket thread fills the queue
        independently of the step, so the next tick's all_reduce picks the work
        back up.
        """
        return not self._pending_batches

    def has_requests(self) -> bool:
        """Does this rank still hold sequences? NOT the same as having work.

        Used for reporting; `is_finished()` is the work gate. The two answer
        different questions and deliberately disagree while a chunked prompt
        waits between chunks.
        """
        return bool(self.waiting) or bool(self.running)

    def has_running_decode(self) -> bool:
        """Never: this process only ever forwards prefill chunks.

        Reduced by `DPEngineCoreProc._sync_dp_state` into `dp_group_decoding`,
        which asks whether delaying this rank's next forward would delay a
        peer's decode. A prefill rank's own answer is False by construction --
        its paired decode process is a different engine and votes for itself.
        """
        return False

    def has_forward_work(self) -> bool:
        """Whether a pass here could produce a batch: the batch queue, again.

        Deliberately the exact complement of `is_finished()` rather than a
        second, subtler question. The base `Scheduler` narrows `is_finished`
        by the four kinds of waiting a forward cannot advance; this class has
        none of them -- it owns no BlockManager, no connector and no tier, so
        the only thing a pass can act on is a batch decode has already sent.
        Answering anything wider would re-open the dummy-forward storm
        `is_finished` exists to close (see its docstring).
        """
        return not self.is_finished()

    # Declined, not missing: under rapidserve the one prefill gate is decode's
    # (`PrefillEngineCore._maybe_attach_prefill_delayer`), because admission
    # belongs to whoever owns the BlockManager. Defined so the engine loop's
    # `prefill_delayer is not None` guards read False here instead of raising.
    prefill_delayer = None

    def publish_kv_events(self) -> None:
        # No-op: disagg prefill has no BlockManager — the decode process owns the
        # KV blocks and emits KV events. Defined so EngineCore.busy_loop teardown
        # (which calls this on every scheduler) works for this class too.
        pass

    def shutdown_kv_events(self) -> None:
        # No-op: see publish_kv_events.
        pass

    def close_kv_connector(self) -> None:
        # No-op: the decode process owns the KV connector's scheduler side.
        pass

    def add(self, seq: Sequence):
        tracing.enqueue(seq)
        self.metrics.enqueue(seq)
        with self._pending_lock:
            self.waiting.append(seq)

    def extend(self, seqs: list):
        tracing.enqueue_many(seqs)
        for seq in seqs:
            self.metrics.enqueue(seq)
        with self._pending_lock:
            self.waiting.extend(seqs)

    def drop(self, seq_id: int) -> bool:
        """Forget a sequence decode has abandoned. Socket thread.

        Without this an aborted request's `Sequence` stays in `waiting`
        forever, and `is_finished()` reads off those queues -- so the rank
        never reports idle, `_sync_dp_state` keeps the whole prefill group
        stepping, and every tick runs a dummy forward for work that no longer
        exists.
        """
        with self._pending_lock:
            for q in (self.waiting, self.running):
                for seq in q:
                    if seq.id == seq_id:
                        q.remove(seq)
                        return True
        return False

    def apply_batch(self, msg):
        """Turn one `PrefillBatchMsg` into `(ScheduledBatch, seqs)`, or None.

        The pair, not just the batch: `ScheduledBatch.__init__` consumes the
        mapping to derive `req_ids` and the per-seq arrays and keeps none of
        it, so the caller needs its own reference to reply and to retire.

        None means "not yet" and is never an error: a batch can name a
        sequence whose ADD has not arrived, because the manager sends decode's
        copy of a request first and decode may plan a batch before this
        process has drained its own. The caller retries on the next tick, and
        `_monitor_prefill_backlog` is what makes a batch that never resolves
        visible -- with one batch in flight per pair, a stuck one stalls the
        pair rather than just one request.
        """
        with self._pending_lock:
            by_id = {seq.id: seq for seq in self.waiting}
            by_id.update({seq.id: seq for seq in self.running})
            missing = [c.seq_id for c in msg.chunks if c.seq_id not in by_id]
            if missing:
                return None

            scheduled_seqs: dict[int, Sequence] = {}
            num_scheduled_tokens: list[int] = []
            num_cached_tokens: list[int] = []
            is_final_chunk: list[bool] = []
            next_token_ids: list[int] = []
            stores: list = []
            for chunk in msg.chunks:
                seq = by_id[chunk.seq_id]
                # Decode owns these; this process only adopts them. The block
                # table arrives once, on a sequence's first chunk, and is
                # unchanged afterwards -- decode allocates the whole prompt at
                # admission.
                if chunk.block_table is not None:
                    seq.block_table = new_block_table(chunk.block_table)
                seq.state_slots = list(chunk.state_slots)
                seq.num_cached_tokens = chunk.start
                seq.type = SequenceType.PREFILL
                seq.status = SequenceStatus.RUNNING
                seq.is_partial_prefill = not chunk.is_final_chunk
                scheduled_seqs[seq.id] = seq
                num_scheduled_tokens.append(chunk.num_tokens)
                num_cached_tokens.append(chunk.start)
                is_final_chunk.append(chunk.is_final_chunk)
                next_token_ids.append(chunk.next_token_id)
                if chunk.store_op is not None:
                    # Scattered by `build()` BEFORE this forward, which is the
                    # whole reason decode attaches an image to the chunk AFTER
                    # the one that produced it: on one stream the order is
                    # chunk ending at the rung, scatter, chunk after it.
                    stores.append(chunk.store_op)

            for seq in scheduled_seqs.values():
                if seq in self.waiting:
                    self.waiting.remove(seq)
                    self.running.append(seq)

        num_batched_tokens = sum(num_scheduled_tokens)
        _log_sched_batch(self.config, "prefill", scheduled_seqs, num_scheduled_tokens)
        # The throughput window's only input on this side. `Scheduler.schedule`
        # ticks it at its single entry point; this class has no `schedule`, so
        # the tick lives at the one place a batch becomes real.
        self._record_throughput(num_prompt_tokens=num_batched_tokens)
        batch = ScheduledBatch(
            seqs=scheduled_seqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_tokens_num=num_batched_tokens,
            total_tokens_num_prefill=num_batched_tokens,
            total_seqs_num=len(scheduled_seqs),
            total_seqs_num_prefill=len(scheduled_seqs),
            num_cached_tokens=num_cached_tokens,
            # Per-seq finality, without which `ScheduledBatch.is_final_chunk`
            # stays None and `produces_output()` answers True unconditionally --
            # so a batch of nothing but middle chunks would claim to produce
            # output and the draft pass would run for sequences mid-prompt.
            is_final_chunk=is_final_chunk,
            next_token_ids=next_token_ids,
            cu_stream_fraction=msg.cu_stream_fraction,
            state_maintenance_ops=(
                StateMaintenanceOps(checkpoint_stores=tuple(stores)) if stores else None
            ),
        )
        return batch, scheduled_seqs

    def retire_batch(self, scheduled_seqs: dict) -> None:
        """Release what a finished batch leaves behind.

        A sequence whose final chunk just ran is done here -- decode keeps it
        for the rest of its life. One mid-prompt goes back to `waiting` so the
        next batch naming it resolves, and so `is_finished()` keeps this rank
        live while decode still owes it chunks.
        """
        with self._pending_lock:
            for seq in scheduled_seqs.values():
                if seq in self.running:
                    self.running.remove(seq)
                if seq.is_partial_prefill:
                    self.waiting.append(seq)
                else:
                    seq.status = SequenceStatus.FINISHED

    def _record_throughput(
        self, num_prompt_tokens: int = 0, num_generation_tokens: int = 0
    ) -> None:
        """`Scheduler._record_throughput`'s counterpart for the prefill side.

        This process schedules no decode, so generation stays 0, and the
        decode process owns the KV blocks — no local BlockManager means
        `kv_usage=None`, which the line reports as `n/a` rather than as a
        real, empty pool. Same `window_expired` gate as the base class, and
        for the same reason.
        """
        stats = self.engine_stats
        if not stats.throughput_enabled:
            return
        stats.update_throughput(num_prompt_tokens, num_generation_tokens)
        if not stats.window_expired(time.monotonic()):
            return
        num_running_reqs, num_waiting_reqs = self.get_request_counts()
        stats.maybe_log_throughput(
            num_running_reqs=num_running_reqs,
            num_waiting_reqs=num_waiting_reqs,
            kv_usage=None,
        )

    def heartbeat_throughput(self, now: float) -> None:
        """Idle-pass counterpart of `Scheduler.heartbeat_throughput`."""
        if self.engine_stats.window_expired(now):
            self._record_throughput()

    def postprocess(self, seqs, fwd_output, stream_output_queue=None) -> list:
        """No-op: prefill produces no sampled tokens."""
        return []

    def get_next_batch_info(self) -> tuple:
        if self.waiting:
            seq = self.waiting[0]
            return (True, seq.num_tokens - seq.num_cached_tokens)
        return (False, 0)

    def get_request_counts(self) -> tuple[int, int]:
        """(running, waiting). Not a `Scheduler` subclass, so this is declared
        rather than inherited — the engine-status line and any metrics reader
        expect every scheduler to answer it."""
        return len(self.running), len(self.waiting)

    def get_num_unfinished_requests(self) -> int:
        return sum(self.get_request_counts())


class DecodeScheduler(Scheduler):
    """The scheduler for a rapidserve pair -- BOTH halves of it.

    Decode owns the `BlockManager`, and every question prefill scheduling has
    to answer is a question only a `BlockManager` can answer: which blocks,
    which prefix-cache hit, which checkpoint rung, how much KV pressure. So
    this class schedules prefill too, exactly the way the baseline `Scheduler`
    does, and ships the resulting batch to the prefill process to execute.
    Prefill does no scheduling at all.

    Queues, in the order a request moves through them:

    - waiting:          new requests, no blocks yet
    - prefill_inflight: the batch decode dispatched, awaiting PrefillBatchDone
    - prefill_partial:  a chunk landed, prompt not finished -- drawn from FIRST
                        by the next batch build
    - prefill_done:     final chunk landed, decodable, awaiting promotion
    - running:          decoding

    Per tick `DecodeEngineCore` calls `drain_prefill_completions()` then
    `build_prefill_batch()` (which ticks the cross-DP prefill delayer and must
    therefore run on every rank every tick), sends whatever batch comes back,
    and only then schedules its own decode batch -- so prefill's forward
    overlaps decode's on the other stream.
    """

    _ENGINE_LABEL = "Decode "
    _METRICS_ROLE = "decode"
    # Its prompts are prefilled by the prefill engine: preempted, a request
    # would wait for a PrefillDone that is not coming again.
    can_recompute_prompts = False
    # Its `_schedule` decodes every running seq and `DecodeEngineCore` has no
    # idle flush, so a held seq would gain nothing and could not be preempted.
    holds_inflight_budget = False

    def abort_request(self, req_id: int) -> bool:
        # RapidServe does not drain the standard scheduler's rejection queue.
        # Preserve its mark-only cancellation path.
        #
        # `prefill_inflight` is deliberately NOT scanned: its batch is already
        # on prefill's GPU, and marking a sequence aborted mid-flight would
        # have `drain_prefill_completions` drop a result whose checkpoint
        # reservation and hash span still need settling. It is aborted when it
        # lands, by which point it is in one of the queues below.
        with self._prefill_lock:
            for seq in (*self.running, *self.waiting, *self.prefill_partial):
                if seq.id == req_id:
                    seq.status = SequenceStatus.ABORTED
                    # Prefill holds its own copy of every request and reads
                    # `is_finished()` off the queues holding them, so a copy
                    # left behind keeps that rank live forever. The engine
                    # drains this and tells it to drop the sequence.
                    self.pending_aborts.append(req_id)
                    return True
        return False

    def get_request_counts(self) -> tuple[int, int]:
        """Fold in the three queues this scheduler adds.

        A request spends most of its life between `prefill_inflight` and
        `prefill_partial`, and lands in `prefill_done` before `schedule()`
        promotes it. Counting only the base pair reports `Running: 0,
        Waiting: 0` on an engine holding a full load of in-flight requests --
        on the status line and, because `/metrics` reads this same method, on
        the dashboard too.
        """
        return (
            len(self.running) + len(self.prefill_done),
            len(self.waiting) + len(self.prefill_inflight) + len(self.prefill_partial),
        )

    def __init__(
        self,
        config: Config,
        *,
        state_runtime: StateRuntime = DEFAULT_STATE_RUNTIME,
    ):
        super().__init__(
            config,
            state_runtime=state_runtime,
        )
        # seq_id → Sequence; this batch is on the wire or on prefill's GPU.
        # Empty whenever no batch is in flight, which is what makes
        # `prefill_batch_inflight` below a one-line question.
        self.prefill_inflight: dict[int, Sequence] = {}
        # Tokens in the batch above. Only ever read through
        # `inflight_prefill_tokens`, which answers 0 whenever no batch is in
        # flight -- so a clear missed on one of the several paths that retire
        # a batch cannot leave a stale figure claiming this GPU is busy.
        self._inflight_prefill_tokens = 0
        # Seq cap this tick's decode batch runs under, None for uncapped
        # (ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP). Settled once a tick by
        # `settle_decode_cap`, off the decode group's per-tick reduction.
        self._decode_seq_cap: int | None = None
        self._decode_cap_ticks = 0
        self._decode_cap_refused = False
        # Why the cap declined, for the periodic report: a feature that never
        # fires must still say so.
        self._decode_cap_skips = {"no_margin": 0, "few_active": 0}
        # Group-wide "a prefill batch is in flight", republished each tick by
        # the engine off its reduction. False until the first tick publishes it.
        self.group_prefill_busy = False
        self._no_decode_ticks = 0
        self.prefill_done: deque[Sequence] = deque()
        # Chunks that landed and left the request mid-prompt. These are not
        # decodable and not in flight: they are the first thing the NEXT batch
        # build draws from, mirroring the baseline scheduler's "resume partials
        # before admitting new" phase order.
        self.prefill_partial: deque[Sequence] = deque()
        # Completed batches handed over by `_recv_prefill_batch_done`. A plain
        # queue, because that thread's only job is now to hand the message to
        # the engine thread: everything the completion implies -- publishing
        # hashes, settling checkpoint records, promoting to `running` -- mutates
        # the block pool and the checkpoint coordinator, which the engine thread
        # is simultaneously allocating out of. Doing that work on the receive
        # thread raced it, and the old code could only route around the race by
        # deferring the publish alone.
        self.prefill_completions: queue.Queue = queue.Queue()
        # Monotonic batch id. Only ever one batch outstanding, so this is for
        # correlating logs and for asserting that a completion answers the
        # batch actually dispatched -- not for reordering.
        self._next_prefill_batch_id = 0
        self._inflight_batch_id: int | None = None
        # seq_id → (start, end, store_hash) for the batch in flight, recorded at
        # dispatch. Decode plans the span, so it does not have to reconstruct it
        # from what prefill reports back: the publish offset, the checkpoint to
        # settle and the cross-check are all read from here.
        self._inflight_spans: dict[int, tuple] = {}
        # Whether to mask CUs at all (`--disagg-constrained`).
        self.cu_masking = bool(getattr(config, "disagg_constrained", False))

        # Request ids decode has abandoned and prefill has not been told
        # about. Drained by the engine, which owns the socket.
        self.pending_aborts: list[int] = []
        # Protects the prefill queues against `abort_request`, which the
        # utility handler can call from the input thread.
        self._prefill_lock = threading.Lock()
        # The CU split BOTH halves of this pair are using right now, or None
        # for no mask. Set by the engine once per dispatched prefill batch and
        # then left alone -- see `set_cu_fraction`.
        self.cu_fraction: float | None = None

    def set_cu_fraction(self, fraction: float | None) -> None:
        """Adopt the group's CU split for the batch about to be dispatched.

        One setter, called from one place, because the two halves take
        COMPLEMENTARY masks off this one number -- prefill gets CUs
        `[0, split)` and decode `[split, total)`. If they disagree the masks
        overlap and decode runs on prefill's CUs too, which is worse than not
        masking: it is the contention masking exists to remove, plus the cost
        of a mask.

        It used to be computed twice from different operands -- once for the
        dispatched batch and once, `prefill_finished`-gated, for decode's own
        -- so decode's half could flip mid-flight or go stale, and nothing
        reduced either across ranks.
        """
        self.cu_fraction = fraction

    def decode_tokens_estimate(self) -> int:
        """Decode tokens this rank would run, ahead of actually scheduling.

        Must match what `_schedule` goes on to produce, which is one entry of
        `mtp_k + 1` per scheduled sequence, capped by `max_num_seqs`. It feeds
        the cross-rank reduction that picks the CU split, and that reduction
        happens before the batch exists.

        BOTH queues, for the same reason `has_decode_work` reads both:
        `_schedule` drains `prefill_done` into `running` and only then decides,
        so a request whose prefill just finished is in this tick's batch. This
        is read before that promotion, so counting `running` alone reports zero
        decode tokens on exactly the tick a request becomes decodable -- and
        zero is the value that turns masking off.

        NOT the running sequences' context length, which is what the old
        call site passed: ~186k tokens per request on agentic traffic against
        a true decode-token count of `mtp_k + 1`. Four orders of magnitude out.
        """
        ready = len(self.running) + len(self.prefill_done)
        return min(ready, self.max_num_seqs) * (self.mtp_k + 1)

    def prefill_pending_estimate(self) -> int:
        """Prefill tokens this rank still owes, across both of its queues."""
        return (
            self._waiting_new_token_count() + self._partial_prefill_remaining_tokens()
        )

    def has_decode_work(self) -> bool:
        """Would `_schedule()` produce a decode batch?

        BOTH queues, because `_schedule()` PROMOTES before it decides: it
        drains `prefill_done` into `running` and only then asks whether
        `running` is empty. So a request whose prefill has just finished is
        decodable this tick even though it is not in `running` yet.

        Reading `running` alone stranded every one of them. The engine's
        group-wide forward gate asks this question to decide whether to call
        `_schedule()` at all, so a predicate that misses `prefill_done` skips
        the only code that would have moved them -- a livelock that drains the
        prefill side, fills this queue, then generates nothing: the status line
        still reports those requests as `Running` (it counts both queues) and
        the delayer fires `vacuous` forever because there is no prefill left
        either.

        Kept here, beside the queues, so it cannot drift from the method it
        predicts.
        """
        return bool(self.running) or bool(self.prefill_done)

    def _partial_prefill_remaining_tokens(self) -> int:
        """Prompt still owed by mid-prefill requests, from THIS side's queue.

        Overridden because the base walks `self.running` for
        `seq.is_partial_prefill`, and a rapidserve partial is never in
        `running` -- that is the decode queue, and a mid-prompt request is not
        decodable. Inherited unchanged it returns 0 always, which silently
        drops the partial term out of the delayer's aggregate and makes a rank
        with a long chunked prompt look idle to its peers.

        Saturates at the batch budget, as the base does: the delayer compares
        the total against one batch's worth and summing a whole queue of long
        prompts past that only wastes the walk.
        """
        total = 0
        for seq in self.prefill_partial:
            total += max(0, seq.num_tokens - seq.num_cached_tokens)
            if total >= self.max_num_batched_tokens:
                return self.max_num_batched_tokens
        return total

    @property
    def prefill_batch_inflight(self) -> bool:
        """Is a prefill batch on the wire or on prefill's GPU right now?

        One batch at a time: decode plans the next only once the last has
        retired. That bound is what keeps decode in charge -- an unbounded
        pipeline would pin KV blocks for work the delayer has not yet decided
        to admit -- and it is also what lets a chunk's span, its checkpoint and
        its publish offset live in a single `_inflight_spans` entry.
        """
        return self._inflight_batch_id is not None

    def _restore_running(self, served, *, capped: bool) -> None:
        """Put this tick's decoded sequences back on the running queue.

        Uncapped the queue was drained, so the FRONT in original order
        restores exactly what was there and the order never mattered.

        Capped it does matter, and in the opposite direction: sequences were
        left behind, and the front is where the next tick looks. Returning the
        served ones there would hand them the next tick too, and the next, for
        as long as this rank keeps prefill in flight -- one sequence decoding
        while every other request on the rank stalls indefinitely. To the BACK,
        so the cap rotates.
        """
        if capped:
            self.running.extend(served)
        else:
            self.running.extendleft(reversed(list(served)))

    def _maybe_report_cap_skip(self, tokens, active: int, most: int) -> None:
        """Say, on a timer, why the cap is declining to fire.

        A gate that never opens writes nothing, and "the cap is enabled but
        the log is empty" is indistinguishable from "the cap is broken" -- a
        confusion this feature has already cost two runs. So the skips are
        counted and reported periodically, with the row that produced them.
        """
        total = sum(self._decode_cap_skips.values())
        if total % _DECODE_CAP_REPORT_EVERY != 1:
            return
        logger.info(
            "straggler decode cap: no rank capped in %d considered ticks "
            "(%d without a clear leader, %d with fewer than %d ranks really "
            "prefilling); last row %s, %d active, busiest %d",
            total,
            self._decode_cap_skips["no_margin"],
            self._decode_cap_skips["few_active"],
            envs.ATOM_RS_PREFILL_STRAGGLER_MIN_RANKS,
            tuple(tokens),
            active,
            most,
        )

    def settle_decode_cap(self, tokens, rank: int = -1) -> None:
        """Decide whether THIS rank caps its decode batch this tick.

        ``tokens`` is every rank's prefill tokens in flight, carried by the
        decode group's per-tick reduction (`_sync_decode_group_state`), and
        ``rank`` this rank's index into it. Both come from the caller because
        the row must ride a reduction that happens on EVERY tick. The prefill
        delayer's does not: `build_prefill_batch` returns on `skip_delayer`
        before ticking it whenever any rank holds a batch, so a row carried
        there is all zeros exactly when a straggler exists -- measured, as
        silence: no cap ever fired and nothing said why.

        The cap goes to the rank with the most tokens in flight, because under
        DP attention the ranks step in lockstep and the group's step is only
        as quick as its slowest. Ties break on the lowest index, which `max()`
        over `enumerate` already does; that determinism is the point, since
        every rank evaluates this alone and they must agree.

        TWO GATES stand in front of that choice, and without them the argmax
        alone is close to meaningless here -- measured, (11958, 12958, 16246,
        16349, 16355, 16302, 16369, 16296): eight ranks prefilling at once and
        a "straggler" ahead of the runner-up by 14 tokens, because rapidserve
        locksteps prefill on purpose (`skip_delayer` holds every dispatch until
        the whole group is free, so all eight chunk at the same ceiling).
        Capping a coin-flip winner among equals measured neutral-to-negative.

        - MARGIN: the busiest rank must hold `ATOM_RS_PREFILL_STRAGGLER_MARGIN`
          times the runner-up, not merely more than it. A real outlier, not the
          top of a cluster.
        - ACTIVE RANKS: at least `ATOM_RS_PREFILL_STRAGGLER_MIN_RANKS` must
          hold real prefill at all. A rank the decode half dispatched nothing
          for contributes 0 here -- its prefill engine still forwards, but on a
          DUMMY (one sequence of `mtp_k + 1` tokens, cost is the collective
          wait, not compute). With only a couple of ranks truly prefilling the
          group's step is set by those, and shrinking one rank's decode does
          not shorten it; it just decodes less.

        Nothing is capped when no rank has prefill in flight: the cap yields a
        contended GPU to prefill, and with no prefill there is nothing to
        yield to.
        """
        self._decode_seq_cap = None
        limit = envs.ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP
        if limit <= 0:
            return
        # Empty unless the cap is on, and length 1 at dp_size 1 -- where there
        # is no straggler to pick and capping would throttle the only rank.
        if len(tokens) <= 1:
            # Say so ONCE. A cap that is set but can never fire looks exactly
            # like a cap that fires and does nothing, and this feature already
            # lost two runs to that ambiguity.
            if not self._decode_cap_refused:
                self._decode_cap_refused = True
                logger.warning(
                    "ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP=%d is set but the "
                    "decode group exchanged a row of %d rank(s): no straggler "
                    "can be picked, so no rank will cap.",
                    limit,
                    len(tokens),
                )
            return
        busiest, most = max(enumerate(tokens), key=lambda rt: (rt[1], -rt[0]))
        if most <= 0:
            return
        # Both gates are evaluated on EVERY rank, off the same row, before the
        # `busiest != rank` test -- so the counters below describe the group's
        # situation rather than one rank's view of it, and every rank skips for
        # the same reason at the same tick.
        active = sum(1 for t in tokens if t > 0)
        if active < envs.ATOM_RS_PREFILL_STRAGGLER_MIN_RANKS:
            self._decode_cap_skips["few_active"] += 1
            self._maybe_report_cap_skip(tokens, active, most)
            return
        runner_up = max(t for i, t in enumerate(tokens) if i != busiest)
        if most < envs.ATOM_RS_PREFILL_STRAGGLER_MARGIN * runner_up:
            self._decode_cap_skips["no_margin"] += 1
            self._maybe_report_cap_skip(tokens, active, most)
            return
        if busiest != rank:
            return
        self._decode_seq_cap = limit
        self._decode_cap_ticks += 1
        if self._decode_cap_ticks % _DECODE_CAP_REPORT_EVERY == 1:
            logger.info(
                "straggler decode cap: rank %d holds %d prefill tokens in "
                "flight (most of %s), capping its decode batch to %d seqs "
                "(%d ticks capped so far)",
                busiest,
                most,
                tokens,
                limit,
                self._decode_cap_ticks,
            )

    @property
    def inflight_prefill_tokens(self) -> int:
        """Prefill tokens on this pair's GPU right now, 0 when none.

        The contention signal behind the straggler decode cap
        (ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP): this pair's prefill engine
        shares a device with this process's decode forward, so the rank whose
        figure is largest is the one whose decode is competing with the most
        prefill work. Derived from `prefill_batch_inflight` rather than
        maintained alongside it, so the two cannot disagree.
        """
        if self._inflight_batch_id is None:
            return 0
        return self._inflight_prefill_tokens

    def is_finished(self) -> bool:
        # Kept explicit rather than derived from get_request_counts: unlike the
        # base it deliberately ignores `_rejected` and `deferred_free_blocks`.
        # If a queue is ever added to this scheduler it has to be listed here
        # *and* in get_request_counts.
        return (
            not self.waiting
            and not self.prefill_inflight
            and not self.prefill_partial
            and not self.running
            and not self.prefill_done
        )

    def get_num_unfinished_requests(self) -> int:
        # Derived, so the queue inventory lives in get_request_counts alone.
        # `has_requests` / `has_unfinished_requests` come off the base's chain
        # through this method and need no override of their own.
        return sum(self.get_request_counts())

    def build_prefill_batch(
        self, *, skip_delayer: bool = False, cu_fraction: float | None = None
    ):
        """Plan this tick's prefill batch, or None. Ticks the prefill delayer.

        The rapidserve counterpart of the baseline scheduler's prefill phases
        (`Scheduler._schedule`): resume partials first, then admit new
        requests, sizing both against one token budget. The only difference is
        where the batch goes -- the prefill process, over ZMQ, instead of this
        process's own forward -- so the helpers are the baseline's, called in
        the baseline's order.

        MUST be called every tick on every decode rank, BEFORE any early
        return. It runs a cross-DP `all_reduce` through the delayer, and a rank
        that skips it hangs the ranks that did not.

        Returns a `PrefillBatchMsg` for `DecodeEngineCore` to send, or None.
        The scheduler does no IO of its own, matching how the rest of this
        class hands work back to the engine.

        `cu_fraction` is stamped on the message and nothing else. What THIS
        process's decode forwards run on is the engine's to decide and is
        keyed on the group being busy, not on whether this rank dispatched --
        the decode ranks share a collective of their own, so a rank that
        masked while a peer did not would wedge it.
        """
        from atom.model_engine.disagg_types import PrefillBatchMsg

        # `skip_delayer` is the caller's ALL-REDUCED "some rank is still
        # mid-flight", not this rank's own view. It gates DISPATCH as well as
        # the delayer tick, and both for the same reason: the pair's prefill
        # ranks run one forward per step with an MoE all-to-all spanning all of
        # them, so a rank without a batch does not idle -- it runs a dummy and
        # blocks inside that collective until its peers' real forwards finish.
        # Dispatching as soon as THIS rank frees up therefore buys nothing and
        # splits the group: measured at 4.05 of 8 ranks doing real work per
        # step, 51% prefill occupancy, one ~1.8s blocked dummy per real chunk.
        # Waiting for the group costs a free rank nothing it was not already
        # paying at that collective.
        #
        # Skipping the delayer is also safe only because the flag is
        # group-wide -- its tick is itself a cross-DP all_reduce, so a rank
        # that skipped on its own `prefill_batch_inflight` would desynchronise
        # everyone -- and it spares the coalescing episode: a busy rank reports
        # `prefillable=False`, so the delayer short-circuits on
        # `n_prefillable == 0`, which RESETS `_hold_ticks` / `_stall_count`
        # rather than holding.
        if skip_delayer:
            # A batch is already in flight somewhere, so the fraction it was
            # dispatched under still stands. Leave it alone.
            return None

        # Reached only when every rank is free, so the delayer is deciding for
        # a group that can act on its answer together.
        busy = self.prefill_batch_inflight
        if self.prefill_delayer is not None:
            # Same inputs the non-disagg path builds in Scheduler.schedule();
            # these helpers are not interchangeable with the obvious
            # one-liners. `_waiting_new_token_count` skips sequences this rank
            # could not actually admit -- counting them inflates the cross-rank
            # aggregate and trips the fill target before a real batch has
            # accumulated. `_can_admit_head_prefill` is likewise stricter than
            # a non-empty queue: under a concurrent burst every rank has a full
            # queue, so `bool(self.waiting)` is always True everywhere and the
            # delayer never engages.
            #
            # The partial terms are REAL here, unlike the admission-time call
            # this replaced: chunked prefill is decode's now, so a mid-prompt
            # request is one of ours and its remainder belongs in the aggregate.
            pending_tokens = min(
                self._waiting_new_token_count()
                + self._partial_prefill_remaining_tokens(),
                self.max_num_batched_tokens,
            )
            prefillable = (not busy) and (
                bool(self.prefill_partial) or self._can_admit_head_prefill()
            )
            decision = self.prefill_delayer.should_allow_prefill(
                prefillable=prefillable,
                pending_tokens=0 if busy else pending_tokens,
                running_decode_batch=len(self.running),
                kv_usage=self._kv_usage(),
                has_partial=bool(self.prefill_partial),
                oldest_waiting_age_ms=self._oldest_waiting_prefill_age_ms(),
                # The whole batch budget. The baseline passes `limits.tokens`,
                # which reserves decode's share out of it for a MIXED step;
                # this half schedules prefill alone -- decode's rows are the
                # other process's forward -- so nothing is reserved here.
                prefill_budget=self.max_num_batched_tokens,
            )
            # `.allow`, not the decision itself: it is a `PrefillDecision`
            # NamedTuple, and a non-empty tuple is always truthy -- testing it
            # directly makes the delayer unable to ever veto a prefill, which
            # costs coalescing silently rather than failing.
            if busy or not decision.allow:
                return None
        elif busy:
            return None

        chunks: list = []
        num_batched_tokens = 0
        num_seqs = 0
        # Reset per build, exactly as `Scheduler._schedule` does: the cost
        # limit bounds one batch and a stale one silently shrinks the next.
        self._tick_cost_limit = math.inf
        self._tick_cost = 0.0

        # --- Phase 1: resume partials, before admitting anything new ---
        #
        # Same order as the baseline, and for the same reason: a prompt already
        # holding blocks should finish before another is let in to hold more.
        resumed: list[Sequence] = []
        while self.prefill_partial:
            if num_seqs >= self.max_num_seqs:
                break
            seq = self.prefill_partial[0]
            if seq.status == SequenceStatus.ABORTED:
                self.prefill_partial.popleft()
                self._release_pending_checkpoint(seq)
                self.block_manager.deallocate(seq)
                continue
            chunk = self._plan_prefill_chunk(seq, num_batched_tokens, ChunkKind.NEXT)
            if chunk <= 0:
                break
            self.prefill_partial.popleft()
            resumed.append(seq)
            chunks.append(self._emit_chunk(seq, chunk, first=False))
            num_batched_tokens += chunk
            num_seqs += 1

        # --- Phase 2: admit new requests ---
        admitted: list[Sequence] = []
        while self.waiting:
            if num_seqs >= self.max_num_seqs:
                break
            if num_batched_tokens >= self.max_num_batched_tokens:
                break
            seq = self.waiting[0]
            if seq.status == SequenceStatus.ABORTED:
                self.waiting.popleft()
                continue
            with self._prefill_lock:
                # The hit COUNT, not just its sign. `allocate` defaults it to 0
                # -- "0 if caller didn't call it" -- so dropping it here told
                # `allocate` every block was fresh: it claimed the whole prompt,
                # recorded `num_cached_tokens = 0`, and no request ever reused
                # anything however full the cache was.
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks < 0:
                    break
                if not self.block_manager.allocate(seq, num_cached_blocks):
                    # Disown could not be backed; leave the seq at the front of
                    # waiting to retry once the pool has room.
                    self.block_manager.deallocate(seq)
                    break
                chunk = self._plan_prefill_chunk(
                    seq, num_batched_tokens, ChunkKind.FIRST
                )
                if chunk <= 0:
                    # Nothing of this prompt fits the remaining budget. Hand
                    # the blocks back rather than holding them for a batch that
                    # is already full -- the next build re-admits from scratch.
                    self.block_manager.deallocate(seq)
                    break
                # After the chunk is known, so a prompt that allocated but
                # could not be given a single token is not charged: counted
                # there, a request that was never admitted enters the window as
                # zero reuse and drags the windowed rate toward 0%. Still
                # inside the lock and under the `allocate` that filled every
                # field it reads.
                #
                # Decode's, and only decode's: the prefill process has no
                # BlockManager and is handed the span rather than finding it,
                # so accounting it there too would double-count.
                self._record_cache_reuse(seq)
                # The prefill process drafts into this allocation too. After
                # the chunk check, so a prompt handed straight back does not
                # grow its allocation on the way out.
                self._allocate_prefill_draft_lookahead(seq)
            self.waiting.popleft()
            admitted.append(seq)
            chunks.append(self._emit_chunk(seq, chunk, first=True))
            num_batched_tokens += chunk
            num_seqs += 1

        if not chunks:
            return None

        # Would any of these prompts need a REPLAY -- a forward starting below
        # the point it resumed at, to rebuild what it reads there? Reported
        # rather than assumed: rapidserve does not replay, and a prompt that
        # needs one is prefilled from `num_cached_tokens` with the rows below
        # it never recomputed.
        for seq in admitted:
            self._warn_if_replay_needed(seq)

        batch_id = self._next_prefill_batch_id
        self._next_prefill_batch_id += 1
        self._inflight_batch_id = batch_id
        self._inflight_prefill_tokens = sum(c.num_tokens for c in chunks)
        for seq in (*resumed, *admitted):
            self.prefill_inflight[seq.id] = seq

        _log_sched_batch(
            self.config,
            "prefill",
            {c.seq_id: self.prefill_inflight[c.seq_id] for c in chunks},
            [c.num_tokens for c in chunks],
        )
        return PrefillBatchMsg(
            batch_id=batch_id,
            target_rank=getattr(self.config, "disagg_decode_rank", 0),
            # The fraction the GROUP agreed on before this batch was planned,
            # not one computed here. Both halves take complementary masks off
            # it -- prefill [0, split), decode [split, total) -- so decode's
            # own batches must use the same number for as long as this one is
            # in flight, and every rank must have reached the same number. See
            # `DecodeEngineCore._process_engine_step_inner`.
            #
            # The ARGUMENT, not `self.cu_fraction`: that one is what this
            # process's decode forwards are using right now, which on the tick
            # that dispatches is still "no mask" -- the batch has not left yet.
            cu_stream_fraction=cu_fraction,
            chunks=chunks,
        )

    def _plan_prefill_chunk(
        self, seq: Sequence, num_batched_tokens: int, kind: ChunkKind
    ) -> int:
        """How many tokens of `seq` this batch should forward, or 0.

        The baseline's three stacked clamps, in the baseline's order, through
        the baseline's helpers -- budget first, rung inside it. The order is
        not cosmetic: taken the other way round, a rung further out than one
        batch allows produces a chunk nothing can schedule, and the caller's
        `break` parks it at the head of the queue forever. A 226k prompt
        against a 16k budget asks for its 221184-token rung, never fits, and
        every request behind it stops too.
        """
        start = seq.num_cached_tokens
        num_new_tokens = self._new_prefill_tokens(seq, start)
        if num_new_tokens <= 0:
            return 0
        # The whole batch budget: the decode-first reservation `budget` exists
        # for a step that batches prefill and decode together, and this half
        # schedules only prefill -- decode's rows are the OTHER process's
        # forward and take none of this budget.
        room = self._prefill_room(
            num_batched_tokens, start, self.max_num_batched_tokens
        )
        chunk = self._prefill_chunk_for_budget(
            num_new_tokens,
            room,
            num_batched_tokens,
            history_len=start,
            kind=ChunkKind.WHOLE if self._requires_atomic_prefill(seq) else kind,
        )
        if not chunk:
            return 0
        # Shorten to the furthest checkpoint rung this chunk can reach. Same
        # call the non-disagg path makes, now that the half computing the chunk
        # is the half holding the BlockManager -- which is the whole reason the
        # speculative `prefill_cuts` ladder this replaced had to exist.
        chunk = self._finalize_prefill_chunk(seq, start, chunk)
        if chunk <= 0:
            return 0
        self._tick_cost += self._chunk_cost(start, chunk)
        return chunk

    def _emit_chunk(self, seq: Sequence, chunk: int, *, first: bool):
        """Turn a planned chunk into a wire record, and book its consequences.

        Everything decode must remember about a dispatched chunk is recorded
        here, at the one point where the span is known for certain:

        - the span itself, so the completion does not have to reconstruct it;
        - the checkpoint image this chunk SCATTERS (reserved when the previous
          chunk was planned) and the one it PRODUCES (reserved now, carried on
          the Sequence, attached to the next chunk);
        - `pending_hash_start`, the offset the hashes will be published from.
        """
        from atom.model_engine.disagg_types import PrefillChunk

        start = seq.num_cached_tokens
        end = start + chunk
        is_final = end >= seq.num_tokens

        # The image owed to THIS chunk: produced by the chunk that ended at
        # `start`, scattered at the head of this one. `build()` drains state
        # maintenance before the forward, so on one stream the order is: chunk
        # ending at the rung, scatter, chunk after it. No event and no sync.
        store_op = seq.pending_checkpoint_op
        store_hash = seq.pending_checkpoint_hash
        seq.pending_checkpoint_op = None
        seq.pending_checkpoint_hash = 0

        # The image this chunk PRODUCES, for the next one to scatter. Never on
        # the final chunk: a rung at the prompt's end has no pass after it, and
        # decode files that boundary itself from the slot prefill leaves behind.
        if not is_final:
            self._reserve_chunk_checkpoint(seq, end)

        # Recorded BEFORE the dispatch advances anything, because it is the
        # offset the publish needs and `num_cached_tokens` is about to move
        # past it. The non-disagg path gets this for free by publishing before
        # it advances; here the forward happens in another process, so the
        # offset has to be carried.
        seq.pending_hash_start = start
        self._inflight_spans[seq.id] = (start, end, store_hash)

        seq.type = SequenceType.PREFILL
        seq.status = SequenceStatus.RUNNING
        next_token_id = -1
        if self.drafter_needs_next_token and not is_final:
            next_token_id = int(seq.token_ids[end])
        return PrefillChunk(
            seq_id=seq.id,
            start=start,
            num_tokens=chunk,
            is_final_chunk=is_final,
            block_table=list(seq.block_table) if first else None,
            state_slots=list(seq.state_slots),
            store_op=store_op,
            next_token_id=next_token_id,
        )

    def _reserve_chunk_checkpoint(self, seq: Sequence, cut: int) -> None:
        """Reserve the image the chunk ending at `cut` produces, if any.

        One rung, for one chunk -- where this used to walk the prompt's whole
        ladder at admission and ship every rung speculatively. That ladder
        existed only because the half sizing the chunk (prefill) could not ask
        a BlockManager anything; now that decode sizes it, the rung is simply
        wherever `_finalize_prefill_chunk` just stopped the chunk, and it is
        known to be real rather than guessed at.

        Failure is always "one fewer checkpoint", never an error: no
        coordinator, a disabled one, a chain too short or a pool with no room
        all leave nothing pending and the next chunk simply scatters nothing.
        """
        bm = self.block_manager
        cp = bm.paged_state_checkpoints
        # `is None` is not the same question as "is this doing anything". The
        # coordinator is CONSTRUCTED whenever the model has a checkpoint spec
        # and carries `enabled = enable_prefix_caching and num_state_slots > 0`,
        # so without prefix caching it exists, answers every call, and stores
        # nothing -- reserving against it would pin units no one can ever
        # resume from.
        if cp is None or not cp.enabled:
            return
        if cut % bm.hash_block_size:
            # A checkpoint is filed under a block hash, so a rung off the hash
            # grid has nothing to file it under. `_finalize_prefill_chunk`
            # lands on the grid when it cuts; a chunk stopped by the budget
            # alone generally does not, and that is the common case.
            return
        h, op = bm.reserve_prefill_checkpoint(seq, cut)
        if op is None:
            # The pool had no room. The rung is dropped and this prompt simply
            # is not resumable there -- visible as a shorter ladder than the
            # non-disagg path's, so say so.
            logger.warning(
                "[prefill-cut] seq %s: rung %d could not reserve an image "
                "(state pool full) and will not be written",
                seq.id,
                cut,
            )
            return
        seq.pending_checkpoint_op = op
        seq.pending_checkpoint_hash = h
        logger.info(
            "[prefill-cut] seq %s: rung %d reserved prompt=%d cached=%d",
            seq.id,
            cut,
            seq.num_prompt_tokens,
            seq.num_cached_tokens,
        )

    def _release_pending_checkpoint(self, seq: Sequence) -> None:
        """Hand back an image whose scatter is never going to run.

        A reservation is made one chunk ahead of the chunk that writes it, so a
        sequence that dies in between -- aborted, preempted, refused a chunk --
        leaves units pinned under a hash nobody will ever publish.
        """
        if seq.pending_checkpoint_op is None:
            return
        cp = self.block_manager.paged_state_checkpoints
        if cp is not None:
            cp.unindex(seq.pending_checkpoint_hash)
        seq.pending_checkpoint_op = None
        seq.pending_checkpoint_hash = 0

    def _warn_if_replay_needed(self, seq: Sequence) -> None:
        """Report a prompt rapidserve is about to prefill without replaying.

        Decode is the only half that can answer this -- `replay_start` is a
        BlockManager method. Nothing acts on the answer and `PrefillChunk`
        carries no replay field, so a prompt that needs one is prefilled from
        `num_cached_tokens` with the rows below it never recomputed. Reported
        rather than assumed: the non-disagg path covers two cases, and whether
        either arises here is a question for the log, not for inference.
        """
        try:
            rs = self.block_manager.replay_start(
                seq, seq.num_cached_tokens, hit=seq.num_cached_tokens > 0
            )
        except Exception:
            # A probe must not affect scheduling.
            logger.warning("[replay] probe failed", exc_info=True)
            return
        if rs < seq.num_cached_tokens:
            logger.warning(
                "[replay] role=%s seq=%s WOULD BE REQUIRED but rapidserve "
                "does not replay: resume=%d, forward should start at %d "
                "(%d rows), prompt=%d",
                _sched_role(self.config),
                seq.id,
                seq.num_cached_tokens,
                rs,
                seq.num_cached_tokens - rs,
                seq.num_prompt_tokens,
            )

    def on_prefill_batch_done(self, done) -> None:
        """Hand a completed batch to the engine thread. Called from the socket.

        Deliberately does nothing else. Everything a completion implies --
        publishing block hashes, settling checkpoint records, promoting to
        `running` -- mutates the block pool and the checkpoint coordinator that
        the engine thread allocates out of in `build_prefill_batch`. Doing that
        work here raced it; the previous version could only route around the
        race by deferring the publish alone and left the rest unlocked.
        """
        self.prefill_completions.put(done)

    def drain_prefill_completions(self) -> None:
        """Apply every batch that has retired. Engine thread, before scheduling.

        `PrefillBatchDone` is a GPU-completion signal: the prefill process
        calls `prefill_forward` synchronously and that call ends in a blocking
        `stream.synchronize()`, so the KV and the state images this settles are
        real by the time the message exists. The guarantee is batch-granular,
        which is why the message is too.
        """
        while True:
            try:
                done = self.prefill_completions.get_nowait()
            except queue.Empty:
                break
            if done.batch_id != self._inflight_batch_id:
                # Only one batch is ever outstanding, so this cannot happen
                # without the two sides having diverged about what was sent.
                logger.error(
                    "Decode: PrefillBatchDone for batch %s but %s is in "
                    "flight; dropping",
                    done.batch_id,
                    self._inflight_batch_id,
                )
                continue
            for result in done.results:
                self._apply_chunk_result(result)
            # A chunk dispatched but not reported back would otherwise be
            # dropped here without reaching any queue: never decoded, never
            # freed, and invisible except as a request that stops. Prefill
            # answers every chunk, so this is a contract check -- but it is the
            # one place the loss could happen silently.
            unanswered = set(self.prefill_inflight) - {r.seq_id for r in done.results}
            for seq_id in unanswered:
                seq = self.prefill_inflight[seq_id]
                logger.error(
                    "Decode: batch %s returned no result for seq %s; releasing "
                    "its blocks rather than leaking them",
                    done.batch_id,
                    seq_id,
                )
                self._release_pending_checkpoint(seq)
                self.block_manager.deallocate(seq)
            # Summed BEFORE the spans are cleared: the delayer's adaptive admit
            # policy means these by `tokens`, and the baseline passes its own
            # `total_tokens_num_prefill` here.
            executed_tokens = sum(
                end - start for start, end, _ in self._inflight_spans.values()
            )
            self._inflight_batch_id = None
            self.prefill_inflight.clear()
            self._inflight_spans.clear()
            # Arm post-prefill decode protection only now. A delayer FIRE
            # merely grants a dispatch; this is the point at which a prefill
            # forward has actually completed, which is what the baseline's
            # own call site means by it.
            #
            # `decoded` stays at its default False: this forward ran on the
            # PREFILL process, which never decodes, so the post-prefill decode
            # protection interval is always the right thing to arm.
            if self.prefill_delayer is not None:
                self.prefill_delayer.notify_prefill_executed(executed_tokens)

    def _apply_chunk_result(self, result) -> None:
        """Settle one chunk: its checkpoint, its hashes, and where it goes next."""
        seq = self.prefill_inflight.get(result.seq_id)
        if seq is None:
            logger.error("Decode: PrefillChunkResult for unknown seq %s", result.seq_id)
            return
        start, end, store_hash = self._inflight_spans[result.seq_id]
        if result.prefill_pos != end:
            # Decode planned the span, so this is a cross-check on a contract
            # both sides are meant to be holding, not a position to adopt.
            logger.error(
                "Decode: seq %s reported prefill_pos=%d but the dispatched "
                "chunk ends at %d; the two sides have diverged",
                result.seq_id,
                result.prefill_pos,
                end,
            )

        # The image this chunk scattered is on the device now, so the record
        # may be armed for the next `complete_inflight`. Per-chunk evidence,
        # which is what `PageUnitStore.mark_inflight` is written to demand.
        if store_hash:
            cp = self.block_manager.paged_state_checkpoints
            if cp is not None:
                cp.settle_prefill_store(store_hash)

        # Publish the blocks this chunk filled, from its own start offset.
        # `hash_blocks` reads its base off `num_cached_tokens`, which is about
        # to move past this chunk -- so the offset is handed in explicitly,
        # through the same `start_tokens` override pipeline parallelism uses
        # for the identical reason.
        if seq.block_table and end > start:
            # The prefix below `start` is already in the index -- being found
            # there is what the hit WAS -- so it counts as hashed whether or
            # not this call publishes anything. `hash_blocks` advances the
            # watermark only on the path that publishes, and a request resuming
            # entirely from cache takes the other one: left at 0,
            # `hash_decode_blocks` reads that as "nothing has ever been hashed"
            # and re-hashes the whole prompt on the first decode step.
            seq.num_hashed_tokens = max(seq.num_hashed_tokens, start)
            self.block_manager.hash_blocks(seq, end - start, start_tokens=start)
        seq.pending_hash_start = -1
        seq.num_cached_tokens = end

        if seq.status == SequenceStatus.ABORTED:
            self._release_pending_checkpoint(seq)
            self.block_manager.deallocate(seq)
            return

        if not result.is_final:
            # Real KV, possibly an image, but no token: the request is not
            # decodable yet. It goes back in the queue the next batch build
            # draws from first.
            seq.is_partial_prefill = True
            self.prefill_partial.append(seq)
            return

        seq.is_partial_prefill = False
        # -1 is the producer saying it sampled nothing
        # (ATOM_RS_DECODE_SAMPLES_T0): this sequence's T0 will be produced by
        # its FIRST DECODE STEP, from the last prompt position, so nothing is
        # appended here. The staging window then falls on
        # `[last prompt token, EOS x mtp_k]` rather than `[T0, drafts x
        # mtp_k]` -- `offset = num_tokens - num_rejected - num` takes the last
        # `mtp_k + 1` entries of `token_ids` either way, so the shape, the
        # graph bucket and `context_lens` are all unchanged; only which row
        # emits moves, from T0 to the prompt's final token.
        decode_samples_t0 = result.sampled_token_id < 0
        if not decode_samples_t0:
            seq.append_token(result.sampled_token_id)
        seq.is_first_decode = True
        # T0 lives in seq.token_ids (so the first decode forward reads it as
        # input), but no postprocess ever sees it in a fwd_output: with
        # deferred output this seq has idx=None on its first decode step and
        # `continue`s before any stream output is built, so T0 would never be
        # emitted and every completion would silently lose its first token.
        # Mark it for injection so the first postprocess that does carry a
        # token for this seq prepends T0 to new_tokens.
        #
        # NOT set when decode samples T0: that token comes out of a real
        # `fwd_output` through the ordinary path, and injecting it as well
        # would emit it twice.
        if not decode_samples_t0:
            seq._injected_t0 = result.sampled_token_id
        if self.mtp_k > 0:
            # schedule() always asks for mtp_k+1 query tokens, and the per-seq
            # count CANNOT be shrunk for plain MTP: the q-shrink offset
            # correction (model_runner.py) and the defensive index clamp
            # (drafter.py) are both gated on the DSpark drafter, so
            # EagleProposer would scatter an out-of-range anchor index and
            # fault the GPU. So the seq must always arrive with mtp_k drafts.
            #
            # Prefer the real drafts the prefill process proposed. The fallback
            # stays because it must: rejection sampling makes draft *quality*
            # irrelevant to correctness, so placeholders are simply rejected,
            # at the cost of one unspeculated step.
            drafts = [int(d) for d in (result.draft_token_ids or [])][: self.mtp_k]
            if len(drafts) < self.mtp_k:
                drafts += [self.eos_token_id] * (self.mtp_k - len(drafts))
            for d in drafts:
                seq.append_token(int(d))
            seq.spec_token_ids = np.asarray(drafts, dtype=np.int32)
            # Declare those trailing slots as placeholders.
            # `num_placeholder_tokens` is "the only width that describes what is
            # actually there": at 0, the `mtp_k` drafts just appended count as
            # REAL tokens in `seq.num_tokens`, and `num_tokens` is what the
            # batch turns into `context_lens`. So the first decode step is told
            # its context is `mtp_k` tokens longer than the KV that exists, and
            # every query position -- including position 0, whose logits produce
            # the emitted token -- attends past the end of the prompt.
            #
            # Width is `mtp_k`, not `len(drafts)`: the padding above is
            # `eos_token_id`, so a short draft list still occupies the full
            # window and counting only the real ones leaves that EOS behind as
            # context. T0 is excluded -- it is a real generated token.
            seq.num_placeholder_tokens = self.mtp_k
        if not decode_samples_t0:
            # The producer sampled T0, so first-token time is now. When DECODE
            # samples it instead, leave this at 0.0 and let `postprocess` set
            # it (`num_tokens - num_prompt_tokens >= 1 and first_token_time ==
            # 0.0`) on the step that actually produces the token -- stamping
            # it here would charge TTFT at promotion, before the token exists,
            # and flatter exactly the change being measured.
            seq.first_token_time = time.time()
        self.prefill_done.append(seq)

    def preempt(self, seq: Sequence) -> bool:
        """Drop what a preemption invalidates: a pending T0, a pending image.

        A preempted sequence is re-prefilled from scratch and will emit its
        first token through the normal path. Carrying `_injected_t0` across the
        preempt/resume boundary would prepend T0 to the output a second time,
        and carrying a checkpoint reservation would pin units under a hash for
        a chunk that is never going to run.

        Overridden here rather than in Scheduler.preempt so the disagg fix
        cannot affect the non-disagg path.

        After `super()`, not before: the base returns False for a sequence it
        declines to preempt (`_is_preemptable`), and that one stays running
        with its T0 still owed.
        """
        if not super().preempt(seq):
            return False
        seq._injected_t0 = None
        self._release_pending_checkpoint(seq)
        return True

    def _schedule(self):
        """Schedule decode-only batches.

        Prefill is scheduled by `build_prefill_batch`, which the engine calls
        just before this and which dispatches to the other process -- so this
        method only ever sees the `running` queue, and a mid-prompt sequence
        never reaches it (it waits in `prefill_partial` instead).

        Overrides the base `_schedule`, so the inherited `schedule()` still
        closes the throughput window on every one of the returns below.
        """

        # This override does not call `super()._schedule()`, but it does route
        # through the same `block_manager.allocate` and the same `postprocess`,
        # so it owes the state pool the same two hooks. Without this one the
        # pins taken by every resume accumulate forever and admission starves.
        self.block_manager.complete_previous_state_batch()

        while self.prefill_done:
            seq = self.prefill_done.popleft()
            seq.status = SequenceStatus.RUNNING
            seq.type = SequenceType.DECODE
            # Append the first generated token sampled by the prefill process.
            # In non-disagg mode, Scheduler.postprocess() does this after the
            # prefill forward (is_deferred_out=True always appends one placeholder
            # that is later overwritten with the real token from the async queue).
            # In disagg mode the prefill process ran sampling and sent us the real
            # token; appending it here puts num_tokens, context_lens, and
            # slot_mapping in the same state as non-disagg before the first decode
            # step.
            self.running.append(seq)

        if not self.running:
            return None

        # Serialisation diagnostic: no decode anywhere while the group holds a
        # prefill batch, so the pair runs the two one after the other the way
        # the non-rapidserve baseline does. AFTER the promotion and the state
        # hooks above, which are owed on every tick whatever this decides --
        # returning before them is how the resume pins accumulate and
        # admission starves.
        #
        # `group_prefill_busy` is the REDUCED flag the engine publishes, so
        # every rank suppresses on the same tick. See
        # ATOM_RS_NO_DECODE_DURING_PREFILL for what it is meant to tell us.
        if envs.ATOM_RS_NO_DECODE_DURING_PREFILL and self.group_prefill_busy:
            self._no_decode_ticks += 1
            if self._no_decode_ticks % _DECODE_CAP_REPORT_EVERY == 1:
                logger.info(
                    "ATOM_RS_NO_DECODE_DURING_PREFILL: suppressed decode on "
                    "%d ticks so far (prefill in flight somewhere in the "
                    "group); this is a DIAGNOSTIC, not a serving mode",
                    self._no_decode_ticks,
                )
            return None

        scheduled_seqs: dict[int, Sequence] = {}
        num_scheduled_tokens: list[int] = []
        scheduled_spec_decode_tokens: dict[int, np.ndarray] = {}

        # This tick's seq bound. Normally `max_num_seqs`, which the running
        # queue is already under, so every running sequence is scheduled and
        # the queue's order is immaterial. Under the straggler cap it is far
        # smaller and sequences ARE left behind, which is what makes the
        # restore below load-bearing (`settle_decode_cap`).
        capped = self._decode_seq_cap
        seq_budget = (
            self.max_num_seqs if capped is None else min(capped, self.max_num_seqs)
        )

        with self._prefill_lock:
            while self.running and len(scheduled_seqs) < seq_budget:
                seq = self.running.popleft()
                while not self.block_manager._has_page_units(
                    self.block_manager.append_blocks_needed(
                        seq, self.mtp_k + 1, self.draft_lookahead
                    )
                ):
                    logger.warning("Cannot allocate")
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        self.preempt(seq)
                        break
                else:
                    if self.use_spec and seq.spec_token_ids.size > 0:
                        scheduled_spec_decode_tokens[seq.id] = seq.spec_token_ids
                    num_new_tokens = self.mtp_k + 1
                    self.block_manager.may_append(
                        seq, num_new_tokens, lookahead=self.draft_lookahead
                    )
                    scheduled_seqs[seq.id] = seq
                    seq.type = SequenceType.DECODE
                    num_scheduled_tokens.append(num_new_tokens)

        if not scheduled_seqs:
            return None

        self._restore_running(scheduled_seqs.values(), capped=capped is not None)

        total_tokens_num_decode = sum(num_scheduled_tokens)

        _log_sched_batch(self.config, "decode", scheduled_seqs, num_scheduled_tokens)
        self._check_draft_writes_allocated(scheduled_seqs.values())
        decode_batch = ScheduledBatch(
            seqs=scheduled_seqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_tokens_num=total_tokens_num_decode,
            total_tokens_num_decode=total_tokens_num_decode,
            total_seqs_num=len(scheduled_seqs),
            total_seqs_num_decode=len(scheduled_seqs),
            num_spec_step=self.mtp_k,
            is_deferred_out=self.is_deferred_out,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            cu_stream_fraction=self.cu_fraction,
            state_maintenance_ops=self.block_manager.take_state_maintenance_ops(),
        )
        # Both flags, not just one. `ScheduledBatch.__init__` snapshots
        # `state_fork_src` for every seq exactly as it snapshots
        # `is_first_decode`, and each describes ONE forward -- so each has to be
        # cleared once that snapshot has been taken. The base `_schedule` clears
        # both here; this override cleared only the second, so a forked sequence
        # kept reporting the fork on every later decode step and
        # `_V4Attention` kept sourcing its state from the fork's slot instead of
        # the sequence's own ("every later batch for the same seq must read and
        # write the same slot again").
        #
        # Reachable only with prefix caching: the fork is set in
        # `StateSlotPool.checkpoint`, behind `applies(seq)` -- whose pool is
        # built with `enabled=self.enable_prefix_caching` -- and
        # `transfer.forks`. Prefix caching defaults ON, so that is most runs.
        self._consume_state_forks(scheduled_seqs)
        self._consume_first_decode(scheduled_seqs)
        return (decode_batch, scheduled_seqs)
