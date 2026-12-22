# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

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

import itertools
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from atom.config import Config
from atom.kv_transfer.disaggregation import KVConnectorOutput, kv_config_has_producer
from atom.metrics.scheduler import SchedulerMetrics
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.engine_stats import EngineStats
from atom.model_engine.multimodal_runtime import prefill_media_payload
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
from atom.utils import envs

if TYPE_CHECKING:
    from atom.model_engine.prefill_delayer import PrefillDelayer

logger = logging.getLogger("atom")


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
    `DecodeEngineCore._process_engine_step`, with both operands reduced across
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


def _straggler_decode_cap(
    own_cost: float, rank_costs: Iterable[float], max_num_seqs: int
) -> int:
    """Decode sequences this rank may schedule, given every rank's prefill cost.

    Called once per tick from `DecodeEngineCore._process_engine_step`, with
    `rank_costs` carrying each decode rank's IN-FLIGHT prefill cost as exchanged
    by `_sync_decode_group_state`. Pure, so the policy can be pinned without a
    GPU or a process group.

    The problem: under the paired topology both halves run in lockstep -- every
    prefill rank forwards every step through a shared MoE all-to-all, and so
    does every decode rank -- so a rank holding a much costlier prefill than its
    peers sets the pace for the whole group twice over. Its decode forward
    contends with that oversized prefill on one GPU, and because no rank
    dispatches until ALL are free (`DecodeGroupState.busy`), its prefill
    finishing late delays the group's next dispatch too.

    The response: shrink that rank's decode batch so its decode forward stops
    competing with the prefill it shares a device with. What that actually buys
    is narrower than it looks, and the narrowness is the point --
    `ForwardMode.decide` MAXes `scheduled_bs` across the DP group and rounds it
    onto the shared CUDAGraph ladder, so a throttled rank still runs its PEERS'
    width. The dense GEMMs, the MoE collective and the LM head do not shrink.
    Attention does: pad rows are zero-length queries, so KV reads follow the
    REAL batch, and at agentic context lengths MLA decode is KV-read bound. The
    win is the GPU time that frees on the contended device, not a smaller
    forward.

    Comparator deliberately mirrors `Scheduler._balance_prefill_step`, which
    shrinks a costly rank's prefill CHUNK off the same shape of target, so the
    two policies cannot drift on what "straggler" means.

    The absolute floor is an anti-flap backstop for a group whose ranks are all
    nearly idle; the relative term is what makes this a comparison with the
    other ranks rather than with a constant.

    Never returns 0. Zero would have this rank skip a forward its peers entered
    and wedge the MoE collective inside it -- 1 is the floor the lockstep
    imposes, which is why "one decode" is the right shape for the policy rather
    than a tuning choice. `ATOM_RS_STRAGGLER_DECODE_CAP=0` means "do not
    throttle", and is handled by the caller, not here.
    """
    cap = envs.ATOM_RS_STRAGGLER_DECODE_CAP
    if cap <= 0:
        return max_num_seqs
    # Ranks holding no prefill are not part of the comparison: including their
    # zeros drags the mean down and makes every prefilling rank a straggler.
    costs = [c for c in rank_costs if c > 0]
    if len(costs) < 2 or own_cost <= 0:
        # One rank prefilling (or none) means there is nobody to be a straggler
        # relative to. Also the symmetric topology, whose `rank_costs` is this
        # rank's own single value.
        return max_num_seqs
    target = min(
        max(costs), sum(costs) / len(costs) * (1 + envs.ATOM_RS_STRAGGLER_SLACK)
    )
    # STRICTLY above, and only then by the floor. `target` is capped at the
    # costliest rank, so on a balanced group it IS that rank's own cost -- and a
    # `>=` here would throttle the costliest rank of a perfectly even group,
    # every step, which is the opposite of the policy. The floor alone does not
    # save it: at ATOM_RS_STRAGGLER_MIN_COST=0 a zero margin passes.
    if own_cost <= target or own_cost - target < envs.ATOM_RS_STRAGGLER_MIN_COST:
        return max_num_seqs
    # Clamped, not asserted: `max_num_seqs` is 1 on some configurations and a
    # cap above it is simply not a throttle.
    return max(1, min(cap, max_num_seqs))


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
        state_seqs = [
            seq
            for seq in seqs.values()
            if seq.has_per_req_cache and seq.state_slot >= 0
        ]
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

        self.is_first_decode_without_local_prefill = [
            seq.is_first_decode for seq in seqs.values()
        ]
        self.mrope_positions_by_req = {
            seq.id: seq.mrope_positions
            for seq in seqs.values()
            if getattr(seq, "mrope_positions", None) is not None
        }
        self.mrope_position_deltas = {
            seq.id: getattr(seq, "mrope_position_delta", 0)
            for seq in seqs.values()
            if getattr(seq, "mrope_positions", None) is not None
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
        for i, (seq, num) in enumerate(zip(seqs.values(), num_scheduled_tokens)):
            if seq.type == SequenceType.PREFILL:
                offset = self.num_cached_tokens[i]
            else:
                offset = seq.num_tokens - num_rejected[i] - num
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

        self.connector_meta_output = connector_meta_output
        self.finished_recving_kv_req_ids: list[int] = []

        self.is_dummy_run = is_dummy_run
        self.num_spec_step = num_spec_step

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
        # Set after construction by `DecodeEngineCore._process_engine_step`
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
        # RapidServe: did the prefill-straggler throttle cap this batch?
        # Set by `DecodeScheduler._schedule`, consumed only by the `decode[]`
        # trace label (`thr=`).
        #
        # The label needs its own field because a throttled step and a
        # naturally small one are otherwise indistinguishable, and
        # `/analyze-decode-overlap` groups kernels by batch size -- so without
        # this the policy's own effect would be invisible in exactly the trace
        # taken to measure it. False, not None: every batch this scheduler
        # builds answers the question, and the non-rapidserve path never reaches
        # the label's `thr=` branch anyway.
        self.decode_throttled: bool = False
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
                if i < total_seqs_num_decode or seq.prefill_gpu_complete:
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


class ScheduledBatchOutput:
    """Token-level results from a single forward pass.

    Attributes:
        token_ids: Mapping of request ID -> accepted token IDs.
        draft_token_ids: Speculative draft tokens (one row per request).
        num_rejected: Per-request count of rejected speculative tokens.
        num_bonus: Per-request count of bonus accepted tokens.
        is_deferred_out: Whether output was deferred from a previous step.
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
    ):
        self.req_ids = req_ids
        self.token_ids = token_ids
        self.draft_token_ids = draft_token_ids
        self.num_rejected = num_rejected
        self.num_bonus = num_bonus
        self.is_deferred_out = is_deferred_out
        self.is_prev_prefill = is_prev_prefill
        self.logprobs = logprobs  # Optional[dict[int, float]]
        # DSpark Phase 2: {req_id: ell_r} from this step's propose() — the
        # scheduler-chosen verify length per request. Rides back to the
        # (main-process) scheduler so the NEXT step can size each request's
        # verification to ell_r+1. None when DSpark scheduling is off.
        self.dspark_ell = dspark_ell
        # O(1) lookup: req_id -> index (lazy-built on first access)
        self._req_id_to_idx: dict[int, int] | None = None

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

    def __init__(
        self,
        config: Config,
        *,
        state_runtime: StateRuntime = DEFAULT_STATE_RUNTIME,
    ):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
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
        self.block_manager = BlockManager(
            config,
            state_runtime=state_runtime,
        )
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
        # does not follow the runner's deferred-output decision, which
        # additionally asks whether the model keeps recurrent state.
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
        # True when this engine both drafts and verifies; False under PP
        # (which only drafts for handoff to the decode node).
        pp_size = getattr(config, "pipeline_parallel_size", 1)
        self.spec_decode_local = self.use_spec and pp_size == 1
        if self.use_spec and not self.spec_decode_local:
            logger.info(
                "Speculative decoding: drafting only (pipeline_parallel_size=%d). "
                "Drafts are produced for handoff; this engine verifies none.",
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
        self.profile_active = False
        # Cache the env flag once (env vars are fixed at process start) so the
        # per-iteration compute_detailed_aggregates never pays an os.getenv.
        self._detailed_annotation_enabled = envs.ATOM_ENABLE_DETAILED_ANNOTATION

        self.enable_chunked_prefill = config.enable_chunked_prefill
        # Running seqs currently mid-prefill; counter lets schedule() skip the
        # running-queue scan on pure-decode steps.
        self._partial_prefill_count: int = 0
        self._schedule_tick: int = 0

        self._num_parked_remote_kv: int = 0

        # Under PP the head keeps pp_size batches in flight, so schedule() must
        # advance chunked-prefill progress itself rather than defer it to
        # postprocess, else back-to-back schedules re-issue the same chunk.
        self.advance_on_schedule: bool = (
            getattr(config, "pipeline_parallel_size", 1) > 1
        )
        # Seq ids whose sampled token is in flight; the decode scheduler skips
        # them until the head releases the id after postprocess, so a seq is
        # never decoded against a token not yet appended.
        self._pp_inflight_token_block: set[int] = set()

        from atom.utils.forward_context import get_kvconnector

        self.kv_connector = get_kvconnector("scheduler", config)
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
            cache_hit_rate_window=config.cache_hit_rate_window,
            pool_pressure=self.block_manager.pool_pressure,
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
        self._local_prefill_coalescing = False
        self._inflight_prefix_wait: dict[int, int] = {}

    def set_prefill_delayer(self, delayer: PrefillDelayer | None) -> None:
        self.prefill_delayer = delayer
        self._local_prefill_coalescing = delayer is not None and delayer.is_local
        self._inflight_prefix_wait = {}

    def _wait_for_inflight_prefix(self, seq: Sequence, cached_tokens: int) -> bool:
        """Bounded wait for a hybrid producer's planned prompt-end checkpoint."""
        bm = self.block_manager
        delayer = self.prefill_delayer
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
                self._inflight_prefix_wait.setdefault(
                    seq.id, self._schedule_tick + delayer.ttft_max_ticks
                )
                return True
        return False

    def _waiting_prefills(self):
        for seq in self.waiting:
            if (
                seq.status
                not in (SequenceStatus.ABORTED, SequenceStatus.WAITING_FOR_REMOTE_KVS)
                and self._unschedulable_reason(seq) is None
            ):
                yield seq

    def _local_prefill_pending_work(self) -> tuple[bool, int]:
        """Count probed work; a bounded scan never invents fill for unseen work."""
        budget = self.max_num_batched_tokens
        pending = 0
        if self._partial_prefill_count:
            for seq in self.running:
                if not seq.is_partial_prefill:
                    continue
                resume = seq.num_cached_tokens
                start = self.block_manager.replay_start(seq, resume, hit=False)
                chunk = self._partial_prefill_chunk(seq, start, resume, pending)
                if not chunk:
                    break
                chunk = self._preview_prefill_chunk(seq, start, resume, chunk)
                pending += chunk
                if pending >= budget:
                    break
        prefillable = pending > 0
        if pending >= budget or len(self.running) >= self.max_num_seqs:
            return prefillable, min(pending, budget)
        probed_tokens = 0
        slots = self.max_num_seqs - len(self.running)
        for seq in self._waiting_prefills():
            offload_resume = self._is_offload_prefill_resume(seq)
            if offload_resume:
                resume = self._offload_prefill_start(seq)
                cached = self.block_manager.replay_start(seq, resume, hit=False)
            else:
                if probed_tokens >= budget:
                    break
                cached_blocks = self.block_manager.can_allocate(
                    seq, record=False, reuse_hashes=True
                )
                probed_tokens += seq.num_tokens
                if cached_blocks < 0:
                    break  # Phase 2 also stops at the first allocation refusal.
                if slots <= self._num_parked_remote_kv:
                    # A connector query can pin remote KV, so leave it to
                    # admission. Do not count uncertain remote-slot fit as
                    # fill or mistake an individually fitting request for idle.
                    prefillable = True
                    break
                resume = cached_blocks * self.block_manager.hash_block_size
                cached = self.block_manager.replay_start(seq, resume, hit=True)
            remaining = (
                seq.num_tokens - cached
                if offload_resume
                else self._new_prefill_tokens(seq, cached, resume)
            )
            chunk = self._prefill_chunk_for_budget(remaining, budget - pending, pending)
            if (
                chunk is None
                or (self._requires_atomic_prefill(seq) and chunk < remaining)
                or cached + chunk <= resume
            ):
                break
            chunk = self._preview_prefill_chunk(seq, cached, resume, chunk)
            prefillable = True
            pending += chunk
            slots -= 1
            if pending >= budget:
                return True, budget
            if slots == 0:
                break
        return prefillable, pending

    def _offload_prefill_start(self, seq: Sequence) -> int:
        if seq.num_cached_tokens < seq.num_tokens:
            return seq.num_cached_tokens
        hbs = self.block_manager.hash_block_size
        return max(0, (seq.num_tokens - 1) // hbs * hbs)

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
        keeps when the two differ. `hit`: it resumes at a prefix hit."""
        resume = seq.num_cached_tokens
        seq.replay = (
            Replay(
                resume,
                hit and self.block_manager.state.transfer.replays,
                tuple(
                    seq.token_ids[max(0, start - self.replay_history_tokens) : start]
                ),
            )
            if start < resume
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

    def _prefill_room(self, batched_tokens: int, start: int) -> int:
        """New tokens a seq whose chunk starts at `start` may still add this
        tick: the batch budget, and under cost balancing the cost left to the
        step's target (largest k with `_chunk_cost(start, k)` <= what is left),
        but never below the balancing floor of `_balance_min_tokens`."""
        cap_room = self.max_num_batched_tokens - batched_tokens
        if self._tick_cost_limit == math.inf:
            return max(cap_room, 0)
        left = self._tick_cost_limit - self._tick_cost
        room = 0
        if left > 0:
            a = self._balance_token_weight + start
            room = int(math.sqrt(a * a + 2.0 * left) - a)
        room = max(room, self._balance_min_tokens - batched_tokens)
        return max(min(room, cap_room), 0)

    def _estimate_prefill_chunk_cost(self) -> float:
        """Cost of the chunk this rank would prefill with the whole batch
        budget: resumable partials first, then the head of `waiting`, probing
        the prefix cache without recording (`can_allocate(record=False)`). An
        estimate -- the real admission may park or skip some of these seqs."""
        token_cap = self.max_num_batched_tokens
        tokens, cost = 0, 0.0
        if self._partial_prefill_count > 0:
            for seq in self.running:
                if not seq.is_partial_prefill:
                    continue
                remaining = seq.num_tokens - seq.num_cached_tokens
                if 0 < self.long_prefill_token_threshold < remaining:
                    remaining = self.long_prefill_token_threshold
                k = min(remaining, token_cap - tokens)
                if k <= 0:
                    return cost
                cost += self._chunk_cost(seq.num_cached_tokens, k)
                tokens += k
        for seq in itertools.islice(self._waiting_prefills(), self.max_num_seqs):
            if tokens >= token_cap:
                break
            if self._is_offload_prefill_resume(seq):
                start = seq.num_cached_tokens
            else:
                # Runs on every tick with prefill work, holds included: keep
                # the head's prompt-block hashes instead of rehashing its
                # cached prefix each time.
                cached_blocks = self.block_manager.can_allocate(
                    seq, record=False, reuse_hashes=True
                )
                if cached_blocks < 0:
                    break
                start = cached_blocks * self.block_manager.hash_block_size
            k = min(self._new_prefill_tokens(seq, start), token_cap - tokens)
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
        self, seq: Sequence, start: int, resume: int, batched_tokens: int
    ) -> int:
        """The next chunk of a running prefill that resumes at `resume` and
        starts at `start`, or 0. A chunk ending at or below `resume` only
        recomputes rows the cache holds, and the next pass would back off the
        same way again, forever: it waits for a step with room instead."""
        remaining = seq.num_tokens - start
        if 0 < self.long_prefill_token_threshold < seq.num_tokens - resume:
            remaining = self.long_prefill_token_threshold + resume - start
        chunk = self._chunked_prefill_size(
            remaining, self._prefill_room(batched_tokens, start), batched_tokens
        )
        return chunk if start + chunk > resume else 0

    def _preview_prefill_chunk(
        self, seq: Sequence, start: int, resume: int, chunk: int
    ) -> int:
        # Estimation must not cancel a state fork. Only the actual admission
        # finalizes that decision after the delayer releases the batch.
        if self._requires_atomic_prefill(seq):
            return chunk
        # The state starts at `resume`, a forward recomputing rows below it
        # (`BlockManager.replay_start`) notwithstanding.
        target = self.block_manager.checkpoint_cut(
            seq, max(start, resume), start + chunk, record=False
        )
        return target - start if target else chunk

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
        for i, seq in enumerate(self.waiting):
            if i >= 4:
                break
            if self._unschedulable_reason(seq) is not None:
                continue
            if seq.status in (
                SequenceStatus.ABORTED,
                SequenceStatus.WAITING_FOR_REMOTE_KVS,
            ):
                continue
            num_new_tokens = seq.num_tokens - seq.num_cached_tokens
            if (
                not self.enable_chunked_prefill
                and num_new_tokens > self.max_num_batched_tokens
            ):
                continue
            # KV-pressured requests definitely cannot prefill. A fit probe, not
            # an admission -- `record=False` so it does not move the joint-
            # boundary funnel counters for a seq it may never schedule.
            return self.block_manager.can_allocate(seq, record=False) >= 0
        return False

    def _kv_usage(self) -> float:
        """Fraction of KV-cache blocks currently in use ∈ [0, 1].

        The `kv_usage` signal for PrefillDelayer's KV watermark bounds — both the
        high watermark (near-full → release, can't accumulate more) and the
        optional low watermark (GPU starving → release, feed it). Derived from
        BlockManager bookkeeping; cheap (no traversal of seq tables).
        """
        bm = self.block_manager
        total = bm.kv.num_blocks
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

    def heartbeat_throughput(self, now: float) -> None:
        """Close the throughput window on time while the engine sits idle."""
        if self.engine_stats.window_expired(now):
            self._record_throughput()

    def _waiting_new_token_count(self) -> int:
        """Sum of new (uncached) tokens across the ADMITTABLE waiting queue,
        saturated at `max_num_batched_tokens`.

        Feeds PrefillDelayer's coalescer fill signal (accumulate a full prefill
        batch before releasing, instead of firing many tiny fragments). The cap
        early-exits the scan: one batch's worth is all the coalescer compares
        against, so there's no point summing a deep queue.

        Skips unschedulable, ABORTED, WAITING_FOR_REMOTE_KVS, and
        oversized-when-chunking-off sequences —
        so the "queued work" signal counts only tokens this rank could actually
        prefill this step. Counting remote-KV / unschedulable tokens here would
        inflate the cross-rank aggregate and reach the fill target before a real
        batch has accumulated. The `num_cached_tokens` discount is best-effort:
        an un-admitted seq has not been probed against the prefix cache yet, so
        this is an upper bound on new tokens for cache-hit prompts.
        """
        cap = self.max_num_batched_tokens
        total = 0
        for seq in self.waiting:
            if self._unschedulable_reason(seq) is not None:
                continue
            if seq.status in (
                SequenceStatus.ABORTED,
                SequenceStatus.WAITING_FOR_REMOTE_KVS,
            ):
                continue
            num_new_tokens = seq.num_tokens - seq.num_cached_tokens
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

    def _oldest_waiting_prefill_age_ms(self) -> float:
        """Age in ms (since arrival) of the oldest ADMITTABLE waiting prefill,
        or 0.0 if none.

        After decode protection, max_queue_ms releases extra coalescing based
        on time since arrival, including backlog. This does not bound resource
        or checkpoint waits. ABORTED, remote-loading and statically rejected
        requests do not contribute.
        """
        oldest_arrive = None
        for seq in self.waiting:
            if self._unschedulable_reason(seq) is not None:
                continue
            if seq.status in (
                SequenceStatus.ABORTED,
                SequenceStatus.WAITING_FOR_REMOTE_KVS,
            ):
                continue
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

    def is_finished(self):
        # `_rejected` must be considered too: if a batch of seqs is all
        # oversized, schedule() moves them straight from `waiting` to
        # `_rejected`, leaving both `waiting` and `running` empty. Without
        # this check, busy_loop's `is_finished()` short-circuits to True
        # before EngineCore drains `_rejected` via take_rejected(), and
        # llm.generate() blocks forever.
        return (
            not self.waiting
            and not self.running
            and not self._rejected
            and not self.deferred_free_blocks
        )

    def add(self, seq: Sequence):
        self.metrics.enqueue(seq)
        self._warn_if_unschedulable(seq)
        self.waiting.append(seq)

    def extend(self, seqs: list[Sequence]):
        for seq in seqs:
            self.metrics.enqueue(seq)
            self._warn_if_unschedulable(seq)
        self.waiting.extend(seqs)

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

    def _connector_send_finished(self, req_id) -> None:
        """Drop the connector's send claim on a request's source blocks.

        The mutator half of `should_defer_free` for the send leg, as
        `_connector_abandon_save` is for the save leg. Guarded: only a producer
        connector tracks sends.
        """
        callback = getattr(self.kv_connector, "send_finished", None)
        if callable(callback):
            callback(req_id)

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
                "(multimodal prompts are never chunked)."
                if is_multimodal
                else "Increase --max-num-batched-tokens, enable chunked "
                "prefill, or shorten the prompt."
            )
            return (
                f"input tokens={num_tokens} > max_num_batched_tokens="
                f"{self.max_num_batched_tokens}. {remedy}"
            )
        bm = self.block_manager
        total_blocks = bm.kv.num_blocks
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
        result = self._schedule()
        self._record_throughput(num_prompt_tokens=_prompt_tokens_of(result))
        return result

    def _schedule(self) -> tuple[ScheduledBatch, dict[int, Sequence]] | None:
        """Select the next batch of sequences for a forward pass.

        Tries prefill first; if no new prefills are ready, falls back to
        decoding already-running sequences.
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

        self._promote_ready_remote_kv_requests()
        self._park_ready_offload_partial_prefills()
        # Reclaim aborted heads even when decode protection vetoes Phase 2.
        while self.waiting and self.waiting[0].status == SequenceStatus.ABORTED:
            self._reject_aborted_waiting(self.waiting.popleft())
        if self.kv_connector is not None and self.waiting:
            prefetch = getattr(self.kv_connector, "prefetch_lookups", None)
            if prefetch is not None:
                prefetch(
                    itertools.islice(self.waiting, 0, envs.OFFLOAD_ASYNC_LOOKUP_DEPTH)
                )

        # should_allow_prefill() runs a cross-DP all_reduce and MUST be called
        # every tick on every rank for lockstep — hence before the early-return.
        if self.prefill_delayer is not None:
            # pending = fresh waiting new-tokens + resumable partials' remaining,
            # capped at the batch budget: the coalescer's accumulation signal.
            running_decode_batch = max(
                0, len(self.running) - self._partial_prefill_count
            )
            protects_decode = self.prefill_delayer.protects_decode(running_decode_batch)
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
                prefillable, pending_tokens = self._local_prefill_pending_work()
            else:
                prefillable = self._can_admit_head_prefill()
                pending_tokens = min(
                    self._waiting_new_token_count()
                    + self._partial_prefill_remaining_tokens(),
                    self.max_num_batched_tokens,
                )
            # DP prefill cost balancing: this rank's chunk cost rides the same
            # all_reduce, estimated only when this rank has prefill work. Not
            # skipped inside the decode-protection window: whether the delayer
            # holds there depends on every rank's decode load, known only after
            # the reduce (with no decode anywhere it fires through that window).
            prefill_cost = (
                self._estimate_prefill_chunk_cost()
                if self.cost_balance and prefillable
                else 0.0
            )
            delayer_allows = self.prefill_delayer.should_allow_prefill(
                prefillable=prefillable,
                pending_tokens=pending_tokens,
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
            )
        else:
            delayer_allows = True
            prefill_cost = 0.0

        if self.cost_balance and delayer_allows and self.prefill_delayer is not None:
            self._balance_prefill_step(prefill_cost)

        # Rejections may still need an empty batch to dispatch connector cleanup.
        if not self.running and not self.waiting and not self._rejected:
            return None

        # ---- Phase 1: resume partial prefills from running ----
        # Gated by `delayer_allows` so cross-DP alignment still holds when one
        # rank is mid-chunked-prefill: a delayer veto skips both Phase 1 and
        # Phase 2 in lockstep. Inside that, skip the running-queue scan entirely
        # when no seq is mid-prefill — the common steady-state decode case —
        # using the counter maintained by postprocess / preempt / finished-removal.
        if delayer_allows and self._partial_prefill_count > 0:
            for seq in self.running:
                if num_seqs_prefill >= self.max_num_seqs:
                    break
                if not seq.is_partial_prefill:
                    continue
                resume = seq.num_cached_tokens
                start = self.block_manager.replay_start(seq, resume, hit=False)
                chunk = self._partial_prefill_chunk(
                    seq, start, resume, num_batched_tokens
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
        prefix_bypass_left = min(16, self.max_num_seqs)
        while (
            delayer_allows
            and (self.delay_factor <= 0 or self._passed_delay(time.time()))
            and self.waiting
            and num_seqs_prefill < self.max_num_seqs
            and num_batched_tokens < self.max_num_batched_tokens
            and self._tick_cost < self._tick_cost_limit
        ):
            if prefix_waiters:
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
                self._reject_aborted_waiting(seq)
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
                self._inflight_prefix_wait.pop(seq.id, None)
                seq.status = SequenceStatus.FINISHED
                seq.leave_reason = f"unschedulable: {unschedulable}"
                seq.multimodal_data = None
                self._rejected.append(seq)
                continue

            if len(self.running) >= self.max_num_seqs:
                self.waiting.appendleft(seq)
                break

            remote_ready_for_decode = self._resolve_waiting_remote_kv(
                seq, skipped_waiting_requests
            )
            if remote_ready_for_decode is None:
                continue

            offload_resume = self._is_offload_prefill_resume(seq)
            if (
                not remote_ready_for_decode
                and not offload_resume
                and self.kv_connector is not None
                and self._offload_lookup_pending(seq)
            ):
                prefix_waiters.append(seq)
                continue
            needs_remote_load = self._query_connector_prefill_match(
                seq,
                skip=remote_ready_for_decode or offload_resume,
            )

            if remote_ready_for_decode:
                self._schedule_first_decode_after_remote_kv(seq)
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
                start = self.block_manager.replay_start(
                    seq, seq.num_cached_tokens, hit=False
                )
                num_new_tokens = seq.num_tokens - start
                budget_remaining = self._prefill_room(num_batched_tokens, start)
                chunk = self._prefill_chunk_for_budget(
                    num_new_tokens, budget_remaining, num_batched_tokens
                )
                if chunk is None or start + chunk <= seq.num_cached_tokens:
                    self.waiting.appendleft(seq)
                    break
                self._resume_prefill(seq, start, hit=False)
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
                # decision rather than a smaller hit.
                seq.prefix_cache_hit_tokens = tier_hit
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
            block_hashes = []
            num_cached_blocks = self.block_manager.can_allocate(
                seq,
                record=False,
                block_hashes=block_hashes,
                reuse_hashes=self._local_prefill_coalescing,
            )
            if num_cached_blocks < 0:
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
            budget_remaining = self._prefill_room(num_batched_tokens, start)
            chunk = self._prefill_chunk_for_budget(
                num_new_tokens, budget_remaining, num_batched_tokens
            )
            if (
                chunk is None
                or (atomic_prefill and chunk < num_new_tokens)
                or start + chunk <= resume
            ):
                self.waiting.appendleft(seq)
                break
            self.block_manager.record_allocation(seq, num_cached_blocks, block_hashes)
            if not self.block_manager.allocate(seq, num_cached_blocks):
                # A state-less joint boundary could not be privatised without
                # risking a shared decoding sequence's blocks (finding #2).
                # Return the seq to waiting for a clean recompute once the pool
                # has room, and stop admitting this pass.
                self.block_manager.deallocate(seq)
                self.waiting.appendleft(seq)
                break

            # The hit the request kept, not the one `can_allocate` offered:
            # `allocate` may disown the boundary, and `num_cached_blocks` is the
            # pre-disown count. `seq.num_cached_tokens` also gets the unit right
            # under DCP, and is what EngineStats uses, so the user-visible number
            # and the internal hit rate cannot disagree.
            #
            # Guard: PD decode consumer inherits hit from prefill node;
            # don't clobber with the local hit (always 0 on consumer).
            if not seq.prefix_cache_hit_tokens:
                seq.prefix_cache_hit_tokens = seq.num_cached_tokens

            self._notify_connector_after_prefill_alloc(seq)

            needs_remote_load = self._confirm_remote_load_after_alloc(
                seq, needs_remote_load
            )

            if needs_remote_load:
                oj = seq.offload_joint
                if oj.load_hash != -1 and not oj.boundary_tokens:
                    # Two transfers but one report: the first completion would
                    # unpark the request while the other is still writing. Only
                    # reachable when the legs were decided separately -- a joint
                    # load arrives as one event via `_JointPark`.
                    logger.warning(
                        "seq %s has both a remote KV load and a state load "
                        "pending, with no joint boundary; dropping the state "
                        "load.",
                        seq.id,
                    )
                    if not self.block_manager.cancel_state_load(seq):
                        # Disown could not be backed (finding #2); requeue for a
                        # clean recompute instead of parking a load into shared
                        # blocks.
                        self.block_manager.deallocate(seq)
                        self.waiting.appendleft(seq)
                        break
                self._park_for_remote_load(seq, skipped_waiting_requests)
                self._inflight_prefix_wait.pop(seq.id, None)
                continue

            if seq.offload_joint.boundary_tokens:
                # The KV leg was refused after the state leg was aimed at the
                # joint boundary, so the state claims a prefix whose KV nobody
                # will fetch. Disown it; `_decide_load_after_alloc` logs why.
                logger.debug(
                    "[JOINT-DISOWN] seq %s: KV leg refused at boundary %d; "
                    "recomputing from %d",
                    seq.id,
                    seq.offload_joint.boundary_tokens,
                    seq.num_cached_tokens,
                )
                # Privatise the claimed prefix (finding #2) so recompute-from-0
                # cannot tear a shared decode. cancel_state_load does it when a
                # CPU state load was pending; otherwise disown directly.
                if seq.offload_joint.load_hash != -1:
                    disowned = self.block_manager.cancel_state_load(seq)
                else:
                    disowned = self.block_manager.disown_claimed_prefix(seq)
                if not disowned:
                    self.block_manager.deallocate(seq)
                    self.waiting.appendleft(seq)
                    break
                seq.num_cached_tokens = 0
                # Partial reset by design: the KV/claim spans are left as-is,
                # matching the pre-record code -- not a full `reset_joint`.
                seq.offload_joint.boundary_tokens = 0
                seq.offload_joint.boundary_hash = -1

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
            ) or seq.num_cached_tokens + chunk <= seq.replay_until:
                # A replayed hit that cannot pass its hit this step waits too.
                self.block_manager.deallocate(seq)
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
            self._inflight_prefix_wait.pop(seq.id, None)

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
                    "joint kv: boundaries=%d (state_hbm=%d state_tier=%d) | %s",
                    chosen,
                    self.block_manager.state_hbm_boundaries,
                    self.block_manager.state_tier_boundaries,
                    " ".join(f"{k}={v}" for k, v in sorted(skips.items())),
                )

        total_tokens_num_prefill = sum(num_scheduled_tokens)
        if self._tick_cost_limit < math.inf:
            self._log_prefill_balance(total_tokens_num_prefill)

        if num_seqs_prefill > 0:
            # A cursor, not a hit count: it starts at the prefix-cache hit and
            # then advances by each finished chunk, so a chunked prompt logs the
            # same req_id repeatedly with this climbing by the previous `new`.
            # Logged as "done" so those repeats don't read as a growing hit.
            num_cached_tokens_list = [
                seq.num_cached_tokens for seq in scheduled_seqs.values()
            ]
            logger.info(
                f"Scheduled prefill batch: {num_seqs_prefill} reqs, "
                f"{total_tokens_num_prefill} new tokens "
                f"(done: {num_cached_tokens_list}, new: {num_scheduled_tokens}), "
                f"req_ids: {tuple(scheduled_seqs.keys())}"
            )
            self.prev_prompt = True
            # lip: TODO for prefill/decode mixed batch

            connector_meta_output = None
            if self.kv_connector is not None:
                self._publish_state_loads()
                self._publish_state_stores()
                connector_meta_output = self.kv_connector.build_connector_meta()

            # Freeze, per seq, whether this chunk is the last one this prefill
            # owes. Uses the pre-advance offsets so it is correct whether or not
            # schedule-time advancement runs below.
            #
            # Measured against `num_tokens`, for the same reason
            # `next_token_ids` below is: a seq re-admitted after `preempt`
            # re-forwards the tokens it had already generated, so its prefill
            # runs past the prompt boundary. Ending it at `num_prompt_tokens`
            # would call a middle chunk final and leave the rest of the context
            # with no KV -- the sequence would then decode against blocks still
            # holding the text of whichever request owned them last, and carry
            # on writing that request's answer. Equal to `num_prompt_tokens` on
            # a first admission, which is every seq that was never preempted.
            is_final_chunk = [
                (num_cached_tokens_list[i] + int(num_scheduled_tokens[i]))
                >= seq.num_tokens
                for i, seq in enumerate(scheduled_seqs.values())
            ]
            next_token_ids = None
            if self.drafter_needs_next_token:
                next_token_ids = []
                for i, seq in enumerate(scheduled_seqs.values()):
                    end = num_cached_tokens_list[i] + int(num_scheduled_tokens[i])
                    next_token_ids.append(
                        -1 if end >= seq.num_tokens else int(seq.token_ids[end])
                    )

            # Reserve midstep checkpoint destinations for the chunks just
            # settled. Here rather than inside `_finalize_prefill_chunk`
            # because a reservation takes a slot off the free list, and
            # admission for this pass only finishes above — planning any
            # earlier would let a checkpoint's destination compete with a
            # request still to be let in. The batch below snapshots what this
            # leaves on each seq.
            for i, seq in enumerate(scheduled_seqs.values()):
                start = num_cached_tokens_list[i]
                self.block_manager.plan_midstep(
                    seq, start, start + int(num_scheduled_tokens[i])
                )

            _log_sched_batch(
                self.config, "prefill", scheduled_seqs, num_scheduled_tokens
            )
            prefill_batch = ScheduledBatch(
                seqs=scheduled_seqs,
                num_scheduled_tokens=num_scheduled_tokens,
                total_tokens_num=total_tokens_num_prefill,
                total_tokens_num_prefill=total_tokens_num_prefill,
                total_seqs_num=num_seqs_prefill,
                total_seqs_num_prefill=num_seqs_prefill,
                connector_meta_output=connector_meta_output,
                num_cached_tokens=num_cached_tokens_list,
                is_final_chunk=is_final_chunk,
                next_token_ids=next_token_ids,
                state_maintenance_ops=self.block_manager.take_state_maintenance_ops(),
            )
            self._consume_state_forks(scheduled_seqs)

            if self.advance_on_schedule:
                # Advance after batch build (so the batch keeps pre-advance
                # offsets) so the next schedule() issues the following chunk.
                self._advance_prefill_on_schedule(
                    scheduled_seqs, num_scheduled_tokens, is_final_chunk
                )

            return (prefill_batch, scheduled_seqs)

        # --- Decode scheduling ---
        num_seqs_decode = 0
        num_decode_tokens = 0
        # anchor + drafts if verifying locally, anchor alone otherwise.
        spec_width = self.mtp_k if self.spec_decode_local else 0
        tokens_per_decode_seq = spec_width + 1
        num_new_tokens = spec_width + 1
        remote_kv_blocks: set[int] = set()
        remote_kv_seq_blocks: dict[int, list[int]] = {}
        skipped_partial_prefills: list[Sequence] = []
        # Pipeline-parallel: seqs whose sampled token is still in flight cannot
        # be decoded yet. Re-queue them at the tail (like partial prefills) so
        # they are reconsidered once the head releases them post-postprocess.
        skipped_pp_inflight: list[Sequence] = []
        _pp_block = self._pp_inflight_token_block
        while self.running and num_seqs_decode < self.max_num_seqs:
            if num_decode_tokens + tokens_per_decode_seq > self.max_num_batched_tokens:
                break
            seq = self.running.popleft()
            if seq.is_partial_prefill:
                skipped_partial_prefills.append(seq)
                continue
            if _pp_block and seq.id in _pp_block:
                skipped_pp_inflight.append(seq)
                continue
            blocked_by_pinned_save = False
            preempted_current = False
            while not self.block_manager.can_append(seq, num_new_tokens):
                if self._preempt_one_running():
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
                if self.spec_decode_local and seq.spec_token_ids.size > 0:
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
                if not is_first or has_injected_t0:
                    self.block_manager.may_append(seq, num_new_tokens)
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
            # Re-queue skipped partial prefills at the TAIL, not the head.
            #
            # A partial (chunked, prompt-not-done) prefill can land in this
            # decode loop when the cross-DP PrefillDelayer vetoes prefill for a
            # tick (Phase 1 skipped, so num_prefill==0 and the prefill-only
            # early-return doesn't fire). Re-inserting it at the head pins it
            # at running[0]; once it finishes prefill it becomes the batch's
            # position-0 *deferred* seq, which pushes the fresh decode seqs to
            # positions 1..N. TokenIDProcessor.prepare_input_ids then takes the
            # [deferred | new] path and indexes the (compacted)
            # scheduled_spec_decode_tokens array by those shifted positions —
            # running off the end (IndexError: index N out of bounds size N).
            #
            # Appending at the tail keeps the partial out of position 0 (its
            # prefill still resumes: Phase 1 scans all of `running`), so new
            # decode seqs stay contiguous from position 0 and the safe
            # [new | deferred] slice path is used.
            self.running.extend(skipped_partial_prefills)
        if skipped_pp_inflight:
            self.running.extend(skipped_pp_inflight)

        connector_meta_output = None
        if self.kv_connector is not None:
            self._publish_state_loads()
            self._publish_state_stores()
            connector_meta_output = self.kv_connector.build_connector_meta()

        _log_sched_batch(self.config, "decode", scheduled_seqs, num_scheduled_tokens)
        decode_batch = ScheduledBatch(
            seqs=scheduled_seqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_tokens_num=total_tokens_num_decode,
            total_tokens_num_decode=total_tokens_num_decode,
            total_seqs_num=num_seqs_prefill + num_seqs_decode,
            total_seqs_num_prefill=num_seqs_prefill,
            total_seqs_num_decode=num_seqs_decode,
            connector_meta_output=connector_meta_output,
            num_spec_step=self.mtp_k if self.spec_decode_local else 0,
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

    @staticmethod
    def _consume_state_forks(scheduled_seqs: dict[int, Sequence]) -> None:
        """Clear the fork flags the batch just snapshotted.

        A fork describes one forward: the batch carries `state_fork_src`, and
        every later batch for the same seq must read and write the same slot
        again. Cleared here rather than in the batch constructor so the snapshot
        stays free of side effects on Sequence.
        """
        for seq in scheduled_seqs.values():
            seq.state_fork_src = -1

    @staticmethod
    def _consume_first_decode(scheduled_seqs: dict[int, Sequence]) -> None:
        """Clear the first-decode flags the batch just snapshotted.

        Same contract as `_consume_state_forks`: the flag describes one
        forward, and the batch constructor reads it off `Sequence`, so it can
        only be cleared once that read has happened.
        """
        for seq in scheduled_seqs.values():
            seq.is_first_decode = False

    # -- Remote KV / offload admission helpers ------------------------------
    def _resolve_waiting_remote_kv(
        self, seq: Sequence, skipped_waiting_requests: deque[Sequence]
    ) -> bool | None:
        """Resolve a ``WAITING_FOR_REMOTE_KVS`` request before admission.

        Returns:
          - ``None`` when the request is still blocked and has been requeued.
          - ``True`` when a P/D consumer should jump to first decode.
          - ``False`` when normal prefill admission should continue.
        """
        if seq.status != SequenceStatus.WAITING_FOR_REMOTE_KVS:
            return False

        if self._consume_failed_remote_kv(seq):
            return False

        if not self._update_waiting_for_remote_kv(seq):
            skipped_waiting_requests.append(seq)
            return None

        seq.status = SequenceStatus.WAITING
        if self._connector_flag("is_offload"):
            self._mark_offload_load_ready(seq)
            return False
        self._uncount_inflight_load(seq)
        return True

    def _consume_failed_remote_kv(self, seq: Sequence) -> bool:
        if not self._pop_req_id(self.failed_recving_kv_req_ids, seq.id):
            return False

        seq.status = SequenceStatus.WAITING
        if not self._connector_flag("is_offload"):
            self._uncount_inflight_load(seq)
        if seq.offload_joint.load_hash != -1 or seq.offload_joint.boundary_tokens:
            # The state never arrived, so the boundary is not this request's
            # history. Disown it exactly as `BlockManager.allocate` does at
            # admission, otherwise the resume runs with `num_cached_tokens > 0`
            # over a group nobody filled -- `has_initial_state` reads that as
            # "the recurrence continues". Before `offload_loaded_tokens` is set
            # below, so that field records the disowned figure. Privatise the
            # claimed prefix (finding #2): the offload resume path reuses this
            # exact block_table without re-allocating, so recompute-from-0 would
            # otherwise tear a shared decode.
            disowned = self.block_manager.disown_claimed_prefix(seq)
            seq.num_cached_tokens = 0
            seq.offload_joint.load_hash = -1
            # A joint boundary that failed on either leg is not this request's
            # history any more than a state-only one is, and leaving it set
            # would let the connector clamp a later lookup to it. Partial reset
            # by design: the KV/claim spans are left as-is, as before.
            seq.offload_joint.boundary_tokens = 0
            seq.offload_joint.boundary_hash = -1
            if not disowned:
                # Cannot back private copies; drop the whole table so the
                # re-admission rebuilds a clean one via can_allocate/allocate
                # (empty block_table disqualifies the offload-resume shortcut).
                self.block_manager.deallocate(seq)
        seq.offload_loaded = False
        seq.offload_loaded_tokens = seq.num_cached_tokens
        seq.offload_load_start_tokens = None
        seq.offload_load_failed = True
        return True

    def _reject_aborted_waiting(self, seq: Sequence) -> None:
        self._inflight_prefix_wait.pop(seq.id, None)
        has_inflight_load = bool(getattr(seq, "_counted_as_inflight_load", False))
        seq.status = SequenceStatus.FINISHED
        seq.leave_reason = "aborted"
        seq.multimodal_data = None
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
        terminal_consumed = bool(
            getattr(seq, "offload_loaded", False)
            or getattr(seq, "offload_load_failed", False)
        )
        if terminal_queued or terminal_consumed:
            self._cleanup_aborted_load(seq)
            return
        seq._awaiting_aborted_load_cleanup = True

    def abort_request(self, req_id: int) -> bool:
        """Reclaim waiting cancellations on the event, independent of admission."""
        for seq in self.waiting:
            if seq.id == req_id:
                self.waiting.remove(seq)
                seq.status = SequenceStatus.ABORTED
                self._reject_aborted_waiting(seq)
                return True
        for seq in self.running:
            if seq.id == req_id:
                seq.status = SequenceStatus.ABORTED
                return True
        return False

    def _abort_failed_remote_receive(self, req_id) -> None:
        """End a request whose P/D KV receive failed, as aborted.

        A decode does not prefill a P/D request itself: it is sized and
        compiled for decode, and the request's block table is still the one
        the transfer was writing, which re-admission cannot allocate over. The
        connector reports a failure only once no producer write can still land
        in those blocks (``ATOM_PD_FAILED_WRITE_HOLD_S``), so they are freed at
        once. Offload load failures (``failed_loading``) still resume their
        prefill on this node.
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
        self._reject_aborted_waiting(seq)
        # This failure is the terminal report the abort waits for.
        self._finish_aborted_load_cleanup(seq.id)

    def _cleanup_aborted_load(self, seq: Sequence) -> None:
        if hasattr(seq, "_awaiting_aborted_load_cleanup"):
            delattr(seq, "_awaiting_aborted_load_cleanup")
        self._uncount_inflight_load(seq)
        # The one path that never went through `postprocess`, so it finishes
        # the request here rather than before the park.
        callback = getattr(self.kv_connector, "request_finished", None)
        if callable(callback):
            callback(seq)
        # As in `_reject_aborted_waiting`: an abort never sends, so the
        # scheduler retires the send claim rather than waiting for a report.
        self._connector_send_finished(seq.id)
        self._maybe_release_deferred(seq)

    def _finish_aborted_load_cleanup(self, req_id) -> bool:
        seq = self._deferred_sequence(req_id)
        if seq is None or not getattr(seq, "_awaiting_aborted_load_cleanup", False):
            return False
        self._cleanup_aborted_load(seq)
        return True

    def _mark_offload_load_ready(self, seq: Sequence) -> None:
        """Turn a completed offload load into a suffix-prefill resume."""
        loaded = getattr(seq, "offload_loaded_tokens", None)
        load_start = getattr(seq, "offload_load_start_tokens", None)
        logger.debug(
            "[OFFLOAD-WAKE] seq %s: loaded=%s prev_cached=%d num_tokens=%d",
            seq.id,
            loaded,
            seq.num_cached_tokens,
            seq.num_tokens,
        )
        if loaded is not None and loaded > seq.num_cached_tokens:
            promoted = 0
            if load_start is not None and load_start < loaded:
                promoted = self.block_manager.publish_loaded_prefix(
                    seq,
                    start_token=load_start,
                    end_token=loaded,
                )
                logger.info(
                    "[OFFLOAD-PROMOTE] seq=%s loaded_range=%d:%d "
                    "gpu_indexed_tokens=%d",
                    seq.id,
                    load_start,
                    loaded,
                    promoted,
                )
            seq.offload_promoted_tokens = promoted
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
        seq.offload_joint.boundary_tokens = 0
        seq.offload_joint.boundary_hash = -1

    def _is_offload_prefill_resume(self, seq: Sequence) -> bool:
        """True when offload already owns blocks and should resume suffix prefill.

        This avoids a second prefix lookup and, more importantly, avoids calling
        ``BlockManager.allocate`` again for a sequence whose block table was
        allocated before it parked for the LMCache load.
        """
        return self._connector_flag("is_offload") and resumes_offload_prefill(seq)

    def _offload_lookup_pending(self, seq: Sequence) -> bool:
        """Whether the connector's lookup for `seq` is still in flight."""
        pending = getattr(self.kv_connector, "lookup_pending", None)
        return bool(pending(seq)) if pending is not None else False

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

    def _chunked_prefill_size(
        self, num_new_tokens: int, budget_remaining: int, num_batched_tokens: int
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
        chunk = min(num_new_tokens, budget_remaining)
        if chunk >= num_new_tokens:
            return chunk
        aligned = chunk - chunk % max(self.block_manager.block_size, 64)
        return aligned or (0 if num_batched_tokens else chunk)

    def _prefill_chunk_for_budget(
        self, num_new_tokens: int, budget_remaining: int, num_batched_tokens: int
    ) -> int | None:
        if self.enable_chunked_prefill:
            return (
                self._chunked_prefill_size(
                    num_new_tokens, budget_remaining, num_batched_tokens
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
        # The state starts where the seq resumed, a forward recomputing rows
        # below it (`Sequence.replay_until`) notwithstanding.
        target = bm.checkpoint_cut(seq, max(start, seq.replay_until), start + chunk)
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
        # `cancel_state_fork` runs only when the first two hold, and returning
        # False is what leaves the fork in place — hence holding the chunk open.
        if (
            seq.state_fork_src >= 0
            and chunk < bm.state.min_fork_tokens
            and not bm.cancel_state_fork(seq)
        ):
            chunk = bm.state.min_fork_tokens
        return chunk

    def _checkpoint_room(self, seq: Sequence, finished: bool) -> int:
        """Tokens the forward after this one carries, for `hash_decode_blocks`.

        0 means "do not checkpoint here", for any of three reasons:

        - the request stops on this step, so there is nothing after it: no
          forward to fork into the slot a checkpoint would hand away, and no
          batch to issue a copy on either;
        - the seq is still on its prompt, where the prefill call site has
          already decided using the prompt's own remainder;
        - speculative decode, for a class that checkpoints by forking. Two
          reasons, and either is enough. The spec path's state index has no
          read-side counterpart (see
          `GDNAttentionMetadataBuilder.prepare_state_indices`), so a fork must
          never reach it. And a spec step commits `1 + accepted_drafts` tokens,
          which is what a fork's successor actually gets — the rest is rolled
          back and re-forwarded — so no promise made here can be kept.
          Checkpointing during *prefill* stays safe on the same models:
          `min_fork_tokens` guarantees prompt is left over, and prompt always
          forwards down the non-spec path.

        A class that checkpoints by copying is bound by none of that: the
        destination is complete when the copy lands, so any decode step will do.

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
        assert chunk > 0, (
            f"chunk must be positive: {chunk=}, "
            f"{num_new_tokens=}, {budget_remaining=}"
        )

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
            # where it resumed, not where a replaying forward starts below it
            cached_tokens = max(seq.num_cached_tokens, seq.replay_until)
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
        self._record_cache_reuse(seq)
        self._tick_cost += self._chunk_cost(seq.num_cached_tokens, chunk)
        num_batched_tokens += chunk
        seq.status = SequenceStatus.RUNNING
        seq.type = SequenceType.PREFILL
        self.running.append(seq)
        scheduled_seqs[seq.id] = seq
        num_scheduled_tokens.append(chunk)
        return num_seqs_prefill, num_batched_tokens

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

    def _is_preemptable(self, seq: Sequence) -> bool:
        return not self._connector_should_defer_free(seq)

    def _preempt_one_running(self) -> bool:
        for index in range(len(self.running) - 1, -1, -1):
            candidate = self.running[index]
            if not self._is_preemptable(candidate):
                continue
            del self.running[index]
            if self.preempt(candidate):
                return True
            self.running.insert(index, candidate)
        return False

    def preempt(self, seq: Sequence) -> bool:
        if not self._is_preemptable(seq):
            return False
        self.total_preemptions += 1
        seq.status = SequenceStatus.WAITING
        # Strip the placeholder tokens postprocess appended, so the recompute
        # restarts from real context only.
        #
        # Deferred output appends its placeholder on every decode step, not
        # only under speculation: it is on unless PP or a P/D handoff turns it
        # off, so a plain TP-only engine takes that path for every running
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
        # actually there: postprocess appends `mtp_k + is_deferred_out -
        # num_rejected` slots and records exactly that count. Re-deriving it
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
            # Each placeholder pushed a 0.0 alongside it (postprocess patches
            # that in place too), so they go together or the two lists stop
            # describing the same tokens.
            if seq.return_logprobs and len(seq.logprobs) >= strip:
                del seq.logprobs[-strip:]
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
        self.waiting.appendleft(seq)
        return True

    def _advance_prefill_on_schedule(
        self,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        is_final_chunk: list[bool],
    ) -> None:
        """Advance chunked-prefill progress at schedule time (pipeline-parallel).

        Applies the num_cached_tokens / is_partial_prefill bookkeeping that
        postprocess() otherwise does, so the head can schedule the next chunk
        before this one's output returns. Hash registration is NOT done here — it
        stays in postprocess where the forward has computed the KV.
        """
        for i, seq in enumerate(scheduled_seqs.values()):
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
        """
        final = batch.is_final_chunk
        if batch.total_seqs_num_decode > 0:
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
            self._pp_inflight_token_block.add(req_id)

    def release_pp_inflight(self, batch: ScheduledBatch) -> None:
        """Head: release seqs blocked by mark_pp_inflight after postprocess.

        Discards exactly the set mark_pp_inflight() added (see
        _pp_inflight_req_ids) so a middle-chunk batch cannot clear a block that a
        later final-chunk batch set for the same seq.
        """
        for req_id in self._pp_inflight_req_ids(batch):
            self._pp_inflight_token_block.discard(req_id)

    def _batch_seq_lookup(self, seqs: Iterable[Sequence] | None) -> dict[int, Sequence]:
        """Look up batch seqs directly; falls back to ``running`` if None."""
        if seqs is not None:
            return {seq.id: seq for seq in seqs}
        return {seq.id: seq for seq in self.running}

    def register_prefill_hashes(
        self, batch: ScheduledBatch, seqs: Iterable[Sequence] | None = None
    ) -> None:
        """Hash blocks for middle chunked-prefill chunks that skip postprocess."""
        if not self.block_manager.enable_prefix_caching:
            return
        if batch.is_final_chunk is None:
            return
        seq_by_id = self._batch_seq_lookup(seqs)
        for i, req_id in enumerate(batch.req_ids):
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
            self.block_manager.hash_blocks(seq, chunk, start_tokens=start_tokens)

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
            for i, req_id in enumerate(batch.req_ids):
                seq = seq_by_id.get(req_id)
                if seq is None or final is None or not seq.block_table:
                    continue
                is_final = final[i]
                chunk = int(batch.num_scheduled_tokens[i])
                start_tokens = int(batch.num_cached_tokens[i])
                self.block_manager.hash_blocks(seq, chunk, start_tokens=start_tokens)
                if not is_final:
                    pp_middle_chunk_ids.add(req_id)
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
                self.block_manager.hash_blocks(seq, chunk)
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

        prev_token_ids = fwd_output.token_ids
        draft_token_ids = fwd_output.draft_token_ids
        is_deferred_out = fwd_output.is_deferred_out
        token_logprobs = fwd_output.logprobs  # Optional[dict[int, float]]
        # update token_ids with the actual sampled token ids

        finished_seqs = []
        stream_outputs = []
        num_new_generation_tokens = 0

        need_placeholder = is_deferred_out or self.spec_decode_local
        # Drafts occupy trailing slots only on an engine that verifies them; a
        # drafting-only engine's tokens are all real.
        num_placeholder_width = self.mtp_k if self.spec_decode_local else 0
        num_placeholder = self.mtp_k
        if is_deferred_out:
            num_placeholder += 1

        for seq in self.running:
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
                seq.prefix_hashes_published = True
            token_ids = prev_token_ids[idx]
            num_new_token = len(token_ids)
            token_logprob = None
            if token_logprobs is not None and seq.return_logprobs:
                token_logprob = token_logprobs.get(seq.id)

            # In-place overwrite only when placeholders already exist.
            if is_deferred_out or (
                self.spec_decode_local and seq.num_placeholder_tokens > 0
            ):
                # int() casts strip the np.int32 wrapper coming out of
                # fwd_output's np.ndarray indexing. Without these, the values
                # propagate into seq.num_rejected / seq.num_bonus_tokens, then
                # into seq.num_tokens via `preempt()`'s `-= mtp_k + num_rejected`,
                # contaminating downstream logs and arithmetic with np.int32.
                num_rejected = int(fwd_output.num_rejected[idx])
                num_bonus = int(fwd_output.num_bonus[idx])
                offset = 0 if (num_new_token + num_rejected) == 1 else self.mtp_k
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
                if seq.return_logprobs and token_logprob is not None:
                    if seq.logprobs:
                        seq.logprobs[-1] = token_logprob
                    else:
                        seq.logprobs.append(token_logprob)
            else:
                num_rejected = 0
                num_bonus = 0
                for token_id in token_ids:
                    seq.append_token(token_id)
                if seq.return_logprobs and token_logprob is not None:
                    seq.logprobs.append(token_logprob)
            new_tokens = token_ids

            injected_t0 = getattr(seq, "_injected_t0", None)
            if injected_t0 is not None:
                new_tokens = [injected_t0] + list(new_tokens)
                seq._injected_t0 = None

            # `draft_token_ids` is None whenever the runner skipped propose(),
            # which a P/D producer does on every step: it disables deferred
            # output so the consumer consumes T0 exactly once (KDA state would
            # otherwise advance twice). The seq is handed off rather than
            # decoded here, so it keeps its empty spec_token_ids and the
            # consumer proposes for itself.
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
            if completion_tokens >= seq.max_tokens:
                overflow = completion_tokens - seq.max_tokens
                # ``stop_at_idx`` indexes this step's model output, excluding
                # an injected P/D T0.  -1 therefore keeps T0 but no model
                # output; when the cap retains no tokens, -2 is the boundary
                # before T0.
                min_stop_at_idx = -1 - (1 if injected_t0 is not None else 0)
                max_stop_at_idx = max(min_stop_at_idx, num_new_token - 1 - overflow)
                if stop_at_idx is None or max_stop_at_idx < stop_at_idx:
                    stop_at_idx = max_stop_at_idx
                    leave_reason = "max_tokens"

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
                if seq.return_logprobs:
                    # LLMEngine.postprocess returns the complete logprobs
                    # array rather than slicing it through num_tokens, so keep
                    # it aligned explicitly with the cropped completion.
                    del seq.logprobs[num_tokens - seq.num_prompt_tokens :]

            # Record TTFT from the finalized retained length, after rejected
            # speculative tokens and cap/stop overflow have been removed. A
            # terminal response with no completion tokens must keep TTFT zero.
            seq.num_finalized_tokens = num_tokens
            if num_tokens - seq.num_prompt_tokens >= 1 and seq.first_token_time == 0.0:
                seq.first_token_time = time.time()

            # Counted here, not from `len(token_ids)` above: `new_tokens` is
            # what reaches RequestOutput, and it differs from the forward's
            # raw output in both directions — the truncation just above drops
            # accepted drafts past EOS/stop, and `injected_t0` prepends the
            # token the prefill process sampled. Counting the raw output made
            # the status line disagree with what the client received and with
            # `total_generation_tokens` below, which this same call derives
            # from the post-truncation length.
            num_new_generation_tokens += len(new_tokens)

            # Hash generated blocks. Deferred output: all tokens forwarded;
            # undeferred: last token not yet forwarded, so exclude it.
            self.block_manager.hash_decode_blocks(
                seq,
                num_tokens - (0 if is_deferred_out else 1),
                next_forward_tokens=self._checkpoint_room(
                    seq, leave_reason is not None
                ),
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
                if seq.status == SequenceStatus.RUNNING and not seq.is_partial_prefill:
                    # Clamped because `preempt()` strips exactly this many:
                    # `range()` on a negative width appends nothing, so storing
                    # one unclamped would claim placeholders that are not there.
                    num = max(0, num_placeholder - seq.num_rejected)
                    for _ in range(num):
                        seq.append_token(self.eos_token_id)
                        if seq.return_logprobs:
                            seq.logprobs.append(0.0)
                    # Added to what the overwrite above left unconsumed, not
                    # replacing it: both runs are trailing `eos_token_id` and
                    # both are what `preempt` has to strip. `=` also undercounted
                    # a sequence that went two steps without a row -- nothing
                    # consumed the first run, and this one appends beyond it.
                    seq.num_placeholder_tokens += num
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
            self.running.remove(seq)

        self.engine_stats.update_throughput(
            num_generation_tokens=num_new_generation_tokens
        )
        return finished_seqs

    def _mark_finished(self, seq, reason, num_tokens):
        # Set the reason before the connector decides whether to claim the
        # source blocks. This runs exactly once, including early cancellation
        # without sampled output and requests without a stream queue.
        seq.leave_reason = reason
        if self.kv_connector is not None:
            callback = getattr(self.kv_connector, "request_finished", None)
            if callable(callback):
                callback(seq)
            if reason == "aborted":
                # No peer will report a send for a cancelled request.
                self._connector_send_finished(seq.id)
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
        candidates = (seq_id, str(seq_id))
        for candidate in candidates:
            if candidate in req_ids:
                return True
        try:
            int_id = int(seq_id)
        except (TypeError, ValueError):
            return False
        return int_id in req_ids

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

        # Emit BlockStored(REMOTE) for delta blocks so external consumers
        # can track remote-resident KV.
        if kv_events:
            remote_hashes: list[int] = []
            remote_tokens: list[int] = []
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
                remote_tokens.extend(blk.token_ids)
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
                )
        return True

    def _promote_ready_remote_kv_requests(self) -> None:
        """Move completed remote-KV waiters ahead of fresh admissions.

        Offload waiters already own allocated blocks. If a fresh request at the
        head cannot allocate while a completed waiter sits behind it, the waiter
        cannot finish and free blocks. Preserve FIFO order within the ready and
        blocked slots.
        """
        if not self.waiting or not (
            self.finished_recving_kv_req_ids or self.failed_recving_kv_req_ids
        ):
            return

        ready: deque[Sequence] = deque()
        blocked: deque[Sequence] = deque()
        while self.waiting:
            seq = self.waiting.popleft()
            if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS and (
                self._has_req_id(self.finished_recving_kv_req_ids, seq.id)
                or self._has_req_id(self.failed_recving_kv_req_ids, seq.id)
            ):
                ready.append(seq)
            else:
                blocked.append(seq)

        if ready:
            self.waiting.extend(ready)
            self.waiting.extend(blocked)
        else:
            self.waiting.extend(blocked)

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
            self.waiting.extendleft(reversed(parked))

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

        process_completions = getattr(self.kv_connector, "process_completions", None)
        if callable(process_completions):
            kv_connector_output = process_completions(kv_connector_output)

        for req_id in kv_connector_output.finished_recving or ():
            assert not is_producer, "Only consumer should update recving KV status"
            logger.debug("Finished recving KV transfer for request %s", req_id)
            if self._finish_aborted_load_cleanup(req_id):
                continue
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
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        # spec decode not used on prefill side
        self.use_spec = False
        self.spec_decode_local = False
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

    def publish_kv_events(self) -> None:
        # No-op: disagg prefill has no BlockManager — the decode process owns the
        # KV blocks and emits KV events. Defined so EngineCore.busy_loop teardown
        # (which calls this on every scheduler) works for this class too.
        pass

    def shutdown_kv_events(self) -> None:
        # No-op: see publish_kv_events.
        pass

    def add(self, seq: Sequence):
        self.metrics.enqueue(seq)
        with self._pending_lock:
            self.waiting.append(seq)

    def extend(self, seqs: list):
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
        # Most decode sequences `_schedule` may pick this step. `max_num_seqs`
        # unless the prefill-straggler throttle has lowered it; set by the
        # engine once per tick and then left alone -- see `set_decode_cap`.
        self._decode_cap: int = self.max_num_seqs
        # steps throttled, sequences deferred by the cap
        self._throttle_stats = [0, 0]

    def set_decode_cap(self, cap: int) -> None:
        """Adopt this tick's decode batch cap. One setter, one caller.

        Deliberately NOT a group-identical value, which is the opposite of the
        rule `set_cu_fraction` documents right below. A CU fraction has to match
        across ranks because the prefill halves take complementary stream masks
        off it and share an all-to-all: a rank on the wrong mask hangs the
        group. A decode batch SIZE is per-rank by construction -- `sync_dp_metadata`
        reduces the ranks' sizes to a common CUDAGraph bucket for exactly this
        reason -- so ranks may and do disagree here.

        What must hold is only that the cap never reaches 0: every decode rank
        owes the group one forward per step, and a rank that schedules nothing
        returns None from `_schedule` and runs a dummy, which is fine, but a cap
        of 0 would make that happen on a rank that HAS work and keep its
        sequences from ever running.
        """
        self._decode_cap = max(1, min(cap, self.max_num_seqs))

    def inflight_prefill_cost(self) -> float:
        """Estimated cost of the prefill chunk running beside this rank, now.

        The operand of the straggler comparison, and in-flight rather than
        pending on purpose: the throttle exists to relieve the contention of a
        prefill forward that is ON the GPU, not to anticipate one that is still
        queued. `prefill_pending_estimate` already carries the queued view for
        the CU split, and the two answer different questions.

        Cost, not a token count, through the same `_chunk_cost` the DP prefill
        balancer uses: a 2k chunk resuming at 180k attends far more context than
        2k from zero, and on agentic traffic that difference is most of the
        spread between ranks. A token count misses it entirely.

        Derived from `_inflight_spans` rather than accumulated alongside it, so
        the spans stay the one record of what is in flight -- they are cleared
        wholesale when a batch retires, and a parallel counter would be one more
        thing to clear. At most `max_num_seqs` entries.
        """
        return sum(
            self._chunk_cost(start, end - start)
            for start, end, _ in self._inflight_spans.values()
        )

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
        """Decode tokens this rank HAS to run, ahead of actually scheduling.

        One entry of `mtp_k + 1` per decodable sequence, capped by
        `max_num_seqs`. It feeds the cross-rank reduction that picks the CU
        split, and that reduction happens before the batch exists.

        Deliberately ignores `_decode_cap`, so it no longer always matches what
        `_schedule` goes on to produce. The two answer different questions: the
        CU split asks whether there is decode work worth protecting CUs for, and
        a rank throttled to one sequence still has the rest of its batch owed
        and still wants the mask. Sizing the mask off the throttled number would
        drop the protection on exactly the rank whose decode is being squeezed.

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
            allow = self.prefill_delayer.should_allow_prefill(
                prefillable=prefillable,
                pending_tokens=0 if busy else pending_tokens,
                # BOTH queues, the same pair `has_decode_work` reads and for
                # the same reason: `_schedule()` promotes `prefill_done` into
                # `running` and it runs AFTER this call
                # (`_process_engine_step`: drain -> build_prefill_batch ->
                # schedule). On the tick after a prefill batch retires,
                # `prefill_done` holds the newly decodable requests while
                # `running` can still be empty -- so `len(self.running)` alone
                # reports "no decode work" at exactly the moment decode is
                # about to become busy, and the delayer's `g_running_dec == 0`
                # fast path fires `nodecode`: prefill released with no
                # coalescing, shipping whatever happened to be queued. Measured
                # on an agentic run: `nodecode` was 257 of 579 releases (44%),
                # against 549 prefill batches.
                #
                # No `- self._partial_prefill_count` here, unlike the base
                # scheduler's call: a rapidserve partial lives in
                # `prefill_partial`, never in `running` (see
                # `_partial_prefill_remaining_tokens`), so there is nothing to
                # subtract.
                running_decode_batch=len(self.running) + len(self.prefill_done),
                kv_usage=self._kv_usage(),
                has_partial=bool(self.prefill_partial),
                oldest_waiting_age_ms=self._oldest_waiting_prefill_age_ms(),
            )
            if busy or not allow:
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
            chunk = self._plan_prefill_chunk(seq, num_batched_tokens)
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
                chunk = self._plan_prefill_chunk(seq, num_batched_tokens)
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
            # `DecodeEngineCore._process_engine_step`.
            #
            # The ARGUMENT, not `self.cu_fraction`: that one is what this
            # process's decode forwards are using right now, which on the tick
            # that dispatches is still "no mask" -- the batch has not left yet.
            cu_stream_fraction=cu_fraction,
            chunks=chunks,
        )

    def _plan_prefill_chunk(self, seq: Sequence, num_batched_tokens: int) -> int:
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
        room = self._prefill_room(num_batched_tokens, start)
        chunk = self._prefill_chunk_for_budget(num_new_tokens, room, num_batched_tokens)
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
            self._inflight_batch_id = None
            self.prefill_inflight.clear()
            self._inflight_spans.clear()
            # Arm post-prefill decode protection only now. A delayer FIRE
            # merely grants a dispatch; this is the point at which a prefill
            # forward has actually completed, which is what the baseline's
            # own call site means by it.
            if self.prefill_delayer is not None:
                self.prefill_delayer.notify_prefill_executed()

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
        seq.append_token(result.sampled_token_id)
        seq.is_first_decode = True
        # T0 lives in seq.token_ids (so the first decode forward reads it as
        # input), but no postprocess ever sees it in a fwd_output: with
        # deferred output this seq has idx=None on its first decode step and
        # `continue`s before any stream output is built, so T0 would never be
        # emitted and every completion would silently lose its first token.
        # Mark it for injection so the first postprocess that does carry a
        # token for this seq prepends T0 to new_tokens.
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

        scheduled_seqs: dict[int, Sequence] = {}
        num_scheduled_tokens: list[int] = []
        scheduled_spec_decode_tokens: dict[int, np.ndarray] = {}

        # `_decode_cap` is `max_num_seqs` unless the prefill-straggler throttle
        # lowered it for this tick; `set_decode_cap` has already clamped it into
        # [1, max_num_seqs].
        cap = self._decode_cap
        throttled = cap < self.max_num_seqs and len(self.running) > cap
        with self._prefill_lock:
            while self.running and len(scheduled_seqs) < cap:
                seq = self.running.popleft()
                while not self.block_manager.can_append(seq, self.mtp_k + 1):
                    logger.warning("Cannot allocate")
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        self.preempt(seq)
                        break
                else:
                    if self.spec_decode_local and seq.spec_token_ids.size > 0:
                        scheduled_spec_decode_tokens[seq.id] = seq.spec_token_ids
                    num_new_tokens = self.mtp_k + 1
                    self.block_manager.may_append(seq, num_new_tokens)
                    scheduled_seqs[seq.id] = seq
                    seq.type = SequenceType.DECODE
                    num_scheduled_tokens.append(num_new_tokens)

        if not scheduled_seqs:
            return None

        # BEHIND whatever the cap left unscheduled, not in front of it.
        #
        # Uncapped these are the same operation: the loop drains `running`
        # completely, so both put the whole set back in its original order on an
        # empty deque. They differ only when a cap stopped the loop early, and
        # then the old `extendleft(reversed(...))` put the sequences that just
        # ran back at the HEAD -- so the next tick picked the same ones again,
        # and with `cap=1` a single sequence would decode forever while every
        # other request on the rank stalled for the whole prefill.
        #
        # Appending rotates instead: each capped step serves the next slice, and
        # every running sequence gets a turn within `ceil(len(running) / cap)`
        # steps.
        #
        # One consequence worth knowing: `preempt` above pops from the RIGHT, so
        # under an active cap it now targets the most recently decoded sequence
        # rather than the most recently queued one. Only reachable under KV
        # pressure while throttled.
        self.running.extend(scheduled_seqs.values())

        if throttled:
            st = self._throttle_stats
            st[0] += 1
            st[1] += len(self.running) - len(scheduled_seqs)
            if st[0] % 50 == 0:
                # Every 50, like `_log_prefill_balance`. The cost operands that
                # DECIDED the throttle are logged by the engine, which is where
                # both of them exist; this says what it cost in deferred work.
                logger.info(
                    "rs decode throttle: steps=%d cap=%d mean_deferred=%.1f",
                    st[0],
                    cap,
                    st[1] / st[0],
                )

        total_tokens_num_decode = sum(num_scheduled_tokens)

        _log_sched_batch(self.config, "decode", scheduled_seqs, num_scheduled_tokens)
        decode_batch = ScheduledBatch(
            seqs=scheduled_seqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_tokens_num=total_tokens_num_decode,
            total_tokens_num_decode=total_tokens_num_decode,
            total_seqs_num=len(scheduled_seqs),
            total_seqs_num_decode=len(scheduled_seqs),
            num_spec_step=self.mtp_k if self.spec_decode_local else 0,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            cu_stream_fraction=self.cu_fraction,
            state_maintenance_ops=self.block_manager.take_state_maintenance_ops(),
        )
        decode_batch.decode_throttled = throttled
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
