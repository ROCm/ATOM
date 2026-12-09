# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from atom.config import get_current_atom_config
from atom.utils import envs
from atom.utils.tbo.ubatch_splitting import NUM_TBO_UBATCHES, prefill_token_halves


def tbo_overlap_enabled() -> bool:
    return False


def tbo_enabled() -> bool:
    config = get_current_atom_config()
    if config is None:
        return False
    return getattr(config, "enable_tbo", False)


# =====================================================================
# DP-side TBO helpers: a rank's vote and the group's reduction of it.
# =====================================================================


def prefill_tbo_vote(prefill_tokens: int) -> tuple[bool, bool, int, int]:
    """This rank's TBO vote on a prefill of ``prefill_tokens``, cut at the
    token midpoint (`prefill_token_halves`, the cut `cut_prefill_ubatches`
    runs); a decode does not vote (`decide` splits the group's `running_bs`).

    Returns ``(meets_min_tokens, can_split, ub0_tokens, ub1_tokens)``:

      * ``can_split`` — this rank is *structurally* able to split into 2
        ubatches. AND-reduced across DP: if ANY rank can't split, TBO must
        stay off, else that rank runs 1 ubatch while peers run 2 → per-ubatch
        collective size mismatch → RCCL hang.
      * ``meets_min_tokens`` — this rank's prefill reached the min-token bar
        (ATOM_TBO_PREFILL_MIN_TOKENS, e.g. 8k), i.e. big enough to be worth TBO.
        OR-reduced: one rank clearing the bar turns TBO on for everyone, so
        under-filled-but-splittable ranks are force-split to stay aligned.

    Net: ``collective_active = OR(meets_min_tokens) AND AND(can_split)``
    (:func:`sync_dp_metadata`). The ub0/ub1 counts are gathered: each
    micro-batch's MoE gathers every rank's own.
    """
    halves = prefill_token_halves(prefill_tokens)
    if halves is None:
        return False, False, 0, 0
    min_tokens = envs.ATOM_TBO_PREFILL_MIN_TOKENS
    meets_min_tokens = not (min_tokens > 0 and prefill_tokens < min_tokens)
    return meets_min_tokens, True, *halves


@dataclass
class DPSyncResult:
    """Output of :func:`sync_dp_metadata`."""

    # [dp_size] int32 — each rank's scheduled tokens, from which
    # `ForwardMode.decide` settles each rank's running ones.
    scheduled_tokens_per_dp_rank: np.ndarray
    # DP-MAX of the scheduled SEQUENCE count -- the companion to
    # `scheduled_tokens_per_dp_rank` in the other unit. Reduced on EVERY step,
    # not just uniform decode: a captured graph holds its collective at one
    # batch, so a per-rank count is precisely what splits the group into two
    # widths.
    max_bs_across_dp: int
    # Per rank, in DP order: whether its step is a prefill.
    prefill_across_dp: tuple[bool, ...]
    # True iff ANY rank's backend cannot run this step from a graph: a graph
    # replays its collectives, so the group replays or runs eagerly as one.
    any_rank_needs_eager: bool
    # A prefill's split: True iff TBO on AND OR(meets_min_tokens) AND
    # AND(can_split) AND every rank prefills. (One rank clearing the min-token
    # bar turns TBO on for all; under-filled but splittable ranks are
    # force-split to stay collective-aligned. Any rank that structurally can't
    # split vetoes it.) A decode casts no vote: `ForwardMode.decide` splits it.
    tbo_collective_active: bool
    # Per ubatch, every rank's tokens -- only set when tbo_collective_active.
    # Each consumer reduces the row it needs: a gather's sizes are the row, an
    # all2all's receive width its SUM.
    ub_tokens_across_dp: tuple[tuple[int, ...], ...] | None
    # DP-MAX of the per-seq decode length — only set when ``max_seqlen_q`` was
    # passed in (a block drafter under DP). Folded into this packed all_gather so
    # the graph-shape sync no longer needs its own separate all_reduce (halves
    # the per-step DP round-trips).
    max_seqlen_q_across_dp: int | None = None
    # DP-MAX of the requests whose prompt a rank's prefill finishes this step.
    max_final_requests_across_dp: int = 0
    # ATOM_DP_STATE_VOTE_PIGGYBACK: the engines' state-vote flags
    # (`DP_VOTE_FLAGS`), each MAX over the group, when every rank's step
    # carried them; else None.
    vote_across_dp: tuple[int, ...] | None = None
    # DP-AND of every rank's "this step reads nothing of the LM head's logits
    # but each row's greedy pick" -- only set when ``greedy_verify`` was passed
    # in (`ATOM_DP_LM_HEAD_PICKS_EXCHANGE`): the DP-sharded head then exchanges
    # each row's per-shard picks instead of its logits, on every rank alike.
    greedy_verify_across_dp: bool | None = None

    @property
    def any_rank_has_prefill(self) -> bool:
        return any(self.prefill_across_dp)


def _gloo_all_gather(local: torch.Tensor, dp_size: int, dp_group) -> list:
    gathered = [torch.empty_like(local) for _ in range(dp_size)]
    torch.distributed.all_gather(gathered, local, group=dp_group)
    return gathered


# (n_fields, dp_size, device)
#   -> (device group, side stream, src, dst, staged upload, host download)
# Called by the worker's scheduling thread; each call finishes before reuse.
_DEVICE_SYNC_STATE: dict = {}
_DEVICE_SYNC_CALLS = [0]
_DP_SYNC_CONFIG: tuple[str, int] | None = None
# rccl: the gather's own communicator over the DP ranks, so it need not order
# behind the whole compute stream (the drafter and sampling tail overlap the
# host's wait), and the event `mark_dp_sync_point` records after each stage of
# a step that enqueues cross-rank work: the target forward (its MoE layers'
# dispatch / combine, a replayed graph's collectives; `ModelRunner.forward`)
# and the DP-sharded LM head's collectives (`ParallelLMHead._dp_sharded_logits`,
# after the last of them), the last one recorded standing. The next step's
# gather waits for that event on the GPU, so on every GPU it runs after every
# cross-rank kernel the step enqueued before it, and the next step's are
# enqueued only once the host has its result: the two communicators' kernels
# are never in flight together, and every rank meets them in the same order
# (two communicators' spinning kernels in flight together, in different orders
# on different GPUs, deadlocked DEP4 on 12-09). Waiting for the forward also
# keeps the gather from contending with a persistent MoE kernel that needs
# every CU.
_DP_SYNC_GROUP = [None]
_DP_SYNC_POINT: list = [None]


def mark_dp_sync_point() -> None:
    """Record, on the current stream, the point the next gather waits for:
    called after a stage that enqueued cross-rank work, the last call standing.

    Not under a stream capture: a record captured into a graph is no event a
    wait outside it sees. The caller that replays the graph records the point
    after the replay (`ModelRunner.forward`, after `run_model`)."""
    if _DP_SYNC_GROUP[0] is None:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    event = _DP_SYNC_POINT[0]
    if event is None:
        event = _DP_SYNC_POINT[0] = torch.cuda.Event()
    event.record()


def initialize_dp_metadata_sync(dp_group) -> tuple[str, int]:
    """Validate and freeze transport settings before this worker serves steps.

    All DP ranks participate even when a rank's environment is invalid, so
    peers fail here together rather than hanging in mismatched collectives.
    """
    from atom.distributed.group_agreement import group_max_each

    global _DP_SYNC_CONFIG
    _DP_SYNC_CONFIG = None
    _DP_VOTE_ON[0] = None
    _DEVICE_SYNC_STATE.clear()
    _DEVICE_SYNC_CALLS[0] = 0
    backend, verify = "gloo", 0
    invalid_backend = invalid_verify = 0
    try:
        backend = envs.ATOM_DP_SYNC_BACKEND
    except ValueError:
        invalid_backend = 1
    try:
        verify = envs.ATOM_DP_SYNC_VERIFY
    except ValueError:
        invalid_verify = 1
    backend_id = int(backend == "rccl")
    vote_on = int(bool(envs.ATOM_DP_STATE_VOTE_PIGGYBACK))
    (
        bad_backend,
        bad_verify,
        hi_backend,
        neg_lo_backend,
        hi_verify,
        neg_lo_verify,
        hi_vote,
        neg_lo_vote,
    ) = group_max_each(
        (
            invalid_backend,
            invalid_verify,
            backend_id,
            -backend_id,
            verify,
            -verify,
            vote_on,
            -vote_on,
        ),
        dp_group.cpu_group if dp_group.world_size > 1 else None,
    )
    if bad_backend or bad_verify:
        names = []
        if bad_backend:
            names.append("ATOM_DP_SYNC_BACKEND (gloo or rccl)")
        if bad_verify:
            names.append("ATOM_DP_SYNC_VERIFY (nonnegative int64)")
        raise ValueError("Invalid DP sync setting on a DP rank: " + ", ".join(names))
    if hi_backend != -neg_lo_backend or hi_verify != -neg_lo_verify:
        raise ValueError(
            "ATOM_DP_SYNC_BACKEND and ATOM_DP_SYNC_VERIFY must agree across DP ranks"
        )
    if hi_vote != -neg_lo_vote:
        # The vote rows change the gather's width: a mismatch is a corrupt
        # payload on the first step, so it fails here, on every rank.
        raise ValueError("ATOM_DP_STATE_VOTE_PIGGYBACK must agree across DP ranks")
    _DP_SYNC_CONFIG = (backend, verify)
    _DP_VOTE_ON[0] = bool(vote_on)
    _DP_SYNC_GROUP[0] = _DP_SYNC_POINT[0] = None
    # `new_group` is collective over the world: only where the DP group is the
    # world (DP attention at TP 1), so every rank creates the same group.
    if (
        backend == "rccl"
        and dp_group.world_size > 1
        and torch.cuda.is_available()
        and dp_group.world_size == torch.distributed.get_world_size()
    ):
        _DP_SYNC_GROUP[0] = torch.distributed.new_group(
            ranks=list(dp_group.ranks), backend="nccl"
        )
    return _DP_SYNC_CONFIG


# ATOM_DP_STATE_VOTE_PIGGYBACK, frozen by `initialize_dp_metadata_sync`: the
# engine's state-vote flags ride the step's gather (`sync_dp_metadata`).
_DP_VOTE_ON: list = [None]
# The flags in DP_VOTE_FLAGS order, MAX over the DP group, of this process's
# last gather that carried a vote on every rank; None after one that did not.
# `ModelRunner.forward` hands it back with the step's output
# (`ScheduledBatchOutput.dp_vote`), and takes it, so a stale one never rides
# a later output.
_LAST_DP_VOTE: list = [None]
# The engine's state-vote flags (`DPEngineCoreProc._sync_dp_state`), in wire
# order, plus whether a utility command is waiting on the rank.
DP_VOTE_FLAGS = (
    "unfinished",
    "shutdown",
    "held",
    "hidden",
    "decoding",
    "utility_pending",
)


def dp_vote_piggyback_on() -> bool:
    if _DP_VOTE_ON[0] is not None:
        return _DP_VOTE_ON[0]
    return bool(envs.ATOM_DP_STATE_VOTE_PIGGYBACK)


def take_last_dp_vote() -> tuple[int, ...] | None:
    vote, _LAST_DP_VOTE[0] = _LAST_DP_VOTE[0], None
    return vote


def _dp_sync_config() -> tuple[str, int]:
    # Standalone callers/tests have no ModelRunner. Production initializes
    # once, so changing the process environment cannot change wire ordering.
    if _DP_SYNC_CONFIG is not None:
        return _DP_SYNC_CONFIG
    return envs.ATOM_DP_SYNC_BACKEND, envs.ATOM_DP_SYNC_VERIFY


def _device_all_gather(local: torch.Tensor, dp_size: int, dp_group) -> torch.Tensor:
    """`local` from every DP rank as a [dp_size, n] CPU tensor, on a side
    stream: over the DP sync group once this GPU has run the last step's
    cross-rank work (`mark_dp_sync_point`), else over the DP device group after
    all of the caller's compute work.

    The upload, the wait for that point, the collective and the download are
    all queued before the host waits, and the host waits once, for the
    download: nothing on the host stands between the point and the collective,
    which the GPU launches as soon as it reaches the point."""
    from aiter.dist.parallel_state import get_dp_group

    dp = get_dp_group()
    if dp.cpu_group is not dp_group or dp.world_size != dp_size:
        raise RuntimeError("DP sync CPU and device groups must describe the same ranks")
    device_group = _DP_SYNC_GROUP[0] or dp.device_group
    n = local.numel()
    dev = torch.device("cuda", torch.cuda.current_device())
    caller = torch.cuda.current_stream(dev)
    key = (n, dp_size, dev.index)
    state = _DEVICE_SYNC_STATE.get(key)
    if state is None or state[0] is not device_group:
        stream = torch.cuda.Stream(device=dev)
        # Even empty buffers can reuse allocator memory with pending work on
        # their allocation stream. Allocate on the stream that uses them so
        # storage reuse is ordered there. The collective dependency is below.
        with torch.cuda.stream(stream):
            src = torch.empty(n, dtype=torch.int32, device=dev)
            dst = torch.empty(dp_size * n, dtype=torch.int32, device=dev)
            # Pinned both ways, so neither copy is a host wait: an upload from
            # pageable memory blocks the host until the stream reaches it,
            # i.e. until the point below.
            staged = torch.empty(n, dtype=torch.int32, device="cpu", pin_memory=True)
            host = torch.empty(
                dp_size * n, dtype=torch.int32, device="cpu", pin_memory=True
            )
        state = (device_group, stream, src, dst, staged, host)
        _DEVICE_SYNC_STATE[key] = state
    _, stream, src, dst, staged, host = state
    # The last call's upload read `staged` before its download, which that
    # call waited for.
    staged.copy_(local)
    point = _DP_SYNC_POINT[0] if device_group is _DP_SYNC_GROUP[0] else None
    with torch.cuda.stream(stream):
        # A copy no peer waits on: queued ahead of the point.
        src.copy_(staged, non_blocking=True)
        # The DP communicator can also carry the previous forward's LM-head
        # all_to_all, including inside a replayed graph. Order it before this
        # gather on every call, including cache reuse. TBO rejoins its comm
        # stream onto the caller's compute stream before the next step
        # prepares metadata. A wait on the GPU, not on the host.
        if point is not None:
            stream.wait_event(point)
        else:
            stream.wait_stream(caller)
        torch.distributed.all_gather_into_tensor(dst, src, group=device_group)
        host.copy_(dst, non_blocking=True)
    stream.synchronize()
    out = host.view(dp_size, n).clone()
    verify = _dp_sync_config()[1]
    if verify > 0:
        _DEVICE_SYNC_CALLS[0] += 1
        if _DEVICE_SYNC_CALLS[0] % verify == 0:
            ref = torch.stack(_gloo_all_gather(local, dp_size, dp_group))
            if not torch.equal(ref, out):
                raise RuntimeError(
                    f"DP sync mismatch: device {out.tolist()} vs gloo {ref.tolist()}"
                )
    return out


def sync_dp_metadata(
    *,
    dp_group,
    dp_size: int,
    scheduled_tokens: int,
    scheduled_bs: int,
    is_prefill: bool,
    tbo_on: bool,
    running_tokens_per_dp_rank: np.ndarray,
    needs_eager: bool = False,
    final_requests: int = 0,
    local_meets_min_tokens: bool = False,
    local_can_split: bool = False,
    local_ub_tokens: tuple[int, int] = (0, 0),
    max_seqlen_q: int | None = None,
    vote: tuple[int, ...] | None = None,
    greedy_verify: bool | None = None,
) -> DPSyncResult:
    """Single packed DP all_gather over all per-rank scalars a decode/prefill
    step needs synchronized: DP token padding, the prefill fan-out, whether the
    group runs eagerly, the cross-DP TBO gate, and (when active) the DSpark
    graph-shape MAX.

    A block drafter folds its per-seq length sync in here too (one extra field),
    so the step issues one collective instead of two.

    One all_gather of ``n_fields`` int32 values per rank. When TBO is off
    only the first 5 fields are exchanged.

    Layout (``sync`` is ``[n_fields, dp_size]``):

      row 0 : scheduled_tokens         -> scheduled_tokens_per_dp_rank
      row 1 : scheduled_bs             -> max_bs_across_dp (MAX)
      row 2 : is_prefill (0/1)         -> prefill_across_dp, any_rank_has_prefill (OR)
      row 3 : needs_eager (0/1)        -> any_rank_needs_eager (OR)
      row 4 : final_requests           -> max_final_requests_across_dp (MAX)
      row 5 : meets_min_tokens (0/1)   -> OR  -> any rank reached the min-token bar [TBO only]
      row 6 : can_split (0/1)          -> AND -> every rank can split              [TBO only]
      row 7 : ub0_tokens               -> ub_tokens_across_dp[0]  [TBO prefill only]
      row 8 : ub1_tokens               -> ub_tokens_across_dp[1]  [TBO prefill only]
      row k+0 : max_seqlen_q           -> max_seqlen_q_across_dp (MAX)  [DSpark only]
      row v+0 : has_vote (0/1)         -> MIN: every rank's step carried a vote
      row v+1.. : `DP_VOTE_FLAGS`      -> vote_across_dp (MAX each)  [piggyback only]
      last    : greedy_verify (0/1)    -> greedy_verify_across_dp (AND)
                                          [ATOM_DP_LM_HEAD_PICKS_EXCHANGE only]

    ``vote``: the engine's state-vote flags for this step
    (ATOM_DP_STATE_VOTE_PIGGYBACK, `dp_vote_piggyback_on`). With the piggyback
    on, every step of every rank sends the vote rows, a step with no vote of its
    own (warmup, a runner-internal forward) as has_vote 0, so the payload is
    the same width on every rank; the result is also left for
    `take_last_dp_vote`.

    ``greedy_verify``: whether this rank's step reads nothing of the LM head's
    logits but each row's greedy pick (`dp_greedy_verify`). Global-config
    gated like ``max_seqlen_q``: every rank appends the field or none does. It
    rides past the vote rows, so both widths stay the same on every rank.

    ``final_requests``: the requests whose prompt this rank's prefill
    finishes, for a model whose prefill runs some layers on those requests'
    rows alone and sizes their collectives from the group's
    (`deepseek_v41.bounded_replay`).

    Rows 0 and 1 are the same batch in ATOM's two units; both ride this one
    collective because agreeing on only one of them still leaves two shapes.

    Gate: ``active = OR(meets_min_tokens) AND AND(can_split)``, a prefill's
    only: a decoding rank votes neither.

    ``max_seqlen_q`` folds a block drafter's per-step graph-shape sync into this
    same packed all_gather. It is global-config gated (DSpark on + DP), so every
    rank appends the same field and the payload stays symmetric.

    Neither the batch nor the token total needs a row of its own here: rows 1 and
    0 already carry them, and a step that reaches the reduction with every rank
    decoding has `scheduled_tokens` == its decode total on every rank.

    A rank with no request reports no phase of its own: row 2 reads as the
    group's for it (prefill when any rank prefills).

    ``running_tokens_per_dp_rank`` (the caller's [dp_size] buffer) is filled
    with every rank's running tokens on a ragged step: its scheduled ones, or
    for a rank with none one running token (two under TBO), at most the
    group's smallest nonzero count.
    `ForwardMode.decide` raises them where the step is not ragged.
    """
    tbo_fields = 9 if tbo_on else 5
    dspark_on = max_seqlen_q is not None
    vote_on = dp_vote_piggyback_on()
    vote_at = tbo_fields + (1 if dspark_on else 0)
    vote_end = vote_at + (1 + len(DP_VOTE_FLAGS) if vote_on else 0)
    picks_on = greedy_verify is not None
    n_fields = vote_end + (1 if picks_on else 0)
    local = torch.zeros(n_fields, dtype=torch.int32, device="cpu")
    local[0] = scheduled_tokens
    local[1] = scheduled_bs
    local[2] = 1 if is_prefill else 0
    local[3] = 1 if needs_eager else 0
    local[4] = final_requests
    if tbo_on:
        local[5] = 1 if local_meets_min_tokens else 0
        local[6] = 1 if local_can_split else 0
        local[7] = local_ub_tokens[0]
        local[8] = local_ub_tokens[1]
    if dspark_on:
        local[tbo_fields + 0] = max_seqlen_q
    if vote_on and vote is not None:
        if len(vote) != len(DP_VOTE_FLAGS):
            raise ValueError(
                f"a DP vote has {len(DP_VOTE_FLAGS)} flags {DP_VOTE_FLAGS}, "
                f"got {len(vote)}"
            )
        local[vote_at] = 1
        local[vote_at + 1 : vote_end] = torch.tensor(
            [1 if flag else 0 for flag in vote], dtype=torch.int32
        )
    if picks_on:
        local[n_fields - 1] = 1 if greedy_verify else 0

    # A group of one is its own row, with nothing to exchange.
    gathered = [local]
    if dp_size > 1:
        # ForwardMode.decide runs in prepare_model before forward/replay.
        # Capture builds synthetic contexts without this host-facing gather.
        if _dp_sync_config()[0] == "rccl":
            gathered = list(_device_all_gather(local, dp_size, dp_group).unbind(0))
        else:
            gathered = _gloo_all_gather(local, dp_size, dp_group)
    sync = torch.stack(gathered, dim=1).numpy()  # [n_fields, dp_size]

    scheduled_tokens_per_dp_rank = sync[0]
    np.copyto(running_tokens_per_dp_rank, scheduled_tokens_per_dp_rank)
    idle = scheduled_tokens_per_dp_rank == 0
    if idle.any() and not idle.all():
        # A rank with no request runs the group's phase and, on a ragged step,
        # the fewest running tokens a TBO prefill can split (1 + 1), never more
        # than the group's smallest nonzero count. It neither turns TBO on nor
        # vetoes it.
        running_tokens = min(
            scheduled_tokens_per_dp_rank[~idle].min(), 2 if tbo_on else 1
        )
        running_tokens_per_dp_rank[idle] = running_tokens
        prefill = sync[2].any()
        sync[2][idle] = prefill
        if tbo_on:
            sync[5][idle] = 0
            if prefill:
                _, can_split, ub0, ub1 = prefill_tbo_vote(running_tokens)
                sync[6][idle], sync[7][idle], sync[8][idle] = can_split, ub0, ub1
    max_bs_across_dp = int(sync[1].max())
    any_rank_needs_eager = bool(sync[3].any())
    tbo_collective_active = False
    ub_tokens_across_dp: tuple[tuple[int, ...], ...] | None = None
    if tbo_on:
        # OR(meets_min_tokens): one rank reaching the min-token bar turns TBO on
        # for all. AND(can_split): but EVERY rank must be structurally splittable, else
        # that rank would run 1 ubatch while peers run 2 → per-ubatch collective
        # size mismatch → RCCL hang. Under-filled-but-splittable ranks then
        # split too (`cut_prefill_ubatches` has no min-token bar of its own)
        # to stay aligned. A decoding rank votes neither, so a step
        # some rank decodes never splits here.
        tbo_collective_active = bool(sync[5].any()) and bool(sync[6].all())
        if tbo_collective_active:
            ub_tokens_across_dp = (tuple(sync[7].tolist()), tuple(sync[8].tolist()))

    max_seqlen_q_across_dp: int | None = None
    if dspark_on:
        max_seqlen_q_across_dp = int(sync[tbo_fields + 0].max())
    vote_across_dp: tuple[int, ...] | None = None
    if vote_on:
        # Every rank's or none: a step some rank sent without a vote gives the
        # same None on every rank, so their engines fail alike.
        if int(sync[vote_at].min()) == 1:
            vote_across_dp = tuple(
                int(row.max()) for row in sync[vote_at + 1 : vote_end]
            )
        _LAST_DP_VOTE[0] = vote_across_dp
    # Read off the exchanged rows only: an idle rank's row is its own 0 (it
    # verifies nothing), never patched from the group's like row 2.
    greedy_verify_across_dp = bool(sync[n_fields - 1].all()) if picks_on else None

    return DPSyncResult(
        scheduled_tokens_per_dp_rank=scheduled_tokens_per_dp_rank,
        max_bs_across_dp=max_bs_across_dp,
        prefill_across_dp=tuple(bool(p) for p in sync[2].tolist()),
        any_rank_needs_eager=any_rank_needs_eager,
        tbo_collective_active=tbo_collective_active,
        ub_tokens_across_dp=ub_tokens_across_dp,
        max_seqlen_q_across_dp=max_seqlen_q_across_dp,
        max_final_requests_across_dp=int(sync[4].max()),
        vote_across_dp=vote_across_dp,
        greedy_verify_across_dp=greedy_verify_across_dp,
    )


_THREAD_ID_TO_CONTEXT: dict[int, int] = {}
_CURRENT_CONTEXTS: list["TBOContext | None"] = []
_NUM_UBATCHES: int = NUM_TBO_UBATCHES

# Per-ubatch independent pynccl TP communicators for the pure-TP all_reduce
# overlap (see `tbo_all_reduce`).
_TBO_TP_UBATCH_COMMS: "list | None" = None


def tbo_get_ubatch_tp_comm(ubatch_id: int):
    """Return this ubatch's dedicated pynccl TP communicator, building the pair
    lazily on first use. Returns None if TP world size == 1 (no AR needed)."""
    global _TBO_TP_UBATCH_COMMS
    if _TBO_TP_UBATCH_COMMS is not None:
        return _TBO_TP_UBATCH_COMMS[ubatch_id]

    from aiter.dist.device_communicators.communicator_pynccl import (
        PyNcclCommunicator,
    )
    from aiter.dist.parallel_state import get_tp_group

    tp = get_tp_group()
    if tp.world_size == 1:
        _TBO_TP_UBATCH_COMMS = [None] * _NUM_UBATCHES
        return None

    # One independent communicator per ubatch. Construction runs a warmup
    # all_reduce (a collective), so every rank must build the same number in the
    # same order — guaranteed here because all ranks run TBO in lockstep and hit
    # this on the same forward. Bound to the TP cpu_group (non-NCCL backend),
    # exactly like the shared pynccl_comm.
    comms = []
    for _ in range(_NUM_UBATCHES):
        comms.append(PyNcclCommunicator(group=tp.cpu_group, device=tp.device))
    _TBO_TP_UBATCH_COMMS = comms
    return _TBO_TP_UBATCH_COMMS[ubatch_id]


class TBOContext:
    """Context manager for micro-batch dual-thread overlap.

    Modelled after vLLM's ``UBatchContext``.  Each ubatch thread enters
    its own ``TBOContext`` as a context manager; synchronisation between
    threads uses threading events arranged in a circular ring:

        cpu_signal_event[i] == cpu_wait_event[(i+1) % N]

    so setting ``self.cpu_signal_event`` wakes the *next* thread while
    ``self.cpu_wait_event.wait()`` sleeps the *current* thread.

    GPU synchronisation uses ``torch.Event`` objects for non-blocking
    stream-to-stream ordering (no CPU-blocking synchronize calls).
    """

    def __init__(
        self,
        ubatch_id: int,
        compute_stream: torch.cuda.Stream,
        comm_stream: torch.cuda.Stream,
        forward_context,  # ForwardContext for this ubatch
        ready_barrier: threading.Barrier,
        cpu_wait_event: threading.Event,
        cpu_signal_event: threading.Event,
        gpu_comm_done_event: torch.Event,
        gpu_compute_done_event: torch.Event,
    ):
        self.ubatch_id = ubatch_id
        self.compute_stream = compute_stream
        self.comm_stream = comm_stream
        self.forward_context = forward_context
        self.ready_barrier = ready_barrier
        self.cpu_wait_event = cpu_wait_event
        self.cpu_signal_event = cpu_signal_event
        self.gpu_comm_done_event = gpu_comm_done_event
        self.gpu_compute_done_event = gpu_compute_done_event
        self.current_stream = compute_stream
        self.recv_hook: Callable | None = None
        # Set True when this ubatch's model.forward returns (or raises).
        # Partner thread checks this in `_cpu_yield` so it doesn't sleep
        # forever if we exited (cleanly or via exception) ahead of it.
        self.done: bool = False
        # Filled by `make_tbo_contexts` — points to the OTHER ubatch's ctx.
        self.partner: TBOContext | None = None

    # -- context manager protocol ----------------------------------------

    def __enter__(self):
        _THREAD_ID_TO_CONTEXT[threading.get_ident()] = self.ubatch_id
        _CURRENT_CONTEXTS[self.ubatch_id] = self

        # All threads reach the barrier, then the main thread wakes thread 0
        self.ready_barrier.wait()

        # Wait for our turn (thread 0 is woken by the main thread)
        self.cpu_wait_event.wait()
        self.cpu_wait_event.clear()

        self._restore_context()
        self.update_stream(self.compute_stream)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _CURRENT_CONTEXTS[self.ubatch_id] = None
        del _THREAD_ID_TO_CONTEXT[threading.get_ident()]
        self.maybe_run_recv_hook()
        # Mark this ubatch done BEFORE the final signal so that if the partner
        # is racing into its next `_cpu_yield` between our signal and its wait,
        # it observes `partner.done == True` and skips the wait instead of
        # sleeping forever. Without this, any asymmetry (e.g. partner exits
        # mid-forward via exception) leaves the survivor wedged on the next
        # yield: the dead partner only signals exactly once from __exit__,
        # but the survivor still has ≥1 yield left to do.
        self.done = True
        # No CPU-blocking synchronize — GPU ordering is handled by
        # torch.Event record/wait (`switch_to_compute_sync` and the yields).
        self.cpu_signal_event.set()
        self.cpu_wait_event.clear()
        return False

    # -- stream management ------------------------------------------------

    def update_stream(self, stream):
        self.current_stream = stream
        torch.cuda.set_stream(self.current_stream)

    # -- GPU event sync (non-blocking, no CPU synchronize) ---------------

    def _signal_comm_done(self):
        self.gpu_comm_done_event.record(self.comm_stream)

    def _signal_compute_done(self):
        self.gpu_compute_done_event.record(self.compute_stream)

    def _wait_compute_done(self):
        self.comm_stream.wait_event(self.gpu_compute_done_event)

    def _wait_comm_done(self):
        self.compute_stream.wait_event(self.gpu_comm_done_event)

    def switch_to_compute_sync(self):
        """Switch from comm to compute stream with GPU event ordering."""
        self._signal_comm_done()
        self.update_stream(self.compute_stream)
        self._wait_comm_done()

    # -- forward context --------------------------------------------------

    def _restore_context(self):
        from atom.utils.forward_context import _forward_context_local

        _forward_context_local.ctx = self.forward_context

    # -- CPU yield (ping-pong) -------------------------------------------

    def _cpu_yield(self):
        """Wake the next thread and sleep until woken.

        If the partner ubatch has already finished (cleanly or via exception
        — see `__exit__` above), there is nobody to wake us, so we must not
        block. Returning immediately here lets the survivor finish its
        remaining yields and exit normally, so the main thread's `t.join()`
        can complete and any captured `errors[idx]` can be raised.
        """
        self.cpu_signal_event.set()
        if self.partner is not None and self.partner.done:
            self.cpu_wait_event.clear()
            self._restore_context()
            return
        self.cpu_wait_event.wait()
        self.cpu_wait_event.clear()
        self._restore_context()

    def yield_(self):
        """Yield CPU, preserving current stream."""
        self._cpu_yield()
        self.update_stream(self.current_stream)

    def yield_and_switch_from_compute_to_comm(self):
        """Record compute-done, yield, switch to comm stream."""
        self._signal_compute_done()
        self._cpu_yield()
        self.update_stream(self.comm_stream)
        self._wait_compute_done()

    def yield_and_switch_from_comm_to_compute(self):
        """Record comm-done, yield, switch to compute stream."""
        self._signal_comm_done()
        self._cpu_yield()
        self.update_stream(self.compute_stream)
        self._wait_comm_done()

    # -- recv hook --------------------------------------------------------

    def maybe_run_recv_hook(self):
        if self.recv_hook is not None:
            self.recv_hook()
            self.recv_hook = None


def tbo_active() -> bool:
    """True if current thread is running inside TBO dual-thread execution."""
    return threading.get_ident() in _THREAD_ID_TO_CONTEXT


def tbo_current_ubatch_id() -> int:
    return _THREAD_ID_TO_CONTEXT.get(threading.get_ident(), 0)


def _get_current_tbo_context() -> "TBOContext":
    ctx_idx = _THREAD_ID_TO_CONTEXT[threading.get_ident()]
    return _CURRENT_CONTEXTS[ctx_idx]


def tbo_yield():
    """Yield CPU to the other ubatch thread."""
    if not tbo_active():
        return
    _get_current_tbo_context().yield_()


def tbo_register_recv_hook(hook: Callable):
    """Register a recv completion hook on the NEXT ubatch's context."""
    ctx_idx = _THREAD_ID_TO_CONTEXT[threading.get_ident()]
    next_ctx = _CURRENT_CONTEXTS[(ctx_idx + 1) % _NUM_UBATCHES]
    next_ctx.recv_hook = hook


def tbo_maybe_run_recv_hook():
    """Run any pending recv hook from the other ubatch."""
    if not tbo_active():
        return
    _get_current_tbo_context().maybe_run_recv_hook()


def tbo_get_comm_stream() -> torch.cuda.Stream:
    return _get_current_tbo_context().comm_stream


def tbo_get_compute_stream() -> torch.cuda.Stream:
    return _get_current_tbo_context().compute_stream


def _tbo_yield_and_switch_from_compute_to_comm():
    """Record compute-done event, yield to other thread, switch to comm stream.
    Private: a comm phase goes through `tbo_on_comm`, which also holds its
    outputs for the compute stream. MoRI is the one caller outside it."""
    _get_current_tbo_context().yield_and_switch_from_compute_to_comm()


def tbo_switch_to_compute_sync():
    """Switch from comm stream back to compute stream with GPU event sync."""
    _get_current_tbo_context().switch_to_compute_sync()


def _tbo_mark_used_on_compute(*tensors):
    """Mark `tensors`, allocated on this ubatch's comm stream, as in use on its
    compute stream, which reads them. Freed without it, their memory goes back
    to the comm stream at once, and the comm stream waits only on its own
    ubatch's compute: the other ubatch's next collective can overwrite them
    before this ubatch's kernels have read them. Walks into lists and tuples;
    skips anything else not a tensor."""
    stream = _get_current_tbo_context().compute_stream

    def mark(items):
        for t in items:
            if isinstance(t, torch.Tensor):
                t.record_stream(stream)
            elif isinstance(t, (list, tuple)):
                mark(t)

    mark(tensors)


def tbo_on_comm(fn: Callable, *args, hold: bool = True):
    """`fn(*args)` as a comm phase: under TBO, yield to the other ubatch, run it
    on the comm stream, switch back to compute, and, with `hold`, hold what it
    returns (a tensor, or a list / tuple of them) for the compute stream.
    Outside TBO, just `fn(*args)`.

    `hold=False` skips the hold. Holding the outputs of the TP all-reduce and
    the DP gather / scatter, V4-Pro TP / DP TBO hits a GPU fault
    (HSA_STATUS_ERROR_OUT_OF_RESOURCES). The DP gather / scatter keep the
    reuse race the hold closes. The TP all-reduce's comm phase returns
    nothing: it writes into memory allocated on the compute stream before the
    phase, which closes the race without a hold."""
    if not tbo_active():
        return fn(*args)
    _tbo_yield_and_switch_from_compute_to_comm()
    out = fn(*args)
    tbo_switch_to_compute_sync()
    if hold:
        _tbo_mark_used_on_compute(out)
    return out


def tbo_exclusive(fn: Callable, *args):
    """`fn(*args)` with nothing else of this TBO step beside it, for a
    persistent kernel that needs the whole GPU (MegaMoE); no yield inside."""
    if not tbo_active():
        return fn(*args)
    ctx = _get_current_tbo_context()
    compute, comm = ctx.compute_stream, ctx.comm_stream
    if torch.cuda.current_stream() != compute:
        raise RuntimeError("tbo_exclusive: called off the compute stream")
    compute.wait_stream(comm)
    out = fn(*args)
    comm.wait_stream(compute)
    return out


def tbo_yield_and_switch_from_comm_to_compute():
    """Record comm-done event, yield to other thread, switch to compute stream."""
    _get_current_tbo_context().yield_and_switch_from_comm_to_compute()


def tbo_switch_to_compute():
    """Switch to compute stream without sync (non-blocking)."""
    _get_current_tbo_context().update_stream(_get_current_tbo_context().compute_stream)


def tbo_switch_to_comm():
    """Switch to comm stream without sync."""
    _get_current_tbo_context().update_stream(_get_current_tbo_context().comm_stream)


def make_tbo_contexts(
    num_micro_batches: int,
    compute_stream: torch.cuda.Stream,
    comm_stream: torch.cuda.Stream,
    forward_contexts: list,
    ready_barrier: threading.Barrier,
) -> list[TBOContext]:
    """Create TBOContext instances for all micro-batches.

    Threading events are arranged in a ring so that each context's
    ``cpu_signal_event`` is the *next* context's ``cpu_wait_event``.
    """
    global _NUM_UBATCHES
    assert num_micro_batches > 1

    _NUM_UBATCHES = num_micro_batches
    # Grow the global context list if needed
    while len(_CURRENT_CONTEXTS) < num_micro_batches:
        _CURRENT_CONTEXTS.append(None)

    cpu_events = [threading.Event() for _ in range(num_micro_batches)]
    gpu_comm_done_events = [torch.Event() for _ in range(num_micro_batches)]
    gpu_compute_done_events = [torch.Event() for _ in range(num_micro_batches)]

    ctxs = []
    for i in range(num_micro_batches):
        ctx = TBOContext(
            ubatch_id=i,
            compute_stream=compute_stream,
            comm_stream=comm_stream,
            forward_context=forward_contexts[i],
            ready_barrier=ready_barrier,
            cpu_wait_event=cpu_events[i],
            cpu_signal_event=cpu_events[(i + 1) % num_micro_batches],
            gpu_comm_done_event=gpu_comm_done_events[i],
            gpu_compute_done_event=gpu_compute_done_events[i],
        )
        ctxs.append(ctx)

    # Link each ctx to its neighbour in the ping-pong ring so that `_cpu_yield`
    # can short-circuit when the partner has exited. For N=2 (the only case
    # we run today) `partner` is just the other ctx. For N>2 we point at the
    # NEXT ctx (the one whose `cpu_wait_event` is our `cpu_signal_event`'s
    # target) — that's the only one whose `done` flag can leave us wedged.
    for i, ctx in enumerate(ctxs):
        ctx.partner = ctxs[(i + 1) % num_micro_batches]

    return ctxs
