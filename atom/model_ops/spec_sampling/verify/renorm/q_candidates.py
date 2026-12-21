# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A draft slot's stored q in the renorm (`top_k_top_p_renorm_from_tile_stats`,
module doc, item 4): its ids, their probabilities and their logits read
before the slot's floor (`issue_q_candidate_loads`, then
`gather_q_candidate_logits`: nothing of it waits on the floor, nothing past
the floor reads the store), then p_f
at every stored id, q(x), p_f summed over the stored ids and each tile's
share of its survivors' mass held by them (`p_at_q_candidates`)."""

import functools
from typing import NamedTuple

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.hand_off import HandOffAccess
from atom.model_ops.spec_sampling.sparse_q_store import (
    q_or_zero_if_invalid,
    q_words,
)
from atom.model_ops.spec_sampling.verify.layout import (
    THREADS,
    LogitFormat,
    at_group,
    cta_waves,
    group_tile,
    q_ragged,
    tile_groups,
    tile_reduce_lanes,
)
from atom.model_ops.spec_sampling.verify.logits import (
    logit_offset,
    logit_type,
    max_key,
    tile_of_id,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import store_pending
from atom.mono.device.ops import (
    bound,
    close_dma_group,
    hw_exp2,
    intrinsic_lds_dma,
    lane_reduce_scatters,
    ld_i32,
    rsrc,
    traced,
    uniform,
    uniform_below,
    wave_of,
    wave_offsets,
    wave_sum,
)
from atom.mono.device.pointers import g_ld


def _logit_where(token_logits, token_id, in_count, geometry, fmt: LogitFormat):
    """``token_id``'s logit of ``fmt`` as f32 where ``in_count``,
    ``token_logits`` its token's ``(first logit's address, vocab shard
    stride)``; elsewhere 0. One shard: through the token's resource, an off
    lane's index past it (no access). More: at the lane's own address
    (`logits.logit_offset`), as a token's shards may lie further apart than
    a resource reaches; an off lane reads the token's first logit. The
    renorm's `_uniform_logit_where` is its read of one uniform id, masked by
    a resource of no extent instead."""
    base, vocab_shard_stride = token_logits
    if const_expr(geometry.num_vocab_shards > 1):
        offset = logit_offset(token_id, geometry, vocab_shard_stride)
        at = in_count.select(offset, Int64(0))
        logit = Float32(g_ld(base + at * fmt.bytes, logit_type(fmt), fmt.bytes))
        return in_count.select(logit, Float32(0.0))
    extent = geometry.vocab_size
    logits = rsrc(base, extent * fmt.bytes)
    return Float32(
        bo.buffer_load(
            logits,
            in_count.select(token_id, extent),
            vec_width=1,
            dtype=logit_type(fmt),
        )
    )


def _thread_share_location(q_row, first, num_q_candidates: int):
    """Where this thread's share of store row ``q_row`` from its entry
    ``first`` lies, as `_load_thread_share_words` reads it: the word in the
    tensor, or, where the shares run past a row (`q_ragged`), the row's byte
    offset and the entry."""
    if const_expr(q_ragged(num_q_candidates)):
        return Int64(q_row) * (num_q_candidates * 4), first
    return q_row * num_q_candidates + first


def _load_thread_share_words(ptr, at, q_entries_per_thread: int, num_q_candidates: int):
    """This thread's ``q_entries_per_thread`` words of a store tensor at
    ``at`` (`_thread_share_location`): ragged, through the row's own
    resource, those past the row 0."""
    if const_expr(q_ragged(num_q_candidates)):
        row, first = at
        return q_words(
            ptr + row, first, q_entries_per_thread, num_q_candidates * 4, True
        )
    return q_words(ptr, at, q_entries_per_thread)


def _q_candidate_survivor_share(tiles, p_f, group, num_tiles: int, tile_in_group):
    """Tile ``tile_in_group`` of group ``group``'s share of a thread's stored
    entries' ``p_f`` (0 past the slot's ``num_tiles``), traced where the
    halving takes it (`_q_candidate_survivor_shares`)."""
    v = Float32(0.0)
    tile = group_tile(tile_in_group, group, wave_of(None))
    if tile < num_tiles:
        for t, p in zip(tiles, p_f):
            v = v + (t == tile).select(p, Float32(0.0))
    return v


def _q_candidate_survivor_shares(tiles, p_f, num_tiles: int, tile_in_group):
    """Tile ``tile_in_group`` of each group's `_q_candidate_survivor_share`,
    a group each: a `lane_reduce_scatters` leaf, so a halving takes every
    group's compares for that tile where they are made."""
    return tuple(
        _q_candidate_survivor_share(tiles, p_f, g, num_tiles, tile_in_group)
        for g in range(tile_groups(num_tiles, wave_of(None)))
    )


class QCandidates(NamedTuple):
    """A slot's stored q as far as its logits (`gather_q_candidate_logits`), none of
    its floor needed."""

    #: Whether the slot has one: a draft slot of a request with a stored q.
    has_q: object
    #: Its row in the store (0 where none).
    q_row: object
    #: Where this thread's words lie (`_thread_share_location`).
    at: object
    #: Its entries (0 where none).
    q_count: object
    #: Each of this thread's ids' logit.
    logits: list


def _q_candidates(
    has_q, q_row, q_count, logits, tid, num_q_candidates: int, q_entries_per_thread: int
):
    """`QCandidates` of a slot's q row ``q_row`` (any where it has none)."""
    row = has_q.select(q_row, Int32(0))
    return QCandidates(
        has_q,
        row,
        _thread_share_location(row, tid * q_entries_per_thread, num_q_candidates),
        q_count,
        logits,
    )


def load_q_row_base(q_row_base, req_idx):
    """Request ``req_idx``'s first row in the store (-1: none), loaded where
    the slot alone locates it: `issue_q_candidate_loads` waits on it with
    the slot's span."""
    return ld_i32(q_row_base, req_idx)


class QCandidateLoads(NamedTuple):
    """A slot's stored q words as issued (`issue_q_candidate_loads`), none
    waited on yet."""

    has_q: object
    q_row: object
    at: object
    #: This thread's ids and their probabilities' words.
    ids: list
    prob_words: list
    #: The row's meta word holding its count.
    count_word: object


def _copy_thread_share_words(
    ptr, at, park, tid, q_entries_per_thread: int, num_q_candidates: int
):
    """`_load_thread_share_words`' words copied into the LDS array ``park``
    instead, a word a lane a copy (`ops.intrinsic_lds_dma`), entry ``e`` of
    every thread one run of lanes (`parked_q_candidate_words`' layout): no
    register holds them. The copies closed as a group (`ops.close_dma_group`),
    so a wait for any load this wave issues past them covers them too."""
    wave_size = wave_of(None)
    wave = uniform_below(tid // wave_size, cta_waves(wave_size))
    if const_expr(q_ragged(num_q_candidates)):
        row, first = at
        words = rsrc(ptr + row, num_q_candidates * 4)
    else:
        words, first = rsrc(ptr), at
    for e in range_constexpr(q_entries_per_thread):
        intrinsic_lds_dma(
            words, first * 4, park.ptr + e * THREADS + wave * wave_size, 4, base=4 * e
        )
    close_dma_group()


@traced
def issue_q_candidate_loads(q, span, ctx, probs_park=None) -> QCandidateLoads:
    """A slot's stored q words issued (``q``: the store's ids,
    probabilities and meta), nothing waiting on them here: this thread's
    ids, their probabilities (read with the ids, so nothing past the floor
    reads the store again) and the row's count, its logits gathered past
    them (`gather_q_candidate_logits`). Given ``probs_park`` (an LDS array),
    the probabilities are copied into it ahead of the ids
    (`_copy_thread_share_words`), so the ids' wait covers them, and none
    are loaded. A slot without one (a bonus slot, or a request with no
    stored q: its row base, `load_q_row_base`'s, -1) reads row 0's words."""
    q_ids, q_probs, q_meta = q
    q_row_base, slot_in_req, num_draft_tokens = span
    tid, num_q_candidates, q_entries_per_thread = ctx
    q_base = uniform(q_row_base)
    has_q = (slot_in_req < num_draft_tokens) & (q_base >= 0)
    q_row = has_q.select(q_base + slot_in_req, Int32(0))
    at = _thread_share_location(q_row, tid * q_entries_per_thread, num_q_candidates)
    if const_expr(probs_park is not None):
        _copy_thread_share_words(
            q_probs, at, probs_park, tid, q_entries_per_thread, num_q_candidates
        )
    ids = _load_thread_share_words(q_ids, at, q_entries_per_thread, num_q_candidates)
    probs = None
    if const_expr(probs_park is None):
        probs = _load_thread_share_words(
            q_probs, at, q_entries_per_thread, num_q_candidates
        )
    # the row's count read with its words, not ahead of them: only the
    # logits wait on it
    return QCandidateLoads(has_q, q_row, at, ids, probs, ld_i32(q_meta, 2 * q_row))


@traced
def gather_q_candidate_logits(
    loads: QCandidateLoads, token_logits, ctx, is_filtered: bool = False
):
    """The stored q's logits at its ids, once the words `issue_q_candidate_loads`
    issued land: its `QCandidates`. A slot without one counts 0 and reads no
    logit. ``is_filtered`` (a filtered renorm's, its window counts in flight
    under the gather): over vocab shards, each id's address computed and its
    load issued before the next id's, so no two addresses are held at once."""
    tid, num_q_candidates, q_entries_per_thread, vocab_size, geometry, fmt = ctx
    stored = fx.min(fx.max(uniform(loads.count_word), 0), num_q_candidates)
    q_count = loads.has_q.select(stored, Int32(0))
    first = tid * q_entries_per_thread
    logits = []
    for e in range_constexpr(q_entries_per_thread):
        at_id = fx.min(fx.max(loads.ids[e], 0), vocab_size - 1)
        logits.append(
            _logit_where(token_logits, at_id, first + e < q_count, geometry, fmt)
        )
        if const_expr(is_filtered and geometry.num_vocab_shards > 1):
            rocdl.sched_barrier(0)
    return QCandidates(loads.has_q, loads.q_row, loads.at, q_count, logits)


def issued_q_candidate_words(loads: QCandidateLoads):
    """This thread's stored ids and probabilities as
    `issue_q_candidate_loads` issued them: ``(ids, probabilities)``."""
    return loads.ids, [w.bitcast(Float32) for w in loads.prob_words]


def park_q_candidate_ids(sm, tid, ids):
    """This thread's stored ids (as `issue_q_candidate_loads` issued them)
    into ``sm``'s park, entry ``e`` of every thread one run of lanes, so no
    VGPR holds them across the floor; their probabilities copied there
    already (`issue_q_candidate_loads`' ``probs_park``)."""
    for e in range_constexpr(len(ids)):
        fx.ptr_store(ids[e], sm.q_ids_park.ptr + e * THREADS + tid)


def parked_q_candidate_words(sm, tid, q_entries_per_thread: int):
    """This thread's ids and probabilities `park_q_candidate_ids` and
    `issue_q_candidate_loads`' copy left: ``(ids, probs)``."""
    ids = []
    probs = []
    for e in range_constexpr(q_entries_per_thread):
        at = e * THREADS + tid
        ids.append(fx.ptr_load(sm.q_ids_park.ptr + at))
        probs.append(fx.ptr_load(sm.q_probs_park.ptr + at))
    return ids, probs


def recorded_q_row(loaded: QCandidates):
    """A slot's q row as its pending record holds it
    (`layout.PendingRecord.Q_ROW`): -1 where it has none."""
    return loaded.has_q.select(loaded.q_row, Int32(-1))


def recorded_q_candidates(
    q_row, q_count, logits, tid, num_q_candidates: int, q_entries_per_thread: int
):
    """`QCandidates` of a pending slot's record (`layout.PendingRecord`):
    its q row (`recorded_q_row`), its count and this thread's logits."""
    return _q_candidates(
        q_row >= 0, q_row, q_count, logits, tid, num_q_candidates, q_entries_per_thread
    )


def load_q_candidate_words(
    q_ids, q_probs, loaded: QCandidates, q_entries_per_thread, num_q_candidates
):
    """This thread's stored ids and probabilities, where ``loaded`` (a
    pending slot's record, `recorded_q_candidates`) says they lie: ``(ids,
    probs)``."""
    ids = _load_thread_share_words(
        q_ids, loaded.at, q_entries_per_thread, num_q_candidates
    )
    words = _load_thread_share_words(
        q_probs, loaded.at, q_entries_per_thread, num_q_candidates
    )
    return ids, [w.bitcast(Float32) for w in words]


@traced
def p_at_q_candidates(
    sm, q, loaded: QCandidates, x, slot_stats, ctx, access: HandOffAccess
):
    """A draft slot's stored q (``q``: its ids and probabilities
    (`issued_q_candidate_words`, a pending slot's `load_q_candidate_words`)
    and p_at; ``loaded`` its `QCandidates`;
    ``slot_stats`` its max, scale, 1 / Z_f, floor key and slot): p_f at each
    stored id into ``p_at``, stored as ``access`` says (the slot's other
    outputs' `_finish` access); -> ``(q(x), p_f over the stored ids, this
    lane's tiles' stored shares, a group each)``."""
    ids, probs, p_at = q
    q_count, logits = loaded.q_count, loaded.logits
    m, scale, inv_z_f, floor_key, slot = slot_stats
    tid, lane, wave, num_q_candidates, q_entries_per_thread, _, geometry, fmt = ctx
    num_tiles = geometry.num_tiles
    first = tid * q_entries_per_thread
    p_f = []
    tiles = []
    qx = Float32(0.0)
    for e in range_constexpr(q_entries_per_thread):
        in_count = first + e < q_count
        logit = logits[e]
        kept = in_count & (inv_z_f > 0.0) & (max_key(logit, fmt) >= floor_key)
        p_f.append(kept.select(hw_exp2((logit - m) * scale), Float32(0.0)))
        tiles.append(tile_of_id(ids[e], geometry))
        if const_expr(q_ragged(num_q_candidates)):
            # The slot's own row: a share's entries past it are dropped.
            p_row = bound(
                p_at + Int64(slot) * (num_q_candidates * 4), num_q_candidates * 4
            )
            store_pending(access, p_f[e] * inv_z_f, p_row, first + e)
        else:
            store_pending(
                access, p_f[e] * inv_z_f, p_at, slot * num_q_candidates + first + e
            )
        is_x = in_count & (ids[e] == x)
        qx = qx + is_x.select(q_or_zero_if_invalid(probs[e]), Float32(0.0))
    wave_size = wave_of(None)
    groups = tile_groups(num_tiles, wave_size)
    lanes = tile_reduce_lanes(num_tiles, wave_size)
    leaves = functools.partial(_q_candidate_survivor_shares, tiles, p_f, num_tiles)
    narrowest_first = tuple(reversed(wave_offsets()))
    parts, at_tile = lane_reduce_scatters(leaves, lanes, narrowest_first, lane)
    if lane < lanes:
        for g in range_constexpr(groups):
            fx.ptr_store(parts[g], at_group(sm.share.ptr, g) + wave * lanes + at_tile)
    f_sum = p_f[0]
    for e in range_constexpr(1, q_entries_per_thread):
        f_sum = f_sum + p_f[e]
    wave_f_sum = wave_sum(f_sum)
    wave_qx = wave_sum(qx)
    if lane == 0:
        fx.ptr_store(wave_f_sum, sm.p_f_total.ptr + wave)
        fx.ptr_store(wave_qx, sm.qx_total.ptr + wave)
    gpu.barrier()
    c = fx.min(lane, lanes - 1)
    f_total = Float32(0.0)
    qx_total = Float32(0.0)
    shares = [Float32(0.0) for _ in range(groups)]
    for w in range_constexpr(cta_waves(wave_size)):
        f_total = f_total + fx.ptr_load(sm.p_f_total.ptr + w)
        qx_total = qx_total + fx.ptr_load(sm.qx_total.ptr + w)
        for g in range_constexpr(groups):
            shares[g] = shares[g] + fx.ptr_load(
                at_group(sm.share.ptr, g) + w * lanes + c
            )
    return qx_total, f_total * inv_z_f, shares
