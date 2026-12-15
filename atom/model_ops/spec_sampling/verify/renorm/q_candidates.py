# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A draft slot's stored q in the renorm (`top_k_top_p_renorm_from_tile_stats`,
module doc, item 4): its ids, their probabilities and their logits read
before the slot's statistics are used (`load_q_candidates`, nothing of it
waits on them or the floor, nothing past the floor reads the store), then p_f
at every stored id, q(x), p_f summed over the stored ids and each tile's
share of its survivors' mass held by them (`p_at_q_candidates`)."""

import functools
from typing import NamedTuple

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.sparse_q_store import (
    q_or_zero_if_invalid,
    q_words,
)
from atom.model_ops.spec_sampling.verify.layout import (
    THREADS,
    WAVES,
    LogitFormat,
    at_group,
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
from atom.mono.device.ops import (
    hw_exp2,
    lane_reduce_scatters,
    ld_i32,
    rsrc,
    traced,
    uniform,
    wave_sum,
)
from atom.mono.device.pointers import g_ld


def _logit_where(token_logits, token_id, in_count, geometry, fmt: LogitFormat):
    """``token_id``'s logit of ``fmt`` as f32 where ``in_count``,
    ``token_logits`` its token's ``(first logit's address, vocab shard
    stride)``; elsewhere 0. One shard: through the token's resource, an off
    lane's index past it (no access). More: at the lane's own address
    (`logits.logit_offset`), as a token's shards may lie further apart than
    a resource reaches; an off lane reads the token's first logit."""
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


def _q_candidate_survivor_share(tiles, f, group, num_tiles: int, c):
    """Tile c of group ``group``'s share of a thread's stored entries' p_f
    (0 past the slot's ``num_tiles``), traced where the halving takes it
    (`_q_candidate_survivor_shares`)."""
    v = Float32(0.0)
    tile = group_tile(c, group)
    if tile < num_tiles:
        for t, p in zip(tiles, f):
            v = v + (t == tile).select(p, Float32(0.0))
    return v


def _q_candidate_survivor_shares(tiles, f, num_tiles: int, c):
    """Tile c of each group's `_q_candidate_survivor_share`, a group each: a
    `lane_reduce_scatters` leaf, so a halving takes every group's compares
    for tile c where they are made."""
    return tuple(
        _q_candidate_survivor_share(tiles, f, g, num_tiles, c)
        for g in range(tile_groups(num_tiles))
    )


class QCandidates(NamedTuple):
    """A slot's stored q as far as its logits (`load_q_candidates`), none of
    its floor needed."""

    #: Whether the slot has one: a draft slot of a request with a stored q.
    has: object
    #: Its row in the store (0 where none).
    row: object
    #: Where this thread's words lie (`_thread_share_location`).
    at: object
    #: Its entries (0 where none).
    count: object
    #: Each of this thread's ids' logit.
    logits: list


def _q_candidates(
    has, q_row, count, logits, tid, num_q_candidates: int, q_entries_per_thread: int
):
    """`QCandidates` of a slot's q row ``q_row`` (any where it has none)."""
    row = has.select(q_row, Int32(0))
    return QCandidates(
        has,
        row,
        _thread_share_location(row, tid * q_entries_per_thread, num_q_candidates),
        count,
        logits,
    )


@traced
def load_q_candidates(q, span, token_logits, ctx):
    """A slot's stored q, read before its statistics are used: ``(its
    QCandidates, (this thread's ids, their probabilities))``, the
    probabilities loaded with the ids, so nothing past the floor reads the
    store again. A slot without one (a bonus slot, or a request with no
    stored q: ``q_row_base`` -1) counts 0, reads row 0's words and no
    logit."""
    q_ids, q_probs, q_meta, q_row_base = q
    req_idx, slot_in_req, num_draft_tokens = span
    tid, num_q_candidates, q_entries_per_thread, vocab_size, geometry, fmt = ctx
    q_base = uniform(ld_i32(q_row_base, req_idx))
    has = (slot_in_req < num_draft_tokens) & (q_base >= 0)
    q_row = has.select(q_base + slot_in_req, Int32(0))
    stored = fx.min(fx.max(uniform(ld_i32(q_meta, 2 * q_row)), 0), num_q_candidates)
    count = has.select(stored, Int32(0))
    first = tid * q_entries_per_thread
    at = _thread_share_location(q_row, first, num_q_candidates)
    ids = _load_thread_share_words(q_ids, at, q_entries_per_thread, num_q_candidates)
    probs = _load_thread_share_words(
        q_probs, at, q_entries_per_thread, num_q_candidates
    )
    logits = []
    for e in range_constexpr(q_entries_per_thread):
        at_id = fx.min(fx.max(ids[e], 0), vocab_size - 1)
        logits.append(
            _logit_where(token_logits, at_id, first + e < count, geometry, fmt)
        )
    loaded = QCandidates(has, q_row, at, count, logits)
    return loaded, (ids, [w.bitcast(Float32) for w in probs])


def park_q_candidate_words(sm, tid, q_words):
    """This thread's stored ids and probabilities (``q_words``, as
    `load_q_candidates` returns them) into ``sm``'s park, entry ``e`` of
    every thread one run of lanes, so no VGPR holds them across the floor."""
    ids, probs = q_words
    for e in range_constexpr(len(ids)):
        at = e * THREADS + tid
        fx.ptr_store(ids[e], sm.q_ids_park.ptr + at)
        fx.ptr_store(probs[e], sm.q_probs_park.ptr + at)


def parked_q_candidate_words(sm, tid, q_entries_per_thread: int):
    """This thread's ids and probabilities `park_q_candidate_words` left:
    ``(ids, probs)``."""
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
    return loaded.has.select(loaded.row, Int32(-1))


def recorded_q_candidates(
    q_row, count, logits, tid, num_q_candidates: int, q_entries_per_thread: int
):
    """`QCandidates` of a pending slot's record (`layout.PendingRecord`):
    its q row (`recorded_q_row`), its count and this thread's logits."""
    return _q_candidates(
        q_row >= 0, q_row, count, logits, tid, num_q_candidates, q_entries_per_thread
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
def p_at_q_candidates(sm, q, loaded: QCandidates, x, slot_stats, ctx):
    """A draft slot's stored q (``q``: its ids and probabilities
    (`load_q_candidates`, a pending slot's `load_q_candidate_words`) and
    p_at; ``loaded`` its `QCandidates`;
    ``slot_stats`` its max, scale, 1 / Z_f, floor key and slot): p_f at each
    stored id into ``p_at``; -> ``(q(x), p_f over the stored ids, this
    lane's tiles' stored shares, a group each)``."""
    ids, probs, p_at = q
    count, logits = loaded.count, loaded.logits
    m, scale, inv_z_f, floor_key, slot = slot_stats
    tid, lane, wave, num_q_candidates, q_entries_per_thread, _, geometry, fmt = ctx
    num_tiles = geometry.tiles
    first = tid * q_entries_per_thread
    f = []
    tiles = []
    qx = Float32(0.0)
    for e in range_constexpr(q_entries_per_thread):
        in_count = first + e < count
        logit = logits[e]
        kept = in_count & (inv_z_f > 0.0) & (max_key(logit, fmt) >= floor_key)
        f.append(kept.select(hw_exp2((logit - m) * scale), Float32(0.0)))
        tiles.append(tile_of_id(ids[e], geometry))
        if const_expr(q_ragged(num_q_candidates)):
            # The slot's own row: a share's entries past it are dropped.
            p_row = rsrc(
                p_at + Int64(slot) * (num_q_candidates * 4), num_q_candidates * 4
            )
            bo.buffer_store(f[e] * inv_z_f, p_row, first + e)
        else:
            bo.buffer_store(
                f[e] * inv_z_f, rsrc(p_at), slot * num_q_candidates + first + e
            )
        is_x = in_count & (ids[e] == x)
        qx = qx + is_x.select(q_or_zero_if_invalid(probs[e]), Float32(0.0))
    groups = tile_groups(num_tiles)
    lanes = tile_reduce_lanes(num_tiles)
    leaves = functools.partial(_q_candidate_survivor_shares, tiles, f, num_tiles)
    parts, at_tile = lane_reduce_scatters(leaves, lanes, (1, 2, 4, 8, 16, 32), lane)
    if lane < lanes:
        for g in range_constexpr(groups):
            fx.ptr_store(parts[g], at_group(sm.share.ptr, g) + wave * lanes + at_tile)
    f_sum = f[0]
    for e in range_constexpr(1, q_entries_per_thread):
        f_sum = f_sum + f[e]
    wave_f_sum = wave_sum(f_sum)
    wave_qx = wave_sum(qx)
    if lane == 0:
        fx.ptr_store(wave_f_sum, sm.f_tot.ptr + wave)
        fx.ptr_store(wave_qx, sm.q_tot.ptr + wave)
    gpu.barrier()
    c = fx.min(lane, lanes - 1)
    f_total = Float32(0.0)
    qx_total = Float32(0.0)
    shares = [Float32(0.0) for _ in range(groups)]
    for w in range_constexpr(WAVES):
        f_total = f_total + fx.ptr_load(sm.f_tot.ptr + w)
        qx_total = qx_total + fx.ptr_load(sm.q_tot.ptr + w)
        for g in range_constexpr(groups):
            shares[g] = shares[g] + fx.ptr_load(
                at_group(sm.share.ptr, g) + w * lanes + c
            )
    return qx_total, f_total * inv_z_f, shares
