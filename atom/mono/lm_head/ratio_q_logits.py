# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A ratio launch's stored q's logits handed over its ranks (``ratio``'s
hand-over, read in stage C). A draft token's stored q ids lie over every
rank's vocab shard and its renorm reads each one's logit
(`q_candidates.gather_q_candidate_logits`); read off the rank holding the
id, that is a system-scope read an id, most of them a peer's, issued once
the token's statistics are in. Instead each rank's hand-over host of the
token (``ratio_plan.CtaPlan``: a CTA B does not run on, a token a group of
its threads, ``hand_over_threads``) reads the ids of its own shard off its
own LG once its tasks' LG_READY are in, pushes their logits into every
rank's Q_CANDIDATE_LOGITS row of the token and then its
Q_CANDIDATE_LOGITS_READY into every rank's (``hand_q_candidate_logits``).

The row is laid shard by shard, a shard's entries in entry order
(``place_q_candidates``): every rank lays it alike off the same stored ids
and pushes its own shard's run, one contiguous store a rank. The renorm
lays the places alike (``lay_q_candidate_places``) and reads an entry's
logit off this rank's own row at its place
(``ratio_hand_offs.SlotTokenLogits``' ``q_logits``), past every rank's
Q_CANDIDATE_LOGITS_READY (``await_q_candidate_logits``). A logit is the one
the read off its rank gives (its 16-bit word's half widened to f32), so the
renorm's bits do not change.
"""

from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64

from atom.model_ops.spec_sampling.verify.layout import (
    THREADS,
    cta_waves,
    q_entries_per_thread_for,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitShards,
    logit_bits_to_f32,
    shard_resource,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    compiler_fence_after_wait,
)
from atom.model_ops.spec_sampling.verify.renorm.q_candidates import (
    q_candidate_read_id,
)
from atom.mono.device.halves import hi_u, lo_u
from atom.mono.device.hand_off import (
    ACROSS_RANKS,
    WITHIN_LAUNCH,
    load_hand_off,
    store_hand_off,
)
from atom.mono.device.ops import (
    block_excl_scans,
    rsrc,
    traced,
    uniform,
    uniform_below,
    wave_of,
)
from atom.mono.lm_head.ratio_hand_offs import (
    await_flags,
    flag,
    plain_copy,
    publish_to_ranks,
)
from atom.mono.lm_head.ratio_plan import LOGIT_FORMAT, WORD_BYTES, geometry

#: A shard's entries of a row fit 16 bits (``COUNT_BITS``): a thread's
#: counts two a word.
COUNTS_PER_WORD = 2
COUNT_BITS = 32 // COUNTS_PER_WORD
#: A thread's entries of a shard fit 8 bits: its counts of every shard (at
#: most 8) one Int64, a shard's count read and added by a shift, with no
#: lane mask a shard.
THREAD_COUNT_BITS = 8


def _count_words(tp_size: int) -> int:
    """Words a thread's entries a shard pack into (``COUNTS_PER_WORD``)."""
    return -(-tp_size // COUNTS_PER_WORD)


def _scan_words(tp_size: int, wave_size: int) -> int:
    """The place scan's LDS words (`ops.block_excl_scans`): a thread's count
    words a wave."""
    return _count_words(tp_size) * cta_waves(wave_size)


def q_places_smem(num_q_candidates: int, tp_size: int, wave_size: int):
    """A slot CTA's LDS for its stored q's places, beside its renorm's: each
    entry's place in the token's row (an entry a thread's share, as
    `issue_q_candidate_loads` lays them) and the scan's words."""
    entries = THREADS * q_entries_per_thread_for(num_q_candidates)

    @fx.struct
    class QPlacesSmem:
        places: fx.Array[Int32, entries, 16]
        scan: fx.Array[Int32, _scan_words(tp_size, wave_size), 16]

    return QPlacesSmem


def q_hand_smem(num_q_candidates: int, tp_size: int, wave_size: int, groups: int):
    """A hand-over host's LDS (``hand_q_candidate_logits``), a part a group
    of ``groups`` (``hand_over_threads``): this rank's run of the group's
    token's stored q's logits staged in place order and the place scan's
    words."""
    entries = THREADS * q_entries_per_thread_for(num_q_candidates)

    @fx.struct
    class QHandSmem:
        staged: fx.Array[Int32, groups * entries, 16]
        scan: fx.Array[Int32, groups * _scan_words(tp_size, wave_size), 16]

    return QHandSmem


def _group_part(array, group, groups: int, words: int):
    """Group ``group``'s part of ``words`` words of an LDS ``array`` of
    ``groups`` such parts: the array where one."""
    if const_expr(groups == 1):
        return array.ptr
    return array.ptr + group * words


def q_candidate_logits_row(buffers, base, slot, num_q_candidates: int):
    """Token ``slot``'s row of the launch's Q_CANDIDATE_LOGITS copy in the
    peer buffer at ``base`` (a rank's)."""
    row_bytes = num_q_candidates * WORD_BYTES
    return plain_copy(buffers, "q_candidate_logits", base) + Int64(slot) * row_bytes


class PlacedEntries(NamedTuple):
    """This thread's stored entries as the token's row lays them
    (``place_q_candidates``), a list an entry."""

    #: The id its logit is read at (`q_candidates.q_candidate_read_id`).
    read_ids: list
    #: Its shard; the ranks' count past the row's entries.
    shards: list
    #: Its place in the row.
    places: list
    #: This rank's shard's run (its first place, its entries), uniform.
    own_run: tuple


def _field(packed, index, bits: int):
    """Field ``index`` (a lane's own or uniform) of ``bits`` bits of the
    Int64 ``packed``."""
    return Int32((packed >> Int64(index * bits)) & ((1 << bits) - 1))


def _verify_threads():
    """This thread, its lane and its wave of the verify stages'
    `layout.THREADS` threads."""
    wave_size = wave_of(None)
    tid = fx.thread_idx.x
    return tid, tid % wave_size, uniform_below(tid // wave_size, cta_waves(wave_size))


def hand_over_threads(groups: int):
    """This thread's hand-over group, a token's (``groups`` of the verify
    stages' `layout.THREADS` threads, in thread order), and its (thread,
    lane, wave) among the group's: one group the verify threads
    (``_verify_threads``)."""
    if const_expr(groups == 1):
        return 0, _verify_threads()
    wave_size = wave_of(None)
    waves = cta_waves(wave_size)
    tid = fx.thread_idx.x
    wave = uniform_below(tid // wave_size, groups * waves)
    return wave // waves, (tid % THREADS, tid % wave_size, wave % waves)


@traced
def place_q_candidates(scan, ids, q_count, shards: LogitShards, rank, threads):
    """Each of this thread's stored entries' place in the token's row: its
    shard's run's first place, the entries of its shard before it -- in
    earlier threads (a scan over its group's `layout.THREADS` threads, each
    wave of the group's ``cta_waves``, in the group's LDS words ``scan``,
    every shard at once, a thread's counts two a word), then in this thread
    (its counts so far, ``THREAD_COUNT_BITS``). ``ids`` this thread's stored
    ids, ``q_count`` the row's entries, ``rank`` this rank (its shard's run
    kept, the others' dropped as the scan's totals pass), ``threads`` this
    thread, its lane and its wave among its group's. -> `PlacedEntries`."""
    tid, lane, wave = threads
    tp_size = shards.num_vocab_shards
    assert tp_size * THREAD_COUNT_BITS <= 64 and len(ids) < 1 << THREAD_COUNT_BITS
    first = tid * len(ids)
    read_ids = []
    read_shards = []
    shard_of = []
    within = []
    seen = Int64(0)
    for e in range_constexpr(len(ids)):
        read_id = q_candidate_read_id(ids[e], shards.vocab_size)
        shard = read_id // shards.vocab_shard_size
        is_entry = first + e < q_count
        read_ids.append(read_id)
        read_shards.append(shard)
        shard_of.append(is_entry.select(shard, Int32(tp_size)))
        within.append(_field(seen, shard, THREAD_COUNT_BITS))
        one = Int64(is_entry.select(Int32(1), Int32(0)))
        seen = seen + (one << Int64(shard * THREAD_COUNT_BITS))
    words = []
    for w in range_constexpr(_count_words(tp_size)):
        word = _field(seen, COUNTS_PER_WORD * w, THREAD_COUNT_BITS)
        if const_expr(COUNTS_PER_WORD * w + 1 < tp_size):
            odd = _field(seen, COUNTS_PER_WORD * w + 1, THREAD_COUNT_BITS)
            word = word | (odd << COUNT_BITS)
        words.append(word)
    scans = block_excl_scans(words, lane, wave, scan, cta_waves(wave_of(None)))
    # a shard's first place of this thread's entries, a field a shard: the
    # shards before it in the row, then the earlier threads' entries of it
    before = []
    own_first = Int32(0)
    own_count = Int32(0)
    start = Int32(0)
    for w in range_constexpr(len(scans)):
        earlier, total = scans[w]
        total = uniform(total)
        starts = Int32(0)
        for h in range_constexpr(COUNTS_PER_WORD):
            if const_expr(COUNTS_PER_WORD * w + h < tp_size):
                count = (total >> (COUNT_BITS * h)) & ((1 << COUNT_BITS) - 1)
                starts = starts | (start << (COUNT_BITS * h))
                own_first = (rank == COUNTS_PER_WORD * w + h).select(start, own_first)
                own_count = (rank == COUNTS_PER_WORD * w + h).select(count, own_count)
                start = start + count
        before.append(earlier + starts)
    # every shard's field in an Int64 of a word pair
    shards_per_pair = 2 * COUNTS_PER_WORD
    pairs = []
    for p in range_constexpr(-(-len(before) // 2)):
        pair = Int64(before[2 * p])
        if const_expr(2 * p + 1 < len(before)):
            pair = pair | (Int64(before[2 * p + 1]) << 32)
        pairs.append(pair)
    places = []
    for e in range_constexpr(len(ids)):
        shard = read_shards[e]
        pair = pairs[0]
        for p in range_constexpr(1, len(pairs)):
            pair = (shard >= p * shards_per_pair).select(pairs[p], pair)
        places.append(_field(pair, shard % shards_per_pair, COUNT_BITS) + within[e])
    return PlacedEntries(read_ids, shard_of, places, (own_first, own_count))


@traced
def lay_q_candidate_places(sm, ids, q_count, shards: LogitShards, rank):
    """The renorm's places of its stored q's logits (``place_q_candidates``)
    into ``sm.places`` (``q_places_smem``), an entry where this thread's
    share lays it: the row its hand-over CTA lays alike off the same ids."""
    placed = place_q_candidates(
        sm.scan.ptr, ids, q_count, shards, rank, _verify_threads()
    )
    first = fx.thread_idx.x * len(ids)
    for e in range_constexpr(len(ids)):
        fx.ptr_store(placed.places[e], sm.places.ptr + (first + e))


def _await_rank_logits(ctx, sym, lane, wave):
    """Every task's LG_READY on this rank, a lane a task over the CTA's
    waves; the logits' loads kept past them, which the CTA's next barrier
    holds every wave's past them all."""
    tasks = ctx["key"].tasks
    assert tasks <= THREADS, tasks
    task = wave * wave_of(None) + lane
    a = flag(ctx["buffers"], "lg_ready", sym)
    await_flags(ctx["mailbox"], a, fx.min(task, Int32(tasks - 1)), task < tasks)
    compiler_fence_after_wait()


@traced
def hand_q_candidate_logits(ctx, sym, slot, q, token_logits, put, groups: int):
    """This rank's run of token ``slot``'s stored q's logits pushed into
    every rank's row of them, then its Q_CANDIDATE_LOGITS_READY into every
    rank's (module doc), on the token's group of the host's ``groups``
    (``hand_over_threads``), every group through the same barriers.
    ``sym`` this rank's peer buffer (the stage's read of it). ``q``: the
    host's LDS for them (``q_hand_smem``), this thread's stored ids and the
    row's entries (`q_candidates.q_candidate_count`; nonzero where one
    group, else 0 where the group hands nothing over: it lays, loads,
    stores and announces nothing); ``token_logits`` the token's
    ``PeerTokenLogits`` (its LG row, every rank's base the pushes take);
    ``put`` the launch's mailbox's (bound outside a traced branch)."""
    key, buffers = ctx["key"], ctx["buffers"]
    sm, ids, q_count = q
    shards = geometry(key.vocab_shard_size, key.tp_size)
    num_q_candidates = key.ratio.num_q_candidates
    entries = THREADS * q_entries_per_thread_for(num_q_candidates)
    group, (tid, lane, wave) = hand_over_threads(groups)
    _await_rank_logits(ctx, sym, lane, wave)
    rank = ctx["rank"]
    placed = place_q_candidates(
        _group_part(sm.scan, group, groups, _scan_words(key.tp_size, wave_of(None))),
        ids,
        q_count,
        shards,
        rank,
        hand_over_threads(groups)[1],
    )
    own_first, own_count = placed.own_run
    assert LOGIT_FORMAT.bytes == 2, "two logits per word"
    lg = shard_resource(sym + token_logits.row, shards.vocab_shard_size, LOGIT_FORMAT)
    # every own entry's word issued before any is used: an id off the shard
    # reads its first
    local_ids = []
    words = []
    for e in range_constexpr(len(ids)):
        local_id = placed.read_ids[e] - rank * shards.vocab_shard_size
        local_id = (placed.shards[e] == rank).select(local_id, Int32(0))
        local_ids.append(local_id)
        words.append(Int32(load_hand_off(WITHIN_LAUNCH, lg, local_id >> 1, 1)))
    for e in range_constexpr(len(ids)):
        half = ((local_ids[e] & 1) == 0).select(lo_u(words[e]), hi_u(words[e]))
        logit = logit_bits_to_f32(half, LOGIT_FORMAT).bitcast(Int32)
        if placed.shards[e] == rank:
            fx.ptr_store(
                logit,
                _group_part(sm.staged, group, groups, entries)
                + (placed.places[e] - own_first),
            )
    gpu.barrier()
    # a rank's row made where its store takes it: the pushes hold the
    # ranks' bases alone, the reader's
    bases = token_logits.bases
    for j in range_constexpr(q_entries_per_thread_for(num_q_candidates)):
        at = j * THREADS + tid
        if at < own_count:
            word = fx.ptr_load(_group_part(sm.staged, group, groups, entries) + at)
            for r in range_constexpr(len(bases)):
                row = rsrc(
                    q_candidate_logits_row(buffers, bases[r], slot, num_q_candidates),
                    num_q_candidates * WORD_BYTES,
                )
                store_hand_off(ACROSS_RANKS, word, row, own_first + at)
    # one group: its token has a stored q (the caller's branch); else a
    # group's first thread announces its token where it has one
    leader = None if const_expr(groups == 1) else (tid == 0) & (q_count > 0)
    publish_to_ranks(
        put,
        buffers,
        bases,
        "q_candidate_logits_ready",
        rank * key.max_num_tokens + slot,
        leader,
    )


def await_q_candidate_logits(ctx, sym, slot, lane):
    """Every rank's Q_CANDIDATE_LOGITS_READY of token ``slot`` in this
    rank's copy, a lane a rank, in the wave that calls it."""
    key = ctx["key"]
    index = fx.min(lane, Int32(key.tp_size - 1)) * key.max_num_tokens + slot
    a = flag(ctx["buffers"], "q_candidate_logits_ready", sym)
    await_flags(ctx["mailbox"], a, index, lane < key.tp_size)
