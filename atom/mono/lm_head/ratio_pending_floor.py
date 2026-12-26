# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A ratio build's pending token (``ratio``'s stage C'): a filtered token
whose floor lies below the window its tile statistics counted
(`renorm_slot`'s pending), finished by its slot's CTA on every rank, its
floor counted over the ranks' vocab shards in two hand-offs
(`floor_bin_counts`' two counts):

1. coarse: each rank bins its own tiles' ids (`coarse_bins`, at most
   `MAX_RUN_TILES` tiles to a zeroing of its bins) and pushes its bins to
   every rank (COARSE_BINS, announced by COARSE_READY); every rank sums
   them, integers, and finds the floor bin (`find_floor_bin`);
2. fine: each rank counts its own tiles' ids of the floor bin by key
   (`fine_bins`), then pushes every tile's counts, with its survivors' mass
   above the bin, to every rank (COUNTS and SURVIVOR_MASS, announced by
   FINE_READY): over the token's window counts, which every rank read
   before its COARSE_READY.

Every rank then finishes the token (`finish_pending_slot`) from its record,
its floor bin and every rank's fine counts. Every rank renorms every token
alike, so every rank finds the same tokens pending.

A rank's stores come past every read of its count: gfx9 counts loads and
stores in one in-order vmcnt, so a read issued past a store to a peer waits
for that store's round trip. The fine count's first reads go out ahead of
the coarse push, the rest a group ahead of their counts, and its pushes
after its last; every rank's base is one lane table
(``ranks.scalar_peer_bases``), resolved before narrowing exec for a store or flag.
"""

import functools
from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.verify.floor_bin_counts import (
    BINS,
    KEYS_PER_BIN,
    MAX_RUN_TILES,
    FloorBinOut,
    coarse_bins,
    coarse_totals,
    find_floor_bin,
    fine_bins,
    fine_count_pair,
    fine_survivor_mass,
    store_floor_bin,
    tile_below_bin,
    zero_fine_hist,
    zero_hist,
)
from atom.model_ops.spec_sampling.verify.layout import (
    TILE,
    WINDOW,
    PendingRecord,
    cta_waves,
    mass_frac_bits,
    pending_record_words,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitsArgs,
    TileRead,
    max_key,
    shard_resource,
    slot_span_and_logits_base,
    tile_words,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    compiler_fence_after_wait,
    load_pending_f32,
    load_pending_i32,
)
from atom.model_ops.spec_sampling.verify.renorm.pending_floor_helper_ctas import (
    COARSE_TILES_PER_READ_GROUP,
    FINE_TILES_PER_READ_GROUP,
    helper_lds,
)
from atom.model_ops.spec_sampling.verify.renorm.top_k_top_p_renorm_from_tile_stats import (
    finish_pending_slot,
)
from atom.mono.device.hand_off import (
    ACROSS_RANKS,
    WITHIN_LAUNCH,
    load_hand_off,
    store_hand_off,
    store_hand_off_at,
)
from atom.mono.device.kernargs import read_stage_args
from atom.mono.device.ops import (
    i64_of,
    i64_words,
    keep_issued,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_below,
    uniform_f32,
    vector_memory_landed,
    wave_of,
)
from atom.mono.device.ranks import scalar_peer_bases
from atom.mono.lm_head.ratio_hand_offs import (
    HEAD_LAUNCH,
    await_flags,
    flag,
    plain_copy,
    plain_offset,
    publish_to_ranks,
)
from atom.mono.lm_head.ratio_plan import COARSE_BIN_WORDS, LOGIT_FORMAT, geometry

#: A pending token's arguments, read at its count's start: its token's span
#: (its logits), the buffers, and its record, max and floor bin (this
#: rank's own work, ``ratio_plan.SCRATCH_REGIONS``).
PENDING_COUNT_ARGS = (
    "cu_num_draft_tokens",
    "sym",
    "peers",
    "pending_record",
    "row_max_out",
    "floor_bin_ptr",
    "n_above_ptr",
    "mass_above_ptr",
)
#: The record's words the counts read (`layout.PendingRecord`).
_COUNT_RECORD = (
    PendingRecord.Z,
    PendingRecord.SCALE,
    PendingRecord.TOP_K,
    PendingRecord.TOP_P,
)


class _Token(NamedTuple):
    """What the counts read of the pending token: the key at its max, its
    max, its exp2 scale and its mass's fraction bits
    (`layout.mass_frac_bits`)."""

    top: object
    m: object
    scale: object
    frac_bits: int


@traced
def finish_pending(ctx, kernel, slot, pending):
    """Stage C' of token ``slot`` where ``pending`` (`renorm_slot`'s), on
    its slot's CTA past its renorm (module doc); ``kernel`` the verify
    stages' context (``ratio``'s)."""
    if uniform(pending) != 0:
        _count_and_finish(ctx, kernel, slot)


@traced
def _count_and_finish(ctx, kernel, slot):
    """The pending token's two counts over the ranks, then its finish; a
    timeline's stamps past each count made, pushed, its pushes landed and
    every rank's in, the floor bin found, the fine count's first and last
    reads landed, and the finish."""
    key, buffers = ctx["key"], ctx["buffers"]
    shards = geometry(key.vocab_shard_size, key.tp_size)
    tps = shards.tiles_per_vocab_shard
    tid = fx.thread_idx.x
    wave_size = wave_of(None)
    wave = uniform_below(tid // wave_size, cta_waves(wave_size))
    lds = helper_lds(ctx["stages"].slot.helper)
    put = ctx["mailbox"].put
    # the record and max the renorm stored, landed for every thread
    vector_memory_landed()
    gpu.barrier()
    a = read_stage_args(kernel, PENDING_COUNT_ARGS)
    at = slot * pending_record_words(key.ratio.num_q_candidates)
    record = [
        load_pending_i32(WITHIN_LAUNCH, a["pending_record"], at + f)
        for f in _COUNT_RECORD
    ]
    row_max = load_pending_f32(WITHIN_LAUNCH, a["row_max_out"], slot)
    lg = LogitsArgs(plain_copy(buffers, "lg", a["sym"]), key.vocab_shard_size)
    _, base = slot_span_and_logits_base(
        slot, a["cu_num_draft_tokens"], lg, key.ratio.slots_per_req, LOGIT_FORMAT
    )
    own_tile = functools.partial(
        _own_tile, base, ctx["first"], key.vocab_shard_size, tid
    )
    m = uniform_f32(row_max)
    z, scale, top_k, top_p = (uniform(w) for w in record)
    token = _Token(
        max_key(m, LOGIT_FORMAT),
        m,
        scale.bitcast(Float32),
        mass_frac_bits(shards.vocab_size),
    )
    totals = _coarse_counts(lds.coarse_counts, own_tile, token, tps, tid)
    ctx["stamp"]("coarse_counted")
    first_tile = slot * shards.num_tiles + ctx["rank"] * tps
    # the fine count's tile maxes and first reads issued ahead of the coarse
    # push, landing under its round trip: gfx9's one in-order vmcnt would
    # hold a load issued past a rank's store until the store's
    fine_reads = (
        load_pending_f32(
            ACROSS_RANKS,
            plain_copy(buffers, "tile_max", a["sym"]),
            first_tile + fx.min(tid % wave_size, Int32(tps - 1)),
        ),
        _fine_group_reads(own_tile, 0, tps),
    )
    keep_issued()
    bases = scalar_peer_bases(a["peers"], key.tp_size)
    source = ctx["rank"] * key.max_num_tokens + slot
    _push_coarse_bins(buffers, bases, totals, (source * BINS + tid) * COARSE_BIN_WORDS)
    publish_to_ranks(put, buffers, bases, "coarse_ready", source)
    ctx["stamp"]("coarse")
    _stamp_landed(ctx, "coarse_pushed")
    _await_ranks(ctx, a["sym"], "coarse_ready", slot)
    ctx["stamp"]("coarse_ready")
    floor_bin, n_at, m_at = find_floor_bin(
        token.top,
        top_k,
        top_p.bitcast(Float32),
        z.bitcast(Float32),
        _summed_coarse_bins(buffers, a["sym"], (key, slot, tid)),
        lds.red,
        (tid, tid % wave_size, wave),
        shards.vocab_size,
    )
    if tid == floor_bin:
        out = FloorBinOut(a["floor_bin_ptr"], a["n_above_ptr"], a["mass_above_ptr"])
        store_floor_bin(floor_bin, n_at, m_at, out, slot)
    ctx["stamp"]("floor")
    fine = _fine_counts(
        lds,
        own_tile,
        token,
        (floor_bin * KEYS_PER_BIN, *fine_reads),
        (tps, tid),
        functools.partial(_stamp_landed, ctx),
    )
    ctx["stamp"]("fine_counted")
    _push_fine_counts(buffers, bases, fine, first_tile, tid)
    publish_to_ranks(put, buffers, bases, "fine_ready", source)
    ctx["stamp"]("fine")
    _stamp_landed(ctx, "fine_pushed")
    _await_ranks(ctx, a["sym"], "fine_ready", slot)
    ctx["stamp"]("fine_ready")
    renorm_sm = ctx["stages"].slot.renorm.peek()
    finish_pending_slot(
        renorm_sm, slot, kernel, key.ratio.renorm_params(shards), HEAD_LAUNCH
    )
    ctx["stamp"]("pending")


def _stamp_landed(ctx, point: str):
    """A timeline build's stamp of ``point`` past this wave's vector memory
    landing, its wait the timeline build's alone; nothing in any other."""
    if const_expr(ctx["key"].timeline):
        vector_memory_landed()
        ctx["stamp"](point)


def _own_tile(base, first, vocab_shard_size, tid, tile_in_shard: int):
    """Tile ``tile_in_shard`` of this rank's shard of the token's logits
    (``base`` its row of this rank's LG, ``first`` the shard's first id),
    read by the CTA whole: -> (its `TileRead`, the thread's words)."""
    local = tile_in_shard * TILE
    read = TileRead(
        shard_resource(base, vocab_shard_size, LOGIT_FORMAT),
        local,
        vocab_shard_size,
        first + local,
        WITHIN_LAUNCH,
    )
    return read, tile_words(read, tid, LOGIT_FORMAT)[0]


def _tile_group(first: int, count: int, end: int) -> list:
    """Tiles ``first`` .. of a read group of ``count``, none from ``end``."""
    return list(range(first, min(first + count, end)))


@traced
def _coarse_counts(hist, own_tile, token: _Token, tiles_per_shard: int, tid):
    """This rank's tiles' ids binned (`coarse_bins`), at most
    `MAX_RUN_TILES` tiles to a zeroing of ``hist``, their reads issued
    `COARSE_TILES_PER_READ_GROUP` at a time: -> the thread's bin's (ids,
    mass) over them."""
    n, mass = Int32(0), Int64(0)
    for run in range_constexpr(0, tiles_per_shard, MAX_RUN_TILES):
        if const_expr(run > 0):
            # the last run's totals read before its bins are zeroed
            gpu.barrier()
        zero_hist(hist, tid)
        gpu.barrier()
        end = min(run + MAX_RUN_TILES, tiles_per_shard)
        for group in range_constexpr(run, end, COARSE_TILES_PER_READ_GROUP):
            reads = [
                own_tile(t)
                for t in _tile_group(group, COARSE_TILES_PER_READ_GROUP, end)
            ]
            keep_issued()
            for read, words in reads:
                coarse_bins(
                    hist,
                    read,
                    words,
                    token.top,
                    token.m,
                    token.scale,
                    tid,
                    LOGIT_FORMAT,
                    token.frac_bits,
                )
        gpu.barrier()
        run_n, run_mass = coarse_totals(hist, tid)
        n = n + run_n
        mass = mass + run_mass
    return n, mass


def _push_coarse_bins(buffers, bases, totals, at):
    """The thread's bin's (ids, mass) into every rank's COARSE_BINS from
    word ``at``, one store a rank (``bases`` the lane table)."""
    n, mass = totals
    lo, hi = i64_words(mass)
    words = fx.Vector.from_elements([n, lo, hi, Int32(0)], Int32)
    for base in bases:
        resource = rsrc(plain_copy(buffers, "coarse_bins", base))
        store_hand_off(ACROSS_RANKS, words, resource, at)


def _summed_coarse_bins(buffers, sym, token):
    """The thread's bin of every rank's push into this rank's COARSE_BINS
    (``token``: the key, the token's slot and the thread), summed in rank
    order, every load issued first: -> (ids, mass low word, mass high
    word), `find_floor_bin`'s ``coarse_bin``."""
    key, slot, tid = token
    own = rsrc(plain_copy(buffers, "coarse_bins", sym))
    pushed = [
        fx.Vector(
            load_hand_off(
                ACROSS_RANKS,
                own,
                ((r * key.max_num_tokens + slot) * BINS + tid) * COARSE_BIN_WORDS,
                COARSE_BIN_WORDS,
            )
        )
        for r in range(key.tp_size)
    ]
    n, mass = Int32(0), Int64(0)
    for words in pushed:
        n = n + Int32(words[0])
        mass = mass + i64_of(words[1], words[2])
    return (n, *i64_words(mass))


def _await_ranks(ctx, sym, region: str, slot):
    """Every rank's flag of token ``slot`` in ``region`` ([source rank]
    [token]) awaited, a lane a rank, in every wave; the hand-off loads past
    it kept after it."""
    key = ctx["key"]
    lane = fx.thread_idx.x % wave_of(None)
    index = fx.min(lane, Int32(key.tp_size - 1)) * key.max_num_tokens + slot
    a = flag(ctx["buffers"], region, sym)
    await_flags(ctx["mailbox"], a, index, lane < key.tp_size)
    compiler_fence_after_wait()


def _fine_group_reads(own_tile, group: int, tiles_per_shard: int) -> list:
    """The fine count's reads of the tiles of read group ``group`` (its
    first tile, `FINE_TILES_PER_READ_GROUP` a group), issued."""
    return [
        own_tile(t)
        for t in _tile_group(group, FINE_TILES_PER_READ_GROUP, tiles_per_shard)
    ]


@traced
def _fine_counts(lds, own_tile, token: _Token, floor, threads, stamp_landed):
    """This rank's tiles' ids of the floor bin counted by key (`fine_bins`),
    a tile at a time through ``lds``' bins, a read group's reads issued
    under the last's counts; a tile wholly below the bin, by its max
    (`tile_below_bin`), not visited, its counts and mass zero. ``floor``:
    the bin's top key's distance below the token's (``lo``), a lane's tile's
    max (lane t tile t's) and the first group's reads, issued; ``threads``:
    this rank's tiles and the thread; ``stamp_landed(point)``: a timeline's
    stamp past the first and the last group's landing (``_stamp_landed``).
    -> each tile's thread's word of its counts (`fine_count_pair`, below
    ``BINS // 2``; else 0), and its survivors' mass above the bin in lane t
    of each wave (`fine_survivor_mass`), for every rank
    (``_push_fine_counts``)."""
    lo, maxes, reads = floor
    tiles_per_shard, tid = threads
    lane = tid % wave_of(None)
    pairs, masses = [], Float32(0.0)
    for group in range_constexpr(0, tiles_per_shard, FINE_TILES_PER_READ_GROUP):
        next_group = group + FINE_TILES_PER_READ_GROUP
        if const_expr(group == 0):
            stamp_landed("fine_first_loaded")
        if const_expr(next_group >= tiles_per_shard):
            stamp_landed("fine_last_loaded")
        next_reads = None
        if const_expr(next_group < tiles_per_shard):
            next_reads = _fine_group_reads(own_tile, next_group, tiles_per_shard)
            keep_issued()
        tiles = _tile_group(group, FINE_TILES_PER_READ_GROUP, tiles_per_shard)
        for t, (read, words) in zip(tiles, reads):
            zero_fine_hist(lds.fine_counts, tid)
            gpu.barrier()
            counted = ~tile_below_bin(readlane(maxes, t), token.top, lo, LOGIT_FORMAT)
            fine_bins(
                lds.fine_counts,
                lds.above,
                read,
                words,
                counted,
                lo,
                token.top,
                token.m,
                token.scale,
                tid,
                LOGIT_FORMAT,
            )
            masses = (lane == t).select(fine_survivor_mass(lds.above), masses)
            pair = Int32(0)
            if tid < BINS // 2:
                pair = fine_count_pair(lds.fine_counts, tid)
            pairs.append(pair)
            # the counts and sums read before the next tile zeroes them
            gpu.barrier()
        reads = next_reads
    return pairs, masses


@traced
def _push_fine_counts(buffers, bases, fine, first_tile, tid):
    """This rank's slot tiles' fine counts from ``first_tile`` (``fine``:
    ``_fine_counts``') into every rank's COUNTS and SURVIVOR_MASS, a relaxed
    system-scope store a word (`store_hand_off_at`) at the rank's address
    off the lane table ``bases``, read before the stores' branches: a tile's
    counts a word a thread below ``BINS // 2``, its mass a lane a tile."""
    pairs, masses = fine
    tile_bytes = WINDOW // 2 * 4
    counts_at = Int64(first_tile) * tile_bytes + Int64(tid * 4)
    mass_at = Int64(first_tile + tid) * 4
    mass_word = masses.bitcast(Int32)
    for rank_base in bases:
        base = rank_base.address()
        counts = base + plain_offset(buffers, "counts") + counts_at
        mass = base + plain_offset(buffers, "survivor_mass") + mass_at
        if tid < BINS // 2:
            for t, pair in enumerate(pairs):
                store_hand_off_at(ACROSS_RANKS, pair, counts + t * tile_bytes)
        if tid < len(pairs):
            store_hand_off_at(ACROSS_RANKS, mass_word, mass)
