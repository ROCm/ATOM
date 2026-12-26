# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The binned counts of a pending slot's floor: the device functions the
chain launch's floor units run (`renorm.pending_floor_helper_ctas`), the
fixed-point mass they count in, and the slot's hand-off regions
(`FloorWork`).

A pending slot is a filtered slot whose floor lies below the window of keys
the tile statistics counted (`top_k_top_p_renorm_from_tile_stats`), handed
on through the renorm's queue (`pending_floor_queue`). A flat token's
logits -- the bonus token's past rejected drafts -- keep ids far below
their max. Its floor is
the lowest key that survives the filter (`sampling_request.survives` over
the ids strictly above it; the rule only fails further down), found in two
counts of the slot's 16-bit keys, ``d = slot key - key``, each a phase of
units, a unit a run of a slot's tiles (`pending_floor_helper_ctas`;
`coarse_bins`, `fine_bins`):

1. coarse: a run counts its tiles' ids into `BINS` bins of `KEYS_PER_BIN`
   keys, ``d // KEYS_PER_BIN``, with their mass ``exp2((l - m) log2(e) /
   T)`` in fixed point (`mass_unit`), and adds both to the slot's bins once.
2. fine: a run finds the lowest bin whose top key survives once
   (`find_floor_bin`, the floor lies in it), then each of its tiles counts
   its ids of that bin by key into its window counts
   (`softmax_tile_stats_from_logits`) and sums its ids' p above the bin
   into its survivors' mass. A tile whose max (its statistics') lies below
   the bin holds neither: its ids are not visited, its counts and mass zero
   (`tile_below_bin`).

The renorm's pending finish (`finish_pending_slot`) then runs its floor down
the bin and finishes the slot from its record (`layout.PendingRecord`).

A count's CTA spreads its LDS bins over `NUM_HIST_COPIES` copies, a lane its copy: a
flat token's ids crowd a few bins, and lanes adding to one LDS word wait on
each other. Every sum across a tile's threads or the tiles is of integers,
or in one fixed order: any CTA, any arrival order, the same bits.

A probability mass is counted in integer fixed point, a token's
`layout.mass_frac_bits` fraction bits in an Int64 (`mass_unit`): the unit
the renorm and the floor
counts sum p in, so every sum is exact and alike in any order. A CTA scans
an Int64 mass as Int32 limbs (`split_mass_limbs`): each limb's prefix sums
over the threads stay within an Int32, and `join_mass_limbs` puts the
scanned limbs back together (their sums overlap the next limb's bits, so
they are added, not or-ed).
"""

from typing import NamedTuple

import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.sampling_request import (
    filter_bounds,
    request_filter_from_words,
    survives,
)
from atom.model_ops.spec_sampling.verify.layout import (
    IDS_PER_THREAD,
    MASS_FRAC_BITS,
    ROW_MASS_BITS,
    THREADS,
    TILE,
    WINDOW,
    Region,
    cta_waves,
    mass_frac_bits,
    pending_record_words,
)
from atom.model_ops.spec_sampling.verify.logits import (
    ids_left_in_vocab_shard,
    keys_below,
    logit_bits_to_f32,
    logit_keys,
    max_key,
    unpack_logit_bits,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    load_pending_i32,
    queue_words,
    store_pending,
)
from atom.mono.device.hand_off import WITHIN_LAUNCH
from atom.mono.device.lane_max import block_folds, intrinsic_lane_max
from atom.mono.device.ops import (
    ballot,
    block_excl_scans,
    hw_exp2,
    hw_fract,
    i64_of,
    i64_words,
    traced,
    trunc_u32,
    uniform,
    uniform_below,
    uniform_f32,
    wave_of,
    wave_sum,
)
from atom.mono.device.pointers import g_ptr

#: Bits of a u32 word of a fixed-point mass (`mass_unit`).
_WORD_BITS = 32


def mass_unit(p, frac_bits: int):
    """An fp32 p in [0, 1] in fixed point of ``frac_bits`` fraction bits
    (at most 40), truncated: ``trunc(p * 2**frac_bits)``. Scaling by a power
    of two is exact, and so is an fp32's fraction: past 32 bits, ``x = p *
    2**(frac_bits - 32)`` is at most 256, its integer part the high word and
    ``trunc(frac(x) * 2**32)`` the low one, ``frac(x) * 2**32`` below
    2**32. A p below ``2**-frac_bits`` (a subnormal among them) is 0."""
    p = Float32(p)
    if const_expr(frac_bits < _WORD_BITS):
        return i64_of(trunc_u32(p * float(1 << frac_bits)), 0)
    x = p * float(1 << (frac_bits - _WORD_BITS))
    return i64_of(trunc_u32(hw_fract(x) * float(1 << _WORD_BITS)), trunc_u32(x))


def split_mass_limbs(v, bits: int, num_limbs: int):
    """A non-negative Int64 below ``2**(bits * num_limbs)`` as ``num_limbs``
    Int32 of ``bits`` bits each, the lowest first."""
    mask = (1 << bits) - 1
    return [Int32((v >> (p * bits)) & mask) for p in range(num_limbs)]


def join_mass_limbs(parts, bits: int):
    """The Int64 whose `split_mass_limbs` parts, each summed on its own, are
    ``parts``."""
    v = Int64(parts[0])
    for p in range(1, len(parts)):
        v = v + (Int64(parts[p]) << (p * bits))
    return v


#: Coarse bins of a slot's 16-bit keys, `KEYS_PER_BIN` keys each, and the
#: fine count's bins, a key each of one coarse bin: a thread of a count's CTA
#: a bin.
BINS = THREADS
#: Key bits the coarse and fine counts resolve: a coarse bin a thread, a
#: fine key a thread.
COUNTED_KEY_BITS = 16
KEYS_PER_BIN = (1 << COUNTED_KEY_BITS) // BINS
_SHIFT = KEYS_PER_BIN.bit_length() - 1
#: LDS copies of a count's bins, lane ``l`` adding to copy ``l %
#: NUM_HIST_COPIES``.
NUM_HIST_COPIES = 16
_HIST_COPY_STRIDE = BINS + 1  # a copy's bins, then its junk word
#: LDS words of a count's bins, a word a (copy, bin): the coarse count's
#: Int64 words, each a run's ids and their mass packed (`coarse_bins`).
HIST_WORDS = NUM_HIST_COPIES * _HIST_COPY_STRIDE
#: A fine copy's Int32 words: its bins (a tile's ids, `fine_bins`) where the
#: coarse copy's lie, the two counts one LDS place, so a lane's copy is one
#: address for both.
_FINE_COPY_STRIDE = 2 * _HIST_COPY_STRIDE
#: LDS words of a fine count's bins, Int32: the place of the coarse count's
#: `HIST_WORDS` Int64 words.
FINE_HIST_WORDS = NUM_HIST_COPIES * _FINE_COPY_STRIDE
#: The most tiles a run (a floor unit) adds to its bins between two
#: zeroings.
MAX_RUN_TILES = 8
# A coarse word's low bits its ids, the bits above them their mass: a
# copy's ids over a run, and their mass of ids of p <= 1, each in its field.
_COUNT_BITS = (MAX_RUN_TILES * TILE // NUM_HIST_COPIES).bit_length()
_COUNT_MASK = (1 << _COUNT_BITS) - 1
_PACKED_MASS_MASK = (1 << (64 - _COUNT_BITS)) - 1
assert MAX_RUN_TILES * TILE // NUM_HIST_COPIES << MASS_FRAC_BITS <= _PACKED_MASS_MASK
# A coarse bin's mass in `_MASS_LIMBS` limbs of at least `_MASS_LIMB_BITS`
# bits (`split_mass_limbs`, `_mass_limb_bits`), each limb's prefix sum over
# the bins an Int32.
_MASS_LIMB_BITS = 20
_MASS_LIMBS = 3
assert BINS << (ROW_MASS_BITS // _MASS_LIMBS + 1) < 1 << 31


def _mass_limb_bits(vocab_size: int) -> int:
    """Bits of a coarse bin's mass limb for a token of ``vocab_size`` ids:
    `_MASS_LIMB_BITS`, more where the token's whole mass
    (`layout.mass_frac_bits`) passes `_MASS_LIMBS` of them."""
    token_mass_bits = mass_frac_bits(vocab_size) + (vocab_size - 1).bit_length()
    return max(_MASS_LIMB_BITS, -(-token_mass_bits // _MASS_LIMBS))


def reduce_scratch_words(wave_size: int) -> int:
    """LDS words of `find_floor_bin`'s scans on a target of ``wave_size``
    lanes."""
    return (1 + _MASS_LIMBS) * cta_waves(wave_size)


class FloorWork(NamedTuple):
    """A pending slot's hand-off, a slot each (the renorm writes its record
    and zeroes the coarse bins, the fine count writes floor_bin / n_above /
    mass_above; queue and done are the renorm launch's, `pending_floor_queue`;
    coarse_done is the floor units', `renorm.pending_floor_helper_ctas`, which
    raise done too). The slot's max is the renorm's own output
    (`RenormedProbs.row_max`); the coarse count takes its exp2 scale from
    its request's temperature (`sampling_request.exp2_scale`), the finish
    from its record."""

    #: [num_slots, `layout.pending_record_words`] int32: the slot's record
    #: (`layout.PendingRecord`).
    record: torch.Tensor
    coarse_count: torch.Tensor  # [num_slots, BINS] int32: ids a coarse bin
    coarse_mass: torch.Tensor  # [num_slots, BINS] int64: their mass, fixed point
    floor_bin: torch.Tensor  # [num_slots] int32: the coarse bin the floor lies in
    n_above: torch.Tensor  # [num_slots] int32: ids above that bin
    mass_above: torch.Tensor  # [num_slots] int64: their mass
    #: [queue_words(num_slots, wave_size)] int32: the pending slots, by part
    queue: torch.Tensor
    coarse_done: torch.Tensor  # [num_slots] int32: tiles coarse counted
    #: [num_slots] int32: `pending_floor_queue.RENORMED` where the renorm
    #: finished the slot, else its tiles fine counted
    done: torch.Tensor


def floor_work(num_slots: int, num_q_candidates: int, wave_size: int) -> FloorWork:
    """The regions of ``num_slots`` slots, their stored q
    ``num_q_candidates`` candidates each, on a target of ``wave_size``
    lanes (the queue's parts, `pending_floor_queue.queue_parts`)."""
    per = Region((num_slots,), torch.int32)
    return FloorWork(
        Region((num_slots, pending_record_words(num_q_candidates)), torch.int32),
        Region((num_slots, BINS), torch.int32),
        Region((num_slots, BINS), torch.int64),
        per,
        per,
        Region((num_slots,), torch.int64),
        Region((queue_words(num_slots, wave_size),), torch.int32),
        per,
        per,
    )


class FilterArgs(NamedTuple):
    """A kernel's filter arguments
    (`sampling_filter.RequestFilters.kernel_args`)."""

    top_k_ptr: object
    top_k_val: object
    top_p_ptr: object
    top_p_val: object


class FloorBinOut(NamedTuple):
    """Where a fine count stores its slot's floor bin (`store_floor_bin`):
    `FloorWork`'s ``floor_bin``, ``n_above`` and ``mass_above``."""

    floor_bin: object
    n_above: object
    mass_above: object


class FineOut(NamedTuple):
    """Where a fine count stores a tile's count (`store_fine_counts`)."""

    #: The renorm's survivors' mass a slot tile
    #: (`RenormedProbs.survivor_mass`).
    survivor_mass: object
    #: The tile statistics' window counts (`TileStats.counts`).
    counts: object


@traced
def zero_hist(hist, tid):
    """Zero a count's bins from ``hist``, the coarse count's `HIST_WORDS`
    Int64 words (a fine count's lie within them, `FINE_HIST_WORDS`), the
    CTA's threads striding."""
    words = fx.recast_iter(Int64, hist)
    for r in range_constexpr(-(-HIST_WORDS // THREADS)):
        if tid + THREADS * r < HIST_WORDS:
            fx.ptr_store(Int64(0), words + (tid + THREADS * r))


@traced
def zero_fine_hist(hist, tid):
    """Clear each fine copy's bins. Masked increments go to an unread word."""
    words = fx.recast_iter(Int64, hist)
    half = BINS // 2
    assert THREADS == BINS and BINS % 2 == 0 and NUM_HIST_COPIES % 2 == 0
    lane = (tid // half) * _HIST_COPY_STRIDE + tid % half
    for r in range_constexpr(NUM_HIST_COPIES // 2):
        fx.ptr_store(Int64(0), words + (lane + 2 * r * _HIST_COPY_STRIDE))


@traced
def slot_bounds(filter_words):
    """A request's ``(top_k, top_p)`` from its `request_filter_words`
    (`request_filter_from_words`), uniform."""
    top_k, top_p = request_filter_from_words(filter_words)
    return uniform(top_k), uniform_f32(top_p)


def load_coarse_bin(slot, coarse_count, coarse_mass, tid):
    """The thread's coarse bin of ``slot`` (`find_floor_bin`), read within
    the launch that counted it: its ids and the two words of its mass, the
    loads issued and none used."""
    at = slot * BINS + tid
    return (
        load_pending_i32(WITHIN_LAUNCH, coarse_count, at),
        load_pending_i32(WITHIN_LAUNCH, coarse_mass, 2 * at),
        load_pending_i32(WITHIN_LAUNCH, coarse_mass, 2 * at + 1),
    )


@traced
def find_floor_bin(top, top_k, top_p, z, coarse_bin, red, ctx, vocab_size: int):
    """The lowest coarse bin whose top key survives, and in its thread the
    ids above it and their mass (`sampling_request.survives` on the bins'
    exclusive prefix sums); the thread's bin ``coarse_bin``
    (`load_coarse_bin`), a token ``vocab_size`` ids."""
    tid, lane, wave = ctx
    count, mass_lo, mass_hi = coarse_bin
    limb_bits = _mass_limb_bits(vocab_size)
    parts = split_mass_limbs(i64_of(mass_lo, mass_hi), limb_bits, _MASS_LIMBS)
    num_waves = cta_waves(wave_of(None))
    scans = block_excl_scans([count] + parts, lane, wave, red, num_waves)
    n_at = scans[0][0]
    m_at = join_mass_limbs([scans[1 + p][0] for p in range(_MASS_LIMBS)], limb_bits)
    bounds = filter_bounds(top_k, top_p, z, mass_frac_bits(vocab_size))
    alive = survives(n_at, m_at, bounds) & (tid <= top >> _SHIFT)
    wave_floor_bin = intrinsic_lane_max(alive.select(tid, Int32(0)))
    # every wave past its reads of the scans' totals in ``red``
    gpu.barrier()
    (floor_bin,) = block_folds([wave_floor_bin], [fx.max], lane, wave, red, num_waves)
    return uniform(floor_bin), n_at, m_at


@traced
def store_floor_bin(floor_bin, n_at, m_at, out: FloorBinOut, slot):
    """The slot's floor bin and the ids above it, with their mass, stored
    (one thread's, the floor bin's) for the slot's finish in the same
    launch."""
    store_pending(WITHIN_LAUNCH, floor_bin, out.floor_bin, slot)
    store_pending(WITHIN_LAUNCH, n_at, out.n_above, slot)
    lo, hi = i64_words(m_at)
    store_pending(WITHIN_LAUNCH, lo, out.mass_above, 2 * slot)
    store_pending(WITHIN_LAUNCH, hi, out.mass_above, 2 * slot + 1)


@traced
def coarse_bins(hist, read, words, top, m, scale, tid, fmt, frac_bits: int):
    """A tile's ids (`logits.tile_read`, ``words`` its thread's, of
    ``fmt``, a 16-bit key's) added to the coarse bins ``hist``
    (`HIST_WORDS` Int64 words), their mass of ``frac_bits`` fraction bits
    (`layout.mass_frac_bits`): an id one add, its mass shifted past the
    count's bits plus one. No barrier: a run's tiles, at most
    `MAX_RUN_TILES`, add to the same bins, zeroed once before it
    (`zero_hist`), read once past it (`coarse_totals`)."""
    bits = unpack_logit_bits(words, fmt)
    below = keys_below(top, words, fmt)
    k0 = tid * IDS_PER_THREAD
    copy = (tid % NUM_HIST_COPIES) * _HIST_COPY_STRIDE
    ids_left = ids_left_in_vocab_shard(read, k0)
    for e in range_constexpr(IDS_PER_THREAD):
        logit = logit_bits_to_f32(bits[e], fmt)
        ok = (e < ids_left) & ~fx.isnan(logit)
        at = copy + ok.select(below[e] >> _SHIFT, BINS)
        # The id's p in fixed point.
        unit = mass_unit(hw_exp2((logit - m) * scale), frac_bits)
        packed = (unit << _COUNT_BITS) + 1
        fx.llvm.atomic_add(hist + at, packed, syncscope="workgroup")


@traced
def coarse_totals(hist, tid):
    """Thread ``tid``'s bin's ``(ids, mass)`` over the copies
    (`coarse_bins`' words, each unpacked), the bins' adds past a barrier."""
    n = Int32(0)
    mass = Int64(0)
    for c in range_constexpr(NUM_HIST_COPIES):
        word = fx.ptr_load(hist + c * _HIST_COPY_STRIDE + tid)
        n = n + Int32(word & _COUNT_MASK)
        mass = mass + ((word >> _COUNT_BITS) & _PACKED_MASS_MASK)
    return n, mass


@traced
def accumulate_coarse_counts(slot, n, mass, coarse_count, coarse_mass, tid):
    """Thread ``tid``'s bin's ``(ids, mass)`` added to the slot's."""
    if n > 0:
        at = Int64(slot) * BINS + Int64(tid)
        fx.llvm.atomic_add(g_ptr(coarse_count + at * 4), Int32(n), syncscope="agent")
        fx.llvm.atomic_add(g_ptr(coarse_mass + at * 8), mass, syncscope="agent")


def tile_below_bin(tile_max, top, lo, fmt):
    """Whether a tile of max logit ``tile_max`` (fp32, `TileStats.tile_max`
    of logits of ``fmt``) lies wholly below the floor bin from key ``top -
    lo`` down: none of its ids in the bin or above it."""
    return top - lo - max_key(tile_max, fmt) >= KEYS_PER_BIN


@traced
def fine_bins(hist, above_lds, read, words, counted, lo, top, m, scale, tid, fmt):
    """A tile's ids of the floor bin (from key ``top - lo`` down, logits of
    ``fmt``, a 16-bit key's) counted by key into ``hist``, each wave's ids'
    p above the bin into ``above_lds``; none where not ``counted`` (CTA
    uniform: a tile past its run, or one wholly below the bin,
    `tile_below_bin`), its ids then not visited. ``hist`` `FINE_HIST_WORDS`
    Int32 words, its copies where `coarse_bins`' lie. Ends past a barrier."""
    lane = tid % wave_of(None)
    wave = uniform_below(tid // wave_of(None), cta_waves(wave_of(None)))
    above = Float32(0.0)
    if counted:
        bits = unpack_logit_bits(words, fmt)
        keys = logit_keys(words, fmt)
        k0 = tid * IDS_PER_THREAD
        mine = hist + (tid % NUM_HIST_COPIES) * _FINE_COPY_STRIDE
        ids_left = ids_left_in_vocab_shard(read, k0)
        for e in range_constexpr(IDS_PER_THREAD):
            logit = logit_bits_to_f32(bits[e], fmt)
            ok = (e < ids_left) & ~fx.isnan(logit)
            d = (top - lo) - keys[e]
            in_bin = ok & (d >= 0) & (d < KEYS_PER_BIN)
            # Few ids lie in the floor bin: a wave none of whose lanes' ids
            # do adds nothing.
            if ballot(in_bin) != 0:
                fx.llvm.atomic_add(
                    mine + in_bin.select(d, BINS), Int32(1), syncscope="workgroup"
                )
            p = hw_exp2((logit - m) * scale)
            above = above + (ok & (d < 0)).select(p, 0.0)
    above = wave_sum(above)
    if lane == 0:
        fx.ptr_store(above, above_lds + wave)
    gpu.barrier()


def fine_survivor_mass(above_lds):
    """A tile's ids' p above the floor bin, its waves' sums (`fine_bins`'
    ``above_lds``) added in wave order."""
    total = fx.ptr_load(above_lds)
    for w in range_constexpr(1, cta_waves(wave_of(None))):
        total = total + fx.ptr_load(above_lds + w)
    return total


def fine_count_pair(hist, tid):
    """Word ``tid`` (below ``BINS // 2``) of a tile's window counts from its
    fine count (`fine_bins`' ``hist``, summed over its copies): keys ``2
    tid`` and ``2 tid + 1``, 16 bits each."""
    pair = Int32(0)
    for c in range_constexpr(NUM_HIST_COPIES):
        at = hist + c * _FINE_COPY_STRIDE + 2 * tid
        pair = pair + fx.ptr_load(at) + (fx.ptr_load(at + 1) << 16)
    return pair


@traced
def store_fine_counts(hist, above_lds, out: FineOut, slot_tile, tid):
    """Publish a tile's fine counts and survivor mass for the CTA
    finishing this slot in the same launch."""
    if tid == 0:
        total = fine_survivor_mass(above_lds)
        store_pending(WITHIN_LAUNCH, total, out.survivor_mass, slot_tile)
    if tid < BINS // 2:
        pair = fine_count_pair(hist, tid)
        word = slot_tile * (WINDOW // 2) + tid
        store_pending(WITHIN_LAUNCH, pair, out.counts, word)


assert 2 * THREADS >= KEYS_PER_BIN and BINS == THREADS
