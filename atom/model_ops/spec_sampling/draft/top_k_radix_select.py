# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The selection `q_select_and_sample` runs over one CTA's
share of a token's 16-bit keys: the token's n largest keys within reach, equal
keys lowest id first, into LDS slots in id order (`select_top_n`; its
survivors' alike in `survivor_select_and_sample`). Its first two passes
alone give the cut (`radix_cut`), or a CTA's cut taken by one wave and read
by every thread from LDS (`high_byte_cut_shared` / `low_byte_cut_shared`:
`markov_candidate_tiles`' floor over the token's tiles' maxima,
`survivor_select_and_sample`'s cut).

A thread holds ``keys_per_thread`` consecutive ids as packed words (the low half of word
i is id 2i), so thread order is id order. Every pass works on a word's two keys
at once with gfx9's packed 16-bit instructions (`halves`), and a word index no
lane of the wave has work in is skipped by the whole wave:

1. `high_pass`: each key at or above its wave's reach -- its head block's,
   at most the token's -- into bin ``key >> 8``: the bins above the token's
   reach digit ``reach_digit`` are exact, ``reach_digit``'s may hold more.
   `high_byte_cut` takes the cut's high digit, ``reach_digit`` where the cut
   is not above it.
2. `low_pass`: each key of the cut's high digit (and in the token's reach)
   into bin ``key & 255``; `low_byte_cut` the cut within it, or every key
   in reach. `select_top_n` skips it where the first pass counted at most
   ``cap`` keys and takes every key in reach (`TAKE_ALL_AT_CUT`).
3. `write_selected_slots`: each thread's keys above the cut and at it
   (`counts_above_and_at_cut`: two packed sums, of ``key_weights`` and of ``key_weights^2``, ``key_weights = min(key +
   1 - cut, 2)``), one block scan, then one walk writing each taken key's
   global id (less its slot's LDS byte address, `selected_id`) and ``key <<
   16 | low`` at its slot. A thread whose keys at the
   cut are all taken (or none) takes the keys above one threshold; the one
   thread whose ties the cut splits walks key by key. Where its consumer
   takes it there (`write_selected_slots`' ``entries``), a plane key's low
   half is read off the token's low plane as the walk begins, past the block
   scan's barrier: the quads of low words holding a key at or above the cut,
   `NUM_LOW_QUADS_AHEAD` in flight, the walk issuing the next as it is past
   one; held keys come with theirs (`HeldEntries`).

A thread's keys of a token too many to hold come as `PlaneSegments`: each
pass loops over the segments, loading one a trip (none held), and the walk
takes them in id order, a block scan each (`_write_selected_segments`).

Each pass counts into a histogram copy a lane, the copies then folded: equal
keys across a wave add to distinct banks. A split launch's unit counts
straight into at most `SPLIT_COPIES` copies (`count_parts`) and sums them as it
hands them over: no fold.

A token split over units -- its plane's shards, at most `MAX_UNITS` --
runs the passes a unit at a time, on the CTA holding it. The units meet
inside one launch and hand their histograms over as arrival-count words in
a buffer of their own, zero between launches (`hist_arrive`,
`arrived_unit_hists`: each word says itself when it is in, kept in LDS for
the counts (`kept_unit_hists`) and added into the token's sum as it comes
in), the token's last CTA to finish zeroing them
(`clear_arrival_words`). Summed over the units
by integer adds (any order), the histograms give the token's cut, and each
unit's counts above and at the cut give its first slot (`unit_first`). Over
TP ranks no histogram is handed over: the owner rank selects from the
candidates every rank sends, or, for a batch the launch replicates, every
rank selects from them itself (`markov_sample_across_ranks`). A sum over the
units or the waves is a word a lane and one scan (`_lanes_before`,
`_wave_offset`).

Every wave-sized step takes the target's wave (`cta_waves`, `max_copies`,
`bins_per_lane`): 64 lanes on gfx9, 32 on gfx12; ``THREADS``
and the units are the same on both.

The file runs past the 800-line soft ceiling: the passes, the cuts and the
split token's hand-offs are one selection, the sampled Markov op's second
launch's, so they stay one module.
"""

from typing import NamedTuple

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from atom.model_ops.spec_sampling.draft.unit_plan import (
    MAX_KEYS,
    MAX_UNITS,
    THREADS,
)
from atom.mono.device import target
from atom.mono.device.arrival_count import (
    arrive_add,
    count_of,
    short_of,
    wait_arrived,
    zero_quad,
)
from atom.mono.device.halves import (
    hi_u,
    high_halves,
    lo_u,
    low_halves,
    mad2v,
    splat,
    sub2,
    sub_sat_u2,
    udot2,
    umax2,
    umin2,
)
from atom.mono.device.lane_max import intrinsic_lane_max
from atom.mono.device.ops import (
    ballot,
    butterfly,
    i64_words,
    ld_dev,
    readlane,
    rsrc,
    traced,
    uniform,
    wave_of,
    wave_offsets,
    wave_prefix_dpp,
)
from atom.mono.device.pointers import lds_ld_i32, lds_ptr, lds_st_i32
from atom.mono.device.queue import is_unheld, word
from atom.mono.device.select import lds4
from atom.mono.plan.arrival_count import ARRIVAL_UNIT

#: A radix pass counts into histogram copies (`RadixHist`), `COPY_STRIDE`
#: words apart: the lanes' adds to one bin land in distinct banks, so equal
#: keys across a wave do not serialize. At most a copy a lane
#: (`max_copies`).
COPY_STRIDE = 256 + 1
#: The copies folded into `PARTS` partial histograms, 256 words apart.
PARTS = THREADS // 256
#: The fewest copies: the folds take `PARTS` of them at a time.
MIN_COPIES = PARTS
#: A pass counted straight into at most `SPLIT_COPIES` partial histograms
#: (`count_parts`), lane l into copy l % copies: the lanes of a wave adding
#: to one bin of one copy are its lanes / copies at most (the adds to one word
#: serialize). The copies `PART_STRIDE` words apart, so the copies' equal
#: bins sit in distinct banks and every copy starts 16-byte aligned.
SPLIT_COPIES = 16
PART_STRIDE = 256 + 4
#: A unit's count of one bin is at most its keys, `MAX_KEYS` a thread
#: whatever the vocabulary: below `ARRIVAL_UNIT`, so a `hist_arrive` word
#: holds it with its one arrival above.
UNIT_MAX_COUNT = MAX_KEYS * THREADS
assert UNIT_MAX_COUNT < ARRIVAL_UNIT, (UNIT_MAX_COUNT, ARRIVAL_UNIT)
#: A split token's `hist_arrive` words of one pass: unit u's 256 bins from
#: word 256 u.
ARRIVAL_PASS_WORDS = MAX_UNITS * 256
#: ``need`` of a token whose keys in reach are all taken: every key at the cut
#: (reach) taken.
TAKE_ALL_AT_CUT = 1 << 30
#: The wave taking a CTA's cut for all its threads, which read it from LDS
#: past a barrier (`high_byte_cut_shared`, `low_byte_cut_shared`).
CUT_WAVE = 0
#: The LDS words a CTA's cut is handed over in: the high cut's (its digit
#: and need, one word), then the cut and its need.
NUM_CUT_SLOTS = 3
#: The quads of a thread's low plane words a slot walk keeps in flight (all
#: of them where it holds fewer), a quad one 16-byte load of 8 keys' low
#: halves.
NUM_LOW_QUADS_AHEAD = 4


def cta_waves() -> int:
    """A CTA's waves on the target: 16 of 64 lanes, 32 of 32."""
    return THREADS // wave_of(None)


def max_copies() -> int:
    """The most histogram copies a pass counts into: a copy a lane."""
    return wave_of(None)


def bins_per_lane() -> int:
    """A lane's bins of a 256-bin histogram read across a wave: 4 on a
    wave64, 8 on a wave32."""
    return 256 // wave_of(None)


def lane_top_digit(lane):
    """The top digit of lane ``lane``'s `bins_per_lane` (n) bins of a 256-bin
    histogram read across a wave, ``255 - n lane``: its bin j's digit that
    less j. The one digit of a lane a pick holds; the bin's digit is made
    off the pick's j past it."""
    return 255 - bins_per_lane() * lane


class RadixHist(NamedTuple):
    """A CTA's folded radix-pass histograms in LDS from ``base``: ``copies``
    copies a pass counts into (lane l into copy l % copies; `max_copies`
    where the target's LDS holds them, fewer where it does not:
    `q_select_and_sample.build_stage`), then the `PARTS`
    partial histograms they fold into (`partial_hists`)."""

    base: object
    copies: int

    @property
    def partial_hists(self):
        return self.base + partial_hists_offset(self.copies)


def partial_hists_offset(copies: int) -> int:
    """The partial histograms' first word past ``copies`` copies."""
    return copies * COPY_STRIDE


def hist_words(copies: int) -> int:
    """A `RadixHist`'s LDS words with ``copies`` copies."""
    return partial_hists_offset(copies) + PARTS * 256


def pass_part_words(copies: int) -> int:
    """One pass's LDS words counted straight into ``copies`` partial
    histograms (`count_parts`)."""
    return copies * PART_STRIDE


def _lane_copy(lane, copies: int):
    """The copy of ``copies`` lane ``lane`` counts into: its own at
    `max_copies`, else lane % copies."""
    return lane if copies == max_copies() else lane & (copies - 1)


def plane_row(plane, token_idx, plane_ids):
    """The token's row of a plane (two ids a word) as a buffer resource."""
    return rsrc(plane + Int64(token_idx) * Int64(plane_ids) * 2, plane_ids * 2)


def plane_words(plane, token_idx, plane_ids, first, num_keys: int, tid):
    """Thread ``tid``'s ``num_keys`` ids of the token's plane from its id
    ``first`` (even), two a word; ids past the token read 0. A quad's place
    among the thread's words is the load's scalar offset, which the range
    check counts too: every quad reads off the thread's one first word."""
    plane_rsrc = plane_row(plane, token_idx, plane_ids)
    offset = (first >> 1) + (num_keys // 2) * tid
    words = []
    for quad in range_constexpr(num_keys // 8):
        quad_words = fx.Vector(
            bo.buffer_load(
                plane_rsrc, offset, vec_width=4, dtype=T.i32, soffset_bytes=16 * quad
            )
        )
        words += [quad_words[i] for i in range(4)]
    return words


class PlaneSegments(NamedTuple):
    """A thread's keys of a token's plane row from its id ``first`` (even)
    too many to hold: segments of ``num_keys`` ids a thread of `THREADS`
    consecutive threads' ids, as many as the row's ``plane_ids`` fill
    (`num_segments`), none held -- each pass loads a segment at a time in a
    loop (`segment_words`), so a thread holds one segment's words at most.
    The selection's passes count every segment; its walk takes them in id
    order (`_write_selected_segments`)."""

    plane: object
    token_idx: object
    plane_ids: object
    first: object
    num_keys: int
    tid: object


def segment_ids(keys: PlaneSegments) -> int:
    """The ids of one segment of ``keys``."""
    return keys.num_keys * THREADS


def num_segments(keys: PlaneSegments):
    """The segments of ``keys``' row past its first id."""
    return (keys.plane_ids - keys.first + (segment_ids(keys) - 1)) // segment_ids(keys)


def segment_words(keys: PlaneSegments, segment):
    """The words of segment ``segment`` of ``keys`` (`plane_words`)."""
    return plane_words(
        keys.plane,
        keys.token_idx,
        keys.plane_ids,
        keys.first + segment * segment_ids(keys),
        keys.num_keys,
        keys.tid,
    )


def _lds_bins(ptr, offset):
    """The `bins_per_lane` words from LDS word ``offset`` of ``ptr``, a quad a
    load."""
    words = []
    for quad in range(bins_per_lane() // 4):
        words += lds4(ptr, offset if quad == 0 else offset + 4 * quad)
    return words


def _lane_bins(hist, copies: int, lane, stride: int = 256):
    """Lane ``lane``'s bins of the 256 at ``hist`` (the sum of ``copies``
    ``stride`` words apart, a multiple of 4), the top first: digits ``255 -
    num_lane_bins lane - j``, num_lane_bins the `bins_per_lane`."""
    num_lane_bins = bins_per_lane()
    bins = _lds_bins(hist, 256 - num_lane_bins - num_lane_bins * lane)
    for copy in range_constexpr(1, copies):
        bins = [
            bin_sum + copy_bin
            for bin_sum, copy_bin in zip(
                bins,
                _lds_bins(
                    hist, copy * stride + (256 - num_lane_bins) - num_lane_bins * lane
                ),
            )
        ]
    return bins[::-1]


def _tree_sum(values):
    """The sum of ``values`` (a power of two of them), halves first."""
    if len(values) == 1:
        return values[0]
    half = len(values) // 2
    return _tree_sum(values[:half]) + _tree_sum(values[half:])


def _wave_shift() -> int:
    """log2 of the wave's lanes: a wave's first thread is ``wave <<`` it."""
    return wave_of(None).bit_length() - 1


def lds_add(ptr, value):
    """``value`` added into the LDS word ``ptr`` (a workgroup-scope atomic)."""
    fx.llvm.atomic_add(ptr, value, syncscope="workgroup")


def _as_count(predicate):
    return predicate.select(Int32(1), Int32(0))


@traced
def _count_keys(words, inside_of, byte: int, copy):
    """Each key whose half of ``inside_of(word)`` is nonzero into bin ``byte``
    of the key (0 its low byte) of the histogram copy at LDS byte address
    ``copy``.

    A key's add is one byte extract and one address op from the copy."""
    shifts = [8 * (byte + 2 * half) for half in range(2)]
    for i in range_constexpr(len(words)):
        key_pair = words[i]
        inside = inside_of(key_pair)
        if ballot(inside != 0) != 0:
            if (inside & 0xFFFF) != 0:
                bin_address = ((key_pair >> shifts[0]) & 0xFF) << 2
                lds_add(lds_ptr(copy + bin_address), Int32(1))
            if fx.Uint32(inside) > fx.Uint32(0xFFFF):
                bin_address = ((key_pair >> shifts[1]) & 0xFF) << 2
                lds_add(lds_ptr(copy + bin_address), Int32(1))


@traced
def _count_segments(keys: PlaneSegments, inside_of, byte: int, copy):
    """`_count_keys` of every segment of ``keys``, a segment a trip."""
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    trips = num_segments(keys)
    for segment, state in range(0, fx.Int64(trips), 1, init=[copy]):
        _count_keys(segment_words(keys, Int32(segment)), inside_of, byte, state[0])
        yield [state[0]]


@traced
def _count(words, inside_of, byte: int, hist, lane, tid):
    """`_count_keys` of ``words`` (held words, or every segment of
    `PlaneSegments` in a loop) into the lane's copy of ``hist`` (a
    `RadixHist`); then the copies folded into its `PARTS` partial histograms
    (``hist.partial_hists``), the copies zeroed. Barriers included."""
    copies, base = hist.copies, hist.base
    copy = Int32(fx.ptrtoint(base)) + _lane_copy(lane, copies) * (4 * COPY_STRIDE)
    if const_expr(isinstance(words, PlaneSegments)):
        _count_segments(words, inside_of, byte, copy)
    else:
        _count_keys(words, inside_of, byte, copy)
    gpu.barrier()
    # thread t: bin t % 256 of copies t // 256 + PARTS j
    bin_idx = tid % 256
    first = tid // 256
    part = Int32(0)
    for j in range_constexpr(copies // PARTS):
        bin_address = base + ((first + PARTS * j) * COPY_STRIDE + bin_idx)
        part = part + fx.ptr_load(bin_address)
        fx.ptr_store(Int32(0), bin_address)
    fx.ptr_store(part, hist.partial_hists + tid)
    gpu.barrier()


@traced
def count_parts(words, inside_of, byte: int, hist, copies: int, lane):
    """`_count_keys` into copy ``lane % copies`` (at most `SPLIT_COPIES`) of
    the copies at ``hist``, `PART_STRIDE` words apart, which are the pass's
    partial histograms: no fold (`hist_arrive` sums them, or a cut reads
    them at its ``stride``). Then the barrier."""
    byte_offset = (lane % copies) * (4 * PART_STRIDE)
    copy = Int32(fx.ptrtoint(hist)) + byte_offset
    _count_keys(words, inside_of, byte, copy)
    gpu.barrier()


def at_or_above(reach):
    """The first pass's keys: at or above ``reach`` (>= 1), nonzero halves."""
    below = splat(reach - 1)
    return lambda key_pair: sub_sat_u2(key_pair, below)


def within(low_bound, span):
    """The second pass's keys: in ``[low_bound, low_bound + span)`` (one high
    digit, ``low_bound`` >= 1), nonzero halves."""
    packed_low_bound = splat(low_bound)
    packed_span = splat(span)

    def inside(key_pair):
        # nonzero where key - low_bound, modulo 2^16, is below the span
        return sub_sat_u2(packed_span, sub2(key_pair, packed_low_bound))

    return inside


def high_pass(words, reach, hist, lane, tid):
    """The first radix pass: each key of ``words`` (held words or
    `PlaneSegments`) at or above ``reach`` (>= 1) into bin ``key >> 8``, the
    partial histograms of ``hist`` (a `RadixHist`)."""
    _count(words, at_or_above(reach), 1, hist, lane, tid)


def low_pass(words, low_bound, span, hist, lane, tid):
    """The second radix pass: each key in ``[low_bound, low_bound + span)``
    (within one high digit, ``low_bound`` >= 1) into bin ``key & 255``, the
    partial histograms of ``hist`` (a `RadixHist`)."""
    _count(words, within(low_bound, span), 0, hist, lane, tid)


def radix_digit_of_rank(hist, copies: int, need, lane, stride: int = 256):
    """From the 256 bins at ``hist`` (the sum of ``copies`` ``stride`` words
    apart, `_lane_bins`): (one wave-uniform word ``digit << 16 | need'``,
    the digit holding the ``need``-th largest counted key and ``need'``
    still to take within it; the bins' total, uniform)."""
    bin_counts = _lane_bins(hist, copies, lane, stride)
    total = _tree_sum(bin_counts)
    inclusive = wave_prefix_dpp(total)
    pick = _bin_of_rank(bin_counts, need - (inclusive - total), lane)
    last = wave_of(None) - 1
    got = Int32(intrinsic_lane_max(fx.Uint32(pick)))
    return got, uniform(readlane(inclusive, last))


def _bin_of_rank(bin_counts, need, lane):
    """The lane's word ``digit << 16 | need'`` of its bin holding the key
    ``need`` keys down from its top bin (``bin_counts`` its bins,
    `_lane_bins`', the top first), ``need'`` still to take within that bin;
    0 where its bins do not hold that key. Each bin picks its need and its j,
    the digit made off the j past the bins (`lane_top_digit`): no digit of
    a bin is held."""
    top_digit = lane_top_digit(lane)
    pick_need = Int32(0)
    # the top digit where no bin picks: the word's digit 0, the word 0
    pick_j = top_digit
    for j in range_constexpr(len(bin_counts)):
        here = (need > 0) & (bin_counts[j] >= need)
        pick_need = here.select(need, pick_need)
        pick_j = here.select(j, pick_j)
        need = need - bin_counts[j]
    return ((top_digit - pick_j) << 16) | pick_need


def high_byte_cut(
    hist, copies: int, reach, cap, lane, stride: int = 256, with_total: bool = False
):
    """(high_digit, high_need): the high digit of the token's cut and the keys
    still to take within it, from the first pass's bins at ``hist``
    (`radix_digit_of_rank`'s, copies ``stride`` words apart), whose keys are
    those at or above a reach at most the token's ``reach`` (each wave's
    block's, or every live key's): exact above reach's digit
    ``reach_digit``, the bins up to it possibly holding more. Where the
    ``cap``-th largest key lies above ``reach_digit``, its digit; else
    ``reach_digit``, which the second pass (from ``reach``) counts
    exactly. With ``with_total`` also return the number of keys counted
    in the first pass, an upper bound on the number in reach."""
    bin_counts = _lane_bins(hist, copies, lane, stride)
    total = _tree_sum(bin_counts)
    inclusive = wave_prefix_dpp(total)
    reach_digit = reach >> 8
    # bin j's digit is above reach_digit where j is below the margin
    reach_margin = lane_top_digit(lane) - reach_digit
    over = Int32(0)
    for j in range_constexpr(len(bin_counts)):
        over = over + (reach_margin > j).select(bin_counts[j], 0)
    pick = _bin_of_rank(bin_counts, cap - (inclusive - total), lane)
    got = Int32(intrinsic_lane_max(fx.Uint32(pick)))
    over = uniform(butterfly(over, wave_offsets()))
    beyond = cap < over
    high_digit = beyond.select((got >> 16) & 255, reach_digit)
    high_need = beyond.select(got & 0xFFFF, cap - over)
    if const_expr(with_total):
        last = wave_of(None) - 1
        return high_digit, high_need, uniform(readlane(inclusive, last))
    return high_digit, high_need


def low_byte_cut(high_digit, high_need, low_got, low_total, reach, cap):
    """(cut, need, low_digit, n) from the second pass over digit
    ``high_digit`` (`radix_digit_of_rank`'s ``low_got`` and ``low_total`` of
    ``high_need``, `high_byte_cut`'s): within it, the
    ``high_need``-th largest; none to take in it (``low_digit`` 255, the keys
    above it); or fewer than ``high_need`` in it, every key in reach
    (``low_digit`` -1, the cut reach). n the token's taken keys."""
    none = high_need == 0
    split = high_need <= low_total
    low_digit = none.select(255, split.select((low_got >> 16) & 255, -1))
    need = none.select(0, split.select(low_got & 0xFFFF, TAKE_ALL_AT_CUT))
    cut = split.select((high_digit << 8) | low_digit, reach)
    return cut, need, low_digit, split.select(cap, cap - high_need + low_total)


@traced
def _uniform_word_out(word, slot, lane):
    """A wave-uniform ``word`` (`CUT_WAVE`'s) into LDS ``slot`` from lane 0,
    for the CTA past its next barrier (`_uniform_word_in`)."""
    if lane == 0:
        fx.ptr_store(Int32(word), slot)


def _uniform_word_in(slot):
    """The word `_uniform_word_out` put into LDS ``slot``, read past the
    barrier: uniform (`ops.uniform`)."""
    return uniform(fx.ptr_load(slot))


@traced
def high_byte_cut_shared(
    hist, copies: int, reach, cap, cut_slots, wave, lane, stride: int = 256
):
    """`high_byte_cut` for the whole CTA: `CUT_WAVE` alone takes it, every
    thread reads it from the first of the LDS words ``cut_slots``
    (`NUM_CUT_SLOTS`) past a barrier. -> (high_digit, high_need), uniform."""
    if wave == CUT_WAVE:
        digit, need = high_byte_cut(hist, copies, reach, cap, lane, stride)
        _uniform_word_out((digit << 16) | need, cut_slots, lane)
    gpu.barrier()
    high_cut = _uniform_word_in(cut_slots)
    return high_cut >> 16, high_cut & 0xFFFF


@traced
def low_byte_cut_shared(
    hist, copies: int, high_cut, reach, cap, cut_slots, wave, lane, stride: int = 256
):
    """`low_byte_cut` for the whole CTA, from the second pass's bins at
    ``hist`` (`radix_digit_of_rank`'s) and `high_byte_cut_shared`'s
    ``high_cut``: `CUT_WAVE` alone takes it, every thread reads it from the
    second and third of the LDS words ``cut_slots`` past a barrier. -> (cut,
    need), uniform."""
    high_digit, high_need = high_cut
    if wave == CUT_WAVE:
        low_got, low_total = radix_digit_of_rank(hist, copies, high_need, lane, stride)
        cut, need, _, _ = low_byte_cut(
            high_digit, high_need, low_got, low_total, reach, cap
        )
        _uniform_word_out(cut, cut_slots + 1, lane)
        _uniform_word_out(need, cut_slots + 2, lane)
    gpu.barrier()
    return _uniform_word_in(cut_slots + 1), _uniform_word_in(cut_slots + 2)


def low_span(high_digit, reach):
    """(low_bound, span): the keys in reach of high digit ``high_digit``."""
    low_bound = fx.max(reach, high_digit << 8)
    return low_bound, ((high_digit + 1) << 8) - low_bound


def counts_above_and_at_cut(words, cut):
    """(keys above ``cut``, keys at it) of a thread's ``words``; ``cut`` >= 1.
    ``key_weights`` = 0 below, 1 at, 2 above: ``sum key_weights = at + 2
    above``, ``sum key_weights^2 = at + 4 above``. ``sum key_weights^2`` one
    ``udot2`` a word; on a target without dot2 (two dependent multiply-adds a
    word there) a half's own sum, one packed multiply-add a word, at most 4 a
    word, the halves added once."""
    has_dot2 = target.has_dot2()
    if const_expr(not has_dot2):
        assert 4 * len(words) < 2**16, len(words)
    below = splat(cut - 1)
    two = splat(Int32(2))
    sums = Int32(0)
    squares = Int32(0)
    for i in range_constexpr(len(words)):
        key_weights = umin2(sub_sat_u2(words[i], below), two)
        sums = sums + key_weights
        squares = (
            udot2(key_weights, key_weights, squares)
            if has_dot2
            else mad2v(key_weights, key_weights, squares)
        )
    if const_expr(not has_dot2):
        squares = lo_u(squares) + hi_u(squares)
    total = lo_u(sums) + hi_u(sums)
    above = (squares - total) >> 1
    return above, total - 2 * above


def _slot_address(ids, slot):
    """The LDS byte address of slot ``slot`` of a selection's ``ids``."""
    return Int32(fx.ptrtoint(ids)) + (slot << 2)


def _slot_offset(ids, slot, id_first):
    """`_slot_address` less the thread's first global id ``id_first``; held
    keys' (``id_first`` None), the address."""
    address = _slot_address(ids, slot)
    return address if id_first is None else address - id_first


def selected_id(ids, slot):
    """The global id in LDS slot ``slot`` of a selection's ``ids``: the
    slot's word is the id less the slot's LDS byte address
    (`write_selected_slots`)."""
    address = _slot_address(ids, slot)
    return lds_ld_i32(address) + address


class HeldEntries(NamedTuple):
    """A thread's held keys' slot entries, in key order: each key's global
    id and ``key << 16 | low`` (`write_selected_slots`' ``entries`` of a
    token's survivors)."""

    global_ids: list
    entries: list


class _LowQuads(NamedTuple):
    """A slot walk's low halves of the thread's plane keys: its low words
    from word ``offset`` of the token's low plane row ``row`` (a buffer
    resource of ``row_words`` words), a quad read where it holds a key above
    ``below`` (``splat(cut - 1)``) and past the row (0) elsewhere
    (`_low_quad`); ``issued`` the first `NUM_LOW_QUADS_AHEAD`, read as the
    walk begins."""

    row: object
    offset: object
    row_words: object
    below: object
    issued: tuple


def _low_quad(words, quad_idx: int, low_quads):
    """Quad ``quad_idx`` of the thread's low words (`_LowQuads`): read where
    a key of its four words of ``words`` is at or above the cut (their
    halves' max, one saturated subtract), else past the row. The quad's place
    among the thread's words is the load's scalar offset: every quad reads
    off the thread's one first word, none an offset of its own."""
    first = 4 * quad_idx
    key_max = umax2(
        umax2(words[first], words[first + 1]), umax2(words[first + 2], words[first + 3])
    )
    has_key = sub_sat_u2(key_max, low_quads.below) != 0
    offset = has_key.select(low_quads.offset, low_quads.row_words)
    return fx.Vector(
        bo.buffer_load(
            low_quads.row, offset, vec_width=4, dtype=T.i32, soffset_bytes=4 * first
        )
    )


def _walk_entries(entries, words, cut, id_first):
    """`write_selected_slots`' ``entries`` as its walk over ``words`` takes
    them: a low plane's quads of the keys at or above ``cut`` read from here,
    the first `NUM_LOW_QUADS_AHEAD` of them (`_LowQuads`); `HeldEntries` or
    None as they are."""
    if entries is None or isinstance(entries, HeldEntries):
        return entries
    low_plane, token_idx, plane_ids, vocab_start = entries
    low_quads = _LowQuads(
        plane_row(low_plane, token_idx, plane_ids),
        (id_first - vocab_start) >> 1,
        plane_ids >> 1,
        splat(cut - 1),
        (),
    )
    num_issued = min(NUM_LOW_QUADS_AHEAD, len(words) // 4)
    issued = tuple(_low_quad(words, quad, low_quads) for quad in range(num_issued))
    return low_quads._replace(issued=issued)


def _issued_quads(entries):
    """The low quads a walk over ``entries`` (`_walk_entries`') starts with."""
    return entries.issued if isinstance(entries, _LowQuads) else ()


def _issue_next_quad(entries, words, quads, quad_idx: int):
    """A walk's low ``quads`` once it is past quad ``quad_idx``: the quad
    `NUM_LOW_QUADS_AHEAD` on issued, where its words have one."""
    if (
        isinstance(entries, _LowQuads)
        and quad_idx + NUM_LOW_QUADS_AHEAD < len(words) // 4
    ):
        return (*quads, _low_quad(words, quad_idx + NUM_LOW_QUADS_AHEAD, entries))
    return quads


def _slot_entry(walk, key_idx: int):
    """The entry of the thread's key ``key_idx`` off ``walk`` = (its entries
    as the walk takes them (`_walk_entries`), its ``words``, the low quads
    issued, its first global id): ``key << 16 | low``, an even id's of the
    key word's and low word's low halves, an odd id's of their high halves;
    entries None, the key alone."""
    entries, words, quads, _ = walk
    if isinstance(entries, HeldEntries):
        return entries.entries[key_idx]
    if entries is None:
        key_pair = words[key_idx // 2]
        return lo_u(key_pair) if key_idx % 2 == 0 else hi_u(key_pair)
    halves = high_halves if key_idx % 2 == 1 else low_halves
    low_word = quads[key_idx // 8][(key_idx // 2) % 4]
    return halves(words[key_idx // 2], low_word)


def _id_word(walk, key_idx: int, slot_offset):
    """The slot word of the thread's key ``key_idx`` off ``walk``
    (`_slot_entry`'s): its global id less its slot's LDS byte address,
    ``slot_offset`` (`_slot_offset`) the address less the thread's first id
    -- a plane key's ``key_idx - slot_offset``; a held key's its global id
    less the address."""
    entries = walk[0]
    if isinstance(entries, HeldEntries):
        return entries.global_ids[key_idx] - slot_offset
    return Int32(key_idx) - slot_offset


def _entry_byte_offset(out):
    """A slot's entry's LDS byte address less its id word's, of the LDS
    slots ``out`` = (ids, entries)."""
    ids, entry_slots = out
    return Int32(fx.ptrtoint(entry_slots)) - Int32(fx.ptrtoint(ids))


def _store_at(slot_offset, entry_byte_offset, walk, key_idx: int):
    """Key ``key_idx``'s slot off ``walk``, ``slot_offset`` its LDS byte
    address less the thread's first global id (`_slot_offset`): its id word
    (`_id_word`) at the address, its entry (`_slot_entry`)
    ``entry_byte_offset`` past it."""
    id_first = walk[3]
    address = slot_offset if id_first is None else slot_offset + id_first
    lds_st_i32(address, _id_word(walk, key_idx, slot_offset))
    lds_st_i32(address + entry_byte_offset, _slot_entry(walk, key_idx))


@traced
def _write_keys_above(words, threshold, slot, out, walk_start):
    """Each key above ``threshold`` into the LDS slots ``out`` = (ids,
    entries) from ``slot``, in id order, off ``walk_start`` = (the entries as
    the walk takes them, the thread's first global id): the slot moves by
    both halves' 0 / 1 at once (the key capped at ``threshold`` + 1 less
    ``threshold``, saturated: one packed min and one packed subtract; then
    one dot product); past each quad of words, the next low quad in flight
    issued (`_issue_next_quad`).

    The slot is carried as its LDS byte address less the thread's first id
    (`_slot_offset`): a key's id word is its index less it, the index the
    subtract's constant operand, so the walk holds no id a key; the address
    is the thread's first id more, its entry's a constant past it (the
    store's offset field)."""
    entries, id_first = walk_start
    quads = _issued_quads(entries)
    slot_offset = _slot_offset(out[0], slot, id_first)
    entry_byte_offset = _entry_byte_offset(out)
    below = splat(threshold)
    # 16 bits: a threshold of 0xFFFF caps every key at 0, none taken
    past = splat(threshold + 1)
    fours = splat(Int32(4))
    for i in range_constexpr(len(words)):
        key_pair = words[i]
        took = sub_sat_u2(umin2(key_pair, past), below)
        if ballot(took != 0) != 0:
            low_taken = (took & 0xFFFF) != 0
            high_taken = fx.Uint32(took) > fx.Uint32(0xFFFF)
            walk = (entries, words, quads, id_first)
            if low_taken:
                _store_at(slot_offset, entry_byte_offset, walk, 2 * i)
            if high_taken:
                # past the low half's slot: its 0 / 1 times 4
                high_offset = udot2(took, Int32(4), slot_offset)
                _store_at(high_offset, entry_byte_offset, walk, 2 * i + 1)
            slot_offset = udot2(took, fours, slot_offset)
        if const_expr(i % 4 == 3):
            quads = _issue_next_quad(entries, words, quads, i // 4)


@traced
def _write_keys_above_and_quota_at(words, cut, quota, slot, out, walk_start):
    """The one thread whose keys at the cut the cut splits: each key above
    it, and the first ``quota`` at it (`_write_keys_above`'s
    ``walk_start``, its slot carried as `_write_keys_above` carries it)."""
    entries, id_first = walk_start
    quads = _issued_quads(entries)
    slot_offset = _slot_offset(out[0], slot, id_first)
    entry_byte_offset = _entry_byte_offset(out)
    for key_idx in range_constexpr(2 * len(words)):
        key_pair = words[key_idx // 2]
        key = lo_u(key_pair) if key_idx % 2 == 0 else hi_u(key_pair)
        tie = key == cut
        take = (key > cut) | (tie & (quota > 0))
        if take:
            walk = (entries, words, quads, id_first)
            _store_at(slot_offset, entry_byte_offset, walk, key_idx)
        slot_offset = slot_offset + 4 * _as_count(take)
        quota = quota - _as_count(tie)
        if const_expr(key_idx % 8 == 7):
            quads = _issue_next_quad(entries, words, quads, key_idx // 8)


@traced
def write_selected_slots(words, cut, need, selection_context, entries, split=None):
    """This CTA's keys among the token's n largest -- above ``cut``, or at it
    while fewer than ``need`` equal keys come first -- into LDS slots in id
    order: global ids in ``lds.ids`` (each less its slot's LDS byte address,
    read by `selected_id`), entries in ``lds.entries``
    (`q_sample_device.selected_entry`); the slots are this CTA's, from 0.
    ``entries``: of held keys, `HeldEntries` (``id_first`` None). Of plane
    keys (`plane_words`', the thread's first global id ``id_first``), a
    consumer takes their low halves at one of two points, its token's low
    plane ``(low_plane, token_idx, plane_ids, vocab_start)`` handed to that
    one: here, the low words read past the block scan's barrier as the walk
    begins (`_walk_entries`), each entry ``key << 16 | low`` (split; the
    survivors form's rows, a segment a trip); or past the selection,
    ``entries`` None and each entry the key alone, its low read by
    `selected_entry` (``low_plane_context``; fused: a CTA a token, where the
    batch fills the GPU its CU's other CTA covers that read's wait, and the
    walk's wider read and per-key merge would only add work; across ranks:
    that kernel holds its arguments from its entry up to the SGPR budget, and
    the low plane's row held through the walk moves LLVM's spill choice). A
    pass whose entries nothing reads takes None too. ``split``: a split token's
    (``publish_counts``, num_units, this unit), its units' counts above the
    cut and at it in ``lds.unit_counts`` (`unit_counts_out`), the units
    before this one its bases: ``publish_counts()`` writes them in the LDS
    phase of the CTA's own scans, one barrier for both; a ``publish_counts``
    of None, the caller wrote them ahead (past a barrier). ``split`` None:
    the token's only CTA. -> (its count, its first slot in the token,
    `unit_counts_before` or None). Ends with the barrier."""
    lane, wave, lds, id_first = selection_context
    above, ties = counts_above_and_at_cut(words, cut)
    publish = None
    if const_expr(split is not None):
        publish, num_units, unit = split
    (above_prefix, above_total), (ties_prefix, ties_total) = _block_excl_scans(
        [above, ties], lane, wave, lds.scan.ptr, publish
    )
    walk_entries = _walk_entries(entries, words, cut, id_first)
    above_total = uniform(above_total)
    ties_total = uniform(ties_total)
    before = None
    above_base, ties_base = Int32(0), Int32(0)
    if const_expr(split is not None):
        before = unit_counts_before(lds.unit_counts.ptr, num_units, lane)
        (above_base, ties_base), _ = unit_first(before, unit, need)
    first = above_base + fx.min(ties_base, need)
    ties_before = ties_base + ties_prefix
    slot = above_base + above_prefix + fx.min(ties_before, need) - first
    quota = need - ties_before
    out = (lds.ids.ptr, lds.entries.ptr)
    _write_thread_keys(words, cut, quota, ties, slot, out, (walk_entries, id_first))
    gpu.barrier()
    taken = above_total + fx.min(ties_base + ties_total, need) - fx.min(ties_base, need)
    return taken, first, before


@traced
def _write_thread_keys(words, cut, quota, ties, slot, out, walk_start):
    """A thread's taken keys (above ``cut``, and the first ``quota`` of its
    ``ties`` at it) into the LDS slots ``out`` from ``slot``
    (`_write_keys_above`'s ``walk_start``)."""
    if (quota > 0) & (quota < ties):
        _write_keys_above_and_quota_at(words, cut, quota, slot, out, walk_start)
    else:
        # all its keys at the cut taken, or none
        threshold = (quota >= ties).select(cut - 1, cut)
        _write_keys_above(words, threshold, slot, out, walk_start)


@traced
def _write_selected_segments(keys, cut, need, selection_context, entries):
    """`write_selected_slots` of a token's only CTA over its `PlaneSegments`
    ``keys`` (``entries`` a low plane or None), a segment a trip in id order:
    its counts one block scan, its low words read past it, the segments
    before it (the trips' carried counts above and at the cut) their slots'
    base. -> n."""
    assert not isinstance(entries, HeldEntries), "segments are plane keys"
    lane, wave, lds, id_first = selection_context
    out = (lds.ids.ptr, lds.entries.ptr)
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    trips = num_segments(keys)
    stride = segment_ids(keys)
    for segment, bases in range(0, fx.Int64(trips), 1, init=[Int32(0), Int32(0)]):
        words = segment_words(keys, Int32(segment))
        segment_first = id_first + Int32(segment) * stride
        above, ties = counts_above_and_at_cut(words, cut)
        (above_prefix, above_total), (ties_prefix, ties_total) = _block_excl_scans(
            [above, ties], lane, wave, lds.scan.ptr
        )
        walk_entries = _walk_entries(entries, words, cut, segment_first)
        ties_before = bases[1] + ties_prefix
        slot = bases[0] + above_prefix + fx.min(ties_before, need)
        _write_thread_keys(
            words,
            cut,
            need - ties_before,
            ties,
            slot,
            out,
            (walk_entries, segment_first),
        )
        # the scans' words read before the next segment's
        gpu.barrier()
        counted = yield [
            bases[0] + uniform(above_total),
            bases[1] + uniform(ties_total),
        ]
    # A loop's results come out as plain values: typed again.
    above, ties = (Int32(count) for count in counted)
    return above + fx.min(ties, need)


@traced
def radix_cut(words, reach, cap, hist, lane, tid):
    """(cut, need) of the ``n = min(cap, keys in reach)`` largest keys of the
    CTA's token in ``words`` (held words or `PlaneSegments`): the keys above
    the cut and the first ``need`` at it (`low_byte_cut`), the first pass
    already counted into ``hist`` (a `RadixHist`; `high_pass`, under each
    wave's reach, at most ``reach``). Skip the second pass when every key
    the first pass counted fits within the cap."""
    high_digit, high_need, counted = high_byte_cut(
        hist.partial_hists, PARTS, reach, cap, lane, with_total=True
    )
    cut = reach
    need = Int32(TAKE_ALL_AT_CUT)
    if counted > cap:
        low_bound, span = low_span(high_digit, reach)
        low_pass(words, low_bound, span, hist, lane, tid)
        low_got, low_total = radix_digit_of_rank(
            hist.partial_hists, PARTS, high_need, lane
        )
        cut, need, _, _ = low_byte_cut(
            high_digit, high_need, low_got, low_total, reach, cap
        )
    return cut, need


@traced
def select_top_n(words, reach, cap, hist, selection_context, entries):
    """The ``n = min(cap, keys in reach)`` largest keys of the CTA's token
    (equal keys lowest id first) into LDS slots ``0 .. n`` in id order, each
    its global id and entry off ``entries`` (`write_selected_slots`; a
    token's `PlaneSegments` a segment at a time,
    `_write_selected_segments`), past `radix_cut`. -> n."""
    lane = selection_context[0]
    tid = (selection_context[1] << _wave_shift()) + lane
    cut, need = radix_cut(words, reach, cap, hist, lane, tid)
    if const_expr(isinstance(words, PlaneSegments)):
        taken = _write_selected_segments(words, cut, need, selection_context, entries)
    else:
        taken, _, _ = write_selected_slots(words, cut, need, selection_context, entries)
    return taken


# ---- a token split over units -----------------------------------------------


def _bin_count(hist, copies: int, tid, stride: int = 256):
    """Bin ``tid`` (< 256) of LDS ``hist``, its ``copies`` ``stride`` words
    apart summed."""
    count = fx.ptr_load(hist + tid)
    for copy in range_constexpr(1, copies):
        count = count + fx.ptr_load(hist + (copy * stride + tid))
    return count


@traced
def hist_arrive(hist, copies: int, dst, unit, tid, stride: int = 256):
    """The 256 bins at LDS ``hist`` (`_bin_count`, copies ``stride`` words
    apart) as arrival-count words (`arrive_add`), unit ``unit``'s of the
    pass's words at the device address ``dst`` (`ARRIVAL_PASS_WORDS`), each
    word its unit's alone, so it says itself when it is in -- nothing to
    drain before the readers' wait (`arrived_unit_hists`)."""
    if tid < 256:
        count = _bin_count(hist, copies, tid, stride)
        arrive_add(word(dst + Int64(unit * 256 + tid) * Int64(4)), count)


def _unit_bins(src, pass_offset, unit, lane):
    """The reader of unit ``unit``'s `hist_arrive` words of the pass from
    word ``pass_offset`` of the resource ``src``, lane l its `bins_per_lane`
    bins b l .., read at device scope."""
    offset = pass_offset + unit * 256 + bins_per_lane() * lane

    def load_bins():
        device = target.cache_policy(target.CachePolicy.DEVICE)
        return _buffer_bins(src, offset, cache_modifier=device)

    return load_bins


def _keep_unit_hist(arrival_words, kept, sums, unit, lane):
    """Unit ``unit``'s arrived words' counts into its histogram at LDS
    ``kept`` (`kept_unit_hists`) and added into the token's at LDS ``sums``
    (integer adds, any order)."""
    num_lane_bins = bins_per_lane()
    counts = [count_of(arrival_words[lane_bin]) for lane_bin in range(num_lane_bins)]
    fx.ptr_store(
        fx.Vector.from_elements(counts, Int32),
        kept + (unit * 256 + num_lane_bins * lane),
    )
    for lane_bin in range_constexpr(num_lane_bins):
        lds_add(sums + (num_lane_bins * lane + lane_bin), counts[lane_bin])


@traced
def arrived_unit_hists(
    src, pass_offset, num_units, kept, sums, lane, wave, unit_claims=None
):
    """The token's ``num_units`` units' `hist_arrive` words of the pass from
    word ``pass_offset`` of the resource ``src`` once each is in, a wave a
    unit (`_unit_bins`): their counts into the unit's histogram at LDS
    ``kept`` and added into the token's histogram at LDS ``sums`` (zero
    before; `_keep_unit_hist`). Then the barrier.

    With ``unit_claims`` (``(claims, launch_tag, rescue_units_word)``: the
    units' claim words at device address ``claims``, `queue.claim_unit`'s
    with the tag ``launch_tag``): a unit's wave reads its claim with its
    words' first read, and where they are short of their arrival and no CTA
    holds the unit, sets the unit's bit of the LDS word
    ``rescue_units_word`` (zero before) and keeps nothing: the caller claims
    it, then waits on it again
    (`arrived_rescued_hists`). A wave waits only on a unit some running CTA
    holds."""
    if wave < num_units:
        load_bins = _unit_bins(src, pass_offset, wave, lane)
        # Each word has one producer: the unit.
        needs = (1,) * bins_per_lane()
        if const_expr(unit_claims is None):
            _keep_unit_hist(wait_arrived(load_bins, needs), kept, sums, wave, lane)
        else:
            claims, launch_tag, rescue_units_word = unit_claims
            arrival_words = load_bins()
            claim = ld_dev(claims, wave * 2, 2)
            keeps_unit = Int32(1)
            if ballot(short_of(arrival_words, needs)) != 0:
                tag_low, tag_high = i64_words(Int64(launch_tag))
                if ballot(is_unheld(claim, tag_low, tag_high)) != 0:
                    keeps_unit = Int32(0)
                    if lane == 0:
                        lds_add(rescue_units_word, Int32(1) << wave)
                else:
                    arrival_words = wait_arrived(load_bins, needs)
            if keeps_unit != 0:
                _keep_unit_hist(arrival_words, kept, sums, wave, lane)
    gpu.barrier()


@traced
def arrived_rescued_hists(src, rescue_units, kept, sums, lane, wave):
    """`arrived_unit_hists`' first pass of the units of the mask
    ``rescue_units`` alone, each held now: the waits it left to the caller.
    Then the barrier."""
    if ((rescue_units >> wave) & 1) != 0:
        load_bins = _unit_bins(src, 0, wave, lane)
        needs = (1,) * bins_per_lane()
        _keep_unit_hist(wait_arrived(load_bins, needs), kept, sums, wave, lane)
    gpu.barrier()


def _buffer_bins(src, offset, **kwargs):
    """The `bins_per_lane` words from word ``offset`` of the buffer resource
    ``src``, a quad a load."""
    quads = [
        fx.Vector(
            bo.buffer_load(
                src,
                offset if quad == 0 else offset + 4 * quad,
                vec_width=4,
                dtype=T.i32,
                **kwargs,
            )
        )
        for quad in range(bins_per_lane() // 4)
    ]
    if len(quads) == 1:
        return quads[0]
    return fx.Vector.from_elements(
        [quad_words[element] for quad_words in quads for element in range(4)], Int32
    )


@traced
def clear_arrival_words(src, passes: int, num_units, lane, wave):
    """The token's ``num_units`` units' `hist_arrive` words of its ``passes``
    passes (resource ``src``, `ARRIVAL_PASS_WORDS` a pass) back to zero
    (`zero_quad`), a wave a unit, by the token's last CTA to finish, every
    holder past its reads of them (`arrived_unit_hists`)."""
    if wave < num_units:
        num_lane_bins = bins_per_lane()
        offset = wave * 256 + num_lane_bins * lane
        for pass_idx in range_constexpr(passes):
            for quad in range_constexpr(num_lane_bins // 4):
                zero_quad(src, pass_idx * ARRIVAL_PASS_WORDS + 4 * quad + offset)


def kept_unit_hists(kept, lane):
    """`unit_counts_out`' reader of the units' histograms `arrived_unit_hists`
    kept at LDS ``kept`` (the first pass's, then the second's, `MAX_UNITS`
    histograms of 256 words each)."""

    def read_bins(pass_idx: int, unit):
        return _lds_bins(
            kept + (pass_idx * MAX_UNITS * 256 + bins_per_lane() * lane), unit * 256
        )

    return read_bins


@traced
def unit_counts_out(read_bins, num_units, cut_info, unit_counts, lane, wave):
    """Each unit's keys above the cut and at it, a wave a unit (at most
    `MAX_UNITS`, at most the `cta_waves`), from its histograms
    (``read_bins(pass, unit)``: lane l's `bins_per_lane` bins from b l), into
    LDS ``unit_counts`` words u and `MAX_UNITS` + u (`low_byte_cut`'s
    low_digit -1: every key of digit high_digit counted above), for the
    caller's barrier."""
    high_digit, low_digit = cut_info
    num_lane_bins = bins_per_lane()
    if wave < num_units:
        high_bins = read_bins(0, wave)
        low_bins = read_bins(1, wave)
        above = Int32(0)
        tie = Int32(0)
        for j in range_constexpr(num_lane_bins):
            digit = num_lane_bins * lane + j
            above = (
                above
                + (digit > high_digit).select(high_bins[j], 0)
                + (digit > low_digit).select(low_bins[j], 0)
            )
            tie = tie + (digit == low_digit).select(low_bins[j], 0)
        above = butterfly(above, wave_offsets())
        tie = butterfly(tie, wave_offsets())
        if lane == 0:
            fx.ptr_store(above, unit_counts + wave)
            fx.ptr_store(tie, unit_counts + (MAX_UNITS + wave))


def _lanes_before(address, num_words, lane):
    """Lane l's sum of the LDS words ``address`` .. ``address + l``
    (exclusive) of the first ``num_words`` (at most `MAX_UNITS`), lanes from
    ``num_words`` on the total: a word a lane, one scan of the wave
    (`ops.wave_prefix_dpp`)."""
    lane_word = (lane < num_words).select(
        fx.ptr_load(address + fx.min(lane, MAX_UNITS - 1)), 0
    )
    return wave_prefix_dpp(lane_word) - lane_word


def unit_counts_before(unit_counts, num_units, lane):
    """Lane u's (keys above the cut, keys at it) on the units before u
    (`unit_counts_out`' words at LDS ``unit_counts``), lanes from
    ``num_units`` on the token's."""
    return (
        _lanes_before(unit_counts, num_units, lane),
        _lanes_before(unit_counts + MAX_UNITS, num_units, lane),
    )


def unit_first(before, unit, need):
    """(keys above the cut, keys at it) on the units before ``unit`` (wave
    uniform; ``before``: `unit_counts_before`), and so the unit's first slot
    of the token."""
    above_base, ties_base = (readlane(counts, unit) for counts in before)
    return (above_base, ties_base), above_base + fx.min(ties_base, need)


def _wave_offset(address, wave, lane):
    """(the sum of the waves' LDS words ``address`` .. ``address + wave``
    (exclusive), their total), wave uniform: on a wave64 one scan over twice
    the `cta_waves` lanes (`_lanes_before`), the total in lane `cta_waves`;
    on a wave32, whose waves fill its lanes, the total off its last lane."""
    waves = cta_waves()
    if 2 * waves <= wave_of(None):
        before = _lanes_before(address, waves, lane)
        offset = readlane(before, wave)
        return offset, readlane(before, waves)
    wave_total = fx.ptr_load(address + lane)
    inclusive = wave_prefix_dpp(wave_total)
    offset = readlane(inclusive - wave_total, wave)
    return offset, readlane(inclusive, waves - 1)


@traced
def _block_excl_scans(values, lane, wave, buffer, publish=None):
    """`ops.block_excl_scans` over the `cta_waves` waves at once, one
    barrier for all (``buffer``: ``len(values)`` x the waves words, read
    nowhere before it), a wave's offset and the total read off one scan of
    the waves' totals (`_wave_offset`). ``publish()``: the caller's own LDS
    stores, issued before that barrier and read past it."""
    waves = cta_waves()
    inclusive = [wave_prefix_dpp(value) for value in values]
    if lane == wave_of(None) - 1:
        for i in range_constexpr(len(values)):
            fx.ptr_store(inclusive[i], buffer + (i * waves + wave))
    if const_expr(publish is not None):
        publish()
    gpu.barrier()
    scans = []
    for i in range_constexpr(len(values)):
        offset, total = _wave_offset(buffer + i * waves, wave, lane)
        scans.append((inclusive[i] - values[i] + offset, total))
    return scans
