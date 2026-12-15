# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The selection `q_select_and_sample` runs over one CTA's
share of a token's 16-bit keys: the token's n largest keys within reach, equal
keys lowest id first, into LDS slots in id order (`select_top_n`).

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
   in reach.
3. `write_selected_slots`: each thread's keys above the cut and at it
   (`counts_above_and_at_cut`: two packed sums, of ``key_weights`` and of ``key_weights^2``, ``key_weights = min(key +
   1 - cut, 2)``), one block scan, then one walk writing the taken keys at
   their slots. A thread whose keys at the cut are all taken (or none) takes
   the keys above one threshold; the one thread whose ties the cut splits
   walks key by key.

A thread's keys of a token too many to hold come as `PlaneSegments`: each
pass loops over the segments, loading one a trip (none held), and the walk
takes them in id order, a block scan each (`_write_selected_segments`).

Each pass counts into a histogram copy a lane, the copies then folded: equal
keys across a wave add to distinct banks. A split launch's unit counts
straight into at most `SPLIT_COPIES` copies (`count_parts`) and sums them as it
hands them over: no fold.

A token split over units -- each TP rank's shards -- runs the passes a unit a
CTA; a pass over the token's units takes `MAX_UNITS` of them at a time, as
many times as the build's ``max_units`` holds. Each unit's histograms land
in a ``[tp_size, num_tokens, num_plane_shards, UNIT_HIST_WORDS]`` buffer; summed over the
units by integer adds (any order), they give the
token's cut, and each unit's counts above and at the cut give its first slot
(`unit_first`). Units that meet inside one launch hand the histograms over as
arrival-count words in a buffer of their own, zero between launches
(`hist_arrive`, `arrived_unit_hists`: each word says itself when it is in, kept in
LDS for the counts (`kept_unit_hists`) and added into the token's sum as it comes
in), the token's last unit zeroing them (`clear_arrival_words`); units across TP
ranks store the histograms into every rank's sample peer buffer (`hist_out`, an
overwrite; `markov_sample_across_ranks`) and read them again once flagged
(`summed_hist`, `global_unit_hists`). A sum over the units or the waves is a word
a lane and one scan, `scan_chunk` words a scan (`_chunks_before`,
`_wave_offset`).

Every wave-sized step takes the target's wave (`cta_waves`, `max_copies`,
`_bins_a_lane`, `scan_chunk`): 64 lanes on gfx9, 32 on gfx12; ``THREADS``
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
    UNIT_HIST_WORDS,
)
from atom.mono.device import target
from atom.mono.device.arrival_count import (
    arrive_add,
    count_of,
    wait_arrived,
    zero_quad,
)
from atom.mono.device.halves import (
    hi_u,
    lo_u,
    mad2v,
    splat,
    sub2,
    sub_sat_u2,
    udot2,
    umin2,
)
from atom.mono.device.lane_max import lane_max
from atom.mono.device.ops import (
    CM_DEV,
    ballot,
    butterfly,
    byte_perm,
    pin_s,
    pin_v,
    readlane,
    rsrc,
    traced,
    uniform,
    wave_incl_scan,
    wave_of,
    wave_offsets,
    wave_prefix_dpp,
)
from atom.mono.device.pointers import lds_ptr, lds_st_i32
from atom.mono.device.queue import word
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


def cta_waves() -> int:
    """A CTA's waves on the target: 16 of 64 lanes, 32 of 32."""
    return THREADS // wave_of(None)


def max_copies() -> int:
    """The most histogram copies a pass counts into: a copy a lane."""
    return wave_of(None)


def _bins_a_lane() -> int:
    """A lane's bins of a 256-bin histogram read across a wave: 4 on a
    wave64, 8 on a wave32."""
    return 256 // wave_of(None)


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


def keys_per_thread(plane_ids: int) -> int:
    """A thread's keys for ``plane_ids`` ids of a CTA: a multiple of 8 (whole
    16-byte loads)."""
    num_keys = -(-plane_ids // (8 * THREADS)) * 8
    assert num_keys <= MAX_KEYS, plane_ids
    return num_keys


def plane_words(plane, token_idx, plane_ids, first, num_keys: int, tid):
    """Thread ``tid``'s ``num_keys`` ids of the token's plane from its id
    ``first`` (even), two a word; ids past the token read 0."""
    plane_rsrc = rsrc(plane + Int64(token_idx) * Int64(plane_ids) * 2, plane_ids * 2)
    offset = (first >> 1) + (num_keys // 2) * tid
    words = []
    for quad in range_constexpr(num_keys // 8):
        quad_words = fx.Vector(
            bo.buffer_load(plane_rsrc, offset + 4 * quad, vec_width=4, dtype=T.i32)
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


def _lds4(ptr, offset):
    quad_words = fx.Vector(
        fx.ptr_load(ptr + offset, result_type=fx.Vector.make_type(4, Int32))
    )
    return [quad_words[element] for element in range(4)]


def _lds_bins(ptr, offset):
    """The `_bins_a_lane` words from LDS word ``offset`` of ``ptr``, a quad a
    load."""
    words = []
    for quad in range(_bins_a_lane() // 4):
        words += _lds4(ptr, offset if quad == 0 else offset + 4 * quad)
    return words


def _lane_bins(hist, copies: int, lane):
    """Lane ``lane``'s bins of the 256 at ``hist`` (the sum of ``copies`` 256
    words apart), the top first: digits ``255 - bins_per_lane lane - j``,
    bins_per_lane the `_bins_a_lane`."""
    bins_per_lane = _bins_a_lane()
    bins = _lds_bins(hist, 256 - bins_per_lane - bins_per_lane * lane)
    for copy in range_constexpr(1, copies):
        bins = [
            bin_sum + copy_bin
            for bin_sum, copy_bin in zip(
                bins,
                _lds_bins(
                    hist, copy * 256 + (256 - bins_per_lane) - bins_per_lane * lane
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


def _add(ptr, value):
    fx.llvm.atomic_add(ptr, value, syncscope="workgroup")


def _as_count(predicate):
    return predicate.select(Int32(1), Int32(0))


@traced
def _count_keys(words, inside_of, byte: int, copy):
    """Each key whose half of ``inside_of(word)`` is nonzero into bin ``byte``
    of the key (0 its low byte) of the histogram copy at LDS byte address
    ``copy`` (pinned).

    A key's add is one byte select (``v_perm_b32``) and one address op from
    the copy: its byte address, the selectors, 0 and 1 are held in registers
    (pinned), where LLVM would rebuild each at every use."""
    selectors = [pin_s(Int32(0x0C0C0C00 | (byte + 2 * half))) for half in range(2)]
    zero = pin_v(Int32(0))
    one = pin_v(Int32(1))
    for i in range_constexpr(len(words)):
        key_pair = words[i]
        inside = inside_of(key_pair)
        if ballot(inside != 0) != 0:
            if (inside & 0xFFFF) != zero:
                _add(
                    lds_ptr(copy + (byte_perm(zero, key_pair, selectors[0]) << 2)), one
                )
            if fx.Uint32(inside) > fx.Uint32(0xFFFF):
                _add(
                    lds_ptr(copy + (byte_perm(zero, key_pair, selectors[1]) << 2)), one
                )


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
    copy = pin_v(
        Int32(fx.ptrtoint(base)) + _lane_copy(lane, copies) * (4 * COPY_STRIDE)
    )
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
    partial histograms: no fold (`hist_arrive` sums them). Then the
    barrier."""
    byte_offset = (lane % copies) * (4 * PART_STRIDE)
    copy = pin_v(Int32(fx.ptrtoint(hist)) + byte_offset)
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


def radix_digit_of_rank(hist, copies: int, need, lane):
    """From the 256 bins at ``hist`` (the sum of ``copies`` 256 words apart):
    (one wave-uniform word ``digit << 16 | need'``, the digit holding the
    ``need``-th largest counted key and ``need'`` still to take within it;
    the bins' total, uniform)."""
    bin_counts = _lane_bins(hist, copies, lane)
    bins_per_lane = len(bin_counts)
    total = _tree_sum(bin_counts)
    inclusive = wave_prefix_dpp(total)
    above = inclusive - total
    pick = Int32(0)
    for j in range_constexpr(bins_per_lane):
        here = (above < need) & (above + bin_counts[j] >= need)
        word = ((255 - bins_per_lane * lane - j) << 16) | (need - above)
        pick = here.select(word, pick)
        above = above + bin_counts[j]
    last = wave_of(None) - 1
    return Int32(lane_max(fx.Uint32(pick))), uniform(readlane(inclusive, last))


def high_byte_cut(hist, copies: int, reach, cap, lane):
    """(high_digit, high_need): the high digit of the token's cut and the keys
    still to take within it, from the first pass's bins at ``hist``
    (`radix_digit_of_rank`'s), whose keys are those at or above each wave's
    reach -- its block's, at most the
    token's ``reach``: exact above reach's digit ``reach_digit``,
    ``reach_digit``'s bin possibly holding more. Where the ``cap``-th largest
    key lies above ``reach_digit``, its digit; else ``reach_digit``, which
    the second pass (from ``reach``) counts exactly."""
    bin_counts = _lane_bins(hist, copies, lane)
    bins_per_lane = len(bin_counts)
    total = _tree_sum(bin_counts)
    inclusive = wave_prefix_dpp(total)
    above = inclusive - total
    reach_digit = reach >> 8
    pick = Int32(0)
    over = Int32(0)
    for j in range_constexpr(bins_per_lane):
        digit = 255 - bins_per_lane * lane - j
        here = (above < cap) & (above + bin_counts[j] >= cap)
        pick = here.select((digit << 16) | (cap - above), pick)
        over = over + (digit > reach_digit).select(bin_counts[j], 0)
        above = above + bin_counts[j]
    got = Int32(lane_max(fx.Uint32(pick)))
    over = uniform(butterfly(over, wave_offsets()))
    beyond = cap < over
    high_digit = beyond.select((got >> 16) & 255, reach_digit)
    return high_digit, beyond.select(got & 0xFFFF, cap - over)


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
    has_dot2 = target.has_dot2_u32_u16()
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


def _store(slot, global_id, key, ids, keys):
    fx.ptr_store(global_id, ids + slot)
    fx.ptr_store(key, keys + slot)


def _store_at(address, key_byte_offset, global_id, key):
    lds_st_i32(address, global_id)
    lds_st_i32(address + key_byte_offset, key)


@traced
def _write_keys_above(words, threshold, slot, out, id_first):
    """Each key above ``threshold`` into the LDS slots ``out`` = (ids, keys)
    from ``slot``, in id order: the slot moves by both halves' 0 / 1 at once
    (one packed min, one dot product).

    The slot is carried as its id's LDS byte address, its key's a constant
    past it (the store's offset field): a key's store spends no address op."""
    ids, keys = out
    slot_address = Int32(fx.ptrtoint(ids)) + (slot << 2)
    key_byte_offset = Int32(fx.ptrtoint(keys)) - Int32(fx.ptrtoint(ids))
    below = splat(threshold)
    zero = pin_v(Int32(0))
    low_mask = pin_s(Int32(0xFFFF))
    # a bound LLVM cannot see: it turns a min with 1 into compares
    bound = pin_v(splat(Int32(1)))
    fours = pin_s(splat(Int32(4)))
    for i in range_constexpr(len(words)):
        key_pair = words[i]
        take = sub_sat_u2(key_pair, below)
        if ballot(take != 0) != 0:
            low_taken = (take & 0xFFFF) != zero
            high_taken = fx.Uint32(take) > fx.Uint32(low_mask)
            took = umin2(take, bound)
            if low_taken:
                _store_at(
                    slot_address, key_byte_offset, id_first + 2 * i, lo_u(key_pair)
                )
            if high_taken:
                # past the low half's slot: its 0 / 1 times 4
                high_address = udot2(took, Int32(4), slot_address)
                _store_at(
                    high_address,
                    key_byte_offset,
                    id_first + (2 * i + 1),
                    hi_u(key_pair),
                )
            slot_address = udot2(took, fours, slot_address)


@traced
def _write_keys_above_and_quota_at(words, cut, quota, slot, out, id_first):
    """The one thread whose keys at the cut the cut splits: each key above
    it, and the first ``quota`` at it."""
    ids, keys = out
    for key_idx in range_constexpr(2 * len(words)):
        key_pair = words[key_idx // 2]
        key = lo_u(key_pair) if key_idx % 2 == 0 else hi_u(key_pair)
        tie = key == cut
        take = (key > cut) | (tie & (quota > 0))
        if take:
            _store(slot, id_first + key_idx, key, ids, keys)
        slot = slot + _as_count(take)
        quota = quota - _as_count(tie)


@traced
def write_selected_slots(words, cut, need, selection_context, split=None):
    """This CTA's keys among the token's n largest -- above ``cut``, or at it
    while fewer than ``need`` equal keys come first -- into LDS slots in id
    order: global ids (the thread's first ``id_first``) in ``lds.ids``, keys
    in ``lds.keys``; the slots are this CTA's, from 0. ``split``: a split
    token's (``read_bins``, num_units, (high_digit, low_digit), this unit, the
    build's max_units), its units' counts above the cut and at it
    (`unit_counts_out`) taken in the LDS phase of the CTA's own scans, one
    barrier for both, and the units before this one its bases; None: the
    token's only CTA. -> (its count, its first slot in the token,
    `unit_counts_before` or None). Ends with the barrier. ``mark(k)``: a
    timeline point (4 counted, 5 walked)."""
    lane, wave, lds, id_first, mark = selection_context
    above, ties = counts_above_and_at_cut(words, cut)
    publish = None
    if const_expr(split is not None):
        read_bins, num_units, cut_info, unit, max_units = split

        def publish():
            unit_counts_out(
                read_bins, num_units, cut_info, lds.cnt.ptr, lane, wave, max_units
            )

    (above_prefix, above_total), (ties_prefix, ties_total) = _block_excl_scans(
        [above, ties], lane, wave, lds.scan.ptr, publish
    )
    above_total = uniform(above_total)
    ties_total = uniform(ties_total)
    before = None
    above_base, ties_base = Int32(0), Int32(0)
    if const_expr(split is not None):
        before = unit_counts_before(lds.cnt.ptr, num_units, lane, max_units)
        (above_base, ties_base), _ = unit_first(before, unit, need)
    mark(4)
    first = above_base + fx.min(ties_base, need)
    ties_before = ties_base + ties_prefix
    slot = above_base + above_prefix + fx.min(ties_before, need) - first
    quota = need - ties_before
    out = (lds.ids.ptr, lds.keys.ptr)
    _write_thread_keys(words, cut, quota, ties, slot, out, id_first)
    gpu.barrier()
    mark(5)
    taken = above_total + fx.min(ties_base + ties_total, need) - fx.min(ties_base, need)
    return taken, first, before


@traced
def _write_thread_keys(words, cut, quota, ties, slot, out, id_first):
    """A thread's taken keys (above ``cut``, and the first ``quota`` of its
    ``ties`` at it) into the LDS slots ``out`` from ``slot``."""
    if (quota > 0) & (quota < ties):
        _write_keys_above_and_quota_at(words, cut, quota, slot, out, id_first)
    else:
        # all its keys at the cut taken, or none
        threshold = (quota >= ties).select(cut - 1, cut)
        _write_keys_above(words, threshold, slot, out, id_first)


@traced
def _write_selected_segments(keys, cut, need, selection_context):
    """`write_selected_slots` of a token's only CTA over its `PlaneSegments`
    ``keys``, a segment a trip in id order: a segment's counts one block
    scan, the segments before it (the trips' carried counts above and at the
    cut) their slots' base. -> n."""
    lane, wave, lds, id_first, mark = selection_context
    out = (lds.ids.ptr, lds.keys.ptr)
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    trips = num_segments(keys)
    stride = segment_ids(keys)
    for segment, bases in range(0, fx.Int64(trips), 1, init=[Int32(0), Int32(0)]):
        words = segment_words(keys, Int32(segment))
        above, ties = counts_above_and_at_cut(words, cut)
        (above_prefix, above_total), (ties_prefix, ties_total) = _block_excl_scans(
            [above, ties], lane, wave, lds.scan.ptr
        )
        ties_before = bases[1] + ties_prefix
        slot = bases[0] + above_prefix + fx.min(ties_before, need)
        segment_first = id_first + Int32(segment) * stride
        _write_thread_keys(
            words, cut, need - ties_before, ties, slot, out, segment_first
        )
        # the scans' words read before the next segment's
        gpu.barrier()
        counted = yield [
            bases[0] + uniform(above_total),
            bases[1] + uniform(ties_total),
        ]
    mark(4)
    mark(5)
    # A loop's results come out as plain values: typed again.
    above, ties = (Int32(count) for count in counted)
    return above + fx.min(ties, need)


@traced
def select_top_n(words, reach, cap, hist, selection_context):
    """The ``n = min(cap, keys in reach)`` largest keys of the CTA's token
    (equal keys lowest id first) into LDS slots ``0 .. n`` in id order
    (`write_selected_slots`; a token's `PlaneSegments` a segment at a time,
    `_write_selected_segments`), the first pass already counted into
    ``hist`` (a `RadixHist`; `high_pass`, under each wave's reach, at most
    ``reach``). -> n."""
    lane, mark = selection_context[0], selection_context[4]
    tid = (selection_context[1] << _wave_shift()) + lane
    high_digit, high_need = high_byte_cut(hist.partial_hists, PARTS, reach, cap, lane)
    mark(2)
    low_bound, span = low_span(high_digit, reach)
    low_pass(words, low_bound, span, hist, lane, tid)
    low_got, low_total = radix_digit_of_rank(hist.partial_hists, PARTS, high_need, lane)
    cut, need, _, _ = low_byte_cut(
        high_digit, high_need, low_got, low_total, reach, cap
    )
    mark(3)
    if const_expr(isinstance(words, PlaneSegments)):
        taken = _write_selected_segments(words, cut, need, selection_context)
    else:
        taken, _, _ = write_selected_slots(words, cut, need, selection_context)
    return taken


# ---- a token split over units -----------------------------------------------


def unit_word(token_idx, unit, unit_layout):
    """Word 0 of unit ``unit``'s `UNIT_HIST_WORDS` histogram of ``token_idx``
    (TP rank ``unit >> shard_bits``, plane shard ``unit & (2^shard_bits -
    1)``) in a ``[tp_size, num_tokens, num_plane_shards, UNIT_HIST_WORDS]``
    buffer; ``unit_layout`` (num_tokens, shard_bits, num_units)."""
    num_tokens, shard_bits, _ = unit_layout
    tp_rank = unit >> shard_bits
    plane_shard = unit & ((1 << shard_bits) - 1)
    return (
        ((tp_rank * num_tokens + token_idx) << shard_bits) + plane_shard
    ) * UNIT_HIST_WORDS


def _bin_count(hist, copies: int, tid, stride: int = 256):
    """Bin ``tid`` (< 256) of LDS ``hist``, its ``copies`` ``stride`` words
    apart summed."""
    count = fx.ptr_load(hist + tid)
    for copy in range_constexpr(1, copies):
        count = count + fx.ptr_load(hist + (copy * stride + tid))
    return count


@traced
def hist_out(hist, copies: int, dst, offset, tid, cache_modifier: int = 0):
    """The 256 bins at LDS ``hist`` (`_bin_count`) into words ``offset`` on of
    the buffer resource ``dst``, under cache policy ``cache_modifier``, for
    another CTA or rank."""
    if tid < 256:
        bo.buffer_store(
            _bin_count(hist, copies, tid),
            dst,
            offset + tid,
            cache_modifier=cache_modifier,
        )


@traced
def hist_arrive(hist, copies: int, dst, unit, tid, stride: int = 256):
    """`hist_out` within one launch: the 256 bins (copies ``stride`` words
    apart) as arrival-count words (`arrive_add`), unit ``unit``'s of the
    pass's words at the device address ``dst`` (`ARRIVAL_PASS_WORDS`), each
    word its unit's alone, so it says itself when it is in -- nothing to
    drain before the readers' wait (`arrived_unit_hists`)."""
    if tid < 256:
        count = _bin_count(hist, copies, tid, stride)
        arrive_add(word(dst + Int64(unit * 256 + tid) * Int64(4)), count)


@traced
def arrived_unit_hists(src, pass_offset, num_units, kept, sums, lane, wave):
    """The token's ``num_units`` units' `hist_arrive` words of the pass from
    word ``pass_offset`` of the resource ``src`` once each is in, a wave a
    unit (lane l its `_bins_a_lane` bins b l ..), read at device scope: their
    counts into the unit's histogram at LDS ``kept`` (`kept_unit_hists`) and
    added into the token's histogram at LDS ``sums`` (zero before; integer
    adds, any order). Then the barrier."""
    if wave < num_units:
        bins_per_lane = _bins_a_lane()
        offset = pass_offset + wave * 256 + bins_per_lane * lane

        def load_bins():
            return _buffer_bins(src, offset, cache_modifier=CM_DEV)

        # Each word has one producer: the unit.
        arrival_words = wait_arrived(load_bins, (1,) * bins_per_lane)
        counts = [
            count_of(arrival_words[lane_bin]) for lane_bin in range(bins_per_lane)
        ]
        fx.ptr_store(
            fx.Vector.from_elements(counts, Int32),
            kept + (wave * 256 + bins_per_lane * lane),
        )
        for lane_bin in range_constexpr(bins_per_lane):
            _add(sums + (bins_per_lane * lane + lane_bin), counts[lane_bin])
    gpu.barrier()


def _buffer_bins(src, offset, **kwargs):
    """The `_bins_a_lane` words from word ``offset`` of the buffer resource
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
        for quad in range(_bins_a_lane() // 4)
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
    (`zero_quad`), a wave a unit, by the token's last unit once every other
    one is past its reads (`arrived_unit_hists`)."""
    if wave < num_units:
        bins_per_lane = _bins_a_lane()
        offset = wave * 256 + bins_per_lane * lane
        for pass_idx in range_constexpr(passes):
            for quad in range_constexpr(bins_per_lane // 4):
                zero_quad(src, pass_idx * ARRIVAL_PASS_WORDS + 4 * quad + offset)


def unit_hists(src, token_idx, unit_layout, bin_, first: int = 0):
    """Bin ``bin_`` (< 256) of the token's units ``first`` .. + `MAX_UNITS`
    (resource ``src``; past the last unit its copy), the loads issued:
    `MAX_UNITS` words."""
    num_units = unit_layout[2]
    return [
        Int32(
            bo.buffer_load(
                src,
                unit_word(token_idx, fx.min(Int32(unit), num_units - 1), unit_layout)
                + bin_,
                vec_width=1,
                dtype=T.i32,
            )
        )
        for unit in range(first, first + MAX_UNITS)
    ]


@traced
def summed_hist(src, token_idx, unit_layout, dst, tid, max_units: int = MAX_UNITS):
    """The token's `unit_hists` summed into LDS ``dst``, only the 256 bins'
    threads loading, `MAX_UNITS` units a pass of the build's ``max_units``:
    a pass's loads all issued before its adds, every pass's before any LDS
    store (a store between them orders the loads behind it, a round trip
    each); then the barrier."""
    if tid < 256:
        count = Int32(0)
        for first in range_constexpr(0, max_units, MAX_UNITS):
            unit_bins = unit_hists(src, token_idx, unit_layout, tid, first)
            for unit in range_constexpr(MAX_UNITS):
                count = count + (first + unit < unit_layout[2]).select(
                    unit_bins[unit], 0
                )
        fx.ptr_store(count, dst + tid)
    gpu.barrier()


@traced
def global_unit_hists(hists, token_idx, unit_layout, lane):
    """`unit_counts_out`' reader of the units' histograms from the buffer
    resources ``hists`` (the first pass's, the second's)."""

    def read_bins(pass_idx: int, unit):
        offset = unit_word(token_idx, unit, unit_layout) + _bins_a_lane() * lane
        return _buffer_bins(hists[pass_idx], offset)

    return read_bins


def kept_unit_hists(kept, lane):
    """`unit_counts_out`' reader of the units' histograms `arrived_unit_hists`
    kept at LDS ``kept`` (the first pass's, then the second's, `MAX_UNITS`
    histograms of 256 words each)."""

    def read_bins(pass_idx: int, unit):
        bins_per_lane = _bins_a_lane()
        return _lds_bins(
            kept + (pass_idx * MAX_UNITS * 256 + bins_per_lane * lane), unit * 256
        )

    return read_bins


@traced
def unit_counts_out(
    read_bins, num_units, cut_info, unit_counts, lane, wave, max_units: int
):
    """Each unit's keys above the cut and at it, a wave a unit of each
    `cta_waves` of the build's ``max_units``, from its histograms
    (``read_bins(pass, unit)``: lane l's `_bins_a_lane` bins from b l), into
    LDS ``unit_counts`` words u and ``max_units`` + u (`low_byte_cut`'s
    low_digit -1: every key of digit high_digit counted above), for the
    caller's barrier."""
    high_digit, low_digit = cut_info
    bins_per_lane = _bins_a_lane()
    for first in range_constexpr(0, max_units, cta_waves()):
        unit = wave if first == 0 else wave + first
        if unit < num_units:
            high_bins = read_bins(0, unit)
            low_bins = read_bins(1, unit)
            above = Int32(0)
            tie = Int32(0)
            for j in range_constexpr(bins_per_lane):
                digit = bins_per_lane * lane + j
                above = (
                    above
                    + (digit > high_digit).select(high_bins[j], 0)
                    + (digit > low_digit).select(low_bins[j], 0)
                )
                tie = tie + (digit == low_digit).select(low_bins[j], 0)
            above = butterfly(above, wave_offsets())
            tie = butterfly(tie, wave_offsets())
            if lane == 0:
                fx.ptr_store(above, unit_counts + unit)
                fx.ptr_store(tie, unit_counts + (max_units + unit))


def scan_chunk() -> int:
    """Words a scan of the units' counts takes at once: half the wave's
    lanes, the lane past them the chunk's total."""
    return wave_of(None) // 2


def _lanes_before(address, num_words, lane, max_words: int = MAX_UNITS):
    """Lane l's sum of the LDS words ``address`` .. ``address + l``
    (exclusive) of the first ``num_words`` (at most ``max_words``, at most
    `scan_chunk`), lanes from ``num_words`` on the total: a word a lane, one
    scan over the least power of two lanes past ``max_words``."""
    lane_word = (lane < num_words).select(
        fx.ptr_load(address + fx.min(lane, max_words - 1)), 0
    )
    return wave_incl_scan(lane_word, lane, 1 << max_words.bit_length()) - lane_word


def _chunks_before(address, num_words, lane, max_words: int):
    """`_lanes_before` of the first ``num_words`` of ``max_words`` words,
    `scan_chunk` a scan: chunk c's lane l the sum of the words before
    ``scan_chunk c + l`` (each chunk past the first carrying the chunks'
    totals before it)."""
    chunk_size = scan_chunk()
    chunks = []
    for chunk in range_constexpr(-(-max_words // chunk_size)):
        first = chunk * chunk_size
        part = _lanes_before(
            address + first,
            num_words - first,
            lane,
            min(max_words - first, chunk_size),
        )
        if const_expr(chunk > 0):
            part = part + readlane(chunks[-1], chunk_size)
        chunks.append(part)
    return chunks


def unit_counts_before(unit_counts, num_units, lane, max_units: int = MAX_UNITS):
    """Each `scan_chunk` units' lanes u of the (keys above the cut, keys at
    it) on the units before u (`unit_counts_out`' words at LDS
    ``unit_counts`` of a build's ``max_units``), lanes from ``num_units`` on
    the token's."""
    return (
        _chunks_before(unit_counts, num_units, lane, max_units),
        _chunks_before(unit_counts + max_units, num_units, lane, max_units),
    )


def _chunk_lane(chunks, unit):
    """Unit ``unit``'s (wave uniform) lane of `_chunks_before`."""
    chunk_size = scan_chunk()
    count = readlane(chunks[0], unit if len(chunks) == 1 else fx.min(unit, chunk_size))
    for chunk in range_constexpr(1, len(chunks)):
        first = chunk * chunk_size
        count = (unit > first).select(
            readlane(chunks[chunk], fx.min(unit - first, chunk_size)), count
        )
    return count


def unit_first(before, unit, need):
    """(keys above the cut, keys at it) on the units before ``unit`` (wave
    uniform; ``before``: `unit_counts_before`), and so the unit's first slot
    of the token."""
    above_base, ties_base = (_chunk_lane(chunks, unit) for chunks in before)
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
    inclusive = wave_incl_scan(wave_total, lane)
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
    inclusive = [wave_incl_scan(value, lane) for value in values]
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
