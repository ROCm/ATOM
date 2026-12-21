# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The CTA-level steps the sampling kernels share around the selection --
`q_select_and_sample` (``fused``, ``split``), `markov_sample_across_ranks`,
`markov_candidate_tiles` and `survivor_select_and_sample`: the token's head
from its tile statistics (step 1: a wave's head of each `BLOCK_IDS`-id
block, `block_head` / `wave_head`, into LDS, `heads_out`, then the blocks'
merged in id order, `merge_heads`), its reach (`lowest_storable_key`) and
cap (`token_cap`: its top-k where `sampling_filter.top_k_enabled`), the
selection's LDS (`clear_selection_lds`, `hist_copies`, `fused_lds_share`)
and its entries (`selected_entry`), a deterministic token's point mass
(step 2, `store_point_mass`), and, a CTA a token, from the n selected
entries the weights, top-p (where `sampling_filter.top_p_enabled`), the
stored q and the sampling (steps 4 and 5, `weigh_cut_store_and_sample`).

Top-p sums fixed-point masses (`MASS_FRAC_BITS` fraction bits, three
`MASS_LIMB_BITS`-bit parts,
integer sums) by each key's offset below the token's max key, a key a bin
but the far tail (`_top_p_floor`); every float reduction is one fixed order
(a CTA's: a butterfly a wave, then the waves in wave order; a head's: a
butterfly over the blocks). The race's sum, its largest key and the kept
counts share one barrier (`_race_round`).

The file runs past the 800-line soft ceiling: each step here is read by
more than one of those kernels, and a kernel takes its steps from this one
module rather than from another kernel's."""

import functools
from collections.abc import Callable
from typing import NamedTuple

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Float64, Int32, Int64, T

from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    MASKED_KEY,
    STAT_WORDS,
)
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import tile_ids
from atom.model_ops.spec_sampling.draft.top_k_radix_select import (
    RadixHist,
    bins_per_lane,
    cta_waves,
    lane_top_digit,
    lds_add,
    plane_row,
    selected_id,
)
from atom.model_ops.spec_sampling.draft.unit_plan import BLOCK_IDS, THREADS
from atom.model_ops.spec_sampling.sampling_filter import top_k_enabled, top_p_enabled
from atom.model_ops.spec_sampling.sampling_request import exp2_scale
from atom.mono.device import target
from atom.mono.device.lane_max import intrinsic_lane_max
from atom.mono.device.ops import (
    LOG2E,
    ballot,
    butterflies,
    butterfly,
    div_rn,
    hw_exp2,
    hw_log2,
    i64_of,
    i64_words,
    keep_issued,
    lanes_below,
    lds_bytes,
    permlane_swap,
    popcount,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_f32,
    wave_of,
    wave_offsets,
    wave_prefix_dpp,
    xshfl,
)
from atom.mono.device.pointers import ld_inv_i32
from atom.mono.device.race import philox4x32
from atom.mono.device.target import CachePolicy, cache_policy

#: The head blocks one pass of `merge_heads` takes (a lane each of a wave64,
#: two of a wave32), and so the most a token of one launch has (``fused``,
#: ``split``); a build of separate launches takes ``max_head_blocks``, a multiple
#: of it, in passes.
MAX_BLOCKS = 64
#: Fraction bits of a fixed-point top-p mass, and its three parts' bits
#: (a part's sum over the CTA's selected ids stays below 2^31).
MASS_FRAC_BITS = 40
MASS_LIMB_BITS = 21
MASS_LIMB_MASK = (1 << MASS_LIMB_BITS) - 1
NO_ID = 2**31 - 1
#: A three-part 256-bin mass histogram's LDS words.
_MASS_HIST_WORDS = 3 * 256
#: The LDS words of top-p's three mass histograms: the offset pass's, then
#: its last bin's two radix passes'.
MASS_WORDS = 3 * _MASS_HIST_WORDS
#: The offset pass's last bin: a key this far below the token's max key or
#: further.
_MAX_KEY_DISTANCE = 255
# reduction slots (`_race_round`, `_kept_race_slots`): each its own words, so
# none waits on the next
_WEIGHT_SUM_SLOT, _BEST_KEY_SLOT, _INVERTED_ID_SLOT, _KEPT_COUNT_SLOT = range(4)
#: The reduction slots a CTA's LDS holds, a word a wave
#: (`top_k_radix_select.cta_waves`) each.
RACE_SLOTS = 4
_TO_UNIT = 4.6566127342e-10
_LN2 = 0.6931471805599453
#: How far below the token's max, in nats of l / T, a stored id may lie.
MAX_GAP = 19.0
#: The CTAs of a CTA-a-token build (``fused``, `survivor_select_and_sample`)
#: a CU holds at once, its LDS a share each (`fused_lds_share`): a CTA a
#: token, its chain of passes and barriers one token's latency, so two
#: tokens on a CU run each other's under it.
FUSED_CTAS_PER_CU = 2
#: A ``fused`` token's run maxima past `MAX_BLOCKS` head blocks a segment of
#: this many keys a thread (`top_k_radix_select.PlaneSegments`): a segment a
#: trip, its words the most a thread holds, so its registers those of the
#: narrowest held build.
FUSED_SEGMENT_KEYS = 16
#: The bits of a launch count (or of the last tag) a launch's tag counts on
#: from, plus one (`sync.Mailbox.of_launch`): a tag is never 0, so a zeroed
#: hand-off never carries one.
LAUNCH_TAG_MASK = 0x7FFFFFFF


def key16(value):
    """The top 16 bits of the monotone u32 order key of the fp32 ``value``."""
    bits = value.bitcast(Int32)
    key = (bits < 0).select(~bits, bits | Int32(-(2**31)))
    return (key >> 16) & 0xFFFF


def lowest_storable_key(max_logit, temperature):
    """The least key in reach of a max ``max_logit``: never below a live key, so
    -inf's (and NaN's) key is out of reach."""
    return fx.max(
        key16(max_logit - Float32(MAX_GAP) * temperature), Int32(MASKED_KEY + 1)
    )


def _logit(key, low_half):
    """The fp32 value of key ``key`` and low half ``low_half``
    (`markov_logits_and_tile_stats`)."""
    hi = (key >= 0x8000).select(key ^ 0x8000, (~key) & 0xFFFF)
    return ((hi << 16) | low_half).bitcast(Float32)


def _logit_low_half(low_plane, token_idx, plane_ids, local_id):
    """The low half of the logit of the token's id ``local_id`` (of the plane)."""
    halves_word = Int32(
        bo.buffer_load(
            plane_row(low_plane, token_idx, plane_ids),
            local_id >> 1,
            vec_width=1,
            dtype=T.i32,
        )
    )
    return ((local_id & 1) == 0).select(
        halves_word & 0xFFFF, (halves_word >> 16) & 0xFFFF
    )


def selected_entry(lds, tid, mine=None, low_plane_context=None):
    """Thread ``tid``'s entry of the CTA's selection, its LDS slot ``tid``
    (`top_k_radix_select.write_selected_slots`' global id, `selected_id`,
    and entry): (global id, key, low half). ``low_plane_context`` None: the
    walk took the low, the entry ``key << 16 | low``. Else the token's low
    plane ``(low_plane, token_idx, plane_ids, vocab_start)``: the entry the
    key alone, its low half read here, past the selection, where ``mine``
    (the thread holds a slot). Which consumer takes the low at which point,
    and why: the ``entries`` of `write_selected_slots`."""
    global_id = selected_id(lds.ids.ptr, tid)
    if const_expr(low_plane_context is None):
        entry = fx.ptr_load(lds.entries.ptr + tid)
        return global_id, (entry >> 16) & 0xFFFF, entry & 0xFFFF
    low_plane, token_idx, plane_ids, vocab_start = low_plane_context
    key = fx.ptr_load(lds.entries.ptr + tid)
    low_half = _logit_low_half(
        low_plane, token_idx, plane_ids, mine.select(global_id - vocab_start, 0)
    )
    return global_id, key, low_half


def entry_words(entry):
    """A selected entry (global id, key, low half), `selected_entry`'s, as
    the two words it is staged and handed off as: (global id, key << 16 |
    low half)."""
    global_id, key, low_half = entry
    return global_id, (key << 16) | low_half


@traced
def clear_words(ptr, num_words: int, tid):
    """Zero ``num_words`` LDS words from ``ptr``, the CTA's threads striding."""
    for i in range_constexpr(-(-num_words // THREADS)):
        if tid + THREADS * i < num_words:
            fx.ptr_store(Int32(0), ptr + (tid + THREADS * i))


def clear_selection_lds(lds, num_hist_words: int, copies: int, tid):
    """A CTA's selection LDS zeroed before any wave counts into it: the
    radix passes' ``num_hist_words`` histogram words (``copies`` copies)
    and top-p's masses -> the passes' `RadixHist` over them."""
    clear_words(lds.hist.ptr, num_hist_words, tid)
    radix = RadixHist(lds.hist.ptr, copies)
    clear_words(lds.mass.ptr, MASS_WORDS, tid)
    return radix


def hist_copies(lds_layout, most: int, fewest: int, lds_budget: int = 0) -> int:
    """The histogram copies a stage counts into: ``most``, halved until
    ``lds_layout(copies)`` fits ``lds_budget`` bytes (0: the target's LDS
    of a CTA), not below ``fewest``."""
    lds_budget = lds_budget or target.cta_lds_bytes()
    copies = most
    while lds_bytes(lds_layout(copies)) > lds_budget:
        copies //= 2
        assert copies >= fewest, "the stage's LDS does not fit the target"
    return copies


def fused_lds_share() -> int:
    """A CTA-a-token build's share of the target's LDS: a
    `FUSED_CTAS_PER_CU`-th of a CU's."""
    return target.cta_lds_bytes() // FUSED_CTAS_PER_CU


def _max(a, b):
    return fx.max(a, b)


def _min(a, b):
    return fx.min(a, b)


def _add(a, b):
    return a + b


def _key_and_inverted_id(key_bits, inverted_id):
    """A (key, inverted id) pair as one i64: the key's fp32 bits signed above, the
    inverted id (``NO_ID - id``, in [0, NO_ID]) below; the i64 order is the pair's
    order, the key's first (the keys `_race_round` takes: -1.0 or not below
    +0, never -0 or NaN, where the signed bits order as the floats)."""
    return (Int64(key_bits) << 32) | (Int64(inverted_id) & Int64(0xFFFFFFFF))


def _max_pair(key_bits_a, inverted_id_a, key_bits_b, inverted_id_b):
    """The larger of the (key bits, inverted id) pairs, one i64 compare."""
    b_wins = _key_and_inverted_id(key_bits_b, inverted_id_b) > _key_and_inverted_id(
        key_bits_a, inverted_id_a
    )
    return b_wins.select(key_bits_b, key_bits_a), b_wins.select(
        inverted_id_b, inverted_id_a
    )


def _xred_max_pair(key_bits, inverted_id, offset):
    """`_max_pair` of the lane pairs ``lane ^ offset``, `xred`'s moves."""
    if offset < 16:
        return _max_pair(
            key_bits, inverted_id, xshfl(key_bits, offset), xshfl(inverted_id, offset)
        )
    key_bits_a, key_bits_b = permlane_swap(offset, key_bits, key_bits)
    inverted_id_a, inverted_id_b = permlane_swap(offset, inverted_id, inverted_id)
    return _max_pair(key_bits_a, inverted_id_a, key_bits_b, inverted_id_b)


def _wave_lanes(waves: int) -> tuple[int, ...]:
    """The lane moves that fold ``waves`` lanes' pairs: each run of
    ``waves`` lanes holds every wave's pair once."""
    return tuple(1 << k for k in range(waves.bit_length() - 1))


@traced
def _race_round(weight, key, global_id, reduction_context):
    """(the CTA's sum of the fp32 ``weight``, its largest ``key``, the least
    ``global_id`` holding it), in every thread, one barrier: the sum a butterfly a
    wave, then the waves' in wave order, the pair (key, ``NO_ID - global_id``) at its largest (`_key_and_inverted_id`'s
    order; ``global_id`` in [0, NO_ID]). Past the barrier lane l takes wave l %
    `cta_waves`'s pair and the lanes fold them (the order is total: any
    grouping gives the same pair)."""
    lane, wave, reduction_slots = (
        reduction_context[0],
        reduction_context[1],
        reduction_context[2],
    )
    waves = cta_waves()
    weight = butterfly(weight, wave_offsets(), _add)
    key_bits, inverted_id = key.bitcast(Int32), Int32(NO_ID) - global_id
    for offset in wave_offsets():
        key_bits, inverted_id = _xred_max_pair(key_bits, inverted_id, offset)
    if lane == 0:
        fx.ptr_store(
            weight.bitcast(Int32), reduction_slots + (_WEIGHT_SUM_SLOT * waves + wave)
        )
        fx.ptr_store(key_bits, reduction_slots + (_BEST_KEY_SLOT * waves + wave))
        fx.ptr_store(inverted_id, reduction_slots + (_INVERTED_ID_SLOT * waves + wave))
    gpu.barrier()
    total = Float32(0.0)
    for i in range_constexpr(waves):
        total = total + fx.ptr_load(
            reduction_slots + (_WEIGHT_SUM_SLOT * waves + i)
        ).bitcast(Float32)
    source_wave = lane % waves
    key_bits = fx.ptr_load(reduction_slots + (_BEST_KEY_SLOT * waves + source_wave))
    inverted_id = fx.ptr_load(
        reduction_slots + (_INVERTED_ID_SLOT * waves + source_wave)
    )
    for offset in _wave_lanes(waves):
        key_bits, inverted_id = _xred_max_pair(key_bits, inverted_id, offset)
    best = uniform_f32(key_bits.bitcast(Float32))
    return uniform_f32(total), best, uniform(Int32(NO_ID) - inverted_id)


def _unit_interval(word):
    """`tl.rand`'s uniform in [0, 1) of a Philox word. Never one: the scale
    rounds to the fp32 just below the reciprocal of the largest converted
    word, a power of two, so their product is exact and below one; the
    race's key is then finite or +0, never -inf or NaN."""
    non_negative = (word < 0).select(~word, word)
    return Float32(non_negative) * Float32(_TO_UNIT)


def _uniform(seed, counter):
    """`tl.rand(seed, counter)`: Philox under the sign-extended seed, at the
    int64 counter's two words."""
    lo, hi = i64_words(counter)
    c0, _ = philox4x32(lo, hi, seed, seed >> 31)
    return _unit_interval(c0)


def _split_mass_limbs(mass):
    """A non-negative Int64 below 2^63 as three `MASS_LIMB_BITS`-bit Int32, low first."""
    lo, hi = i64_words(mass)
    return [
        lo & MASS_LIMB_MASK,
        ((lo >> MASS_LIMB_BITS) & ((1 << (32 - MASS_LIMB_BITS)) - 1))
        | ((hi << (32 - MASS_LIMB_BITS)) & MASS_LIMB_MASK),
        hi >> (2 * MASS_LIMB_BITS - 32),
    ]


def _join_mass_limbs(parts):
    lo, mid, hi = (Int64(part) for part in parts)
    return lo + mid * (1 << MASS_LIMB_BITS) + hi * (1 << (2 * MASS_LIMB_BITS))


@traced
def _mass_pass(bin_idx, parts, mass_hist, hist_offset, counted, lane):
    """Each counted id's three mass parts into bin ``bin_idx`` of the three
    256-bin histograms at word ``hist_offset`` of ``mass_hist``; then the barrier. A wave
    sums its lanes of the first counted lane's bin and adds the sums once:
    lane by lane, the adds to one word serialize. Lanes of other bins add
    their own."""
    bin_word = hist_offset + bin_idx
    left = counted
    live = ballot(left)
    if live != 0:
        lead_bin_word = readlane(bin_word, Int32(fx.cttz(live)))
        mine = left & (bin_word == lead_bin_word)
        sums = butterflies([mine.select(part, 0) for part in parts], wave_offsets())
        if lane == 0:
            for part_idx in range_constexpr(3):
                lds_add(mass_hist + (lead_bin_word + 256 * part_idx), sums[part_idx])
        left = left & (bin_word != lead_bin_word)
    if left:
        for part_idx in range_constexpr(3):
            lds_add(mass_hist + (bin_word + 256 * part_idx), parts[part_idx])
    gpu.barrier()


def _bin_masses(hist, lane):
    """Lane l's `bins_per_lane` (n) bins of the three-part histogram at
    ``hist``, digits ``255 - n l - j`` (the top first): their masses, and the
    parts of their sum."""
    num_lane_bins = bins_per_lane()
    masses, sums = [], [Int32(0), Int32(0), Int32(0)]
    for j in range_constexpr(num_lane_bins):
        digit = 255 - num_lane_bins * lane - j
        parts = [fx.ptr_load(hist + (256 * part_idx + digit)) for part_idx in range(3)]
        masses.append(_join_mass_limbs(parts))
        sums = [part_sum + part for part_sum, part in zip(sums, parts)]
    return masses, sums


def _first_from_top(hist, mass_above_keys, bound, inclusive: bool, lane):
    """The largest digit of the three-part histogram at ``hist`` holding mass
    whose mass above it (plus ``mass_above_keys``) -- and, ``inclusive``, its own --
    reaches ``bound``, the least fixed-point mass reaching top-p (Int64, wave
    uniform: `_top_p_mass`), -1 if none. Every part's running sum stays
    below 2^31."""
    masses, sums = _bin_masses(hist, lane)
    num_lane_bins = len(masses)
    # the mass above the lane's last bin, its own with it, each bin's taken
    # off from the last bin up: a bin's hit made with its mass above, and
    # its j picked then. The lane's largest hit digit is its first hit's,
    # the j picked last; 256 where none hits (the lane's digit then -1 at
    # most, lane 0's -1, the wave's -1 where no lane hits)
    above = mass_above_keys + _join_mass_limbs(
        [wave_prefix_dpp(part_sum) for part_sum in sums]
    )
    pick_j = Int32(256)
    for j in range_constexpr(num_lane_bins - 1, -1, -1):
        with_own = above
        above = above - masses[j]
        reach = with_own if inclusive else above
        hit = (masses[j] > 0) & (reach >= bound)
        pick_j = hit.select(j, pick_j)
    return intrinsic_lane_max(lane_top_digit(lane) - pick_j)


def _mass_above(hist, digit, lane):
    """The mass of the three-part histogram at ``hist`` in digits above
    ``digit`` (wave uniform)."""
    masses, _ = _bin_masses(hist, lane)
    num_lane_bins = len(masses)
    # bin j's digit is above ``digit`` where j is below the margin
    margin = lane_top_digit(lane) - digit
    parts = [Int32(0), Int32(0), Int32(0)]
    for j in range_constexpr(num_lane_bins):
        over = margin > j
        for part_idx, limb in enumerate(_split_mass_limbs(masses[j])):
            parts[part_idx] = parts[part_idx] + over.select(limb, 0)
    return _join_mass_limbs([butterfly(part, wave_offsets()) for part in parts])


@traced
def _radix_floor(key, parts, counted, mass_above_keys, bound, mass_hist, lane):
    """The least key top-p keeps of the ``counted`` ids, ``mass_above_keys`` the mass
    of every key above theirs and ``bound`` the least fixed-point mass
    reaching top-p (Int64: `_top_p_mass`): two radix passes over the key's
    digits, the high one's histogram at ``mass_hist`` and the low one's past
    it."""
    _mass_pass(key >> 8, parts, mass_hist, 0, counted, lane)
    high_digit = _first_from_top(mass_hist, mass_above_keys, bound, True, lane)
    in_high_digit = counted & ((key >> 8) == high_digit)
    _mass_pass(key & 255, parts, mass_hist, _MASS_HIST_WORDS, in_high_digit, lane)
    above = mass_above_keys + _mass_above(mass_hist, high_digit, lane)
    low_digit = _first_from_top(mass_hist + _MASS_HIST_WORDS, above, bound, False, lane)
    return (low_digit >= 0).select(((high_digit << 8) | low_digit) + 1, high_digit << 8)


def _top_p_mass(top_p_limit, z):
    """The least fixed-point mass reaching top-p ``top_p_limit`` of the
    token's Z ``z`` (Int64, wave uniform), the ``bound`` of `_top_p_floor`: a
    mass is exact in fp64 (a selected id's at most about 2^40, the CTA's
    `THREADS` of them below 2^53), so it reaches the fp64 bound ``top_p_limit
    * z * 2^40`` where it is at least the bound's ceil; 0 where the bound is
    at most 0, every mass reaching it, and past every mass where the bound
    is past 2^62 or NaN."""
    bound = Float64(top_p_limit) * Float64(z) * float(2**MASS_FRAC_BITS)
    is_reachable = bound <= float(2**62)
    least = fx.math.ceil(fx.max(is_reachable.select(bound, Float64(0.0)), Float64(0.0)))
    lo, hi = i64_words(is_reachable.select(least.to(Int64), Int64(2**63 - 1)))
    return i64_of(uniform(lo), uniform(hi))


@traced
def _top_p_floor(key, weight, mine, bound, top_key, lds, lane):
    """The least key top-p keeps of the selected ids (``mine``: this
    thread's, key ``key`` and weight ``weight``): a key group is kept while the
    mass of the keys above it stays below ``bound``, the least fixed-point
    mass reaching top-p (Int64: `_top_p_mass`), on fixed-point masses
    (`_mass_pass`). One pass bins each key by its offset below the token's max
    key ``top_key``, a key a bin but the last (`_MAX_KEY_DISTANCE` and further); only a
    floor within that last bin takes its keys' two radix passes
    (`_radix_floor`). 0 keeps all."""
    parts = _split_mass_limbs(
        mine.select((weight * float(2**MASS_FRAC_BITS)).to(Int64), Int64(0))
    )
    mass_hist = lds.mass.ptr
    below = top_key - key
    far = below >= _MAX_KEY_DISTANCE
    digit = far.select(Int32(0), Int32(_MAX_KEY_DISTANCE) - below)
    _mass_pass(digit, parts, mass_hist, 0, mine, lane)
    dropped_digit = _first_from_top(mass_hist, Int64(0), bound, False, lane)
    # digit dropped_digit holds offset _MAX_KEY_DISTANCE - dropped_digit: the first dropped
    floor = (dropped_digit >= 0).select(
        top_key - _MAX_KEY_DISTANCE + 1 + dropped_digit, Int32(0)
    )
    if dropped_digit < 0:
        above = _mass_above(mass_hist, 0, lane)
        last = _join_mass_limbs(
            [fx.ptr_load(mass_hist + 256 * part_idx) for part_idx in range(3)]
        )
        if (last > 0) & (above + last >= bound):
            floor = _radix_floor(
                key,
                parts,
                mine & far,
                above,
                bound,
                mass_hist + _MASS_HIST_WORDS,
                lane,
            )
    return floor


def token_cap(top_k, token_idx, num_q_candidates):
    """The most entries the token stores: its top-k where it bounds
    (`sampling_filter.top_k_enabled`), within the store's
    ``num_q_candidates``."""
    top_k_limit = ld_inv_i32(top_k + Int64(token_idx) * 4)
    return top_k_enabled(top_k_limit).select(
        fx.min(top_k_limit, num_q_candidates), num_q_candidates
    )


class QRowStores(NamedTuple):
    """Where a token's q row lands: its ids, probs, meta (n, sampled slot) and
    drafted id, each a (buffer resource, first word), stored under cache
    policy ``cache`` (`target.cache_policy`). A step's store and out
    (`at_start`), or a token's q row in a peer's buffer
    (`markov_sample_across_ranks`)."""

    ids: tuple
    probs: tuple
    meta: tuple
    out: tuple
    cache: CachePolicy = CachePolicy.DEFAULT

    @classmethod
    def at_start(cls, ids_rsrc, probs_rsrc, meta_rsrc, out_rsrc) -> "QRowStores":
        """Each from its resource's first word, the default cache policy."""
        return cls((ids_rsrc, 0), (probs_rsrc, 0), (meta_rsrc, 0), (out_rsrc, 0))


def store_row_field(row: QRowStores, field: str, value, word):
    """``value`` at word ``word`` of ``row``'s ``field``. A function, not a
    method: inside a traced ``if`` / ``while`` FlyDSL takes a method call's
    object for state the body changes, and rebuilds the tuple from its
    fields."""
    resource, first = getattr(row, field)
    offset = word if const_expr(isinstance(first, int) and first == 0) else first + word
    bo.buffer_store(value, resource, offset, cache_modifier=cache_policy(row.cache))


def step_row_stores(store, out, out_stride, q_base, position, token_idx, int64_out):
    """The token's `QRowStores` in the step's tensors: row ``q_base +
    position`` of the store ``store`` (q_ids, q_probs, q_meta addresses and
    num_q_candidates) and the token's id of ``out`` (``out_stride`` ids
    apart, int64 where ``int64_out``)."""
    q_ids, q_probs, q_meta, num_q_candidates = store
    store_row = Int64(q_base + position) * Int64(num_q_candidates)
    out_bytes = 8 if int64_out else 4
    return QRowStores.at_start(
        rsrc(q_ids + store_row * 4, num_q_candidates * 4),
        rsrc(q_probs + store_row * 4, num_q_candidates * 4),
        rsrc(q_meta + Int64(q_base + position) * 8, 8),
        rsrc(out + Int64(token_idx) * Int64(out_stride) * out_bytes, out_bytes),
    )


def token_sampling_inputs(seed, noise_offset, vocab_size, top_p, token_idx):
    """The token's sampling inputs, as `weigh_cut_store_and_sample` takes
    them: (the seed, read off its address ``seed``; the token's first noise
    counter; its top-p address ``top_p``)."""
    return (
        ld_inv_i32(seed),
        noise_offset + Int64(token_idx) * Int64(vocab_size),
        top_p,
    )


def store_id(token_id, row: QRowStores, int64_out: bool):
    """The drafted id into ``row``'s out: an int64 (low word, 0) where
    ``int64_out``, else an int32."""
    if const_expr(int64_out):
        store_row_field(
            row, "out", fx.Vector.from_elements([token_id, Int32(0)], fx.Int32), 0
        )
    else:
        store_row_field(row, "out", token_id, 0)


@traced
def store_point_mass(argmax, q_base, q_row_stores, int64_out: bool, tid):
    """A deterministic token: its max's lowest id drafted, and with a store row
    the point mass on it stored, into each `QRowStores` of ``q_row_stores``."""
    if tid == 0:
        for row in q_row_stores:
            if q_base >= 0:
                store_row_field(row, "ids", argmax, 0)
                store_row_field(row, "probs", Float32(1.0), 0)
                store_row_field(
                    row,
                    "meta",
                    fx.Vector.from_elements([Int32(1), Int32(0)], fx.Int32),
                    0,
                )
            store_id(argmax, row, int64_out)


def _kept_race_slots(in_wave, reduction_context):
    """(this thread's slot among the kept, the kept count) from the waves'
    counts `weigh_cut_store_and_sample` published, past the barrier of the
    reduction they rode
    (``in_wave``: the kept lanes below this one): lane l holds wave l %
    `cta_waves`'s count, each run of that many lanes folds them."""
    lane, wave, reduction_slots = reduction_context
    waves = cta_waves()
    source_wave = lane % waves
    kept_count = fx.ptr_load(reduction_slots + (_KEPT_COUNT_SLOT * waves + source_wave))
    before, total = butterflies(
        [(source_wave < wave).select(kept_count, Int32(0)), kept_count],
        _wave_lanes(waves),
    )
    return uniform(before) + in_wave, uniform(total)


@traced
def _sample_kept_id(kept, weight, global_id, in_wave, noise_inputs, reduction_context):
    """Whether this thread holds the sampled entry, ``ok`` (uniform: something
    was sampled), the kept weights' sum, this thread's slot and the kept count
    (`_kept_race_slots`, past the first reduction): the race -- the weight over
    the exponential variable at its largest, the sum and the kept counts in
    the same round, so the stored q (each weight over the sum) is what it
    samples from."""
    seed, noise_base = noise_inputs
    uniform_noise = _uniform(seed, noise_base + Int64(global_id))
    exponential = -hw_log2(uniform_noise) * Float32(_LN2)
    key = kept.select(weight / exponential, Float32(-1.0))
    total, best, sampled_id = _race_round(
        kept.select(weight, Float32(0.0)), key, global_id, reduction_context
    )
    slot, num_kept = _kept_race_slots(in_wave, reduction_context)
    holds_sampled_id = kept & (global_id == sampled_id)
    ok = best > Float32(0.0)
    return holds_sampled_id, ok, total, slot, num_kept


def issue_top_p_limit(sampling_inputs, token_idx):
    """Token ``token_idx``'s top-p, ``sampling_inputs``' third, a vector load
    issued here -> the loaded word, the top-p its `uniform_f32`. Not an
    ``s_load`` (`ld_inv_i32`): an invariant load, which LLVM's IR sinking
    takes into a block of several predecessors (past a loop the caller
    issued it ahead of) down to its first use; a load of memory that may
    change stays in its block."""
    return bo.buffer_load(
        rsrc(sampling_inputs[2] + Int64(token_idx) * 4, 4),
        0,
        vec_width=1,
        dtype=T.f32,
    )


@traced
def weigh_cut_store_and_sample(
    entry,
    num_selected,
    token_context,
    sampling_inputs,
    q_row_stores,
    int64_out: bool,
    finish_context,
    between: tuple[Callable, Callable] | None = None,
    top_p_limit=None,
):
    """Step 4 and 5 from the token's num_selected selected entries, thread j's ``entry``
    (global id, key, low half) for j < num_selected: weights, top-p, q stored into
    each `QRowStores` of ``q_row_stores``, the sampling. With ``between``, two
    callables: the first called past top-p, ahead of the race, the second past
    the race, ahead of the q stores, on the first's result -> its result. With
    ``top_p_limit``: the token's top-p as the caller issued its load ahead
    (`issue_top_p_limit`), else read here.

    A weight is the dense op's score, ``l / T`` and ``M / T`` each rounded
    (so q is its softmax), Z the tile statistics' ``exp2((l - m) scale)``:
    the stored q is the kept weights over their own sum whatever Z rounds
    to, and Z only bounds top-p, where a key group within the two roundings
    of the bound may be kept or dropped otherwise."""
    global_id, key, low_half = entry
    max_logit, z, temperature, argmax, q_base, token_idx = token_context
    lane, wave, lds, tid = finish_context
    reduction_context = (lane, wave, lds.red.ptr)
    mine = tid < num_selected
    inverse_temperature = Float32(1.0) / temperature
    score = div_rn(_logit(key, low_half), temperature, inverse_temperature)
    weight = hw_exp2(
        (score - div_rn(max_logit, temperature, inverse_temperature)) * Float32(LOG2E)
    )
    weight = mine.select(weight, Float32(0.0))
    if const_expr(top_p_limit is None):
        top_p_limit = ld_inv_i32(sampling_inputs[2] + Int64(token_idx) * 4).bitcast(
            Float32
        )
    floor = Int32(0)
    if top_p_enabled(top_p_limit):
        bound = _top_p_mass(top_p_limit, z)
        floor = _top_p_floor(key, weight, mine, bound, key16(max_logit), lds, lane)
    kept = mine & (key >= floor)
    if const_expr(between is not None):
        between_result = between[0]()
    # the kept slots: a wave's own by its ballot, the waves' counts riding
    # the sampling's first reduction (`_kept_race_slots`)
    kept_lanes = ballot(kept)
    if lane == 0:
        fx.ptr_store(
            popcount(kept_lanes),
            lds.red.ptr + (_KEPT_COUNT_SLOT * cta_waves() + wave),
        )
    in_wave = lanes_below(kept_lanes, lane)
    holds_sampled_id, ok, total, slot, num_kept = _sample_kept_id(
        kept, weight, global_id, in_wave, sampling_inputs[:2], reduction_context
    )
    if const_expr(between is not None):
        between_result = between[1](between_result)
    if ok:
        if kept:
            for row in q_row_stores:
                store_row_field(row, "ids", global_id, slot)
                store_row_field(row, "probs", weight * (Float32(1.0) / total), slot)
            if holds_sampled_id:
                meta = fx.Vector.from_elements([num_kept, slot], fx.Int32)
                for row in q_row_stores:
                    store_row_field(row, "meta", meta, 0)
                    store_id(global_id, row, int64_out)
    else:
        store_point_mass(argmax, q_base, q_row_stores, int64_out, tid)
    if const_expr(between is not None):
        return between_result


def head_block_tiles() -> int:
    """A head block's tiles on the target: `BLOCK_IDS` over the planes'
    `tile_ids` (128 on a wave64, 256 on a wave32)."""
    return BLOCK_IDS // tile_ids()


def block_tiles(num_local_tiles, block):
    """(first tile, tiles) of head block ``block`` of a rank's ``num_local_tiles``
    tiles: none past the last."""
    tiles_per_block = head_block_tiles()
    first_tile = block * tiles_per_block
    return first_tile, fx.max(fx.min(num_local_tiles - first_tile, tiles_per_block), 0)


def head_block_limit(num_local_tiles: int) -> int:
    """The least multiple of `MAX_BLOCKS` holding the head blocks of a
    token's ``num_local_tiles`` tiles: a CTA-a-token build's
    ``max_head_blocks``."""
    num_head_blocks = -(-num_local_tiles // head_block_tiles())
    return max(MAX_BLOCKS, -(-num_head_blocks // MAX_BLOCKS) * MAX_BLOCKS)


def token_stats(stats, token_idx, num_local_tiles):
    """The resource of the token's tile statistics on this rank (``[num_tokens,
    num_local_tiles, STAT_WORDS]``)."""
    words = num_local_tiles * STAT_WORDS
    return rsrc(stats + Int64(token_idx) * Int64(words) * 4, words * 4)


def stats_tail_words() -> int:
    """The words past the last token's tile statistics `block_stats` may
    read, its allocation's tail: a lane's loads past its first tile reach a
    head block's tiles less a wave's lanes (`head_block_tiles`) further, and
    where that first tile is the token's, the range check need not count
    them."""
    return (head_block_tiles() - wave_of(None)) * STAT_WORDS


def _fold(op, values):
    """``values`` folded by ``op`` from the first."""
    folded = values[0]
    for value in values[1:]:
        folded = op(folded, value)
    return folded


@traced
def block_head(
    stats,
    word_offset,
    num_tiles,
    temperature,
    lane,
    between: Callable | None = None,
):
    """One wave's head of a block of a token's tile statistics: (its max, the
    lowest id at it, its Z at its own max ``sum_t S_t exp2((m_t - m) *
    scale)``), wave uniform -- ``num_tiles`` of them from word ``word_offset`` of the
    resource ``stats``, lane l tiles l, l + wave_size, .. (wave_size the wave's lanes);
    ``scale`` the token's exp2 scale (`exp2_scale` of its temperature
    ``temperature``, the one its planes took), divided past the block's loads: its
    wait on the temperature behind them. A block without a finite max: Z
    0. With ``between`` (as `Mailbox.spin`'s): called past the block's loads,
    before the wait on the temperature, so whatever memory operation it issues
    is the wave's youngest, waited for behind them; -> (the head, its
    result). Its loads `block_stats`, its head of them `stats_head`."""
    loaded = block_stats(stats, word_offset, num_tiles, lane)
    if const_expr(between is not None):
        keep_issued()
        between_result = between()
    head = stats_head(loaded, temperature)
    if const_expr(between is None):
        return head
    return head, between_result


class BlockStats(NamedTuple):
    """A wave's loads of a block of a token's tile statistics
    (`block_stats`), lane l tiles l, l + wave_size, .. a list entry each:
    the tile's max (-inf past the block's tiles), its `STAT_WORDS` words,
    whether the block has it."""

    tile_maxes: list
    tile_stats: list
    has_tiles: list


def block_stats(
    stats, word_offset, num_tiles, lane, tiles_per_lane: int | None = None
) -> BlockStats:
    """`block_head`'s loads: ``num_tiles`` tiles' statistics from word
    ``word_offset`` of the resource ``stats``, lane l tiles l, l +
    wave_size, .. (wave_size the wave's lanes), ``tiles_per_lane`` of them a
    lane: a head block's (`head_block_tiles`) where None.

    A tile past the block's, its place past the lane's first the load's
    scalar offset, which the buffer's range check need not count, is read
    past the resource but within the allocation: the next token's
    statistics, which another CTA may be writing, or past the last token's
    the allocation's tail (`stats_tail_words`, its allocator's to hold);
    ``has_tile`` masks every value read there."""
    lanes = wave_of(None)
    if tiles_per_lane is None:
        tiles_per_lane = head_block_tiles() // lanes
    # the lane's first tile the loads' one vector offset, each tile's place
    # past it the scalar one; whether the block has the tile, that place
    # against the block's tiles from the lane's first: no tile of a lane held
    lane_word = word_offset + lane * STAT_WORDS
    tiles_from_lane = num_tiles - lane
    tile_maxes, tile_stats, has_tiles = [], [], []
    for k in range_constexpr(tiles_per_lane):
        has_tile = tiles_from_lane > lanes * k
        tile_stat = fx.Vector(
            bo.buffer_load(
                stats,
                lane_word,
                vec_width=4,
                dtype=T.i32,
                soffset_bytes=lanes * k * STAT_WORDS * 4,
            )
        )
        tile_maxes.append(
            has_tile.select(tile_stat[0].bitcast(Float32), Float32(float("-inf")))
        )
        tile_stats.append(tile_stat)
        has_tiles.append(has_tile)
    return BlockStats(tile_maxes, tile_stats, has_tiles)


def stats_head(loaded: BlockStats, temperature):
    """`block_head`'s head of its loads ``loaded`` (`block_stats`), wave
    uniform, at the exp2 scale of the token's temperature ``temperature``."""
    tile_maxes, tile_stats, has_tiles = loaded
    scale = exp2_scale(temperature)
    max_logit = butterfly(_fold(fx.max, tile_maxes), wave_offsets(), _max)
    best_id = Int32(NO_ID)
    z_part = Float32(0.0)
    for k in range_constexpr(len(tile_maxes)):
        best_id = fx.min(
            best_id,
            (has_tiles[k] & (tile_maxes[k] == max_logit)).select(
                tile_stats[k][2], NO_ID
            ),
        )
        tile_z = tile_stats[k][1].bitcast(Float32) * hw_exp2(
            (tile_maxes[k] - max_logit) * scale
        )
        z_part = z_part + has_tiles[k].select(tile_z, Float32(0.0))
    best_id = butterfly(best_id, wave_offsets(), _min)
    z = butterfly(
        is_finite(max_logit).select(z_part, Float32(0.0)), wave_offsets(), _add
    )
    return (uniform_f32(max_logit), uniform(best_id), uniform_f32(z))


@traced
def wave_head(
    stats_rsrc,
    block,
    num_local_tiles,
    temperature,
    lane,
    between: Callable | None = None,
):
    """`block_head` of the rank's block ``block`` (wave uniform), ``between``
    past its loads as `block_head` takes it."""
    first_tile, num_tiles = block_tiles(num_local_tiles, block)
    return block_head(
        stats_rsrc, first_tile * STAT_WORDS, num_tiles, temperature, lane, between
    )


@traced
def lds_head_out(head, heads, block):
    """``head`` (`block_head`'s max, lowest id at it, Z) into block
    ``block``'s quad of LDS ``heads`` (`lds_heads`)."""
    max_logit, argmax, z = head
    words = [max_logit.bitcast(Int32), argmax, z.bitcast(Int32), Int32(0)]
    fx.ptr_store(fx.Vector.from_elements(words, fx.Int32), heads + 4 * block)


def lds_heads(heads):
    """`merge_heads`' reader of the blocks' heads at LDS ``heads``."""

    def head_of(block):
        head_words = fx.Vector(
            fx.ptr_load(heads + 4 * block, result_type=fx.Vector.make_type(4, Int32))
        )
        return head_words[0], head_words[1], head_words[2]

    return head_of


@traced
def _first_head_out(
    stats_rsrc,
    num_local_tiles,
    num_blocks,
    temperature,
    heads,
    lane,
    wave,
    between: Callable,
):
    """`heads_out`' first block of the wave (block ``wave``), ``between``
    past its loads (`block_head`): -> its Int64 result, 0 in a wave without
    a block."""
    between_result = Int64(0)
    if wave < num_blocks:
        head, between_result = wave_head(
            stats_rsrc, wave, num_local_tiles, temperature, lane, between
        )
        if lane == 0:
            lds_head_out(head, heads, wave)
    return between_result


@traced
def heads_out(
    stats_rsrc,
    num_local_tiles,
    num_blocks,
    temperature,
    heads,
    lane,
    wave,
    max_head_blocks: int = MAX_BLOCKS,
    between: Callable | None = None,
):
    """Every block's head of the token, of the build's ``max_head_blocks``,
    into LDS ``heads`` (`lds_heads`), wave w blocks w, w + waves, ... (waves
    the `cta_waves`), for the caller's barrier. With ``between`` (a callable
    returning an Int64): called past the loads of each wave's first block
    (`_first_head_out`); -> its result, else None."""
    waves = cta_waves()
    between_result = None
    for i in range_constexpr(max_head_blocks // waves):
        block = wave + waves * i
        if const_expr(i == 0 and between is not None):
            between_result = _first_head_out(
                stats_rsrc,
                num_local_tiles,
                num_blocks,
                temperature,
                heads,
                lane,
                wave,
                between,
            )
        else:
            if block < num_blocks:
                head = wave_head(stats_rsrc, block, num_local_tiles, temperature, lane)
                if lane == 0:
                    lds_head_out(head, heads, block)
    return between_result


def merge_heads(
    head_of, num_blocks, temperature, lane, max_head_blocks: int = MAX_BLOCKS
):
    """The token's (M, its lowest id, Z) from its blocks' heads in id order,
    lane l blocks l, l + wave_size, .. (wave_size the wave's lanes) of the build's
    ``max_head_blocks`` (``head_of(block)``: its m, id and Z words; ``num_blocks`` of
    them): the max, the lowest id at it, and each block's Z taken to M at
    the exp2 scale of the token's temperature ``temperature`` (`block_head`'s),
    summed a lane in block order, then by one butterfly over the lanes --
    one order for every split of the token into units that hold whole blocks,
    and for every ``max_head_blocks`` (a block past the token adds +0). A
    lane's blocks held (`_merge_heads_held`); past `MAX_BLOCKS` read again a
    trip of each of the three loops, none held (`_merge_heads_looped`)."""
    if max_head_blocks > MAX_BLOCKS:
        return _merge_heads_looped(
            head_of, num_blocks, temperature, lane, max_head_blocks // wave_of(None)
        )
    return _merge_heads_held(head_of, num_blocks, temperature, lane, max_head_blocks)


def _lane_block(head_of, num_blocks, lane, group):
    """(whether the token has it, its head words) of the lane's block of
    wave-sized group ``group``."""
    block = lane + group * wave_of(None)
    return block < num_blocks, head_of(fx.min(block, num_blocks - 1))


def _block_max(has_block, words):
    return has_block.select(words[0].bitcast(Float32), Float32(float("-inf")))


@traced
def _merge_heads_looped(head_of, num_blocks, temperature, lane, num_groups: int):
    """`merge_heads` of ``num_groups`` (> 1) wave-sized groups of blocks, a
    lane's block of a group a trip of each loop: the max, the lowest id at
    it, the Z sum, each in `_merge_heads_held`'s order."""
    blocks = (head_of, num_blocks, lane, num_groups)
    max_logit = butterfly(_lane_fold(blocks, _block_max, _max), wave_offsets(), _max)
    best_ids = functools.partial(_best_id, max_logit=max_logit)
    best_id = butterfly(_lane_fold(blocks, best_ids, _min), wave_offsets(), _min)
    scale = exp2_scale(temperature)
    block_zs = functools.partial(_block_z, max_logit=max_logit, scale=scale)
    z = butterfly(_lane_fold(blocks, block_zs, _add), wave_offsets(), _add)
    z = is_finite(max_logit).select(z, Float32(0.0))
    return uniform_f32(max_logit), uniform(best_id), uniform_f32(z)


@traced
def _lane_fold(blocks, value_of, combine):
    """A lane's blocks' ``value_of(has_block, words)`` folded by
    ``combine(folded, value)`` in group order: its first group's value, then
    a group a trip, the group's block read on its trip."""
    head_of, num_blocks, lane, num_groups = blocks
    first = value_of(*_lane_block(head_of, num_blocks, lane, Int32(0)))
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    for group, state in range(1, fx.Int64(num_groups), 1, init=[first]):
        value = value_of(*_lane_block(head_of, num_blocks, lane, Int32(group)))
        folded = yield [combine(state[0], value)]
    # A loop's result comes out as a plain value (a one-value loop's the
    # value itself): typed again as its first, or a lane reduction past it
    # takes an fp32 fold for an integer.
    return type(first)(folded)


def _best_id(has_block, words, max_logit):
    """The block's id where it holds the token's max, else `NO_ID`."""
    at_max = has_block & (_block_max(has_block, words) == max_logit)
    return at_max.select(words[1], NO_ID)


def _block_z(has_block, words, max_logit, scale):
    """A block's Z taken to the token's M (0 where the token has no block)."""
    block_z = words[2].bitcast(Float32) * hw_exp2(
        (_block_max(has_block, words) - max_logit) * scale
    )
    return has_block.select(block_z, Float32(0.0))


@traced
def _merge_heads_held(head_of, num_blocks, temperature, lane, max_head_blocks: int):
    """`merge_heads` with a lane's blocks of the build's ``max_head_blocks``
    held through its three steps."""
    held = [
        _lane_block(head_of, num_blocks, lane, group)
        for group in range(max_head_blocks // wave_of(None))
    ]
    scale = exp2_scale(temperature)
    block_maxes = [_block_max(*block) for block in held]
    max_logit = butterfly(_fold(_max, block_maxes), wave_offsets(), _max)
    best_ids = [_best_id(*block, max_logit) for block in held]
    best_id = butterfly(_fold(_min, best_ids), wave_offsets(), _min)
    block_zs = [_block_z(*block, max_logit, scale) for block in held]
    z = butterfly(_fold(_add, block_zs), wave_offsets(), _add)
    z = is_finite(max_logit).select(z, Float32(0.0))
    return uniform_f32(max_logit), uniform(best_id), uniform_f32(z)


def is_finite(value):
    """Whether the fp32 ``value`` is finite."""
    return (value.bitcast(Int32) & 0x7F800000) != 0x7F800000
