# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The steps of `q_select_and_sample` around the selection:
the token's head from its tile statistics (step 1: a wave's head of each
`BLOCK_IDS`-id block, `block_head`, then the blocks' merged in id
order, `merge_heads`), a deterministic token's point mass (step 2,
`store_point_mass`), and, a CTA a token, from the n selected entries the
weights, top-p, the stored q and the sampling (steps 4 and 5,
`weigh_cut_store_and_sample`).

Top-p sums fixed-point masses (`MASS_FRAC_BITS` fraction bits, three
`MASS_LIMB_BITS`-bit parts,
integer sums) by each key's offset below the token's max key, a key a bin
but the far tail (`_top_p_floor`); every float reduction is one fixed order
(a CTA's: a butterfly a wave, then the waves in wave order; a head's: a
butterfly over the blocks). The race's sum, its largest key and the kept
counts share one barrier (`_race_round`)."""

import functools
from typing import NamedTuple

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Float64, Int32, Int64, T

from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    STAT_WORDS,
    tile_ids,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import THREADS, cta_waves
from atom.model_ops.spec_sampling.sampling_request import exp2_scale
from atom.mono.device.lane_max import lane_max
from atom.mono.device.ops import (
    LOG2E,
    ballot,
    butterflies,
    butterfly,
    div_rn,
    hw_exp2,
    hw_log2,
    i64_words,
    lanes_below,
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

#: A head block's ids: 8 x `THREADS`, the least a unit's shard holds, so a
#: unit holds whole blocks (`block_head`), `head_block_tiles` tiles.
BLOCK_IDS = 8 * THREADS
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
# Philox4x32-10, Triton's `tl.rand`
_ROUND_A, _ROUND_B = 0xD2511F53, 0xCD9E8D57
_KEY_A, _KEY_B = 0x9E3779B9 - 2**32, 0xBB67AE85 - 2**32
_TO_UNIT = 4.6566127342e-10
_LN2 = 0.6931471805599453


def key16(value):
    """The top 16 bits of the monotone u32 order key of the fp32 ``value``."""
    bits = value.bitcast(Int32)
    key = (bits < 0).select(~bits, bits | Int32(-(2**31)))
    return (key >> 16) & 0xFFFF


def _logit(key, low_half):
    """The fp32 value of key ``key`` and low half ``low_half``
    (`markov_logits_and_tile_stats`)."""
    hi = (key >= 0x8000).select(key ^ 0x8000, (~key) & 0xFFFF)
    return ((hi << 16) | low_half).bitcast(Float32)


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


def _philox(c0, c1, k0, k1):
    """Philox4x32-10 of counter (c0, c1, 0, 0) under key (k0, k1), Triton's
    rounds -> its first two words."""
    c2 = Int32(0)
    c3 = Int32(0)
    for _ in range_constexpr(10):
        product_a = (Int64(c0) & Int64(0xFFFFFFFF)) * Int64(_ROUND_A)
        product_b = (Int64(c2) & Int64(0xFFFFFFFF)) * Int64(_ROUND_B)
        c0, c1, c2, c3 = (
            Int32(product_b >> 32) ^ c1 ^ k0,
            Int32(product_b),
            Int32(product_a >> 32) ^ c3 ^ k1,
            Int32(product_a),
        )
        k0 = k0 + Int32(_KEY_A)
        k1 = k1 + Int32(_KEY_B)
    return c0, c1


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
    c0, _ = _philox(lo, hi, seed, seed >> 31)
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
def _mass_pass(bin_, parts, mass_hist, hist_offset, counted, lane):
    """Each counted id's three mass parts into bin ``bin_`` of the three
    256-bin histograms at word ``hist_offset`` of ``mass_hist``; then the barrier. A wave
    sums its lanes of the first counted lane's bin and adds the sums once:
    lane by lane, the adds to one word serialize. Lanes of other bins add
    their own."""
    bin_word = hist_offset + bin_
    left = counted
    live = ballot(left)
    if live != 0:
        lead_bin_word = readlane(bin_word, Int32(fx.cttz(live)))
        mine = left & (bin_word == lead_bin_word)
        sums = butterflies([mine.select(part, 0) for part in parts], wave_offsets())
        if lane == 0:
            for part_idx in range_constexpr(3):
                _lds_add(mass_hist + (lead_bin_word + 256 * part_idx), sums[part_idx])
        left = left & (bin_word != lead_bin_word)
    if left:
        for part_idx in range_constexpr(3):
            _lds_add(mass_hist + (bin_word + 256 * part_idx), parts[part_idx])
    gpu.barrier()


def _lds_add(ptr, value):
    fx.llvm.atomic_add(ptr, value, syncscope="workgroup")


def _bins_a_lane() -> int:
    """A lane's bins of a 256-bin histogram: 4 on a wave64, 8 on a
    wave32."""
    return 256 // wave_of(None)


def _bin_masses(hist, lane):
    """Lane l's `_bins_a_lane` (n) bins of the three-part histogram at
    ``hist``, digits ``255 - n l - j`` (the top first): their masses, and the
    parts of their sum."""
    num_lane_bins = _bins_a_lane()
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
    reaches ``bound`` (wave uniform), -1 if none. Every part's running sum
    stays below 2^31."""
    masses, sums = _bin_masses(hist, lane)
    num_lane_bins = len(masses)
    before = [wave_prefix_dpp(part_sum) - part_sum for part_sum in sums]
    above = mass_above_keys + _join_mass_limbs(before)
    best = Int32(-1)
    for j in range_constexpr(num_lane_bins):
        reach = above + masses[j] if inclusive else above
        hit = (masses[j] > 0) & (reach.to(Float64) >= bound)
        best = fx.max(best, hit.select(255 - num_lane_bins * lane - j, -1))
        above = above + masses[j]
    return lane_max(best)


def _mass_above(hist, digit_, lane):
    """The mass of the three-part histogram at ``hist`` in digits above
    ``digit_`` (wave uniform)."""
    masses, _ = _bin_masses(hist, lane)
    num_lane_bins = len(masses)
    parts = [Int32(0), Int32(0), Int32(0)]
    for j in range_constexpr(num_lane_bins):
        over = (255 - num_lane_bins * lane - j) > digit_
        for part_idx, limb in enumerate(_split_mass_limbs(masses[j])):
            parts[part_idx] = parts[part_idx] + over.select(limb, 0)
    return _join_mass_limbs([butterfly(part, wave_offsets()) for part in parts])


@traced
def _radix_floor(key, parts, counted, mass_above_keys, bound, mass_hist, lane):
    """The least key top-p keeps of the ``counted`` ids, ``mass_above_keys`` the mass
    of every key above theirs: two radix passes over the key's digits, the
    high one's histogram at ``mass_hist`` and the low one's past it."""
    _mass_pass(key >> 8, parts, mass_hist, 0, counted, lane)
    high_digit = _first_from_top(mass_hist, mass_above_keys, bound, True, lane)
    in_high_digit = counted & ((key >> 8) == high_digit)
    _mass_pass(key & 255, parts, mass_hist, _MASS_HIST_WORDS, in_high_digit, lane)
    above = mass_above_keys + _mass_above(mass_hist, high_digit, lane)
    low_digit = _first_from_top(mass_hist + _MASS_HIST_WORDS, above, bound, False, lane)
    return (low_digit >= 0).select(((high_digit << 8) | low_digit) + 1, high_digit << 8)


@traced
def _top_p_floor(key, weight, mine, bound, top_key, lds, lane, mark):
    """The least key top-p keeps of the selected ids (``mine``: this
    thread's, key ``key`` and weight ``weight``): a key group is kept while the
    mass of the keys above it stays below ``bound``, on fixed-point masses
    (`_mass_pass`). One pass bins each key by its offset below the token's max
    key ``top_key``, a key a bin but the last (`_MAX_KEY_DISTANCE` and further); only a
    floor within that last bin takes its keys' two radix passes
    (`_radix_floor`). 0 keeps all.
    ``mark(k)``: a timeline point (7 the offset pass, 8 its floor, 9 the
    radix passes)."""
    parts = _split_mass_limbs(
        mine.select((weight * float(2**MASS_FRAC_BITS)).to(Int64), Int64(0))
    )
    mass_hist = lds.mass.ptr
    below = top_key - key
    far = below >= _MAX_KEY_DISTANCE
    digit = far.select(Int32(0), Int32(_MAX_KEY_DISTANCE) - below)
    _mass_pass(digit, parts, mass_hist, 0, mine, lane)
    mark(7)
    dropped_digit = _first_from_top(mass_hist, Int64(0), bound, False, lane)
    mark(8)
    # digit dropped_digit holds offset _MAX_KEY_DISTANCE - dropped_digit: the first dropped
    floor = (dropped_digit >= 0).select(
        top_key - _MAX_KEY_DISTANCE + 1 + dropped_digit, Int32(0)
    )
    if dropped_digit < 0:
        above = _mass_above(mass_hist, 0, lane)
        last = _join_mass_limbs(
            [fx.ptr_load(mass_hist + 256 * part_idx) for part_idx in range(3)]
        )
        if (last > 0) & ((above + last).to(Float64) >= bound):
            floor = _radix_floor(
                key,
                parts,
                mine & far,
                above,
                bound,
                mass_hist + _MASS_HIST_WORDS,
                lane,
            )
            mark(9)
    return floor


class QRowStores(NamedTuple):
    """Where a token's q row lands: its ids, probs, meta (n, sampled slot) and
    drafted id, each a (buffer resource, first word), stored under
    ``cache_modifier``. A step's store and out (`at_start`), or a token's q
    row in a peer's buffer (`markov_sample_across_ranks`)."""

    ids: tuple
    probs: tuple
    meta: tuple
    out: tuple
    cache_modifier: int = 0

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
    bo.buffer_store(value, resource, offset, cache_modifier=row.cache_modifier)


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
def store_point_mass(argmax, q_base, rows, int64_out: bool, tid):
    """A deterministic token: its max's lowest id drafted, and with a store row
    the point mass on it stored, into each `QRowStores` of ``rows``."""
    if tid == 0:
        for row in rows:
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


@traced
def weigh_cut_store_and_sample(
    entry,
    num_selected,
    token_context,
    sampling_inputs,
    rows,
    int64_out: bool,
    finish_context,
):
    """Step 4 and 5 from the token's num_selected selected entries, thread j's ``entry``
    (global id, key, low half) for j < num_selected: weights, top-p, q stored into
    each `QRowStores` of ``rows``, the sampling.

    A weight is the dense op's score, ``l / T`` and ``M / T`` each rounded
    (so q is its softmax), Z the tile statistics' ``exp2((l - m) scale)``:
    the stored q is the kept weights over their own sum whatever Z rounds
    to, and Z only bounds top-p, where a key group within the two roundings
    of the bound may be kept or dropped otherwise."""
    global_id, key, low_half = entry
    max_logit, z, temperature, argmax, q_base, token_idx = token_context
    lane, wave, lds, tid, mark = finish_context
    reduction_context = (lane, wave, lds.red.ptr)
    mine = tid < num_selected
    inverse_temperature = Float32(1.0) / temperature
    score = div_rn(_logit(key, low_half), temperature, inverse_temperature)
    weight = hw_exp2(
        (score - div_rn(max_logit, temperature, inverse_temperature)) * Float32(LOG2E)
    )
    weight = mine.select(weight, Float32(0.0))
    top_p_limit = ld_inv_i32(sampling_inputs[2] + Int64(token_idx) * 4).bitcast(Float32)
    mark(6)
    floor = Int32(0)
    if top_p_limit < Float32(1.0):
        bound = Float64(top_p_limit) * Float64(z) * float(2**MASS_FRAC_BITS)
        floor = _top_p_floor(
            key, weight, mine, bound, key16(max_logit), lds, lane, mark
        )
    kept = mine & (key >= floor)
    # the kept slots: a wave's own by its ballot, the waves' counts riding
    # the sampling's first reduction (`_kept_race_slots`)
    kept_lanes = ballot(kept)
    if lane == 0:
        fx.ptr_store(
            popcount(kept_lanes),
            lds.red.ptr + (_KEPT_COUNT_SLOT * cta_waves() + wave),
        )
    mark(10)
    in_wave = lanes_below(kept_lanes, lane)
    holds_sampled_id, ok, total, slot, num_kept = _sample_kept_id(
        kept, weight, global_id, in_wave, sampling_inputs[:2], reduction_context
    )
    if ok:
        if kept:
            for row in rows:
                store_row_field(row, "ids", global_id, slot)
                store_row_field(row, "probs", weight * (Float32(1.0) / total), slot)
            if holds_sampled_id:
                meta = fx.Vector.from_elements([num_kept, slot], fx.Int32)
                for row in rows:
                    store_row_field(row, "meta", meta, 0)
                    store_id(global_id, row, int64_out)
    else:
        store_point_mass(argmax, q_base, rows, int64_out, tid)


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


def _fold(op, values):
    """``values`` folded by ``op`` from the first."""
    folded = values[0]
    for value in values[1:]:
        folded = op(folded, value)
    return folded


@traced
def block_head(stats, word_offset, num_tiles, temperature, lane):
    """One wave's head of a block of a token's tile statistics: (its max, the
    lowest id at it, its Z at its own max ``sum_t S_t exp2((m_t - m) *
    scale)``), wave uniform -- ``num_tiles`` of them from word ``word_offset`` of the
    resource ``stats``, lane l tiles l, l + wave_size, .. (wave_size the wave's lanes);
    ``scale`` the token's exp2 scale (`exp2_scale` of its temperature
    ``temperature``, the one its planes took), divided past the block's loads: its
    wait on the temperature behind them. A block without a finite max: Z
    0."""
    lanes = wave_of(None)
    tile_maxes, tile_stats, has_tiles = [], [], []
    for k in range_constexpr(head_block_tiles() // lanes):
        tile = lane + lanes * k
        has_tile = tile < num_tiles
        tile_stat = fx.Vector(
            bo.buffer_load(
                stats, word_offset + tile * STAT_WORDS, vec_width=4, dtype=T.i32
            )
        )
        tile_maxes.append(
            has_tile.select(tile_stat[0].bitcast(Float32), Float32(float("-inf")))
        )
        tile_stats.append(tile_stat)
        has_tiles.append(has_tile)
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
    return uniform_f32(max_logit), uniform(best_id), uniform_f32(z)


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
    held = []
    for first_block in range_constexpr(0, max_head_blocks, wave_of(None)):
        block = lane if first_block == 0 else lane + first_block
        held.append((block < num_blocks, head_of(fx.min(block, num_blocks - 1))))
    scale = exp2_scale(temperature)
    block_maxes = [
        has_block.select(words[0].bitcast(Float32), Float32(float("-inf")))
        for has_block, words in held
    ]
    lane_max_logit = block_maxes[0]
    for block_max in block_maxes[1:]:
        lane_max_logit = fx.max(lane_max_logit, block_max)
    max_logit = butterfly(lane_max_logit, wave_offsets(), _max)
    lane_best_id = None
    for (has_block, words), block_max in zip(held, block_maxes):
        at_max = has_block & (block_max == max_logit)
        block_best_id = at_max.select(words[1], NO_ID)
        lane_best_id = (
            block_best_id
            if lane_best_id is None
            else fx.min(lane_best_id, block_best_id)
        )
    best_id = butterfly(lane_best_id, wave_offsets(), _min)
    lane_z = None
    for (has_block, words), block_max in zip(held, block_maxes):
        block_z = words[2].bitcast(Float32) * hw_exp2((block_max - max_logit) * scale)
        block_z = has_block.select(block_z, Float32(0.0))
        lane_z = block_z if lane_z is None else lane_z + block_z
    z = butterfly(lane_z, wave_offsets(), _add)
    z = is_finite(max_logit).select(z, Float32(0.0))
    return uniform_f32(max_logit), uniform(best_id), uniform_f32(z)


def is_finite(value):
    """Whether the fp32 ``value`` is finite."""
    return (value.bitcast(Int32) & 0x7F800000) != 0x7F800000
