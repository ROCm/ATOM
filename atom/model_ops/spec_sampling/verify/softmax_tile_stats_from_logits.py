# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Softmax statistics of each tile of the logits (`ratio_verify`'s first
launch, its one read of the logits), a FlyDSL kernel.

A tile's runs split over `slices_per_tile` slices (`LANES_PER_SLICE` lanes: a
wave64, two wave32s), the CTA's `SLICES_PER_CTA` slices over consecutive tiles
of a slot's token logits, the token's logits read
straight from the step's logits (`logits.slot_span_and_logits_base`), no
gathered copy. A token's logits lie as `logits.LogitShards` says (whole, or
the vocab shards the pure-DP head's exchange left), its tiles cut per shard
and read through `logits.tile_read`. A tile is `TILE` ids, the same in every
batch; a lane holds `RUNS_PER_TILE` runs of `IDS_PER_RUN` consecutive ids of it,
so every sum here runs in one order whatever else the batch holds. Per slot
tile (a slot's tile) it leaves:

- the tile's raw max (NaN passed over) and the lowest id holding it;
- ``sum exp2((l - max) log2(e) / T)`` over the tile (`exp2_scale`), NaN
  where it read one;
- where the request filters, the count of each of the `WINDOW` order keys
  (`logits.logit_key`) ending at the tile's max key (a key a bin:
  equal keys, equal p), so the renorm
  (`top_k_top_p_renorm_from_tile_stats`) lays every tile's window onto the
  token's and finds the top-k / top-p floor from counts alone.

Greedy tokens leave the max and its id only.

A slot tile's statistics are one stage, `slot_tile_stats`: this launch's,
and the mono LM head's over its own vocab shard, the tile read as its
`logits.TileRead` says and the statistics stored into each copy a
`TileStatsOut` names.

The read is bound by its instructions, not its bytes, so a tile stays within
its waves: a tile of one wave takes its max in one wave reduction, the sum
against it with no rescale and the window into the wave's own LDS bins, with
no barrier; a tile of several waves (a wave32 slice, or one shared over
slices) meets twice in LDS (`_tile_results`). A lane's ids of a 16-bit format (bf16, fp16) are handled
as pairs, a word each, their order keys (`pair_keys`) and extremes by
packed 16-bit instructions (`halves`); fp32 ids a word each, their 32-bit
keys one an id. The lowest id at the max is found by the run (a ballot),
then the lane, then inside the lane's run. A run of a wave that passes its
shard, or every run of a wave that read a NaN, works on stand-ins for those
ids instead (`_masked_runs_and_keys`); the shard's other runs stay as read.

The file runs past the 800-line soft ceiling: the run layout (`IDS_PER_RUN`,
`BINS_PER_TILE`), the stand-ins' bit masks and the window count are read both
by the count and by the kernel's own stages, so a split would import both
ways or make these private helpers public; the host side is the module's
entry point.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.sampling_filter import (
    top_k_enabled,
    top_p_enabled,
    writes_window_counts,
)
from atom.model_ops.spec_sampling.sampling_request import (
    exp2_scale,
    request_filter,
)
from atom.model_ops.spec_sampling.verify.launch_keys import (
    StepValues,
    VerifyArg,
    stats_symbol,
    step_args,
)
from atom.model_ops.spec_sampling.verify.layout import (
    F16,
    F32,
    THREADS,
    TILE,
    WINDOW,
    LogitFormat,
    Region,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitLayout,
    LogitsArgs,
    LogitShards,
    StepTokenLogits,
    TileRead,
    half_logit,
    is_nan_bits,
    key_logit,
    load_words,
    logit_bits_to_f32,
    logit_key,
    slot_span_and_logits_base,
    tile_read,
)
from atom.mono.device import target
from atom.mono.device.halves import (
    add2,
    ashr2,
    hi_s,
    hi_u,
    lo_s,
    lo_u,
    sdot2,
    smax2,
    smin2,
    splat,
    sub2,
    sub_sat_u2,
    udot2,
    umin2,
)
from atom.mono.device.hand_off import (
    ACROSS_LAUNCHES,
    HandOffAccess,
    store_for,
)
from atom.mono.device.lane_max import intrinsic_lane_max
from atom.mono.device.ops import (
    ballot,
    hw_exp2,
    i64_words,
    keep_issued,
    launcher,
    ld_f32,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_f32,
    wave_of,
    wave_sum,
)
from atom.mono.device.pointers import lds_ptr, raw
from atom.mono.runtime import launch_replay
from atom.mono.runtime.code_objects import compute_units, launcher_ctas_per_cu
from atom.sampling_params import SAMPLER_EPS

#: Lanes a tile's runs are split over at the least, a slice: a wave64, or
#: two wave32s, so a lane holds at most `RUNS_PER_TILE` runs on every target.
LANES_PER_SLICE = 64
#: Tiles a CTA's statistics cover, a slice each.
SLICES_PER_CTA = THREADS // LANES_PER_SLICE
#: A lane's ids of its wave's tile: runs of `IDS_PER_RUN` consecutive ids,
#: run r of lane l from ``r * run_span() + l * IDS_PER_RUN`` (a run's loads
#: coalesced), `RUNS_PER_TILE` of them a slice's lane.
IDS_PER_RUN = 16
RUNS_PER_TILE = TILE // (LANES_PER_SLICE * IDS_PER_RUN)
#: A tile's LDS bins: the window's, then a junk word a lane.
BINS_PER_TILE = WINDOW + LANES_PER_SLICE
#: How many slices may share one tile's runs (`slices_per_tile`): powers of
#: two dividing `RUNS_PER_TILE`, at most `SLICES_PER_CTA`.
SLICES_PER_TILE_CHOICES = (1, 2, 4)
assert all(
    RUNS_PER_TILE % g == 0 and SLICES_PER_CTA % g == 0 for g in SLICES_PER_TILE_CHOICES
)
#: `share_cost`'s model of a launch, in a wave's latency, fitted jointly to
#: the stats launch timed at every share and filter: the CTAs past the ones
#: the GPU holds at once fill in as others retire, so the rounds past the
#: first add `ROUND_COST` of a wave's latency each, a part of a round its
#: part ...
ROUND_COST = 0.05
#: ... and a wave's latency, the chain to its first logits word plus its work,
#: grows by a run cost for each run it holds past its first, indexed by how
#: many bounds the batch hands over (`active_bound_count`): none, one of
#: top-k / top-p (the batch's or each request's alike), or both.
RUN_COST_BY_BOUND_COUNT = (0.005, 0.038, 0.054)
NEG_INF = float("-inf")
_CURRENT_STREAM = fx.Stream(None)


def run_span() -> int:
    """Ids from a lane's run to its next: a run of each of the wave's lanes."""
    return wave_of(None) * IDS_PER_RUN


def pair_keys(word):
    """A word of two 16-bit logits -> their keys less ``0x8000``
    (`logits.logit_key`), a signed 16-bit half each: the magnitude
    bits, negated where the sign bit is set. `logits.logit_key_pair` is the
    same keys with ``0x8000``, unsigned halves for packed subtraction."""
    sign = ashr2(word, 15)
    return sub2((word & 0x7FFF7FFF) ^ sign, sign)


def run_words(read: TileRead, lane, run0, count: int, fmt: LogitFormat):
    """Lane ``lane``'s runs ``run0`` .. ``run0 + count`` of a tile
    (`tile_read`), `IDS_PER_RUN` ids of ``fmt`` each, and each run's first id
    within the shard; ids past the shard read as 0 and are masked by their
    id."""
    runs, firsts = [], []
    span = run_span()
    for k in range_constexpr(count):
        first = read.local + (run0 + k) * span + lane * IDS_PER_RUN
        num_words = IDS_PER_RUN // fmt.ids_per_word
        runs.append(load_words(read.rsrc, first, num_words, fmt, read.access))
        firsts.append(first)
    return runs, firsts


def _lane_top(run_max):
    """The lane's max key, from its runs'."""
    top = run_max[0]
    for k in range_constexpr(1, len(run_max)):
        top = fx.max(top, run_max[k])
    return top


def _run_keys(runs, fmt: LogitFormat):
    """Each run's key words: a 16-bit format's `pair_keys`, two keys a word;
    fp32's `logit_key`, one an id."""
    if fmt.key_bits == 32:
        return [[logit_key(word, fmt) for word in run] for run in runs]
    return [[pair_keys(word) for word in run] for run in runs]


def _extremes(keys, fmt: LogitFormat):
    """Each run's max key and the lane's min key, by packed halves for a
    16-bit format."""
    run_max = []
    if fmt.key_bits == 32:
        low = keys[0][0]
        for run in keys:
            top = run[0]
            for k in run[1:]:
                top = fx.max(top, k)
            for k in run:
                low = fx.min(low, k)
            run_max.append(top)
        return run_max, low
    low2 = keys[0][0]
    for run in keys:
        top2 = run[0]
        for k in run[1:]:
            top2 = smax2(top2, k)
        for k in run:
            low2 = smin2(low2, k)
        run_max.append(fx.max(lo_s(top2), hi_s(top2)))
    return run_max, fx.min(lo_s(low2), hi_s(low2))


def _signed_word(word: int) -> int:
    """A 32-bit pattern as the Int32 constant holding it."""
    return word - (1 << 32) if word >> 31 else word


def _neg_inf_bits(fmt: LogitFormat) -> int:
    """-inf of ``fmt`` in each id of a word: an id past the vocabulary to
    the sum."""
    if fmt.key_bits == 32:
        return _signed_word(0x80000000 | fmt.inf_bits)
    return _signed_word((0x8000 | fmt.inf_bits) * 0x10001)


#: The key (`logits.logit_key`) just below fp32 -inf: an id past the
#: vocabulary.
_KEY32_BELOW = -(F32.inf_bits + 1)


#: `_bitfield_select`'s truth table for ``llvm.amdgcn.bitop3`` (sources
#: mask, a, b): a's bit where mask's is set, else b's.
_BITFIELD_SELECT_TABLE = 0xCA


def _bitfield_select(mask, a, b):
    """``a`` where ``mask``'s bits are set, else ``b``, one instruction. A
    target with v_bitop3 (`target.has_bitop3`): one ``v_bitop3_b32`` by its
    intrinsic, a constant ``a`` taken as a register (LLVM's own matching
    takes only 0 and -1 as constant sources, a constant ``a`` costing a
    ``v_xor`` and its result a register more); else the xor form, which
    LLVM selects to one ``v_bfi_b32``."""
    if target.has_bitop3():
        sources = [raw(Int32(v)) for v in (mask, a, b, _BITFIELD_SELECT_TABLE)]
        return Int32(
            llvm.call_intrinsic(T.i32, "llvm.amdgcn.bitop3.i32", sources, [], [])
        )
    b = Int32(b)
    return b ^ ((Int32(a) ^ b) & Int32(mask))


def _negative_half_mask(word):
    """0xFFFF in each half of ``word`` that is negative as int16, else 0."""
    return ashr2(word, 15)


def _masked_run_and_keys(run, run_keys, first, vocab_shard_size, fmt: LogitFormat):
    """``(words, keys)`` standing in for one run of a lane whose ids pass its
    shard's ``vocab_shard_size`` ids or hold a NaN, by packed 16-bit masks
    for a 16-bit format (no lane mask held across the run): an id past the
    shard summed as -inf, its key just below -inf; a NaN summed as itself,
    its key -inf. The count drops both, read back off the stand-ins
    (`_uncounted_halves`).

    The keys stand in off the run's keys as read, ``run_keys`` (`pair_keys`),
    not off its words: each key's distance below +inf's, ``inf - key``
    (unsigned), is at most ``2 inf`` (-inf's) but a NaN's, past it -- capped
    there, a NaN's key is -inf's; a past id's distance one more, its key just
    below -inf."""
    if fmt.key_bits == 32:
        return _masked_run_and_keys32(run, run_keys, first, vocab_shard_size, fmt)
    neg_inf = _neg_inf_bits(fmt)
    inf = splat(fmt.inf_bits)
    neg_inf_distance = _signed_word(2 * fmt.inf_bits * 0x10001)
    below_distance = _signed_word((2 * fmt.inf_bits + 1) * 0x10001)
    # ids this lane's run holds in the shard, less one, both halves
    last = splat(fx.min(fx.max(vocab_shard_size - first, 0), IDS_PER_RUN) - 1)
    sums, keys = [], []
    for i, (word, key_pair) in enumerate(zip(run, run_keys)):
        past = _negative_half_mask(sub2(last, Int32((2 * i) | ((2 * i + 1) << 16))))
        sums.append(_bitfield_select(past, neg_inf, word))
        capped = umin2(sub2(inf, key_pair), neg_inf_distance)
        keys.append(sub2(inf, _bitfield_select(past, below_distance, capped)))
    return sums, keys


def _masked_run_and_keys32(run, run_keys, first, vocab_shard_size, fmt: LogitFormat):
    """`_masked_run_and_keys` of an fp32 run, an id a word."""
    neg_inf = _neg_inf_bits(fmt)
    ids_left = vocab_shard_size - first
    sums, keys = [], []
    for i, (word, key) in enumerate(zip(run, run_keys)):
        past = ids_left <= i
        sums.append(past.select(Int32(neg_inf), word))
        key = is_nan_bits(word).select(Int32(-fmt.inf_bits), key)
        keys.append(past.select(Int32(_KEY32_BELOW), key))
    return sums, keys


@traced
def _masked_runs_and_keys(
    runs, keys, run_max, stand_in, firsts, vocab_shard_size, fmt: LogitFormat
):
    """``(runs, keys, run_max)`` of a wave that is not exact (`_tile_results`):
    each run whose ``stand_in`` flag (wave uniform) is set by its
    `_masked_run_and_keys`s and their max key, the others as read."""
    out_runs, out_keys, out_max = [], [], []
    for k in range_constexpr(len(runs)):
        run, key, top = runs[k], keys[k], run_max[k]
        if stand_in[k]:
            run, key = _masked_run_and_keys(run, key, firsts[k], vocab_shard_size, fmt)
            top = _extremes([key], fmt)[0][0]
        out_runs.append(run)
        out_keys.append(key)
        out_max.append(top)
    return out_runs, out_keys, out_max


def _uncounted_halves(sum_word, key_word, fmt: LogitFormat):
    """0xFFFF in each half `_masked_runs_and_keys` drops from the count, read
    off its stand-ins with no magnitude taken: an id past the vocabulary
    (its key below -inf) or a NaN (its key -inf, its sum not -inf's bits; a
    -inf logit's sum is). The key held at most one above -inf, less that
    bound, plus the sum's flag (1 where -inf's bits, a saturated ``1 - x``
    of the sum's difference from them: LLVM makes an unsigned min with 1 a
    compare a half), is negative exactly there and within int16. For fp32,
    whether the id is dropped."""
    if fmt.key_bits == 32:
        is_neg_inf_key = key_word == -fmt.inf_bits
        return (key_word < -fmt.inf_bits) | (
            is_neg_inf_key & (sum_word != Int32(_neg_inf_bits(fmt)))
        )
    is_neg_inf_sum = sub_sat_u2(splat(1), sum_word ^ _neg_inf_bits(fmt))
    bound = splat(1 - fmt.inf_bits)
    below_bound = sub2(smin2(key_word, bound), bound)
    return _negative_half_mask(add2(below_bound, is_neg_inf_sum))


def _pairwise_tree_sum(values):
    """The pairwise sum of ``values`` (a power of two of them), neighbours
    first: one order however the runs are split over waves (`_lane_sum`)."""
    while len(values) > 1:
        values = [values[i] + values[i + 1] for i in range(0, len(values), 2)]
    return values[0]


def _even_logit(pair, fmt: LogitFormat):
    """The even id's logit of a pair (`_lane_sum`), widened to fp32."""
    if fmt.key_bits == 32:
        return pair[0].bitcast(Float32)
    return logit_bits_to_f32(lo_u(pair), fmt)


def _odd_logit(pair, fmt: LogitFormat):
    """The odd id's logit of a pair (`_lane_sum`), widened to fp32."""
    if fmt.key_bits == 32:
        return pair[1].bitcast(Float32)
    if fmt == F16:
        return half_logit(hi_u(pair))
    return (pair & -65536).bitcast(Float32)


def _lane_sum(runs, m, scale, fmt: LogitFormat):
    """``sum exp2((l - m) scale)`` over a lane's runs, ``m`` at least their
    max. A run's even and odd ids are summed apart
    in id order, the runs' sums by `_pairwise_tree_sum`, so a tile shared by waves
    (`slices_per_tile`) finishes the same tree over their lanes' sums."""
    # Subtract before scaling, as in renorm. Using a rounded m * scale in
    # an FMA can give the maximum itself a nonzero exponent at low T.
    shift = (m == NEG_INF).select(Float32(0.0), m)
    sums = []
    for run in runs:
        even = Float32(0.0)
        odd = Float32(0.0)
        # a 16-bit format's word holds an even and an odd id; fp32's pair
        # of words does
        pairs = run if fmt.key_bits == 16 else list(zip(run[0::2], run[1::2]))
        for pair in pairs:
            even = even + hw_exp2((_even_logit(pair, fmt) - shift) * scale)
            odd = odd + hw_exp2((_odd_logit(pair, fmt) - shift) * scale)
        sums.append(even + odd)
    return _pairwise_tree_sum(sums)


def _first_at(keys, key):
    """The first of the per-id ``keys`` equal to ``key``, by position;
    ``len(keys)`` for none."""
    at = Int32(len(keys))
    for e in range_constexpr(len(keys) - 1, -1, -1):
        at = (keys[e] == key).select(e, at)
    return at


def _run_ids(run_keys, fmt: LogitFormat):
    """A run's per-id keys, from its key words (`_run_keys`)."""
    if fmt.key_bits == 32:
        return list(run_keys)
    return [half(key_pair) for key_pair in run_keys for half in (lo_s, hi_s)]


@traced
def _lowest_at(run_max, top, keys, lane, run0, shared: bool, fmt: LogitFormat):
    """The tile position of the lowest id of the wave's runs (from tile run
    ``run0`` on) whose key is the tile's max key ``top``: its run (the first
    any lane's run max reaches), the first lane there, then the first id of
    that lane's run; `TILE` where none reaches it, only where the wave
    ``shared`` its tile: a wave of the whole tile holds its max."""
    runs = len(run_max)
    run = Int32(runs - 1)
    hit = ballot(run_max[runs - 1] == top)
    for k in range_constexpr(runs - 2, -1, -1):
        found = ballot(run_max[k] == top)
        on = found != 0
        run = on.select(Int32(k), run)
        hit = on.select(found, hit)
    at_lane = i64_words(fx.cttz(hit))[0]
    e = Int32(IDS_PER_RUN)
    for k in range_constexpr(runs):
        reads = run == k
        if const_expr(shared):
            # a wave whose runs miss ``top`` reads none of its ids
            reads = reads & (hit != 0)
        if reads:
            e = _first_at(_run_ids(keys[k], fmt), top)
    pos = (run0 + run) * run_span() + at_lane * IDS_PER_RUN + readlane(e, at_lane)
    return (hit != 0).select(pos, Int32(TILE))


#: The dot weights taking a pair's low, then high, half to four times it,
#: an LDS bin's byte offset (`udot2`): 4 on that half, 0 on the other.
_BIN_OFFSET_WEIGHTS = (4, 4 << 16)


#: The signed dot weights taking a pair's low, then high, half to -4 times
#: it, a key's byte offset from the top's bin (`sdot2`): -4 on that half, 0
#: on the other.
_KEY_OFFSET_WEIGHTS = (-4 & 0xFFFF, -4 << 16)


@traced
def _count_runs(hist, runs, keys, top, lane, stand_in, fmt: LogitFormat):
    """Add the wave's ids to their LDS bins ``top - key``, a bin clamped to
    the lane's junk word a pair at a time. ``stand_in`` None: every run as
    read (exact: no id past the shard, no NaN); else each run's wave-uniform
    flag, a set one counted off its stand-ins (`_masked_runs_and_keys`) with
    a dropped id (`_uncounted_halves`) to the junk word too. A read pair's
    two LDS byte addresses take one signed dot a half (`_count_read`); fp32
    keys go an id at a time (`_count_runs32`)."""
    if const_expr(fmt.key_bits == 32):
        _count_runs32(hist, runs, keys, top, lane, stand_in, fmt)
        return
    hist_at = Int32(fx.ptrtoint(hist))
    junk = splat(WINDOW + lane)
    # bin ``top - max(key, top - WINDOW - lane)``: the window's, else the
    # lane's junk word; its address ``4 top + hist - 4 max(...)``, so a
    # pair's two addresses are one packed max and a signed dot a half (a
    # top within the window of -inf's key bounds no key: clamped)
    lowest = splat(fx.max(top - (WINDOW + lane), -32768))
    at_top = hist_at + 4 * top
    for k in range_constexpr(len(runs)):
        if const_expr(stand_in is None):
            _count_read(keys[k], lowest, at_top)
        else:
            if stand_in[k]:
                _count_stood(runs[k], keys[k], top, junk, hist_at, fmt)
            else:
                _count_read(keys[k], lowest, at_top)


def _count_read(run_keys, lowest, at_top):
    """`_count_runs` of a run as read: its pairs' bins by one packed max,
    each half's byte address ``at_top - 4 key`` by one signed dot. Two pairs'
    four addresses go before their four counts: a dot's reader waits on it,
    an LDS count too, and the group's other three fill that wait."""
    for first in range_constexpr(0, len(run_keys), 2):
        clamped = [smax2(pair, lowest) for pair in run_keys[first : first + 2]]
        ats = [
            sdot2(pair, weights, at_top)
            for pair in clamped
            for weights in _KEY_OFFSET_WEIGHTS
        ]
        for at in ats:
            fx.llvm.atomic_add(lds_ptr(at), Int32(1), syncscope="workgroup")


def _count_stood(run, run_keys, top, junk, hist_at, fmt: LogitFormat):
    """`_count_runs` of a run's stand-ins: a dropped id to the junk word.
    A pair's bins ``top - key``, the junk word past the window, take one
    packed subtract and unsigned min (no half wraps: ``top`` is the tile's
    largest key); each half's count at byte address ``hist_at + 4 bin``
    one dot."""
    for word, key_pair in zip(run, run_keys):
        bins = _bitfield_select(
            _uncounted_halves(word, key_pair, fmt),
            junk,
            umin2(sub2(splat(top), key_pair), junk),
        )
        for weights in _BIN_OFFSET_WEIGHTS:
            at = udot2(bins, weights, hist_at)
            fx.llvm.atomic_add(lds_ptr(at), Int32(1), syncscope="workgroup")


def _window_bin(top, key, lane):
    """A 32-bit ``key``'s bin ``top - key`` within `WINDOW` below the tile's
    max key ``top``, else the lane's junk word: compared as keys, since the
    difference of two keys far apart passes an Int32."""
    return (key > top - WINDOW).select(top - key, WINDOW + lane)


@traced
def _count_runs32(hist, runs, keys, top, lane, stand_in, fmt: LogitFormat):
    """`_count_runs` of fp32 ids, an atomic an id."""
    base = Int32(fx.ptrtoint(hist))
    for k in range_constexpr(len(runs)):
        if const_expr(stand_in is None):
            _count_read32(base, keys[k], top, lane)
        else:
            if stand_in[k]:
                _count_stood32(base, runs[k], keys[k], top, lane, fmt)
            else:
                _count_read32(base, keys[k], top, lane)


def _count_read32(base, run_keys, top, lane):
    """`_count_runs32` of a run as read."""
    for key in run_keys:
        bin_ = _window_bin(top, key, lane)
        fx.llvm.atomic_add(lds_ptr(base + 4 * bin_), Int32(1), syncscope="workgroup")


def _count_stood32(base, run, run_keys, top, lane, fmt: LogitFormat):
    """`_count_runs32` of a run's stand-ins: a dropped id to the junk word."""
    for word, key in zip(run, run_keys):
        bin_ = _uncounted_halves(word, key, fmt).select(
            WINDOW + lane, _window_bin(top, key, lane)
        )
        fx.llvm.atomic_add(lds_ptr(base + 4 * bin_), Int32(1), syncscope="workgroup")


@traced
def _zero_bins(hist, lane, part):
    """Zero a tile's `BINS_PER_TILE` LDS bins: its first wave (``part`` 0)."""
    if part == 0:
        lanes = wave_of(None)
        for r in range_constexpr(BINS_PER_TILE // lanes):
            fx.ptr_store(Int32(0), hist + (lane + lanes * r))


def _count_flat(hist, top, low, lane, ids: int, fmt: LogitFormat):
    """Add a lane's ``ids`` ids, every one of key ``low``, to their bin
    ``top - low`` (clamped to the lane's junk word) in one atomic."""
    if const_expr(fmt.key_bits == 32):
        bin_ = _window_bin(top, low, lane)
    else:
        bin_ = fx.min(top - low, WINDOW + lane)
    at = Int32(fx.ptrtoint(hist)) + 4 * bin_
    fx.llvm.atomic_add(lds_ptr(at), Int32(ids), syncscope="workgroup")


@traced
def _count_window(
    hist, runs, keys, top, lane, exact, stand_in, low, flat, fmt: LogitFormat
):
    """Count the wave's ids whose key lies within `WINDOW` below the tile's
    max key ``top`` into the tile's LDS bins ``top - key`` (`_zero_bins`);
    one out of it adds to the lane's junk word. ``exact``: no run is a
    stand-in; else ``stand_in`` the runs that are (`_masked_runs_and_keys`).
    A lane whose ids share one key (``flat``: its max key its min key
    ``low``) adds them in one atomic (`_count_flat`), so lanes on one bin
    meet once a lane, not once an id."""
    if exact:
        if flat:
            _count_flat(hist, top, low, lane, len(runs) * IDS_PER_RUN, fmt)
        else:
            _count_runs(hist, runs, keys, top, lane, None, fmt)
    else:
        _count_runs(hist, runs, keys, top, lane, stand_in, fmt)


class TileStats(NamedTuple):
    """The statistics of each slot tile (a slot's tile): tensors on the host,
    their pointers where a kernel stores them (`TileStatsOut`)."""

    tile_max: torch.Tensor  # (num_slot_tiles,) fp32: the raw max
    tile_argmax: torch.Tensor  # (num_slot_tiles,) int32: the lowest id holding it
    tile_exp_sum: torch.Tensor  # (num_slot_tiles,) fp32: sum exp2((l - max) scale)
    counts: torch.Tensor  # (num_slot_tiles, WINDOW) int16


class TileStatsOut(NamedTuple):
    """Where `slot_tile_stats` stores a slot tile's statistics: into each of
    ``copies`` (a `TileStats` of pointers), as their readers' ``access``
    says (`hand_off.store_for`): the verify's own scratch, read by its next
    launch, or every TP rank's copy of the mono LM head's, read by the
    peers' CTAs of the same launch."""

    copies: tuple
    access: HandOffAccess


def _store_counts(hist, out: TileStatsOut, slot_tile, lane):
    """The wave's window counts, two int16 a word, the `WINDOW` / 2 words
    over the wave's lanes (four a wave64's lane), four a store into each of
    ``out``'s copies."""
    n = WINDOW // 2 // wave_of(None)
    words = []
    for i in range_constexpr(n):
        at = hist + (2 * n * lane + 2 * i)
        words.append((fx.ptr_load(at) & 0xFFFF) | (fx.ptr_load(at + 1) << 16))
    for q in range_constexpr(n // 4):
        for stats in out.copies:
            store_for(
                out.access,
                fx.Vector.from_elements(words[4 * q : 4 * q + 4], Int32),
                rsrc(stats.counts),
                slot_tile * (WINDOW // 2) + (n * lane if q == 0 else n * lane + 4 * q),
            )


@traced
def _tile_results(
    sm, hist, runs, keys, run_max, low, exactness, slot_tile, first, out, ctx
):
    """The slot tile's results from its waves' runs (`run_words`, ``exactness``
    ``(exact, stand_in)``: where not exact the ``stand_in`` runs their
    `_masked_runs_and_keys`), their key words, each run's max key and the
    lane's min key ``low``:
    its max and lowest id at it (the tile's first id ``first`` on), where
    ``counted`` its window of key counts, and its sum. A tile of one wave
    needs no barrier; one of ``waves_per_tile`` waves (a wave32 tile, or one
    shared, `slices_per_tile`) meets twice in LDS: for the tile's max key,
    then for the lowest position and each lane's sum (`_pairwise_tree_sum`
    finishing the run tree), its first wave storing into ``out``
    (`TileStatsOut`)."""
    sampled, scale, counted, lane, wave, part, waves_per_tile, fmt = ctx
    lanes = wave_of(None)
    lane_top = _lane_top(run_max)
    top = intrinsic_lane_max(lane_top)
    lead = wave - part
    if counted:
        _zero_bins(hist, lane, part)
    if const_expr(waves_per_tile > 1):
        if lane == 0:
            fx.ptr_store(top, sm.tops.ptr + wave)
        gpu.barrier()
        for i in range_constexpr(waves_per_tile):
            top = fx.max(top, fx.ptr_load(sm.tops.ptr + lead + i))
    tile_max = key_logit(top, fmt)
    pos = _lowest_at(
        run_max, top, keys, lane, part * len(run_max), waves_per_tile > 1, fmt
    )
    if counted:
        exact, stand_in = exactness
        _count_window(
            hist, runs, keys, top, lane, exact, stand_in, low, lane_top == low, fmt
        )
    total = Float32(0.0)
    if sampled:
        total = _lane_sum(runs, tile_max, scale, fmt)
    if const_expr(waves_per_tile > 1):
        if lane == 0:
            fx.ptr_store(pos, sm.pos.ptr + wave)
        fx.ptr_store(total, sm.sums.ptr + wave * lanes + lane)
        gpu.barrier()
        pos = fx.ptr_load(sm.pos.ptr + lead)
        for i in range_constexpr(1, waves_per_tile):
            pos = fx.min(pos, fx.ptr_load(sm.pos.ptr + lead + i))
        lane_sums = []
        for i in range_constexpr(waves_per_tile):
            lane_sums.append(fx.ptr_load(sm.sums.ptr + (lead + i) * lanes + lane))
        total = _pairwise_tree_sum(lane_sums)
    if part == 0:
        if counted:
            _store_counts(hist, out, slot_tile, lane)
        if sampled:
            total = wave_sum(total)
        if lane == 0:
            for c in range_constexpr(len(out.copies)):
                tile_max_at = rsrc(out.copies[c].tile_max)
                store_for(out.access, tile_max, tile_max_at, slot_tile)
                argmax_id = first + pos
                argmax_at = rsrc(out.copies[c].tile_argmax)
                store_for(out.access, argmax_id, argmax_at, slot_tile)
                if sampled:
                    exp_sum_at = rsrc(out.copies[c].tile_exp_sum)
                    store_for(out.access, total, exp_sum_at, slot_tile)


@functools.cache
def stats_smem(num_threads: int, slices_per_tile: int, wave_size: int):
    """The LDS of a CTA of ``num_threads`` threads, waves of ``wave_size``
    lanes, each tile shared by ``slices_per_tile`` slices (`slot_tile_stats`'
    ``sm``): `BINS_PER_TILE` bins a tile of the CTA, a word a wave for the
    tile's max key and lowest position, a word a thread for its sum."""
    num_waves = num_threads // wave_size
    tiles_per_cta = num_threads // LANES_PER_SLICE // slices_per_tile

    @fx.struct
    class Smem:
        hist: fx.Array[Int32, tiles_per_cta * BINS_PER_TILE, 16]
        tops: fx.Array[Int32, num_waves, 16]
        pos: fx.Array[Int32, num_waves, 16]
        sums: fx.Array[Float32, num_threads, 16]

    return Smem


@traced
def slot_tile_stats(
    sm, read: TileRead, request, slot_tile, threads, out: TileStatsOut, fmt
):
    """A slot tile's statistics (module doc) from its wave's share of the
    tile, read as ``read`` says (`logits.tile_read`), stored into ``out``:
    the statistics launch's stage, and the mono LM head's over its own vocab
    shard. ``request``: the request's temperature and whether it counts the
    window (`sampling_filter.writes_window_counts`); ``slot_tile``: ``(slot,
    tile, num_tiles)``, the tile's index among the token's ``num_tiles``;
    ``threads``: the lane, the wave in the CTA, its part of the tile's
    ``waves_per_tile`` waves and the ``runs_per_wave`` runs a part reads;
    ``sm`` a `stats_smem` allocated. Every share of a tile leaves the same
    bits (`_tile_results`)."""
    temp, counted = request
    slot, tile, num_tiles = slot_tile
    lane, wave, part, runs_per_wave, waves_per_tile = threads
    runs, firsts = run_words(read, lane, part * runs_per_wave, runs_per_wave, fmt)
    sampled = temp > SAMPLER_EPS
    scale = uniform_f32(exp2_scale(temp))
    keys = _run_keys(runs, fmt)
    run_max, low = _extremes(keys, fmt)
    clean = (_lane_top(run_max) <= fmt.inf_bits) & (low >= -fmt.inf_bits)
    no_nan = ballot(~clean) == 0
    # a run stands in where it passes the shard, every run where the wave
    # read a NaN: a tile's runs inside its shard stay as read
    ends = [
        read.local + (part * runs_per_wave + k + 1) * run_span()
        for k in range(runs_per_wave)
    ]
    stand_in = [~(no_nan & (end <= read.vocab_shard_size)) for end in ends]
    exact = no_nan & (ends[-1] <= read.vocab_shard_size)
    if ~exact:
        # the count reads ``low`` only where exact: the read keys'
        runs, keys, run_max = _masked_runs_and_keys(
            runs, keys, run_max, stand_in, firsts, read.vocab_shard_size, fmt
        )
    _tile_results(
        sm,
        sm.hist.ptr + (wave // waves_per_tile) * BINS_PER_TILE,
        runs,
        keys,
        run_max,
        low,
        (exact, stand_in),
        slot * num_tiles + tile,
        read.first,
        out,
        (sampled, scale, counted, lane, wave, part, waves_per_tile, fmt),
    )


@functools.cache
def _build_stats(
    slots_per_req: int,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    geometry: LogitShards,
    slices_per_tile: int,
    fmt: LogitFormat,
):
    assert slices_per_tile in SLICES_PER_TILE_CHOICES, slices_per_tile
    # a wave's runs of its tile, its tile's ``waves_per_tile`` waves'
    runs_per_wave = RUNS_PER_TILE // slices_per_tile
    lanes = wave_of(None)
    waves_per_tile = slices_per_tile * (LANES_PER_SLICE // lanes)
    Smem = stats_smem(THREADS, slices_per_tile, lanes)

    name = stats_symbol(
        slots_per_req,
        filtered,
        has_per_req_top_k,
        has_per_req_top_p,
        geometry,
        slices_per_tile,
        fmt,
    )

    # the arguments ordered for the scalar cache: no two consecutive
    # kernarg reads of a block more than 64 bytes apart, else the backend's
    # perf hint limits the waves; temperatures, cu_num_draft_tokens and
    # num_tiles, read at every build's entry, straddle a line boundary, so
    # every line is first read, and missed, at the entry; vocab_size between
    # the strides, read with them in the tile's block: a lone dword the
    # backend sinks to its use
    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def stats(
        logits: Int64,
        top_k_ptr: Int64,
        top_p_ptr: Int64,
        vocab_shard_stride: Int32,
        vocab_size: Int32,
        logits_stride: Int32,
        top_k_val: Int32,
        top_p_val: Float32,
        temperatures: Int64,
        cu_num_draft_tokens: Int64,
        num_tiles: Int32,
        tile_max_out: Int64,
        tile_argmax_out: Int64,
        tile_exp_sum_out: Int64,
        counts_out: Int64,
    ):
        tid = fx.thread_idx.x
        lane = tid % lanes
        wave = uniform(tid // lanes)
        slot = fx.block_idx.x
        part = wave % waves_per_tile
        tile = (
            fx.block_idx.y * (SLICES_PER_CTA // slices_per_tile)
            + wave // waves_per_tile
        )
        sm = fx.SharedAllocator().allocate(Smem).peek()
        # the request's own reads, issued with its span's, all before the
        # tile's: none waits on another, the tile's waits cover them
        temp = uniform_f32(ld_f32(temperatures, slot // slots_per_req))
        counted = False
        if const_expr(filtered):
            counted = writes_window_counts(
                temp,
                *request_filter(
                    slot // slots_per_req,
                    top_k_ptr,
                    top_k_val,
                    top_p_ptr,
                    top_p_val,
                    has_per_req_top_k,
                    has_per_req_top_p,
                ),
                vocab_size,
            )
        (_, slot_in_req, _, num_draft_tokens), base = slot_span_and_logits_base(
            slot,
            cu_num_draft_tokens,
            LogitsArgs(logits, logits_stride),
            slots_per_req,
            fmt,
        )
        keep_issued()
        if (slot_in_req <= num_draft_tokens) & (tile < num_tiles):
            token_logits = StepTokenLogits(base, vocab_shard_stride)
            slot_tile_stats(
                sm,
                tile_read(token_logits, tile, geometry, vocab_size, fmt),
                (temp, counted),
                (slot, tile, num_tiles),
                (lane, wave, part, runs_per_wave, waves_per_tile),
                TileStatsOut(
                    (
                        TileStats(
                            tile_max_out, tile_argmax_out, tile_exp_sum_out, counts_out
                        ),
                    ),
                    ACROSS_LAUNCHES,
                ),
                fmt,
            )

    @launcher(name)
    def launch(
        logits: Int64,
        top_k_ptr: Int64,
        top_p_ptr: Int64,
        vocab_shard_stride: Int32,
        vocab_size: Int32,
        logits_stride: Int32,
        top_k_val: Int32,
        top_p_val: Float32,
        temperatures: Int64,
        cu_num_draft_tokens: Int64,
        num_slots: Int32,
        num_tiles: Int32,
        tile_max_out: Int64,
        tile_argmax_out: Int64,
        tile_exp_sum_out: Int64,
        counts_out: Int64,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        stats(
            logits,
            top_k_ptr,
            top_p_ptr,
            vocab_shard_stride,
            vocab_size,
            logits_stride,
            top_k_val,
            top_p_val,
            temperatures,
            cu_num_draft_tokens,
            num_tiles,
            tile_max_out,
            tile_argmax_out,
            tile_exp_sum_out,
            counts_out,
        ).launch(
            grid=(
                num_slots,
                (num_tiles * slices_per_tile + SLICES_PER_CTA - 1) // SLICES_PER_CTA,
            ),
            block=(THREADS,),
            stream=stream,
        )

    return launch


def tile_stats_layout(num_slot_tiles: int) -> TileStats:
    """The regions of ``num_slot_tiles`` slot tiles."""
    return TileStats(
        Region((num_slot_tiles,), torch.float32),
        Region((num_slot_tiles,), torch.int32),
        Region((num_slot_tiles,), torch.float32),
        Region((num_slot_tiles, WINDOW), torch.int16),
    )


def stats_cta_count(num_slots: int, num_tiles: int, share: int) -> int:
    """A launch's CTAs (a tile group of a slot each) at ``share``."""
    return num_slots * -(-num_tiles * share // SLICES_PER_CTA)


def active_bound_count(filters) -> int:
    """How many of top-k and top-p a batch's ``filters`` (`RequestFilters`) hand
    over: a per-request one counts whatever its entries hold, the batch's
    one where it bounds."""
    _, top_k_val, _, top_p_val = filters.kernel_args
    top_k = filters.has_per_req_top_k or top_k_enabled(top_k_val)
    top_p = filters.has_per_req_top_p or top_p_enabled(top_p_val)
    return int(top_k) + int(top_p)


def wave_cost(share: int, bound_count: int) -> float:
    """A wave's latency at ``share`` (`share_cost`'s unit: a wave of one
    run): its ``bound_count``'s `RUN_COST_BY_BOUND_COUNT` a run past its
    first."""
    return 1 + RUN_COST_BY_BOUND_COUNT[bound_count] * (RUNS_PER_TILE // share - 1)


def share_cost(rounds: float, share: int, bound_count: int) -> float:
    """A launch's time at ``share`` whose CTAs take ``rounds`` rounds of the
    ones the GPU holds at once, in a wave's latency (`ROUND_COST`)."""
    return wave_cost(share, bound_count) * (1 + ROUND_COST * max(rounds - 1, 0))


def slices_per_tile(num_slots: int, num_tiles: int, resident, bound_count: int) -> int:
    """Slices a tile's runs are split over for ``num_slots`` slots: the one
    of `SLICES_PER_TILE_CHOICES` whose launch `share_cost` holds the
    shortest, a tie to the fewer rounds of the CTAs the GPU holds at once
    (``resident(share)``, that share's build's,
    `code_objects.launcher_ctas_per_cu`). Sharing a tile over more waves
    shortens each (fewer runs), and adds CTAs, past the ones held at once a
    round more. Asked from the most down, stopping where no smaller share's
    wave alone could beat the best. Every share gives a slot tile the same
    bits (`_tile_results`), and the warmup builds them all
    (`warmup_every_share`)."""
    best = None
    for share in reversed(SLICES_PER_TILE_CHOICES):
        if best is not None and best[0] < wave_cost(share, bound_count):
            break
        rounds = stats_cta_count(num_slots, num_tiles, share) / resident(share)
        cost = (share_cost(rounds, share, bound_count), rounds, share)
        best = cost if best is None else min(best, cost)
    return best[2]


def stats_launcher(layout: LogitLayout, filters, slots_per_req: int, share: int):
    """The statistics build that a launch at ``share`` slices a tile runs
    (`slices_per_tile`), over logits laid as ``layout`` for a batch of
    ``slots_per_req`` slots a request filtered as ``filters``
    (`RequestFilters`): the one map of a share to its build, the launch's
    and the warmup's (`warmup_every_share`)."""
    return _build_stats(
        slots_per_req,
        filters.filtered,
        filters.has_per_req_top_k,
        filters.has_per_req_top_p,
        layout.geometry,
        share,
        layout.fmt,
    )


def _resident_ctas(layout: LogitLayout, launch, plain: tuple) -> int:
    """CTAs of ``launch``'s build the GPU holds at once, the build compiled
    without a launch the first time it is asked
    (`code_objects.launcher_ctas_per_cu`; ``plain`` its arguments, the
    stream last)."""
    return compute_units(layout.device) * launcher_ctas_per_cu(launch, plain)


def _stats_args(
    layout: LogitLayout, values: StepValues, slot_tiles: TileStats, num_slots: int
) -> tuple:
    """The statistics launch's arguments over ``num_slots`` slots into
    ``slot_tiles``, alike at every share; ``layout`` the logits' and
    ``values`` the step's (`ratio_verify`)."""
    geometry = layout.geometry
    arg = VerifyArg
    return (
        *step_args(
            values, arg.LOGITS, arg.TOP_K_PTR, arg.TOP_P_PTR, arg.VOCAB_SHARD_STRIDE
        ),
        geometry.vocab_size,
        layout.logits_stride,
        *step_args(values, arg.TOP_K_VAL, arg.TOP_P_VAL),
        *step_args(values, arg.TEMPERATURES, arg.CU_NUM_DRAFT_TOKENS),
        num_slots,
        geometry.num_tiles,
        slot_tiles.tile_max.data_ptr(),
        slot_tiles.tile_argmax.data_ptr(),
        slot_tiles.tile_exp_sum.data_ptr(),
        slot_tiles.counts.data_ptr(),
    )


def softmax_tile_stats_from_logits(
    layout: LogitLayout,
    values: StepValues,
    filters,
    slot_tiles: TileStats,
    num_slots: int,
    slots_per_req: int,
) -> None:
    """Launch the statistics over the batch's ``num_slots`` slots
    (``slots_per_req`` a request) into ``slot_tiles``, at the share its width
    and bounds pick (`slices_per_tile`); ``layout`` the logits' and
    ``values`` the step's (`ratio_verify`)."""
    args = _stats_args(layout, values, slot_tiles, num_slots)
    stream = torch.cuda.current_stream()
    plain = (*launch_replay.plain_values(args), stream)

    def resident(share: int) -> int:
        launch = stats_launcher(layout, filters, slots_per_req, share)
        return _resident_ctas(layout, launch, plain)

    share = slices_per_tile(
        num_slots, layout.geometry.num_tiles, resident, active_bound_count(filters)
    )
    launch_replay.launch(
        stats_launcher(layout, filters, slots_per_req, share), *args, stream
    )


def warmup_every_share(
    layout: LogitLayout,
    values: StepValues,
    filters,
    slot_tiles: TileStats,
    num_slots: int,
    slots_per_req: int,
) -> None:
    """The statistics launched once at every share of
    `SLICES_PER_TILE_CHOICES` (`softmax_tile_stats_from_logits`' arguments),
    each build's occupancy taken first as `slices_per_tile` asks it: the
    build a serving batch's width and bounds pick is then compiled and
    launched already, whichever it is. Every share leaves the same
    statistics (`_tile_results`)."""
    args = _stats_args(layout, values, slot_tiles, num_slots)
    stream = torch.cuda.current_stream()
    plain = (*launch_replay.plain_values(args), stream)
    for share in SLICES_PER_TILE_CHOICES:
        launch = stats_launcher(layout, filters, slots_per_req, share)
        _resident_ctas(layout, launch, plain)
        launch_replay.launch(launch, *args, stream)
