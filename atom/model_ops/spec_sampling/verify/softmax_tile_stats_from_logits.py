# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Softmax statistics of each tile of the logits (`ratio_verify`'s first
launch, its one read of the logits), a FlyDSL kernel.

A tile's runs split over `slices_per_tile` slices (`LANES_PER_SLICE` lanes: a
wave64, two wave32s), the CTA's `SLICES_PER_CTA` slices over consecutive tiles
of a slot's token logits, the token's logits read
straight from the step's logits (`logits.slot_span_and_logits_base`), no
gathered copy. A token's logits lie as `logits.LogitShards` says (whole; the
vocab shards the pure-DP head's exchange left; a gathered TP head's logits as
their per-shard view while the drafter has a peer buffer,
`peer_logits.shard_view`; or the TP ranks' peer buffers), its tiles cut
per shard and read through `logits.tile_read`. A tile is `TILE` ids, the
same in every batch; a lane holds `RUNS_PER_TILE` runs of `IDS_PER_RUN`
consecutive ids of it, so every sum here runs in one order whatever else the
batch holds. Per slot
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

Over the TP ranks' peer buffers with a `logits.StatsPush` (``push`` builds),
each rank's grid covers its own vocab shard's tiles alone, read where its LM
head wrote them (`logits.own_tile_read`), and stores each slot tile's
results into every rank's regions at the slot tile's place (`_push_deltas`):
the same tiles, read by the same code, so the same bits as one rank reading
every shard, at one shard's reads a rank (none across the fabric). The verify
waits on the ranks' flags (`StatsPush.sync`) before anything reads them.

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
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, T, as_ir_value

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
    TileRead,
    half_logit,
    is_nan_bits,
    key_logit,
    load_words,
    logit_bits_to_f32,
    logit_key,
    own_tile_read,
    slot_span_and_logits_base,
    tile_read,
)
from atom.mono.device.halves import (
    ashr2,
    hi_s,
    hi_u,
    lo_s,
    lo_u,
    mad2,
    smax2,
    smin2,
    splat,
    sub2,
    umin2,
)
from atom.mono.device.lane_max import lane_max
from atom.mono.device.ops import (
    ballot,
    hw_exp2,
    i64_words,
    launcher,
    ld_f32,
    pin_s,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_f32,
    vector_memory_landed,
    wave_of,
    wave_sum,
)
from atom.mono.device.pointers import lds_ptr, raw, scalar_load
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
# `_count_runs` takes a bin's LDS byte address in a 16-bit half.
assert SLICES_PER_CTA * BINS_PER_TILE * 4 <= 1 << 16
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
        runs.append(load_words(read.rsrc, first, IDS_PER_RUN // fmt.ids_per_word, fmt))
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
    the sum, a NaN to the keys (tied at -inf)."""
    if fmt.key_bits == 32:
        return _signed_word(0x80000000 | fmt.inf_bits)
    return _signed_word((0x8000 | fmt.inf_bits) * 0x10001)


def _below_bits(fmt: LogitFormat) -> int:
    """Bits whose key lies just below -inf, in each id of a word: an id past
    the vocabulary to the keys."""
    return _signed_word((0x8000 | (fmt.inf_bits + 1)) * 0x10001)


#: The key (`logits.logit_key`) just below fp32 -inf: an id past the
#: vocabulary.
_KEY32_BELOW = -(F32.inf_bits + 1)


def _bitfield_select(mask, a, b):
    """``a`` where ``mask``'s bits are set, else ``b``: one v_bfi_b32, as
    asm so LLVM does not fold a sign mask feeding it back into a compare
    and select a half, each compare a lane mask held."""
    return Int32(
        llvm.inline_asm(
            T.i32,
            [as_ir_value(Int32(v)) for v in (mask, a, b)],
            "v_bfi_b32 $0, $1, $2, $3",
            "=v,v,v,v",
        )
    )


def _negative_half_mask(word):
    """0xFFFF in each half of ``word`` that is negative as int16, else 0."""
    return ashr2(word, 15)


def _nan_half_mask(word, fmt: LogitFormat):
    """0xFFFF in each half of ``word`` holding a NaN, else 0."""
    return _negative_half_mask(sub2(splat(fmt.inf_bits), word & 0x7FFF7FFF))


def _masked_run_and_keys(run, first, vocab_shard_size, fmt: LogitFormat):
    """``(words, keys)`` standing in for one run of a lane whose ids pass its
    shard's ``vocab_shard_size`` ids or hold a NaN, by packed 16-bit masks
    for a 16-bit format (no lane mask held across the run): an id past the
    shard summed as -inf, its key just below -inf; a NaN summed as itself,
    its key -inf. The count drops both, read back off the stand-ins
    (`_uncounted_halves`)."""
    if fmt.key_bits == 32:
        return _masked_run_and_keys32(run, first, vocab_shard_size, fmt)
    neg_inf, below = _neg_inf_bits(fmt), _below_bits(fmt)
    # ids this lane's run holds in the shard, less one, both halves
    last = splat(fx.min(fx.max(vocab_shard_size - first, 0), IDS_PER_RUN) - 1)
    sums, keys = [], []
    for i, word in enumerate(run):
        past = _negative_half_mask(sub2(last, Int32((2 * i) | ((2 * i + 1) << 16))))
        # each word's stand-ins from the last: the word dies here
        s = _bitfield_select(past, neg_inf, word)
        sums.append(s)
        keys.append(
            pair_keys(
                _bitfield_select(
                    past, below, _bitfield_select(_nan_half_mask(s, fmt), neg_inf, s)
                )
            )
        )
    return sums, keys


def _masked_run_and_keys32(run, first, vocab_shard_size, fmt: LogitFormat):
    """`_masked_run_and_keys` of an fp32 run, an id a word."""
    neg_inf = _neg_inf_bits(fmt)
    ids_left = vocab_shard_size - first
    sums, keys = [], []
    for i, word in enumerate(run):
        past = ids_left <= i
        s = past.select(Int32(neg_inf), word)
        sums.append(s)
        key = is_nan_bits(s).select(Int32(-fmt.inf_bits), logit_key(s, fmt))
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
            run, key = _masked_run_and_keys(run, firsts[k], vocab_shard_size, fmt)
            top = _extremes([key], fmt)[0][0]
        out_runs.append(run)
        out_keys.append(key)
        out_max.append(top)
    return out_runs, out_keys, out_max


def _uncounted_halves(sum_word, key_word, fmt: LogitFormat):
    """0xFFFF in each half `_masked_runs_and_keys` drops from the count: a NaN (its sum
    stand-in) or an id past the vocabulary (its key below -inf; a positive
    key clamped to 0 first, so the int16 difference cannot wrap). For fp32,
    whether the id is dropped."""
    if fmt.key_bits == 32:
        return is_nan_bits(sum_word) | (key_word < -fmt.inf_bits)
    below = sub2(smin2(key_word, 0), splat(-fmt.inf_bits))
    return _nan_half_mask(sum_word, fmt) | _negative_half_mask(below)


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
    max, as one fma and one exp an id: a run's even and odd ids summed apart
    in id order, the runs' sums by `_pairwise_tree_sum`, so a tile shared by waves
    (`slices_per_tile`) finishes the same tree over their lanes' sums."""
    c = (m == NEG_INF).select(Float32(0.0), 0.0 - m * scale)
    sums = []
    for run in runs:
        even = Float32(0.0)
        odd = Float32(0.0)
        # a 16-bit format's word holds an even and an odd id; fp32's pair
        # of words does
        pairs = run if fmt.key_bits == 16 else list(zip(run[0::2], run[1::2]))
        for pair in pairs:
            even = even + hw_exp2(fx.fma(_even_logit(pair, fmt), scale, c))
            odd = odd + hw_exp2(fx.fma(_odd_logit(pair, fmt), scale, c))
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


def _mad_half(a, b: int, c, high: bool):
    """The low (``high`` False) or high half of ``a``, sign-extended, times
    ``b`` plus the word ``c``, wave-uniform: one ``v_mad_i32_i16`` selecting
    the half by ``op_sel``, as asm, since LLVM spends a separate extraction
    on the half. ``b`` an inline constant (-16 .. 64)."""
    assert -16 <= b <= 64, b
    return Int32(
        llvm.inline_asm(
            T.i32,
            [raw(Int32(a)), raw(Int32(c))],
            f"v_mad_i32_i16 $0, $1, {b}, $2 op_sel:[{int(high)},0,0,0]",
            "=v,v,s",
        )
    )


def _add_pair(byte):
    """One LDS count each for the two bins whose byte addresses are the
    halves of ``byte``."""
    for half in (lo_u, hi_u):
        fx.llvm.atomic_add(lds_ptr(half(byte)), Int32(1), syncscope="workgroup")


@traced
def _count_runs(hist, runs, keys, top, lane, stand_in, fmt: LogitFormat):
    """Add the wave's ids to their LDS bins ``top - key``, a bin clamped to
    the lane's junk word a pair at a time. ``stand_in`` None: every run as
    read (exact: no id past the shard, no NaN); else each run's wave-uniform
    flag, a set one counted off its stand-ins (`_masked_runs_and_keys`) with
    a dropped id (`_uncounted_halves`) to the junk word too. A read pair's
    two LDS byte addresses take one multiply-add a half (`_mad_half`); fp32
    keys go an id at a time (`_count_runs32`)."""
    if const_expr(fmt.key_bits == 32):
        _count_runs32(hist, runs, keys, top, lane, stand_in, fmt)
        return
    hist_at = Int32(fx.ptrtoint(hist))
    junk = splat(WINDOW + lane)
    at = splat(hist_at)
    # bin ``top - max(key, top - WINDOW - lane)``: the window's, else the
    # lane's junk word; its address ``4 top + hist - 4 max(...)``, so a
    # pair's two addresses are one packed max and a multiply-add a half
    # (a top within the window of -inf's key bounds no key: clamped)
    lowest = splat(fx.max(top - (WINDOW + lane), -32768))
    at_top = hist_at + 4 * top
    for k in range_constexpr(len(runs)):
        if const_expr(stand_in is None):
            _count_read(keys[k], lowest, at_top)
        else:
            if stand_in[k]:
                _count_stood(runs[k], keys[k], top, junk, at, fmt)
            else:
                _count_read(keys[k], lowest, at_top)


def _count_read(run_keys, lowest, at_top):
    """`_count_runs` of a run as read: its pairs' bins by one packed max,
    each half's byte address ``at_top - 4 key`` by one multiply-add."""
    for key_pair in run_keys:
        clamped = smax2(key_pair, lowest)
        for high in (False, True):
            at = _mad_half(clamped, -4, at_top, high)
            fx.llvm.atomic_add(lds_ptr(at), Int32(1), syncscope="workgroup")


def _count_stood(run, run_keys, top, junk, at, fmt: LogitFormat):
    """`_count_runs` of a run's stand-ins: a dropped id to the junk word."""
    for word, key_pair in zip(run, run_keys):
        pair = umin2(sub2(splat(top), key_pair), junk)
        pair = _bitfield_select(_uncounted_halves(word, key_pair, fmt), junk, pair)
        _add_pair(mad2(pair, 4, at))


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


def _store_counts(hist, counts_outs, slot_tile, lane):
    """The wave's window counts, two int16 a word, the `WINDOW` / 2 words
    over the wave's lanes (four a wave64's lane), four a store, into each of
    ``counts_outs`` (this rank's region, or every rank's)."""
    n = WINDOW // 2 // wave_of(None)
    words = []
    for i in range_constexpr(n):
        at = hist + (2 * n * lane + 2 * i)
        words.append((fx.ptr_load(at) & 0xFFFF) | (fx.ptr_load(at + 1) << 16))
    for counts_out in counts_outs:
        for q in range_constexpr(n // 4):
            bo.buffer_store(
                fx.Vector.from_elements(words[4 * q : 4 * q + 4], Int32),
                rsrc(counts_out),
                slot_tile * (WINDOW // 2) + (n * lane if q == 0 else n * lane + 4 * q),
            )


def _pushed(out, delta):
    """``out``'s region in the rank ``delta`` bytes off (`_push_deltas`), or
    ``out`` itself (``delta`` None)."""
    return out if delta is None else out + delta


def _push_deltas(peer_bases, rank, num_ranks: int):
    """Bytes from this rank's peer buffer to each rank's, wave uniform
    (`logits.StatsPush`): its statistics' regions lie at one offset in every
    rank's buffer. Scalar loads, waited for where the stores use them."""
    mine = scalar_load(peer_bases + Int64(rank) * 8, Int64)
    return [scalar_load(peer_bases + 8 * r, Int64) - mine for r in range(num_ranks)]


@traced
def _tile_results(
    sm,
    hist,
    runs,
    keys,
    run_max,
    low,
    exactness,
    slot_tile,
    first,
    outs,
    ctx,
    push_deltas=None,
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
    finishing the run tree), its first wave storing: into this rank's
    regions, or with ``push_deltas`` (`_push_deltas`) into every rank's."""
    tile_max_out, tile_argmax_out, tile_exp_sum_out, counts_out = outs
    sampled, scale, counted, lane, wave, part, waves_per_tile, fmt = ctx
    lanes = wave_of(None)
    lane_top = _lane_top(run_max)
    top = lane_max(lane_top)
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
        # each rank's region (`_push_deltas`), or this rank's alone
        deltas = [None] if push_deltas is None else push_deltas
        if counted:
            _store_counts(
                hist, [_pushed(counts_out, d) for d in deltas], slot_tile, lane
            )
        if sampled:
            total = wave_sum(total)
        if lane == 0:
            for i in range_constexpr(len(deltas)):
                d = deltas[i]
                bo.buffer_store(tile_max, rsrc(_pushed(tile_max_out, d)), slot_tile)
                bo.buffer_store(
                    first + pos, rsrc(_pushed(tile_argmax_out, d)), slot_tile
                )
                if sampled:
                    bo.buffer_store(
                        total, rsrc(_pushed(tile_exp_sum_out, d)), slot_tile
                    )
        if const_expr(push_deltas is not None):
            # landed in every rank's buffer before the wave ends: the flag
            # kernel after this launch (`StatsPush.sync`) then announces them
            vector_memory_landed()


@functools.cache
def _build_stats(
    slots_per_req: int,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    geometry: LogitShards,
    slices_per_tile: int,
    fmt: LogitFormat,
    push: bool = False,
):
    assert slices_per_tile in SLICES_PER_TILE_CHOICES, slices_per_tile
    # ``push``: the grid covers this rank's shard's tiles alone, read where
    # its LM head wrote them, the results stored into every rank's regions
    # (`logits.StatsPush`)
    assert not push or geometry.peer_tables, geometry
    tiles_per_shard = geometry.tiles_per_vocab_shard
    # a wave's runs of its tile, its tile's ``waves_per_tile`` waves'
    runs_per_wave = RUNS_PER_TILE // slices_per_tile
    lanes = wave_of(None)
    waves = THREADS // lanes
    waves_per_tile = slices_per_tile * (LANES_PER_SLICE // lanes)

    @fx.struct
    class Smem:
        hist: fx.Array[Int32, SLICES_PER_CTA // slices_per_tile * BINS_PER_TILE, 16]
        tops: fx.Array[Int32, waves, 16]
        pos: fx.Array[Int32, waves, 16]
        sums: fx.Array[Float32, THREADS, 16]

    name = stats_symbol(
        slots_per_req,
        filtered,
        has_per_req_top_k,
        has_per_req_top_p,
        geometry,
        slices_per_tile,
        fmt,
        push,
    )
    # the tiles a slot's CTAs cover
    grid_tiles = tiles_per_shard if push else None

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def stats(
        logits: Int64,
        logits_stride: Int32,
        cu_num_draft_tokens: Int64,
        temperatures: Int64,
        top_k_ptr: Int64,
        top_k_val: Int32,
        top_p_ptr: Int64,
        top_p_val: Float32,
        tile_max_out: Int64,
        tile_argmax_out: Int64,
        tile_exp_sum_out: Int64,
        counts_out: Int64,
        vocab_size: Int32,
        num_tiles: Int32,
        vocab_shard_stride: Int32,
        peer_bases: Int64,
        rank: Int32,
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
        live_tile = tile < num_tiles
        push_deltas = None
        if const_expr(push):
            # the rank's own shard's tiles: tile ``rank * tiles_per_shard``
            # on, as every rank's statistics number them
            live_tile = tile < tiles_per_shard
            tile = rank * tiles_per_shard + tile
            push_deltas = _push_deltas(peer_bases, rank, geometry.num_vocab_shards)
        sm = fx.SharedAllocator().allocate(Smem).peek()
        # the request's own reads, issued with its span's: none waits on
        # another (the kernel arguments held here, or LLVM reads them past
        # the span's wait)
        temp = uniform_f32(ld_f32(temperatures, slot // slots_per_req))
        counted = False
        if const_expr(filtered):
            counted = writes_window_counts(
                temp,
                *request_filter(
                    slot // slots_per_req,
                    top_k_ptr,
                    pin_s(top_k_val),
                    top_p_ptr,
                    pin_s(top_p_val.bitcast(Int32)).bitcast(Float32),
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
        if (slot_in_req <= num_draft_tokens) & live_tile:
            if const_expr(push):
                read = own_tile_read(base, tile, geometry, fmt)
            else:
                read = tile_read(
                    base, tile, geometry, vocab_shard_stride, vocab_size, fmt
                )
            runs, firsts = run_words(
                read, lane, part * runs_per_wave, runs_per_wave, fmt
            )
            sampled = temp > SAMPLER_EPS
            # held here, while the tile's loads are out: LLVM would sink the
            # division to its first use, past them
            scale = pin_s(exp2_scale(temp).bitcast(Int32)).bitcast(Float32)
            keys = _run_keys(runs, fmt)
            run_max, low = _extremes(keys, fmt)
            clean = (_lane_top(run_max) <= fmt.inf_bits) & (low >= -fmt.inf_bits)
            no_nan = ballot(~clean) == 0
            # a run stands in where it passes the shard, every run where the
            # wave read a NaN: a tile's runs inside its shard stay as read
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
                (tile_max_out, tile_argmax_out, tile_exp_sum_out, counts_out),
                (sampled, scale, counted, lane, wave, part, waves_per_tile, fmt),
                push_deltas,
            )

    @launcher(name)
    def launch(
        logits: Int64,
        logits_stride: Int32,
        cu_num_draft_tokens: Int64,
        temperatures: Int64,
        top_k_ptr: Int64,
        top_k_val: Int32,
        top_p_ptr: Int64,
        top_p_val: Float32,
        tile_max_out: Int64,
        tile_argmax_out: Int64,
        tile_exp_sum_out: Int64,
        counts_out: Int64,
        vocab_size: Int32,
        num_slots: Int32,
        num_tiles: Int32,
        vocab_shard_stride: Int32,
        peer_bases: Int64,
        rank: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        tiles = num_tiles if grid_tiles is None else grid_tiles
        stats(
            logits,
            logits_stride,
            cu_num_draft_tokens,
            temperatures,
            top_k_ptr,
            top_k_val,
            top_p_ptr,
            top_p_val,
            tile_max_out,
            tile_argmax_out,
            tile_exp_sum_out,
            counts_out,
            vocab_size,
            num_tiles,
            vocab_shard_stride,
            peer_bases,
            rank,
        ).launch(
            grid=(
                num_slots,
                (tiles * slices_per_tile + SLICES_PER_CTA - 1) // SLICES_PER_CTA,
            ),
            block=(THREADS,),
            stream=stream,
        )

    return launch


class TileStats(NamedTuple):
    """The statistics of each slot tile (a slot's tile)."""

    tile_max: torch.Tensor  # (num_slot_tiles,) fp32: the raw max
    tile_argmax: torch.Tensor  # (num_slot_tiles,) int32: the lowest id holding it
    tile_exp_sum: torch.Tensor  # (num_slot_tiles,) fp32: sum exp2((l - max) scale)
    counts: torch.Tensor  # (num_slot_tiles, WINDOW) int16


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
        layout.push is not None,
    )


def stats_grid_tiles(layout: LogitLayout) -> int:
    """The tiles of a token a launch over ``layout`` covers: its own shard's
    where each rank takes its own (`logits.StatsPush`), else every tile."""
    geometry = layout.geometry
    if layout.push is not None:
        return geometry.tiles_per_vocab_shard
    return geometry.num_tiles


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
    ``values`` the step's (`ratio_verify`). A push's ``slot_tiles`` are its
    own regions: its stores land at their offset in every rank's buffer."""
    push = layout.push
    assert push is None or (
        slot_tiles.tile_max.data_ptr() == push.stats.tile_max.data_ptr()
    ), "a push stores into its own regions (logits.StatsPush)"
    geometry = layout.geometry
    arg = VerifyArg
    return (
        *step_args(values, arg.LOGITS),
        layout.logits_stride,
        *step_args(
            values,
            arg.CU_NUM_DRAFT_TOKENS,
            arg.TEMPERATURES,
            arg.TOP_K_PTR,
            arg.TOP_K_VAL,
            arg.TOP_P_PTR,
            arg.TOP_P_VAL,
        ),
        slot_tiles.tile_max.data_ptr(),
        slot_tiles.tile_argmax.data_ptr(),
        slot_tiles.tile_exp_sum.data_ptr(),
        slot_tiles.counts.data_ptr(),
        geometry.vocab_size,
        num_slots,
        geometry.num_tiles,
        *step_args(values, arg.VOCAB_SHARD_STRIDE),
        0 if layout.push is None else layout.push.peer_bases,
        0 if layout.push is None else layout.push.tp_rank,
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
        num_slots, stats_grid_tiles(layout), resident, active_bound_count(filters)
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
