# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The routing of K3's decode instance D (DP attention, EP MoE through
MegaMoE), one wave a token, bit for bit what D's production routing writes:
AITER's ``biased_grouped_topk`` with one expert group, which on gfx1250 runs
``topk_reg_mw_kernel`` (csrc/kernels/topk_softmax_kernels_group.cu, built
without fast math).

D does not route with HERD (ATOM keeps AITER's HERD drop to TP: no expert
mask, no DP gather), so this is the plain top-16 of 896 sigmoid scores:

* ``sig = rcp(1 + exp2(t))``, ``t = fma(-log2e_hi, x, -log2e_lo * x)`` of the
  bf16 logit ``x`` (``sigmoid_neg_log2e``);
* the score ``sig + bias`` (FP32 bias), keyed by ``float_order_key``, a NaN
  score keyed as -inf;
* the picks by descending key, ties by ascending ``legacy_topk_tie_rank`` (the
  legacy wave64 DPP order at WARP_SIZE 32);
* their sigmoids renormalized: the serial sum in pick order, then each times
  the IEEE ``1 / sum`` (Kimi-K3's routed scale is 1);
* a pad row (at or past the device's valid-row count): ids -1, weights 0.

The search is ``stage_route``'s (moe_gfx1250): the 16th-largest lane maximum
bounds the picks, the survivors are compacted into the wave's LDS and ranked
by one bitonic sort by key, then tie rank. Past ``SLOTS`` survivors (ties at
the bound) a pick at a time by wave arg-max, as the production fallback does.
"""

import math
import struct

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from atom.models.kimi_k3.mono.kernels.stages.moe_gfx1250 import (
    SLOTS,
    WAVE,
    _bitonic_descending,
    _count_tree,
    _umax_tree,
)
from atom.mono.device.ops import (
    CM_DEV,
    bf_hi,
    bf_lo,
    butterfly,
    hw_exp2,
    hw_rcp,
    lane_gather,
    readlane,
    rsrc,
    traced,
)
from atom.mono.plan.architecture import GFX1250

EXPERTS = 896
TOPK = 16
# A lane's experts: quads ``lane + WAVE r`` (``r < QUADS``), expert ``4 quad + i``,
# as topk_reg_mw_kernel's lanes hold them.
QUADS = EXPERTS // (4 * WAVE)
PER_LANE = 4 * QUADS
assert QUADS * 4 * WAVE == EXPERTS
# A wave's LDS: three words a survivor slot (key, expert, sigmoid).
ROUTE_WORDS = 3 * SLOTS
# float_order_key(-inf): the least key a score takes.
NEG_INF_KEY = 0x007FFFFF
# Past every tie rank (< 2048): a dead survivor slot's.
DEAD_TIE = 1 << 12


def _f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def neg_log2e_split() -> tuple[float, float]:
    """``(kNegLog2eHi, kNegLog2eLo)``: the float of -log2(e), then the float of
    what the double has past it."""
    c_log2e = 1.0 / math.log(2.0)
    hi = _f32(-c_log2e)
    return hi, _f32(-c_log2e - hi)


def legacy_tie_rank(expert: int) -> int:
    """``legacy_topk_tie_rank`` at WARP_SIZE 32 (the host mirror, for tests)."""
    quad = expert >> 2
    lane = quad & (WAVE - 1)
    local = ((quad // WAVE) << 2) | (expert & 3)
    low2 = (lane & 3) ^ (3 if lane & 4 else 0)
    bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2
    return ((((~lane) & 0x38) | bit2 | low2) << 5) | local


def _lane_rank(lane):
    """``legacy_topk_lane_rank`` of a wave32 lane, the tie rank's high bits."""
    low2 = (lane & 3) ^ ((lane & 4) != 0).select(fx.Int32(3), fx.Int32(0))
    bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2
    return ((~lane) & 0x38) | bit2 | low2


def _tie_rank(lane, index: int):
    """``legacy_topk_tie_rank`` of the lane's expert ``index`` (quad
    ``lane + WAVE (index // 4)``, element ``index % 4``)."""
    return (_lane_rank(lane) << 5) | fx.Int32(index)


def _order_key(score):
    """``float_order_key`` of a score, a NaN keyed as -inf."""
    bits = (score + fx.Float32(0.0)).bitcast(fx.Int32)
    key = fx.Uint32((bits < fx.Int32(0)).select(~bits, bits | fx.Int32(-2147483648)))
    live = score == score  # noqa: PLR0124 - NaN check
    return live.select(key, fx.Uint32(NEG_INF_KEY))


def _sigmoid(logit):
    """``sigmoid_neg_log2e`` of a bf16 logit (held as its f32)."""
    hi, lo = neg_log2e_split()
    t = fx.Float32(fmath.fma(fx.Float32(hi), logit, fx.Float32(lo) * logit))
    return hw_rcp(fx.Float32(1.0) + hw_exp2(t))


def _umax(a, b):
    return (a > b).select(a, b)


def _wave_umax(value):
    return butterfly(value, GFX1250.reduction_offsets, _umax, GFX1250)


@traced
def _load_row(logits, bias, token, lane):
    """The lane's 28 ``(key, sigmoid)`` of ``token``'s row, its expert
    ``index`` being ``4 (lane + WAVE (index // 4)) + index % 4``. The logits at
    device scope (other CTAs of the launch wrote them), the bias through the
    caches."""
    keys, sigmoids = [], []
    for r in range_constexpr(QUADS):
        quad = lane + WAVE * r
        words = fx.Vector(
            bo.buffer_load(
                rsrc(logits),
                (token * EXPERTS + 4 * quad) // 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        gains = fx.Vector(
            bo.buffer_load(rsrc(bias), 4 * quad, vec_width=4, dtype=T.f32)
        )
        for i in range_constexpr(4):
            word = fx.Int32(words[i // 2])
            logit = bf_lo(word) if i % 2 == 0 else bf_hi(word)
            sig = _sigmoid(logit)
            keys.append(_order_key(sig + fx.Float32(gains[i])))
            sigmoids.append(sig)
    return keys, sigmoids


def _expert(lane, index: int):
    return 4 * (lane + WAVE * (index // 4)) + index % 4


@traced
def _ranked(keys, sigmoids, bound, kept, survivors, red, lane, registers):
    """``(expert, sigmoid)`` of pick ``lane`` among the ``survivors`` keys at
    or above ``bound`` (``kept`` of them this lane's): compacted into the
    wave's LDS slots, then one bitonic sort by key, then tie rank."""
    slot = kept
    for step in range_constexpr(5):
        shift = 1 << step
        below = lane_gather(slot, fx.max(lane - shift, 0))
        slot = slot + (lane >= shift).select(below, fx.Int32(0))
    slot = slot - kept
    for index in range_constexpr(PER_LANE):
        if keys[index] >= bound:
            fx.ptr_store(keys[index].bitcast(fx.Float32), red + slot * 3)
            fx.ptr_store(
                fx.Int32(_expert(lane, index)).bitcast(fx.Float32), red + slot * 3 + 1
            )
            fx.ptr_store(sigmoids[index], red + slot * 3 + 2)
            slot = slot + 1
    sort_keys, auxes = [], []
    for r in range_constexpr(registers):
        entry = lane + r * WAVE
        live = entry < survivors
        sort_keys.append(
            live.select(
                fx.Uint32(fx.ptr_load(red + entry * 3).bitcast(fx.Int32)), fx.Uint32(0)
            )
        )
        expert = fx.ptr_load(red + entry * 3 + 1).bitcast(fx.Int32)
        quad = expert >> 2
        rank = (_lane_rank(quad & (WAVE - 1)) << 5) | (
            ((quad // WAVE) << 2) | (expert & 3)
        )
        auxes.append(live.select(rank, fx.Int32(DEAD_TIE)) * SLOTS + entry)
    sort_keys, auxes = _bitonic_descending(sort_keys, auxes, lane)
    entry = auxes[0] % SLOTS
    return (
        fx.ptr_load(red + entry * 3 + 1).bitcast(fx.Int32),
        fx.ptr_load(red + entry * 3 + 2),
    )


@traced
def _argmax_picks(keys, sigmoids, lane):
    """``topk_reg_mw_kernel``'s fallback, a pick a round: the wave's largest
    live key, its ties by tie rank; a round with no live key left takes the
    least unused id below 32 at weight 0. ``(expert, sigmoid)`` of pick
    ``lane``."""
    # a -inf or NaN score is never picked (every key is at least -inf's)
    high = [(k > fx.Uint32(NEG_INF_KEY)).select(k, fx.Uint32(0)) for k in keys]
    low = [
        fx.Uint32(((~_tie_rank(lane, index)) << 16) | _expert(lane, index))
        for index in range(PER_LANE)
    ]
    taken = fx.Uint32(0)
    my_expert = fx.Int32(0)
    my_sigmoid = fx.Float32(0.0)
    for k in range_constexpr(TOPK):
        hmax = _wave_umax(_umax_tree(high))
        lmax = _wave_umax(
            _umax_tree([(h == hmax).select(w, fx.Uint32(0)) for h, w in zip(high, low)])
        )
        has = hmax != fx.Uint32(0)
        unused = ~taken
        from_k = unused & (fx.Uint32(0xFFFFFFFF) << fx.Uint32(k))
        pool = (from_k != fx.Uint32(0)).select(from_k, unused)
        filler = fx.Int32(fx.ctpop((pool & (fx.Uint32(0) - pool)) - fx.Uint32(1)))
        pick = has.select(fx.Int32(lmax & fx.Uint32(0xFFFF)), filler)
        taken = taken | (pick < 32).select(
            fx.Uint32(1) << fx.Uint32(pick), fx.Uint32(0)
        )
        # the picked expert's sigmoid, from the lane holding it (>= 0: as bits)
        mine = fx.Uint32(0)
        for index in range_constexpr(PER_LANE):
            mine = mine | (low[index] == lmax).select(
                fx.Uint32(sigmoids[index].bitcast(fx.Int32)), fx.Uint32(0)
            )
        sig = fx.Int32(_wave_umax(mine)).bitcast(fx.Float32)
        high = [(w == lmax).select(fx.Uint32(0), h) for h, w in zip(high, low)]
        my_expert = (lane == k).select(pick, my_expert)
        my_sigmoid = (lane == k).select(has.select(sig, fx.Float32(0.0)), my_sigmoid)
    return my_expert, my_sigmoid


@traced
def dp_route_row(logits, bias, token, lane, red):
    """Wave's routing of a real row ``token``: lane ``k < 16``'s pick (expert,
    weight) of the bf16 ``logits[token, :896]`` and the FP32 ``bias[896]``,
    as ``emit_dp_route`` stores them (lanes past 15: weight 0). ``red``: the
    wave's ``ROUTE_WORDS`` of LDS."""
    keys, sigmoids = _load_row(logits, bias, token, lane)
    bound = _bitonic_descending([_umax_tree(keys)], [fx.Int32(0)], lane)[0][0]
    bound = fx.Uint32(readlane(fx.Int32(bound), TOPK - 1))
    kept = _count_tree([key >= bound for key in keys])
    survivors = readlane(
        butterfly(kept, GFX1250.reduction_offsets, architecture=GFX1250), 0
    )
    my_expert = fx.Int32(0)
    my_sigmoid = fx.Float32(0.0)
    if survivors <= SLOTS:
        if survivors <= WAVE:
            one = _ranked(keys, sigmoids, bound, kept, survivors, red, lane, 1)
            my_expert = one[0]
            my_sigmoid = one[1]
        else:
            two = _ranked(keys, sigmoids, bound, kept, survivors, red, lane, 2)
            my_expert = two[0]
            my_sigmoid = two[1]
    else:
        picks = _argmax_picks(keys, sigmoids, lane)
        my_expert = picks[0]
        my_sigmoid = picks[1]
    weight = (lane < TOPK).select(my_sigmoid, fx.Float32(0.0))
    total = readlane(weight, 0)
    for item in range_constexpr(1, TOPK):
        total = total + readlane(weight, item)
    scaled = weight * (fx.Float32(1.0) / total)
    out = (total > fx.Float32(0.0)).select(scaled, fx.Float32(0.0))
    return my_expert, out


@traced
def emit_dp_route(logits, bias, ids, weights, token, valid, lane, red):
    """Wave's routing of ``token``: ``ids[token, :16]`` (i32) and
    ``weights[token, :16]`` (f32) from the bf16 ``logits[token, :896]`` and the
    FP32 ``bias[896]``; ``valid`` the step's real rows (a row past it is
    padding). ``red``: the wave's ``ROUTE_WORDS`` of LDS."""
    if token >= valid:
        if lane < TOPK:
            bo.buffer_store(fx.Int32(-1), rsrc(ids), token * TOPK + lane)
            bo.buffer_store(fx.Float32(0.0), rsrc(weights), token * TOPK + lane)
    else:
        my_expert, out = dp_route_row(logits, bias, token, lane, red)
        if lane < TOPK:
            bo.buffer_store(my_expert, rsrc(ids), token * TOPK + lane)
            bo.buffer_store(out, rsrc(weights), token * TOPK + lane)
