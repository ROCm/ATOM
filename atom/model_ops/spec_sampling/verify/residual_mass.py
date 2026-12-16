# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fp64 mass arithmetic the chain's verdict, block rule and sample share
(`chain_speculative_sampling_from_renorm`).

The stored ids' residual ``relu(w p_f - q)`` on a fixed fp64 grid
(`residual_on_grid`), so its sums are exact and alike in any order: the
chain's residual masses (the block rule's per draft, the sample position's)
and its running sums over the stored ids are sums of the same grid values,
and a sample's target lands among the stored ids exactly where their running
sums say it does.

And fp64 values across lanes: moved as two words, an fp64 prefix in lane
order and over the CTA in thread order."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl.expr import gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import Float32, Float64, Int32, Int64

from atom.model_ops.spec_sampling.verify.layout import cta_waves
from atom.mono.device.ops import (
    WAVE64,
    i64_of,
    i64_words,
    lane_gather,
    permlane_swap,
    readlane,
    traced,
    wave_of,
    wave_offsets,
    xshfl,
)

#: The residual grid is 2^-RESIDUAL_GRID_BITS. Invariant: a grid value is
#: below 2 and a row holds at most 2^10 of them, so every partial sum is a
#: multiple of the grid below 2^12 -- 53 bits, exact in fp64 whatever the
#: order.
RESIDUAL_GRID_BITS = 41


def residual_f32(weight, p, q):
    """``relu(weight p - q)``, fp32, fused: the value
    `round_down_to_residual_grid` takes."""
    return relu(fmath.fma(weight, p, -q))


def round_down_to_residual_grid(r):
    """An fp32 residual truncated to the residual grid, as fp64."""
    scaled = Float64(r) * float(2**RESIDUAL_GRID_BITS)
    return fmath.trunc(scaled) * float(2.0**-RESIDUAL_GRID_BITS)


def residual_on_grid(weight, p, q):
    """``relu(weight p - q)`` (fp32, fused) truncated to the residual grid,
    as fp64."""
    return round_down_to_residual_grid(residual_f32(weight, p, q))


def _add_xor_lane_f64(v, off):
    """``v`` plus lane ``lane ^ off``'s: DPP within a row, v_permlane*_swap
    across rows, both words of the fp64."""
    lo, hi = i64_words(v.bitcast(Int64))
    if off < 16:
        return v + i64_of(xshfl(lo, off), xshfl(hi, off)).bitcast(Float64)
    alo, blo = permlane_swap(off, lo, lo)
    ahi, bhi = permlane_swap(off, hi, hi)
    return i64_of(alo, ahi).bitcast(Float64) + i64_of(blo, bhi).bitcast(Float64)


def wave_sum_grid_values(vs):
    """Each of ``vs`` (fp64 sums of grid values) summed over the wave's
    lanes, side by side; exact, so in any order."""
    for off in wave_offsets():
        vs = [_add_xor_lane_f64(v, off) for v in vs]
    return vs


@traced
def store_wave_grid_sums(wave_sums_ptr, first, vs, lane, wave):
    """Each of a thread's ``vs`` (fp64 sums of grid values) summed over its
    wave (`wave_sum_grid_values`) and stored for `cta_grid_sum`, then one
    barrier: value i's waves at words ``(first + i) * cta_waves`` on of
    ``wave_sums_ptr``."""
    num_waves = cta_waves(wave_of(None))
    wave_sums = wave_sum_grid_values(vs)
    if lane == 0:
        for i in range_constexpr(len(wave_sums)):
            at = (first + i) * num_waves + wave
            fx.ptr_store(wave_sums[i].bitcast(Int64), wave_sums_ptr + at)
    gpu.barrier()


def cta_grid_sum(wave_sums_ptr, index):
    """Value ``index``'s sum over the CTA (`store_wave_grid_sums`' words
    ``index * cta_waves`` on, ``index`` with its ``first``): the waves'
    added in wave order."""
    num_waves = cta_waves(wave_of(None))
    total = Float64(0.0)
    for v in range_constexpr(num_waves):
        at = index * num_waves + v
        total = total + fx.ptr_load(wave_sums_ptr + at).bitcast(Float64)
    return total


def relu(x):
    """``max(x, 0)``, NaN to 0 (maxnum)."""
    return (x > 0.0).select(x, Float32(0.0))


def f64_to_words(x):
    w = fx.Vector.from_elements([Float64(x)], Float64).bitcast(Int32)
    return w[0], w[1]


def f64_from_words(lo, hi):
    return fx.Vector.from_elements([Int32(lo), Int32(hi)], Int32).bitcast(Float64)[0]


def readlane_f64(x, lane):
    """Lane ``lane``'s fp64 ``x`` (wave-uniform)."""
    lo, hi = f64_to_words(x)
    return f64_from_words(readlane(lo, lane), readlane(hi, lane))


def wave_inclusive_prefix_f64(x):
    """Inclusive prefix sum of an fp64 over the wave's lanes in lane order
    (`ops.wave_prefix_dpp`'s steps on both words; shifted-in zeros are
    +0.0): the 16-lane rows' prefixes, then the rows joined -- a wave64 by
    the row broadcasts 15 and 31, a wave32 (no row broadcast) by row 0's
    total added to row 1. The sums are exact on the residual grid, so either
    join gives the same bits."""
    is_wave64 = wave_of(None) == WAVE64
    steps = ((0x111, 0xF), (0x112, 0xF), (0x114, 0xF), (0x118, 0xF))
    if is_wave64:
        steps += ((0x142, 0xA), (0x143, 0xC))
    for ctrl, rows in steps:
        lo, hi = f64_to_words(x)
        slo = Int32(update_dpp_i32(Int32(0), lo, ctrl, rows, 0xF, False))
        shi = Int32(update_dpp_i32(Int32(0), hi, ctrl, rows, 0xF, False))
        x = x + f64_from_words(slo, shi)
    if is_wave64:
        return x
    row_0_total = readlane_f64(x, 15)
    return (Int32(gpu.lane_id()) >= 16).select(x + row_0_total, x)


def _wave_exclusive_from_inclusive_f64(incl, lane):
    """The exclusive prefix from an inclusive one: lane - 1's (0 at lane 0)."""
    lo, hi = f64_to_words(incl)
    src = fx.max(lane - 1, 0)
    moved = f64_from_words(lane_gather(lo, src), lane_gather(hi, src))
    return (lane == 0).select(Float64(0.0), moved)


@traced
def block_exclusive_prefix_f64(wave_totals_ptr, own, lane, wave):
    """The exclusive prefix of each thread's fp64 ``own`` over the CTA in
    thread order: the wave's prefix, then the waves' totals before it, one
    barrier (``wave_totals_ptr`` needs `cta_waves` Int64)."""
    incl = wave_inclusive_prefix_f64(own)
    if lane == wave_of(None) - 1:
        fx.ptr_store(incl.bitcast(Int64), wave_totals_ptr + wave)
    gpu.barrier()
    off = _wave_exclusive_from_inclusive_f64(incl, lane)
    for v in range_constexpr(cta_waves(wave_of(None)) - 1):
        total = fx.ptr_load(wave_totals_ptr + v).bitcast(Float64)
        off = (v < wave).select(off + total, off)
    return off
