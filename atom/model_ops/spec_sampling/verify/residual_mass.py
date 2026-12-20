# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fp64 mass arithmetic the chain's verdict, block rule and sample share
(`chain_speculative_sampling_from_renorm`).

The stored ids' residual ``relu(w p_f - q)`` (`residual_f32`) on a fixed fp64
grid (`round_down_to_residual_grid`), so its sums are exact and alike in any order: the
chain's residual masses (the block rule's per draft, the sample position's)
and its running sums over the stored ids are sums of the same grid values,
and a sample's target lands among the stored ids exactly where their running
sums say it does.

And fp64 values across lanes: moved as two words, a residual's sum over a
CTA in one exchange (`cta_residual_sums`)."""

import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import Float32, Float64, Int32, Int64

from atom.model_ops.spec_sampling.verify.layout import cta_waves
from atom.mono.device.ops import (
    i64_of,
    i64_words,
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


def cta_residual_sums(wave_sums_ptr, first, gaps, num_entries, lane, wave):
    """Each of ``gaps`` summed over the CTA: ``gap(e)`` a thread's entry
    ``e`` of its ``num_entries``, a residual on the residual grid (0 past
    its count, as
    `chain_speculative_sampling_from_renorm.mask_q_candidates_past_count`
    gives it), summed over the thread's entries, then the CTA in one
    exchange (`store_wave_grid_sums` at ``first``, `cta_grid_sum`)."""
    sums = []
    for gap in gaps:
        own = Float64(0.0)
        for e in range_constexpr(num_entries):
            own = own + gap(e)
        sums.append(own)
    store_wave_grid_sums(wave_sums_ptr, first, sums, lane, wave)
    return [cta_grid_sum(wave_sums_ptr, first + i) for i in range(len(sums))]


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
