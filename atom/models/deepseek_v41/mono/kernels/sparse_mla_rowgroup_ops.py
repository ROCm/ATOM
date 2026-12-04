# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Device helpers of the MXFP8 sparse MLA decode kernel (``sparse_mla_rowgroup``)
that are its own: the barrier that drains this wave's LDS accesses, the
cross-lane reduce over the four 16-lane rows, the scaled FP8 MFMA in its
operand form, the global-to-LDS DMA, the tile swizzle and the softmax-state
combine. Raw pointer access is ``atom.mono.device.pointers``'."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import Vector as Vec

from atom.mono.device.ops import ordered_barrier, permlane_swap, ring_release

NEG_INF = float("-inf")


def pick(cond, a, b):
    """``a`` where ``cond`` else ``b``, element by element over lists of f32 x 4."""
    return [
        Vec.from_elements(
            [cond.select(fx.Float32(x[e]), fx.Float32(y[e])) for e in range(4)],
            fx.Float32,
        )
        for x, y in zip(a, b)
    ]


def barrier(drain_lds=True):
    """The workgroup barrier; ``drain_lds``: this wave's LDS accesses done
    first (its stores seen past it). Without, a read may still be in flight
    (its own wait comes before its use)."""
    if drain_lds:
        ring_release()
    else:
        ordered_barrier()


def bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def maxf(a, b):
    return fx.Float32(fx.arith.maximumf(fx.Float32(a), fx.Float32(b)))


def addf(a, b):
    return fx.Float32(a) + fx.Float32(b)


def xlane4(x, op):
    """``op`` over lanes L, L ^ 16, L ^ 32, L ^ 48, broadcast to all four."""
    a, b = permlane_swap(32, bits(x), bits(x))
    m = op(as_f32(a), as_f32(b))
    a, b = permlane_swap(16, bits(m), bits(m))
    return op(as_f32(a), as_f32(b))


def exp2(x):
    return fx.Float32(_rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def cat8(lo4, hi4):
    return Vec.from_elements(
        [lo4[k] for k in range(4)] + [hi4[k] for k in range(4)], fx.Int32
    )


def mfma16s(a8, b8, acc4, sa, sb):
    """v_mfma_scale_f32_16x16x128_f8f6f4, e4m3 x e4m3, A's E8M0 ``sa`` and B's
    ``sb`` (low bytes): lane (i, g) holds A[i][16 g ..] and A[i][64 + 16 g ..]
    of the step and scales block g (K 32 g ..) of row i; D[4 g + r][i]."""
    try:
        e4m3 = _ir.Attribute.parse("#rocdl.matrix_format<fp8_e4m3>")
    except _ir.MLIRError:
        e4m3 = _ir.Attribute.parse("#rocdl<matrix_format fp8_e4m3>")
    sel = _ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0)
    return Vec(
        _rocdl_ods.mfma_scale_f32_16x16x128_f8f6f4(
            Vec.make_type(4, fx.Float32),
            fx.as_ir_value(a8), fx.as_ir_value(b8), fx.as_ir_value(acc4),
            e4m3, e4m3, sel, fx.as_ir_value(fx.Int32(sa)), sel, fx.as_ir_value(fx.Int32(sb)),
        ).result
    )  # fmt: skip


def dma(src, dst, size):
    """global_load_async_lds of ``size`` bytes a lane (LDS from ``dst`` + lane x size)."""
    _rocdl_ods.global_load_async_lds(
        src, dst, size, 0, aux=_ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0)
    )


def swz(row):
    """A row's 16-byte piece index is XORed with this: bits 0-1 of the row, bit
    2 = row bit 2 ^ row bit 4 (8 consecutive rows on distinct pieces)."""
    return (row & 3) | ((((row >> 2) ^ (row >> 4)) & 1) << 2)


def combine(s0, s1):
    """Two softmax states (m, l, acc vectors) in this order: the max, then each
    one's sum and accumulators by 2^(m_s - m) (0 for an empty state)."""
    m0, l0, a0 = s0
    m1, l1, a1 = s1
    neg_inf = fx.Float32(NEG_INF)
    m = maxf(m0, m1)
    w0 = (m0 > neg_inf).select(exp2(m0 - m), fx.Float32(0.0))
    w1 = (m1 > neg_inf).select(exp2(m1 - m), fx.Float32(0.0))
    l_ = fx.math.fma(l1, w1, l0 * w0)
    acc = [
        Vec.from_elements(
            [
                fx.math.fma(fx.Float32(y[e]), w1, fx.Float32(x[e]) * w0)
                for e in range(4)
            ],
            fx.Float32,
        )
        for x, y in zip(a0, a1)
    ]
    return m, l_, acc
