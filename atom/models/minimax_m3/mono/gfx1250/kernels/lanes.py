# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a lane of this directory's kernels does to packed bf16, a group-32 MXFP8 quant and LDS."""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

BLOCK = 256  # lanes a workgroup
WAVE = 32


def _bf_lo(w):
    return (w << fx.Int32(16)).bitcast(fx.Float32)


def _bf_hi(w):
    return (w & fx.Int32(-65536)).bitcast(fx.Float32)


def _f2bf2(lo, hi):
    """Two fp32 -> packed bf16 bits (round to nearest even)."""
    v = Vec.from_elements([lo, hi], fx.Float32)
    return Vec(v.to(fx.BFloat16).bitcast(fx.Int32))[0]


def _lds_barrier():
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def _mx_code(amax):
    """E8M0 code of a group whose |max| is ``amax``: ceil pow2 of amax / 448, amax at least 1e-10."""
    a = fx.Float32(amax)
    a = (a < fx.Float32(1e-10)).select(fx.Float32(1e-10), a)
    scaled = a * fx.Int32(0x3B124925).bitcast(fx.Float32)  # fp32(1 / 448)
    bits = scaled.bitcast(fx.Int32)
    return (bits >> fx.Int32(23)) + ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(
        fx.Int32(1), fx.Int32(0)
    )


def _fabs(v):
    return (fx.Float32(v).bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)).bitcast(fx.Float32)


def _amax8(packed):
    """The largest magnitude of eight packed bf16 (four dwords) as its bf16 bits: without the sign they order as
    integers do."""
    a = Vec.from_elements([w & fx.Int32(0x7FFF7FFF) for w in packed], fx.Int32)
    a = Vec(a.bitcast(fx.Int16))
    m = Vec.from_elements([a[0], a[1]], fx.Int16)
    for c in range(1, 4):
        m = fx.max(m, Vec.from_elements([a[2 * c], a[2 * c + 1]], fx.Int16))
    w = Vec(m.bitcast(fx.Int32))[0]
    return fx.max(w & fx.Int32(0xFFFF), w >> fx.Int32(16))


def _mxfp8(packed):
    """Eight bf16 (four dwords) of a lane as group-32 MXFP8, the group four consecutive lanes: (two dwords of E4M3,
    the group's E8M0 code). gfx1250's scaled convert divides by the group scale and rounds to nearest even; the
    scale keeps every value within 448."""
    m = _amax8(packed)
    m = fx.max(m, m.shuffle_xor(fx.Int32(1), fx.Int32(WAVE)))
    m = fx.max(m, m.shuffle_xor(fx.Int32(2), fx.Int32(WAVE)))
    code = _mx_code((m << fx.Int32(16)).bitcast(fx.Float32))
    v = Vec.from_elements(packed, fx.Int32).bitcast(fx.BFloat16)
    q = fx.rocdl.cvt_scalef32_pk8_fp8_bf16(
        T.vec(2, T.i32),
        fx.as_ir_value(v),
        fx.as_ir_value((code << fx.Int32(23)).bitcast(fx.Float32)),
    )
    return Vec(getattr(q, "result", q)), code
