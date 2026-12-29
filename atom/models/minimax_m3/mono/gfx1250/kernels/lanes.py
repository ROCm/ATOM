# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What a lane of this directory's kernels does to packed bf16, a group-32 MXFP8 quant and LDS. Apart from
``ep_combine_tail.py``, whose barrier is MoRI's: a kernel that shares only these runs without MoRI.
"""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

BLOCK = 256  # lanes a workgroup
PACK = 16  # bytes a lane: 8 bf16
WAVE = 32


def _bf_lo(w):
    return (w << fx.Int32(16)).bitcast(fx.Float32)


def _bf_hi(w):
    return (w & fx.Int32(-65536)).bitcast(fx.Float32)


def _f2bf2(lo, hi):
    """Two fp32 -> packed bf16 bits (round to nearest even, the same convert as ``ep_combine_fused``)."""
    v = Vec.from_elements([lo, hi], fx.Float32)
    return Vec(v.to(fx.BFloat16).bitcast(fx.Int32))[0]


def _lds_barrier():
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def _mx_code(amax):
    """E8M0 code of a group whose |max| is ``amax`` (k5: floor 1e-10, ceil pow2 of amax / 448)."""
    a = fx.Float32(amax)
    a = (a < fx.Float32(1e-10)).select(fx.Float32(1e-10), a)
    scaled = a * fx.Int32(0x3B124925).bitcast(fx.Float32)  # fp32(1 / 448)
    bits = scaled.bitcast(fx.Int32)
    code = (bits >> fx.Int32(23)) + ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(
        fx.Int32(1), fx.Int32(0)
    )
    e = fx.Int32(254) - code
    e = (e > fx.Int32(0)).select(e, fx.Int32(0))
    return code, (e << fx.Int32(23)).bitcast(fx.Float32)


def _fp8x4(vals, recip):
    """Four fp32 values times ``recip``, clamped to +-448, as packed E4M3 (v_cvt_pk_fp8_f32, nearest even)."""
    c = []
    for v in vals:
        y = v * recip
        y = (y < fx.Float32(-448.0)).select(fx.Float32(-448.0), y)
        y = (y > fx.Float32(448.0)).select(fx.Float32(448.0), y)
        c.append(y)
    pk = fx.rocdl.cvt_pk_fp8_f32(
        T.i32, c[0].ir_value(), c[1].ir_value(), fx.Int32(0).ir_value(), 0
    )
    pk = fx.rocdl.cvt_pk_fp8_f32(T.i32, c[2].ir_value(), c[3].ir_value(), pk, 1)
    return fx.Int32(pk)


def _fabs(v):
    return (fx.Float32(v).bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)).bitcast(fx.Float32)


def _fmax(a, b):
    return (a < b).select(b, a)
