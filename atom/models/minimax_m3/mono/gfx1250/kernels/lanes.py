# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What a lane of this directory's kernels does to packed bf16, a group-32 MX quant and LDS. Apart from
``ep_combine_tail.py``, whose barrier is MoRI's: a kernel that shares only these runs without MoRI.

These kernels run at the GPU's power cap, where an instruction less is time less: the helpers for pairs exist where
gfx1250 has one instruction for two values.
"""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

BLOCK = 256  # lanes a workgroup
PACK = 16  # bytes a lane: 8 bf16
WAVE = 32


def _asm(ty, code, constraints, *args):
    """One instruction as inline asm: LLVM knows nothing of its value."""
    return _llvm.inline_asm(
        ty, [fx.as_ir_value(a) for a in args], code, constraints, has_side_effects=False
    )


# ---- bf16, two to a dword


def _bf_lo(w):
    return (w << fx.Int32(16)).bitcast(fx.Float32)


def _bf_hi(w):
    return (w & fx.Int32(-65536)).bitcast(fx.Float32)


def _f2bf2(lo, hi):
    """Two fp32 -> packed bf16 bits (round to nearest even, the same convert as ``ep_combine_fused``)."""
    return _bf16x2(_pair(lo, hi))


def _pair(lo, hi):
    """Two fp32 as the vector the ``v_pk_*_f32`` instructions take."""
    return Vec.from_elements([lo, hi], fx.Float32)


def _bf16x2(pair):
    """A pair of fp32 rounded to bf16: a dword."""
    return fx.Int32(Vec(pair.to(fx.BFloat16).bitcast(fx.Int32))[0])


def _high_mask():
    """The mask of a dword's upper bf16 in a scalar register: LLVM sets the constant again for every use of it."""
    return fx.Int32(_asm(T.i32, "s_mov_b32 $0, 0xffff0000", "=s"))


def _bf_pair(w, high):
    """A dword's two bf16 as a pair of fp32; ``high``: ``_high_mask``."""
    return _pair(
        (w << fx.Int32(16)).bitcast(fx.Float32), (w & high).bitcast(fx.Float32)
    )


def _halves(w):
    """A dword as the vector the ``v_pk_*_bf16`` instructions take."""
    return Vec(Vec.from_elements([w], fx.Int32).bitcast(fx.BFloat16))


def _add_bf16x2(a, b):
    """The bf16 sums of two dwords' halves: the bytes of the fp32 sums rounded to bf16, fp32 having more than twice
    bf16's digits and two. (Of two NaNs it may be the other one that comes out.)"""
    return fx.Int32(Vec((_halves(a) + _halves(b)).bitcast(fx.Int32))[0])


def _twice_plus_bf16x2(a, b):
    """``bf16(bf16(2 * a) + b)`` of two dwords' halves in one instruction: twice a bf16 is a bf16, unless it overflows (a
    magnitude from 2^127 up, for which the infinity between the two steps is not reproduced).
    """
    two = _halves(fx.Int32(0x40004000))
    return fx.Int32(Vec(fx.math.fma(_halves(a), two, _halves(b)).bitcast(fx.Int32))[0])


def _sum_f32x2(a, b):
    """The fp32 sums of two dwords' bf16 halves, one instruction each, which reads the halves where they are."""
    code = "v_fma_mix_f32_bf16 $0, $2, 1.0, $1 op_sel:[{0},0,{0}] op_sel_hi:[1,0,1]"
    return [fx.Float32(_asm(T.f32, code.format(h), "=v,v,v", a, b)) for h in (0, 1)]


# ---- LDS


def _lds_barrier():
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


# ---- MX quant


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


def _top(values):
    """The largest magnitude of a lane's fp32 values; NaN if one is."""
    top = fx.math.absf(values[0])
    for v in values[1:]:
        top = top.maximumf(fx.math.absf(v))
    return top


def _group_tops(tops, high):
    """The largest magnitudes of 32-wide groups, each a pack on four neighbouring lanes, as bf16 held in fp32.
    ``tops``: the ``_top`` of each of the lane's packs. Two of them share a dword, so one lane exchange takes both.
    """
    out = []
    for k in range(0, len(tops), 2):
        two = tops[k : k + 2]
        w = _bf16x2(_pair(two[0], two[-1]))
        # without a sign bf16 order as the integers of their bits do
        for x in (1, 2):
            there = w.shuffle_xor(fx.Int32(x), fx.Int32(WAVE))
            if len(two) == 2:
                a, b = (
                    Vec(Vec.from_elements([v], fx.Int32).bitcast(fx.Int16))
                    for v in (w, there)
                )
                w = fx.Int32(Vec(fx.max(a, b).bitcast(fx.Int32))[0])
            else:
                w = fx.max(w, there)
        out.append((w << fx.Int32(16)).bitcast(fx.Float32))
        if len(two) == 2:
            out.append((w & high).bitcast(fx.Float32))
    return out


def _fp8_scale(top):
    """The E8M0 code of an E4M3 group whose largest magnitude is ``top``, in the exponent of a dword whose other bits
    are left as they come: the power of two from ``top / 448`` up, ``top`` taken as 1e-10 at least.
    """
    x = top.maximumf(fx.Float32(1e-10)) * fx.Int32(0x3B124925).bitcast(fx.Float32)
    return x.bitcast(fx.Int32) + fx.Int32(0x7FFFFF)


def _fp4_scale(top):
    """The same of an E2M1 group, from ``top / 6`` up: aiter's ``emit_mx_e8m0_scale``, which ends at 255."""
    x = top * fx.Int32(0x3E2AAAAB).bitcast(fx.Float32)
    return fx.min(x.bitcast(fx.Int32), fx.Int32(0x7F800000)) + fx.Int32(0x7FFFFF)


def _scaled(packed, scale, to):
    """gfx1250's scaled convert of eight bf16 (four dwords): divided by the power of two in the exponent of ``scale``,
    whose other bits the instruction does not read, and rounded to nearest even. Two dwords of E4M3 or one of E2M1.
    """
    v = Vec.from_elements(packed, fx.Int32).bitcast(fx.BFloat16)
    fp8 = to == "fp8"
    ty = T.vec(2, T.i32) if fp8 else T.i32
    f = (
        fx.rocdl.cvt_scalef32_pk8_fp8_bf16
        if fp8
        else fx.rocdl.cvt_scalef32_pk8_fp4_bf16
    )
    r = f(ty, fx.as_ir_value(v), fx.as_ir_value(scale.bitcast(fx.Float32)))
    r = getattr(r, "result", r)
    return Vec(r) if fp8 else fx.Int32(r)
