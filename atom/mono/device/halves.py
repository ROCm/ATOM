# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Arithmetic on the two 16-bit halves of a 32-bit word, such as a pair of
bf16 keys: the pair operations compile to one packed 16-bit instruction
(``v_pk_*_i16`` / ``_u16``, ``v_dot2_u32_u16``) for both halves; `splat`,
`lo_s`, `hi_s`, `lo_u` and `hi_u` are plain bit operations that build a
pair or take one half out.

The pair operations are written as LLVM's ``<2 x i16>`` operations: left as
scalar i16 code, LLVM widens each half to 32 bits and spends an instruction
on each."""

import flydsl.expr as fx
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr.typing import T

from atom.mono.device import target
from atom.mono.device.pointers import raw


def _pair(w):
    return llvm.bitcast(T.vec(2, T.i16), raw(fx.Int32(w)))


def _word(v):
    return fx.Int32(llvm.bitcast(T.i32, v))


def _intrinsic(name, a, b):
    return _word(
        llvm.call_intrinsic(
            T.vec(2, T.i16), f"llvm.{name}.v2i16", [_pair(a), _pair(b)], [], []
        )
    )


def smax2(a, b):
    """Each half's signed max."""
    return _intrinsic("smax", a, b)


def smin2(a, b):
    """Each half's signed min."""
    return _intrinsic("smin", a, b)


def umin2(a, b):
    """Each half's unsigned min."""
    return _intrinsic("umin", a, b)


def umax2(a, b):
    """Each half's unsigned max."""
    return _intrinsic("umax", a, b)


def sub2(a, b):
    """Each half of ``a`` minus that of ``b``, modulo 2**16."""
    return _word(arith.subi(_pair(a), _pair(b)))


def sub_sat_u2(a, b):
    """Each half of ``a`` minus that of ``b``, unsigned, saturated at 0
    (``v_pk_sub_u16`` clamp)."""
    return _word(llvm.USubSat(_pair(a), _pair(b)).result)


def mad2(a, b: int, c):
    """Each half's ``a * b + c``, modulo 2**16, ``b`` an inline constant
    (-16 .. 64, a negative one its 16-bit two's complement) and ``c``
    wave-uniform: one ``v_pk_mad_u16``, as asm, since LLVM splits a
    power-of-two ``b`` into a packed shift and add."""
    assert -16 <= b <= 64, b
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [raw(fx.Int32(a)), raw(fx.Int32(c))],
            f"v_pk_mad_u16 $0, $1, {b}, $2 op_sel_hi:[1,0,1]",
            "=v,v,s",
        )
    )


def mad2v(a, b, c):
    """Each half's ``a * b + c``, modulo 2**16, every operand a word
    (``v_pk_mad_u16``)."""
    return _word(arith.addi(arith.muli(_pair(a), _pair(b)), _pair(c)))


def udot2(a, b, acc):
    """``a.lo b.lo + a.hi b.hi + acc``, unsigned halves into a u32 (one
    ``v_dot2_u32_u16``; a target without it, two multiply-adds of the
    halves, the same wrapped bits)."""
    if not target.has_dot2_u32_u16():
        a, b = fx.Int32(a), fx.Int32(b)
        return lo_u(a) * lo_u(b) + hi_u(a) * hi_u(b) + fx.Int32(acc)
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.udot2",
            [_pair(a), _pair(b), raw(fx.Int32(acc)), raw(fx.Boolean(False))],
            [],
            [],
        )
    )


def ashr2(w, s: int):
    """Each half shifted right by ``s``, arithmetic."""
    return _word(arith.shrsi(_pair(w), _pair(fx.Int32(s | (s << 16)))))


def splat(v):
    """A 16-bit value in both halves."""
    return (v & 0xFFFF) | (v << 16)


def lo_s(w):
    """The low half, sign-extended."""
    return (w << 16) >> 16


def hi_s(w):
    """The high half, sign-extended."""
    return w >> 16


def lo_u(w):
    """The low half, zero-extended."""
    return w & 0xFFFF


def hi_u(w):
    """The high half, zero-extended."""
    return fx.shrui(w, fx.Int32(16))
