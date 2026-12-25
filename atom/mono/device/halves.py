# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Arithmetic on the two 16-bit halves of a 32-bit word, such as a pair of
bf16 keys: the pair operations compile to one packed 16-bit instruction
(``v_pk_*_i16`` / ``_u16``, ``v_dot2_u32_u16`` / ``v_dot2_i32_i16``) for
both halves; `splat`, `lo_s`, `hi_s`, `lo_u` and `hi_u` are plain bit
operations that build a pair or take one half out; `low_halves` and
`high_halves` build a word of two words' like halves.

The pair operations are written as LLVM's ``<2 x i16>`` operations: left as
scalar i16 code, LLVM widens each half to 32 bits and spends an instruction
on each."""

import flydsl.expr as fx
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr.typing import T

from atom.mono.device import target
from atom.mono.device.ops import byte_perm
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


def add2(a, b):
    """Each half of ``a`` plus that of ``b``, modulo 2**16."""
    return _word(arith.addi(_pair(a), _pair(b)))


def sub2(a, b):
    """Each half of ``a`` minus that of ``b``, modulo 2**16."""
    return _word(arith.subi(_pair(a), _pair(b)))


def sub_sat_u2(a, b):
    """Each half of ``a`` minus that of ``b``, unsigned, saturated at 0
    (``v_pk_sub_u16`` clamp)."""
    return _word(llvm.USubSat(_pair(a), _pair(b)).result)


def mad2v(a, b, c):
    """Each half's ``a * b + c``, modulo 2**16, every operand a word
    (``v_pk_mad_u16``)."""
    return _word(arith.addi(arith.muli(_pair(a), _pair(b)), _pair(c)))


def udot2(a, b, acc):
    """``a.lo b.lo + a.hi b.hi + acc``, unsigned halves into a u32 (one
    ``v_dot2_u32_u16``; a target without it, two multiply-adds of the
    halves, the same wrapped bits)."""
    if not target.has_dot2():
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


def sdot2(a, b, acc):
    """`udot2` of signed halves into an i32, the sum within int32 (one
    ``v_dot2_i32_i16``; a target without it, two multiply-adds of the
    sign-extended halves, the same bits)."""
    if not target.has_dot2():
        a, b = fx.Int32(a), fx.Int32(b)
        return lo_s(a) * lo_s(b) + hi_s(a) * hi_s(b) + fx.Int32(acc)
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.sdot2",
            # clamp: no sum within int32 meets it; unclamped, LLVM ties the sum to acc
            [_pair(a), _pair(b), raw(fx.Int32(acc)), raw(fx.Boolean(True))],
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


def low_halves(hi, lo):
    """``hi``'s low half over ``lo``'s, one word: a ``v_perm_b32`` where the
    target's VOP3 takes its selector as a literal (`target.has_vop3_literal`),
    else ``lo`` moved up and the pair's bytes aligned (`_align_bytes`), each
    by an inline constant -- no selector held in a register."""
    if target.has_vop3_literal():
        return byte_perm(hi, lo, 0x05040100)
    return _align_bytes(hi, fx.Int32(lo) << 16)


def high_halves(hi, lo):
    """``hi``'s high half over ``lo``'s, one word, as `low_halves`: ``hi``
    moved down and the pair's bytes aligned where the selector would take a
    register."""
    if target.has_vop3_literal():
        return byte_perm(hi, lo, 0x07060302)
    return _align_bytes(hi_u(hi), lo)


def _align_bytes(hi, lo):
    """The low word of the pair (``hi``, ``lo``) shifted right by 2 bytes
    (``v_alignbyte_b32``). The target intrinsic, not a funnel shift or an
    or of shifts: LLVM's byte-permute combine folds either back into a
    ``v_perm_b32``, whose selector gfx9's VOP3 holds in a register, and it
    does not look into a target intrinsic."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.alignbyte",
            [raw(fx.Int32(hi)), raw(fx.Int32(lo)), raw(fx.Int32(2))],
            [],
            [],
        )
    )
