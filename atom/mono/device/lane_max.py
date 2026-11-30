# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Max over aligned groups of lanes, each width and type by its fastest form.

The whole-wave forms need every lane of the wave active: a caller reaches
them through wave-uniform (scalar) branches only. Each one traced is noted
(``plan.trace``), and ``runtime.full_wave`` checks the built code holds at
least that many, each reached with the whole wave, run by every model's
build gate.

- ``lane_max``: an Int32 (signed), Uint32 or Float32 (``arith.maximumf``: a NaN
  anywhere is the result, -0 below +0).
- ``lane_amax``: a Float32 known to be +0 .. +inf or a NaN with its sign bit
  clear (an absolute value, a select of one and 0.0, a scale), reduced as the
  Int32 of its bits: on that range the integer order is the float order, so
  the max equals maximumf's, a NaN still wins (its payload the largest), and
  the integer moves fold.
- ``lane_max_i64``: a signed Int64, its two words moved apart (the lane
  moves are 32-bit).
- ``block_amax``: ``lane_amax`` over the CTA's waves.

The whole-wave Int32 / amax / Float32 forms rotate each 16-lane row by 8, 4,
2 and 1 lanes (DPP ``row_ror``), then cross the rows by the permlane swaps;
the Uint32 form is the row_shr / row_bcast asm read off lane 63. They run
with the whole wave only (``runtime.full_wave`` proves it of every build):
then a row rotation reads no lane that is off, so a DPP's ``old`` and
``bound_ctrl`` never apply and are chosen for the cheapest code. An Int32's
rotation folds into one ``v_max_i32_dpp``; a Float32's is a
``v_mov_b32_dpp`` with an undefined ``old`` (no register tied to it) and a
``v_maximum3_f32`` (maximumf has no DPP form on gfx9).

Max is exact, associative and commutative, so the fold order is free: every
lane, CTA and rank gets the same bits.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T, as_ir_value

from atom.mono.device.ops import (
    dpp_i32,
    i64_of,
    i64_words,
    read_lane_i32,
    traced,
    xred,
    xshfl,
)
from atom.mono.plan.execution import WAVES
from atom.mono.plan.trace import note_whole_wave_reduction

_ROW_ROR = 0x120  # DPP row_ror:r is _ROW_ROR + r
_ROTATIONS = (8, 4, 2, 1)

# the whole wave's unsigned max, in lane 63 (zero filled where a row shift
# reads past its row: zero is the identity)
_UMAX_DPP_ASM = "\n".join(
    "s_nop 1\nv_max_u32_dpp $0, $0, $0 " + control
    for control in (
        "row_shr:1 bound_ctrl:0",
        "row_shr:2 bound_ctrl:0",
        "row_shr:4 bound_ctrl:0",
        "row_shr:8 bound_ctrl:0",
        "row_bcast:15 row_mask:0xa",
        "row_bcast:31 row_mask:0xc",
    )
)


def _across_rows(v):
    for off in (16, 32):
        v = xred(v, off, fx.max)
    return v


def _wave_max_i32(v):
    """An Int32's (``lane_max``'s, ``lane_amax``'s bits): each rotation's DPP
    (``ops.dpp_i32``) folds into its v_max_i32."""
    for r in _ROTATIONS:
        v = fx.max(v, dpp_i32(v, _ROW_ROR + r))
    return _across_rows(v)


def _wave_max_f32(v):
    """A Float32's: each rotation a DPP move with no ``old`` (undefined, so
    the move ties no register to it), then maximumf."""
    for r in _ROTATIONS:
        bits = v.bitcast(fx.Int32)
        moved = update_dpp_i32(
            llvm.mlir_undef(T.i32), bits, _ROW_ROR + r, 0xF, 0xF, True
        )
        v = fx.max(v, fx.Int32(moved).bitcast(fx.Float32))
    return _across_rows(v)


def _wave_max_u32(v):
    r = llvm.InlineAsmOp(
        T.i32, [as_ir_value(fx.Int32(v))], _UMAX_DPP_ASM, "=v,0"
    ).result
    return fx.Uint32(read_lane_i32(r, 63))


def lane_max(v, width: int = 64):
    """Max of v over each aligned group of ``width`` lanes (a power of two,
    2 .. 64), in every lane of the group. ``width`` 64 only under wave-uniform
    control flow (see the module)."""
    if width < 64:
        return fx.coop.warp_reduce(v, fx.ReductionOp.MAX, width=width)
    note_whole_wave_reduction()
    if isinstance(v, fx.Float32):
        return _wave_max_f32(v)
    if isinstance(v, fx.Uint32):
        return _wave_max_u32(v)
    return _wave_max_i32(fx.Int32(v))


def lane_amax(v, width: int = 64):
    """``lane_max`` of a Float32 that is +0 .. +inf or a NaN with its sign bit
    clear, as the Int32 of its bits (see the module)."""
    bits = fx.Float32(v).bitcast(fx.Int32)
    if width < 64:
        bits = fx.coop.warp_reduce(bits, fx.ReductionOp.MAX, width=width)
    else:
        note_whole_wave_reduction()
        bits = _wave_max_i32(bits)
    return fx.Int32(bits).bitcast(fx.Float32)


def lane_max_i64(v, width: int = 64):
    """Max of a signed Int64 over each aligned group of ``width`` lanes, in
    every lane of the group."""
    off = width // 2
    while off >= 1:
        lo, hi = i64_words(v)
        v = fx.max(v, i64_of(xshfl(lo, off), xshfl(hi, off)))
        off //= 2
    return v


@traced
def block_amax(v, lane, wave, red):
    """``lane_amax`` of v over the CTA's WAVES waves; ``red`` needs WAVES words."""
    wv = lane_amax(v)
    gpu.barrier()
    if lane == 0:
        fx.ptr_store(wv, red + wave)
    gpu.barrier()
    t = fx.ptr_load(red + 0)
    for w in range_constexpr(1, WAVES):
        t = fx.max(t, fx.ptr_load(red + w))
    gpu.barrier()
    return t
