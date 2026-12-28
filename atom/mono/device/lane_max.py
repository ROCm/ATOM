# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Max over aligned groups of lanes, each width and type by its fastest form,
on a wave of ``wave_size`` lanes (``ops.WAVE64``: gfx9; ``ops.WAVE32``:
gfx10 and up), the target's by default (``ops.wave_of``). A group's
``width`` defaults to the whole wave.

The whole-wave forms need every lane of the wave active: a caller reaches
them through wave-uniform branches only (a condition on the wave index, the
block, the arguments or a ``uniform()`` value).

- ``lane_max``: an Int32 (signed), Uint32 or Float32 (``arith.maximumf``: a NaN
  anywhere is the result, -0 below +0).
- ``intrinsic_lane_max``: ``lane_max`` without the asm, a Uint32 over a
  wave64 by ``ops.wave_prefix_dpp``.
- ``lane_min``: the wave's minimum of an Int32, by ``intrinsic_lane_max``;
- ``lane_amax``: a Float32 known to be +0 .. +inf or a NaN with its sign bit
  clear (an absolute value, a select of one and 0.0, a scale), reduced as the
  Int32 of its bits: on that range the integer order is the float order, so
  the max equals maximumf's, a NaN still wins (its payload the largest), and
  the integer moves fold.
- ``lane_max_i64``: a signed Int64, its two words moved apart (the lane
  moves are 32-bit).
- ``block_folds``: waves' values (any of the above, a wave's) folded over
  the CTA's waves through LDS, one barrier;
- ``block_amax``: ``lane_amax`` over the CTA's waves (``block_folds``).

The whole-wave Int32 / amax / Float32 forms rotate each 16-lane row by 8, 4,
2 and 1 lanes (DPP ``row_ror``, on both widths), then cross the rows by the
permlane swaps (32 and 16 on a wave64, 16 on a wave32); the Uint32 form is,
on a wave64, the row_shr / row_bcast asm read off the wave's last lane, on a
wave32 (gfx12 has no row_bcast) the rotations and the swap with an unsigned
max. They run with the whole wave only: then a row rotation reads no lane
that is off, so a DPP's ``old`` and ``bound_ctrl`` never apply and are chosen
for the cheapest code. An Int32's rotation folds into one ``v_max_i32_dpp``;
a Float32's is a ``v_mov_b32_dpp`` with an undefined ``old`` (no register tied
to it) and a ``v_maximum3_f32`` (maximumf has no DPP form on gfx9).

Max is exact, associative and commutative, so the fold order is free: every
lane, CTA and rank gets the same bits.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T, as_ir_value

from atom.mono.device.ops import (
    SUPPORTED_WAVE_SIZES,
    WAVE64,
    block_waves,
    dpp_i32,
    i64_of,
    i64_words,
    read_lane_i32,
    traced,
    wave_of,
    wave_prefix_dpp,
    xred,
    xshfl,
)

_ROW_ROR = 0x120  # DPP row_ror:r is _ROW_ROR + r
_ROTATIONS = (8, 4, 2, 1)
_ROW_SWAPS = (16, 32)

# a wave64's unsigned max, in its last lane (zero filled where a row shift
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


def _group_width(width, wave_size):
    assert wave_size in SUPPORTED_WAVE_SIZES, wave_size
    width = wave_size if width is None else width
    assert width <= wave_size, (width, wave_size)
    return width


def _across_rows(v, wave_size):
    for off in _ROW_SWAPS:
        if off < wave_size:
            v = xred(v, off, fx.max, wave_size)
    return v


def _wave_max_i32(v, wave_size):
    """An Int32's (``lane_max``'s, ``lane_amax``'s bits): each rotation's DPP
    (``ops.dpp_i32``) folds into its v_max_i32."""
    for r in _ROTATIONS:
        v = fx.max(v, dpp_i32(v, _ROW_ROR + r))
    return _across_rows(v, wave_size)


def _wave_max_f32(v, wave_size):
    """A Float32's: each rotation a DPP move with no ``old`` (undefined, so
    the move ties no register to it), then maximumf."""
    for r in _ROTATIONS:
        bits = v.bitcast(fx.Int32)
        moved = update_dpp_i32(
            llvm.mlir_undef(T.i32), bits, _ROW_ROR + r, 0xF, 0xF, True
        )
        v = fx.max(v, fx.Int32(moved).bitcast(fx.Float32))
    return _across_rows(v, wave_size)


def _wave_max_u32(v, wave_size):
    if wave_size == WAVE64:
        r = llvm.InlineAsmOp(
            T.i32, [as_ir_value(fx.Int32(v))], _UMAX_DPP_ASM, "=v,0"
        ).result
        return fx.Uint32(read_lane_i32(r, wave_size - 1))
    return _rotated_max_u32(v, wave_size)


def _rotated_max_u32(v, wave_size):
    """The wave's max of a Uint32 on a wave32, ``_wave_max_u32``'s and
    ``_intrinsic_wave_max_u32``'s: the row rotations with an unsigned max,
    then the swap."""
    for r in _ROTATIONS:
        v = fx.max(v, fx.Uint32(dpp_i32(fx.Int32(v), _ROW_ROR + r)))
    return _across_rows(v, wave_size)


def _umax_bits(a, b):
    """The unsigned max of two Int32 bit patterns, as an Int32."""
    return fx.Int32(fx.max(fx.Uint32(a), fx.Uint32(b)))


def _intrinsic_wave_max_u32(v, wave_size):
    """``_wave_max_u32`` without its asm: on a wave64 the inclusive prefix max
    of the row shifts and row broadcasts (``ops.wave_prefix_dpp``; a lane
    shifted in from outside its row reads 0, the identity) read off the
    wave's last lane, on a wave32 `_rotated_max_u32`."""
    if wave_size == WAVE64:
        prefix = wave_prefix_dpp(fx.Int32(v), _umax_bits, wave_size)
        return fx.Uint32(read_lane_i32(prefix, wave_size - 1))
    return _rotated_max_u32(fx.Uint32(v), wave_size)


def lane_max(v, width: int | None = None, wave_size: int | None = None):
    """Max of v over each aligned group of ``width`` lanes (a power of two,
    2 .. the wave, the wave by default), in every lane of the group. The
    whole wave only under wave-uniform control flow (see the module)."""
    return _lane_max_by(_wave_max_u32, v, width, wave_size)


def intrinsic_lane_max(v, width: int | None = None, wave_size: int | None = None):
    """``lane_max`` without an asm: a Uint32 over the whole wave by
    `_intrinsic_wave_max_u32`. Wave64 uses a DPP prefix reduction here.
    `lane_max` retains the explicit wave reduction for its existing callers."""
    return _lane_max_by(_intrinsic_wave_max_u32, v, width, wave_size)


def _lane_max_by(wave_max_u32, v, width, wave_size):
    """``lane_max`` with a Uint32 over the whole wave by ``wave_max_u32``."""
    wave_size = wave_of(wave_size)
    width = _group_width(width, wave_size)
    if width < wave_size:
        return fx.coop.warp_reduce(v, fx.ReductionOp.MAX, width=width)
    if isinstance(v, fx.Float32):
        return _wave_max_f32(v, wave_size)
    if isinstance(v, fx.Uint32):
        return wave_max_u32(v, wave_size)
    return _wave_max_i32(fx.Int32(v), wave_size)


def lane_min(v):
    """The wave's minimum of an Int32: `intrinsic_lane_max` of its negation,
    negated (one wave reduction)."""
    return fx.Int32(0) - intrinsic_lane_max(fx.Int32(0) - v)


def lane_amax(v, width: int | None = None, wave_size: int | None = None):
    """``lane_max`` of a Float32 that is +0 .. +inf or a NaN with its sign bit
    clear, as the Int32 of its bits (see the module)."""
    wave_size = wave_of(wave_size)
    width = _group_width(width, wave_size)
    bits = fx.Float32(v).bitcast(fx.Int32)
    if width < wave_size:
        bits = fx.coop.warp_reduce(bits, fx.ReductionOp.MAX, width=width)
    else:
        bits = _wave_max_i32(bits, wave_size)
    return fx.Int32(bits).bitcast(fx.Float32)


def lane_max_i64(v, width: int | None = None, wave_size: int | None = None):
    """Max of a signed Int64 over each aligned group of ``width`` lanes, in
    every lane of the group."""
    wave_size = wave_of(wave_size)
    off = _group_width(width, wave_size) // 2
    while off >= 1:
        lo, hi = i64_words(v)
        v = fx.max(v, i64_of(xshfl(lo, off, wave_size), xshfl(hi, off, wave_size)))
        off //= 2
    return v


@traced
def block_folds(wave_values, folds, lane, wave, red, waves: int | None = None):
    """Each of ``wave_values`` (a wave's, alike in its lanes: a ``lane_max``
    / ``lane_min`` / ``lane_amax``) folded by its op of ``folds`` (``fx.max``
    / ``fx.min``) over the CTA's ``waves`` waves (a mono CTA's of the
    target's wave by default, ``ops.block_waves``), in wave order, into every
    thread: lane 0 puts its wave's values in ``red`` (``len(wave_values) *
    waves`` words of their types, value i's from word ``i * waves``), then one
    barrier. ``red`` must be clear of a previous use's readers: a barrier past
    them, the caller's."""
    waves = block_waves(waves)
    if lane == 0:
        for i in range_constexpr(len(wave_values)):
            fx.ptr_store(wave_values[i], red + (i * waves + wave))
    gpu.barrier()
    folded = []
    for i in range_constexpr(len(wave_values)):
        t = fx.ptr_load(red + i * waves)
        for w in range_constexpr(1, waves):
            t = folds[i](t, fx.ptr_load(red + (i * waves + w)))
        folded.append(t)
    return folded


@traced
def block_amax(
    v, lane, wave, red, waves: int | None = None, wave_size: int | None = None
):
    """``lane_amax`` of v over the CTA's ``waves`` waves (a mono CTA's of
    ``wave_size``-lane waves by default, ``ops.block_waves``; `block_folds`),
    barriers before and after: ``red`` (``waves`` words) free again on
    return."""
    wv = lane_amax(v, wave_size=wave_size)
    gpu.barrier()
    (t,) = block_folds([wv], [fx.max], lane, wave, red, block_waves(waves, wave_size))
    gpu.barrier()
    return t
