# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""FP8 / MX arithmetic the mono kernels share: the E4M3 range, E8M0 scale
codes, the byte of a scale in aiter's ``shuffle_scale`` layout, an FP4 weight
tile's operand loads and the scaled MFMA that takes them.

An E8M0 code is a biased exponent; ``pow2(code)`` is the scale it stands for.
The original path codes a group's amax by two rules, and a stage uses the one
its original kernel does: ``code_ceil`` (ATOM ``quantize_fp8``, aiter
``rmsnorm_quant`` MXFP8: the smallest power of two >= amax / 448) and
``code_round`` (aiter Triton ``_mxfp8_quant_op``). Both floor amax at
``AMAX_FLOOR``, the original path's one floor.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import rocdl
from flydsl.expr.typing import T, as_ir_value

from atom.model_ops.blockscale_kernels.quantization import AMAX_FLOOR_VALUE
from atom.mono.device.ops import CM_NT

AMAX_FLOOR = AMAX_FLOOR_VALUE
# (bits(amax) + ROUND_BIAS) & EXP_MASK rounds amax to a power of two
ROUND_BIAS = 0x200000
EXP_MASK = -8388608  # 0xFF800000
# log2(448) rounded down: the headroom of the round-to-nearest code
FP8_EXP = 8
FP8_MAX = 448.0
# the f8f6f4 MFMA's operand formats (cbsz / blgp)
FP8, FP4 = 0, 4
UNIT_SCALE = 127  # the E8M0 code of 1.0


def clamp_fp8(v):
    """``v`` clamped to the E4M3 range."""
    return fx.max(fx.min(v, fx.Float32(FP8_MAX)), fx.Float32(-FP8_MAX))


def code_ceil(v):
    """Biased exponent of the smallest power of two >= ``v`` (v >= 0, finite),
    clamped to [1, 254]: the codes a scale may take."""
    bits = v.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    return fx.max(fx.min(e, fx.Int32(254)), fx.Int32(1))


def quantize_fp8_code(amax):
    """``quantize_fp8``'s E8M0 code of a group of absolute maximum ``amax`` and
    the exact reciprocal of its scale."""
    floored = fx.Float32(fx.arith.maximumf(fx.Float32(amax), fx.Float32(AMAX_FLOOR)))
    code = code_ceil(floored * fx.Float32(1.0 / FP8_MAX))
    return code, rcp_pow2(code)


def code_round(amax):
    """``_mxfp8_quant_op``'s code: amax rounded to a power of two, minus 2^8,
    clamped to +-127 unbiased."""
    p2 = (amax.bitcast(fx.Int32) + ROUND_BIAS) & fx.Int32(EXP_MASK)
    unbiased = ((p2 >> 23) & 255) - 127 - FP8_EXP
    return fx.max(fx.min(unbiased, 127), -127) + 127


def fp8_value(v):
    """``v`` (in range) rounded to E4M3 and back, as the hardware converts."""
    w = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, v, v, fx.Int32(0), False))
    return fx.Float32(rocdl.cvt_f32_fp8(T.f32, w.ir_value(), 0))


def pow2(code):
    """The fp32 power of two a biased exponent stands for."""
    return (code << 23).bitcast(fx.Float32)


def rcp_pow2(code):
    """1 / ``pow2(code)``, exact (code in [1, 253]): x times it is x / scale
    bit for bit, a multiply where the division is a dozen instructions."""
    return ((254 - code) << 23).bitcast(fx.Float32)


def scale_index(row, col, cols):
    """Byte of e8m0 scale (row, col) in aiter's ``shuffle_scale`` layout:
    ``view(rows/32, 2, 16, cols/8, 2, 4).permute(0, 3, 5, 2, 4, 1)``."""
    r32, a, b = row // 32, (row // 16) % 2, row % 16
    c8, d, e = col // 8, (col // 4) % 2, col % 4
    return ((((r32 * (cols // 8) + c8) * 4 + e) * 16 + b) * 2 + d) * 2 + a


# 128-k steps of an FP4 tile (1 KB apart) within a load's 4 KB immediate offset
FP4_IMM_STEPS = 4


def fp4_tile_load(r_w, base, rg, k, st, at):
    """A lane's 16 B of an FP4 weight's (16, 16)-shuffled 16-row group ``rg``
    (K = ``k``) at 128-k step ``st``: dword ``base`` + the group's 2 k + 256 a
    step + ``at`` (``lane * 4``: 32 fp4, K block lane / 16 of row lane % 16).
    Nontemporal: a weight a step reads once. A constant step's offset past the
    instruction's 4 KB immediate goes to its scalar offset, outside the lane
    address: summed into it, LLVM pairs each such constant with the
    loop-invariant lane term and holds every sum in a VGPR."""
    if not isinstance(st, int):
        return fp4_tile_at(r_w, base + rg * (2 * k) + st * 256 + at, None)
    near = st % FP4_IMM_STEPS
    return fp4_tile_at(
        r_w, base + rg * (2 * k) + near * 256 + at, (st - near) * 256 * 4
    )


def fp4_tile_at(r_w, word, soffset_bytes):
    """A lane's 16 B of an FP4 weight at dword ``word`` (+ ``soffset_bytes``,
    the instruction's scalar offset), nontemporal."""
    return fx.Vector(
        bo.buffer_load(
            r_w,
            word,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_NT,
            soffset_bytes=soffset_bytes,
        )
    )


def mfma_scaled(a, b, c, sa, sb, a_fmt=FP8, b_fmt=FP8, sa_byte=0, sb_byte=0):
    """One 16x16x128 scaled MFMA (gfx950 f8f6f4): A ``a`` (``a_fmt``) with E8M0
    ``sa`` (its byte ``sa_byte``), B ``b`` (``b_fmt``) with E8M0 ``sb`` (its
    byte ``sb_byte``)."""
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32), [a, b, c, a_fmt, b_fmt, sa_byte, sa, sb_byte, sb]
        )
    )


def mfma_scaled32(a, b, c, sa, sb, a_fmt=FP8, b_fmt=FP8, sa_byte=0, sb_byte=0):
    """One 32x32x64 scaled MFMA (gfx950 f8f6f4), ``mfma_scaled``'s operands."""
    return fx.Vector(
        rocdl.mfma_scale_f32_32x32x64_f8f6f4(
            T.vec(16, T.f32), [a, b, c, a_fmt, b_fmt, sa_byte, sa, sb_byte, sb]
        )
    )


FP4_INV_MAX = (
    1.0 / 6.0
)  # f32(1/6) = 0x3E2AAAAB: the constant aiter's HIP / FlyDSL RoundUp multiply by


def fp4_scale(amax):
    """(E8M0 code, forward scale 2^(code - 127)) of an MXFP4 32-block of absolute maximum ``amax``:
    aiter's RoundUp, ceil_pow2(amax * f32(1/6)) (``mxfp4_gemm_common._e8m0_roundup``, csrc
    mx_quant_utils.h ``fp_f32_to_e8m0_scale<RoundUp, FP4_E2M1>``), the same code for every
    amax > 0. An all-zero block (amax == 0) gets code 1 (``code_ceil``'s floor) where aiter's
    gives 0: its elements are e2m1 zeros under either scale, so the dequantized block is the same.
    """
    e = code_ceil(amax * fx.Float32(FP4_INV_MAX))
    return e, pow2(e)


def fp4_pack2(old, a, b, scale, sel):
    """``old`` with byte ``sel`` (0..3, compile time) := the e2m1 nibbles of ``a`` (low) and ``b``
    (high) divided by ``scale`` (a power of two, the forward scale), RNE, saturating at 6
    (``v_cvt_scalef32_pk_fp4_f32``; bit-exact with aiter's quantization).
    """
    return fx.Int32(
        rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32,
            as_ir_value(fx.Int32(old)),
            as_ir_value(fx.Float32(a)),
            as_ir_value(fx.Float32(b)),
            as_ir_value(fx.Float32(scale)),
            sel,
        )
    )
