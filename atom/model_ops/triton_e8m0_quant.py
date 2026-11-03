# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""E8M0 group scales bit-identical to ``per_1x128_e8m0_quant`` (aiter
``per_group_quant_hip``), for producers that fuse the consumer's quant.

FP8_MAX is passed in: ``aiter.dtypes.fp8`` needs a GPU to resolve.
"""

import triton
import triton.language as tl

# aiter's amax floor (kAmaxFloor).
E8M0_AMAX_FLOOR = tl.constexpr(1e-10)


@triton.jit
def fp8_e8m0_group_scale(amax, FP8_MAX: tl.constexpr):
    """(E8M0 byte, quant multiplier 2^(127 - byte)) for a group amax.

    RoundUp of ``amax * (1 / FP8_MAX)`` as ``aiter::fp_f32_to_e8m0_scale``,
    capped at byte 254 as ``mxfp8_cap_scale`` (an Inf group). The power-of-two
    multiply is exact, so the FP8 cast rounds as aiter's does.
    """
    bits = (tl.maximum(amax, E8M0_AMAX_FLOOR) * (1.0 / FP8_MAX)).to(
        tl.uint32, bitcast=True
    )
    code = (bits >> 23) & 0xFF
    code += ((code < 0xFF) & ((bits & 0x7FFFFF) != 0)).to(tl.uint32)
    code = tl.minimum(code, 254)
    # 2^(127 - code); byte 254's 2^-127 is subnormal
    multiplier = tl.where(
        code < 254, ((254 - code) << 23).to(tl.float32, bitcast=True), 2.0**-127
    )
    return code.to(tl.uint8), multiplier
