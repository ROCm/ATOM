# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MXFP8 codec (OCP MX E4M3, group 32, E8M0 scales), in torch, and the E8M0 scale rule
it shares with the MXFP4 codec (``atom/models/deepseek_v41/mono/hi/weights/mx.py``).

The packed weights and the references quantize by one rule, so they agree bit for bit:

- scale = the smallest power of two >= amax / FMAX (FMAX = 448 for E4M3), as an E8M0 code
  clipped to [1, 254]; an all-zero group gets code 127;
- elements are divided by the scale and rounded to nearest, ties to even, saturating at FMAX.
"""

import torch

GROUP = 32
FP8_MAX = 448.0
ZERO_CODE = 127  # the E8M0 code of 1.0, used for all-zero groups and padding


def split_groups(x: torch.Tensor) -> torch.Tensor:
    """``x`` [..., K] as fp32 [..., K/32, 32]; K a multiple of 32, every value finite."""
    if not x.is_floating_point() or x.shape[-1] % GROUP:
        raise ValueError(
            f"MX quantization needs a float tensor with K % {GROUP} == 0, got {x.dtype} {tuple(x.shape)}"
        )
    x = x.float()
    if not bool(torch.isfinite(x).all()):
        raise ValueError("MX quantization rejects NaN / inf")
    return x.reshape(*x.shape[:-1], -1, GROUP)


def scale_codes(amax: torch.Tensor, fmax: float) -> torch.Tensor:
    """E8M0 code of the smallest power of two >= amax / fmax (code 127 for 0)."""
    # float64 keeps amax / fmax exact enough that a ratio landing exactly on a
    # power of two is not pushed across it by rounding
    mantissa, exponent = torch.frexp(amax.double() / fmax)
    exponent = exponent - (mantissa == 0.5).int()  # exact powers of two stay put
    codes = (exponent + 127).clamp(1, 254)
    return torch.where(amax == 0, ZERO_CODE, codes).to(torch.uint8)


def code_values(codes: torch.Tensor) -> torch.Tensor:
    """The fp32 power of two each E8M0 code (uint8) stands for.

    Read through the E8M0 dtype, which is exact for every code. An fp32 ``torch.ldexp``
    is not: on gfx950 with torch 2.10 / ROCm 7.2.4 it is one ulp low at some exponents
    (it is exact on the CPU), and a scale one ulp off makes the codecs disagree with the
    bytes they produced."""
    if codes.dtype != torch.uint8:
        # a wider integer tensor would be reinterpreted byte by byte, not converted
        raise TypeError(f"E8M0 scale codes must be uint8, got {codes.dtype}")
    return codes.view(torch.float8_e8m0fnu).float()


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` [..., K] -> (float8_e4m3fn [..., K], scale codes uint8 [..., K/32]).

    A group's scale is the smallest power of two that holds its amax within 448 (``scale_codes``): nothing
    saturates. ``formats.quantize_mxfp8`` rounds ``amax / 448`` to a power of two instead.
    """
    g = split_groups(x)
    codes = scale_codes(g.abs().amax(-1), FP8_MAX)
    y = (g / code_values(codes).unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
    return y.reshape(x.shape).to(torch.float8_e4m3fn), codes.contiguous()


def dequantize_mxfp8(values: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    g = values.float().reshape(*values.shape[:-1], -1, GROUP)
    return (g * code_values(codes).unsqueeze(-1)).reshape(values.shape)
