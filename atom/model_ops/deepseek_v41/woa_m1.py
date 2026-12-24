# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1 TP4 BF16 grouped GEMV and per-token FP8 quantization on MI308X."""

import torch
import triton
import triton.language as tl

# Single-token 80-CU gfx942. Vary both launch widths and output tiles together:
# the order of the GEMV reduction can change the FP8 byte at a rounding tie.
_GEMV_BLOCK_N = 4
_GEMV_WARPS = 4
_COMBINE_WARPS = 8


def woa_m1_supported_device() -> bool:
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (
        getattr(props, "gcnArchName", "").partition(":")[0] == "gfx942"
        and props.multi_processor_count == 80
    )


@triton.jit
def _woa_m1_gemv(
    X, W, Partial, K: tl.constexpr, N: tl.constexpr, BLOCK_N: tl.constexpr
):
    group = tl.program_id(1)
    split = tl.program_id(2)
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = split * (K // 2) + tl.arange(0, K // 2)
    x = tl.load(X + group * K + k).to(tl.float32)
    w = tl.load(W + (group * N + col[:, None]) * K + k[None, :]).to(tl.float32)
    result = tl.sum(w * x[None, :], axis=1)
    tl.store(Partial + (split * 2 + group) * N + col, result)


@triton.jit
def _woa_m1_combine(Partial, Output, Scale, N: tl.constexpr, FP8_MAX: tl.constexpr):
    # One program owns both output groups: wo_b needs one scale for the full row.
    n = tl.arange(0, N)
    partials = tl.load(Partial + tl.arange(0, 2)[:, None] * N + n[None, :])
    y = tl.sum(partials, axis=0).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=0)
    scale = amax * (1.0 / FP8_MAX)
    # A subnormal scale can overflow on reciprocal. As in AITER, rescale
    # both operands by 2^16 and keep the original scale for wo_b.
    denom = scale
    if scale < 2.0**-126:
        y = y * 65536.0
        denom = tl.where(amax > 0.0, amax * (65536.0 / FP8_MAX), 1.0)
    inv_scale = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        constraints="=v,v",
        args=[denom],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    quantized = y * inv_scale
    tl.store(Output + n, tl.minimum(tl.maximum(quantized, -FP8_MAX), FP8_MAX))
    tl.store(Scale, scale)


def woa_m1_fp8(x: torch.Tensor, weight: torch.Tensor):
    """Multiply [1, 2, 4096] by two [1024, 4096] weights and quantize the BF16 row."""
    partial = torch.empty((2, 2048), dtype=torch.float32, device=x.device)
    out = torch.empty((1, 2048), dtype=torch.float8_e4m3fnuz, device=x.device)
    scale = torch.empty((1, 1), dtype=torch.float32, device=x.device)
    _woa_m1_gemv[(1024 // _GEMV_BLOCK_N, 2, 2)](
        x, weight, partial, 4096, 1024, _GEMV_BLOCK_N, num_warps=_GEMV_WARPS
    )
    _woa_m1_combine[(1,)](
        partial, out, scale, 2048, torch.finfo(out.dtype).max, num_warps=_COMBINE_WARPS
    )
    return out, scale
