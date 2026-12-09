# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Gemma RMSNorm that writes the MXFP8 input of the next linear.

A native MXFP8 linear (E4M3 values, an E8M0 scale per 32 columns) behind a
Gemma RMSNorm otherwise quantizes the norm's bf16 output in a pass of its own
(`quantize_fp8`). This kernel writes the quantized pair directly. The value
quantized is the bf16 the unfused norm would have written, and the groups go
through the same `fp8_groups`, so the pair matches norm-then-quantize up to the
norm's own fp32 reduction order. `GemmaRMSNorm` runs it in its per_1x32 FP8
fused-quant mode. aiter has nothing to call for this as-is:
`fused_rms_mxfp8_quant` takes no Gemma weight or residual, and the FP8 path of
`fused_qk_rmsnorm_group_quant` writes fp32 scales.

Inside a torch.compile'd model Inductor launches the kernel itself and passes
``eps`` as an f64 scalar (eager Triton: f32). The scaling ``x * rsqrt(var +
eps) * (1 + w)`` is then f64 arithmetic, which is about 3x the kernel's time on
gfx1250 (MiniMax-M3's dense-layer norms: 9 vs 3 us). The kernel keeps those
bytes but computes them in f32 (`_bf16_of_f64_chain`), so an eager call and a
compiled one each give the bytes they gave before.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from atom.model_ops.blockscale_kernels.quantization import FP8_DTYPE, fp8_groups

_E8M0 = torch.float8_e8m0fnu
# `_bf16_of_f64_chain` decides an element in f32 when it is further than
# 2^-AMB_EXP (relative) from a bf16 rounding midpoint (its error bound is 2^-44);
# a test lowers it to send most elements down the f64 expression.
AMB_EXP = 40


@triton.jit
def _bf16_of_f64_chain(x, r64, c, AMB_EXP: tl.constexpr):
    """``(x * r64 * c).to(bf16)`` as Triton evaluates it for f32 tiles ``x``,
    ``c`` and an f64 scalar ``r64`` (two f64 products, one round-to-nearest-even
    cast), computed in f32 arithmetic; returned as f32 (the bf16's value), with
    the elements it cannot decide (``ambiguous``).

    The f64 products become a double-f32 ``qh + ql`` (``r64`` split as ``rh +
    rl``, the products' rounding errors kept exactly by fma), within 2^-44
    (relative) of the f64 chain's value. Its bf16 is the f64 value's wherever
    the two lie on one side of every bf16 rounding midpoint: wherever ``qh +
    ql`` is further than 2^-AMB_EXP from one (2^-40: about 2^-31 of all
    elements are not), and in the range where f32 keeps those bits.
    ``ambiguous`` marks the others; the caller takes the f64 expression for
    them."""
    rh = r64.to(tl.float32)
    rl = (r64 - rh.to(tl.float64)).to(tl.float32)
    ph = x * rh
    pl = tl.fma(x, rh, -ph) + x * rl
    qh = ph * c
    ql = tl.fma(ph, c, -qh) + pl * c
    # bf16 round-to-nearest-even of qh + ql: away from zero past ``mid``, the
    # midpoint between qh's truncation and the next bf16 out (qh - mid is exact:
    # one binade), i.e. where d has qh's sign
    trunc = qh.to(tl.uint32, bitcast=True) & 0xFFFF0000
    mid = (trunc | 0x8000).to(tl.float32, bitcast=True)
    d = (qh - mid) + ql
    up = (d * qh > 0.0).to(tl.uint32)
    y = (trunc + (up << 16)).to(tl.float32, bitcast=True)
    # Undecided: within 2^-AMB_EXP of the midpoint (ties included); NaN and inf
    # (the compare is false on NaN, and an inf's midpoint is NaN); below 2^-80,
    # where the f32 products lose bits, unless x or c is 0 (then the product is
    # that zero, its sign included, in both).
    aq = tl.abs(qh)
    tiny = (aq < 2.0**-80) & (x != 0.0) & (c != 0.0)
    ambiguous = ~(tl.abs(d) > aq * (2.0**-AMB_EXP)) | tiny
    return y, ambiguous


@triton.jit
def _gemma_rmsnorm_mxfp8_kernel(
    x_ptr,
    res_ptr,  # residual in, or x_ptr when HAS_RES is False
    w_ptr,
    q_ptr,  # [M, K] fp8 out
    s_ptr,  # [M, K / 32] uint8 E8M0 codes out
    res_out_ptr,  # [M, K] bf16 out: x + residual (HAS_RES)
    stride_x,
    stride_r,
    eps,
    K: tl.constexpr,
    G: tl.constexpr,  # K / 32
    GP: tl.constexpr,  # G rounded up to a power of two
    HAS_RES: tl.constexpr,
    AMB_EXP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, GP)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = offs < K
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        # the norm reads the fp32 sum; the residual carried on is its bf16
        # (aiter's fused_qk_rmsnorm_group_quant, which GemmaRMSNorm runs)
        r = tl.load(res_ptr + row * stride_r + offs, mask=mask, other=0.0)
        x = x + r.to(tl.float32)
        tl.store(res_out_ptr + row * K + offs, x.to(tl.bfloat16), mask=mask)
    var = tl.sum(tl.sum(x * x, 1), 0) / K
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if eps.dtype == tl.float64:
        # Inductor's launch (see the module docstring): the f64 expression's
        # bytes in f32 arithmetic, the f64 expression itself for an element
        # that is not decided there (x and w read again: nothing of the fast
        # path lives across the branch)
        r64 = tl.rsqrt(var + eps)
        y, ambiguous = _bf16_of_f64_chain(x, r64, 1.0 + w, AMB_EXP)
        if tl.max(ambiguous.to(tl.int32)) > 0:
            x2 = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0)
            x2 = x2.to(tl.float32)
            if HAS_RES:
                r2 = tl.load(res_ptr + row * stride_r + offs, mask=mask, other=0.0)
                x2 = x2 + r2.to(tl.float32)
            w2 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            exact = (x2 * r64 * (1.0 + w2)).to(tl.bfloat16).to(tl.float32)
            y = tl.where(ambiguous, exact, y)
    else:
        y = (x * tl.rsqrt(var + eps) * (1.0 + w)).to(tl.bfloat16).to(tl.float32)
    q, code, _ = fp8_groups(y)
    tl.store(q_ptr + row * K + offs, q, mask=mask)
    tl.store(s_ptr + row * G + groups, code.to(tl.uint8), mask=groups < G)


def gemma_rmsnorm_mxfp8(
    x: torch.Tensor,  # [M, K] bf16
    weight: torch.Tensor,  # [K]
    eps: float,
    residual: torch.Tensor | None = None,
):
    """``GemmaRMSNorm(x [+ residual])`` quantized to MXFP8: ``(values [M, K]
    E4M3, scales [M, K / 32] E8M0, residual out or None)``."""
    M, K = x.shape
    assert x.dtype == torch.bfloat16 and K % 32 == 0 and x.stride(1) == 1
    assert residual is None or (
        residual.shape == x.shape
        and residual.dtype == x.dtype
        and residual.stride(1) == 1
    )
    q = torch.empty(M, K, dtype=FP8_DTYPE, device=x.device)
    s = torch.empty(M, K // 32, dtype=torch.uint8, device=x.device)
    res_out = torch.empty_like(x) if residual is not None else None
    if M:
        _gemma_rmsnorm_mxfp8_kernel[(M,)](
            x, x if residual is None else residual, weight, q, s,
            x if res_out is None else res_out,
            x.stride(0), 0 if residual is None else residual.stride(0), float(eps),
            K=K, G=K // 32, GP=1 << (K // 32 - 1).bit_length(),
            HAS_RES=residual is not None, AMB_EXP=AMB_EXP, num_warps=8,
        )  # fmt: skip
    return q, s.view(_E8M0), res_out
