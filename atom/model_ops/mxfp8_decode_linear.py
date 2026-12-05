# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decode rows of a preshuffled MXFP8 1x32 linear through aiter's ``mxfp8_decode_linear``
(gfx950): shuffled-code quant + decode GEMM instead of ``quantize_fp8`` + the preshuffled bmm, at
the rows aiter has (MiniMax-M3.1 TP4 QKV 129-512, o_proj 33-512); everything else keeps
``native_quant_linear``. ``prepare`` keeps a copy of the scales in the GEMM's order (N * K / 32
bytes) and compiles every row before graph capture. ``ATOM_MXFP8_DECODE_GEMM=0`` turns it off.
A full-precision weight sync refuses per_1x32 FP8 layers, so the copy never goes stale.
"""

import functools

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.utils import envs


@functools.cache
def _op():
    """aiter's module, or None for an aiter without it / a GPU it does not serve."""
    if not envs.ATOM_MXFP8_DECODE_GEMM:
        return None
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        return None
    try:
        from aiter.ops.flydsl import mxfp8_decode_linear
    except ImportError:
        return None
    return mxfp8_decode_linear


def prepare(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor | None:
    """At load, for a (16, 16)-preshuffled e4m3 weight with row-major [N, K / 32] e8m0 scales:
    the scales in the decode GEMM's order with every row compiled, or None when aiter has no
    row for this shape (the layer then keeps ``native_quant_linear``)."""
    op = _op()
    n, k = weight.shape
    if (
        op is None
        or weight.dtype != torch.float8_e4m3fn
        or op.config(op.MAX_ROWS, n, k) is None
    ):
        return None
    scale = op.shuffle_weight_scale(weight_scale.data.contiguous())
    op.warmup(weight, scale)
    return scale


def _fake(x, weight, weight_scale, decode_scale):
    return torch.empty(
        (*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )


@torch_compile_guard(gen_fake=_fake, mutates_args=[])
def mxfp8_decode_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    decode_scale: torch.Tensor,
) -> torch.Tensor:
    """bf16 ``x @ W^T`` of a preshuffled MXFP8 1x32 linear (``prepare``'d): aiter's decode linear at
    the row counts it serves, else ``native_quant_linear`` (bit for bit today's path).
    """
    n, k = weight.shape
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    op = _op()
    if op is not None and op.supported(m, n, k):
        y = op.mxfp8_decode_linear(x2.contiguous(), weight, decode_scale)
    else:
        from atom.model_ops.blockscale import native_quant_linear

        y = native_quant_linear(
            x2,
            weight,
            weight_scale,
            weight_group_rows=1,
            weight_preshuffled=True,
            dtype=torch.bfloat16,
        )
    return y.view(*lead, n)
