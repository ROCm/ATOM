# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decode rows of a preshuffled MXFP8 1x32 linear through aiter's MXFP8 decode linear
(``aiter.ops.flydsl.mxfp8_decode_linear``, gfx950): the activation is quantized straight into the
weight's (16, 16) code layout and the decode GEMM reads both operands as contiguous 1 KB blocks,
instead of row-major ``quantize_fp8`` codes + the preshuffled bmm. aiter has rows for the
MiniMax-M3.1 TP4 QKV (N 2560 x K 6144, 129-512 rows) and o_proj (N 6144 x K 2048, 33-512 rows);
every other row count, and every other shape, keeps ``native_quant_linear``.

The scale copy is made in ``process_weights_after_loading``, and a weight sync refreshes it in
place (``refresh``, from the rollout weight updater). A weight-cache client receives the copy
with the layer, but not the warm-up: graph capture's eager pass compiles the captured row
counts, and any other row count compiles on its first step.

``ATOM_MXFP8_DECODE_GEMM=0`` turns it off. The weight keeps its storage; ``prepare`` adds a copy
of the scales in the order the GEMM reads (N * K / 32 bytes: 0.5 MB for the QKV, 0.4 MB for the
o_proj of a layer) and compiles every row before graph capture.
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


def refresh(decode_scale: torch.Tensor, weight_scale: torch.Tensor) -> None:
    """After a weight sync rewrote ``weight_scale`` (row-major [N, K / 32] e8m0): write the
    decode GEMM's copy again, in place (a captured graph holds its address).

    Future-proofing today: a full-precision sync refuses per_1x32 FP8 parameters before
    writing (``ReloadPolicyMixin._unreloadable_params``), so the updater reaches its 1x32
    scale branch, and this call, only for a module that syncs its own weights, or once
    that refusal is lifted. The call keeps the copy from going stale on that day."""
    decode_scale.copy_(_op().shuffle_weight_scale(weight_scale.data.contiguous()))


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
    return _bf16_linear(x, weight, weight_scale, decode_scale)


def _bf16_linear(x, weight, weight_scale, decode_scale):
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


def _qout_fake(x, weight, weight_scale, decode_scale, layer_name):
    return _fake(x, weight, weight_scale, decode_scale)


@torch_compile_guard(gen_fake=_qout_fake, mutates_args=[])
def mxfp8_decode_linear_qout(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    decode_scale: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """o_proj of a MiniMax-M3 layer whose attention may write its MXFP8 input itself
    (ATOM_M3_ATTN_QOUT, ``attn_qout``). When the attention parked row-major codes for this
    step, ``x`` (its bf16 output) was not written: the GEMM runs on the codes, through
    aiter's decode GEMM at the rows it serves (no quantizer launch), else through
    ``native_quant_linear`` with those codes. Otherwise ``x`` is the attention's bf16
    output and this is ``mxfp8_decode_linear``. Decided per call, inside the op, so a
    compiled graph serves every row count."""
    from atom.model_ops.minimax_m3.attn_qout import take_parked

    n, k = weight.shape
    m = x.numel() // k
    lead = x.shape[:-1] if x.shape[-1] == k else (m,)
    parked = take_parked(layer_name, m)
    if parked is None:
        return _bf16_linear(x, weight, weight_scale, decode_scale)
    codes, scales = parked
    op = _op()
    if (
        op is not None
        and hasattr(op, "mxfp8_decode_gemm_rowmajor")
        and op.supported(m, n, k)
    ):
        y = op.mxfp8_decode_gemm_rowmajor(codes, scales, weight, decode_scale)
    else:
        from atom.model_ops.blockscale import native_quant_linear

        y = native_quant_linear(
            codes,
            weight,
            weight_scale,
            x_scale=scales,
            weight_group_rows=1,
            weight_preshuffled=True,
            dtype=torch.bfloat16,
        )
    return y.view(*lead, n)
