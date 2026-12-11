# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AITER fused ops for the DiT block patches of ``plugin.py``, with torch backwards.

The forwards run AITER's Triton ops; the backwards run the torch ops autograd would.
AITER's indexed ops take a table and one row index per token, so a ``[B or 1, S or 1, D]``
operand broadcast over ``x`` ``[B, S, D]`` becomes a table of its rows and an index per
token. Each function returns None for inputs it does not cover; the caller keeps the
original ops. Imported on first use, after the trainer has set the device.
"""

from __future__ import annotations

import inspect
import logging
from collections import OrderedDict

import torch

logger = logging.getLogger(__name__)

# int32 row indices per (kind, b, s, device): an LRU of eager entries, plus the entries a CUDA graph
# capture read. Those stay as long as the process, since a replay reads their memory: past
# _CAPTURED_MAX shapes they are still kept, with a warning, rather than evicted under a live graph
_INDICES = OrderedDict()
_INDICES_MAX = 64
_CAPTURED_INDICES = {}
_CAPTURED_MAX = 256


def _capturing(t):
    return t.is_cuda and torch.cuda.is_current_stream_capturing()


def _index_kind(t, b, s):
    if t.dim() != 3 or t.stride(-1) != 1:
        return None
    rows = tuple(t.shape[:2])
    if rows == (b, s):
        return "token"
    if rows == (b, 1):
        return "batch"
    if rows == (1, s):
        return "position"
    if rows == (1, 1):
        return "shared"
    return None


def _table_and_indices(t, kind, b, s):
    """``t`` as a ``[G, D]`` table and the int32 table row of each of the ``b * s`` tokens."""
    key = (kind, b, s, t.device)
    capturing = _capturing(t)
    idx = _CAPTURED_INDICES.get(key)
    if idx is None:
        idx = _INDICES.pop(key, None)
        if idx is None:
            m = torch.arange(b * s, dtype=torch.int32, device=t.device)
            idx = {"token": m, "batch": m // s, "position": m % s, "shared": m * 0}[
                kind
            ]
            # built eagerly before any capture; one built inside a capture lives in its graph's pool
            if capturing:
                return t.reshape(-1, t.shape[-1]), idx
        if capturing:
            _CAPTURED_INDICES[key] = idx
            if len(_CAPTURED_INDICES) == _CAPTURED_MAX + 1:
                logger.warning(
                    "%d index shapes read by CUDA graph captures are kept for the process",
                    len(_CAPTURED_INDICES),
                )
        else:
            _INDICES[key] = idx
            while len(_INDICES) > _INDICES_MAX:
                _INDICES.popitem(last=False)
    return t.reshape(-1, t.shape[-1]), idx


class _LayerNormModulate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shift, scale, eps, kind):
        from aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln import (
            fused_layernorm_indexed_adaln,
        )

        b, s, n = x.shape
        # layernorm_modulate checks that shift and scale broadcast the same way: one index for both
        shift_t, idx = _table_and_indices(shift, kind, b, s)
        scale_t = scale.reshape(-1, scale.shape[-1])
        x2 = x.reshape(b * s, n)
        y = fused_layernorm_indexed_adaln(x2, shift_t, scale_t, idx, eps)
        ctx.save_for_backward(x2, shift, scale, scale_t, idx)
        ctx.eps, ctx.x_shape = eps, x.shape
        return y.view(b, s, n)

    @staticmethod
    def backward(ctx, dy):
        from aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln import (
            fused_layernorm_indexed_adaln_backward,
        )

        x2, shift, scale, scale_t, idx = ctx.saved_tensors
        b, s, n = ctx.x_shape
        dy = dy.contiguous()
        dx = dshift = dscale = None
        if ctx.needs_input_grad[0]:
            # the second result is the per-row scale gradient, None without need_scale_grad: it is
            # dy * layernorm(x) in fp32, which does not depend on scale, so the torch dscale below
            # is the same formula (equal to fp32 rounding) and also runs when x needs no gradient
            dx, _ = fused_layernorm_indexed_adaln_backward(
                dy.view(b * s, n), x2, scale_t, idx, ctx.eps
            )
            dx = dx.view(b, s, n)
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            # the shift / scale gradients in torch, reduced over their broadcast dims
            xhat = torch.nn.functional.layer_norm(x2.float(), (n,), eps=ctx.eps)
            xhat = xhat.view(b, s, n)
            if ctx.needs_input_grad[1]:
                red = [i for i in range(2) if shift.shape[i] == 1 and dy.shape[i] != 1]
                g = dy.float()
                dshift = (g.sum(dim=red, keepdim=True) if red else g).to(shift.dtype)
            if ctx.needs_input_grad[2]:
                red = [i for i in range(2) if scale.shape[i] == 1 and dy.shape[i] != 1]
                p = dy.float() * xhat
                dscale = (p.sum(dim=red, keepdim=True) if red else p).to(scale.dtype)
        return dx, dshift, dscale, None, None


def layernorm_modulate(x, shift, scale, eps):
    """``layer_norm(x, eps) * (1 + scale) + shift`` (no affine weights) in one AITER launch
    each way; ``x`` is ``[B, S, D]`` bf16 and ``shift`` / ``scale`` broadcast to it the same
    way. None if the inputs are not covered."""
    if x.dim() != 3 or x.dtype != torch.bfloat16 or x.stride(-1) != 1:
        return None
    if shift.dtype != x.dtype or scale.dtype != x.dtype:
        return None
    b, s, _ = x.shape
    kind = _index_kind(shift, b, s)
    if kind is None or _index_kind(scale, b, s) != kind:
        return None
    return _LayerNormModulate.apply(x, shift, scale, eps, kind)


class _GateResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, residual, kind, save):
        from aiter.ops.triton.fusions.fused_indexed_gated_residual import (
            fused_indexed_gated_residual,
        )

        b, s, n = x.shape
        gate_t, idx = _table_and_indices(gate, kind, b, s)
        # AITER computes residual_arg + gate[idx] * x_arg: our x is the residual stream
        out = fused_indexed_gated_residual(
            x.reshape(b * s, n),
            residual.reshape(b * s, n),
            gate_t,
            idx,
            round_intermediate=True,
        )
        if save:
            ctx.save_for_backward(gate, residual)
        return out.view(b, s, n)

    @staticmethod
    def backward(ctx, grad):
        # the ops autograd runs for x + gate * residual; gate broadcasts over x, residual does not
        gate, residual = ctx.saved_tensors
        dgate = dres = None
        if ctx.needs_input_grad[1]:
            red = [i for i in range(2) if gate.shape[i] == 1 and grad.shape[i] != 1]
            p = grad * residual
            dgate = (p.sum(dim=red, keepdim=True) if red else p).to(gate.dtype)
        if ctx.needs_input_grad[2]:
            dres = (grad * gate).to(residual.dtype)
        return grad, dgate, dres, None, None


def gate_residual(x, gate, residual):
    """``x + gate * residual`` in one AITER launch with torch's rounding (the product is
    rounded to bf16 before the add), so the output equals the two ops; bf16 ``[B, S, D]``
    ``x`` and ``residual``, ``gate`` broadcast to them. None if the inputs are not covered.
    """
    if not (x.dtype == gate.dtype == residual.dtype == torch.bfloat16):
        return None
    if x.dim() != 3 or tuple(residual.shape) != tuple(x.shape):
        return None
    if x.stride(-1) != 1 or residual.stride(-1) != 1:
        return None
    b, s, _ = x.shape
    kind = _index_kind(gate, b, s)
    if kind is None:
        return None
    save = torch.is_grad_enabled() and (
        x.requires_grad or gate.requires_grad or residual.requires_grad
    )
    return _GateResidual.apply(x, gate, residual, kind, save)


_ROPE_ARGS = (
    "x",
    "out",
    "cos",
    "sin",
    "positions",
    "offsets",
    "rotate_style",
    "reuse_freqs_front_part",
    "nope_first",
    "inplace",
)
_ROPE = {}


def _check_rope(rope):
    """AITER's ``_rope_cached_fwd`` / ``_rope_cached_bwd`` and ``RotateStyle.GPTJ`` from ``rope``.

    The private launchers take a preallocated ``out``, so the SBHD kernel writes the ``[B, S, H, D]``
    result through a transposed view; the public ``rope_cached_fwd`` / ``_bwd`` allocate an SBHD output
    that would need a copy back. Private names carry no stability contract, so the names and the
    leading parameters are checked, and the launchers are called by keyword.
    """
    fwd = getattr(rope, "_rope_cached_fwd", None)
    bwd = getattr(rope, "_rope_cached_bwd", None)
    gptj = getattr(getattr(rope, "RotateStyle", None), "GPTJ", None)
    n = len(_ROPE_ARGS)
    if gptj is None or not all(
        callable(f) and tuple(inspect.signature(f).parameters)[:n] == _ROPE_ARGS
        for f in (fwd, bwd)
    ):
        raise RuntimeError(
            f"triton_rope: {rope.__name__} no longer provides RotateStyle.GPTJ and "
            f"_rope_cached_fwd / _rope_cached_bwd({', '.join(_ROPE_ARGS)}, ...); "
            "turn triton_rope off or update aiter_fusions.rope"
        )
    return fwd, bwd, gptj


def _rope_launchers():
    if not _ROPE:
        from aiter.ops.triton.rope import rope

        _ROPE["launchers"] = _check_rope(rope)
    return _ROPE["launchers"]


def _rotate(x, cos, sin, heads, backward):
    fwd, bwd, gptj = _rope_launchers()
    b, s, width = x.shape
    d = width // heads
    out = torch.empty((b, s, heads, d), dtype=x.dtype, device=x.device)
    (bwd if backward else fwd)(
        x=x.view(b, s, heads, d).transpose(0, 1),
        out=out.transpose(0, 1),
        cos=cos,
        sin=sin,
        positions=None,
        offsets=None,
        rotate_style=gptj,
        reuse_freqs_front_part=True,
        nope_first=False,
        inplace=False,
    )
    return out.view(b, s, width)


class _Rope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, heads):
        ctx.save_for_backward(cos, sin)
        ctx.heads = heads
        return _rotate(x, cos, sin, heads, backward=False)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        return _rotate(grad.contiguous(), cos, sin, ctx.heads, True), None, None, None


def rope(x, cos, sin, heads):
    """GPT-J RoPE of ``x`` ``[B, S, heads * D]`` with fp32 ``cos`` / ``sin`` ``[S, 1, 1, D / 2]``,
    one AITER launch each way (the backward rotates by the negated angle)."""
    return _Rope.apply(x, cos, sin, heads)
