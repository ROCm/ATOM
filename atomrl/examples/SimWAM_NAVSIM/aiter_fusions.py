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

import torch

_INDICES = {}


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
    idx = _INDICES.get(key)
    if idx is None:
        m = torch.arange(b * s, dtype=torch.int32, device=t.device)
        idx = {"token": m, "batch": m // s, "position": m % s, "shared": m * 0}[kind]
        # built eagerly before any capture; inside a capture it is not kept
        if not torch.cuda.is_current_stream_capturing():
            _INDICES[key] = idx
    return t.reshape(-1, t.shape[-1]), idx


class _LayerNormModulate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shift, scale, eps, kind):
        from aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln import (
            fused_layernorm_indexed_adaln,
        )

        b, s, n = x.shape
        shift_t, idx = _table_and_indices(shift, kind, b, s)
        scale_t, _ = _table_and_indices(scale, kind, b, s)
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
        # the ops autograd runs for x + gate * residual; the engine reduces the full-size
        # gate gradient over its broadcast dims, as for the original ops
        gate, residual = ctx.saved_tensors
        dgate = (grad * residual).to(gate.dtype) if ctx.needs_input_grad[1] else None
        dres = (grad * gate).to(residual.dtype) if ctx.needs_input_grad[2] else None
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


class _LoRALinearCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lora_a, lora_b, wa, bias_a, scale, gemm, save):
        from aiter.ops.triton.gemm.fused.fused_gemm_a16w16_mul_add import (
            fused_gemm_a16w16_mul_add,
        )

        r = lora_a.shape[0]
        n = wa.shape[0] - r
        x2 = x.reshape(-1, x.shape[-1])
        y = gemm(x2, wa, bias_a)
        # base + scale * (x @ A.T) @ B.T in fp32, rounded once
        out = fused_gemm_a16w16_mul_add(
            y[:, n:], lora_b, scale, y[:, :n], dtype=x.dtype
        )
        if save:
            # the scaled copy of x @ A.T: the B gradient then needs no scaling kernel
            ctx.save_for_backward(x2, y[:, n:] * scale, lora_b, wa)
        ctx.scale, ctx.x_shape = scale, x.shape
        return out.view(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, grad):
        x2, mid_s, lora_b, wa = ctx.saved_tensors
        n = lora_b.shape[0]
        g2 = grad.reshape(-1, n)
        # scaled after the rank-r GEMM instead of on the full gradient: the same values
        # for a power-of-two scale
        dmid = (g2 @ lora_b) * ctx.scale
        dx = da = db = None
        if ctx.needs_input_grad[0]:
            dx = (g2 @ wa[:n] + dmid @ wa[n:]).view(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            da = dmid.t() @ x2
        if ctx.needs_input_grad[2]:
            db = g2.t() @ mid_s
        return dx, da, db, None, None, None, None, None


def lora_linear(x, lora_a, lora_b, wa, bias_a, scale, gemm, save=None):
    """``x @ W.T + bias + scale * (x @ A.T) @ B.T`` where ``wa`` is ``[W; A]`` in one tensor
    (``lora_a`` is its last ``r`` rows) and ``bias_a`` the bias padded with ``r`` zeros: one
    GEMM ``gemm(x2d, wa, bias_a)`` gives the base output and ``x @ A.T`` side by side, then
    AITER's ``fused_gemm_a16w16_mul_add`` adds ``scale * mid @ B.T`` in fp32 and rounds once.
    The backward runs torch GEMMs. ``save`` says whether to keep what the backward needs;
    by default whenever an input requires grad, as autograd's ``needs_input_grad``."""
    if save is None:
        save = x.requires_grad or lora_a.requires_grad or lora_b.requires_grad
    return _LoRALinearCat.apply(x, lora_a, lora_b, wa, bias_a, scale, gemm, save)
