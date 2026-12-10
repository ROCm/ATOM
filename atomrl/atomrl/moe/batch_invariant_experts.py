# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Batch-invariant BF16 MoE kernels shared by ATOM rollout and the trainer (ATOMRL_CONSISTENT=1).

Routing (``fused_route``): one Triton program per row does the top-k on the gate
logits, the softmax weights and the renormalization, and writes int32 expert
ids plus the all-ones weights the expanded expert call needs. Ties go to the
lower expert id. With renormalization the weights are exactly a softmax over the
selected logits, which is also what the backward differentiates.

Router logits (``router_gemm``): ``x @ W.T`` with one tile shape for every M, so
a row's logits do not depend on the rows around it.

Experts (``batch_invariant_experts_core``): aiter ``fused_moe`` on expanded rows
(each (token, slot) is its own row with topk=1 and weight 1, so stage 2 writes
every output element once), then ``_expanded_reduce`` sums the top-k rows of a
token in slot order in fp32. Weights are in ATOM's (16, 16)-shuffled layout.

Trainer (``BatchInvariantHFExperts``): forward is the core on shuffled copies
of the HF parameters; backward differentiates transformers' grouped-mm experts
on the same parameters. Parameters stay in HF layout (``gate_up_proj``
(E, 2I, H), ``down_proj`` (E, H, I)), so FSDP2, ``state_dict`` and weight sync
are unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

_REDUCE_BLOCK_H = 1024


def _dense(weight: torch.Tensor) -> torch.Tensor:
    """Unwrap an FSDP2/DTensor view to a dense tensor."""
    to_local = getattr(weight, "to_local", None)
    if not callable(to_local):
        return weight
    local = to_local()
    if tuple(local.shape) == tuple(weight.shape):
        return local
    return weight.full_tensor()


@triton.jit
def _route_kernel(
    logits_ptr,
    w_ptr,
    ids_ptr,
    ones_ptr,
    stride_row,
    x_ptr,
    xrep_ptr,
    H,
    E: tl.constexpr,
    K: tl.constexpr,
    NORM: tl.constexpr,
    EXPAND: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    if EXPAND:
        # Token t -> rows t*K .. t*K+K-1 of the expanded expert input.
        for h0 in range(0, H, BLOCK_H):
            hoffs = h0 + tl.arange(0, BLOCK_H)
            hmask = hoffs < H
            xv = tl.load(x_ptr + row * H + hoffs, mask=hmask, other=0.0)
            for j in tl.static_range(K):
                tl.store(xrep_ptr + (row * K + j) * H + hoffs, xv, mask=hmask)
    offs = tl.arange(0, E)
    x0 = tl.load(logits_ptr + row * stride_row + offs).to(tl.float32)
    x = x0
    ko = tl.arange(0, K)
    vals = tl.zeros([K], dtype=tl.float32)
    idxs = tl.zeros([K], dtype=tl.int32)
    for j in tl.static_range(K):
        mx = tl.max(x, axis=0)
        ix = tl.min(tl.where(x == mx, offs, E), axis=0)
        vals = tl.where(ko == j, mx, vals)
        idxs = tl.where(ko == j, ix, idxs)
        x = tl.where(offs == ix, float("-inf"), x)
    top = tl.max(vals, axis=0)
    e = tl.exp(vals - top)
    if NORM:
        denom = tl.sum(e, axis=0)
    else:
        denom = tl.sum(tl.exp(x0 - top), axis=0)
    w = e / denom
    tl.store(w_ptr + row * K + ko, w.to(w_ptr.dtype.element_ty))
    tl.store(ids_ptr + row * K + ko, idxs)
    tl.store(ones_ptr + row * K + ko, tl.full([K], 1.0, dtype=tl.float32))


def _route_launch(logits, top_k, renormalize, x=None):
    logits = logits.contiguous()
    m, e = logits.shape
    # tl.arange over E and K: both must be powers of two.
    if e & (e - 1) or top_k & (top_k - 1) or not 0 < top_k <= e:
        raise ValueError(
            f"fused_route needs a power-of-two expert count and top_k <= experts, "
            f"got {e} experts and top_k={top_k}"
        )
    w = torch.empty(m, top_k, dtype=logits.dtype, device=logits.device)
    ids = torch.empty(m, top_k, dtype=torch.int32, device=logits.device)
    ones = torch.empty(m * top_k, 1, dtype=torch.float32, device=logits.device)
    x_rep = None
    if x is not None:
        x = x.contiguous()
        x_rep = torch.empty(m * top_k, x.shape[1], dtype=x.dtype, device=x.device)
    if m:
        _route_kernel[(m,)](
            logits,
            w,
            ids,
            ones,
            logits.stride(0),
            x if x is not None else logits,
            x_rep if x_rep is not None else logits,
            x.shape[1] if x is not None else 0,
            E=e,
            K=top_k,
            NORM=renormalize,
            EXPAND=x is not None,
            BLOCK_H=1024,
            # One row per program (E=128, K=8): 1 warp is faster than 4 and bitwise the same.
            num_warps=1,
        )
    return w, ids, ones, x_rep


class _FusedRoute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, top_k, renormalize):
        w, ids, ones, _ = _route_launch(logits, top_k, renormalize)
        ctx.save_for_backward(logits, ids)
        ctx.renormalize = renormalize
        ctx.mark_non_differentiable(ids, ones)
        return w, ids, ones

    @staticmethod
    def backward(ctx, grad_w, _grad_ids, _grad_ones):
        logits, ids = ctx.saved_tensors
        lf = logits.float()
        idx = ids.long()
        g = grad_w.float()
        if ctx.renormalize:
            w = torch.softmax(lf.gather(1, idx), dim=-1)
            g_sel = w * (g - (w * g).sum(dim=-1, keepdim=True))
            g_logits = torch.zeros_like(lf).scatter_(1, idx, g_sel)
        else:
            p = torch.softmax(lf, dim=-1)
            wg = p.gather(1, idx) * g
            g_logits = torch.zeros_like(lf).scatter_(1, idx, wg) - p * wg.sum(
                dim=-1, keepdim=True
            )
        return g_logits.to(logits.dtype), None, None


def fused_route(router_logits, top_k, renormalize=True):
    """Top-k routing on gate logits (M, E): (weights (M, k) in the logits dtype,
    int32 ids (M, k), fp32 ones (M*k, 1)). E and k must be powers of two
    (ValueError otherwise)."""
    if torch.is_grad_enabled() and router_logits.requires_grad:
        return _FusedRoute.apply(router_logits, top_k, renormalize)
    w, ids, ones, _ = _route_launch(router_logits, top_k, renormalize)
    return w, ids, ones


def fused_route_expand(router_logits, x, top_k, renormalize=True):
    """Inference only: ``fused_route`` plus ``x`` repeated top_k times per token
    (row t*k+j = x[t]) from the same launch. Returns (weights, ids, ones, x_rep)."""
    return _route_launch(router_logits, top_k, renormalize, x=x)


_ROUTER_BLOCK_M = 16
_ROUTER_BLOCK_N = 16
# Decode reads each gate weight cold from HBM; long K tiles with 3 stages keep
# enough loads in flight.
_ROUTER_BLOCK_K = 512
_ROUTER_WARPS = 4
_ROUTER_STAGES = 3


@triton.jit
def _router_gemm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    K,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    row_ok = rm[:, None] < M
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(
            x_ptr + rm[:, None] * stride_xm + (k0 + rk)[None, :],
            mask=row_ok,
            other=0.0,
        )
        b = tl.load(w_ptr + rn[None, :] * stride_wn + (k0 + rk)[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(
        out_ptr + rm[:, None] * stride_om + rn[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=row_ok,
    )


def _router_gemm_launch(x, weight):
    x = x.contiguous()
    weight = weight.contiguous()
    m, k = x.shape
    n = weight.shape[0]
    if k % _ROUTER_BLOCK_K or n % _ROUTER_BLOCK_N:
        raise ValueError(
            f"router GEMM needs K % {_ROUTER_BLOCK_K} == 0 and "
            f"N % {_ROUTER_BLOCK_N} == 0, got K={k} N={n}"
        )
    out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    if m:
        grid = (triton.cdiv(m, _ROUTER_BLOCK_M), n // _ROUTER_BLOCK_N)
        _router_gemm_kernel[grid](
            x,
            weight,
            out,
            m,
            k,
            x.stride(0),
            weight.stride(0),
            out.stride(0),
            BLOCK_M=_ROUTER_BLOCK_M,
            BLOCK_N=_ROUTER_BLOCK_N,
            BLOCK_K=_ROUTER_BLOCK_K,
            num_warps=_ROUTER_WARPS,
            num_stages=_ROUTER_STAGES,
        )
    return out


class _RouterGemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return _router_gemm_launch(x, weight)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        g = grad_out.to(x.dtype)
        grad_x = g @ weight if ctx.needs_input_grad[0] else None
        grad_w = g.t() @ x if ctx.needs_input_grad[1] else None
        return grad_x, grad_w


def router_gemm(x, weight):
    """Gate logits ``x @ weight.T`` (x (M, K), weight (E, K), bf16 out, fp32
    accumulation); each row is independent of M. Backward is plain matmul.
    K % 512 == 0 and E % 16 == 0 (ValueError otherwise): a model whose hidden
    size or expert count is not aligned has to leave ATOMRL_BI_ROUTER_GEMM off."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return _RouterGemm.apply(x, weight)
    return _router_gemm_launch(x, weight)


@triton.jit
def _expanded_reduce_kernel(
    y_ptr, w_ptr, out_ptr, H, K: tl.constexpr, BLOCK_H: tl.constexpr
):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for j in tl.static_range(K):
        wj = tl.load(w_ptr + row * K + j).to(tl.float32)
        yj = tl.load(y_ptr + (row * K + j) * H + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        acc += wj * yj
    tl.store(out_ptr + row * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _expanded_reduce(y, weights):
    """out[m] = sum_j weights[m, j] * y[m*k + j], fp32 accumulation in slot order."""
    m, k = weights.shape
    h = y.shape[-1]
    y = y.contiguous()
    weights = weights.contiguous()
    out = torch.empty(m, h, dtype=y.dtype, device=y.device)
    if m:
        grid = (m, triton.cdiv(h, _REDUCE_BLOCK_H))
        _expanded_reduce_kernel[grid](y, weights, out, h, K=k, BLOCK_H=_REDUCE_BLOCK_H)
    return out


def batch_invariant_experts_core(
    x,
    w13,
    w2,
    top_weights,
    top_index,
    ones=None,
    expert_mask=None,
    activation=None,
    x_rep=None,
):
    """Expanded-row experts plus the fixed-order reduce; ``w13``/``w2`` are ATOM-shuffled.

    ``ones`` is the (M*k, 1) fp32 all-ones buffer from ``fused_route`` and
    ``x_rep`` the expanded input from ``fused_route_expand``; both are built
    here when not given.
    """
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    if activation is None:
        activation = ActivationType.Silu
    m, k = top_index.shape
    ids = top_index.to(torch.int32).contiguous().view(m * k, 1)
    if ones is None:
        ones = torch.ones(m * k, 1, dtype=torch.float32, device=x.device)
    if x_rep is None:
        x_rep = x.repeat_interleave(k, dim=0)
    y = fused_moe(
        x_rep,
        w13,
        w2,
        ones,
        ids,
        expert_mask=expert_mask,
        activation=activation,
        quant_type=QuantType.No,
    )
    return _expanded_reduce(y, top_weights)


def grouped_experts_reference(x, top_index, top_weights, gate_up, down):
    """transformers' grouped-mm experts on explicit HF-layout tensors (differentiable)."""
    from transformers.integrations.moe import _grouped_linear

    t, k = top_index.shape
    num_experts = gate_up.shape[0]
    ids = top_index.reshape(-1)
    ids_sorted, perm = torch.sort(ids)
    xs = x[perm // k]
    counts = torch.histc(ids_sorted.int(), bins=num_experts, min=0, max=num_experts - 1)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    gate, up = _grouped_linear(xs, gate_up, offs).chunk(2, dim=-1)
    y = _grouped_linear(F.silu(gate) * up, down, offs)
    y = y * top_weights.reshape(-1)[perm].unsqueeze(-1)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device)
    return y[inv].view(t, k, -1).sum(dim=1).to(x.dtype)


def experts_backward(ctx_needs, saved, grad_out):
    """Gradients of ``grouped_experts_reference`` for the saved (x, gate_up, down, ids, weights)."""
    x, gate_up, down, top_index, top_weights = saved
    need_x, need_w = ctx_needs
    with torch.enable_grad():
        xg = x.detach().requires_grad_(need_x)
        gu = gate_up.detach().requires_grad_(True)
        dn = down.detach().requires_grad_(True)
        wg = top_weights.detach().requires_grad_(need_w)
        out = grouped_experts_reference(xg, top_index.long(), wg, gu, dn)
        wrt = [
            t
            for t, need in ((xg, need_x), (gu, True), (dn, True), (wg, need_w))
            if need
        ]
        grads = iter(torch.autograd.grad(out, wrt, grad_out.contiguous()))
    g_x = next(grads) if need_x else None
    g_gu = next(grads)
    g_dn = next(grads)
    g_w = next(grads).to(top_weights.dtype) if need_w else None
    return g_x, g_gu, g_dn, g_w


class _BatchInvariantExperts(torch.autograd.Function):
    """Forward: the expanded experts on shuffled copies of the HF parameters.
    Backward: transformers' grouped-mm experts, recomputed from the saved inputs."""

    @staticmethod
    def forward(ctx, x, gate_up, down, top_index, top_weights):
        from aiter.ops.shuffle import shuffle_weight

        x = x.contiguous()
        w13 = shuffle_weight(gate_up.contiguous(), layout=(16, 16))
        w2 = shuffle_weight(down.contiguous(), layout=(16, 16))
        out = batch_invariant_experts_core(x, w13, w2, top_weights, top_index)
        ctx.save_for_backward(x, gate_up, down, top_index, top_weights)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        needs = ctx.needs_input_grad
        g_x, g_gu, g_dn, g_w = experts_backward(
            (needs[0], needs[4]), ctx.saved_tensors, grad_out
        )
        return g_x, g_gu, g_dn, None, g_w


class BatchInvariantHFExperts(nn.Module):
    """``Qwen3MoeExperts`` replacement: same HF parameters, batch-invariant forward."""

    def __init__(self, experts: nn.Module):
        super().__init__()
        self.gate_up_proj = experts.gate_up_proj
        self.down_proj = experts.down_proj
        self.num_experts = int(self.gate_up_proj.shape[0])

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] == 0:
            return torch.zeros_like(hidden_states)
        return _BatchInvariantExperts.apply(
            hidden_states,
            _dense(self.gate_up_proj),
            _dense(self.down_proj),
            top_k_index,
            top_k_weights,
        )
