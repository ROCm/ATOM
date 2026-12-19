# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 sparse MLA via aiter Triton kernels (MI308X-optimised).

Layout adapter: Lumen uses [B,S,H,D] batched tensors; aiter expects flat [N,H,D].
Calls ``sparse_mla_dsv4_train`` from the installed official AITER package (fwd + bwd autograd).
"""

from __future__ import annotations

import torch
from aiter.ops.triton.attention.sparse_mla_dsv4_train import (
    sparse_mla_bwd,
    sparse_mla_dsv4_train,
    sparse_mla_fwd,
)


def _to_flat(q, kv, topk_idxs):
    """Convert batched layout to aiter flat layout with global KV indices."""
    B, S, H, D = q.shape
    S_kv = kv.shape[1]
    N = B * S
    q_flat = q.reshape(N, H, D).contiguous()
    kv_flat = kv.reshape(B * S_kv, D).contiguous()
    idx = topk_idxs.reshape(N, -1).to(torch.int32).contiguous()
    if B > 1:
        offsets = (torch.arange(B, device=idx.device, dtype=idx.dtype) * S_kv).view(
            B, 1, 1
        )
        idx_b = idx.view(B, S, -1) + offsets
        valid = idx_b >= 0
        idx = torch.where(valid, idx_b, torch.full_like(idx_b, -1)).reshape(N, -1)
    return q_flat, kv_flat, idx, (B, S, H, D)


class _SparseMLAWithLse(torch.autograd.Function):
    """aiter's ``SparseMLADSV4Function`` that also returns the per-head LSE (no gradient)."""

    @staticmethod
    def forward(ctx, q, kv, attn_sink, indices, scale):
        out, lse = sparse_mla_fwd(q, kv, attn_sink, indices, scale)
        ctx.save_for_backward(q, kv, out, indices, lse, attn_sink)
        ctx.scale = scale
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, do, _dlse):
        q, kv, o, indices, lse, attn_sink = ctx.saved_tensors
        has_sink = attn_sink is not None and attn_sink.numel() > 1
        dq, dkv, d_sink = sparse_mla_bwd(
            q,
            kv,
            o,
            do.contiguous(),
            indices,
            lse,
            attn_sink if has_sink else None,
            ctx.scale,
        )
        return dq.to(q.dtype), dkv.to(kv.dtype), d_sink, None, None


def sparse_attn_triton(q, kv, attn_sink, topk_idxs, sm_scale=None, return_lse=False):
    """Drop-in replacement for sparse_attn_tilelang with identical signature.

    ``return_lse=True`` also returns the FP32 log-sum-exp ``[B,S,H]`` of the scaled scores
    over the selected rows and the sink (natural log).
    """
    q_flat, kv_flat, idx_flat, shape = _to_flat(q, kv, topk_idxs)
    sink = attn_sink
    if sink is not None and sink.dtype != torch.float32:
        sink = sink.float()
    B, S, H, D = shape
    if return_lse:
        scale = sm_scale if sm_scale is not None else D**-0.5
        out_flat, lse = _SparseMLAWithLse.apply(q_flat, kv_flat, sink, idx_flat, scale)
        return out_flat.reshape(B, S, H, D).clone(), lse.reshape(B, S, H)
    out_flat = sparse_mla_dsv4_train(q_flat, kv_flat, sink, idx_flat, sm_scale)
    # Clone so downstream in-place RoPE (deepseek_v4.apply_rotary_emb) does not
    # mutate the tensor saved by SparseMLADSV4Function for backward.
    return out_flat.reshape(B, S, H, D).clone()
