# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The fallback draft's QSA norm, interleaved-MRoPE RoPE and BF16 K / V cache publication in one launch."""

import torch
import triton
import triton.language as tl

from atom.model_ops.qwen4_exp.ops.qsa_prologue import _gemma_norm_mrope_head


@triton.jit
def _qsa_norm_rope_cache_kernel(
    Q,
    K,
    V,
    QW,
    KW,
    OQ,
    KC,
    VC,
    SLOT,
    COS,
    SIN,
    POS,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    PS: tl.constexpr,
    PA: tl.constexpr,
    CS: tl.constexpr,
    BS: tl.constexpr,
    SLOTS: tl.constexpr,
    EPS: tl.constexpr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // (QH + KH)
    head = row % (QH + KH)
    d = tl.arange(0, D)
    if head < QH:
        src = Q + token * QS + head * D
        weight = QW
    else:
        src = K + token * KS + (head - QH) * D
        weight = KW
    # DualRMSNorm's BF16 result, then the RoPE of `qsa_apply_mrope`.
    out = _gemma_norm_mrope_head(
        src, weight, EPS, COS, SIN, POS + token * PS, PA, d, D, RD, SH, SW
    )
    if head < QH:
        tl.store(OQ + (token * QH + head) * D + d, out)
    else:
        slot = tl.load(SLOT + token).to(tl.int64)
        address = (slot // BS) * CS + (slot % BS) * KH * D + (head - QH) * D + d
        value = tl.load(V + token * VS + (head - QH) * D + d)
        valid = (slot >= 0) & (slot < SLOTS)
        tl.store(KC + address, out, valid)
        tl.store(VC + address, value, valid)


def qsa_norm_rope_cache(q, k, value, norm, rope, positions, k_cache, v_cache, slots):
    """Normalize / rotate Q and K (interleaved MRoPE) and publish K / V once for decode or MTP verify rows.

    The per-head norm and both RoPE products retain their BF16 endpoints. Query is contiguous; K goes directly to the
    existing NHD paged BF16 cache. Negative slots preserve padded-request cache rows. Each CTA reads only its own query
    row; q4 has no inter-row dependency here.
    """
    if not getattr(rope, "mrope_interleaved", False):
        raise ValueError(
            "the fallback draft's QSA epilogue rotates interleaved MRoPE sections only"
        )
    tokens, q_heads, dim = q.shape
    query = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    sections = getattr(rope, "mrope_section", None) or [rope.rotary_dim // 2, 0, 0]
    _qsa_norm_rope_cache_kernel[(tokens * (q_heads + k.shape[1]),)](
        q,
        k,
        value,
        norm.q_norm.weight,
        norm.k_norm.weight,
        query,
        k_cache,
        v_cache,
        slots,
        rope.cos_cache,
        rope.sin_cache,
        positions,
        QS=q.stride(0),
        KS=k.stride(0),
        VS=value.stride(0),
        PS=positions.stride(-1),
        PA=(
            positions.stride(0)
            if positions.ndim == 2 and positions.shape[0] == 3
            else 0
        ),
        CS=k_cache.stride(0),
        BS=k_cache.shape[1],
        SLOTS=k_cache.shape[0] * k_cache.shape[1],
        EPS=norm._eps,
        QH=q_heads,
        KH=k.shape[1],
        D=dim,
        RD=rope.rotary_dim,
        SH=sections[1],
        SW=sections[2],
        num_warps=1,
        enable_fp_fusion=False,
    )
    return query
