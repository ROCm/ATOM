# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""csa28: the B decode CSA kernel with its output columns (and optionally its heads) spread
over more programs. New file; `paged_2src._sparse_attn_v4_paged_2src_csa_kernel` is unchanged.

Each program redoes, for the same row, the whole key loop of the original kernel in the same
order and with the same tiles (PREFIX_BLOCK_K = BLOCK_K = 32 keys, prefix then window):
scores = dot(q[16 heads, 512], kv[32, 512]^T) over the full D, the running max m, the scale
alpha and the sum l exactly as the original, and then accumulates P.V only into its own
BLOCK_DC output columns: acc = acc * alpha + dot(p.bf16, kv[32, cols]). Every output element
therefore sees the same sequence of operations as in the original kernel, provided the
compiler emits the same dot code for the QK product (same shapes and warps) and the same
per-element accumulation for the narrower P.V product. Only a byte comparison shows that.

Launch grid: (T, H / BLOCK_H, 512 / BLOCK_DC).
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.v4_kernels.pool_index import row_offset


@triton.jit
def _csa_cols_kernel(
    q_ptr,
    unified_kv_ptr,
    kv_indices_prefix_ptr,
    kv_indptr_prefix_ptr,
    kv_ptr,
    kv_indices_extend_ptr,
    kv_indptr_extend_ptr,
    attn_sink_ptr,
    out_ptr,
    q_stride_t: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_d: tl.constexpr,
    pkv_stride_n: tl.constexpr,
    pkv_stride_d: tl.constexpr,
    ekv_stride_n: tl.constexpr,
    ekv_stride_d: tl.constexpr,
    out_stride_t: tl.constexpr,
    out_stride_h: tl.constexpr,
    out_stride_d: tl.constexpr,
    H: tl.constexpr,
    softmax_scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DC: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PREFIX_BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_c = tl.program_id(2)

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, BLOCK_D)
    c_offs = pid_c * BLOCK_DC + tl.arange(0, BLOCK_DC)
    h_mask = h_offs < H

    q_ptrs = (
        q_ptr
        + t * q_stride_t
        + h_offs[:, None] * q_stride_h
        + d_offs[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)

    neg_large = -3.4028234663852886e38
    qk_scale = softmax_scale * 1.4426950408889634
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_DC), dtype=tl.float32)

    p_k_offs = tl.arange(0, PREFIX_BLOCK_K)
    p_start = tl.load(kv_indptr_prefix_ptr + t)
    p_end = tl.load(kv_indptr_prefix_ptr + t + 1)
    p_len = p_end - p_start

    for k_start in tl.range(0, p_len, PREFIX_BLOCK_K):
        k_pos = k_start + p_k_offs
        valid = k_pos < p_len
        slot = tl.load(kv_indices_prefix_ptr + p_start + k_pos, mask=valid, other=0)
        rows = row_offset(slot, pkv_stride_n)
        kv = tl.load(
            unified_kv_ptr + rows[:, None] + d_offs[None, :] * pkv_stride_d,
            mask=valid[:, None],
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(kv)) * qk_scale
        scores = tl.where(h_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(h_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        kv_c = tl.load(
            unified_kv_ptr + rows[:, None] + c_offs[None, :] * pkv_stride_d,
            mask=valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv_c)
        m_i = m_new
        l_i = l_new

    k_offs = tl.arange(0, BLOCK_K)
    e_start = tl.load(kv_indptr_extend_ptr + t)
    e_end = tl.load(kv_indptr_extend_ptr + t + 1)
    e_len = e_end - e_start

    for e_k_start in tl.range(0, e_len, BLOCK_K):
        k_pos = e_k_start + k_offs
        valid = k_pos < e_len
        slot = tl.load(kv_indices_extend_ptr + e_start + k_pos, mask=valid, other=0)
        kv = tl.load(
            kv_ptr + slot[:, None] * ekv_stride_n + d_offs[None, :] * ekv_stride_d,
            mask=valid[:, None],
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(kv)) * qk_scale
        scores = tl.where(h_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(h_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        kv_c = tl.load(
            kv_ptr + slot[:, None] * ekv_stride_n + c_offs[None, :] * ekv_stride_d,
            mask=valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv_c)
        m_i = m_new
        l_i = l_new

    sink = tl.load(attn_sink_ptr + h_offs, mask=h_mask, other=neg_large).to(tl.float32)
    sink = sink * 1.4426950408889634
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - m_final)
    l_final = l_i * alpha + tl.exp2(sink - m_final)

    denom = tl.maximum(l_final, 1.0e-30)
    out = tl.where(l_final[:, None] > 0.0, (acc * alpha[:, None]) / denom[:, None], 0.0)
    out_ptrs = (
        out_ptr
        + t * out_stride_t
        + h_offs[:, None] * out_stride_h
        + c_offs[None, :] * out_stride_d
    )
    tl.store(out_ptrs, out, mask=h_mask[:, None])


# name -> (BLOCK_H, BLOCK_DC, num_warps, num_stages, waves_per_eu)
VARIANTS = {
    "d2": (16, 256, 4, 1, 2),
    "d4": (16, 128, 4, 1, 2),
    "d8": (16, 64, 4, 1, 2),
    "d4h8": (8, 128, 4, 1, 2),
}


def csa_cols(
    q,
    unified_kv,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out=None,
    variant="d4",
    meta=None,
):
    """Same contract as `paged_2src._sparse_attn_v4_paged_2src_triton` on its KL_CSA_SPLITS=1
    path (BF16, H = 16, D = 512, int32 CSR lists without -1)."""
    T, H, D = q.shape
    assert q.dtype == unified_kv.dtype == kv.dtype == torch.bfloat16 and (H, D) == (
        16,
        512,
    )
    if out is None:
        out = torch.empty_like(q)
    block_h, block_dc, warps, stages, waves = meta or VARIANTS[variant]
    grid = (T, triton.cdiv(H, block_h), D // block_dc)
    _csa_cols_kernel[grid](
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        unified_kv.stride(0),
        unified_kv.stride(1),
        kv.stride(0),
        kv.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        H,
        float(softmax_scale),
        BLOCK_H=block_h,
        BLOCK_D=512,
        BLOCK_DC=block_dc,
        BLOCK_K=32,
        PREFIX_BLOCK_K=32,
        num_warps=warps,
        num_stages=stages,
        waves_per_eu=waves,
    )
    return out


# ---------------------------------------------------------------------------
# Same program shape as the original (one program a row, 16 heads x D512), the key loop
# software-pipelined by hand: the next block's slot list (PF_KV=False) or its slot list and
# KV rows (PF_KV=True) are loaded one iteration ahead. The arithmetic of every block is the
# original's, in the original order; only when loads are issued changes.
@triton.jit
def _csa_prefetch_kernel(
    q_ptr,
    unified_kv_ptr,
    kv_indices_prefix_ptr,
    kv_indptr_prefix_ptr,
    kv_ptr,
    kv_indices_extend_ptr,
    kv_indptr_extend_ptr,
    attn_sink_ptr,
    out_ptr,
    q_stride_t: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_d: tl.constexpr,
    pkv_stride_n: tl.constexpr,
    pkv_stride_d: tl.constexpr,
    ekv_stride_n: tl.constexpr,
    ekv_stride_d: tl.constexpr,
    out_stride_t: tl.constexpr,
    out_stride_h: tl.constexpr,
    out_stride_d: tl.constexpr,
    H: tl.constexpr,
    softmax_scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PREFIX_BLOCK_K: tl.constexpr,
    PF_KV: tl.constexpr,
):
    t = tl.program_id(0)
    pid_h = tl.program_id(1)

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, BLOCK_D)
    h_mask = h_offs < H

    q_ptrs = (
        q_ptr
        + t * q_stride_t
        + h_offs[:, None] * q_stride_h
        + d_offs[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)

    neg_large = -3.4028234663852886e38
    qk_scale = softmax_scale * 1.4426950408889634
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    p_k_offs = tl.arange(0, PREFIX_BLOCK_K)
    p_start = tl.load(kv_indptr_prefix_ptr + t)
    p_end = tl.load(kv_indptr_prefix_ptr + t + 1)
    p_len = p_end - p_start

    nvalid = p_k_offs < p_len
    nslot = tl.load(kv_indices_prefix_ptr + p_start + p_k_offs, mask=nvalid, other=0)
    if PF_KV:
        nkv = tl.load(
            unified_kv_ptr
            + row_offset(nslot, pkv_stride_n)[:, None]
            + d_offs[None, :] * pkv_stride_d,
            mask=nvalid[:, None],
            other=0.0,
        )
    for k_start in tl.range(0, p_len, PREFIX_BLOCK_K):
        valid = nvalid
        slot = nslot
        if PF_KV:
            kv = nkv
        k_next = k_start + PREFIX_BLOCK_K + p_k_offs
        nvalid = k_next < p_len
        nslot = tl.load(kv_indices_prefix_ptr + p_start + k_next, mask=nvalid, other=0)
        if PF_KV:
            nkv = tl.load(
                unified_kv_ptr
                + row_offset(nslot, pkv_stride_n)[:, None]
                + d_offs[None, :] * pkv_stride_d,
                mask=nvalid[:, None],
                other=0.0,
            )
        else:
            kv = tl.load(
                unified_kv_ptr
                + row_offset(slot, pkv_stride_n)[:, None]
                + d_offs[None, :] * pkv_stride_d,
                mask=valid[:, None],
                other=0.0,
            )

        scores = tl.dot(q, tl.trans(kv)) * qk_scale
        scores = tl.where(h_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(h_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new
        l_i = l_new

    k_offs = tl.arange(0, BLOCK_K)
    e_start = tl.load(kv_indptr_extend_ptr + t)
    e_end = tl.load(kv_indptr_extend_ptr + t + 1)
    e_len = e_end - e_start

    nvalid = k_offs < e_len
    nslot = tl.load(kv_indices_extend_ptr + e_start + k_offs, mask=nvalid, other=0)
    if PF_KV:
        nkv = tl.load(
            kv_ptr + nslot[:, None] * ekv_stride_n + d_offs[None, :] * ekv_stride_d,
            mask=nvalid[:, None],
            other=0.0,
        )
    for e_k_start in tl.range(0, e_len, BLOCK_K):
        valid = nvalid
        slot = nslot
        if PF_KV:
            kv = nkv
        k_next = e_k_start + BLOCK_K + k_offs
        nvalid = k_next < e_len
        nslot = tl.load(kv_indices_extend_ptr + e_start + k_next, mask=nvalid, other=0)
        if PF_KV:
            nkv = tl.load(
                kv_ptr + nslot[:, None] * ekv_stride_n + d_offs[None, :] * ekv_stride_d,
                mask=nvalid[:, None],
                other=0.0,
            )
        else:
            kv = tl.load(
                kv_ptr + slot[:, None] * ekv_stride_n + d_offs[None, :] * ekv_stride_d,
                mask=valid[:, None],
                other=0.0,
            )

        scores = tl.dot(q, tl.trans(kv)) * qk_scale
        scores = tl.where(h_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(h_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new
        l_i = l_new

    sink = tl.load(attn_sink_ptr + h_offs, mask=h_mask, other=neg_large).to(tl.float32)
    sink = sink * 1.4426950408889634
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - m_final)
    l_final = l_i * alpha + tl.exp2(sink - m_final)

    denom = tl.maximum(l_final, 1.0e-30)
    out = tl.where(l_final[:, None] > 0.0, (acc * alpha[:, None]) / denom[:, None], 0.0)
    out_ptrs = (
        out_ptr
        + t * out_stride_t
        + h_offs[:, None] * out_stride_h
        + d_offs[None, :] * out_stride_d
    )
    tl.store(out_ptrs, out, mask=h_mask[:, None])


# name -> (PF_KV, num_warps, num_stages, waves_per_eu)
PREFETCH = {"pf": (False, 4, 1, 2), "pfkv": (True, 4, 1, 2), "pfkv1": (True, 4, 1, 1)}


def csa_prefetch(
    q,
    unified_kv,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out=None,
    variant="pf",
):
    T, H, D = q.shape
    assert q.dtype == unified_kv.dtype == kv.dtype == torch.bfloat16 and (H, D) == (
        16,
        512,
    )
    if out is None:
        out = torch.empty_like(q)
    pf_kv, warps, stages, waves = PREFETCH[variant]
    _csa_prefetch_kernel[(T, 1)](
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        unified_kv.stride(0),
        unified_kv.stride(1),
        kv.stride(0),
        kv.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        H,
        float(softmax_scale),
        BLOCK_H=16,
        BLOCK_D=512,
        BLOCK_K=32,
        PREFIX_BLOCK_K=32,
        PF_KV=pf_kv,
        num_warps=warps,
        num_stages=stages,
        waves_per_eu=waves,
    )
    return out


@triton.jit
def _csa_cols_pf_kernel(
    q_ptr,
    unified_kv_ptr,
    kv_indices_prefix_ptr,
    kv_indptr_prefix_ptr,
    kv_ptr,
    kv_indices_extend_ptr,
    kv_indptr_extend_ptr,
    attn_sink_ptr,
    out_ptr,
    q_stride_t: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_d: tl.constexpr,
    pkv_stride_n: tl.constexpr,
    pkv_stride_d: tl.constexpr,
    ekv_stride_n: tl.constexpr,
    ekv_stride_d: tl.constexpr,
    out_stride_t: tl.constexpr,
    out_stride_h: tl.constexpr,
    out_stride_d: tl.constexpr,
    H: tl.constexpr,
    softmax_scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DC: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PREFIX_BLOCK_K: tl.constexpr,
):
    # As _csa_cols_kernel, with the next block's slot list loaded one iteration ahead.
    t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_c = tl.program_id(2)

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, BLOCK_D)
    c_offs = pid_c * BLOCK_DC + tl.arange(0, BLOCK_DC)
    h_mask = h_offs < H

    q_ptrs = (
        q_ptr
        + t * q_stride_t
        + h_offs[:, None] * q_stride_h
        + d_offs[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)

    neg_large = -3.4028234663852886e38
    qk_scale = softmax_scale * 1.4426950408889634
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_DC), dtype=tl.float32)

    p_k_offs = tl.arange(0, PREFIX_BLOCK_K)
    p_start = tl.load(kv_indptr_prefix_ptr + t)
    p_end = tl.load(kv_indptr_prefix_ptr + t + 1)
    p_len = p_end - p_start

    nvalid = p_k_offs < p_len
    nslot = tl.load(kv_indices_prefix_ptr + p_start + p_k_offs, mask=nvalid, other=0)
    for k_start in tl.range(0, p_len, PREFIX_BLOCK_K):
        valid = nvalid
        slot = nslot
        k_next = k_start + PREFIX_BLOCK_K + p_k_offs
        nvalid = k_next < p_len
        nslot = tl.load(kv_indices_prefix_ptr + p_start + k_next, mask=nvalid, other=0)
        rows = row_offset(slot, pkv_stride_n)
        kv = tl.load(
            unified_kv_ptr + rows[:, None] + d_offs[None, :] * pkv_stride_d,
            mask=valid[:, None],
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(kv)) * qk_scale
        scores = tl.where(h_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(h_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        kv_c = tl.load(
            unified_kv_ptr + rows[:, None] + c_offs[None, :] * pkv_stride_d,
            mask=valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv_c)
        m_i = m_new
        l_i = l_new

    k_offs = tl.arange(0, BLOCK_K)
    e_start = tl.load(kv_indptr_extend_ptr + t)
    e_end = tl.load(kv_indptr_extend_ptr + t + 1)
    e_len = e_end - e_start

    nvalid = k_offs < e_len
    nslot = tl.load(kv_indices_extend_ptr + e_start + k_offs, mask=nvalid, other=0)
    for e_k_start in tl.range(0, e_len, BLOCK_K):
        valid = nvalid
        slot = nslot
        k_next = e_k_start + BLOCK_K + k_offs
        nvalid = k_next < e_len
        nslot = tl.load(kv_indices_extend_ptr + e_start + k_next, mask=nvalid, other=0)
        kv = tl.load(
            kv_ptr + slot[:, None] * ekv_stride_n + d_offs[None, :] * ekv_stride_d,
            mask=valid[:, None],
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(kv)) * qk_scale
        scores = tl.where(h_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(h_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        kv_c = tl.load(
            kv_ptr + slot[:, None] * ekv_stride_n + c_offs[None, :] * ekv_stride_d,
            mask=valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv_c)
        m_i = m_new
        l_i = l_new

    sink = tl.load(attn_sink_ptr + h_offs, mask=h_mask, other=neg_large).to(tl.float32)
    sink = sink * 1.4426950408889634
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - m_final)
    l_final = l_i * alpha + tl.exp2(sink - m_final)

    denom = tl.maximum(l_final, 1.0e-30)
    out = tl.where(l_final[:, None] > 0.0, (acc * alpha[:, None]) / denom[:, None], 0.0)
    out_ptrs = (
        out_ptr
        + t * out_stride_t
        + h_offs[:, None] * out_stride_h
        + c_offs[None, :] * out_stride_d
    )
    tl.store(out_ptrs, out, mask=h_mask[:, None])


# name -> (BLOCK_H, BLOCK_DC, num_warps, num_stages, waves_per_eu)
COLS_PF = {
    "d2pf": (16, 256, 4, 1, 2),
    "d4pf": (16, 128, 4, 1, 2),
    "d2pf1": (16, 256, 4, 1, 1),
}


def csa_cols_pf(
    q,
    unified_kv,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out=None,
    variant="d2pf",
):
    T, H, D = q.shape
    assert q.dtype == unified_kv.dtype == kv.dtype == torch.bfloat16 and (H, D) == (
        16,
        512,
    )
    if out is None:
        out = torch.empty_like(q)
    block_h, block_dc, warps, stages, waves = COLS_PF[variant]
    _csa_cols_pf_kernel[(T, triton.cdiv(H, block_h), D // block_dc)](
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        unified_kv.stride(0),
        unified_kv.stride(1),
        kv.stride(0),
        kv.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        H,
        float(softmax_scale),
        BLOCK_H=block_h,
        BLOCK_D=512,
        BLOCK_DC=block_dc,
        BLOCK_K=32,
        PREFIX_BLOCK_K=32,
        num_warps=warps,
        num_stages=stages,
        waves_per_eu=waves,
    )
    return out
