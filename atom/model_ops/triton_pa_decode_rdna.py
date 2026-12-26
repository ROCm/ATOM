# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Wave32-friendly Triton 5D-SHUFFLE Split-KV paged attention decode for gfx1201.

Why this kernel lives in ATOM (for now):
  - Native ATOM MHA decode and vLLM plugin BF16 decode (#4040) already route
    non-Gluon GPUs to ``aiter.ops.triton.unified_attention`` (see also
    ROCm/aiter#9015 and ROCm/aiter#9016 for gfx1201 tuning).
  - However, ``aiter`` ``unified_attention`` currently supports only per-tensor
    scalar KV descale factors and rejects per-token FP8 KV scales
    (``[num_blocks, num_kv_heads, block_size]``), which ATOM's KV cache uses.
  - This kernel provides direct ``run_pa_decode()`` support on validated
    ``gfx1201`` silicon including per-token FP8 KV scales, MTP, sinks, and
    sliding window, and can be retired once ``aiter`` ``unified_attention``
    supports per-token FP8 KV scales natively.

Reads ATOM's 5D SHUFFLE KV cache directly without layout conversion or host sync:
  - k_cache: [num_blocks, num_kv_heads, head_dim // X, block_size, X]
  - v_cache: [num_blocks, num_kv_heads, block_size // X, head_dim, X]
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pa_decode_shuffle_stage1_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    context_lens_ptr,
    block_tables_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    k_scale_ptr,
    v_scale_ptr,
    sinks_ptr,
    q_stride_b,
    q_stride_h,
    q_stride_d,
    kc_s0,
    kc_s1,
    kc_s2,
    kc_s3,
    kc_s4,
    vc_s0,
    vc_s1,
    vc_s2,
    vc_s3,
    vc_s4,
    bt_stride_b,
    bt_stride_blk,
    po_stride_b,
    po_stride_h,
    po_stride_s,
    po_stride_d,
    lse_stride_b,
    lse_stride_h,
    lse_stride_s,
    ks_s0,
    ks_s1,
    ks_s2,
    vs_s0,
    vs_s1,
    vs_s2,
    softmax_scale,
    num_splits,
    max_seqlen_q: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    GQA_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    X_SIZE: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    HAS_KV_SCALE: tl.constexpr,
    PER_TOKEN_SCALE: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    DIRECT_OUTPUT: tl.constexpr,
):
    pid_seq_q = tl.program_id(0)  # [0 .. num_seqs * max_seqlen_q)
    pid_kvh = tl.program_id(1)  # [0 .. num_kv_heads)
    pid_split = tl.program_id(2)  # [0 .. num_splits)

    seq_idx = pid_seq_q // max_seqlen_q
    q_pos = pid_seq_q % max_seqlen_q

    ctx_len = tl.load(context_lens_ptr + seq_idx)
    # Causal bound for multi-token decode (MTP): last q_pos attends to full ctx_len
    eff_ctx_len = ctx_len - (max_seqlen_q - 1 - q_pos)
    eff_ctx_len = tl.maximum(eff_ctx_len, 0)

    start_tok = 0
    if SLIDING_WINDOW > 0:
        start_tok = tl.maximum(0, eff_ctx_len - SLIDING_WINDOW)

    start_blk_all = start_tok // BLOCK_SIZE
    end_blk_all = (eff_ctx_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_blks = tl.maximum(end_blk_all - start_blk_all, 0)

    blks_per_split = (total_blks + num_splits - 1) // num_splits
    split_blk_start = start_blk_all + pid_split * blks_per_split
    split_blk_end = tl.minimum(split_blk_start + blks_per_split, end_blk_all)

    g_offs = tl.arange(0, GQA_PAD)
    g_mask = g_offs < GQA_GROUP
    d_offs = tl.arange(0, HEAD_DIM)
    t_offs = tl.arange(0, BLOCK_SIZE)

    q_head_base = pid_kvh * GQA_GROUP
    q_ptrs = (
        q_ptr
        + pid_seq_q * q_stride_b
        + (q_head_base + g_offs[:, None]) * q_stride_h
        + d_offs[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0)

    m_i = tl.full([GQA_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([GQA_PAD], dtype=tl.float32)
    acc = tl.zeros([GQA_PAD, HEAD_DIM], dtype=tl.float32)

    d_hi = d_offs // X_SIZE
    d_lo = d_offs % X_SIZE
    t_hi = t_offs // X_SIZE
    t_lo = t_offs % X_SIZE

    k_inner_offs = (
        d_hi[None, :] * kc_s2 + t_offs[:, None] * kc_s3 + d_lo[None, :] * kc_s4
    )
    v_inner_offs = (
        t_hi[:, None] * vc_s2 + d_offs[None, :] * vc_s3 + t_lo[:, None] * vc_s4
    )

    # Preload per-tensor scales if needed
    ks_scalar = 1.0
    vs_scalar = 1.0
    if HAS_KV_SCALE and not PER_TOKEN_SCALE:
        ks_scalar = tl.load(k_scale_ptr).to(tl.float32)
        vs_scalar = tl.load(v_scale_ptr).to(tl.float32)

    for blk_idx in range(split_blk_start, split_blk_end):
        phys_blk = tl.load(
            block_tables_ptr + seq_idx * bt_stride_b + blk_idx * bt_stride_blk
        ).to(tl.int64)

        k_base = k_cache_ptr + phys_blk * kc_s0 + pid_kvh * kc_s1
        k_tile = tl.load(k_base + k_inner_offs)  # [BLOCK_SIZE, HEAD_DIM]

        if HAS_KV_SCALE:
            if PER_TOKEN_SCALE:
                ks = tl.load(
                    k_scale_ptr + phys_blk * ks_s0 + pid_kvh * ks_s1 + t_offs * ks_s2
                ).to(tl.float32)
                k_f = (k_tile.to(tl.float32) * ks[:, None]).to(q.dtype)
            else:
                k_f = (k_tile.to(tl.float32) * ks_scalar).to(q.dtype)
        else:
            k_f = k_tile.to(q.dtype)

        # QK^T: [GQA_PAD, HEAD_DIM] @ [HEAD_DIM, BLOCK_SIZE] -> [GQA_PAD, BLOCK_SIZE]
        # Scale in FP32 after tl.dot to avoid BF16/FP16 pre-dot rounding or underflow.
        qk = tl.dot(q, tl.trans(k_f), out_dtype=tl.float32) * softmax_scale

        tok_pos = blk_idx * BLOCK_SIZE + t_offs
        valid = (tok_pos < eff_ctx_len) & (tok_pos >= start_tok)
        qk = tl.where(valid[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        # Guard -inf - (-inf) -> NaN when all tokens in block are masked
        alpha = tl.where(m_new > float("-inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(valid[None, :], tl.exp(qk - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        # Load V AFTER QK^T & softmax so k_tile VGPRs are freed before v_tile loads.
        # Measured on gfx1201 (D=256, BF16): VGPR 240 -> 160, Scratch=0B.
        v_base = v_cache_ptr + phys_blk * vc_s0 + pid_kvh * vc_s1
        v_tile = tl.load(v_base + v_inner_offs)  # [BLOCK_SIZE, HEAD_DIM]
        if HAS_KV_SCALE:
            if PER_TOKEN_SCALE:
                vs = tl.load(
                    v_scale_ptr + phys_blk * vs_s0 + pid_kvh * vs_s1 + t_offs * vs_s2
                ).to(tl.float32)
                v_f = (v_tile.to(tl.float32) * vs[:, None]).to(q.dtype)
            else:
                v_f = (v_tile.to(tl.float32) * vs_scalar).to(q.dtype)
        else:
            v_f = v_tile.to(q.dtype)

        acc = tl.dot(p.to(q.dtype), v_f, acc, out_dtype=tl.float32)
        m_i = m_new

    # Fold attention sink into split 0 only
    if HAS_SINKS and pid_split == 0:
        sink_val = tl.load(
            sinks_ptr + q_head_base + g_offs, mask=g_mask, other=float("-inf")
        ).to(tl.float32)
        m_new = tl.maximum(m_i, sink_val)
        alpha = tl.where(m_new > float("-inf"), tl.exp(m_i - m_new), 0.0)
        sink_exp = tl.where(m_new > float("-inf"), tl.exp(sink_val - m_new), 0.0)
        l_i = l_i * alpha + sink_exp
        acc = acc * alpha[:, None]
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_val = acc * inv_l[:, None]

    if DIRECT_OUTPUT:
        o_ptrs = (
            partial_out_ptr
            + pid_seq_q * po_stride_b
            + (q_head_base + g_offs[:, None]) * po_stride_h
            + d_offs[None, :] * po_stride_d
        )
        tl.store(
            o_ptrs, out_val.to(partial_out_ptr.dtype.element_ty), mask=g_mask[:, None]
        )
    else:
        lse_val = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))
        po_ptrs = (
            partial_out_ptr
            + pid_seq_q * po_stride_b
            + (q_head_base + g_offs[:, None]) * po_stride_h
            + pid_split * po_stride_s
            + d_offs[None, :] * po_stride_d
        )
        tl.store(po_ptrs, out_val, mask=g_mask[:, None])

        lse_ptrs = (
            partial_lse_ptr
            + pid_seq_q * lse_stride_b
            + (q_head_base + g_offs) * lse_stride_h
            + pid_split * lse_stride_s
        )
        tl.store(lse_ptrs, lse_val, mask=g_mask)


@triton.jit
def _pa_decode_shuffle_reduce_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    out_ptr,
    po_stride_b,
    po_stride_h,
    po_stride_s,
    po_stride_d,
    lse_stride_b,
    lse_stride_h,
    lse_stride_s,
    o_stride_b,
    o_stride_h,
    o_stride_d,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_seq_q = tl.program_id(0)
    pid_h = tl.program_id(1)

    s_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, HEAD_DIM)

    lse_ptrs = (
        partial_lse_ptr
        + pid_seq_q * lse_stride_b
        + pid_h * lse_stride_h
        + s_offs * lse_stride_s
    )
    lses = tl.load(lse_ptrs)  # [NUM_SPLITS]
    m_max = tl.max(lses, axis=0)
    # Guard all -inf splits (e.g. ctx_len == 0 padded sequences) so lses - m_max
    # never produces -inf - (-inf) = NaN before tl.where selection.
    safe_m_max = tl.where(m_max > float("-inf"), m_max, 0.0)
    w = tl.where(lses > float("-inf"), tl.exp(lses - safe_m_max), 0.0)
    w_sum = tl.sum(w, axis=0)
    w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)

    po_ptrs = (
        partial_out_ptr
        + pid_seq_q * po_stride_b
        + pid_h * po_stride_h
        + s_offs[:, None] * po_stride_s
        + d_offs[None, :] * po_stride_d
    )
    po = tl.load(po_ptrs)  # [NUM_SPLITS, HEAD_DIM]
    out = tl.sum(po * w_norm[:, None], axis=0)

    o_ptrs = out_ptr + pid_seq_q * o_stride_b + pid_h * o_stride_h + d_offs * o_stride_d
    tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty))


def _choose_num_splits(num_rows: int, num_kv_heads: int) -> int:
    """HIP-Graph-safe power-of-2 split count targeting >= 128 CTAs on 64-CU gfx1201."""
    base_ctas = max(1, num_rows * num_kv_heads)
    if base_ctas >= 128:
        return 1
    needed = (128 + base_ctas - 1) // base_ctas
    for s in (1, 2, 4, 8, 16):
        if s >= needed:
            return s
    return 16


def pa_decode_triton_shuffle(
    output: torch.Tensor,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    softmax_scale: float,
    max_seqlen_q: int = 1,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    sliding_window: int = -1,
) -> torch.Tensor:
    """Wave32 Triton Split-KV paged-attention decode over ATOM's 5D SHUFFLE KV cache."""
    if q_scale is not None:
        raise NotImplementedError(
            "pa_decode_triton_shuffle does not support quantized q_scale"
        )
    if alibi_slopes is not None:
        raise NotImplementedError(
            "pa_decode_triton_shuffle does not support alibi_slopes"
        )
    if q.dim() != 3:
        raise ValueError(
            "pa_decode_triton_shuffle requires 3D q [num_rows, num_q_heads, head_dim], "
            f"got {tuple(q.shape)}"
        )
    if output.shape != q.shape:
        raise ValueError(
            f"pa_decode_triton_shuffle requires output shape {tuple(q.shape)}, "
            f"got {tuple(output.shape)}"
        )
    if k_cache.dim() != 5 or v_cache.dim() != 5:
        raise ValueError(
            "pa_decode_triton_shuffle requires 5D SHUFFLE KV caches "
            f"(got k_cache {tuple(k_cache.shape)}, v_cache {tuple(v_cache.shape)})"
        )
    num_rows, num_q_heads, head_dim = q.shape
    num_blocks, num_kv_heads, d_over_x, block_size, x_size = k_cache.shape
    if d_over_x * x_size != head_dim:
        raise ValueError(
            f"k_cache shape {tuple(k_cache.shape)} incompatible with head_dim={head_dim}"
        )
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(
            f"pa_decode_triton_shuffle requires power-of-2 head_dim, got {head_dim}"
        )
    if block_size < 16 or (block_size & (block_size - 1)) != 0:
        raise ValueError(
            "pa_decode_triton_shuffle requires power-of-2 block_size >= 16, "
            f"got {block_size}"
        )
    if block_size % x_size != 0:
        raise ValueError(
            f"pa_decode_triton_shuffle requires block_size ({block_size}) "
            f"divisible by x_size ({x_size})"
        )
    expected_v_shape = (
        num_blocks,
        num_kv_heads,
        block_size // x_size,
        head_dim,
        x_size,
    )
    if tuple(v_cache.shape) != expected_v_shape:
        raise ValueError(
            f"v_cache shape {tuple(v_cache.shape)} incompatible with expected "
            f"5D SHUFFLE layout {expected_v_shape}"
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by "
            f"num_kv_heads ({num_kv_heads})"
        )
    if max_seqlen_q < 1 or num_rows % max_seqlen_q != 0:
        raise ValueError(
            f"num_rows ({num_rows}) must be divisible by positive "
            f"max_seqlen_q ({max_seqlen_q})"
        )
    if num_rows == 0:
        return output

    gqa_group = num_q_heads // num_kv_heads
    # Pad query group to >= 16 so tl.dot maps cleanly to RDNA4 16x16x16 WMMA
    gqa_pad = max(16, triton.next_power_of_2(gqa_group))
    num_splits = _choose_num_splits(num_rows, num_kv_heads)

    if (k_scale is None) != (v_scale is None):
        raise ValueError(
            "pa_decode_triton_shuffle requires both k_scale and v_scale or neither "
            f"(got k_scale={'None' if k_scale is None else tuple(k_scale.shape)}, "
            f"v_scale={'None' if v_scale is None else tuple(v_scale.shape)})"
        )
    has_kv_scale = k_scale is not None
    per_token_scale = False
    if has_kv_scale:
        if (k_scale.numel() == 1) != (v_scale.numel() == 1):
            raise ValueError(
                "pa_decode_triton_shuffle requires matching k_scale/v_scale granularity "
                f"(got k_scale {tuple(k_scale.shape)}, v_scale {tuple(v_scale.shape)})"
            )
        per_token_scale = k_scale.numel() > 1
        if per_token_scale:
            expected_scale_3d = (num_blocks, num_kv_heads, block_size)
            expected_scale_4d = (num_blocks, num_kv_heads, block_size, 1)
            for scale_name, scale_t in (("k_scale", k_scale), ("v_scale", v_scale)):
                if tuple(scale_t.shape) not in (expected_scale_3d, expected_scale_4d):
                    raise ValueError(
                        f"pa_decode_triton_shuffle unsupported {scale_name} shape "
                        f"{tuple(scale_t.shape)}; expected scalar (numel==1), "
                        f"{expected_scale_3d}, or {expected_scale_4d}"
                    )
        ks_t = k_scale.squeeze(-1) if k_scale.dim() == 4 else k_scale
        vs_t = v_scale.squeeze(-1) if v_scale.dim() == 4 else v_scale
        ks_s0 = ks_t.stride(0) if per_token_scale else 0
        ks_s1 = ks_t.stride(1) if per_token_scale else 0
        ks_s2 = ks_t.stride(2) if per_token_scale else 0
        vs_s0 = vs_t.stride(0) if per_token_scale else 0
        vs_s1 = vs_t.stride(1) if per_token_scale else 0
        vs_s2 = vs_t.stride(2) if per_token_scale else 0
    else:
        ks_t = q
        vs_t = q
        ks_s0 = ks_s1 = ks_s2 = 0
        vs_s0 = vs_s1 = vs_s2 = 0

    has_sinks = sinks is not None
    sinks_t = sinks if has_sinks else q

    direct_output = num_splits == 1
    if direct_output:
        stage1_out = output
        stage1_lse = q
        po_s0, po_s1, po_s2, po_s3 = (
            output.stride(0),
            output.stride(1),
            0,
            output.stride(2),
        )
        lse_s0 = lse_s1 = lse_s2 = 0
    else:
        stage1_out = torch.empty(
            (num_rows, num_q_heads, num_splits, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        stage1_lse = torch.empty(
            (num_rows, num_q_heads, num_splits),
            dtype=torch.float32,
            device=q.device,
        )
        po_s0, po_s1, po_s2, po_s3 = (
            stage1_out.stride(0),
            stage1_out.stride(1),
            stage1_out.stride(2),
            stage1_out.stride(3),
        )
        lse_s0, lse_s1, lse_s2 = (
            stage1_lse.stride(0),
            stage1_lse.stride(1),
            stage1_lse.stride(2),
        )

    grid1 = (num_rows, num_kv_heads, num_splits)
    _pa_decode_shuffle_stage1_kernel[grid1](
        q,
        k_cache,
        v_cache,
        context_lens,
        block_tables,
        stage1_out,
        stage1_lse,
        ks_t,
        vs_t,
        sinks_t,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        k_cache.stride(4),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        v_cache.stride(4),
        block_tables.stride(0),
        block_tables.stride(1),
        po_s0,
        po_s1,
        po_s2,
        po_s3,
        lse_s0,
        lse_s1,
        lse_s2,
        ks_s0,
        ks_s1,
        ks_s2,
        vs_s0,
        vs_s1,
        vs_s2,
        float(softmax_scale),
        num_splits,
        max_seqlen_q=max_seqlen_q,
        GQA_GROUP=gqa_group,
        GQA_PAD=gqa_pad,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        X_SIZE=x_size,
        SLIDING_WINDOW=sliding_window if sliding_window is not None else -1,
        HAS_KV_SCALE=has_kv_scale,
        PER_TOKEN_SCALE=per_token_scale,
        HAS_SINKS=has_sinks,
        DIRECT_OUTPUT=direct_output,
        # Measured on AMD Radeon AI PRO R9700 (gfx1201, wave32, D=256, BS=16,
        # B=16 ctx=1024) after V-after-QK reordering:
        # - BF16 (no KV scale): nw=8, ns=1 drops VGPR 240 -> 160 (0B scratch)
        #   and cuts GPU kernel median 119.68 -> 90.76 us (1.32x).
        # - FP8 KV (has_kv_scale): keep nw=4, ns=2 because Triton 3.8.0 on
        #   gfx1201 miscompiles the FP8 per-token dequant loop at ns=1 (NaNs).
        num_warps=4 if has_kv_scale else 8,
        num_stages=2 if has_kv_scale else 1,
    )

    if not direct_output:
        grid2 = (num_rows, num_q_heads)
        _pa_decode_shuffle_reduce_kernel[grid2](
            stage1_out,
            stage1_lse,
            output,
            stage1_out.stride(0),
            stage1_out.stride(1),
            stage1_out.stride(2),
            stage1_out.stride(3),
            stage1_lse.stride(0),
            stage1_lse.stride(1),
            stage1_lse.stride(2),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            NUM_SPLITS=num_splits,
            HEAD_DIM=head_dim,
            # Reduce pass is a lightweight [NUM_SPLITS, HEAD_DIM] reduction;
            # 4 wave32 warps (128 threads) with single-stage load suffices.
            num_warps=4,
            num_stages=1,
        )
    return output
