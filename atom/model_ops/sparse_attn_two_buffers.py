# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`sparse_attn` over two key buffers read where they lie (no concatenated copy).

The BF16 V4.1 draft attends to its window and its own block. Without the
two-source lists (`draft_src_indices`) it joins the two with `torch.cat` and
runs `sparse_attn`; this kernel reads both where they lie instead. The kernel
follows ROCm/ATOM#3645's `sparse_attn_two_buffers`.
"""

import functools

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_attn_tile(q, kv, valid, h_mask, m_i, l_i, acc, softmax_scale):
    """One key tile of `_sparse_attn_triton_kernel`'s online softmax, in its
    operations and their order."""
    neg_large = -3.4028234663852886e38
    scores = tl.dot(q, tl.trans(kv)) * softmax_scale
    scores = tl.where(h_mask[:, None] & valid[None, :], scores, neg_large)

    m_block = tl.max(scores, axis=1)
    m_new = tl.maximum(m_i, m_block)
    alpha = tl.exp(m_i - m_new)
    p = tl.exp(scores - m_new[:, None])
    p = tl.where(h_mask[:, None] & valid[None, :], p, 0.0)
    l_new = l_i * alpha + tl.sum(p, axis=1)

    acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
    return m_new, l_new, acc


@triton.jit
def _sparse_attn_2buf_triton_kernel(
    q_ptr,
    kv_ptr,
    kv2_ptr,
    attn_sink_ptr,
    topk_idxs_ptr,
    out_ptr,
    q_stride_b: tl.constexpr,
    q_stride_m: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_d: tl.constexpr,
    kv_stride_b: tl.constexpr,
    kv_stride_n: tl.constexpr,
    kv_stride_d: tl.constexpr,
    kv2_stride_b: tl.constexpr,
    kv2_stride_n: tl.constexpr,
    kv2_stride_d: tl.constexpr,
    topk_stride_b: tl.constexpr,
    topk_stride_m: tl.constexpr,
    topk_stride_k: tl.constexpr,
    out_stride_b: tl.constexpr,
    out_stride_m: tl.constexpr,
    out_stride_h: tl.constexpr,
    out_stride_d: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    N1: tl.constexpr,
    K_FIRST: tl.constexpr,
    softmax_scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SLOT_INDICES: tl.constexpr = False,
):
    """`_sparse_attn_triton_kernel` over `cat((kv, kv2), 1)` without the copy:
    index `i < N1` is row `i` of `kv`, index `i >= N1` row `i - N1` of `kv2`.

    The first `K_FIRST` list positions (whole key tiles) hold only indices of
    `kv` or -1 -- the caller's contract -- so those tiles load one buffer; the
    tiles after them load both and select by the index. Tiles, arithmetic and
    order are that kernel's, so the output is its output bit for bit."""
    pid_bm = tl.program_id(0)
    pid_h = tl.program_id(1)
    m = pid_bm % M
    b = pid_bm // M

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, BLOCK_D)
    h_mask = h_offs < H
    d_mask = d_offs < D

    q_base = b * q_stride_b + m * q_stride_m
    q = tl.load(
        q_ptr + q_base + h_offs[:, None] * q_stride_h + d_offs[None, :] * q_stride_d,
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    neg_large = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    k_offs = tl.arange(0, BLOCK_K)
    idx_base = topk_idxs_ptr + b * topk_stride_b + m * topk_stride_m
    for k_start in tl.range(0, K_FIRST, BLOCK_K):
        k_pos = k_start + k_offs
        in_range = k_pos < K
        idx = tl.load(idx_base + k_pos * topk_stride_k, mask=in_range, other=-1)
        valid = in_range & (idx >= 0)
        if SLOT_INDICES:
            idx = k_pos
        kv = tl.load(
            kv_ptr
            + b * kv_stride_b
            + idx[:, None] * kv_stride_n
            + d_offs[None, :] * kv_stride_d,
            mask=valid[:, None] & d_mask[None, :],
            other=0.0,
        )
        m_i, l_i, acc = _sparse_attn_tile(
            q, kv, valid, h_mask, m_i, l_i, acc, softmax_scale
        )
    for k_start in tl.range(K_FIRST, K, BLOCK_K):
        k_pos = k_start + k_offs
        in_range = k_pos < K
        idx = tl.load(idx_base + k_pos * topk_stride_k, mask=in_range, other=-1)
        valid = in_range & (idx >= 0)
        if SLOT_INDICES:
            idx = k_pos
        first = idx < N1
        kv_first = tl.load(
            kv_ptr
            + b * kv_stride_b
            + idx[:, None] * kv_stride_n
            + d_offs[None, :] * kv_stride_d,
            mask=(valid & first)[:, None] & d_mask[None, :],
            other=0.0,
        )
        kv_second = tl.load(
            kv2_ptr
            + b * kv2_stride_b
            + (idx - N1)[:, None] * kv2_stride_n
            + d_offs[None, :] * kv2_stride_d,
            mask=(valid & (idx >= N1))[:, None] & d_mask[None, :],
            other=0.0,
        )
        kv = tl.where(first[:, None], kv_first, kv_second)
        m_i, l_i, acc = _sparse_attn_tile(
            q, kv, valid, h_mask, m_i, l_i, acc, softmax_scale
        )

    sink = tl.load(attn_sink_ptr + h_offs, mask=h_mask, other=neg_large).to(tl.float32)
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp(m_i - m_final)
    l_final = l_i * alpha + tl.exp(sink - m_final)

    denom = tl.maximum(l_final, 1.0e-30)
    out = tl.where(l_final[:, None] > 0.0, (acc * alpha[:, None]) / denom[:, None], 0.0)
    out_base = b * out_stride_b + m * out_stride_m
    tl.store(
        out_ptr
        + out_base
        + h_offs[:, None] * out_stride_h
        + d_offs[None, :] * out_stride_d,
        out,
        mask=h_mask[:, None] & d_mask[None, :],
    )


# Launch geometry. Below `_WIDE_ROWS` query rows (B * M) a program takes 16
# heads with 4 waves (`_sparse_attn_triton` launches 8; the wave count changes no
# bit of the output). MI355X, 64 heads, 133 + 5 keys, in a CUDA graph: 8 waves
# take 15.8 / 16.0 / 16.3 / 29.0 us at 25 / 40 / 50 / 65 rows, 4 waves
# 13.9 / 14.0 / 14.4 / 18.1 us. From `_WIDE_ROWS` rows on, a program takes 64
# heads (one program a row for the 64-head draft): fewer programs re-read each
# key tile, which is the faster launch there. The wider head tile changes the
# accumulation order of the score and value products, not what is summed.
_NARROW = (16, 4)  # (heads a program, waves)
_WIDE = (64, 4)
_WIDE_ROWS = 100


@functools.lru_cache
def _cu_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.lru_cache
def _gfx942_80cu(device):
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "").split(":", 1)[0]
    return arch == "gfx942" and props.multi_processor_count == 80


@functools.lru_cache
def _max_shared_mem(device_index):
    """The device's shared memory (LDS) a program may use, in bytes."""
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return props["max_shared_mem"]


def _tile_shared_bytes(block_h, block_d, block_k, elem_size):
    """Budget for a query tile, both key tiles and the probability tile.

    Triton 3.8 can stage the two key buffers separately on gfx950 when the
    pointers lack 16-byte alignment. For BF16 D=512, K=16 the measured wide
    variants use up to 100352 bytes. Check compiled.metadata.shared again
    when extending the draft to another head dimension or element type.
    """
    return (block_h * block_d + 2 * block_k * block_d + block_h * block_k) * elem_size


def _head_tile(rows, block_d, block_k, elem_size, max_shared):
    """(heads a program, waves): the 64-head tile from `_WIDE_ROWS` rows on
    where it fits the device's shared memory, else the 16-head tile.

    The 64-head BF16 tile at D 512 budgets 98 KiB: it fits MI355X (160 KiB) but not
    MI308X (64 KiB), where it fails to launch. There the wide rows keep the
    16-head tile, the concatenating `sparse_attn`'s output bit for bit."""
    if rows >= _WIDE_ROWS and (
        _tile_shared_bytes(_WIDE[0], block_d, block_k, elem_size) <= max_shared
    ):
        return _WIDE
    return _NARROW


def sparse_attn_two_buffers(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv2: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    *,
    first_only: int = 0,
    slot_indices: bool = False,
) -> torch.Tensor:
    """`sparse_attn(q, cat((kv, kv2), 1), ...)` without the concatenated copy.

    q `[B, M, H, D]`, kv `[B, N1, D]`, kv2 `[B, N2, D]`, topk_idxs `[B, M, K]`
    indexing the `N1 + N2` rows of the virtual concatenation, -1 skipped.
    With `slot_indices=True`, each nonnegative index equals its list position.
    `first_only`: how many leading list positions the caller guarantees to
    hold only rows of `kv` (or -1); 0 makes no assumption. Below
    `_WIDE_ROWS` query rows the result is `_sparse_attn_triton`'s on the
    concatenation, bit for bit; from there on the 64-head tile (where it fits
    the device's shared memory, `_head_tile`) sums the same terms in another
    order.
    """
    B, M, H, D = q.shape
    K = topk_idxs.shape[-1]
    assert kv.shape[0] == B and kv2.shape[0] == B, "batch mismatch"
    assert kv.shape[-1] == D and kv2.shape[-1] == D, "head_dim mismatch"
    assert kv.dtype == kv2.dtype == q.dtype, "the two sources share the query dtype"
    assert 0 <= first_only <= K
    out = torch.empty_like(q)
    topk_idxs = topk_idxs.to(torch.int32)
    block_d = triton.next_power_of_2(D)
    block_k = 16 if D >= 256 else 32
    k_first = (first_only // block_k) * block_k
    block_h, num_warps = _head_tile(
        B * M, block_d, block_k, q.element_size(), _max_shared_mem(q.device.index)
    )
    # The one-buffer tiles pay for their second loop while every program
    # has a CU to itself. Beyond that, a single selection loop is faster.
    if block_h != _WIDE[0] and B * M * triton.cdiv(H, block_h) > _cu_count(q.device):
        k_first = 0
    # DeepSeek-V4.1-Flash draft, TP4: the 133-slot ring spans window 128 + draft width 5.
    use_slots = (
        slot_indices
        and B * M >= _WIDE_ROWS
        and (M, H, D, K) == (5, 16, 512, 138)
        and (kv.shape[1], kv2.shape[1]) == (133, 5)
        and q.dtype == torch.bfloat16
        and _gfx942_80cu(q.device)
    )
    _sparse_attn_2buf_triton_kernel[(B * M, triton.cdiv(H, block_h))](
        q,
        kv,
        kv2,
        attn_sink,
        topk_idxs,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        kv.stride(0),
        kv.stride(1),
        kv.stride(2),
        kv2.stride(0),
        kv2.stride(1),
        kv2.stride(2),
        topk_idxs.stride(0),
        topk_idxs.stride(1),
        topk_idxs.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        M,
        H,
        D,
        K,
        kv.shape[1],
        k_first,
        float(softmax_scale),
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        BLOCK_K=block_k,
        SLOT_INDICES=use_slots,
        num_warps=num_warps,
    )
    return out
