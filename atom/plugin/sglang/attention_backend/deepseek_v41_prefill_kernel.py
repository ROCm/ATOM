# SPDX-License-Identifier: MIT
# Adapted from the ROCm/aiter two-source sparse attention kernel.
import triton
import triton.language as tl


@triton.jit
def _channel_halves(q, kv):
    # Each batch item accumulates a separate 256-channel portion of the score.
    lhs = tl.permute(tl.reshape(q, (16, 2, 256)), (1, 0, 2))
    rhs = tl.permute(tl.reshape(kv, (16, 2, 256)), (1, 2, 0))
    partial = tl.dot(lhs, rhs)
    return tl.sum(partial, 0)


@triton.jit
def _two_source_prefill_tile(
    q,
    kv_ptr,
    kv_indices_ptr,
    tile_start,
    tile_len,
    num_kv,
    m_i,
    l_i,
    acc,
    KV_STRIDE: tl.constexpr,
    QK_SCALE: tl.constexpr,
    HAS_INVALID: tl.constexpr,
    FULL_TILE: tl.constexpr,
):
    """Online-softmax update over the 16 slots at ``kv_indices[tile_start:]``.

    A full tile without ``HAS_INVALID`` loads its 16 rows unmasked. Otherwise
    lanes at or past ``tile_len`` and, with ``HAS_INVALID``, slots outside
    ``[0, num_kv)`` are never loaded and get zero weight.
    """
    k_offsets = tl.arange(0, 16)
    if FULL_TILE:
        slot = tl.load(kv_indices_ptr + tile_start + k_offsets)
    else:
        slot = tl.load(
            kv_indices_ptr + tile_start + k_offsets, mask=k_offsets < tile_len, other=-1
        )
    # 64-bit before the multiply: slot * KV_STRIDE passes 2^31 in a large pool.
    kv_ptrs = (
        kv_ptr + slot.to(tl.int64)[:, None] * KV_STRIDE + tl.arange(0, 512)[None, :]
    )
    if FULL_TILE and not HAS_INVALID:
        kv = tl.load(kv_ptrs)
        scores = _channel_halves(q, kv) * QK_SCALE
    else:
        valid = k_offsets < tile_len
        if HAS_INVALID:
            valid = valid & (slot >= 0) & (slot < num_kv)
        # Invalid rows are never loaded: 0 * NaN would still be NaN in the PV dot.
        kv = tl.load(kv_ptrs, mask=valid[:, None], other=0.0)
        scores = tl.where(
            valid[None, :],
            _channel_halves(q, kv) * QK_SCALE,
            -3.4028234663852886e38,
        )
    m_new = tl.maximum(m_i, tl.max(scores, axis=1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(scores - m_new[:, None])
    if HAS_INVALID or not FULL_TILE:
        # Before the first valid slot m_new is still the finite floor, where
        # masked lanes would otherwise get exp2(0) = 1.
        p = tl.where(valid[None, :], p, 0.0)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
    return m_new, l_i, acc


@triton.jit
def _two_source_prefill_segment(
    q,
    kv_ptr,
    kv_indices_ptr,
    kv_indptr_ptr,
    query_idx,
    num_kv,
    m_i,
    l_i,
    acc,
    KV_STRIDE: tl.constexpr,
    QK_SCALE: tl.constexpr,
    HAS_INVALID: tl.constexpr,
):
    """Fold one query's slots from one source: full 16-slot tiles, then the
    partial tail."""
    start = tl.load(kv_indptr_ptr + query_idx)
    length = tl.load(kv_indptr_ptr + query_idx + 1) - start
    full_len = (length // 16) * 16
    for offset in tl.range(0, full_len, 16):
        m_i, l_i, acc = _two_source_prefill_tile(
            q,
            kv_ptr,
            kv_indices_ptr,
            start + offset,
            16,
            num_kv,
            m_i,
            l_i,
            acc,
            KV_STRIDE,
            QK_SCALE,
            HAS_INVALID,
            True,
        )
    if length != full_len:
        m_i, l_i, acc = _two_source_prefill_tile(
            q,
            kv_ptr,
            kv_indices_ptr,
            start + full_len,
            length - full_len,
            num_kv,
            m_i,
            l_i,
            acc,
            KV_STRIDE,
            QK_SCALE,
            HAS_INVALID,
            False,
        )
    return m_i, l_i, acc


@triton.jit
def _sparse_attn_prefill_two_source_kernel(
    q_ptr,  # [num_queries, 16, 512], contiguous
    prefix_kv_ptr,  # [num_prefix_kv, 512], unit feature stride
    prefix_indices_ptr,  # [nnz_prefix] int32
    prefix_indptr_ptr,  # [num_queries + 1] int32
    extend_kv_ptr,  # [num_extend_kv, 512], unit feature stride
    extend_indices_ptr,  # [nnz_extend] int32
    extend_indptr_ptr,  # [num_queries + 1] int32
    attn_sink_ptr,  # [16]
    out_ptr,  # [num_queries, 16, 512], contiguous; may alias q_ptr
    num_prefix_kv,
    num_extend_kv,
    PREFIX_STRIDE: tl.constexpr,
    EXTEND_STRIDE: tl.constexpr,
    QK_SCALE: tl.constexpr,  # softmax scale * log2(e)
    HAS_INVALID: tl.constexpr,
):
    """Sparse prefill attention over a prefix and an extend KV source with a
    per-head sink, for 16 heads of 512 (DSv4.1-Flash at TP4).

    One program per query folds both slot lists through one online softmax in
    16-slot tiles. Each program reads its query rows before writing the same
    rows of ``out``, so ``out`` may be ``q``.
    """
    query_idx = tl.program_id(0)
    # 64-bit before the multiply: query_idx * 16 * 512 passes 2^31 at 256K queries.
    row = query_idx.to(tl.int64) * 8192
    tile = tl.arange(0, 16)[:, None] * 512 + tl.arange(0, 512)[None, :]
    q = tl.load(q_ptr + row + tile)
    m_i = tl.full((16,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, 512), tl.float32)
    m_i, l_i, acc = _two_source_prefill_segment(
        q,
        prefix_kv_ptr,
        prefix_indices_ptr,
        prefix_indptr_ptr,
        query_idx,
        num_prefix_kv,
        m_i,
        l_i,
        acc,
        PREFIX_STRIDE,
        QK_SCALE,
        HAS_INVALID,
    )
    m_i, l_i, acc = _two_source_prefill_segment(
        q,
        extend_kv_ptr,
        extend_indices_ptr,
        extend_indptr_ptr,
        query_idx,
        num_extend_kv,
        m_i,
        l_i,
        acc,
        EXTEND_STRIDE,
        QK_SCALE,
        HAS_INVALID,
    )
    sink = tl.load(attn_sink_ptr + tl.arange(0, 16)).to(tl.float32)
    sink = sink * 1.4426950408889634
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - m_final)
    l_final = l_i * alpha + tl.exp2(sink - m_final)
    out = acc * alpha[:, None] / tl.maximum(l_final[:, None], 1.0e-30)
    tl.store(out_ptr + row + tile, out)
