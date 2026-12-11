# SPDX-License-Identifier: MIT
"""Adapt V4.1 packed rows to the unchanged V4 BF16 attention interface.

Only the CSR-selected history is decoded. Scratch is bounded by sparse top-k
plus the window, per decode query or per 32-query prefill tile; its size does
not grow with the full KV history. V4 owns attention arithmetic and dispatch,
including OPUS prefill rounding. This module owns cache-format adaptation.
"""

from functools import partial

import torch
from aiter.jit.utils.chip_info import get_gfx_runtime

from atom.model_ops.v4_kernels import (
    sparse_attn_v4_paged_2src,
    sparse_attn_v4_paged_decode,
)
from atom.model_ops.v4_kernels.paged_decode import _cu_count

from .packed_rows import gather_prefix_rows

# gfx942 with 80 CUs (MI308X), 16 local heads at TP4:
# `(max tokens, splits, warps)`, measured cache-cold on DeepSeek-V4.1 decode and
# DSpark verify steps (512 top-k + 128 window keys a token, BF16 KV, contexts
# 4K and 30K). A step fills about two programs a CU, then pays a partial wave
# of long programs, so the generic policy, which stops splitting at 80
# programs, leaves a 96- to 384-token verify unsplit at 1.3-1.8x the time.
# Widths past the table keep the generic policy. Triton specializes the split
# kernel on (NUM_SPLITS, num_warps) and the combine kernel on NUM_SPLITS.
# For a fixed layout at 640 keys the table reaches 12 split and 8 combine
# variants across widths, versus 4 of each for the generic policy.
# Each specialization is compiled on its first cache miss.
#
# At 640 keys (624 scattered prefix + 16 extend), holding the splits fixed,
# four -> two warps took 131.64 -> 99.24 us at 96 rows, 232.84 -> 165.60
# at 192 and 406.04 -> 301.64 at 384. At 6 rows it took 38.16 -> 42.52 us.
# These are split + combine medians on ROCm 7.2.4 / Triton 3.8.0, with
# 25 alternating graph replays per variant and a 512 MiB flush before each.
_GFX942_80CU_SPLITS = (
    (8, 20, 4),
    (16, 10, 4),
    (20, 8, 4),
    (24, 6, 4),
    (32, 5, 4),
    (40, 4, 4),
    (53, 3, 4),
    (64, 5, 2),
    (80, 2, 4),
    (96, 3, 2),
    (120, 4, 2),
    (160, 2, 2),
    (213, 3, 2),
    (240, 4, 2),
    (1024, 2, 2),
)


def _csa_split_config(q, prefix_entries: int, extend_entries: int):
    """Select a measured split for the 512 top-k + 128 window CSR capacities."""
    tokens, heads, dim = q.shape
    if (
        not 0 < tokens <= _GFX942_80CU_SPLITS[-1][0]
        or heads != 16
        or dim != 512
        or q.dtype != torch.bfloat16
        or prefix_entries != tokens * 512
        or extend_entries != tokens * 128
        or get_gfx_runtime() != "gfx942"
        or _cu_count() != 80
    ):
        return None
    return next((s, w) for width, s, w in _GFX942_80CU_SPLITS if tokens <= width)


bf16_paged_attention = partial(
    sparse_attn_v4_paged_2src, split_config=_csa_split_config
)


def packed_prefill(
    q,
    pool,
    indices,
    indptr,
    kv,
    extend,
    extend_indptr,
    sink,
    scale,
    *,
    out=None,
    query_tile=32,
):
    if (
        not isinstance(pool, tuple) and pool.dtype != torch.uint8
    ) or indices.dtype != torch.int64:
        raise ValueError(
            "Packed prefill requires byte storage and tagged int64 addresses"
        )
    tokens, _, dim = q.shape
    if out is None:
        out = torch.empty_like(q)
    if tokens == 0:
        return out
    rows_per_query = indices.numel() // tokens
    if rows_per_query * tokens != indices.numel():
        raise ValueError("Packed CSR capacity must be declared per query")
    capacity = min(query_tile, tokens) * rows_per_query
    scratch = torch.empty((capacity, dim), device=q.device, dtype=q.dtype)
    local_indices = torch.arange(capacity, device=q.device, dtype=torch.int32)
    for begin in range(0, tokens, query_tile):
        end = min(begin + query_tile, tokens)
        gather_prefix_rows(pool, indices, indptr, scratch, begin, end)
        local_ptr = indptr[begin : end + 1] - indptr[begin]
        result = bf16_paged_attention(
            q[begin:end],
            scratch,
            local_indices,
            local_ptr,
            kv,
            extend,
            extend_indptr[begin : end + 1],
            sink,
            scale,
            out=out[begin:end],
        )
        if result.data_ptr() != out[begin:end].data_ptr():
            out[begin:end].copy_(result)
    return out


def packed_decode(q, pool, indices, indptr, sink, scale):
    if (
        not isinstance(pool, tuple) and pool.dtype != torch.uint8
    ) or indices.dtype != torch.int64:
        raise ValueError(
            "Packed decode requires byte storage and tagged int64 addresses"
        )
    # Keep the original batch size so V4 chooses the same split-K geometry.
    scratch = torch.empty(
        (indices.numel(), q.shape[-1]), device=q.device, dtype=q.dtype
    )
    local_indices = torch.arange(indices.numel(), device=q.device, dtype=torch.int32)
    gather_prefix_rows(pool, indices, indptr, scratch, 0, q.shape[0])
    return sparse_attn_v4_paged_decode(q, scratch, local_indices, indptr, sink, scale)
