# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fill SGLang page-table metadata without temporary gather tensors."""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _warn_gpu_fallback():
    logger.warning(
        "QSA page-table metadata uses the torch fallback for unsupported GPU "
        "inputs or output layout. The fused path requires an int32 "
        "row-contiguous output; fallback may reduce performance."
    )


# Eager table widths change with sequence length. Keep shapes and strides
# dynamic so those changes do not compile new kernels during serving.
@triton.jit(
    do_not_specialize=[
        "OUT_ROW",
        "OUT_COL",
        "POOL_ROW",
        "POOL_COL",
        "INDEX_STRIDE",
        "SEQ_STRIDE",
        "POOL_ROWS",
        "OUT_PAGES",
        "COPY_PAGES",
        "LIVE",
    ]
)
def _fill_qsa_block_tables_kernel(
    Out,
    ReqToToken,
    ReqIndices,
    SeqLens,
    OUT_ROW,
    OUT_COL,
    POOL_ROW,
    POOL_COL,
    INDEX_STRIDE,
    SEQ_STRIDE,
    POOL_ROWS,
    OUT_PAGES,
    COPY_PAGES,
    LIVE,
    PAGE_SIZE: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    page = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    request = tl.load(ReqIndices + row * INDEX_STRIDE, row < LIVE, other=0)
    # PyTorch advanced indexing accepts negative request indices.
    request = tl.where(request < 0, request + POOL_ROWS, request).to(tl.int64)
    valid = (row < LIVE) & (page < COPY_PAGES)
    if HAS_SEQ:
        seq = tl.load(SeqLens + row * SEQ_STRIDE, row < LIVE, other=0).to(tl.int64)
        # Signed division truncates toward zero; clamp non-positive lengths first.
        count = (tl.maximum(seq, 0) + PAGE_SIZE - 1) // PAGE_SIZE
        valid &= page < count
    raw = tl.load(
        ReqToToken + request * POOL_ROW + page * PAGE_SIZE * POOL_COL,
        valid,
        other=0,
    ).to(tl.int32)
    # The original casts to out.dtype before dividing. Negative/zero physical
    # pages are sentinels, including dummy page 0. Division of a non-positive
    # token index need not materialize its floor because it is masked out.
    physical_page = tl.maximum(raw, 0) // PAGE_SIZE
    value = tl.where(valid & (physical_page > 0), physical_page, -1)
    tl.store(Out + row * OUT_ROW + page * OUT_COL, value, page < OUT_PAGES)


def try_fill_qsa_block_tables(
    out,
    *,
    req_to_token,
    req_pool_indices,
    table_tokens,
    block_size,
    live_bs,
    seq_lens=None,
) -> bool:
    """Return false for unsupported layouts; callers retain the torch path.

    Inputs and output are distinct tensors. Live request indices must be valid
    for req_to_token, as required by the existing advanced-indexing operation.
    Only out[:len(req_pool_indices)] is updated; its storage stays fixed.
    The bridge allocates int32 row-contiguous tables for the fused route.
    Its torch path also supports int64 or column-strided GPU outputs; those
    compatibility cases must not become layout assertion failures.
    """
    integer = (torch.int32, torch.int64)
    if (
        out.ndim != 2
        or req_to_token.ndim != 2
        or req_pool_indices.ndim != 1
        or not out.is_cuda
        or out.dtype != torch.int32
        or req_to_token.dtype not in integer
        or req_pool_indices.dtype not in integer
        or req_to_token.device != out.device
        or req_pool_indices.device != out.device
        or out.stride(1) != 1
        or out.stride(0) < out.shape[1]
        or block_size <= 0
    ):
        if out.is_cuda:
            _warn_gpu_fallback()
        return False
    bs = int(req_pool_indices.shape[0])
    live = max(min(int(live_bs), bs), 0)
    if bs > out.shape[0]:
        _warn_gpu_fallback()
        return False
    if seq_lens is not None and (
        seq_lens.ndim != 1
        or seq_lens.numel() < live
        or seq_lens.dtype not in integer
        or seq_lens.device != out.device
    ):
        _warn_gpu_fallback()
        return False
    if bs == 0 or out.shape[1] == 0:
        return True
    max_pages = max(1, (int(table_tokens) + block_size - 1) // block_size)
    source_pages = (req_to_token.shape[1] + block_size - 1) // block_size
    copy_pages = min(max_pages, int(out.shape[1]), source_pages)
    _fill_qsa_block_tables_kernel[((out.shape[1] + 255) // 256, bs)](
        out,
        req_to_token,
        req_pool_indices,
        seq_lens if seq_lens is not None else req_pool_indices,
        out.stride(0),
        out.stride(1),
        req_to_token.stride(0),
        req_to_token.stride(1),
        req_pool_indices.stride(0),
        seq_lens.stride(0) if seq_lens is not None else 0,
        req_to_token.shape[0],
        out.shape[1],
        copy_pages,
        live,
        block_size,
        seq_lens is not None,
        256,
        num_warps=4,
    )
    return True
