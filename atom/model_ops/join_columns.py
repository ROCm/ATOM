# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Matrices of one shape side by side: ``torch.cat(blocks, dim=-1)``'s bytes in
one launch, a program a row and 4 KB tile that copies the tile of every block, of
every row or of the rows an index names."""

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

MAX_BLOCKS = 8
_TILE = 512  # int64 words of a block's row a program copies: 4 KB


@triton.jit
def _join_columns_kernel(
    out_ptr,  # [rows, BLOCKS * WORDS] int64
    p0, p1, p2, p3, p4, p5, p6, p7,  # each block [rows, WORDS] int64
    BLOCKS: tl.constexpr,
    WORDS: tl.constexpr,
    TILE: tl.constexpr,
    rows_ptr=None,  # [rows] int64: the blocks' row that row i out copies, else its own
):  # fmt: skip
    row = tl.program_id(0)
    at = tl.program_id(1) * TILE + tl.arange(0, TILE)
    keep = at < WORDS
    from_row = row.to(tl.int64)
    if rows_ptr is not None:
        from_row = tl.load(rows_ptr + row).to(tl.int64)
    src = from_row * WORDS + at
    v0 = tl.load(p0 + src, mask=keep, other=0)
    if BLOCKS > 1:
        v1 = tl.load(p1 + src, mask=keep, other=0)
    if BLOCKS > 2:
        v2 = tl.load(p2 + src, mask=keep, other=0)
    if BLOCKS > 3:
        v3 = tl.load(p3 + src, mask=keep, other=0)
    if BLOCKS > 4:
        v4 = tl.load(p4 + src, mask=keep, other=0)
    if BLOCKS > 5:
        v5 = tl.load(p5 + src, mask=keep, other=0)
    if BLOCKS > 6:
        v6 = tl.load(p6 + src, mask=keep, other=0)
    if BLOCKS > 7:
        v7 = tl.load(p7 + src, mask=keep, other=0)
    dst = out_ptr + row.to(tl.int64) * (BLOCKS * WORDS) + at
    tl.store(dst, v0, mask=keep)
    if BLOCKS > 1:
        tl.store(dst + WORDS, v1, mask=keep)
    if BLOCKS > 2:
        tl.store(dst + 2 * WORDS, v2, mask=keep)
    if BLOCKS > 3:
        tl.store(dst + 3 * WORDS, v3, mask=keep)
    if BLOCKS > 4:
        tl.store(dst + 4 * WORDS, v4, mask=keep)
    if BLOCKS > 5:
        tl.store(dst + 5 * WORDS, v5, mask=keep)
    if BLOCKS > 6:
        tl.store(dst + 6 * WORDS, v6, mask=keep)
    if BLOCKS > 7:
        tl.store(dst + 7 * WORDS, v7, mask=keep)


def join_columns_refusal(blocks: Sequence[torch.Tensor]) -> str | None:
    """Why ``join_columns`` cannot take ``blocks``, or None where it can."""
    first = blocks[0]
    if not 1 < len(blocks) <= MAX_BLOCKS:
        return f"{len(blocks)} blocks, not 2 to {MAX_BLOCKS}"
    if first.dim() != 2 or any(
        b.shape != first.shape or b.dtype != first.dtype for b in blocks
    ):
        return "blocks that are not matrices of one shape and dtype"
    if any(b.device.type != "cuda" or b.device != first.device for b in blocks):
        return "blocks that are not on one GPU"
    size = first.element_size()
    if first.shape[1] * size % 8 or any(b.storage_offset() * size % 8 for b in blocks):
        return "rows that are not whole 8-byte words"
    if not all(b.is_contiguous() for b in blocks):
        return "blocks that are not contiguous"
    return None


def join_columns(
    blocks: Sequence[torch.Tensor], index: torch.Tensor | None = None
) -> torch.Tensor:
    """The blocks ``[rows, width]`` side by side in a new ``[rows, len(blocks) *
    width]``; with ``index`` ([n] int64) the rows it names, ``[n, ...]``. The caller
    asks ``join_columns_refusal`` first."""
    rows, width = blocks[0].shape
    if index is not None:
        rows = index.shape[0]
    out = blocks[0].new_empty(rows, len(blocks) * width)
    if rows == 0 or width == 0:
        return out
    words = [b.view(torch.int64) for b in blocks]
    n = words[0].shape[1]
    ptrs = words + words[:1] * (MAX_BLOCKS - len(words))  # the unread ones: any block
    _join_columns_kernel[(rows, triton.cdiv(n, _TILE))](
        out.view(torch.int64), *ptrs,
        BLOCKS=len(blocks), WORDS=n, TILE=_TILE, rows_ptr=index, num_warps=4,
    )  # fmt: skip
    return out


def join_rows(blocks: Sequence[torch.Tensor], index: torch.Tensor) -> torch.Tensor:
    """``torch.cat([b.index_select(0, index) for b in blocks], dim=-1)``: in the one
    launch where `join_columns` takes the blocks, so each row is copied once."""
    if len(blocks) == 1:
        return blocks[0].index_select(0, index)
    if join_columns_refusal(blocks) is None:
        return join_columns(blocks, index)
    return torch.cat([b.index_select(0, index) for b in blocks], dim=-1)
