# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each row's greedy pick of the DP-sharded LM head's all_to_all logits, read
where the all_to_all lands them.

Under ``ATOM_DP_LM_HEAD_MODE=all2all`` a rank receives its rows' logits source
major, ``[dp, max_rows, V / dp]``: source ``j``'s block holds vocab ids ``j *
V / dp ..``. The logits path permutes that into ``[rows, V]`` (a copy), and an
all-greedy verify then gathers its target and bonus rows out of it (two more
copies) and reduces each row to its argmax (two ``topk_select`` calls, two
launches each). When nothing else reads the logits, `row_ids` takes each row's
pick off the received buffer itself in two launches: the pick of every
``BLOCK``-wide tile of a row, then each row's over its tiles, in id order.

The picks are ``topk_select(logits, 1, tie="low")``'s: the largest value and
the lowest id among equal ones (the tile argmax of `tile_argmax`); a row
holding NaN picks its first NaN, as ``topk_select`` and ``torch.argmax`` do.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.tile_argmax import argmax_lowest_id

BLOCK = 4096
_SENTINEL = tl.constexpr(2147483647)


@triton.jit
def _a2a_tile_argmax_kernel(
    recv_ptr,  # [dp, max_rows, vshard] bf16, source major
    part_val_ptr,  # [num_tiles, rows] f32: the tile's max, NaN where it holds one
    part_idx_ptr,  # [num_tiles, rows] int32: its global id (first NaN's if any)
    rows,
    max_rows,
    vshard,
    CHUNKS: tl.constexpr,  # tiles a source's block of a row: cdiv(vshard, BLOCK)
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)  # source tile // CHUNKS, chunk tile % CHUNKS: id order
    src = tile // CHUNKS
    offs = (tile % CHUNKS) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < vshard
    base = recv_ptr + (src * max_rows + row).to(tl.int64) * vshard
    vals = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
    best, idx = argmax_lowest_id(vals, offs, mask, _SENTINEL)
    is_nan = vals != vals  # noqa: PLR0124 -- NaN test in Triton
    nan_idx = tl.min(tl.where(mask & is_nan, offs, _SENTINEL), axis=0)
    has_nan = nan_idx != _SENTINEL
    best = tl.where(has_nan, float("nan"), best)
    idx = tl.where(has_nan, nan_idx, idx)
    idx = tl.where(idx != _SENTINEL, idx + src * vshard, _SENTINEL)
    tl.store(part_val_ptr + tile * rows + row, best)
    tl.store(part_idx_ptr + tile * rows + row, idx)


@triton.jit
def _a2a_row_winner_kernel(
    part_val_ptr,
    part_idx_ptr,
    out_ptr,  # [rows] int32
    rows,
    num_tiles,
    BLOCK_TILE: tl.constexpr,
):
    """A row's pick over its tiles (id order): the first NaN's tile if any,
    else the largest value's, the lowest id among equal ones."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_TILE)
    mask = offs < num_tiles
    vals = tl.load(part_val_ptr + offs * rows + row, mask=mask, other=float("-inf"))
    idxs = tl.load(part_idx_ptr + offs * rows + row, mask=mask, other=_SENTINEL)
    nan_t = vals != vals  # noqa: PLR0124 -- NaN test in Triton
    nan_id = tl.min(tl.where(mask & nan_t, idxs, _SENTINEL), axis=0)
    _, winner = argmax_lowest_id(
        tl.where(nan_t, float("-inf"), vals), idxs, mask & ~nan_t, _SENTINEL
    )
    winner = tl.where(nan_id != _SENTINEL, nan_id, winner)
    tl.store(out_ptr + row, tl.where(winner == _SENTINEL, 0, winner))


def row_ids(recv: torch.Tensor, dp: int, max_rows: int, rows: int) -> torch.Tensor:
    """``topk_select(logits, 1, tie="low")`` ids, int32 ``[rows]``, of the
    ``[rows, V]`` logits the all_to_all receive ``recv`` (``[dp * max_rows *
    V / dp]``, source major) stands for."""
    vshard = recv.numel() // (dp * max_rows)
    assert recv.is_contiguous() and recv.numel() == dp * max_rows * vshard
    assert rows <= max_rows
    chunks = triton.cdiv(vshard, BLOCK)
    num_tiles = dp * chunks
    part_val = torch.empty(num_tiles, rows, dtype=torch.float32, device=recv.device)
    part_idx = torch.empty(num_tiles, rows, dtype=torch.int32, device=recv.device)
    out = torch.empty(rows, dtype=torch.int32, device=recv.device)
    if rows == 0:
        return out
    _a2a_tile_argmax_kernel[(rows, num_tiles)](
        recv, part_val, part_idx, rows, max_rows, vshard,
        CHUNKS=chunks, BLOCK=BLOCK, num_warps=8,
    )  # fmt: skip
    _a2a_row_winner_kernel[(rows,)](
        part_val, part_idx, out, rows, num_tiles,
        BLOCK_TILE=triton.next_power_of_2(num_tiles), num_warps=1,
    )  # fmt: skip
    return out
