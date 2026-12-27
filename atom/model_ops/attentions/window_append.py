# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Append a trailing window, in a second KV bank, to each query row's top-k.

The two banks are two layers' KV rows laid end to end, so one slot list
addresses both: a slot of the second bank is its slot in a bank plus
`bank_rows`."""

import torch
import triton
import triton.language as tl


@triton.jit
def _append_window_slots_kernel(
    selection_ptr,  # int32, packed at selection_indptr
    selection_indptr,  # int32 [rows + 1]
    positions_ptr,  # integer [rows], a row's position in its request
    request_ptr,  # optional int32 [rows], a row's request (-1: padding)
    block_table_ptr,  # int32 [requests, blocks]
    out_ptr,  # int32, packed at out_indptr
    out_indptr,  # int32 [rows + 1]
    num_requests,
    num_blocks,
    block_stride: tl.int64,
    bank_rows,
    BLOCK_SIZE: tl.constexpr,
    SELECTION_TILES: tl.constexpr,
    TILE: tl.constexpr,
    WINDOW: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)

    # Row offsets fit int32 (the indptr's own type); addresses are int64.
    src = tl.load(selection_indptr + row)
    selected = tl.load(selection_indptr + row + 1) - src
    dst = tl.load(out_indptr + row)
    total = tl.load(out_indptr + row + 1) - dst

    if tile < SELECTION_TILES:
        cols = tile * TILE + tl.arange(0, TILE)
        keep = cols < selected
        slots = tl.load(selection_ptr + src + cols, mask=keep, other=0)
        tl.store(out_ptr + dst + cols, slots, mask=keep)
    else:
        request = row
        if request_ptr is not None:
            request = tl.load(request_ptr + row)
        window_cols = tl.arange(0, WINDOW)
        in_window = total - selected
        in_row = window_cols < in_window
        # Ends at the row's own token.
        position = tl.load(positions_ptr + row).to(tl.int32)
        token = position - in_window + 1 + window_cols
        block = token // BLOCK_SIZE
        paged = in_row & (token >= 0) & (block < num_blocks)
        paged = paged & (request >= 0) & (request < num_requests)
        page = tl.load(
            block_table_ptr + request * block_stride + block, mask=paged, other=-1
        )
        # A graph capture's rows page nothing: slot 0 keeps them in bounds.
        slot = tl.where(page >= 0, page * BLOCK_SIZE + token % BLOCK_SIZE, 0)
        tl.store(out_ptr + dst + selected + window_cols, slot + bank_rows, mask=in_row)


def append_window_slots(
    selection: torch.Tensor,
    selection_indptr: torch.Tensor,
    positions: torch.Tensor,
    request_of_row: torch.Tensor | None,
    block_tables: torch.Tensor,
    out: torch.Tensor,
    out_indptr: torch.Tensor,
    *,
    rows: int,
    topk: int,
    window: int,
    block_size: int,
    bank_rows: int,
) -> None:
    """Write, for each of `rows` query rows, its packed `selection` and then
    the slots of the tokens ending at its position, `bank_rows` further on, to
    `out` at `out_indptr`. How many window tokens a row gets is what
    `out_indptr` leaves past its selection. `request_of_row` None: a row is
    its request's one query.

    `out` is other storage than `selection`: the next selection overwrites the
    latter."""
    if rows == 0:
        return
    if (
        selection_indptr.shape[0] <= rows
        or out_indptr.shape[0] <= rows
        or positions.shape[0] < rows
        or (request_of_row is not None and request_of_row.shape[0] < rows)
    ):
        raise ValueError(f"window append: metadata covers fewer than {rows} rows")
    if out.numel() < rows * (topk + window):
        raise ValueError(
            f"window append: {out.numel()} output slots for {rows} rows of up to "
            f"{topk + window}"
        )
    if 2 * bank_rows > 2**31 - 1:
        raise ValueError(f"window append: {bank_rows} KV rows a bank overflow int32")
    assert block_tables.stride(1) == 1
    tile = min(1024, triton.next_power_of_2(topk))
    selection_tiles = triton.cdiv(topk, tile)
    _append_window_slots_kernel[(rows, selection_tiles + 1)](
        selection,
        selection_indptr,
        positions,
        request_of_row,
        block_tables,
        out,
        out_indptr,
        block_tables.shape[0],
        block_tables.shape[1],
        block_tables.stride(0),
        bank_rows,
        BLOCK_SIZE=block_size,
        SELECTION_TILES=selection_tiles,
        TILE=tile,
        WINDOW=triton.next_power_of_2(window),
    )
