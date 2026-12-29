# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the one-wave-a-row block selector (``kernels/block_topk.py``), ATOM_MINIMAX_M3_FLY_BLOCK_TOPK: the
top 16 blocks of each row of a prefill's scores and, in the same launch, the sparse attention's block table, for
`index_topk._launch_select`.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch

from atom.model_ops import ext_kernels

#: The longest context, in blocks, the scorer + this selector take from aiter's fused scorer + top-16, whose scores
#: never reach memory: 1M tokens, the model's longest, 4 GiB of scores for 32768 queries x 4 heads. The fused op stays
#: 1 to 6 % ahead where contexts past 512K tokens fill a step of 32768 queries (near 1M: of 16384) by themselves.
MAX_BLOCKS = 8192
#: The fewest rows (queries x index heads) of a prefill that runs here: below, the rows do not fill the GPU.
MIN_ROWS = 8192
_MAX_COLUMNS = 1 << 16

_RUNS: dict = {}


class BlockTable(NamedTuple):
    """What the launch needs to write a prefill's block table, one page a block (`index_topk._alloc_emit`'s
    buffers): row ``query * heads + head`` of ``pages`` holds the ``page * page_mul + head`` of its blocks.
    """

    row_starts: torch.Tensor  # [requests + 1] int32
    row_prefix: torch.Tensor  # [requests] int32
    block_table: torch.Tensor  # [requests, blocks] int32
    pages: torch.Tensor  # [queries * heads, 16] int32, written
    tokens: torch.Tensor  # [queries * heads] int32, written
    heads: int
    page_mul: int


@functools.cache
def _arch_served() -> bool:
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx1250"


def enabled(topk: int) -> bool:
    """Whether the switch is on and this selector serves ``topk`` here."""
    from atom.utils import envs

    return bool(envs.ATOM_MINIMAX_M3_FLY_BLOCK_TOPK) and topk == 16 and _arch_served()


def _int32(t: torch.Tensor, *shape) -> bool:
    """An int32 tensor of at least ``shape`` whose last dim is contiguous."""
    return (
        t.dtype == torch.int32
        and t.dim() == len(shape)
        and all(have >= want for have, want in zip(t.shape, shape))
        and (t.shape[-1] <= 1 or t.stride(-1) == 1)
    )


def writes_table(table: BlockTable, rows: int, width: int) -> bool:
    """Whether the launch can write ``table`` too (else `_launch_sparse_block_table_emit` runs behind it)."""
    from .kernels.block_topk import MAX_REQUESTS, TOPK

    requests = table.row_prefix.shape[0]
    return (
        0 < requests <= MAX_REQUESTS
        and table.heads > 0
        and rows % table.heads == 0
        and _int32(table.row_starts, requests + 1)
        and _int32(table.row_prefix, requests)
        and _int32(table.block_table, requests, width)
        and _int32(table.pages, rows, TOPK)
        and _int32(table.tokens, rows)
    )


def block_topk(
    scores: torch.Tensor,  # [rows, width] fp32
    row_lens: torch.Tensor,  # [rows] int32: a row's live columns
    indices: torch.Tensor,  # [rows, 16] int32, written
    init_blocks: int,
    local_blocks: int,
    table: BlockTable | None = None,
    by_chunk: bool = False,
) -> bool:
    """Write each row's 16 best columns, best first, -1 past a row's live columns: by score, then the larger
    column; the first ``init_blocks`` and then the last ``local_blocks`` live columns before any other. With a
    ``table`` (one `writes_table` takes) its rows too; the rows are then head-major, ``head * queries + query``.
    ``by_chunk``: where equal scores meet at the 16th place, those aiter's ``topk_per_row_small_k`` takes.
    The launch reads ``scores`` twice: whatever writes them next has to come behind it on its stream, or wait for that
    stream as `index_topk.prefill_score_buffer` does.
    False: nothing launched (a layout or a count of forced columns it was not written for).
    """
    from .kernels.block_topk import TOPK, make_block_topk, window_strips

    rows, width = scores.shape
    if (
        scores.dtype != torch.float32
        or scores.stride(1) != 1
        or row_lens.shape != (rows,)
        or not _int32(row_lens, rows)
        or indices.shape != (rows, TOPK)
        or not _int32(indices, rows, TOPK)
        or not 0 < width <= _MAX_COLUMNS
        or min(init_blocks, local_blocks) < 0
        or init_blocks + local_blocks > TOPK
    ):
        return False
    if not rows:
        return True
    strips, has_init, emit = window_strips(width), init_blocks > 0, table is not None
    key = (scores.device.index, strips, has_init, emit)
    run = _RUNS.get(key)
    if run is None:
        run = _RUNS[key] = make_block_topk(strips=strips, has_init=has_init, emit=emit)

    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled

    emission = (0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0)
    if table is not None:
        emission = (
            table.row_starts.data_ptr(),
            table.row_prefix.data_ptr(),
            table.row_prefix.shape[0],
            rows // table.heads,
            table.block_table.data_ptr(),
            table.block_table.stride(0) * 4,
            table.page_mul,
            table.heads,
            table.pages.data_ptr(),
            table.pages.stride(0) * 4,
            table.tokens.data_ptr(),
        )
    _run_compiled(
        run,
        scores.data_ptr(),
        scores.stride(0) * 4,
        width,
        row_lens.data_ptr(),
        int(init_blocks),
        int(local_blocks),
        int(by_chunk),
        indices.data_ptr(),
        indices.stride(0) * 4,
        *emission,
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )
    return True
