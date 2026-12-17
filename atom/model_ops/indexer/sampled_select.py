# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stable per-row top-k of a wide prefill band through AITER's sampled
selector.

The sampled selector reads a row about once -- a sampled threshold, one
filtering pass, an exact select of the candidates -- where the one-block
kernel reads a long row twice. Its `stable` mode writes the stable emit's
ids: the k largest, ties to the smaller column, in ascending column order,
-1 past a short row. One exception: the stable emit takes a row's negative
NaNs (as if above +inf), the sampled selector ranks them last. Index logits
are finite.
"""

from functools import lru_cache

import torch
from aiter.ops.topk import (
    top_k_per_row_prefill_sampled,
    topk_sampled_supports,
    topk_sampled_workspace_size,
)

from atom.utils.tbo.ubatching import tbo_active

# The bands it takes (MI355X, k=2048, aiter 641abec0c, 200 shapes: planes of
# 64K-256K columns, 320-2048 rows, rows ending at a share of the plane or partly
# short): from a 128K plane and 0.6 full -- the rows' ends summed over rows x
# width -- the stable sampled select took 0.52-0.89x of the one-block kernel's
# time. On 64K-96K planes, or emptier bands, it took up to 1.6x; its time has a
# floor set by the pitch.
MIN_ROWS = 320
MIN_WIDTH = 131072
MIN_FILL = 0.6
# The widest plane measured; wider ones keep the one-block kernel.
MAX_WIDTH = 262144
# The tallest band it takes: what the scratch below is held for. Taller bands
# keep the one-block kernel (a DCP8 prefill of 16384 tokens gives each rank
# 2048 rows).
MAX_ROWS = 2048

# Per device, held from before the memory profile (which runs no indexer
# top-k): zero row starts and aiter's scratch for MAX_ROWS rows.
_held: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def reserve(device, max_width: int, k: int) -> None:
    """Hold the zero row starts and aiter's scratch for a band of MAX_ROWS rows
    over a plane up to `max_width` columns (the attention builder calls it with
    its other step buffers). A band needing more scratch keeps the one-block
    kernel. Nothing is held on a GPU the sampled kernels do not serve."""
    starts = torch.zeros(MAX_ROWS, dtype=torch.int32, device=device)
    if not topk_sampled_supports(MAX_ROWS, MIN_WIDTH, k, starts.get_device()):
        return
    scratch = torch.empty(
        topk_sampled_workspace_size(MAX_ROWS, max_width, k),
        dtype=torch.uint8,
        device=device,
    )
    _held[starts.device] = starts, scratch


@lru_cache(maxsize=1024)
def _supports(rows: int, pitch: int, k: int, device: int, scratch: int) -> bool:
    return (
        bool(topk_sampled_supports(rows, pitch, k, device))
        and topk_sampled_workspace_size(rows, pitch, k) <= scratch
    )


def takes(scores: torch.Tensor, k: int, fill: float | None = None) -> bool:
    """Whether `stable_sampled_topk` serves this band: tall (up to the
    MAX_ROWS the scratch is held for), wide (up to the widest plane measured),
    full (`fill`, when known), a shape
    the sampled kernels take within that scratch, eager (DSA prefill indexing
    runs eager; the sampled path was not validated under graph capture), and
    outside TBO, whose two ubatch threads would share the one scratch."""
    rows, width = scores.shape
    if not (
        MIN_ROWS <= rows <= MAX_ROWS
        and MIN_WIDTH <= width <= MAX_WIDTH
        and (fill is None or fill >= MIN_FILL)
    ):
        return False
    held = _held.get(scores.device)
    return (
        held is not None
        and not torch.cuda.is_current_stream_capturing()
        and not tbo_active()
        and _supports(rows, scores.stride(0), k, scores.get_device(), held[1].numel())
    )


def stable_sampled_topk(scores, row_ends, out, k):
    """`out[r]`: the k largest of `scores[r, :row_ends[r]]`, ties to the smaller
    column, ascending, -1 past a short row -- `top_k_per_row_decode(next_n=1,
    stable=True)`'s ids. `takes(scores, k)` first."""
    rows = scores.shape[0]
    starts, scratch = _held[scores.device]
    top_k_per_row_prefill_sampled(
        scores,
        starts[:rows],
        row_ends,
        out,
        None,
        rows,
        scores.stride(0),
        1,
        k=k,
        workspace=scratch,
        ragged=True,
        stable=True,
    )
