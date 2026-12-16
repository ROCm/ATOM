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

import inspect
from functools import lru_cache

import torch

try:
    from aiter.ops.topk import top_k_per_row_prefill_sampled, topk_sampled_supports
except ImportError:  # an aiter without the sampled kernels
    top_k_per_row_prefill_sampled = topk_sampled_supports = None

# The smallest band it takes (MI355X, k=2048, causal rows, aiter 479bba3b0):
# from 320 rows over 64K columns up, the stable sampled select took 0.52-0.84x
# of the one-block kernel's time; at 256 rows it was 0.92-1.04x up to 96K
# columns. Narrower bands were not measured. Its time has a floor set by the
# pitch, so a band must also be full: its row ends summed over rows x width.
# Over 64K-128K planes and 320-2048 rows, bands at most 0.12 full took
# 0.79-1.46x (rows all in the first 4K columns: up to 2.0x); from 0.23 full,
# 0.52-1.11x, the top end on a 64K plane of 320-512 rows, a quarter to three
# quarters of them short.
MIN_ROWS = 320
MIN_WIDTH = 65536
MIN_FILL = 0.2

# The stable emit needs aiter's `stable` sampled mode; an aiter without it
# keeps the one-block kernel.
_STABLE = (
    top_k_per_row_prefill_sampled is not None
    and "stable" in inspect.signature(top_k_per_row_prefill_sampled).parameters
)

_zero_starts: dict[torch.device, torch.Tensor] = {}


@lru_cache(maxsize=1024)
def _supports(rows: int, pitch: int, k: int, device: int) -> bool:
    return bool(topk_sampled_supports(rows, pitch, k, device))


def takes(scores: torch.Tensor, k: int, fill: float | None = None) -> bool:
    """Whether `stable_sampled_topk` serves this band: tall, wide, full
    (`fill`, when known), a shape the sampled kernels take, and eager (DSA
    prefill indexing runs eager; the sampled path was not validated under
    graph capture)."""
    rows, width = scores.shape
    return (
        _STABLE
        and rows >= MIN_ROWS
        and width >= MIN_WIDTH
        and (fill is None or fill >= MIN_FILL)
        and not torch.cuda.is_current_stream_capturing()
        and _supports(rows, scores.stride(0), k, scores.get_device())
    )


def _starts(rows: int, device: torch.device) -> torch.Tensor:
    zeros = _zero_starts.get(device)
    if zeros is None or zeros.numel() < rows:
        zeros = _zero_starts[device] = torch.zeros(
            max(rows, 4096), dtype=torch.int32, device=device
        )
    return zeros[:rows]


def stable_sampled_topk(scores, row_ends, out, k):
    """`out[r]`: the k largest of `scores[r, :row_ends[r]]`, ties to the smaller
    column, ascending, -1 past a short row -- `top_k_per_row_decode(next_n=1,
    stable=True)`'s ids. `takes(scores, k)` first."""
    rows = scores.shape[0]
    top_k_per_row_prefill_sampled(
        scores,
        _starts(rows, scores.device),
        row_ends,
        out,
        None,
        rows,
        scores.stride(0),
        1,
        k=k,
        ragged=True,
        stable=True,
    )
