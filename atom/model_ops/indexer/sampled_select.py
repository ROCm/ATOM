# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stable per-row top-k of a wide prefill band through AITER's sampled
selector (`ATOM_DSA_PREFILL_TOPK_SAMPLED`).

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
from aiter.ops.topk import top_k_per_row_prefill_sampled, topk_sampled_supports

# The smallest band it takes (MI355X, k=2048, causal rows): below either bound
# the one-block kernel was as fast or faster (1018 rows over 72K columns, 256
# over 152K). ATOM owns these bounds only because aiter's top_k_per_row_prefill
# routes unstable calls to the sampled kernels but has no stable route; once it
# does, score.py calls that entry and this module goes.
MIN_ROWS = 384
MIN_WIDTH = 81920

_zero_starts: dict[torch.device, torch.Tensor] = {}


@lru_cache(maxsize=1024)
def _supports(rows: int, pitch: int, k: int, device: int) -> bool:
    return bool(topk_sampled_supports(rows, pitch, k, device))


def takes(scores: torch.Tensor, k: int) -> bool:
    """Whether `stable_sampled_topk` serves this band: tall and wide, eager
    (DSA prefill indexing runs eager; not validated under capture), a shape
    the sampled kernels take."""
    rows, width = scores.shape
    return (
        rows >= MIN_ROWS
        and width >= MIN_WIDTH
        and not torch.cuda.is_current_stream_capturing()
        and _supports(rows, scores.stride(0), k, scores.get_device())
    )


def stable_sampled_topk(scores, row_ends, out, k):
    """`out[r]`: the k largest of `scores[r, :row_ends[r]]`, ties to the smaller
    column, ascending, -1 past a short row -- `top_k_per_row_decode(next_n=1,
    stable=True)`'s ids. `takes(scores, k)` first."""
    rows = scores.shape[0]
    zeros = _zero_starts.get(scores.device)
    if zeros is None or zeros.numel() < rows:
        zeros = _zero_starts[scores.device] = torch.zeros(
            max(rows, 4096), dtype=torch.int32, device=scores.device
        )
    top_k_per_row_prefill_sampled(
        scores,
        zeros[:rows],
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
