# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Standalone profiler counter for layers without a fused EPLB record."""

import torch
import triton
import triton.language as tl

from atom.utils.custom_register import direct_register_custom_op
from atom.utils.forward_context import pass_scheduled_tokens_gpu


@triton.jit(do_not_specialize=["num_tokens"])
def _ep_load_count(
    ids,
    counts,
    record_on,
    valid_rows,
    num_tokens,
    stride_m,
    stride_k,
    NUM_COLUMNS: tl.constexpr,
    NUM_PHYSICAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.load(record_on) == 0:
        return
    if valid_rows is not None:
        num_tokens = tl.minimum(num_tokens, tl.load(valid_rows))
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // NUM_COLUMNS
    expert = tl.load(
        ids + row * stride_m + (i % NUM_COLUMNS) * stride_k, row < num_tokens, -1
    )
    valid = (expert >= 0) & (expert < NUM_PHYSICAL)
    tl.atomic_add(counts + tl.where(valid, expert, 0), 1, mask=valid, sem="relaxed")


def _record(
    ids: torch.Tensor,
    counts: torch.Tensor,
    record_on: torch.Tensor,
    num_columns: int,
    gathered: bool,
) -> None:
    if ids.ndim != 2 or num_columns <= 0 or ids.shape[1] < num_columns:
        raise ValueError(
            f"ids of shape {tuple(ids.shape)} cannot hold {num_columns} columns"
        )
    num_tokens = ids.shape[0]
    if not num_tokens:
        return
    # A DP gather interleaves the senders' -1 padding; no local prefix applies.
    valid_rows = None if gathered else pass_scheduled_tokens_gpu(num_tokens)
    # Match EPLB's 256 assignments per block. The torch fallback needs several
    # launches and lacks both this live prefix and a single trace boundary.
    block = 256
    _ep_load_count[(triton.cdiv(num_tokens * num_columns, block),)](
        ids,
        counts,
        record_on,
        valid_rows,
        num_tokens,
        ids.stride(0),
        ids.stride(1),
        num_columns,
        counts.numel(),
        block,
    )


# Keep the live row lookup opaque when Muse's outer router is compiled.
record_physical_load = direct_register_custom_op(
    "record_ep_load", _record, ["counts"], lambda *args, **kwargs: None
)
