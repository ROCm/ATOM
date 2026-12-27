# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The tests' references for the native DFlash2 draft, apart from ATOM's
kernels: the block's per-query visibility and a masked attention over it, and
the selector's Philox counters. torch only, so a CPU test can import it."""

import torch

# The selector's counter layout (`atom.models.dflash2.selector`), written out
# here rather than imported, so a change to the kernels' keying fails the
# GPU draws compared against it.
NOISE_STREAM_COUNTER_STRIDE = 0x100000001B3
DRAW_POSITION_COUNTER_STRIDE = 1 << 20


def dflash2_block_attention_mask(
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    *,
    block_start: int,
    block_size: int,
    sliding_window: int,
) -> torch.Tensor:
    """Exact DFlash2 visibility: sliding context plus the whole draft block."""
    queries = query_positions[:, None]
    keys = key_positions[None, :]
    block = (keys >= block_start) & (keys < block_start + block_size)
    context = (keys < block_start) & (keys >= queries - sliding_window + 1)
    return block | context


def dflash2_masked_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    block_start: int,
    block_size: int,
    sliding_window: int,
) -> torch.Tensor:
    """Small PyTorch reference for the per-query DFlash2 attention mask."""
    mask = dflash2_block_attention_mask(
        query_positions,
        key_positions,
        block_start=block_start,
        block_size=block_size,
        sliding_window=sliding_window,
    )
    scores = query.float() @ key.float().transpose(-1, -2)
    scores.masked_fill_(~mask, float("-inf"))
    return (scores.softmax(-1) @ value.float()).to(query.dtype)


def dflash2_philox_counters(
    noise_stream_ids: torch.Tensor,
    draw_counter_positions: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Philox counters keyed by noise stream id, draw position, and token id."""
    if (
        noise_stream_ids.ndim != 1
        or draw_counter_positions.ndim != 1
        or token_ids.ndim != 2
        or draw_counter_positions.shape[0] != noise_stream_ids.shape[0]
        or token_ids.shape[0] != noise_stream_ids.shape[0]
    ):
        raise ValueError(
            "DFlash2 Philox inputs must be [B], [B], and [B,K], got "
            f"{tuple(noise_stream_ids.shape)}, {tuple(draw_counter_positions.shape)}, "
            f"{tuple(token_ids.shape)}"
        )
    return (
        noise_stream_ids.to(torch.int64)[:, None] * NOISE_STREAM_COUNTER_STRIDE
        + draw_counter_positions.to(torch.int64)[:, None] * DRAW_POSITION_COUNTER_STRIDE
        + token_ids.to(torch.int64)
    )
