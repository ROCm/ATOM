# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The tests' reference for the native DFlash2 selector, apart from ATOM's
kernels: its Philox counters. torch only, so a CPU test can import it."""

import torch

# The selector's counter layout (`atom.models.dflash2.selector`), written out
# here rather than imported, so a change to the kernels' keying fails the
# GPU draws compared against it.
NOISE_STREAM_COUNTER_STRIDE = 0x100000001B3
DRAW_POSITION_COUNTER_STRIDE = 1 << 20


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
