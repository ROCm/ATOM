# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The draw-only Philox race of the DFlash2 selector: one candidate a row.

The product draws inside the fused path kernel (`_dflash2_path_kernel`), which
shares this kernel's race key. This standalone launch is the tests' draw: the
torch walk of `tests/dflash2_reference.py` takes it as its ``draw``, and the
GPU tests pin the race's tie-breaking on it.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.tile_argmax import argmax_lowest_id
from atom.models.dflash2.selector import (
    _DRAW_POSITION_COUNTER_STRIDE,
    _NOISE_STREAM_COUNTER_STRIDE,
    DFLASH2_DRAW_SEED,
    _race_key,
)

_DRAW_NUM_WARPS = 1


@triton.jit
def _philox_select_kernel(
    probabilities,
    candidate_ids,
    noise_stream_ids,
    draw_counter_positions,
    out,
    probability_stride,
    id_stride,
    out_stride,
    draw_position_row_stride,
    top_k: tl.constexpr,
    block_k: tl.constexpr,
    draw_seed: tl.constexpr,
    noise_stream_stride: tl.constexpr,
    draw_position_stride: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, block_k)
    mask = slots < top_k
    ids = tl.load(candidate_ids + row * id_stride + slots, mask=mask, other=0)
    mass = tl.load(
        probabilities + row * probability_stride + slots, mask=mask, other=0.0
    )
    noise_stream = tl.load(noise_stream_ids + row).to(tl.int64)
    draw_position = tl.load(draw_counter_positions + row * draw_position_row_stride).to(
        tl.int64
    )
    noise_base = (
        noise_stream * noise_stream_stride + draw_position * draw_position_stride
    )
    key = _race_key(mass, draw_seed, noise_base, ids, mask)
    best, winner = argmax_lowest_id(key, ids, mask, 2147483647)
    winner_slot = tl.min(
        tl.where(mask & (ids == winner) & (key == best), slots, block_k), axis=0
    )
    winner_slot = tl.where(winner_slot == block_k, 0, winner_slot)
    tl.store(out + row * out_stride, winner_slot.to(tl.int32))


def dflash2_philox_select(
    probabilities: torch.Tensor,
    candidate_ids: torch.Tensor,
    noise_stream_ids: torch.Tensor,
    draw_counter_positions: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Select one candidate per row by ATOM's Philox exponential race."""
    if not probabilities.is_cuda:
        raise RuntimeError("DFlash2 Philox selection requires a CUDA/ROCm tensor")
    rows, top_k = probabilities.shape
    _philox_select_kernel[(rows,)](
        probabilities,
        candidate_ids,
        noise_stream_ids,
        draw_counter_positions,
        out,
        probabilities.stride(0),
        candidate_ids.stride(0),
        out.stride(0),
        draw_counter_positions.stride(0),
        top_k=top_k,
        block_k=triton.next_power_of_2(top_k),
        draw_seed=DFLASH2_DRAW_SEED,
        noise_stream_stride=_NOISE_STREAM_COUNTER_STRIDE,
        draw_position_stride=_DRAW_POSITION_COUNTER_STRIDE,
        num_warps=_DRAW_NUM_WARPS,
    )
