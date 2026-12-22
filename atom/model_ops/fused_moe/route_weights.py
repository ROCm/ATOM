# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""In-place rounding for a model's selected route weights."""

import torch
import triton
import triton.language as tl


@triton.jit
def _round_route_weights_bf16_kernel(
    weights,
    num_weights,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_weights
    row, col = offsets // TOP_K, offsets % TOP_K
    ptrs = weights + row * ROW_STRIDE + col * COL_STRIDE
    values = tl.load(ptrs, mask=mask, other=0.0)
    tl.store(ptrs, values.to(tl.bfloat16).to(tl.float32), mask=mask)


def round_route_weights_bf16_(weights: torch.Tensor) -> None:
    """Round an FP32 (num_tokens, top_k) view in one launch, leaving its suffix alone."""
    if weights.ndim != 2 or weights.dtype != torch.float32:
        raise ValueError("Expected a two-dimensional FP32 route weight tensor")
    if not weights.is_cuda:
        weights.copy_(weights.to(torch.bfloat16))
        return
    num_weights = weights.numel()
    if num_weights == 0:
        return
    _round_route_weights_bf16_kernel[(triton.cdiv(num_weights, 256),)](
        weights, num_weights, *weights.stride(), weights.shape[1], BLOCK=256
    )
