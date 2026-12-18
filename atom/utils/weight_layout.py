# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Weight layout conversions shared by inference and diagnostics."""

import torch


def unshuffle_linear_weight(weight: torch.Tensor) -> torch.Tensor:
    """Invert AITER's MI355 16x16 weight preshuffle, preserving leading axes."""
    if not getattr(weight, "is_shuffled", False):
        return weight.contiguous()
    source_dtype = weight.dtype
    raw = weight if weight.dtype == torch.uint8 else weight.view(torch.uint8)
    *lead, rows, packed_k = raw.shape
    lane_k = 16 // raw.element_size()
    block_k = 32
    shuffled = raw.reshape(
        *lead,
        rows // 16,
        packed_k // block_k,
        block_k // lane_k,
        16,
        lane_k,
    )
    nlead = len(lead)
    order = list(range(nlead)) + [nlead, nlead + 3, nlead + 1, nlead + 2, nlead + 4]
    return (
        shuffled.permute(*order)
        .contiguous()
        .reshape(*lead, rows, packed_k)
        .view(source_dtype)
    )
