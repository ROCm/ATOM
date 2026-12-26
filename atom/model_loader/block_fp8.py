# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Block-FP8 weights dequantized at load time, in torch only (no aiter / Triton import): usable where a model keeps a
block-FP8 checkpoint tensor as BF16, and in the CPU test lane."""

import torch


def dequant_block_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, block: int = 128
) -> torch.Tensor:
    """A block-FP8 weight [N, K] (E4M3, fp32 ``scale_inv`` [ceil(N / block), ceil(K / block)]) -> bf16(E4M3 x
    scale): the fp32 product, rounded once, the value the block-FP8 GEMMs multiply by. A partial last block (N or K
    not a multiple of ``block``) takes its block's scale."""
    n, k = weight.shape
    s = scale_inv.to(torch.float32)
    if s.shape != (-(-n // block), -(-k // block)):
        raise ValueError(
            f"block scales {tuple(s.shape)} do not tile a [{n}, {k}] weight"
        )
    s = s.repeat_interleave(block, 0)[:n].repeat_interleave(block, 1)[:, :k]
    return (weight.to(torch.float32) * s).to(torch.bfloat16)
