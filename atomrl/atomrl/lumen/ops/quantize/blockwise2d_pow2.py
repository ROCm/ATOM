# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""128x128 FP8 weight quantization with power-of-two scales.

This is the layout of DeepSeek FP8 checkpoints (``scale_fmt: ue8m0`` stored as
float32): one scale per ``block_size`` square tile, ``scale = 2^ceil(log2(amax / fp8_max))``
clamped to ``[2^-127, 2^127]``, an all-zero tile gets scale 1, and ``q = fp8(w / scale)``.
The arithmetic matches Megatron-Bridge's ``scale_from_amax(..., pow2=True)`` and
``_quantize_fp8_2d_blocks`` operation for operation, so a weight quantized here for the
training forward and the same weight exported to the rollout engine are bit-identical.

Pure PyTorch on purpose: the training forward and the weight-sync sender must call the
same code, and the sender may run where AITER kernels are not loaded.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "pow2_scale_from_amax",
    "quant_fp8_blockwise2d_weight_pow2",
]


def pow2_scale_from_amax(amax: torch.Tensor, fp8_max: float) -> torch.Tensor:
    """Power-of-two dequantization scale for each tile amax (float32)."""
    scale = torch.where(amax > 0, amax / fp8_max, torch.ones_like(amax))
    scale = scale.clamp(min=2.0**-127, max=2.0**127)
    return torch.exp2(torch.ceil(torch.log2(scale)))


def quant_fp8_blockwise2d_weight_pow2(
    weight: torch.Tensor,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight ``(N, K)`` to FP8 with one power-of-two scale per tile.

    Returns ``(q (N, K) fp8_dtype, scale (ceil(N/bs), ceil(K/bs)) float32)``; ``scale`` is
    the dequantization factor (``w ~= q * scale``). Partial tiles at the end of a dimension
    are padded with zeros for the amax, as in the checkpoint layout.
    """
    if weight.dim() != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(weight.shape)}")
    rows, cols = weight.shape
    scale_rows = -(-rows // block_size)
    scale_cols = -(-cols // block_size)
    pad_rows = scale_rows * block_size - rows
    pad_cols = scale_cols * block_size - cols

    values = weight.to(torch.float32)
    if pad_rows or pad_cols:
        values = F.pad(values, (0, pad_cols, 0, pad_rows))
    tiles = values.view(scale_rows, block_size, scale_cols, block_size)
    scale = pow2_scale_from_amax(
        tiles.abs().amax(dim=(1, 3)), torch.finfo(fp8_dtype).max
    )
    q = (tiles / scale[:, None, :, None]).to(fp8_dtype)
    q = q.view(scale_rows * block_size, scale_cols * block_size)
    if pad_rows or pad_cols:
        q = q[:rows, :cols]
    return q.contiguous(), scale
