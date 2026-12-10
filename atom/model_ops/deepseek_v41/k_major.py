# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A batched matrix's K-major copy, `[B, N, K]` -> contiguous `[B, K, N]`.

Each 64x64 tile reads contiguous K elements and writes contiguous N elements.
"""

import torch
import triton
import triton.language as tl

# Launch used for the measured MI308X TP4 BF16 output projection.
_TILE = 64
_NUM_WARPS = 4


@triton.jit
def _k_major_copy_kernel(src, dst, N, K, TILE: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * TILE + tl.arange(0, TILE)
    k = tl.program_id(2) * TILE + tl.arange(0, TILE)
    mask = (n[:, None] < N) & (k[None, :] < K)
    tile = tl.load(src + b * N * K + n[:, None] * K + k[None, :], mask=mask)
    tl.store(dst + b * N * K + k[None, :] * N + n[:, None], tile, mask=mask)


def k_major_copy(w: torch.Tensor) -> torch.Tensor:
    """Contiguous `[B, K, N]` with `out[b, k, n] == w[b, n, k]`, for a
    contiguous CUDA `w` of shape `[B, N, K]`; elsewhere the PyTorch copy."""
    if not (w.is_cuda and w.dim() == 3 and w.is_contiguous()):
        return w.transpose(1, 2).contiguous()
    batch, n, k = w.shape
    # Within a batch the tiled kernel uses signed 32-bit element offsets.
    if n * k >= 1 << 31:
        return w.transpose(1, 2).contiguous()
    out = torch.empty(batch, k, n, dtype=w.dtype, device=w.device)
    if out.numel():
        grid = (batch, triton.cdiv(n, _TILE), triton.cdiv(k, _TILE))
        _k_major_copy_kernel[grid](w, out, n, k, TILE=_TILE, num_warps=_NUM_WARPS)
    return out
