# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A batched matrix's K-major copy, `[B, N, K]` -> contiguous `[B, K, N]`.

`w.transpose(1, 2).contiguous()` does the same through PyTorch's generic
strided copy, which on MI308X takes 217 us for wo_a's `[2, 1024, 4096]` BF16
weight (32 MiB moved); these 64x64 tiles take a few percent of that.
"""

import torch
import triton
import triton.language as tl

_TILE = 64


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
    out = torch.empty(batch, k, n, dtype=w.dtype, device=w.device)
    if out.numel():
        grid = (batch, triton.cdiv(n, _TILE), triton.cdiv(k, _TILE))
        _k_major_copy_kernel[grid](w, out, n, k, TILE=_TILE, num_warps=4)
    return out
