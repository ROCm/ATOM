# SPDX-License-Identifier: MIT
"""Resolve the two sides once per layer, preserving the original PAGE ABI."""

import torch
import triton
import triton.language as tl


@triton.jit
def _resolve(
    Src, Homes, Dst, columns, pitch, stride, pages, N: tl.constexpr, BLOCK: tl.constexpr
):
    b = tl.program_id(0)
    group = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = group * (2 * N)
    diff = tl.full((BLOCK,), 0, tl.int32)
    for j in tl.static_range(2 * N):
        p = tl.load(Src + b * pitch + start + j, start + j < columns, -1)
        vote = tl.load(Homes + p, (p >= 0) & (p < pages), 0)
        diff += vote if j < N else -vote
    flip = (diff > 0).to(tl.int32)
    for j in tl.static_range(2 * N):
        pos = start + (j ^ (flip * N))
        p = tl.load(Src + b * pitch + pos, pos < columns, 0)
        # Tail partners and unused graph slots may contain stale page IDs.
        p = tl.where((p >= 0) & (p < pages), p, 0)
        tl.store(Dst + b * stride + start + j, p | (flip << 30), start < stride)


def resolve(table, homes, rows_per_page):
    n = 128 // rows_per_page
    batch, columns = table.shape
    stride = triton.cdiv(columns, 2 * n) * (2 * n)
    out = torch.empty((batch, stride), dtype=torch.int32, device=table.device)
    _resolve[(batch, triton.cdiv(stride, 256 * n))](
        table,
        homes,
        out,
        columns,
        table.stride(0),
        stride,
        homes.numel(),
        N=n,
        BLOCK=128,
        num_warps=4,
    )
    return out
