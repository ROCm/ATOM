# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A LoRA adapter on a GPU in two launches: ``out += scale * (x Aᵀ) Bᵀ``.

Through torch an adapter costs a launch per op -- six elementwise ones to
dequantize an MXFP8 input, the shrink, the expand -- on every adapted
projection of every layer, and a decode step is short enough that the
launches are what it costs. Here the shrink splits K over programs, each
scaling the 32-column blocks it loads and writing an FP32 partial; the
expand sums the partials in a fixed order, rounds them to BF16 as a BF16
shrink GEMM would, and adds its product into ``out`` in place. No atomics,
so the result does not depend on scheduling.
"""

import torch
import triton
import triton.language as tl
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.lora import KERNEL_RANKS

_BLOCK_K = 64
# K blocks a shrink program walks at least, so a split does not cost more
# than the launch it saves
_MIN_BLOCKS = 8


@triton.jit
def _shrink_kernel(
    x_ptr,
    s_ptr,
    a_ptr,
    p_ptr,
    M,
    K,
    k_split,
    stride_xm,
    stride_sm,
    MXFP8: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    split = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = rows < M
    # 64-bit: rows times a row stride passes 2**31 on a long prefill
    rows = rows.to(tl.int64)
    ranks = tl.arange(0, R)
    acc = tl.zeros((BLOCK_M, R), dtype=tl.float32)
    for k0 in range(split * k_split, (split + 1) * k_split, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + rows[:, None] * stride_xm + cols[None, :],
            mask=live[:, None],
            other=0.0,
        )
        if MXFP8:
            code = tl.load(
                s_ptr + rows[:, None] * stride_sm + (cols // 32)[None, :],
                mask=live[:, None],
                other=127,
            ).to(tl.uint32)
            # an E8M0 code as the power of two it stands for, exactly but for
            # code 0 (2**-127), which comes out as zero
            x = (x.to(tl.float32) * (code << 23).to(tl.float32, bitcast=True)).to(
                tl.bfloat16
            )
        a = tl.load(a_ptr + ranks[None, :] * K + cols[:, None])
        acc += tl.dot(x, a)
    tl.store(
        p_ptr + (split * M + rows[:, None]) * R + ranks[None, :],
        acc,
        mask=live[:, None],
    )


@triton.jit
def _expand_kernel(
    p_ptr,
    b_ptr,
    o_ptr,
    M,
    N,
    splits,
    rows_total,
    scale,
    G: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    group = tl.program_id(1)
    rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)) * G + group
    live = rows < rows_total
    rows = rows.to(tl.int64)
    cols = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    fits = cols < N
    ranks = tl.arange(0, R)
    t = tl.zeros((BLOCK_M, R), dtype=tl.float32)
    for split in range(splits):
        t += tl.load(
            p_ptr + (split * rows_total + rows[:, None]) * R + ranks[None, :],
            mask=live[:, None],
            other=0.0,
        )
    # group g of a grouped projection takes rows [g * N, (g + 1) * N) of B
    b = tl.load(
        b_ptr + (group * N + cols[None, :]) * R + ranks[:, None],
        mask=fits[None, :],
        other=0.0,
    )
    acc = tl.dot(t.to(tl.bfloat16), b)
    out = o_ptr + rows[:, None] * N + cols[None, :]
    both = live[:, None] & fits[None, :]
    o = tl.load(out, mask=both, other=0.0).to(tl.float32)
    tl.store(out, (o + scale * acc).to(o_ptr.dtype.element_ty), mask=both)


def _splits(k: int) -> int:
    blocks = k // _BLOCK_K
    return max(
        d
        for d in range(1, blocks + 1)
        if blocks % d == 0 and blocks // d >= min(_MIN_BLOCKS, blocks)
    )


def lora_apply(x, x_scale, a, b, out, scale, groups=1) -> bool:
    """``out`` [rows, N] (contiguous) ``+= scale * (x Aᵀ) Bᵀ`` in place, ``x``
    [rows, K] or its MXFP8 pair; with ``groups``, row r is group r % groups,
    which takes rows [g * N, (g + 1) * N) of ``b``. False, writing nothing,
    for what these kernels do not take: a rank not in `KERNEL_RANKS`, a K the blocks
    do not tile, factors that are not contiguous BF16, rows that are not
    unit-strided, a scale that is not one E8M0 byte per 32 values of ``x``."""
    rank, k = a.shape
    n = out.shape[-1]
    if (
        rank not in KERNEL_RANKS
        or k % _BLOCK_K
        or a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or not (a.is_contiguous() and b.is_contiguous() and out.is_contiguous())
        or b.shape != (groups * n, rank)
    ):
        return False
    if x_scale is not None and (
        x_scale.element_size() != 1
        or x_scale.shape[-1] * 32 != k
        or x_scale.numel() * 32 != x.numel()
    ):
        return False
    x2 = x.reshape(-1, k)
    s2 = x2 if x_scale is None else x_scale.view(torch.uint8).reshape(-1, k // 32)
    rows = x2.shape[0]
    if x2.stride(-1) != 1 or s2.stride(-1) != 1 or out.numel() != rows * n:
        return False
    if x_scale is None and x2.dtype != torch.bfloat16:
        return False
    if rows:
        lora_launch(x2, s2, a, b, out, float(scale), groups, x_scale is not None)
    return True


@torch_compile_guard(
    mutates_args=["out"], gen_fake=lambda x, s, a, b, out, scale, groups, mxfp8: None
)
def lora_launch(
    x: torch.Tensor,
    s: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    groups: int,
    mxfp8: bool,
) -> None:
    """`lora_apply`'s two launches on ``x`` [rows, K] and its scale bytes ``s``
    (``x`` again if not ``mxfp8``), opaque to `torch.compile`: a shared expert's
    linears are traced."""
    rank, k = a.shape
    rows, n = x.shape[0], out.shape[-1]
    splits = _splits(k)
    partial = torch.empty(splits, rows, rank, dtype=torch.float32, device=x.device)
    block_m = 16 if rows <= 64 else 64
    _shrink_kernel[(triton.cdiv(rows, block_m), splits)](
        x,
        s,
        a,
        partial,
        rows,
        k,
        k // splits,
        x.stride(0),
        s.stride(0),
        MXFP8=mxfp8,
        R=rank,
        BLOCK_M=block_m,
        BLOCK_K=_BLOCK_K,
    )
    block_n = 64
    _expand_kernel[
        (triton.cdiv(rows // groups, block_m), groups, triton.cdiv(n, block_n))
    ](
        partial,
        b,
        out,
        rows // groups,
        n,
        splits,
        rows,
        scale,
        G=groups,
        R=rank,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
    )
