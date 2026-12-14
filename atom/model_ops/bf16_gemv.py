# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A one-row BF16 GEMM on gfx942 as a Triton GEMV.

At one row, `tgemm.mm` reads these DeepSeek-V4.1-Flash TP4 weights (the LM
head shard, the CSA2 compressors and the indexer's `weights_proj`) far below
gfx942's bandwidth. `_gemv` streams each weight once instead; every other
call keeps `tgemm.mm`.
"""

import functools

import torch
import triton
import triton.language as tl
from aiter.jit.utils.chip_info import get_gfx_runtime

# (N, K, output dtype) -> (rows a program, K step, warps, stages)
_CONFIGS = {
    (32320, 5120, torch.bfloat16): (32, 512, 4, 2),  # LM head
    (1024, 5120, torch.float32): (4, 1024, 8, 1),  # ratio-2 compressor
    (512, 5120, torch.bfloat16): (4, 1024, 8, 1),  # ratio-1 compressor
    (32, 5120, torch.bfloat16): (2, 1024, 4, 1),  # indexer weights_proj
}


@triton.jit
def _gemv(x, w, out, N, K: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    mask = rows < N
    acc = tl.zeros((ROWS, BK), tl.float32)
    for k0 in range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        xv = tl.load(x + cols).to(tl.float32)
        wv = tl.load(w + rows[:, None] * K + cols[None, :], mask=mask[:, None])
        acc += wv.to(tl.float32) * xv[None, :]
    tl.store(out + rows, tl.sum(acc, 1).to(out.dtype.element_ty), mask=mask)


@functools.cache
def _on_gfx942() -> bool:
    return get_gfx_runtime() == "gfx942"


def bf16_gemv_config(x, weight, bias=None, otype=None, out=None):
    """`bf16_gemv`'s config for `tgemm.mm(x, weight, bias, otype, out=out)`,
    or None: on gfx942, one BF16 row, no bias, a shape in `_CONFIGS`."""
    if bias is not None or not _on_gfx942() or weight.dim() != 2:
        return None
    n, k = weight.shape
    otype = x.dtype if otype is None else otype
    config = _CONFIGS.get((n, k, otype))
    if (
        config is None
        or x.numel() != k
        or x.stride(-1) != 1
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or (
            out is not None
            and (out.dtype != otype or out.numel() != n or not out.is_contiguous())
        )
    ):
        return None
    return (otype, *config)


def bf16_gemv(x, weight, config, out=None):
    """`tgemm.mm`'s product for what `bf16_gemv_config` took: each output
    summed in fp32, in the same order on every call, and rounded once."""
    otype, rows, block_k, warps, stages = config
    n, k = weight.shape
    if out is None:
        out = torch.empty(*x.shape[:-1], n, dtype=otype, device=x.device)
    _gemv[(triton.cdiv(n, rows),)](
        x,
        weight,
        out,
        n,
        K=k,
        ROWS=rows,
        BK=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return out
