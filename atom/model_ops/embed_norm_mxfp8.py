# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The embedding lookup, its Gemma RMSNorm and the MXFP8 quantize as one launch (``ATOM_M3_EMBED_NORM``).

A MiniMax-M3 forward (and its DSpark draft block) starts with a lookup in the whole table (``ATOM_M3_EMBED_FULL``:
no all-reduce), the first layer's Gemma RMSNorm and the MXFP8 input of its QKV: two or three launches of 8 rows. The
arithmetic after the lookup is ``gemma_rmsnorm_mxfp8``'s f32 path, statement for statement.
"""

import torch
import triton
import triton.language as tl
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.blockscale_kernels.quantization import FP8_DTYPE, fp8_groups

try:
    from aiter.ops.triton.utils.fast_launch import fast_launch
except ImportError:

    def fast_launch(kernel, **_):
        return kernel


@triton.jit(
    do_not_specialize=["vocab", "noise_id", "stride_w"],
    do_not_specialize_on_alignment=["id_ptr"],
)
def _embed_norm_mxfp8_kernel(
    id_ptr,  # [M] ids, or [M / T] anchors when T > 0
    table_ptr,  # [vocab, K] bf16
    w_ptr,  # [K]
    res_ptr,  # [M, K] bf16 out: the embedding (the residual stream's start)
    q_ptr,  # [M, K] fp8 out
    s_ptr,  # [M, K / 32] uint8 E8M0 codes out
    vocab,
    noise_id,  # T > 0: every row but a block's first
    stride_w,
    eps,
    T: tl.constexpr,  # 0: a row's own id; else a draft block of T rows an anchor
    K: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
):
    r = tl.program_id(0)
    if T > 0:
        tok = tl.where(r % T == 0, tl.load(id_ptr + r // T), noise_id)
    else:
        tok = tl.load(id_ptr + r)
    known = (tok >= 0) & (
        tok < vocab
    )  # an id outside the table: zeros, as the masked lookup
    row = r.to(tl.int64)
    groups = tl.arange(0, GP)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = offs < K
    e = tl.load(
        table_ptr + tok.to(tl.int64) * stride_w + offs, mask=known & mask, other=0.0
    )
    tl.store(res_ptr + row * K + offs, e, mask=mask)
    x = e.to(tl.float32)
    var = tl.sum(tl.sum(x * x, 1), 0) / K
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (x * tl.rsqrt(var + eps) * (1.0 + w)).to(tl.bfloat16).to(tl.float32)
    q, code, _ = fp8_groups(y)
    tl.store(q_ptr + row * K + offs, q, mask=mask)
    tl.store(s_ptr + row * G + groups, code.to(tl.uint8), mask=groups < G)


_launch = fast_launch(_embed_norm_mxfp8_kernel, by_specialization=True)


def _fake(ids, table, weight, eps, block=0, noise_id=0):
    m, k = ids.numel() * (block or 1), table.shape[1]
    return (
        torch.empty(m, k, dtype=FP8_DTYPE, device=table.device),
        torch.empty(m, k // 32, dtype=torch.float8_e8m0fnu, device=table.device),
        torch.empty(m, k, dtype=table.dtype, device=table.device),
    )


@torch_compile_guard(gen_fake=_fake)
def embed_norm_mxfp8(
    ids: torch.Tensor,
    table: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    block: int = 0,
    noise_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(values [M, K] E4M3, scales [M, K / 32] E8M0, embedding [M, K])``. ``block``: rows an anchor id opens."""
    m, k = ids.numel() * (block or 1), table.shape[1]
    q = torch.empty(m, k, dtype=FP8_DTYPE, device=table.device)
    s = torch.empty(m, k // 32, dtype=torch.float8_e8m0fnu, device=table.device)
    res = torch.empty(m, k, dtype=table.dtype, device=table.device)
    embed_norm_into((q, s, res), ids, table, weight, eps, block, noise_id)
    return q, s, res


def embed_norm_into(out, ids, table, weight, eps, block=0, noise_id=0) -> None:
    """`embed_norm_mxfp8` into the caller's three tensors."""
    q, s, res = out
    m, k = ids.numel() * (block or 1), table.shape[1]
    assert q.shape == res.shape == (m, k) and all(t.is_contiguous() for t in out)
    assert (
        ids.is_contiguous() and table.dtype == torch.bfloat16 and table.stride(1) == 1
    )
    assert k % 32 == 0 and weight.numel() == k
    if m:
        _launch[(m,)](
            ids, table, weight, res, q, s.view(torch.uint8), table.shape[0], int(noise_id), table.stride(0), float(eps),
            T=int(block), K=k, G=k // 32, GP=1 << (k // 32 - 1).bit_length(), num_warps=8,
        )  # fmt: skip
