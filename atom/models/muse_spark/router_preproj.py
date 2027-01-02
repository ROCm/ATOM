# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark MoE entry: the router and ``pre_expert_proj`` as one GEMM on decode rows.

Both read the same BF16 activation. The router's FP32 weight is held as two BF16
halves (``MuseRouter.split_weight``, 512 rows); ``pre_expert_proj`` is BF16 with
4096 rows. One weight ``[pre_expert_proj; high; low]`` (4608 x 8192) serves both:

* up to ``MERGED_MAX_ROWS`` rows (the decode graphs) one GEMM writes FP32 for
  all 4608 columns; the top-k reads the last 512 in place, and the norm reads
  the first 4096 in place, rounds them to BF16 (the separate GEMM's output) and
  writes the normed BF16 activation;
* above that the two GEMMs run apart on views of the same weight, as before.

One opaque op, so Inductor keeps the order and the per-row-count choice is
made where the rows are known.
"""

import torch
import triton
import triton.language as tl
from aiter import rms_norm
from aiter.tuned_gemm import tgemm

from atom.utils.custom_register import direct_register_custom_op

# Rows (8 per sequence under DFlash2) up to which one merged GEMM is faster on
# gfx1250 (single-GPU timing of GEMM + top-k + norm, 2026-12-16: 3.8-6.2 us a
# layer faster at 8-384 rows, 4.7 us slower at 512).
MERGED_MAX_ROWS = 384


@triton.jit
def _rmsnorm_f32_cols_kernel(
    x_ptr, w_ptr, out_ptr, x_stride, out_stride, eps, N: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + row * x_stride + cols).to(tl.bfloat16).to(tl.float32)
    w = tl.load(w_ptr + cols).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(out_ptr + row * out_stride + cols, (x * rstd * w).to(tl.bfloat16))


def _rmsnorm_f32_cols(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """BF16 RMSNorm of FP32 ``x`` (unit column stride) rounded to BF16 first."""
    rows, n = x.shape
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    _rmsnorm_f32_cols_kernel[(rows,)](
        x, weight, out, x.stride(0), out.stride(0), eps, N=n, num_warps=8
    )
    return out


def muse_router_preproj(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    top_k: int,
    multiplier: float,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normed ``pre_expert_proj`` output (BF16), routing weights (FP32), expert ids (int32)."""
    from aiter.ops.topk import biased_grouped_topk_split

    n_pre = norm_weight.shape[0]
    if x.shape[0] <= MERGED_MAX_ROWS:
        out = tgemm.mm(x, weight, otype=torch.float32)
        scores, ids = biased_grouped_topk_split(
            out[:, n_pre:], bias, top_k, multiplier, route_scale
        )
        return _rmsnorm_f32_cols(out[:, :n_pre], norm_weight, eps), scores, ids
    parts = tgemm.mm(x, weight[n_pre:], otype=torch.float32)
    scores, ids = biased_grouped_topk_split(parts, bias, top_k, multiplier, route_scale)
    h = tgemm.mm(x, weight[:n_pre], otype=torch.bfloat16)
    return rms_norm(h, norm_weight, eps), scores, ids


def _muse_router_preproj_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    top_k: int,
    multiplier: float,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    return (
        x.new_empty((rows, norm_weight.shape[0]), dtype=torch.bfloat16),
        x.new_empty((rows, top_k), dtype=torch.float32),
        x.new_empty((rows, top_k), dtype=torch.int32),
    )


muse_router_preproj_op = direct_register_custom_op(
    op_name="muse_router_preproj",
    op_func=muse_router_preproj,
    mutates_args=[],
    fake_impl=_muse_router_preproj_fake,
)
