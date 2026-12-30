# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decode / verify router GEMM + route in two launches, deterministic (gfx950, Muse-Spark-Open, 256 experts, hidden 8192, top-8).

Shipped path (rows <= MAX_ROWS):   x.float() + hipBLASLt fp32 GEMM + split-K reduce + fused routing   (4 graph nodes)
                                    ->  Triton split-K partial GEMM over the hi/lo bf16 split of the fp32 router weight (skip_reduce, plain stores)
                                        + one FlyDSL route kernel that sums the partials in a fixed order and routes   (2 graph nodes)
  w = hi + lo,  hi = bf16(w), lo = bf16(w - hi):  the weight is represented to ~2^-17 (relative), x is bf16 (exact), accumulation is fp32.
  Relative logit error vs an fp64 reference ~2.5e-6 (the shipped fp32 GEMM: ~2e-7).  No atomics anywhere: every rank and every run gets bit-identical logits,
  which the replicated router needs (the experts of a token are picked independently on every rank).
Rows above MAX_ROWS (prefill) take the original path untouched.  No environment variable is read.
"""

import torch

from atom.models.muse_spark.fixed_fp8 import FP8_ROWS_MAX
from atom.utils.custom_register import direct_register_custom_op

HIDDEN = 8192
EXPERTS = 256
MAX_ROWS = FP8_ROWS_MAX


# row bucket (graph row counts 8, 16, 32, 64, 104..128) -> Triton split-K partial-GEMM config; swept on gfx950, cold weights, real decode row counts.
# NUM_KSPLIT partials are written with plain stores; SPLITK_BLOCK_SIZE = K / NUM_KSPLIT.
def _cfg(bm, bn, bk, ks, nw, ns, wpe, gm, cm):
    return {
        "BLOCK_SIZE_M": bm,
        "BLOCK_SIZE_N": bn,
        "BLOCK_SIZE_K": bk,
        "GROUP_SIZE_M": gm,
        "NUM_KSPLIT": ks,
        "num_warps": nw,
        "num_stages": ns,
        "waves_per_eu": wpe,
        "matrix_instr_nonkdim": 16,
        "cache_modifier": cm,
        "SPLITK_BLOCK_SIZE": ((HIDDEN // ks + bk - 1) // bk) * bk,
    }


_CFG = {
    8: _cfg(32, 32, 256, 8, 8, 3, 0, 4, None),
    16: _cfg(16, 16, 128, 8, 4, 3, 2, 1, ".cg"),
    32: _cfg(
        32, 32, 128, 8, 4, 4, 0, 1, None
    ),  # 17..32 rows: .cg off + 2x BLOCK_N + 4 stages, bitwise
    64: _cfg(32, 32, 256, 8, 8, 3, 0, 4, None),
    128: _cfg(64, 32, 256, 8, 8, 3, 2, 4, None),
}


# 129..256 rows reuse the 128-row config: same split-K shape, M is a launch argument.
# 257..512 rows use the same config; M is only a launch argument of the same Triton kernel.
_CFG[256] = _CFG[128]
_CFG[512] = _CFG[128]


def _bucket(rows: int) -> int:
    for b in (8, 16, 32, 64, 128, 256, 512):
        if rows <= b:
            return b
    return 512


def split_weight(w: torch.Tensor) -> torch.Tensor:
    """fp32 [256, 8192] -> bf16 [512, 8192]: rows 0..255 = hi, rows 256..511 = lo."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    return torch.cat((hi, lo), 0).contiguous()


def partials(x: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    cfg = dict(_CFG[_bucket(x.shape[0])])
    return gemm_a16w16(x, w2, None, torch.float32, None, cfg, None, True)


# Rows a workgroup of the route kernel takes (one wave a row, so the grid is the row count): 1 is preferred
# at up to 32 rows; longer row counts keep the 4-row workgroup the kernel was tuned with.
ROUTE_WPB_SMALL = 1
ROUTE_WPB_SMALL_MAX_ROWS = 32


def _route_launch(
    partials_or_merged: torch.Tensor, bias: torch.Tensor, *, merged: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """One launch of the route kernel over either the router GEMM's split-K
    partials ``[ks, rows, 512]`` or the merged FP32 GEMM output ``[rows, 4608]``
    (``merged=True``; router hi 4096..4351, lo 4352..4607 read straight from the
    strided row).  Both run the same scaled-sigmoid, bias selection, lowest-expert
    tie break and renormalisation; no atomics, bit-identical across runs and ranks."""
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg
    from aiter.ops.flydsl.kernels.topk.topk_launch import _launcher_on

    from atom.models.muse_spark.g1_route_kernel import (
        MERGED_COLS,
        WAVES_PER_BLOCK,
        build_g1_route_module,
    )

    if merged:
        ks, rows = 1, partials_or_merged.shape[0]
        assert (
            partials_or_merged.dim() == 2 and partials_or_merged.shape[1] == MERGED_COLS
        )
    else:
        rows, ks = partials_or_merged.shape[1], partials_or_merged.shape[0]
        assert (
            partials_or_merged.dim() == 3 and partials_or_merged.shape[2] == 2 * EXPERTS
        )
    assert (
        partials_or_merged.dtype == torch.float32 and partials_or_merged.is_contiguous()
    )
    assert (
        bias.dtype == torch.float32
        and bias.shape == (EXPERTS,)
        and bias.is_contiguous()
    )
    weights = torch.empty(
        (rows, 8), dtype=torch.float32, device=partials_or_merged.device
    )
    ids = torch.empty((rows, 8), dtype=torch.int32, device=partials_or_merged.device)
    if rows == 0:
        return weights, ids
    device = partials_or_merged.device.index
    if torch._C._cuda_getDevice() != device:
        with torch.cuda.device(device):
            return _route_launch(partials_or_merged, bias, merged=merged)
    wpb = (
        ROUTE_WPB_SMALL
        if not merged and rows <= ROUTE_WPB_SMALL_MAX_ROWS
        else WAVES_PER_BLOCK
    )
    exe = _launcher_on(build_g1_route_module(ks, wpb, merged), device)
    _run_compiled(
        exe,
        partials_or_merged.data_ptr(),
        bias.data_ptr(),
        weights.data_ptr(),
        ids.data_ptr(),
        rows,
        current_stream_arg(partials_or_merged.device),
    )
    return weights, ids


def route_merged(merged: torch.Tensor, bias: torch.Tensor):
    """Route from the merged FP32 GEMM output ``merged [rows, 4608]`` (pre-expert columns
    0..4095, router hi 4096..4351, router lo 4352..4607)."""
    return _route_launch(merged, bias, merged=True)


def _route_partials(p: torch.Tensor, bias: torch.Tensor):
    return _route_launch(p, bias, merged=False)


def _route_impl(
    x: torch.Tensor, w2: torch.Tensor, w32: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    if (
        rows == 0
        or rows > MAX_ROWS
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        # original path: fp32 GEMM + reference route (prefill, odd inputs)
        from atom.models.muse_spark.k2_ops import _route_impl as k2_route

        return k2_route(torch.nn.functional.linear(x.float(), w32), bias)
    p = partials(x, w2)
    if p.dim() == 2:  # a config with NUM_KSPLIT == 1 returns [M, N]
        p = p.unsqueeze(0)
    return _route_partials(p, bias)


def _route_fake(
    x: torch.Tensor, w2: torch.Tensor, w32: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    return (
        torch.empty((rows, 8), dtype=torch.float32, device=x.device),
        torch.empty((rows, 8), dtype=torch.int32, device=x.device),
    )


muse_g1_route = direct_register_custom_op("muse_g1_route", _route_impl, [], _route_fake)
