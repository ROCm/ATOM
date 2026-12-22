# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Group32 MXFP8, one fixed K order for all physical M. All per-token inputs are local."""

# import order kept as in the measured runs (I001)
from functools import lru_cache  # noqa: I001
from decode_map import KERNELS
import torch
from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import (
    pick_bmm_kernel_name,
    parse_bmm_kernel_name,
    bmm_kernel_name,
    bmm_config_runs,
    run_bmm_a8w8_mxfp8_gfx950,
)


@lru_cache(None)
def dispatch(g, n, k):
    scale = {
        "x_scale_k": 32,
        "w_scale_n": 32,
        "w_scale_k": 32,
        "x_scale_transposed": False,
    }
    for tier in (2048, 512, 256, 128, 16):
        try:
            cfg = parse_bmm_kernel_name(pick_bmm_kernel_name(g, tier, n, k))
        except ValueError:
            continue
        cfg.update(splits=1, xcd_swizzle=0)
        if cfg["tile_n"] % 32 == 0 and bmm_config_runs(g, n, k, scale, cfg):
            return bmm_kernel_name(**cfg)
    raise ValueError((g, n, k))


def multiply(x, w, s, sw, quant=False):
    m, g, k = x.shape
    n = w.shape[1]
    assert (
        m
        and w.shape == (g, n, k)
        and s.shape == (m, g, k // 32)
        and sw.shape == (g, n // 32, k // 32)
    )
    assert w.dtype == x.dtype == torch.float8_e4m3fn and w.is_contiguous()
    if s.dtype == torch.uint8:
        s = s.view(torch.float8_e8m0fnu)
    if sw.dtype == torch.uint8:
        sw = sw.view(torch.float8_e8m0fnu)
    assert s.dtype == sw.dtype == torch.float8_e8m0fnu
    y = x.new_empty((m, g, n), dtype=x.dtype if quant else torch.bfloat16)
    sy = s.new_empty((m, g * n // 32)) if quant else None
    run_bmm_a8w8_mxfp8_gfx950(
        x.contiguous(),
        w,
        s.contiguous(),
        sw.contiguous(),
        y,
        kernel_name=(
            KERNELS.get((n, k), dispatch(g, n, k))
            if g == 1 and m <= 512
            else dispatch(g, n, k)
        ),
        y_scale_out=sy,
    )
    return (y.reshape(m, -1), sy) if quant else y


def project(gemm, x, w, s, sw):
    return multiply(x[:, None, :], w[None], s[:, None, :], sw[None])[:, 0, :]


def fused(gemm, x, w, s, sw):
    return multiply(x, w, s, sw, True)


def fixed_grouped(x, w, s, ws, dtype=torch.bfloat16):
    assert dtype == torch.bfloat16
    return multiply(x, w, s, ws)
