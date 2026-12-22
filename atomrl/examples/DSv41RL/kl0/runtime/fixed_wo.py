# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Apply the accepted M=128 FlyDSL dispatch to many row tiles without changing its split-K order."""

# import order kept as in the measured runs (I001)
import torch  # noqa: I001
from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950
from aiter.ops.quant import per_1x32_mx_quant_hip
from aiter import dtypes

KERNEL = "flydsl_bmm_mxfp8_mfma_t64x64x128_w4x2_nb5_sk4"


def fixed_grouped(x, w, s, ws, dtype=torch.bfloat16):
    m = len(x)
    assert (
        x.shape == (m, 2, 4096) and w.shape == (2, 1024, 4096) and m in range(1, 20481)
    )
    assert (
        dtype == torch.bfloat16 and s.shape == (m, 2, 128) and ws.shape == (2, 32, 128)
    )
    out = x.new_empty((m, 2, 1024), dtype=dtype)
    run_bmm_a8w8_mxfp8_gfx950(
        x.contiguous(),
        w,
        s.contiguous().view(torch.float8_e8m0fnu),
        ws.contiguous().view(torch.float8_e8m0fnu),
        out,
        kernel_name=KERNEL,
    )
    return out


def fused(gemm, x, w, s, sw):
    y = fixed_grouped(x, w, s, sw)
    return per_1x32_mx_quant_hip(
        y.view(len(x), 2048), quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
