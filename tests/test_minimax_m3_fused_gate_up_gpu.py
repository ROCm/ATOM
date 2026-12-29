# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's gate/up GEMM with the activation in its epilogue (gfx1250, ATOM_MINIMAX_M3_FUSED_GATE_UP)
against the plain GEMM with ``swiglu_oai_split_mxfp8`` behind it, byte for byte: every tile it picks by step
size, ragged steps, a step too short for it, and gate/up values from far below the clamp to far above it.
"""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs the gfx1250 GEMM; needs a GPU", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the epilogue is gfx1250's", allow_module_level=True)

from aiter import gemm_a8w8_blockscale

from atom.model_ops.minimax_m3 import gate_up
from atom.model_ops.swiglu_oai import swiglu_oai_split_mxfp8

K = 6144


def codes(g, *shape):
    """Random E4M3 values, no NaN."""
    magnitude = torch.randint(0, 0x78, shape, generator=g, device="cuda")
    sign = torch.randint(0, 2, shape, generator=g, device="cuda") << 7
    return (magnitude | sign).to(torch.uint8).view(torch.float8_e4m3fn)


def exponents(g, low, *shape):
    e = torch.randint(low, low + 4, shape, generator=g, device="cuda")
    return e.to(torch.uint8).view(torch.float8_e8m0fnu)


@pytest.mark.parametrize("inner", [3072, 12288])
@pytest.mark.parametrize("scale", [104, 108, 113, 118])
@pytest.mark.parametrize("rows", [100, 1024, 1500, 2048, 3000, 4096, 6144, 8191])
def test_matches_two_launches(rows, scale, inner):
    g = torch.Generator(device="cuda").manual_seed(rows + scale)
    n = 2 * inner
    x, xs = codes(g, rows, K), exponents(g, 119, rows, K // 32)
    w, ws = codes(g, n, K), exponents(g, scale, n, K // 32)
    fused = gate_up._kernels().interleave_gate_up_blocks(w, ws)
    got, got_scale = gate_up.minimax_m3_gate_up_swiglu(x, xs, w, ws, *fused, 7.0)
    plain = gemm_a8w8_blockscale(
        x, w, xs, ws, dtype=torch.bfloat16, isBpreshuffled=True
    )
    want, want_scale = swiglu_oai_split_mxfp8(plain, 1.702, 1.0, 7.0)
    assert plain.isfinite().all()
    assert torch.equal(got_scale.view(torch.uint8), want_scale.view(torch.uint8))
    assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
