# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The split SwiGLU-OAI route under torch.compile, and on gfx1250 / gfx950 the
fused SwiGLU-OAI + MXFP8 kernel against it. Which MLPs take the fused kernel
is checked on the CPU in tests/model_ops/test_swiglu_oai.py."""

import pytest
import torch

ARGS = (1.702, 1.0, 7.0)  # MiniMax-M3's alpha, beta, limit


@pytest.fixture(scope="module")
def swiglu_oai():
    from atom.model_ops import swiglu_oai

    return swiglu_oai


def _gate_up(rows: int, intermediate: int) -> torch.Tensor:
    """Random rows; from 8 rows on, the first eight hold edge cases: zero,
    tiny, clipped, NaN and +-Inf activations."""
    torch.manual_seed(1702 + rows)
    gate_up = torch.randn(rows, 2 * intermediate, device="cuda") * 3
    gate, up = gate_up[:, :intermediate], gate_up[:, intermediate:]
    if rows >= 8:
        gate[0], up[0] = 0.0, 0.0
        gate[1], gate[6], gate[7] = -60.0, -51.5, -45.0
        gate[2], up[2] = 1e4, -1e4
        gate[3, ::7] = float("nan")
        gate[4, ::5] = float("-inf")
        up[5, ::3] = float("inf")
    return gate_up.to(torch.bfloat16)


@pytest.mark.parametrize("intermediate", [768, 3072])  # TP4 shared / dense MLP
@pytest.mark.parametrize("rows", [1, 8, 256, 4096])
def test_compiled_split_and_fused_bytes_equal_the_eager_split(
    swiglu_oai, rows, intermediate
):
    """Inductor passes a user Triton kernel's float arguments as FP64 (eager
    Triton: FP32); the split kernel still computes in FP32, so compiled it
    writes the eager bytes (FP64 math moved about 60 of 3M values by one BF16
    ulp). On gfx1250 and gfx950 the fused kernel writes the split route's MXFP8
    bytes."""
    from atom.model_ops.blockscale import quantize_fp8

    gate_up = _gate_up(rows, intermediate)
    split = swiglu_oai.swiglu_oai_split(gate_up, *ARGS)
    compiled = torch.compile(
        lambda x: swiglu_oai.swiglu_oai_split(x, *ARGS), dynamic=True
    )(gate_up)
    assert torch.equal(compiled.view(torch.int16), split.view(torch.int16))
    if swiglu_oai.get_gfx_runtime() in swiglu_oai._FUSED_ARCHS:
        fused = swiglu_oai.swiglu_oai_split_mxfp8(gate_up, *ARGS)
        for got, want in zip(fused, quantize_fp8(split)):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
