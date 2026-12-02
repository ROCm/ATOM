# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The fused SwiGLU-OAI + group32 MXFP8 kernel (gfx1250) against the split
route, and the split route under torch.compile (any GPU)."""

import pytest
import torch


def _on_gfx1250() -> bool:
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx1250"


requires_gfx1250 = pytest.mark.skipif(
    not _on_gfx1250(), reason="SwiGLU-OAI MXFP8 runs on gfx1250 only"
)

ARGS = (1.702, 1.0, 7.0)  # MiniMax-M3's alpha, beta, limit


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


def _assert_same_bytes(actual, expected) -> None:
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype and a.shape == e.shape and a.is_contiguous()
        assert torch.equal(a.view(torch.uint8), e.view(torch.uint8))


@requires_gfx1250
@pytest.mark.parametrize("intermediate", [768, 3072])  # TP4 shared / dense MLP
@pytest.mark.parametrize("rows", [1, 8, 96, 256])
def test_fused_bytes_equal_the_split_route(rows: int, intermediate: int) -> None:
    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.swiglu_oai import swiglu_oai_split, swiglu_oai_split_mxfp8

    gate_up = _gate_up(rows, intermediate)
    quantized, scale = swiglu_oai_split_mxfp8(gate_up, *ARGS)
    assert quantized.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (rows, intermediate // 32)
    expected = quantize_fp8(swiglu_oai_split(gate_up, *ARGS))
    _assert_same_bytes((quantized, scale), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_split_keeps_fp32_math_under_torch_compile() -> None:
    """Inductor passes a user Triton kernel's Python float arguments as FP64
    (eager Triton: FP32). The split kernel still computes in FP32, so inside a
    compiled model it writes the eager bytes, and on gfx1250 the fused kernel's
    bytes equal its quantization there too. 3M values: FP64 math moved about
    60 of them by one BF16 ulp."""
    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.swiglu_oai import swiglu_oai_split, swiglu_oai_split_mxfp8

    def split(gate_up: torch.Tensor) -> torch.Tensor:
        return swiglu_oai_split(gate_up, *ARGS)

    gate_up = _gate_up(4096, 768)
    compiled = torch.compile(split, dynamic=True)(gate_up)
    assert torch.equal(compiled.view(torch.int16), split(gate_up).view(torch.int16))
    if _on_gfx1250():
        fused = swiglu_oai_split_mxfp8(gate_up, *ARGS)
        _assert_same_bytes(fused, quantize_fp8(compiled))
