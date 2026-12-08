# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which MLPs take the fused SwiGLU-OAI + MXFP8 kernel (CPU), and on a GPU the
split route under torch.compile and the fused kernel against it (gfx1250,
gfx950)."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

ARGS = (1.702, 1.0, 7.0)  # MiniMax-M3's alpha, beta, limit


@pytest.fixture(scope="module")
def swiglu_oai():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.swiglu_oai")


@pytest.mark.parametrize(
    ("gfx", "tp", "group_rows", "fp8_weight", "runs_bf16", "expected"),
    [
        ("gfx1250", 8, 1, True, False, True),  # native MXFP8 1x32 down_proj
        ("gfx950", 4, 1, True, False, True),  # the measured TP size
        ("gfx950", 8, 1, True, False, False),  # e.g. MiniMax-M3 TP8: not served
        ("gfx950", 1, 1, True, False, False),
        ("gfx942", 4, 1, True, False, False),  # another arch
        ("gfx1250", 4, None, True, False, False),  # not a native group32 source
        ("gfx1250", 4, 32, True, False, False),  # 32x32 weight blocks
        ("gfx1250", 4, 1, False, False, False),  # W4A8: FP4 weight
        ("gfx1250", 4, 1, True, True, False),  # dequantized to BF16 at load
    ],
)
def test_fusion_needs_its_arch_and_a_native_mxfp8_down_proj(
    swiglu_oai, monkeypatch, gfx, tp, group_rows, fp8_weight, runs_bf16, expected
):
    monkeypatch.setattr(swiglu_oai, "get_gfx_runtime", lambda: gfx)
    monkeypatch.setattr(swiglu_oai, "get_tensor_model_parallel_world_size", lambda: tp)
    down_proj = SimpleNamespace(
        native_a8_group_rows=group_rows,
        params_dtype=swiglu_oai.FP8_DTYPE if fp8_weight else torch.float4_e2m1fn_x2,
        runs_bf16=runs_bf16,
    )
    assert swiglu_oai.swiglu_oai_mxfp8_fusable(down_proj) == expected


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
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
