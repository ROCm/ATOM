# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which MiniMax-M3 MLPs take the fused SwiGLU-OAI + MXFP8 kernel (CPU).

``MiniMaxM3MLP`` resolves ``swiglu_oai_mxfp8_fusable(down_proj)`` once at
construction; every other MLP keeps the split path. The module is loaded
through ``atom_without_aiter`` so the non-GPU job runs this test."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def swiglu_oai():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.swiglu_oai")


@pytest.mark.parametrize(
    ("gfx", "group_rows", "fp8_weight", "runs_bf16", "expected"),
    [
        ("gfx1250", 1, True, False, True),  # native MXFP8 1x32 down_proj
        ("gfx950", 1, True, False, False),  # another arch
        ("gfx1250", None, True, False, False),  # not a native group32 source
        ("gfx1250", 32, True, False, False),  # 32x32 weight blocks
        ("gfx1250", 1, False, False, False),  # W4A8: FP4 weight
        ("gfx1250", 1, True, True, False),  # dequantized to BF16 at load
    ],
)
def test_fusion_needs_gfx1250_and_a_native_mxfp8_down_proj(
    swiglu_oai, monkeypatch, gfx, group_rows, fp8_weight, runs_bf16, expected
):
    monkeypatch.setattr(swiglu_oai, "get_gfx_runtime", lambda: gfx)
    down_proj = SimpleNamespace(
        native_a8_group_rows=group_rows,
        params_dtype=swiglu_oai.FP8_DTYPE if fp8_weight else torch.float4_e2m1fn_x2,
        runs_bf16=runs_bf16,
    )

    assert swiglu_oai.swiglu_oai_mxfp8_fusable(down_proj) == expected
