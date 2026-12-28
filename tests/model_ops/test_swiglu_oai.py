# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which MLPs take the fused SwiGLU-OAI + MXFP8 kernel. The split route under
torch.compile and the fused kernel against it are in
tests/gpu/model_ops/test_swiglu_oai.py."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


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
