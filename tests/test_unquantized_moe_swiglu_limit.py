# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 routed experts apply their layer's SwiGLU clamp (DeepSeek-V4's
`swiglu_limit`), on aiter's fused_moe and on a modular kernel alike."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def moe():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.moe")


def _apply(moe, monkeypatch, layer, modular):
    seen = {}

    def record(**kwargs):
        seen.update(kwargs)
        return kwargs["hidden_states"]

    method = moe.UnquantizedFusedMoEMethod(
        SimpleNamespace(in_dtype=torch.bfloat16, hidden_dim=8)
    )
    if modular:
        method.fused_experts = record
    else:
        method.fused_experts = None
        monkeypatch.setattr(moe, "fused_moe", record)
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    method.apply(layer, x, torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32))
    return seen


@pytest.mark.parametrize("modular", [False, True])
@pytest.mark.parametrize("limit", [None, 10.0])
def test_the_layer_clamp_reaches_the_kernel(moe, monkeypatch, modular, limit):
    layer = SimpleNamespace(w13_weight=None, w2_weight=None, expert_mask=None)
    if limit is not None:
        layer.swiglu_limit = limit
    seen = _apply(moe, monkeypatch, layer, modular)
    clamp = seen["moe_extra_args"]["swiglu_limit"] if modular else seen["swiglu_limit"]
    assert clamp == (0.0 if limit is None else limit)
