# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def moe_mod():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.moe")


def _layer(scoring_func, num_fused_shared_experts):
    return SimpleNamespace(
        use_grouped_topk=False,
        top_k=4,
        renormalize=True,
        topk_group=None,
        num_expert_group=None,
        custom_routing_function=None,
        scoring_func=scoring_func,
        e_score_correction_bias=None,
        shared_expert_scoring_func=None,
        routed_scaling_factor=2.0,
        num_fused_shared_experts=num_fused_shared_experts,
    )


@pytest.mark.parametrize(
    "scoring_func, fused, scale",
    [
        # MiniMax-M3 scales outside MoE only when the shared expert is not fused.
        ("sigmoid", 0, 1.0),
        ("sigmoid", 1, 2.0),
        # DeepSeek-V4 always folds it into routing.
        ("sqrtsoftplus", 0, 2.0),
        ("sqrtsoftplus", 1, 2.0),
    ],
)
def test_dispatch_fused_shared_expert_folds_the_routed_scale(
    monkeypatch, moe_mod, scoring_func, fused, scale
):
    """An all2all layout appends the shared column after routing: routing gets
    no shared column but still folds the routed scale (ROCm/aiter#8734)."""
    seen = []
    monkeypatch.setattr(moe_mod, "pass_scheduled_tokens_gpu", lambda rows: None)
    monkeypatch.setattr(
        moe_mod, "topk_gating", lambda *args, **kwargs: seen.append(args[5])
    )
    logits = torch.zeros(3, 128)
    layer = _layer(scoring_func, fused)
    # As FusedMoE.__init__ decides it.
    layer.routing_folds_routed_scale = moe_mod.routing_folds_routed_scale(layer)
    moe_mod._select_logical(layer, logits, logits, 128, 0)
    assert seen == [scale]
