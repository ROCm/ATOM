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


def _layer(moe_mod, scoring_func, all2all):
    return SimpleNamespace(
        use_grouped_topk=False,
        select_experts=moe_mod.FusedMoE.select_experts,
        top_k=4,
        renormalize=True,
        topk_group=None,
        num_expert_group=None,
        custom_routing_function=None,
        scoring_func=scoring_func,
        e_score_correction_bias=None,
        shared_expert_scoring_func=None,
        routed_scaling_factor=2.0,
        # Only the all2all layouts here fuse the shared expert: LEGACY_AITER's
        # prefilled column is tested on GPU.
        num_fused_shared_experts=int(all2all),
        expert_layout=SimpleNamespace(num_routed=128, uses_all2all_fusion=all2all),
    )


@pytest.mark.parametrize(
    "scoring_func, all2all, scale",
    [
        # MiniMax-M3 scales outside MoE only when the shared expert is not fused.
        ("sigmoid", False, 1.0),
        ("sigmoid", True, 2.0),
        # DeepSeek-V4 always folds it into routing.
        ("sqrtsoftplus", False, 2.0),
        ("sqrtsoftplus", True, 2.0),
    ],
)
def test_dispatch_fused_shared_expert_folds_the_routed_scale(
    monkeypatch, moe_mod, scoring_func, all2all, scale
):
    """An all2all layout appends the shared column after routing: routing gets
    no shared column but still folds the routed scale."""
    seen = []
    monkeypatch.setattr(moe_mod, "pass_scheduled_tokens_gpu", lambda rows: None)
    monkeypatch.setattr(
        moe_mod,
        "topk_gating",
        lambda *args, **kwargs: seen.append((args[0].shape[1], args[5])),
    )
    logits = torch.zeros(3, 128)
    layer = _layer(moe_mod, scoring_func, all2all)
    # As FusedMoE.__init__ decides it.
    layer.routing_folds_routed_scale = moe_mod.routing_folds_routed_scale(layer)
    method = object.__new__(moe_mod.Mxfp4MoEMethod)
    method.use_flydsl_herd = False
    moe_mod.Mxfp4MoEMethod.select_experts(method, layer, logits, logits)
    # Routed columns only: the dispatch appends the shared one.
    assert seen == [(4, scale)]


def test_all2all_route_differs_only_by_the_fold(monkeypatch, moe_mod):
    """`_select_logical_all2all` is `_select_logical` with no shared column
    plus the fold flag; every other route passes no extra argument."""
    calls = []
    monkeypatch.setattr(
        moe_mod.FusedMoE, "select_experts", lambda **kwargs: calls.append(kwargs)
    )
    logits = torch.zeros(3, 128)
    layer = _layer(moe_mod, "sigmoid", True)
    layer.routing_folds_routed_scale = moe_mod.routing_folds_routed_scale(layer)
    moe_mod._select_logical(layer, logits, logits, 128, 0)
    moe_mod._select_logical_all2all(layer, logits, logits, 128)
    plain, all2all = calls
    assert "grouped_topk_fn" not in plain
    assert "fold_routed_scale" not in plain
    assert all2all.pop("fold_routed_scale") is True
    assert all2all.keys() == plain.keys()
    for key, value in plain.items():
        assert all2all[key] is value, key
