# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The fused router GEMM + top-k (aiter `flydsl_moe_router_topk`) under DP > 1: every MoE path routes the rows of the
rank that owns them before any gather or EP dispatch, so the fused router's `(topk_weights, topk_ids)` stand in for
`select_experts` on the DP path (`forward_impl_graph`) as on the local one. What only the local MXFP4 experts read
(the router-written MX rows, the per-group expert counts) is not asked for there. Launches are stubbed (CPU).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs

with atom_under_stubs() as _load:
    moe_ops = _load("atom.model_ops.moe")
FusedMoE = moe_ops.FusedMoE


def _router_moe(dp_size=4):
    return SimpleNamespace(
        quant_method=moe_ops.Mxfp4MoEMethod.__new__(moe_ops.Mxfp4MoEMethod),
        scoring_func="sigmoid",
        use_grouped_topk=False,
        custom_routing_function=None,
        num_fused_shared_experts=0,
        shared_expert_scoring_func=None,
        balance_router_logits=None,
        top_k=4,
        e_score_correction_bias=torch.zeros(128, dtype=torch.float32),
        renormalize=True,
        dp_size=dp_size,
        sp_mega_moe=None,
    )


@pytest.fixture
def fused_router(monkeypatch):
    """The aiter launch and its shape gate stubbed; the call's keyword arguments recorded."""
    calls = []

    def router(x, w, bias, top_k, split_k, **kw):
        calls.append({"split_k": split_k, **kw})
        rows = x.shape[0]
        return torch.ones(rows, top_k), torch.zeros(rows, top_k, dtype=torch.int32)

    monkeypatch.setattr(moe_ops, "_flydsl_moe_router_topk", router)
    monkeypatch.setattr(moe_ops, "_router_split_k", lambda *a: 8)
    monkeypatch.setattr(moe_ops, "pass_scheduled_tokens_gpu", lambda rows: None)
    return calls


def _dp(monkeypatch, world):
    monkeypatch.setattr(
        moe_ops, "get_dp_group", lambda: SimpleNamespace(world_size=world)
    )


@pytest.mark.parametrize("dp_size", [1, 4])
def test_the_fused_router_serves_any_dp_size(fused_router, dp_size):
    moe = _router_moe(dp_size)
    w = torch.zeros(128, 64, dtype=torch.bfloat16)
    assert FusedMoE.supports_fused_router(moe, w)
    moe.use_grouped_topk = (
        True  # a routing the kernel does not reproduce still keeps the pair
    )
    assert not FusedMoE.supports_fused_router(moe, w)


def test_under_dp_the_fused_routing_goes_to_the_experts_without_the_local_extras(
    fused_router, monkeypatch
):
    _dp(monkeypatch, 4)
    # the local-only extras are on, but the experts here run on gathered / EP-dispatched rows
    monkeypatch.setenv("ATOM_MINIMAX_M3_MOE_ROUTER_QUANT", "1")
    monkeypatch.setenv("ATOM_MINIMAX_M3_MOE_FRONT_COUNTS", "1")
    log = []
    moe = _router_moe()
    moe.forward_impl = MagicMock(
        side_effect=lambda *a, **k: (log.append("experts"), "out")[1]
    )
    x = torch.zeros(16, 64, dtype=torch.bfloat16)
    w = torch.zeros(128, 64, dtype=torch.bfloat16)

    with moe_ops.moe_after_router_hook(lambda: log.append("after router")):
        out = FusedMoE.forward_impl_fused_router(moe, x, w)

    assert out == "out"
    assert log == [
        "after router",
        "experts",
    ]  # ROUTED_FIRST: the shared MLP forks right after the router launch
    (call,) = fused_router
    assert (
        call["split_k"] == 8
        and call.get("group_counts") is None
        and "quant_rows" not in call
    )
    routing = moe.forward_impl.call_args.kwargs["routing"]
    assert routing[0].shape == (16, 4) and routing[1].shape == (16, 4)


@pytest.mark.parametrize("rows, fused", [(1, True), (2048, True), (2049, False)])
def test_a_longer_step_takes_the_gate_gemm_and_select_experts(
    fused_router, monkeypatch, rows, fused
):
    _dp(monkeypatch, 1)
    gate = MagicMock(return_value="logits")
    monkeypatch.setattr(moe_ops, "tgemm", SimpleNamespace(mm=gate))
    moe = _router_moe(1)
    moe.forward_impl = MagicMock(return_value="out")
    x = torch.zeros(rows, 64, dtype=torch.bfloat16)
    w = torch.zeros(128, 64, dtype=torch.bfloat16)

    assert FusedMoE.forward_impl_fused_router(moe, x, w) == "out"
    assert (len(fused_router), gate.call_count) == ((1, 0) if fused else (0, 1))
    if not fused:
        moe.forward_impl.assert_called_once_with(x, "logits")


def test_forward_impl_hands_the_routing_to_the_dp_path(monkeypatch):
    _dp(monkeypatch, 4)
    moe = SimpleNamespace(quant_method=object(), sp_mega_moe=None)
    moe.forward_impl_graph = MagicMock(return_value="out")
    x = torch.zeros(8, 64, dtype=torch.bfloat16)
    routing = (torch.ones(8, 4), torch.zeros(8, 4, dtype=torch.int32))

    assert FusedMoE.forward_impl(moe, x, None, routing=routing) == "out"
    moe.forward_impl_graph.assert_called_once_with(
        x, None, shared_add=None, shared_ready=None, routing=routing
    )


def test_the_dp_path_takes_the_precomputed_routing_for_select_experts():
    # DP attention + EP (mori all2all): no gather; the experts get this rank's rows and the given routing
    moe = SimpleNamespace(
        dp_size=4,
        gathers_dp_rows=False,
        moe_parallel_config=SimpleNamespace(use_all2all_kernels=True, pcp_merge=False),
        quant_method=SimpleNamespace(
            select_experts=MagicMock(side_effect=AssertionError("re-routed"))
        ),
        reduce_results=False,
        tp_size=1,
        ep_size=4,
    )
    moe._run_experts = MagicMock(return_value="out")
    x = torch.zeros(8, 64, dtype=torch.bfloat16)
    w, ids = torch.ones(8, 4), torch.zeros(8, 4, dtype=torch.int32)

    assert FusedMoE.forward_impl_graph(moe, x, None, routing=(w, ids)) == "out"
    args = moe._run_experts.call_args.args
    assert args[0] is x and args[1] is w and args[2] is ids
