# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An MoE layer routed by its router weight (`FusedMoE.forward(...,
router_weight=...)`) under DP attention, with EP all2all dispatch or a TP MoE
behind the DP gather. Every path routes the rows of the rank that owns them
before any gather or dispatch (`forward_impl_graph`), so there, as on one DP
rank, the router GEMM and the top-k are aiter's one `router_topk_gating` call
(one launch where aiter fuses them) and no router GEMM of ATOM's own runs
first. CPU only: the aiter calls and the process groups are stand-ins."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

LOCAL_ROWS, PEER_ROWS, HIDDEN, EXPERTS, TOP_K = 4, 3, 8, 16, 2


def _mxfp4_layer(moe, *, dp_size, all2all):
    """A MiniMax-M3-like layer: MXFP4 experts on a biased sigmoid top-k; the
    real `forward_impl`, `forward_impl_graph` and `select_experts` run."""
    method = moe.Mxfp4MoEMethod.__new__(moe.Mxfp4MoEMethod)
    method.use_flydsl_herd = False
    method.routed_rows_wire = None
    layer = SimpleNamespace(
        quant_method=method,
        sp_mega_moe=None,
        dp_size=dp_size,
        moe_parallel_config=SimpleNamespace(
            use_all2all_kernels=all2all, dp_logical_ratio=1
        ),
        expert_layout=SimpleNamespace(
            mode=None, num_routed=EXPERTS, uses_all2all_fusion=False
        ),
        use_grouped_topk=False,
        top_k=TOP_K,
        renormalize=True,
        topk_group=None,
        num_expert_group=None,
        custom_routing_function=None,
        scoring_func="sigmoid",
        e_score_correction_bias=torch.zeros(EXPERTS),
        num_fused_shared_experts=0,
        shared_expert_scoring_func=None,
        routed_scaling_factor=1.0,
        reduce_results=False,
        tp_size=1,
        ep_size=dp_size,
    )
    layer.forward_impl_graph = lambda *a, **k: moe.FusedMoE.forward_impl_graph(
        layer, *a, **k
    )
    return layer


@pytest.fixture
def dp_run(monkeypatch, atom_modules):
    """The aiter routing call, the DP collectives and the experts recorded in
    the order they run; `run(dp_size, all2all)` is `forward_impl` on the rank's
    rows, routed by a router weight."""
    moe = atom_modules.moe
    log, calls = [], {}
    valid_rows = torch.tensor([LOCAL_ROWS], dtype=torch.int32)

    def router_topk_gating(topk_weights, topk_ids, x, router_weight, *a, **kw):
        log.append("route")
        calls["route"] = (x, router_weight, kw)
        topk_weights.copy_(torch.rand_like(topk_weights))
        topk_ids.copy_(torch.randint_like(topk_ids, EXPERTS))
        calls["routing"] = (topk_weights, topk_ids)

    def unfused(*a, **k):
        raise AssertionError("the router GEMM ran apart from the top-k")

    def gather(rows, dp_eager_mode, ctx, dp_group):
        log.append("gather")
        calls["gather"] = rows
        fills = (0.0, 0.0, -1)  # a peer's hidden, weights, ids
        out = tuple(
            torch.cat([t, t.new_full((PEER_ROWS, *t.shape[1:]), f)])
            for t, f in zip(rows, fills)
        )
        return out, rows[0].shape[0], None

    def scatter(x, local_tokens):
        log.append("scatter")
        return x[:local_tokens]

    def run_experts(hidden_states, topk_weights, topk_ids, *a, **kw):
        log.append("experts")
        calls["experts"] = (hidden_states, topk_weights, topk_ids)
        return hidden_states.clone()

    monkeypatch.setattr(moe, "router_topk_gating", router_topk_gating)
    monkeypatch.setattr(moe, "router_gemm", unfused)
    monkeypatch.setattr(moe, "topk_gating", unfused)
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda rows: valid_rows)
    monkeypatch.setattr(moe, "dp_gather_routed_rows", gather)
    monkeypatch.setattr(moe, "reduce_scatter_with_unpadding", scatter)
    monkeypatch.setattr(
        moe,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(running_tokens_are_unified=True)
        ),
    )
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=True),
    )

    def run(dp_size, all2all):
        monkeypatch.setattr(
            moe, "get_dp_group", lambda: SimpleNamespace(world_size=dp_size)
        )
        layer = _mxfp4_layer(moe, dp_size=dp_size, all2all=all2all)
        layer._run_experts = MagicMock(side_effect=run_experts)
        x = torch.randn(LOCAL_ROWS, HIDDEN)
        router_weight = torch.randn(EXPERTS, HIDDEN)
        out = moe.FusedMoE.forward_impl(layer, x, None, router_weight=router_weight)
        return x, router_weight, out

    return SimpleNamespace(run=run, log=log, calls=calls, valid_rows=valid_rows)


@pytest.mark.parametrize(
    "dp_size,all2all,order",
    [
        (1, False, ["route", "experts"]),
        (4, True, ["route", "experts"]),
        (4, False, ["route", "gather", "experts", "scatter"]),
    ],
    ids=["dp1", "dp4-ep-all2all", "dp4-tp-gather"],
)
def test_each_dp_path_routes_its_own_rows_through_aiters_router_topk(
    dp_run, dp_size, all2all, order
):
    x, router_weight, out = dp_run.run(dp_size, all2all)

    assert dp_run.log == order
    routed_x, routed_by, kw = dp_run.calls["route"]
    # This rank's rows, before any gather, their pad rows masked by its count.
    assert routed_x is x and routed_by is router_weight
    assert kw["score_func"] == "sigmoid"
    assert kw["num_valid_rows"] is dp_run.valid_rows
    topk_weights, topk_ids = dp_run.calls["routing"]
    assert topk_weights.shape == topk_ids.shape == (LOCAL_ROWS, TOP_K)
    assert out.shape == x.shape


def test_the_dp_gather_moves_the_routing_not_the_router_logits(dp_run):
    """DP attention + TP MoE: the gather carries this rank's rows with the
    routing aiter's call wrote, and the experts run the gathered rows."""
    x, _, _ = dp_run.run(4, all2all=False)

    topk_weights, topk_ids = dp_run.calls["routing"]
    sent = dp_run.calls["gather"]
    assert len(sent) == 3
    assert sent[0] is x and sent[1] is topk_weights and sent[2] is topk_ids
    hidden, weights, ids = dp_run.calls["experts"]
    assert hidden.shape[0] == weights.shape[0] == ids.shape[0]
    assert hidden.shape[0] == LOCAL_ROWS + PEER_ROWS
    assert torch.equal(weights[:LOCAL_ROWS], topk_weights)
    assert torch.equal(ids[:LOCAL_ROWS], topk_ids)


def test_ep_dispatch_hands_the_experts_this_ranks_rows_and_routing(dp_run):
    """DP attention + EP all2all: no DP gather; the experts (whose dispatch
    moves the rows) get this rank's rows and the routing aiter's call wrote."""
    x, _, _ = dp_run.run(4, all2all=True)

    topk_weights, topk_ids = dp_run.calls["routing"]
    hidden, weights, ids = dp_run.calls["experts"]
    assert hidden is x and weights is topk_weights and ids is topk_ids
