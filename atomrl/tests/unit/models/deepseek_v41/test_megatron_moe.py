# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import dataclasses
import gc
import sys
import types
import weakref

import pytest
import torch
from atomrl.models.deepseek_v41.expert_replicas import copy_table, plan_replicas
from atomrl.models.deepseek_v41.megatron_moe import (
    MegatronMoE,
    moe_config,
    moe_keys,
    moe_state_from_reference,
    plan_layers,
    reference_names,
)
from atomrl.models.deepseek_v41.model import MoE
from torch import nn

from tests.unit.models.deepseek_v41.test_model_vs_reference import _config


@pytest.fixture
def ffn():
    torch.manual_seed(0)
    moe = MoE(_config((600,)))
    with torch.no_grad():
        for p in moe.parameters():
            p.copy_(torch.randn_like(p))
    return moe.state_dict()


def test_each_ep_rank_takes_its_own_experts_with_gate_before_up(ffn):
    n = 8
    state = moe_state_from_reference(ffn, n_experts=n, ep_rank=1, ep_size=4)

    assert sorted(k for k in state if k.startswith("experts.")) == [
        "experts.linear_fc1.weight0",
        "experts.linear_fc1.weight1",
        "experts.linear_fc2.weight0",
        "experts.linear_fc2.weight1",
    ]
    for local, expert in ((0, 2), (1, 3)):
        fc1 = state[f"experts.linear_fc1.weight{local}"]
        gate, up = fc1.chunk(2)
        assert torch.equal(gate, ffn[f"experts.{expert}.w1.weight"])
        assert torch.equal(up, ffn[f"experts.{expert}.w3.weight"])
        assert torch.equal(
            state[f"experts.linear_fc2.weight{local}"],
            ffn[f"experts.{expert}.w2.weight"],
        )


def test_router_and_shared_expert_are_on_every_rank(ffn):
    state = moe_state_from_reference(ffn, n_experts=8, ep_rank=3, ep_size=4)

    assert torch.equal(state["router.weight"], ffn["gate.weight"])
    assert torch.equal(state["router.expert_bias"], ffn["gate.bias"])
    assert torch.equal(
        state["shared_experts.linear_fc1.weight"],
        torch.cat([ffn["shared_experts.w1.weight"], ffn["shared_experts.w3.weight"]]),
    )
    assert torch.equal(
        state["shared_experts.linear_fc2.weight"], ffn["shared_experts.w2.weight"]
    )


def test_experts_must_split_evenly(ffn):
    with pytest.raises(ValueError, match="do not split over EP 3"):
        moe_state_from_reference(ffn, n_experts=8, ep_rank=0, ep_size=3)


class _StashingLayer(nn.Module):
    """Keeps its last call's routing on the dispatcher, as Megatron's alltoall one does."""

    def __init__(self, dim):
        super().__init__()
        self.router = nn.Linear(dim, 4, bias=False)
        self.token_dispatcher = types.SimpleNamespace()

    def forward(self, hidden):
        probs = self.router(hidden).softmax(-1)
        d = self.token_dispatcher
        d.probs, d.routing_map = probs, probs > 0.25
        d.reversed_local_input_permutation_mapping = probs.argsort(-1)
        return hidden * probs.sum(-1, keepdim=True), None


def test_a_forward_keeps_nothing_of_its_graph_once_backward_is_done():
    """What a reentrant per-layer checkpoint relies on: the inputs of a layer's recompute (and
    their gradients) are freed with that layer's backward, not at its next forward."""
    moe = MegatronMoE.__new__(MegatronMoE)
    nn.Module.__init__(moe)
    moe.layer = _StashingLayer(8)
    x = torch.randn(1, 5, 8, requires_grad=True)
    gone = weakref.ref(x)

    moe(x).sum().backward()
    del x
    gc.collect()

    assert gone() is None


def test_routes_drive_the_routers_replay_for_that_call_only():
    """Megatron's router flattens its [s, b, d] input s-major; the routes come [b, s, k]."""
    pytest.importorskip("megatron.core", exc_type=ImportError)
    from megatron.core.transformer.moe.router_replay import (
        RouterReplay,
        RouterReplayAction,
    )

    seen = []

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = types.SimpleNamespace(router_replay=RouterReplay())
            self.token_dispatcher = types.SimpleNamespace()

        def forward(self, hidden):
            replay = self.router.router_replay
            target = replay.target_topk_idx
            seen.append(
                (
                    replay.router_replay_action,
                    None if target is None else target.clone(),
                )
            )
            return hidden, None

    moe = MegatronMoE.__new__(MegatronMoE)
    nn.Module.__init__(moe)
    moe.layer = Layer()
    routes = torch.arange(2 * 3 * 2, dtype=torch.int16).view(2, 3, 2)
    try:
        moe(torch.randn(2, 3, 4), routes)
        ((action, target),) = seen
        assert (
            action is RouterReplayAction.REPLAY_FORWARD and target.dtype == torch.int64
        )
        assert target.tolist() == [[0, 1], [6, 7], [2, 3], [8, 9], [4, 5], [10, 11]]
        replay = moe.layer.router.router_replay
        assert replay.router_replay_action is None and replay.target_topk_idx is None
        assert replay.replay_backward_list == []
        moe(torch.randn(2, 3, 4))
        assert seen[1][0] is None
    finally:
        RouterReplay.clear_global_router_replay_instances()


def test_unnormalized_topk_weights_are_refused():
    cfg = dataclasses.replace(_config((600,)), norm_topk_prob=False)
    with pytest.raises(ValueError, match="norm_topk_prob"):
        moe_config(cfg, ep=1)


@pytest.mark.parametrize("limit, clamp", [(10.0, 10.0), (0.0, None)])
def test_a_swiglu_limit_of_zero_is_no_clamp(monkeypatch, limit, clamp):
    """As in the reference; Megatron would clamp the experts' output to 0."""
    module = types.ModuleType("megatron.core.transformer.transformer_config")
    module.TransformerConfig = types.SimpleNamespace
    for name in ("megatron", "megatron.core", "megatron.core.transformer"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg = dataclasses.replace(_config((600,)), swiglu_limit=limit)

    assert moe_config(cfg, ep=1).activation_func_clamp_value == clamp


def test_routes_need_a_router_built_for_replay():
    moe = MegatronMoE.__new__(MegatronMoE)
    nn.Module.__init__(moe)
    moe.layer = _StashingLayer(4)
    moe.layer.router.router_replay = None
    with pytest.raises(RuntimeError, match="moe_enable_routing_replay"):
        moe(torch.randn(1, 2, 4), torch.zeros(1, 2, 6, dtype=torch.long))


def test_te_extra_state_has_no_source_and_another_ranks_expert_is_an_error():
    assert (
        reference_names("experts.linear_fc1._extra_state", ep_rank=0, n_local=2) == []
    )
    assert reference_names("experts.linear_fc2.weight1", ep_rank=3, n_local=2) == [
        "experts.7.w2.weight"
    ]
    with pytest.raises(KeyError, match="no reference counterpart"):
        reference_names("experts.linear_fc1.weight2", ep_rank=0, n_local=2)


def test_a_replica_slot_loads_the_expert_it_hosts():
    hosted = (5, 0)
    assert reference_names(
        "experts.linear_fc1.weight1", ep_rank=1, n_local=2, hosted=hosted
    ) == ["experts.3.w1.weight", "experts.3.w3.weight"]
    assert reference_names(
        "experts.linear_fc2.weight2", ep_rank=1, n_local=2, hosted=hosted
    ) == ["experts.5.w2.weight"]
    assert reference_names(
        "experts.linear_fc1.weight3", ep_rank=1, n_local=2, hosted=hosted
    ) == ["experts.0.w1.weight", "experts.0.w3.weight"]
    with pytest.raises(KeyError, match="no reference counterpart"):
        reference_names(
            "experts.linear_fc1.weight4", ep_rank=1, n_local=2, hosted=hosted
        )
    assert len([k for k in moe_keys(2, slots=2) if k.startswith("experts.")]) == 8


def test_only_the_uneven_layers_get_replicas():
    even = [10] * 16
    uneven = [10] * 16
    uneven[0] = 200
    plans = plan_layers({"3": even, "7": uneven}, ep=4, slots=1, min_imbalance=1.2)
    assert list(plans) == [7]
    assert plans[7].n_physical == 4 * (4 + 1)


def test_a_routing_reaches_the_dispatcher_over_the_replicas():
    counts = [50, 1, 1, 1, 1, 1, 1, 1]
    plan = plan_replicas(counts, ep=4, slots=1)
    probs = torch.rand(9, 8)
    routing_map = torch.zeros(9, 8, dtype=torch.bool)
    routing_map[:, 0] = True
    routing_map[torch.arange(9), 1 + torch.arange(9) % 7] = True
    probs = probs * routing_map
    moe = MegatronMoE.__new__(MegatronMoE)
    nn.Module.__init__(moe)
    table, n_copies = copy_table(plan)
    moe.register_buffer("_copy_table", table, persistent=False)
    moe.register_buffer("_n_copies", n_copies, persistent=False)
    moe._replicas = plan
    moe._route = lambda hidden, *args, **kwargs: (probs, routing_map)

    got_probs, got_map = moe._route_over_replicas(torch.zeros(9, 4))

    assert got_map.shape == (9, plan.n_physical) and got_probs.shape == (
        9,
        plan.n_physical,
    )
    assert torch.equal(got_map.sum(1), routing_map.sum(1))
    per_copy = got_map[:, plan.copies()[0]].sum(0)
    assert (
        len(per_copy) > 1
        and int(per_copy.sum()) == 9
        and int(per_copy.max() - per_copy.min()) <= 1
    )
