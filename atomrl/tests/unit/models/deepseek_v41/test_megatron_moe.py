# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import dataclasses
import gc
import importlib.util
import shutil
import sys
import types
import weakref
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from atomrl.models.deepseek_v41 import ops
from atomrl.models.deepseek_v41.expert_replicas import (
    copy_table,
    expand_routing,
    plan_replicas,
)
from atomrl.models.deepseek_v41.megatron_moe import (
    MegatronMoE,
    megatron_ffn,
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


@pytest.mark.parametrize(
    "earlier", [False, True], ids=["fresh", "patched-by-earlier-version"]
)
def test_an_underflowing_score_leaves_the_patched_routers_gradients_finite(
    tmp_path, earlier
):
    """softplus is exactly 0 below about -104, where the gradient of a bare sqrt is NaN even for
    an expert that is not picked. Here on Megatron's functions, after the patches."""
    installed = pytest.importorskip(
        "megatron.core.transformer.moe.moe_utils", exc_type=ImportError
    )
    from atomrl.lumen.patches.source import dsv4

    root = Path(installed.__file__).parents[4]
    for name in (
        "models/gpt/gpt_model.py",
        "transformer/transformer_block.py",
        "transformer/transformer_config.py",
        "transformer/transformer_layer.py",
        "transformer/moe/moe_layer.py",
        "transformer/moe/moe_utils.py",
        "transformer/moe/router.py",
    ):
        path = tmp_path / "megatron/core" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "megatron/core" / name, path)
    path = tmp_path / "megatron/core/transformer/moe/moe_utils.py"

    def apply():
        dsv4.patch_moe_sqrtsoftplus(str(tmp_path))
        dsv4.patch_dsv4_hash_routing(str(tmp_path))
        return path.read_text()

    patched, clamp = apply(), ".clamp_min(torch.finfo(torch.float32).tiny)"
    assert patched.count(clamp) == 2
    if earlier:
        path.write_text(patched.replace(clamp, ""))
    assert apply() == patched
    spec = importlib.util.spec_from_file_location(installed.__name__, path)
    moe_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(moe_utils)

    logits = torch.tensor([[1.0, -200.0, 2.0, 0.5]], requires_grad=True)
    probs, picked = moe_utils.topk_routing_with_score_function(
        logits, 2, score_function="sqrtsoftplus", expert_bias=torch.zeros(4)
    )
    assert picked.tolist() == [[True, False, True, False]]
    _, scores = moe_utils.compute_routing_scores_for_aux_loss(
        logits, 2, score_function="sqrtsoftplus"
    )
    for out in (probs, scores):
        (grad,) = torch.autograd.grad(out[0, 0], logits)
        assert torch.isfinite(grad).all() and grad.any()


def test_unnormalized_topk_weights_are_refused():
    cfg = dataclasses.replace(_config((600,)), norm_topk_prob=False)
    with pytest.raises(ValueError, match="norm_topk_prob"):
        moe_config(cfg, ep=1)


@pytest.fixture
def plain_transformer_config(monkeypatch):
    """Megatron's TransformerConfig as a namespace of what it is given."""
    module = types.ModuleType("megatron.core.transformer.transformer_config")
    module.TransformerConfig = types.SimpleNamespace
    for name in ("megatron", "megatron.core", "megatron.core.transformer"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize("limit, clamp", [(10.0, 10.0), (0.0, None)])
def test_a_swiglu_limit_of_zero_is_no_clamp(plain_transformer_config, limit, clamp):
    """As in the reference; Megatron would clamp the experts' output to 0."""
    cfg = dataclasses.replace(_config((600,)), swiglu_limit=limit)

    assert moe_config(cfg, ep=1).activation_func_clamp_value == clamp


def test_the_experts_settings_reach_megatrons_config(plain_transformer_config):
    """Each changes what the experts compute; without a GPU nothing else compares them."""
    cfg = dataclasses.replace(
        _config((600,)),
        n_routed_experts=12,
        n_activated_experts=3,
        score_func="sigmoid",
        route_scale=2.5,
        moe_inter_dim=48,
    )

    built = moe_config(cfg, ep=4)

    want = {
        "hidden_size": cfg.dim,
        "num_moe_experts": 12,
        "moe_ffn_hidden_size": 48,
        "moe_shared_expert_intermediate_size": 48,
        "moe_router_topk": 3,
        "moe_router_score_function": "sigmoid",
        "moe_router_topk_scaling_factor": 2.5,
        "moe_router_enable_expert_bias": True,
        "moe_router_bias_update_rate": 0.0,
        "moe_router_pre_softmax": True,
        "moe_grouped_gemm": True,
        "gated_linear_unit": True,
        "activation_func": torch.nn.functional.silu,
        "activation_func_clamp_shared_expert": True,
        "expert_model_parallel_size": 4,
    }
    assert {name: getattr(built, name) for name in want} == want


def test_routes_need_a_router_built_for_replay(megatron_stand_ins):
    moe = MegatronMoE(_TransformerConfig(), layer_number=1)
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


class _Replay:
    """Megatron's `RouterReplay` as far as it concerns the selection: keeps what was picked,
    and lists every instance."""

    listed: ClassVar[list] = []

    def __init__(self):
        self.listed.append(self)

    def get_replay_topk(
        self, scores, topk, num_groups=None, group_topk=None, default_compute_topk=None
    ):
        values, self.picked = default_compute_topk(
            scores, topk, num_groups=num_groups, group_topk=group_topk
        )
        return values, self.picked


class _Router(nn.Module):
    """Selects as Megatron's `topk_routing_with_score_function` does."""

    def __init__(self, config, pg_collection, layer_number):
        super().__init__()
        self.n_experts, self.groups = config.num_moe_experts, config.group_topk
        self.router_replay = _Replay() if config.moe_enable_routing_replay else None

    def routing(self, logits):
        def default(scores, topk, num_groups=None, group_topk=None):
            return torch.topk(scores, k=topk, dim=1, sorted=torch.is_grad_enabled())

        if self.router_replay is None:
            picked = default(logits, 2)[1]
        else:
            picked = self.router_replay.get_replay_topk(
                logits, 2, None, self.groups, default
            )[1]
        routing_map = torch.zeros_like(logits, dtype=torch.bool).scatter(
            1, picked, True
        )
        return logits.softmax(-1) * routing_map, routing_map


class _Layer(nn.Module):
    """What `MegatronMoE.__init__` touches of Megatron's MoE layer, routing tied scores."""

    def __init__(self, config, layer_number, pg_collection):
        super().__init__()
        self.number, self.experts_built = layer_number, config.num_moe_experts
        self.router = _Router(config, pg_collection, layer_number)

    def route(self, hidden):
        return self.router.routing(hidden.new_zeros(len(hidden), self.router.n_experts))


@pytest.fixture
def megatron_stand_ins(monkeypatch):
    """The modules `MegatronMoE.__init__` imports, for EP rank 1 of 4, and a `torch.topk` that
    gives tied scores to the last experts."""

    def module(name, **members):
        m = types.ModuleType(name)
        vars(m).update(members)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    parallel_state = module(
        "megatron.core.parallel_state",
        get_expert_model_parallel_rank=lambda: 1,
        get_expert_model_parallel_world_size=lambda: 4,
    )
    for name in (
        "megatron",
        "megatron.core.models",
        "megatron.core.models.gpt",
        "megatron.core.transformer",
    ):
        module(name)
    module("megatron.core", parallel_state=parallel_state)
    module(
        "megatron.core.models.gpt.moe_module_specs",
        get_moe_module_spec=lambda **kw: kw,
    )
    module(
        "megatron.core.process_groups_config",
        ProcessGroupCollection=types.SimpleNamespace(
            use_mpu_process_groups=lambda: None
        ),
    )

    def build_module(spec, config, layer_number, pg_collection):
        assert spec == {
            "use_te": True,
            "num_experts": config.num_moe_experts,
            "moe_grouped_gemm": True,
        }
        return _Layer(config, layer_number, pg_collection)

    module("megatron.core.transformer.spec_utils", build_module=build_module)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(_Replay, "listed", [])
    topk = torch.topk

    def last_first(input, k, dim=-1, largest=True, sorted=True):
        values, indices = topk(input.flip(dim), k, dim=dim, largest=largest)
        return torch.return_types.topk((values, input.size(dim) - 1 - indices))

    monkeypatch.setattr(torch, "topk", last_first)


@dataclasses.dataclass
class _TransformerConfig:
    num_moe_experts: int = 8
    moe_enable_routing_replay: bool = False
    group_topk: int | None = None


@pytest.mark.parametrize("replay", [False, True])
def test_the_built_router_gives_tied_scores_to_the_lowest_experts(
    megatron_stand_ins, replay
):
    moe = MegatronMoE(
        _TransformerConfig(moe_enable_routing_replay=replay), layer_number=1
    )

    _, routing_map = moe.layer.route(torch.zeros(3, 4))

    assert routing_map.nonzero()[:, 1].tolist() == [0, 1] * 3
    assert (moe.ep_rank, moe.n_local, moe.hosted) == (1, 2, ())
    if replay:  # Megatron's own instance, which keeps the record
        assert type(moe.layer.router.router_replay) is _Replay
        assert moe.layer.router.router_replay.picked.tolist() == [[0, 1]] * 3


@pytest.mark.parametrize("replay", [False, True])
def test_the_router_leaves_torchs_topk_alone(megatron_stand_ins, monkeypatch, replay):
    """Anything else in the process may call it while a router routes."""
    moe = MegatronMoE(
        _TransformerConfig(moe_enable_routing_replay=replay), layer_number=1
    )
    installed, during = torch.topk, []
    is_grad_enabled = torch.is_grad_enabled
    monkeypatch.setattr(
        torch,
        "is_grad_enabled",
        lambda: during.append(torch.topk) or is_grad_enabled(),
    )

    moe.layer.route(torch.zeros(3, 4))

    assert during and all(topk is installed for topk in during)


@pytest.mark.parametrize("replay", [False, True])
def test_with_stable_topk_off_the_router_selects_as_megatron(
    megatron_stand_ins, monkeypatch, replay
):
    monkeypatch.setattr(ops, "STABLE_TOPK", False)
    moe = MegatronMoE(
        _TransformerConfig(moe_enable_routing_replay=replay), layer_number=1
    )

    _, routing_map = moe.layer.route(torch.zeros(3, 4))

    # the stand-in's, which are not the lowest
    picked = torch.topk(torch.zeros(3, 8), 2, dim=1)[1]
    assert picked.tolist() != [[0, 1]] * 3
    assert torch.equal(routing_map, torch.zeros(3, 8).scatter(1, picked, 1).bool())


def test_a_router_over_groups_of_experts_is_refused(megatron_stand_ins):
    moe = MegatronMoE(_TransformerConfig(group_topk=1), layer_number=1)
    with pytest.raises(NotImplementedError, match="not by group"):
        moe.layer.route(torch.zeros(3, 4))


def test_with_replicas_the_router_keeps_the_models_experts_and_the_layer_gets_the_physical(
    megatron_stand_ins,
):
    plan = plan_replicas([50, 1, 1, 1, 1, 1, 1, 1], ep=4, slots=1)
    moe = MegatronMoE(_TransformerConfig(), layer_number=1, replicas=plan)

    probs, routing_map = moe.layer.route(torch.zeros(9, 4))

    assert moe.layer.experts_built == plan.n_physical == 12
    assert moe.layer.router.n_experts == 8
    assert moe.hosted == plan.hosted[1] and moe.n_local == 2
    want = expand_routing(
        *_tied_routing(9), *copy_table(plan, device="cpu"), plan.n_physical
    )
    assert torch.equal(routing_map, want[0]) and torch.equal(probs, want[1])


def test_a_stages_layers_get_their_own_number_and_replica_plan(megatron_stand_ins):
    plan = plan_replicas([50, 1, 1, 1, 1, 1, 1, 1], ep=4, slots=1)
    ffn = megatron_ffn(_TransformerConfig(), {7: plan})

    plain, replicated = (ffn(types.SimpleNamespace(layer=i)) for i in (6, 7))

    assert (plain.layer.number, plain.layer.experts_built) == (7, 8)
    assert (replicated.layer.number, replicated.layer.experts_built) == (8, 12)
    assert plain.hosted == () and replicated.hosted == plan.hosted[1]


def test_a_layer_with_replicas_lists_one_replay_too(megatron_stand_ins):
    """Megatron and R3 match its list to the layers by position."""
    plan = plan_replicas([50, 1, 1, 1, 1, 1, 1, 1], ep=4, slots=1)
    ffn = megatron_ffn(_TransformerConfig(moe_enable_routing_replay=True), {7: plan})

    layers = [ffn(types.SimpleNamespace(layer=i)).layer for i in (6, 7, 8)]

    assert _Replay.listed == [layer.router.router_replay for layer in layers]


def _tied_routing(tokens):
    routing_map = torch.zeros(tokens, 8, dtype=torch.bool)
    routing_map[:, :2] = True
    return routing_map, routing_map / 8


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
