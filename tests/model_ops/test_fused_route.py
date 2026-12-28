# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of where `FusedRoute` takes a layer's routing and where
`FusedMoE` uses it. The kernel itself: tests/gpu/model_ops/test_fused_route.py."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def fr_modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            module=load("atom.model_ops.deepseek_v41.fused_route"),
            moe=load("atom.model_ops.moe"),
        )


@pytest.fixture
def fr(fr_modules, monkeypatch):
    monkeypatch.setattr(fr_modules.module, "_is_gfx9", lambda: True)
    return fr_modules


def _layout(**overrides):
    layout = SimpleNamespace(
        uses_dispatch_remap=True,
        shared_is_routed=False,
        num_redundant=0,
        num_routed=384,
        num_routed_physical=384,
        routed_physical_per_rank=48,
    )
    for name, value in overrides.items():
        setattr(layout, name, value)
    return layout


def _layer(moe, **overrides):
    """A V4.1 main-model routed-expert layer as `FusedRoute` sees it."""
    layer = SimpleNamespace(
        quant_method=object.__new__(moe.Mxfp4MoEMethod),
        expert_layout=_layout(),
        scoring_func="sqrtsoftplus",
        renormalize=True,
        use_grouped_topk=False,
        balance_router_logits=None,
        apply_router_weight_on_input=False,
        top_k=6,
        num_fused_shared_experts=1,
        shared_dispatch_base=3 * 49 + 48,
        shared_expert_weight=0.4,
    )
    for name, value in overrides.items():
        setattr(layer, name, value)
    return layer


def _bias():
    return torch.zeros(384, dtype=torch.float32)


def test_takes_the_v41_main_model_layer(fr, monkeypatch):
    monkeypatch.setattr(fr.module, "_HAS_TRITON", True)
    layer = _layer(fr.moe)
    assert fr.module.unsupported_reason(layer) is None
    bias = _bias()
    route = fr.module.FusedRoute.for_layer(layer, bias, 2.5)
    assert route is not None and route.routed_scale == 2.5
    # The owner's bias, not one the layer holds (zeroed under --fake-eplb).
    assert route.bias is bias


def test_owner_without_a_bias_keeps_the_usual_path(fr, monkeypatch):
    monkeypatch.setattr(fr.module, "_HAS_TRITON", True)
    assert fr.module.FusedRoute.for_layer(_layer(fr.moe), None, 2.5) is None


def test_static_routing_shape_is_read_once(fr):
    """A step only launches: the padded widths and the dispatch layout are
    the layer's, read at construction."""
    route = fr.module.FusedRoute(_layer(fr.moe), _bias(), 1.5)
    assert (route.num_experts, route.experts_p2) == (384, 512)
    assert (route.top_k, route.num_shared, route.width, route.width_p2) == (6, 1, 7, 8)
    assert (route.routed_per_rank, route.shared_base, route.shared_weight) == (
        48,
        3 * 49 + 48,
        0.4,
    )
    no_shared = fr.module.FusedRoute(
        _layer(fr.moe, num_fused_shared_experts=0, expert_layout=_layout()),
        _bias(),
        1.5,
    )
    assert (no_shared.width, no_shared.width_p2) == (6, 8)
    assert (no_shared.routed_per_rank, no_shared.shared_base) == (1, 0)
    for n in (1, 2, 3, 6, 7, 8, 9, 384, 512, 513):
        p2 = fr.module._next_power_of_2(n)
        assert p2 >= n and p2 & (p2 - 1) == 0 and p2 // 2 < n


def test_takes_the_layer_without_a_shared_expert(fr, monkeypatch):
    """48 routed experts a rank, the shared expert run on its own: no
    dispatch remap, the routes stay physical."""
    monkeypatch.setattr(fr.module, "_HAS_TRITON", True)
    layer = _layer(
        fr.moe,
        num_fused_shared_experts=0,
        expert_layout=_layout(uses_dispatch_remap=False),
    )
    assert fr.module.unsupported_reason(layer) is None


def test_eplb_routed_shared_expert_keeps_the_usual_path(fr, monkeypatch):
    monkeypatch.setattr(fr.module, "_HAS_TRITON", True)
    layer = _layer(fr.moe, expert_layout=_layout(shared_is_routed=True))
    assert fr.module.unsupported_reason(layer) == "local replica or no shared"


def test_other_gpus_keep_the_usual_path(fr, monkeypatch):
    """aiter's tie order the kernel reproduces is its wave64 kernel's."""
    monkeypatch.setattr(fr.module, "_HAS_TRITON", True)
    monkeypatch.setattr(fr.module, "_is_gfx9", lambda: False)
    assert fr.module.unsupported_reason(_layer(fr.moe)) == "gfx9"


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"quant_method": object()}, "mxfp4 method"),
        (
            {"expert_layout": _layout(uses_dispatch_remap=False)},
            "local replica or no shared",
        ),
        ({"scoring_func": "sigmoid"}, "sqrtsoftplus"),
        ({"renormalize": False}, "renormalize"),
        ({"use_grouped_topk": True}, "no grouped top-k"),
        ({"balance_router_logits": torch.zeros(1)}, "no balance logits"),
        ({"apply_router_weight_on_input": True}, "no router weight on input"),
        ({"top_k": 8}, "width"),
    ],
)
def test_other_routings_keep_the_usual_path(fr, monkeypatch, overrides, reason):
    monkeypatch.setattr(fr.module, "_HAS_TRITON", True)
    layer = _layer(fr.moe, **overrides)
    assert fr.module.unsupported_reason(layer) == reason
    assert fr.module.FusedRoute.for_layer(layer, _bias(), 1.5) is None


def test_redundant_experts_and_widths_keep_the_usual_path(fr, monkeypatch):
    monkeypatch.setattr(fr.module, "_HAS_TRITON", True)
    redundant = _layer(fr.moe, expert_layout=_layout(num_redundant=8))
    assert fr.module.unsupported_reason(redundant) == "no redundant experts"
    for experts in (32, 256, 512):
        layer = _layer(fr.moe, expert_layout=_layout(num_routed=experts))
        assert fr.module.unsupported_reason(layer) == "experts"


def test_no_triton_keeps_the_usual_path(fr, monkeypatch):
    monkeypatch.setattr(fr.module, "_HAS_TRITON", False)
    assert fr.module.unsupported_reason(_layer(fr.moe)) == "triton"


def test_steps_it_does_not_take_return_none(fr):
    """CPU logits (any host step), image rows, other widths: the usual path."""
    layer = _layer(fr.moe)
    route = fr.module.FusedRoute(layer, _bias(), 1.5)
    assert route(torch.zeros(4, 384, dtype=torch.bfloat16)) is None
    assert not fr.module.FusedRoute(layer, _bias(), 1.5, applies=lambda: False).runs(
        torch.zeros(4, 384, dtype=torch.bfloat16)
    )
    assert not route.runs(torch.zeros(fr.module.MAX_ROWS + 1, 384))
    assert not route.runs(torch.zeros(4, 256))


def _moe_layer(fused_route, select=None):
    weights, ids = torch.ones(2, 6), torch.zeros(2, 6, dtype=torch.int32)
    method = SimpleNamespace(
        select_experts=MagicMock(
            return_value=(weights, ids) if select is None else select
        )
    )
    return SimpleNamespace(quant_method=method, fused_route=fused_route), (weights, ids)


def test_route_places_where_fused_route_takes_the_step(fr):
    placed = (torch.ones(2, 7), torch.zeros(2, 7, dtype=torch.int32))
    fused = MagicMock(return_value=placed)
    layer, _ = _moe_layer(fused)
    logits = torch.zeros(2, 384)
    w, ids, is_placed = fr.moe.FusedMoE._route(layer, None, logits, True)
    assert is_placed and w is placed[0] and ids is placed[1]
    fused.assert_called_once_with(logits)
    layer.quant_method.select_experts.assert_not_called()


@pytest.mark.parametrize("may_place, fused", [(False, True), (True, False)])
def test_route_selects_where_rows_move_or_no_fused_route(fr, may_place, fused):
    """A gather before the experts (`may_place` False) never takes the fused
    routes; a step `FusedRoute` refuses (None) routes the usual way."""
    fused_route = MagicMock(return_value=None) if fused else None
    layer, routes = _moe_layer(fused_route)
    if not may_place:
        layer.fused_route = MagicMock(side_effect=AssertionError("fused"))
    x, logits = torch.zeros(2, 8), torch.zeros(2, 384)
    w, ids, is_placed = fr.moe.FusedMoE._route(layer, x, logits, may_place)
    assert not is_placed and w is routes[0] and ids is routes[1]
    layer.quant_method.select_experts.assert_called_once_with(layer, x, logits)


def test_fused_moe_has_no_fused_route_by_default(fr):
    assert fr.moe.FusedMoE.fused_route is None


# --- forward_impl / forward_impl_graph wiring ------------------------------

ROWS = 4


class _Gathered(Exception):
    """Raised where the DP gather would start: the routes were chosen."""


def _forward_layer(
    fr,
    monkeypatch,
    *,
    dp_world=1,
    all2all=True,
    dp_attention=False,
    pcp_merge=False,
    dp_repeat=1,
):
    """A FusedMoE whose real forward_impl / forward_impl_graph / _route /
    _run_experts run, with a `fused_route` that takes every step; the quant
    method records what reaches it."""
    moe = fr.moe
    # FusedMoE is exposed through the repository's lazy plugin-mode decorator.
    layer = object.__new__(moe.FusedMoE.__mro__[1])
    torch.nn.Module.__init__(layer)
    logical = (torch.rand(ROWS, 6), torch.zeros(ROWS, 6, dtype=torch.int32))
    placed = (torch.rand(ROWS, 6), torch.ones(ROWS, 6, dtype=torch.int32))
    method = SimpleNamespace(
        routed_rows_wire=None,
        select_experts=MagicMock(return_value=logical),
        place_experts=MagicMock(side_effect=lambda layer, w, ids, gathered: (w, ids)),
        apply=MagicMock(side_effect=lambda **kw: torch.zeros(kw["x"].shape[0], 8)),
    )
    values = {
        "quant_method": method,
        "fused_route": MagicMock(return_value=placed),
        "custom_routing_function": None,
        "_comm_fused_moe": None,
        "sp_mega_moe": None,
        "reduce_results": False,
        "moe_parallel_config": SimpleNamespace(
            dp_size=dp_world,
            tp_size=1,
            ep_size=1,
            pcp_merge=pcp_merge,
            dp_logical_ratio=dp_repeat,
            use_all2all_kernels=all2all,
        ),
        "global_num_experts": 384,
        "expert_map": None,
        "activation": None,
        "apply_router_weight_on_input": False,
        "prefix": "experts",
    }
    for name, value in values.items():
        setattr(layer, name, value)
    # What `FusedMoE.__init__` binds.
    layer.expert_pass = layer._run_experts
    context = SimpleNamespace(
        is_dummy_run=False,
        pcp_split=False,
        scheduled_tokens_gpu=None,
        running_tokens_are_unified=True,
    )
    monkeypatch.setattr(
        moe, "get_forward_context", lambda: SimpleNamespace(context=context)
    )
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda rows: None)
    monkeypatch.setattr(
        moe, "get_dp_group", lambda: SimpleNamespace(world_size=dp_world)
    )
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=dp_attention),
    )
    monkeypatch.setattr(moe, "pcp_all_reduce", lambda output: output)

    def gather(*args, **kwargs):
        raise _Gathered

    monkeypatch.setattr(moe, "pack_routed_rows", gather)
    return layer, method, logical, placed


@pytest.mark.parametrize("dp_world", [1, 2], ids=["forward_impl", "graph"])
def test_forward_takes_the_placed_routes_where_no_gather_moves_rows(
    fr, monkeypatch, dp_world
):
    """No gather (one DP rank, or EP all2all): the fused route's ids reach the
    experts as they are, and `place_experts` does not place them again."""
    layer, method, _, placed = _forward_layer(fr, monkeypatch, dp_world=dp_world)
    x, logits = torch.randn(ROWS, 8), torch.randn(ROWS, 384)

    layer.forward_impl(x, logits)

    layer.fused_route.assert_called_once_with(logits)
    method.select_experts.assert_not_called()
    method.place_experts.assert_not_called()
    applied = method.apply.call_args.kwargs
    assert applied["topk_weights"] is placed[0]
    assert applied["topk_ids"] is placed[1]


@pytest.mark.parametrize("bound", [False, True])
def test_the_dwdp_runtime_rebinds_the_forwards_expert_pass(fr, monkeypatch, bound):
    """`init_dwdp_runtime` binds each target MoE layer's expert pass to the
    runtime's run on the staged table, and the forward takes the bound pass;
    unbound, the layer's own `_run_experts` runs as is."""
    import sys

    from atom.model_ops.fused_moe import dwdp

    layer, method, _, placed = _forward_layer(
        fr, monkeypatch, dp_world=2, all2all=False
    )
    layer.prefix = "model.layers.0.mlp.experts"
    staged = []

    class Runtime:
        def __init__(self, layers, rank, world, device, group):
            assert layers == [layer]

        def run(self, i, owner, fn, /, *args, **kwargs):
            staged.append((i, owner))
            return fn(*args, **kwargs)

    if bound:
        group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=None)
        monkeypatch.setitem(
            sys.modules,
            "aiter.dist.parallel_state",
            SimpleNamespace(get_dp_group=lambda: group),
        )
        monkeypatch.setattr(dwdp, "DWDPRuntime", Runtime)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        model = torch.nn.Module()
        model.experts = layer
        runner = SimpleNamespace(
            model=model,
            device="cpu",
            config=SimpleNamespace(speculative_config=None),
        )
        dwdp.init_dwdp_runtime(runner)
        # Bound once: a second runtime would stage inside the first.
        with pytest.raises(RuntimeError, match="already rebound"):
            dwdp.init_dwdp_runtime(runner)
    layer.forward_impl(torch.randn(ROWS, 8), torch.randn(ROWS, 384))
    assert staged == ([(0, layer)] if bound else [])
    assert method.apply.call_args.kwargs["topk_ids"] is placed[1]


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param({"pcp_merge": True}, id="pcp_merge"),
        pytest.param({"dp_repeat": 2}, id="dp_repeat"),
    ],
)
def test_forward_places_logical_routes_where_rows_are_merged_or_repeated(
    fr, monkeypatch, setup
):
    """`pcp_merge` or a simulated DP repeat: the routes are the logical ones
    (`select_experts`), placed by `place_experts`; the fused route is not
    asked."""
    layer, method, _, _ = _forward_layer(fr, monkeypatch, **setup)

    layer.forward_impl(torch.randn(ROWS, 8), torch.randn(ROWS, 384))

    layer.fused_route.assert_not_called()
    method.select_experts.assert_called_once()
    method.place_experts.assert_called_once()


def test_forward_graph_does_not_take_placed_routes_before_a_dp_gather(fr, monkeypatch):
    """DP attention with the gather/scatter MoE: the routes are gathered
    after routing, so they stay logical (placed after the gather)."""
    layer, method, _, _ = _forward_layer(
        fr, monkeypatch, dp_world=2, all2all=False, dp_attention=True
    )

    with pytest.raises(_Gathered):
        layer.forward_impl(torch.randn(ROWS, 8), torch.randn(ROWS, 384))

    layer.fused_route.assert_not_called()
    method.select_experts.assert_called_once()
