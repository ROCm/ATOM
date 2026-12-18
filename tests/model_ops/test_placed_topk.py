# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of where `PlacedTopk` takes a layer's routing (aiter's
`topk_gating_placed` writing the EPLB physical slots), what it hands aiter,
and that the V4.1 MoE installs it and its forward takes it. The kernel itself:
aiter's op_tests/test_moe_topk_gating.py; the in-ATOM bit-for-bit check
against `topk_gating` + `_eplb_route`: tests/gpu/model_ops/test_placed_topk.py."""

import sys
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
            eplb=load("atom.model_ops.eplb"),
            v41=load("atom.models.deepseek_v41.moe"),
            v41_model=load("atom.models.deepseek_v41.model"),
            v41_dspark=load("atom.models.deepseek_v41.dspark"),
        )


class _OnGpu(torch.Tensor):
    """Router logits on the CPU that report `is_cuda`, as a GPU step's do."""

    @property
    def is_cuda(self):
        return True


def _logits(rows, experts=384):
    return torch.zeros(rows, experts, dtype=torch.bfloat16).as_subclass(_OnGpu)


class _FakeAiter:
    """aiter's `topk_gating_placed` / `topk_gating_placed_supported`, recording
    their calls."""

    def __init__(self):
        self.ok, self.asked, self.calls = True, [], []

    def supported(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        return self.ok

    def placed(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        weights, ids = args[:2]
        weights.fill_(0.5)
        ids.fill_(7)


@pytest.fixture
def fake_aiter(fr_modules, monkeypatch):
    fake = _FakeAiter()
    module = fr_modules.module
    monkeypatch.setattr(module, "topk_gating_placed_supported", fake.supported)
    monkeypatch.setattr(module, "topk_gating_placed", fake.placed)
    monkeypatch.setattr(module, "_is_gfx950", lambda: True)
    return fake


def _layout(**overrides):
    layout = SimpleNamespace(
        uses_dispatch_remap=False,
        shared_is_routed=False,
        num_redundant=8,
        num_routed=384,
        num_routed_physical=392,
        routed_physical_per_rank=98,
    )
    for name, value in overrides.items():
        setattr(layout, name, value)
    return layout


def _routing(moe, **overrides):
    """A V4.1 main-model routed-expert layer's routing fields, with redundant
    EPLB experts and the shared expert out of the routed call (DEP4,
    MegaMoE)."""
    fields = {
        "quant_method": object.__new__(moe.Mxfp4MoEMethod),
        "expert_layout": _layout(),
        "scoring_func": "sqrtsoftplus",
        "renormalize": True,
        "use_grouped_topk": False,
        "balance_router_logits": None,
        "apply_router_weight_on_input": False,
        "top_k": 6,
        "num_fused_shared_experts": 0,
        "layer_id": 5,
    }
    fields.update(overrides)
    return fields


def _layer(moe, **overrides):
    return SimpleNamespace(**_routing(moe, **overrides))


def _tables(eplb, record=True, flag=True, num_logical=384, recording=True):
    return eplb.EplbRouteTables(
        dispatch=torch.zeros(num_logical, dtype=torch.int32),
        l2p=torch.zeros(num_logical, 2, dtype=torch.int32),
        cnt=torch.ones(num_logical, dtype=torch.int32),
        load=torch.zeros(392, dtype=torch.int32) if record else None,
        num_logical=num_logical,
        id_delta=392 - num_logical,
        num_physical=392,
        num_replicas=2,
        record_on=torch.ones(1, dtype=torch.int32) if record and flag else None,
        recording=recording,
    )


def test_takes_the_redundant_expert_layer(fr_modules, fake_aiter):
    layer = _layer(fr_modules.moe)
    assert fr_modules.module.PlacedTopk.unsupported_reason(layer) is None
    bias = torch.zeros(384)
    route = fr_modules.module.PlacedTopk.for_layer(layer, bias, 2.5)
    assert route is not None and route.bias is bias and route.routed_scale == 2.5


def test_the_draft_shape_is_taken(fr_modules, fake_aiter):
    layer = _layer(fr_modules.moe, top_k=3, expert_layout=_layout(num_routed=128))
    assert fr_modules.module.PlacedTopk.unsupported_reason(layer) is None


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"num_fused_shared_experts": 1}, "no shared expert in the routed call"),
        (
            {"expert_layout": _layout(uses_dispatch_remap=True)},
            "no shared expert in the routed call",
        ),
        (
            {"expert_layout": _layout(shared_is_routed=True)},
            "no shared expert in the routed call",
        ),
        ({"scoring_func": "sigmoid"}, "sqrtsoftplus"),
        ({"renormalize": False}, "renormalize"),
        ({"use_grouped_topk": True}, "no grouped top-k"),
        ({"balance_router_logits": object()}, "no balance logits"),
        ({"apply_router_weight_on_input": True}, "no router weight on input"),
        ({"quant_method": object()}, "mxfp4 method"),
    ],
)
def test_refuses(fr_modules, fake_aiter, overrides, reason):
    layer = _layer(fr_modules.moe, **overrides)
    assert fr_modules.module.PlacedTopk.unsupported_reason(layer) == reason
    assert fr_modules.module.PlacedTopk.for_layer(layer, torch.zeros(384), 1.0) is None


def test_other_gpus_never_install_it(fr_modules, fake_aiter, monkeypatch):
    """Decided when the layer is built: on another arch no layer asks it a
    step."""
    monkeypatch.setattr(fr_modules.module, "_is_gfx950", lambda: False)
    layer = _layer(fr_modules.moe)
    assert fr_modules.module.PlacedTopk.unsupported_reason(layer) == "gfx950"
    assert fr_modules.module.PlacedTopk.for_layer(layer, torch.zeros(384), 1.0) is None


def test_owner_without_a_bias_keeps_the_usual_path(fr_modules, fake_aiter):
    assert (
        fr_modules.module.PlacedTopk.for_layer(_layer(fr_modules.moe), None, 1.0)
        is None
    )


def _serve(fr_modules, monkeypatch, tables, dp=(4, 2)):
    """EPLB's tables and replica spread, and the pass's real-row count, as
    `PlacedTopk` reads them for a step."""
    eplb = fr_modules.eplb
    monkeypatch.setattr(eplb, "eplb_route_tables", lambda layer, device: tables)
    monkeypatch.setattr(eplb, "_replica_spread", lambda gathered=False: dp)
    fc = sys.modules["atom.utils.forward_context"]
    nvr = torch.tensor([3], dtype=torch.int32)
    monkeypatch.setattr(fc, "pass_scheduled_tokens_gpu", lambda rows: nvr)
    return nvr


def _route(fr_modules, monkeypatch, tables, applies=None, dp=(4, 2)):
    nvr = _serve(fr_modules, monkeypatch, tables, dp)
    route = fr_modules.module.PlacedTopk(
        _layer(fr_modules.moe), torch.zeros(384), 2.5, applies=applies
    )
    return route, nvr


def test_places_with_the_layers_tables(fr_modules, fake_aiter, monkeypatch):
    tables = _tables(fr_modules.eplb)
    route, nvr = _route(fr_modules, monkeypatch, tables)
    logits = _logits(5)
    w, i = route(logits)
    assert w.shape == i.shape == (5, 6)
    assert w.dtype == torch.float32 and i.dtype == torch.int32
    assert i.unique().tolist() == [7]
    # aiter is asked about the very call it then runs.
    ((args, kwargs),) = fake_aiter.calls
    (asked,) = fake_aiter.asked
    assert all(a is b for a, b in zip(asked[0], args)) and asked[1] == kwargs
    got_w, got_i, got_logits, bias, dispatch, cnt, l2p = args
    assert got_w is w and got_i is i and got_logits is logits
    assert bias is route.bias
    # The live tables themselves (fixed addresses: graphs follow a rebalance).
    assert dispatch is tables.dispatch and l2p is tables.l2p and cnt is tables.cnt
    assert kwargs["load"] is tables.load
    assert kwargs["record_on"] is tables.record_on
    assert (kwargs["dp_size"], kwargs["dp_rank"]) == (4, 2)
    assert kwargs["need_renorm"] is True
    assert kwargs["routed_scaling_factor"] == 2.5
    assert kwargs["score_func"] == "sqrtsoftplus"
    assert kwargs["num_valid_rows"] is nvr


def test_no_record_buffer_places_only(fr_modules, fake_aiter, monkeypatch):
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb, record=False))
    route(_logits(2))
    kwargs = fake_aiter.calls[0][1]
    assert kwargs["load"] is None and kwargs["record_on"] is None


def test_a_buffer_without_a_flag_always_records(fr_modules, fake_aiter, monkeypatch):
    tables = _tables(fr_modules.eplb, flag=False)
    route, _ = _route(fr_modules, monkeypatch, tables)
    route(_logits(2))
    route(_logits(2))
    first, second = (c[1]["record_on"] for c in fake_aiter.calls)
    assert first.tolist() == [1] and first is second  # one tensor, kept


def test_steps_it_does_not_take(fr_modules, fake_aiter, monkeypatch):
    # EPLB does not place the layer (yet): the usual path.
    route, _ = _route(fr_modules, monkeypatch, None)
    assert route(_logits(2)) is None
    # Not the owner's plain routing this step (image rows).
    route, _ = _route(
        fr_modules, monkeypatch, _tables(fr_modules.eplb), applies=lambda: False
    )
    assert route(_logits(2)) is None
    # Other logits: another expert count, not 2-D, no rows, not on the GPU.
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    assert route(_logits(2, 256)) is None
    assert route(torch.zeros(384, dtype=torch.bfloat16).as_subclass(_OnGpu)) is None
    assert route(_logits(0)) is None
    assert route(torch.zeros(2, 384, dtype=torch.bfloat16)) is None
    # Tables of another expert count.
    route, _ = _route(
        fr_modules, monkeypatch, _tables(fr_modules.eplb, num_logical=385)
    )
    assert route(_logits(2)) is None
    assert fake_aiter.asked == []
    # aiter refuses the call: asked, not run.
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    fake_aiter.ok = False
    assert route(_logits(2)) is None
    assert len(fake_aiter.asked) == 1 and fake_aiter.calls == []


def test_first_route(fr_modules):
    first_route = fr_modules.module.first_route
    assert first_route(None, None) is None
    only = lambda logits: ("only", logits)
    assert first_route(None, only) is only
    seen = []

    def refuses(logits):
        seen.append("refuses")

    def takes(logits):
        seen.append("takes")
        return "routes"

    def never(logits):  # pragma: no cover - must not be asked
        seen.append("never")
        return "late"

    route = first_route(refuses, takes, never)
    assert route("x") == "routes" and seen == ["refuses", "takes"]
    assert first_route(refuses, refuses)("x") is None


@pytest.mark.parametrize(
    "record, recording, capturing, widest",
    [
        (True, True, False, 512),
        (True, False, False, 1024),
        (False, True, False, 1024),
        (True, True, True, 1024),
    ],
)
def test_row_caps(
    fr_modules, fake_aiter, monkeypatch, record, recording, capturing, widest
):
    """An eager step that may record: up to PLACED_RECORD_MAX_ROWS (its
    per-slot atomics queue on hot experts); nothing to record (EPLB frozen, or
    no buffer): up to PLACED_MAX_ROWS. A launch captured into a CUDA graph,
    replayed past the freeze: up to PLACED_MAX_ROWS while EPLB still learns."""
    module = fr_modules.module
    monkeypatch.setattr(module, "_capturing", lambda: capturing)
    assert (module.PLACED_RECORD_MAX_ROWS, module.PLACED_MAX_ROWS) == (512, 1024)
    tables = _tables(fr_modules.eplb, record=record, recording=recording)
    route, _ = _route(fr_modules, monkeypatch, tables)
    assert route(_logits(1)) is not None
    assert route(_logits(widest)) is not None
    assert route(_logits(widest + 1)) is None


# The V4.1 MoE: its constructor installs the routes, FusedMoE's forward takes
# them.

ROWS = 200  # past FusedRoute's MAX_ROWS, within PLACED_RECORD_MAX_ROWS


def _experts(fr_modules, monkeypatch, num_redundant):
    """A V4.1 layer's FusedMoE whose real forward_impl / _route / _run_experts
    run; its quant method (an Mxfp4MoEMethod) records what reaches it."""
    moe = fr_modules.moe
    # FusedMoE is exposed through the repository's lazy plugin-mode decorator.
    layer = object.__new__(moe.FusedMoE.__mro__[1])
    torch.nn.Module.__init__(layer)
    method = object.__new__(moe.Mxfp4MoEMethod)
    method.routed_rows_wire = None
    method.select_experts = MagicMock(
        return_value=(torch.rand(ROWS, 6), torch.zeros(ROWS, 6, dtype=torch.int32))
    )
    method.place_experts = MagicMock(
        side_effect=lambda layer, w, ids, gathered: (w, ids)
    )
    method.apply = MagicMock(side_effect=lambda **kw: torch.zeros(kw["x"].shape[0], 8))
    routing = _routing(
        moe,
        quant_method=method,
        expert_layout=_layout(
            num_redundant=num_redundant,
            num_routed_physical=384 + num_redundant,
            num_fused_shared_experts=0,
        ),
    )
    # FusedMoE reads it off its layout.
    del routing["num_fused_shared_experts"]
    values = {
        **routing,
        "custom_routing_function": None,
        "_comm_fused_moe": None,
        "sp_mega_moe": None,
        "reduce_results": False,
        "moe_parallel_config": SimpleNamespace(
            dp_size=1,
            tp_size=1,
            ep_size=1,
            pcp_merge=False,
            dp_logical_ratio=1,
            use_all2all_kernels=True,
        ),
        "global_num_experts": 384,
        "expert_map": None,
        "activation": None,
        "prefix": "experts",
    }
    for name, value in values.items():
        setattr(layer, name, value)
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
    monkeypatch.setattr(moe, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=False),
    )
    monkeypatch.setattr(moe, "pcp_all_reduce", lambda output: output)
    return layer, method


def _v41_moe(fr_modules, monkeypatch, experts, may_place=True, **kwargs):
    """`atom.models.deepseek_v41.moe.MoE`'s own constructor, over a V4 one
    that only builds the fields it reads (the gate's bias, the experts);
    `may_place` is what `eplb_may_place` answers (recorded in `eplb_asked`)."""
    v41 = fr_modules.v41
    asked = []

    def may(layer, enable_eplb, draft=False):
        asked.append((layer, enable_eplb, draft))
        return may_place

    monkeypatch.setattr(v41, "eplb_may_place", may)

    def v4_init(self, layer_id, args, prefix="", alt_stream=None, *, enable_eplb=True):
        torch.nn.Module.__init__(self)
        self.routed_scaling_factor = args.route_scale
        self.gate = torch.nn.Module()
        self.gate.e_score_correction_bias = torch.nn.Parameter(
            torch.zeros(args.n_routed_experts), requires_grad=False
        )
        self.experts = experts
        self._fuse_shared_into_routed = True

    monkeypatch.setattr(v41.V4MoE, "__init__", v4_init)
    monkeypatch.setattr(
        v41,
        "DeepseekV4Args",
        SimpleNamespace(
            from_hf_config=lambda config: SimpleNamespace(
                n_routed_experts=384, route_scale=2.5
            )
        ),
    )
    # A text-only step: the owner's plain routing.
    monkeypatch.setattr(
        v41,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=SimpleNamespace(image_mask=None)),
    )
    moe = v41.MoE(SimpleNamespace(fp4ptpc=False), 3, quant_config=None, **kwargs)
    moe.eplb_asked = asked
    return moe


@pytest.mark.parametrize(
    "num_redundant", [8, 0], ids=["redundant_experts", "past_fused_route_rows"]
)
def test_v41_moe_forward_takes_placed_topk(
    fr_modules, fake_aiter, monkeypatch, num_redundant
):
    """Redundant experts: FusedRoute is not built and PlacedTopk is the
    layer's route. None: FusedRoute is asked first and refuses a step past
    its rows, PlacedTopk takes it. Either way the experts get aiter's
    physical ids as they are: no `select_experts`, no `place_experts`."""
    module = fr_modules.module
    monkeypatch.setattr(module, "_HAS_TRITON", True)
    monkeypatch.setattr(module, "_is_gfx9", lambda: True)
    experts, method = _experts(fr_modules, monkeypatch, num_redundant)
    v41_moe = _v41_moe(fr_modules, monkeypatch, experts)
    _serve(fr_modules, monkeypatch, _tables(fr_modules.eplb))

    installed = experts.fused_route
    if num_redundant:
        assert isinstance(installed, module.PlacedTopk)
    else:
        fused, placed = installed.routes
        assert isinstance(fused, module.FusedRoute)
        assert isinstance(placed, module.PlacedTopk)
        installed = placed
    assert installed.layer is experts and installed.routed_scale == 2.5
    assert installed.bias is v41_moe.gate.e_score_correction_bias

    logits = _logits(ROWS)
    experts.forward_impl(torch.randn(ROWS, 8), logits)

    ((args, _kwargs),) = fake_aiter.calls
    weights, ids, got_logits = args[:3]
    assert got_logits is logits
    method.select_experts.assert_not_called()
    method.place_experts.assert_not_called()
    applied = method.apply.call_args.kwargs
    assert applied["topk_weights"] is weights
    assert applied["topk_ids"] is ids


def test_v41_moe_off_gfx950_keeps_the_usual_path(fr_modules, fake_aiter, monkeypatch):
    """Off gfx950 no layer gets PlacedTopk: with redundant experts the layer
    has no fused route, and its forward selects and places as before."""
    monkeypatch.setattr(fr_modules.module, "_is_gfx950", lambda: False)
    experts, method = _experts(fr_modules, monkeypatch, 8)
    _v41_moe(fr_modules, monkeypatch, experts)
    assert experts.fused_route is None

    experts.forward_impl(torch.randn(ROWS, 8), _logits(ROWS))

    assert fake_aiter.asked == [] and fake_aiter.calls == []
    method.select_experts.assert_called_once()
    method.place_experts.assert_called_once()


@pytest.mark.parametrize(
    "num_redundant", [8, 0], ids=["redundant_experts", "past_fused_route_rows"]
)
def test_v41_moe_without_eplb_gets_no_placed_topk(
    fr_modules, fake_aiter, monkeypatch, num_redundant
):
    """A layer EPLB never places (EPLB off, or a V4.1 decoder layer built
    without it and no draft layers placed) gets no PlacedTopk: its steps past FusedRoute never ask
    aiter or the placement tables, and select as before."""
    module = fr_modules.module
    monkeypatch.setattr(module, "_HAS_TRITON", True)
    monkeypatch.setattr(module, "_is_gfx9", lambda: True)
    experts, method = _experts(fr_modules, monkeypatch, num_redundant)
    v41_moe = _v41_moe(
        fr_modules, monkeypatch, experts, may_place=False, enable_eplb=False
    )
    assert v41_moe.eplb_asked == [(experts, False, False)]
    if num_redundant:
        assert experts.fused_route is None
    else:
        assert isinstance(experts.fused_route, module.FusedRoute)

    experts.forward_impl(torch.randn(ROWS, 8), _logits(ROWS))

    assert fake_aiter.asked == [] and fake_aiter.calls == []
    method.select_experts.assert_called_once()


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
def test_v41_moe_asks_eplb_may_place_with_its_build(
    fr_modules, fake_aiter, monkeypatch, draft
):
    """The V4.1 MoE asks once, at build, with its `enable_eplb` and whether
    it is a drafter's layer."""
    experts, _ = _experts(fr_modules, monkeypatch, 8)
    v41_moe = _v41_moe(
        fr_modules, monkeypatch, experts, enable_eplb=not draft, eplb_draft=draft
    )
    assert v41_moe.eplb_asked == [(experts, not draft, draft)]
    assert isinstance(experts.fused_route, fr_modules.module.PlacedTopk)


@pytest.mark.parametrize(
    "use_ep, eplb_enable, enable_eplb, draft, include_draft, policy, may_place",
    [
        (True, False, True, False, False, "naive", False),
        (False, True, True, False, False, "naive", False),
        (True, True, True, False, False, "naive", True),
        # An unplaced target decoder layer, with or without draft placement.
        (True, True, False, False, False, "naive", False),
        (True, True, False, False, True, "naive", False),
        (True, True, False, False, False, "biased", False),
        (True, True, False, False, False, None, False),
        # "swap" places every layer: a V4.1 decoder layer built without EPLB
        # (past `eplb_layer_end`) is placed, but only with EPLB on and EP.
        (True, True, False, False, False, "swap", True),
        (True, True, True, False, False, "swap", True),
        (True, False, False, False, False, "swap", False),
        (False, True, False, False, False, "swap", False),
        # A drafter's layer (built without redundant slots): placed only
        # under include_draft_layers, whatever the policy.
        (True, True, False, True, True, "naive", True),
        (True, True, False, True, False, "naive", False),
        (True, True, True, True, False, "naive", False),
        (True, False, False, True, True, "naive", False),
        (True, True, False, True, False, "swap", False),
    ],
)
def test_eplb_may_place(
    fr_modules,
    monkeypatch,
    use_ep,
    eplb_enable,
    enable_eplb,
    draft,
    include_draft,
    policy,
    may_place,
):
    config = SimpleNamespace(
        eplb_enable=eplb_enable,
        eplb_config=SimpleNamespace(
            include_draft_layers=include_draft, placement_policy=policy
        ),
    )
    monkeypatch.setattr(
        sys.modules["atom.config"], "get_current_atom_config", lambda: config
    )
    layer = SimpleNamespace(use_ep=use_ep)
    got = fr_modules.module.eplb_may_place(layer, enable_eplb, draft)
    assert got is may_place


def test_swap_places_the_v41_decoder_layers(fr_modules):
    """What `eplb_may_place` reads for "swap" is what the manager places by:
    `collect_ep_moe_layers` takes the layers past a model's `eplb_layer_end`
    (V4.1's decoder layers under bounded replay, built without EPLB) exactly
    when the policy places every layer."""
    eplb = fr_modules.eplb

    class _Layer(torch.nn.Module):
        def __init__(self, layer_id):
            super().__init__()
            self.layer_id = layer_id
            self.use_ep = True
            self.w13_weight = torch.nn.Parameter(torch.zeros(1))
            self.w2_weight = torch.nn.Parameter(torch.zeros(1))

    model = torch.nn.ModuleList([_Layer(i) for i in range(4)])
    model.eplb_layer_end = 2
    for name, all_layers in (("naive", False), ("biased", False), ("swap", True)):
        policy = eplb.make_placement_policy(name)
        assert policy.places_all_layers is all_layers
        layers = eplb.collect_ep_moe_layers(model, all_layers=policy.places_all_layers)
        assert sorted(layers) == ([0, 1, 2, 3] if all_layers else [0, 1])


def test_v41_blocks_say_whether_the_moe_is_a_drafters(fr_modules, monkeypatch):
    """`DraftBlock` builds its MoE with ``eplb_draft=True`` through `Block`,
    which forwards it; a target `Block` builds it with ``eplb_draft=False``.
    That flag is what lets `eplb_may_place` place a drafter's layer under
    include_draft_layers, which is built with ``enable_eplb=False`` unless
    its shared expert is fused (`draft_eplb_slots`)."""
    model, dspark = fr_modules.v41_model, fr_modules.v41_dspark
    built = []

    class _Built(Exception):
        pass

    def moe(config, layer_id, prefix="", **kwargs):
        built.append((prefix, kwargs["enable_eplb"], kwargs["eplb_draft"]))
        raise _Built

    def attention(*args, **kwargs):
        return torch.nn.Module()

    monkeypatch.setattr(model, "MoE", moe)
    monkeypatch.setattr(model.Block, "attention_cls", attention)
    monkeypatch.setattr(dspark.DraftBlock, "attention_cls", attention)
    monkeypatch.setattr(dspark, "draft_eplb_slots", lambda quant, prefix: False)
    spec = SimpleNamespace(layer_id=3)
    with pytest.raises(_Built):
        model.Block(SimpleNamespace(), spec, prefix="layers.3", moe_quant_config=None)
    with pytest.raises(_Built):
        model.Block(
            SimpleNamespace(),
            spec,
            prefix="layers.3",
            moe_quant_config=None,
            enable_eplb=False,
        )
    with pytest.raises(_Built):
        dspark.DraftBlock(
            SimpleNamespace(), spec, 0, prefix="mtp.0", moe_quant_config=None
        )
    assert built == [
        ("layers.3.ffn", True, False),
        ("layers.3.ffn", False, False),
        ("mtp.0.ffn", False, True),
    ]
