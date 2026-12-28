# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of where `PlacedTopk` takes a layer's routing (aiter's
`topk_gating_placed` writing the EPLB physical slots), what it hands aiter,
and that the V4.1 MoE installs it and its forward takes it. The kernel itself:
aiter's op_tests/test_moe_topk_gating.py; the in-ATOM bit-for-bit check
against `topk_gating` + `_eplb_route`: tests/gpu/model_ops/test_placed_topk.py."""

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


def _tables(eplb, record=True, recording=True):
    """Layer 5's tables as EPLB reads them (`_route_tables`) from a placement
    with a real initialized load monitor; `record` False: a monitor of EPLB
    disabled, which gives no record buffer."""
    monitor = eplb.ExpertLoadMonitor(enabled=record, window_size=1)
    monitor.initialize(num_layers=6, num_physical=392, device=torch.device("cpu"))
    monitor.set_recording(recording)
    placement = SimpleNamespace(
        monitor=monitor,
        meta=SimpleNamespace(
            logical_to_rank_dispatch_physical_map=torch.zeros(
                6, 384, dtype=torch.int32
            ),
            logical_to_physical_map=torch.zeros(6, 384, 2, dtype=torch.int32),
            logical_replica_count=torch.ones(6, 384, dtype=torch.int32),
            num_physical_experts=392,
        ),
    )
    return eplb._route_tables(placement, 5, torch.device("cpu"))


def _spread(dp):
    """`eplb._replica_spread` for a route's own rows: never gathered ones."""

    def spread(gathered=False):
        assert gathered is False
        return dp

    return spread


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


def test_other_gpus_ask_aiter_once(fr_modules, fake_aiter, monkeypatch):
    """The GPU is aiter's to judge (`topk_gating_placed_supported`): where it
    refuses (another arch), the layer asks it at its first step and never
    again."""
    fake_aiter.ok = False
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    for _ in range(3):
        assert route(_logits(2)) is None
    assert len(fake_aiter.asked) == 1 and fake_aiter.calls == []


def test_owner_without_a_bias_keeps_the_usual_path(fr_modules, fake_aiter):
    assert (
        fr_modules.module.PlacedTopk.for_layer(_layer(fr_modules.moe), None, 1.0)
        is None
    )


def _serve(fr_modules, monkeypatch, tables, dp=(4, 2)):
    """EPLB's map and tables (`tables` None: a layer it does not place) and
    replica spread, and the pass's real-row count, as `PlacedTopk` reads them
    for a step."""
    module = fr_modules.module
    monkeypatch.setattr(module, "eplb_places", lambda layer: tables is not None)
    monkeypatch.setattr(
        module,
        "eplb_records",
        lambda layer: tables is not None
        and tables.record_on is not None
        and bool(tables.record_on.item()),
    )
    monkeypatch.setattr(module, "eplb_route_tables", lambda layer, device: tables)
    monkeypatch.setattr(module, "_replica_spread", _spread(dp))
    nvr = torch.tensor([3], dtype=torch.int32)
    monkeypatch.setattr(module, "pass_scheduled_tokens_gpu", lambda rows: nvr)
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
    tables = _tables(fr_modules.eplb, record=False)
    assert tables.load is None and tables.record_on is None
    route, _ = _route(fr_modules, monkeypatch, tables)
    route(_logits(2))
    kwargs = fake_aiter.calls[0][1]
    assert kwargs["load"] is None and kwargs["record_on"] is None


def test_the_record_flag_is_the_monitors(fr_modules, fake_aiter, monkeypatch):
    """aiter reads the monitor's own fixed-address flag, so a captured launch
    follows `set_recording`."""
    tables = _tables(fr_modules.eplb, recording=False)
    route, _ = _route(fr_modules, monkeypatch, tables)
    route(_logits(2))
    record_on = fake_aiter.calls[0][1]["record_on"]
    assert record_on is tables.record_on and record_on.tolist() == [0]


def test_steps_it_does_not_take(fr_modules, fake_aiter, monkeypatch):
    # EPLB does not place the layer: the usual path, nothing else asked.
    applied = []
    route, _ = _route(
        fr_modules, monkeypatch, None, applies=lambda: applied.append(1) or True
    )
    assert route(_logits(2)) is None
    assert applied == []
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
    assert fake_aiter.asked == []
    # aiter refuses the call: asked, not run.
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    fake_aiter.ok = False
    assert route(_logits(2)) is None
    assert len(fake_aiter.asked) == 1 and fake_aiter.calls == []


def test_aiter_is_asked_once_a_layout(fr_modules, fake_aiter, monkeypatch):
    """aiter's query is asked at the first call of each (logits dtype,
    num_valid_rows set) and its verdict kept: later steps of any width up to
    the caps only run."""
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    for rows in (1, 5, 200, 512, 3):
        assert route(_logits(rows)) is not None
    assert len(fake_aiter.asked) == 1 and len(fake_aiter.calls) == 5
    # A pass without a real-row count is another call to aiter: asked once.
    monkeypatch.setattr(
        fr_modules.module, "pass_scheduled_tokens_gpu", lambda rows: None
    )
    for _ in range(2):
        assert route(_logits(4)) is not None
    assert len(fake_aiter.asked) == 2
    assert fake_aiter.asked[-1][1]["num_valid_rows"] is None
    # So are fp32 logits.
    fp32 = torch.zeros(4, 384).as_subclass(_OnGpu)
    for _ in range(2):
        assert route(fp32) is not None
    assert len(fake_aiter.asked) == 3 and len(fake_aiter.calls) == 9
    assert fake_aiter.asked[-1][0][2].dtype == torch.float32


def test_declined_steps_build_no_tables(fr_modules, fake_aiter, monkeypatch):
    """A step it declines before aiter -- past PLACED_MAX_ROWS, past
    PLACED_RECORD_MAX_ROWS while EPLB records, or aiter's verdict cached False
    (another arch) -- never builds the layer's tables: the separate launches it
    leaves the step to build them themselves."""
    module = fr_modules.module
    tables = _tables(fr_modules.eplb)
    route, _ = _route(fr_modules, monkeypatch, tables)
    built = []

    def route_tables(layer, device):
        built.append(layer)
        return tables

    monkeypatch.setattr(module, "eplb_route_tables", route_tables)
    assert route(_logits(module.PLACED_MAX_ROWS + 1)) is None
    assert route(_logits(module.PLACED_RECORD_MAX_ROWS + 1)) is None
    assert built == [] and fake_aiter.asked == []
    # aiter refuses: the first call builds them to ask it, no later one does.
    fake_aiter.ok = False
    for _ in range(3):
        assert route(_logits(4)) is None
    assert len(built) == 1 and len(fake_aiter.asked) == 1


def test_frozen_wide_step_skips_the_capture_query(fr_modules, fake_aiter, monkeypatch):
    """Past PLACED_RECORD_MAX_ROWS with EPLB frozen, aiter takes the step and
    the record cap reads EPLB's record state first: `_capturing()` (a CUDA
    query) is not called on that eager step. While EPLB records it is, to let
    a captured launch past the cap."""
    module = fr_modules.module
    asked = []

    def capturing():
        asked.append(1)
        return False

    monkeypatch.setattr(module, "_capturing", capturing)
    rows = module.PLACED_RECORD_MAX_ROWS + 88
    route, _ = _route(
        fr_modules, monkeypatch, _tables(fr_modules.eplb, recording=False)
    )
    for _ in range(3):
        assert route(_logits(rows)) is not None
    assert asked == [] and len(fake_aiter.calls) == 3
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    assert route(_logits(rows)) is None
    assert asked == [1]


def test_aiter_gets_contiguous_logits(fr_modules, fake_aiter, monkeypatch):
    """The verdict's key leaves the logits' layout out because aiter is only
    handed contiguous logits: a column-strided view is copied first."""
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    strided = torch.randn(384, 4).to(torch.bfloat16).as_subclass(_OnGpu).t()
    assert not strided.is_contiguous()
    assert route(strided) is not None
    ((asked, _),) = fake_aiter.asked
    ((args, _),) = fake_aiter.calls
    assert args[2].is_contiguous() and asked[2] is args[2]
    assert torch.equal(args[2], strided)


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
            # `FusedMoE.use_ep`: EPLB places only EP layers.
            use_ep=True,
        ),
        "global_num_experts": 384,
        "expert_map": None,
        "activation": None,
        "prefix": "experts",
    }
    for name, value in values.items():
        setattr(layer, name, value)
    # The experts' pass `forward_impl` calls, as `FusedMoE.__init__` binds it
    # (where the build sets it at all).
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
    monkeypatch.setattr(moe, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=False),
    )
    monkeypatch.setattr(moe, "pcp_all_reduce", lambda output: output)
    return layer, method


def _v41_moe(fr_modules, monkeypatch, experts, eplb_enable=True, **kwargs):
    """`atom.models.deepseek_v41.moe.MoE`'s own constructor, over a V4 one
    that only builds the fields it reads (the gate's bias, the experts), with
    EPLB on or off (`eplb_enable`)."""
    v41 = fr_modules.v41
    monkeypatch.setattr(
        v41,
        "get_current_atom_config",
        lambda: SimpleNamespace(eplb_enable=eplb_enable),
    )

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
    return v41.MoE(SimpleNamespace(fp4ptpc=False), 3, quant_config=None, **kwargs)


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


def test_v41_moe_where_aiter_refuses_keeps_the_usual_path(
    fr_modules, fake_aiter, monkeypatch
):
    """Where aiter refuses the placed call (another GPU): asked at the first
    step, and that step and every later one select and place as before."""
    fake_aiter.ok = False
    experts, method = _experts(fr_modules, monkeypatch, 8)
    _v41_moe(fr_modules, monkeypatch, experts)
    assert isinstance(experts.fused_route, fr_modules.module.PlacedTopk)
    _serve(fr_modules, monkeypatch, _tables(fr_modules.eplb))

    for _ in range(2):
        experts.forward_impl(torch.randn(ROWS, 8), _logits(ROWS))

    assert len(fake_aiter.asked) == 1 and fake_aiter.calls == []
    assert method.select_experts.call_count == 2
    assert method.place_experts.call_count == 2


@pytest.mark.parametrize(
    "num_redundant", [8, 0], ids=["redundant_experts", "past_fused_route_rows"]
)
@pytest.mark.parametrize(
    "eplb_enable, use_ep", [(False, True), (True, False)], ids=["eplb_off", "no_ep"]
)
def test_v41_moe_without_eplb_gets_no_placed_topk(
    fr_modules, fake_aiter, monkeypatch, num_redundant, eplb_enable, use_ep
):
    """EPLB off (or no EP): no PlacedTopk is built, so its steps past
    FusedRoute never ask aiter or the placement tables, and select as
    before."""
    module = fr_modules.module
    monkeypatch.setattr(module, "_HAS_TRITON", True)
    monkeypatch.setattr(module, "_is_gfx9", lambda: True)
    experts, method = _experts(fr_modules, monkeypatch, num_redundant)
    experts.moe_parallel_config.use_ep = use_ep
    _v41_moe(fr_modules, monkeypatch, experts, eplb_enable=eplb_enable)
    if num_redundant:
        assert experts.fused_route is None
    else:
        assert isinstance(experts.fused_route, module.FusedRoute)

    experts.forward_impl(torch.randn(ROWS, 8), _logits(ROWS))

    assert fake_aiter.asked == [] and fake_aiter.calls == []
    method.select_experts.assert_called_once()


def test_v41_moe_a_layer_eplb_does_not_place(fr_modules, fake_aiter, monkeypatch):
    """EPLB on, but EPLB's own map does not place this layer (a V4.1 decoder
    layer past `eplb_layer_end`, a drafter's without include_draft_layers):
    `eplb_places` is False and the step selects and places as before,
    without asking aiter."""
    experts, method = _experts(fr_modules, monkeypatch, 8)
    _v41_moe(fr_modules, monkeypatch, experts)
    assert isinstance(experts.fused_route, fr_modules.module.PlacedTopk)
    _serve(fr_modules, monkeypatch, None)

    experts.forward_impl(torch.randn(ROWS, 8), _logits(ROWS))

    assert fake_aiter.asked == [] and fake_aiter.calls == []
    method.select_experts.assert_called_once()
    method.place_experts.assert_called_once()
