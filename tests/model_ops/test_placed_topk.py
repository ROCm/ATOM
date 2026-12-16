# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of where `PlacedTopk` takes a layer's routing (aiter's top-k
writing the EPLB physical slots) and what it hands aiter. The kernel itself:
aiter's op_tests/test_moe_topk_gating.py; the in-ATOM bit-for-bit check
against `topk_gating` + `_eplb_route`: tests/gpu/model_ops/test_placed_topk.py."""

import sys
from dataclasses import dataclass
from types import SimpleNamespace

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
        )


@dataclass(frozen=True)
class _Placement:
    dispatch: torch.Tensor
    replica_count: torch.Tensor
    replicas: torch.Tensor
    load: torch.Tensor | None = None
    record_on: torch.Tensor | None = None
    dp_size: int = 1
    dp_rank: int = 0


class _FakeAiter:
    """aiter's placed `sqrtsoftplus_topk`, recording its calls."""

    def __init__(self, topk_ok=True, placement_ok=True):
        self.topk_ok, self.placement_ok, self.calls = topk_ok, placement_ok, []

    def entries(self):
        def supported(*args):
            return self.topk_ok

        def placement_supported(placement, logits):
            return self.placement_ok

        def topk(w, i, logits, bias, renorm, scale, nvr, placement):
            self.calls.append((logits, bias, renorm, scale, nvr, placement))
            w.fill_(0.5)
            i.fill_(7)

        return _Placement, placement_supported, supported, topk


@pytest.fixture
def fake_aiter(fr_modules, monkeypatch):
    fake = _FakeAiter()
    monkeypatch.setattr(fr_modules.module, "_aiter_placement", fake.entries)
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


def _layer(moe, **overrides):
    """A V4.1 main-model routed-expert layer with redundant EPLB experts, the
    shared expert out of the routed call (DEP4, MegaMoE)."""
    layer = SimpleNamespace(
        quant_method=object.__new__(moe.Mxfp4MoEMethod),
        expert_layout=_layout(),
        scoring_func="sqrtsoftplus",
        renormalize=True,
        use_grouped_topk=False,
        balance_router_logits=None,
        apply_router_weight_on_input=False,
        top_k=6,
        num_fused_shared_experts=0,
        layer_id=5,
    )
    for name, value in overrides.items():
        setattr(layer, name, value)
    return layer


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
        ({"top_k": 8}, "aiter shape"),
        ({"expert_layout": _layout(num_routed=256)}, "aiter shape"),
        ({"quant_method": object()}, "mxfp4 method"),
    ],
)
def test_refuses(fr_modules, fake_aiter, overrides, reason):
    layer = _layer(fr_modules.moe, **overrides)
    assert fr_modules.module.PlacedTopk.unsupported_reason(layer) == reason
    assert fr_modules.module.PlacedTopk.for_layer(layer, torch.zeros(384), 1.0) is None


def test_refuses_without_aiter_placement(fr_modules, monkeypatch):
    monkeypatch.setattr(fr_modules.module, "_aiter_placement", lambda: None)
    layer = _layer(fr_modules.moe)
    assert fr_modules.module.PlacedTopk.unsupported_reason(layer) == "aiter placement"


def test_owner_without_a_bias_keeps_the_usual_path(fr_modules, fake_aiter):
    assert (
        fr_modules.module.PlacedTopk.for_layer(_layer(fr_modules.moe), None, 1.0)
        is None
    )


def _route(fr_modules, monkeypatch, tables, applies=None, dp=(4, 2)):
    eplb = fr_modules.eplb
    monkeypatch.setattr(eplb, "eplb_route_tables", lambda layer, device: tables)
    monkeypatch.setattr(eplb, "_replica_spread", lambda gathered=False: dp)
    fc = sys.modules["atom.utils.forward_context"]
    nvr = torch.tensor([3], dtype=torch.int32)
    monkeypatch.setattr(fc, "pass_scheduled_tokens_gpu", lambda rows: nvr)
    route = fr_modules.module.PlacedTopk(
        _layer(fr_modules.moe), torch.zeros(384), 2.5, applies=applies
    )
    return route, nvr


def test_places_with_the_layers_tables(fr_modules, fake_aiter, monkeypatch):
    tables = _tables(fr_modules.eplb)
    route, nvr = _route(fr_modules, monkeypatch, tables)
    logits = torch.zeros(5, 384, dtype=torch.bfloat16)
    w, i = route(logits)
    assert w.shape == i.shape == (5, 6)
    assert w.dtype == torch.float32 and i.dtype == torch.int32
    assert i.unique().tolist() == [7]
    (call,) = fake_aiter.calls
    got_logits, _bias, renorm, scale, got_nvr, p = call
    assert got_logits is logits and renorm is True and scale == 2.5
    assert got_nvr is nvr
    # The live tables themselves (fixed addresses: graphs follow a rebalance).
    assert p.dispatch is tables.dispatch and p.replicas is tables.l2p
    assert p.replica_count is tables.cnt and p.load is tables.load
    assert p.record_on is tables.record_on
    assert (p.dp_size, p.dp_rank) == (4, 2)


def test_no_record_buffer_places_only(fr_modules, fake_aiter, monkeypatch):
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb, record=False))
    route(torch.zeros(2, 384, dtype=torch.bfloat16))
    p = fake_aiter.calls[0][-1]
    assert p.load is None and p.record_on is None


def test_a_buffer_without_a_flag_always_records(fr_modules, fake_aiter, monkeypatch):
    tables = _tables(fr_modules.eplb, flag=False)
    route, _ = _route(fr_modules, monkeypatch, tables)
    route(torch.zeros(2, 384, dtype=torch.bfloat16))
    route(torch.zeros(2, 384, dtype=torch.bfloat16))
    first, second = (c[-1].record_on for c in fake_aiter.calls)
    assert first.tolist() == [1] and first is second  # one tensor, kept


def test_steps_it_does_not_take(fr_modules, fake_aiter, monkeypatch):
    # EPLB does not place the layer (yet): the usual path.
    route, _ = _route(fr_modules, monkeypatch, None)
    assert route(torch.zeros(2, 384, dtype=torch.bfloat16)) is None
    # Not the owner's plain routing this step (image rows).
    route, _ = _route(
        fr_modules, monkeypatch, _tables(fr_modules.eplb), applies=lambda: False
    )
    assert route(torch.zeros(2, 384, dtype=torch.bfloat16)) is None
    # Other logits.
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    assert route(torch.zeros(2, 256, dtype=torch.bfloat16)) is None
    assert route(torch.zeros(384, dtype=torch.bfloat16)) is None
    # Tables of another expert count.
    route, _ = _route(
        fr_modules, monkeypatch, _tables(fr_modules.eplb, num_logical=385)
    )
    assert route(torch.zeros(2, 384, dtype=torch.bfloat16)) is None
    # aiter refuses the call or the placement.
    route, _ = _route(fr_modules, monkeypatch, _tables(fr_modules.eplb))
    fake_aiter.topk_ok = False
    assert route(torch.zeros(2, 384, dtype=torch.bfloat16)) is None
    fake_aiter.topk_ok, fake_aiter.placement_ok = True, False
    assert route(torch.zeros(2, 384, dtype=torch.bfloat16)) is None
    assert fake_aiter.calls == []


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
    "record, recording, widest",
    [(True, True, 768), (True, False, 1024), (False, True, 1024)],
)
def test_row_caps(fr_modules, fake_aiter, monkeypatch, record, recording, widest):
    """A step that may record: up to PLACED_RECORD_MAX_ROWS (its per-slot
    atomics queue on hot experts); nothing to record (EPLB frozen, or no
    buffer): up to PLACED_MAX_ROWS."""
    module = fr_modules.module
    assert (module.PLACED_RECORD_MAX_ROWS, module.PLACED_MAX_ROWS) == (768, 1024)
    tables = _tables(fr_modules.eplb, record=record, recording=recording)
    route, _ = _route(fr_modules, monkeypatch, tables)
    assert route(torch.zeros(widest, 384, dtype=torch.bfloat16)) is not None
    assert route(torch.zeros(widest + 1, 384, dtype=torch.bfloat16)) is None
