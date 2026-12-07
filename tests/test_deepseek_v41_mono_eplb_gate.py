# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1 mono under EPLB: the router's gate in slot order (``mono.eplb_gate``)."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.models.deepseek_v41.config import AttentionMode
from atom.models.deepseek_v41.mono.weights import LayerWeights

EXPERTS, HIDDEN, TOPK, EP = 16, 8, 3, 4
PLACED = 2  # layers 0..1 placed, layer 2 past ``eplb_layer_end``


def _layer(layer_id, gen):
    return LayerWeights(
        layer_id,
        AttentionMode.FULL,
        {
            "ffn.gate.weight": torch.randn(EXPERTS, HIDDEN, generator=gen),
            "ffn.gate.e_score_correction_bias": torch.randn(EXPERTS, generator=gen),
            "ffn.experts.w13_weight": torch.zeros(EXPERTS // EP, 1),
        },
    )


def _placement(gen):
    return torch.stack(
        [torch.randperm(EXPERTS, generator=gen) for _ in range(PLACED)]
    ).to(torch.int32)


@pytest.fixture
def eplb_gate():
    with atom_without_aiter() as load:
        yield load("atom.models.deepseek_v41.mono.eplb_gate")


@pytest.fixture
def gate(monkeypatch, eplb_gate):
    gen = torch.Generator().manual_seed(0)
    meta = SimpleNamespace(num_layers=PLACED, physical_to_logical_map=_placement(gen))
    monkeypatch.setattr(eplb_gate, "get_live_expert_location_metadata", lambda: meta)
    layers = [_layer(i, gen) for i in range(PLACED + 1)]
    return SimpleNamespace(mod=eplb_gate, meta=meta, layers=layers, gen=gen)


def _slots(layer, x):
    """The router's picks over the gate's rows (the kernel's: biased top-k)."""
    scores = x @ layer["ffn.gate.weight"].T + layer["ffn.gate.e_score_correction_bias"]
    return scores.topk(TOPK, dim=-1).indices


def _assert_routes_to_placement(original, bound, p2l, x):
    logical = _slots(original, x)
    slots = _slots(bound, x)
    # slot s holds expert p2l[s]: the bound gate's slots hold the original picks
    assert torch.equal(p2l[slots].long(), logical)


def test_placed_layers_route_to_the_slots_holding_their_experts(gate):
    bound, _ = gate.mod.bind_eplb_gates(gate.layers)
    x = torch.randn(32, HIDDEN, generator=gate.gen)
    for layer_id in range(PLACED):
        _assert_routes_to_placement(
            gate.layers[layer_id],
            bound[layer_id],
            gate.meta.physical_to_logical_map[layer_id],
            x,
        )
        # the original model's gate is left as it was (the prefill path's)
        assert bound[layer_id]["ffn.gate.weight"] is not (
            gate.layers[layer_id]["ffn.gate.weight"]
        )
    # past the placed layers the gate is the model's own
    assert bound[PLACED] is gate.layers[PLACED]
    # the experts themselves are read in place
    for old, new in zip(gate.layers, bound):
        assert new["ffn.experts.w13_weight"] is old["ffn.experts.w13_weight"]


def test_a_commit_reorders_its_layer_in_place(gate):
    bound, listener = gate.mod.bind_eplb_gates(gate.layers)
    held = {i: bound[i]["ffn.gate.weight"].data_ptr() for i in range(PLACED)}
    before = bound[0]["ffn.gate.weight"].clone()
    # EPLB commits a new placement of layer 1 alone (``ExpertLocationMetadata.update``)
    p2l = gate.meta.physical_to_logical_map
    p2l[1].copy_(torch.randperm(EXPERTS, generator=gate.gen).to(torch.int32))
    x = torch.randn(32, HIDDEN, generator=gate.gen)
    with pytest.raises(AssertionError):
        _assert_routes_to_placement(gate.layers[1], bound[1], p2l[1], x)
    listener(1)
    _assert_routes_to_placement(gate.layers[1], bound[1], p2l[1], x)
    # the kernels hold the copies' addresses: a commit writes them in place
    assert all(bound[i]["ffn.gate.weight"].data_ptr() == held[i] for i in held)
    assert torch.equal(bound[0]["ffn.gate.weight"], before)


def test_an_update_of_the_gate_is_rebuilt_in_place(gate):
    """Each placed layer's copy is a derived weight (``weight_refresh``): an
    in-place update of the model's gate reaches it by the registry's rebuild,
    the same reorder, at its address; a refused bind registers nothing."""
    from atom.models.deepseek_v41.mono.weight_refresh import DerivedWeights

    derived = DerivedWeights()
    bound, _ = gate.mod.bind_eplb_gates(gate.layers, derived)
    assert [e.name for e in derived.entries] == [
        f"layer {i} EPLB gate" for i in range(PLACED)
    ]
    held = {i: bound[i]["ffn.gate.weight"].data_ptr() for i in range(PLACED)}
    for layer in gate.layers:
        layer["ffn.gate.weight"].copy_(torch.randn(EXPERTS, HIDDEN, generator=gate.gen))
    derived.rebuild()
    x = torch.randn(32, HIDDEN, generator=gate.gen)
    for layer_id in range(PLACED):
        _assert_routes_to_placement(
            gate.layers[layer_id],
            bound[layer_id],
            gate.meta.physical_to_logical_map[layer_id],
            x,
        )
    assert all(bound[i]["ffn.gate.weight"].data_ptr() == held[i] for i in held)

    refused = DerivedWeights()
    with pytest.raises(RuntimeError), refused.scoped():
        gate.mod.bind_eplb_gates(gate.layers, refused)
        raise RuntimeError("a later refusal of the same bind")
    assert refused.entries == []
    assert not refused.registered(bound[0]["ffn.gate.weight"])


def test_without_eplb_the_layers_are_unchanged(monkeypatch, eplb_gate):
    monkeypatch.setattr(eplb_gate, "get_live_expert_location_metadata", lambda: None)
    layers = [_layer(0, torch.Generator().manual_seed(1))]
    bound, listener = eplb_gate.bind_eplb_gates(layers)
    assert bound is layers and listener is None


@pytest.fixture
def eplb():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.eplb")


def test_runtime_rebalance_tells_listeners_each_committed_layer(monkeypatch, eplb):
    """Every commit listener hears each layer right after that layer commits, before
    the next layer migrates (a forward between chunks reads it)."""
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    manager.live_metadata = SimpleNamespace(
        num_physical_experts=4,
        ep_size=2,
        ep_rank=0,
        max_num_replicas=1,
        physical_to_logical_map=None,
    )
    manager._ep_group = object()
    manager._moe_layers = {0: SimpleNamespace(), 1: SimpleNamespace()}
    monkeypatch.setattr(monitor, "dump_global_logical_load", lambda: torch.ones(2, 4))
    monkeypatch.setattr(eplb, "rebalance_experts", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(
        eplb.ExpertLocationMetadata, "from_rebalance_result", lambda **k: None
    )
    monkeypatch.setattr(manager, "_log_rebalance_metrics", lambda **k: None)
    events = []
    monkeypatch.setattr(
        eplb,
        "migrate_and_commit_chunk",
        lambda *, layer_ids, **k: events.append(("commit", *layer_ids)),
    )
    monkeypatch.setattr(eplb, "_MANAGER", manager)
    eplb.add_eplb_commit_listener(lambda layer_id: events.append(("heard", layer_id)))
    eplb.add_eplb_commit_listener(lambda layer_id: events.append(("also", layer_id)))

    for _ in manager._execute_runtime_rebalance():
        pass
    assert events == [
        ("commit", 0),
        ("heard", 0),
        ("also", 0),
        ("commit", 1),
        ("heard", 1),
        ("also", 1),
    ]
