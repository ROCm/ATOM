# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for atom/model_ops/eplb.py: MoE layers outside the EPLB placement
# (e.g. a DSpark/MTP drafter layer whose layer_id is past the target model's
# last MoE layer, or any module EPLB did not place) pass through unmapped and
# untracked. Routes resolve a layer's placement by module identity in the
# map EPLB init binds (`_bind_placed_layers`), as here.

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops import eplb

NUM_LAYERS = 2
NUM_LOGICAL = 4


class _Layer(SimpleNamespace):
    """A MoE layer stand-in hashing by identity, as an nn.Module does (EPLB
    keys its placements by the module)."""

    __hash__ = object.__hash__


@pytest.fixture
def placed(monkeypatch):
    """Layers 0..NUM_LAYERS-1 placed on a trivial placement, bound as EPLB
    init binds them."""
    meta = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=NUM_LAYERS, num_logical_experts=NUM_LOGICAL, ep_size=1, ep_rank=0
    )
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    monitor.initialize_for_metadata(meta)
    placement = eplb.ExpertPlacement(monitor, eplb.make_placement_policy("naive"))
    placement.meta = meta
    placement.layers = {i: _Layer(layer_id=i) for i in range(NUM_LAYERS)}
    monkeypatch.setattr(eplb, "_PLACED_LAYERS", {})
    eplb._bind_placed_layers([placement])
    return placement


def _topk():
    return torch.tensor([[0, 3], [1, 2]], dtype=torch.int32)


def test_map_passes_through_layer_past_placement(placed):
    topk = _topk()
    # layer_id == num_layers indexed one past the maps before the fix.
    out = eplb.eplb_map_logical_to_physical(_Layer(layer_id=NUM_LAYERS), topk)
    assert out is topk


def test_fused_map_passes_through_layer_past_placement(placed):
    topk = _topk()
    out = eplb.eplb_map_and_record_fused(_Layer(layer_id=NUM_LAYERS), topk)
    assert out is topk


def test_a_module_not_placed_passes_through_whatever_its_layer_id(placed):
    """Another module with a placed layer's id (a drafter's layer, say) is
    not the placed one."""
    topk = _topk()
    other = _Layer(layer_id=NUM_LAYERS - 1)
    assert eplb.eplb_map_logical_to_physical(other, topk) is topk
    assert eplb.eplb_route_tables(other, torch.device("cpu")) is None


def test_record_skips_layer_past_placement(placed, monkeypatch):
    def _no_record(**_kwargs):
        raise AssertionError("load must not be recorded for an unplaced layer")

    monkeypatch.setattr(placed.monitor, "record", _no_record)
    eplb.record_eplb_expert_load(_Layer(layer_id=NUM_LAYERS), _topk())


def test_map_still_applies_to_placed_layer(placed):
    topk = _topk()
    out = eplb.eplb_map_logical_to_physical(placed.layers[NUM_LAYERS - 1], topk)
    # Trivial placement with one rank: logical ids map to the same physical ids.
    assert out is not topk
    assert out.tolist() == topk.tolist()
