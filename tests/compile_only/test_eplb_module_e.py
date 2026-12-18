# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for atom/model_ops/eplb.py (Module-E commit / visibility)

import pytest
import torch

from atom.model_ops import eplb


def test_move_from_buffer_applies_plan_inplace():
    temp = [torch.tensor([[10.0], [20.0]], dtype=torch.float32)]
    weight = [torch.tensor([[1.0], [2.0]], dtype=torch.float32)]
    weight_obj = weight[0]

    # Copy temp[1] -> weight[0], temp[0] -> weight[1]
    plan = [(1, 0), (0, 1)]
    eplb.move_from_buffer(plan, temp, weight)

    assert weight[0] is weight_obj
    assert weight[0][0, 0].item() == pytest.approx(20.0)
    assert weight[0][1, 0].item() == pytest.approx(10.0)


def test_move_from_buffer_supports_free_rider_plan():
    temp = [torch.tensor([[7.0], [99.0]], dtype=torch.float32)]
    weight = [torch.zeros((2, 1), dtype=torch.float32)]
    # free-rider: two dst slots reuse one source slot
    plan = [(0, 0), (0, 1)]
    eplb.move_from_buffer(plan, temp, weight)
    assert weight[0][0, 0].item() == pytest.approx(7.0)
    assert weight[0][1, 0].item() == pytest.approx(7.0)


def test_move_from_buffer_coalesces_contiguous_runs():
    temp = [torch.arange(16, dtype=torch.float32).reshape(8, 2)]
    weight_raw = torch.full((8, 2), -1.0, dtype=torch.float32)
    ptr_before = weight_raw.data_ptr()
    copied_slices = []

    class _CountingWeight:
        shape = weight_raw.shape

        def __getitem__(self, key):
            copied_slices.append(key)
            return weight_raw[key]

    # Two contiguous runs (0..2 -> 0..2 and 4..6 -> 4..6) plus a free-rider (4 -> 7)
    plan = [(0, 0), (1, 1), (2, 2), (4, 4), (5, 5), (6, 6), (4, 7)]
    eplb.move_from_buffer(plan, temp, [_CountingWeight()])
    assert copied_slices == [slice(0, 3), slice(4, 7), slice(7, 8)]
    assert weight_raw.data_ptr() == ptr_before
    assert torch.equal(weight_raw[0:3], temp[0][0:3])
    assert torch.equal(weight_raw[3], torch.tensor([-1.0, -1.0]))
    assert torch.equal(weight_raw[4:7], temp[0][4:7])
    assert torch.equal(weight_raw[7], temp[0][4])


def test_commit_layer_calls_meta_update_after_copy():
    temp = [torch.tensor([[3.0], [4.0]], dtype=torch.float32)]
    weight = [torch.tensor([[0.0], [0.0]], dtype=torch.float32)]
    plan = [(1, 0), (0, 1)]

    class _LiveMeta:
        def __init__(self):
            self.calls = []

        def update(self, new_meta, layer_ids):
            # Verify copy is visible before map switch.
            assert weight[0][0, 0].item() == pytest.approx(4.0)
            assert weight[0][1, 0].item() == pytest.approx(3.0)
            self.calls.append((new_meta, list(layer_ids)))

    live_meta = _LiveMeta()
    new_meta = object()
    eplb.commit_layer(
        plan=plan,
        temp_buffers=temp,
        expert_weights=weight,
        live_meta=live_meta,
        new_meta=new_meta,
        layer_id=7,
    )

    assert live_meta.calls == [(new_meta, [7])]


def test_commit_experts_chunk_uses_upper_plans_explicitly():
    temp = [torch.tensor([[1.0], [2.0]], dtype=torch.float32)]
    w0 = [torch.tensor([[0.0], [0.0]], dtype=torch.float32)]
    w1 = [torch.tensor([[0.0], [0.0]], dtype=torch.float32)]
    plans = {0: [(1, 0)], 1: [(0, 1)]}
    calls = []

    class _LiveMeta:
        def update(self, new_meta, layer_ids):
            calls.append((new_meta, list(layer_ids)))

    live = _LiveMeta()
    new = object()
    eplb.commit_experts_chunk(
        layer_ids=[0, 1],
        plans=plans,
        temp_buffers=temp,
        expert_weights_of_layer={0: w0, 1: w1},
        live_meta=live,
        new_meta=new,
    )

    assert w0[0][0, 0].item() == pytest.approx(2.0)
    assert w1[0][1, 0].item() == pytest.approx(1.0)
    assert calls == [(new, [0]), (new, [1])]


def test_migrate_and_commit_chunk_passes_same_stream(monkeypatch):
    class _Meta:
        def __init__(self, p2l):
            self.physical_to_logical_map = p2l

    old = _Meta(torch.tensor([[0, 1]], dtype=torch.int32))
    new = _Meta(torch.tensor([[1, 0]], dtype=torch.int32))
    live = type("LiveMeta", (), {"update": lambda self, nm, ls: None})()
    temp = [torch.zeros((2, 1), dtype=torch.float32)]
    weights = {0: [torch.zeros((2, 1), dtype=torch.float32)]}
    stream_obj = object()
    seen = {}

    def _fake_migrate(**kwargs):
        seen["migrate_stream"] = kwargs["cuda_stream"]
        return {0: [(0, 0)]}

    def _fake_commit(**kwargs):
        seen["commit_stream"] = kwargs["cuda_stream"]
        assert kwargs["plans"] == {0: [(0, 0)]}

    monkeypatch.setattr(eplb, "migrate_experts_chunk", _fake_migrate)
    monkeypatch.setattr(eplb, "commit_experts_chunk", _fake_commit)
    eplb.migrate_and_commit_chunk(
        layer_ids=[0],
        old_meta=old,
        new_meta=new,
        expert_weights_of_layer=weights,
        temp_buffers=temp,
        ep_group=None,
        nnodes=1,
        rank=0,
        live_meta=live,
        cuda_stream=stream_obj,
    )
    assert seen["migrate_stream"] is stream_obj
    assert seen["commit_stream"] is stream_obj


class _FakeEpMoe(torch.nn.Module):
    def __init__(self, layer_id, *, use_ep: bool = True):
        super().__init__()
        self.layer_id = layer_id
        self.use_ep = use_ep
        self.w13_weight = torch.zeros(1)
        self.w2_weight = torch.zeros(1)


class _FakeTarget(torch.nn.Module):
    """DSR1-shaped: dense layers have no expert weights; MoE ids start at 3."""

    def __init__(self, second_moe_id: int = 4):
        super().__init__()
        self.dense0 = torch.nn.Identity()
        self.moe3 = _FakeEpMoe(3)
        self.moe4 = _FakeEpMoe(second_moe_id)


def test_dsr1_eplb_collects_gapped_layer_ids():
    model = _FakeTarget()
    layers = eplb.collect_ep_moe_layers(model)
    assert sorted(layers) == [3, 4]
    assert layers[3] is model.moe3


def test_eplb_rejects_duplicate_layer_id():
    with pytest.raises(RuntimeError, match="layer_id=3"):
        eplb.collect_ep_moe_layers(_FakeTarget(second_moe_id=3))


def test_eplb_collects_only_layers_before_declared_end():
    # V4.1 under bounded replay: the decoder layers see a prefill's tails only.
    model = _FakeTarget()
    model.eplb_layer_end = 4
    assert sorted(eplb.collect_ep_moe_layers(model)) == [3]
    model.eplb_layer_end = None
    assert sorted(eplb.collect_ep_moe_layers(model)) == [3, 4]


def test_child_cannot_override_the_models_eplb_boundary():
    model = _FakeTarget()
    model.moe3.eplb_layer_end = 4
    assert sorted(eplb.collect_ep_moe_layers(model)) == [3, 4]
    model.eplb_layer_end = 4
    model.moe3.eplb_layer_end = 3
    assert sorted(eplb.collect_ep_moe_layers(model)) == [3]
