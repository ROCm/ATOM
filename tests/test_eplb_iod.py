# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests of EPLB slots for IOD-placed MoE weights.

AITER owns the placed layout and tests ``read_experts`` / ``write_experts``
against it. Here a stand-in placement stores expert e's bytes at expert
E - 1 - e, enough to tell a placed slot from ``tensor[slot]``.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import stubbed_aiter

E = 4


@pytest.fixture
def modules(monkeypatch):
    with stubbed_aiter(
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.iod_locality",
        "aiter.ops.shuffle",
    ):
        from atom.model_ops import eplb, iod_placement
    placed = {}

    def read_experts(weight, scale, experts, out_w, out_s):
        assert placed[weight.data_ptr()] is scale
        out_w.copy_(weight.flip(0)[experts])
        out_s.copy_(scale.flip(0)[experts])

    def write_experts(weight, scale, experts, src_w, src_s):
        assert placed[weight.data_ptr()] is scale
        weight[E - 1 - experts] = src_w
        scale[E - 1 - experts] = src_s

    monkeypatch.setattr(iod_placement, "is_placed", lambda w: w.data_ptr() in placed)
    monkeypatch.setattr(iod_placement, "read_experts", read_experts)
    monkeypatch.setattr(iod_placement, "write_experts", write_experts)
    return SimpleNamespace(eplb=eplb, iod=iod_placement, placed=placed)


def _stock(seed):
    g = torch.Generator().manual_seed(seed)
    return {
        name: torch.randint(256, shape, dtype=torch.uint8, generator=g)
        for name, shape in (
            ("w13_weight", (E, 64, 16)),
            ("w13_weight_scale", (E, 2, 32)),
            ("w2_weight", (E, 32, 16)),
            ("w2_weight_scale", (E, 1, 32)),
            ("w13_bias", (E, 64)),
        )
    }


def _layer(modules, stock, placed):
    """A layer holding ``stock`` experts, the ``placed`` stages IOD-placed."""
    layer = SimpleNamespace(**{k: v.clone() for k, v in stock.items()})
    for stage in placed:
        weight, scale = (getattr(layer, stage + s) for s in ("", "_scale"))
        weight.copy_(weight.flip(0))
        scale.copy_(scale.flip(0))
        modules.placed[weight.data_ptr()] = scale
    return layer


def _read(slots, slot):
    out = [torch.empty_like(t[slot]) for t in slots]
    slots.copy(slot, out)
    return out


def test_unplaced_layer_keeps_eplb_collector(modules):
    layer = _layer(modules, _stock(0), ())
    assert modules.iod.iod_expert_slots(layer, E) is None


@pytest.mark.parametrize("placed", [("w13_weight",), ("w13_weight", "w2_weight")])
def test_slots_move_experts_between_placed_and_unplaced(modules, placed):
    eplb = modules.eplb
    stock = _stock(1)
    src = _layer(modules, stock, placed)
    dst = _layer(modules, _stock(2), ())
    slots = modules.iod.iod_expert_slots(src, E)
    plain = eplb.ExpertSlots(eplb.collect_expert_views(dst, E))
    ref = eplb.ExpertSlots(eplb.collect_expert_views(SimpleNamespace(**stock), E))
    for slot in range(E):
        for a, b in zip(_read(slots, slot), _read(ref, slot)):
            assert torch.equal(a, b)
    # Placed -> unplaced, then back with experts permuted.
    perm = [2, 0, 3, 1]
    for slot, peer in enumerate(perm):
        plain.write(slice(slot, slot + 1), [t[None] for t in _read(slots, peer)])
    for name, tensor in stock.items():
        assert torch.equal(getattr(dst, name), tensor[perm])
    slots.write(slice(0, E), [t.clone() for t in plain])
    expected = _layer(modules, {k: v[perm] for k, v in stock.items()}, placed)
    for name in stock:
        assert torch.equal(getattr(src, name), getattr(expected, name))


class _LocalOnlyCommunicator:
    needs_recv_rows = False

    def set_stream(self, stream):
        pass

    def set_transfer_context(self, **kwargs):
        pass

    def add_send(self, *args):
        raise AssertionError("single-rank migration sends nothing")

    def add_recv(self, *args):
        raise AssertionError("single-rank migration receives nothing")

    def execute(self):
        pass


def test_migrate_and_commit_chunk_moves_placed_experts(modules):
    eplb = modules.eplb
    stock = _stock(3)
    layer = _layer(modules, stock, ("w13_weight", "w2_weight"))
    slots = modules.iod.iod_expert_slots(layer, E)
    perm = [3, 1, 0, 2]

    def meta(p2l):
        return SimpleNamespace(
            num_logical_experts=E, physical_to_logical_map=torch.tensor([p2l])
        )

    updated = []
    eplb.migrate_and_commit_chunk(
        layer_ids=[0],
        old_meta=meta(list(range(E))),
        new_meta=meta(perm),
        expert_weights_of_layer={0: slots},
        temp_buffers=[torch.empty_like(t) for t in slots],
        nnodes=1,
        rank=0,
        live_meta=SimpleNamespace(update=lambda m, ids, **kw: updated.append(ids)),
        communicator=_LocalOnlyCommunicator(),
    )
    assert updated == [[0]]
    expected = _layer(
        modules, {k: v[perm] for k, v in stock.items()}, ("w13_weight", "w2_weight")
    )
    for name in stock:
        assert torch.equal(getattr(layer, name), getattr(expected, name))


def test_bind_staging_only_for_staged_layers(modules):
    eplb = modules.eplb
    plain = {
        i: eplb.ExpertSlots(
            eplb.collect_expert_views(_layer(modules, _stock(i), ()), E)
        )
        for i in (4, 5)
    }
    assert eplb.bind_staging(plain) is None
    assert all(w.staging is None for w in plain.values())
    layers = {
        4: plain[4],
        5: modules.iod.iod_expert_slots(_layer(modules, _stock(6), ("w2_weight",)), E),
    }
    staging = eplb.bind_staging(layers)
    assert [t.shape for t in staging] == [t.shape for t in layers[4]]
    assert all(w.staging is staging for w in layers.values())


def test_sends_stage_each_slot_once_and_plain_sends_views(modules, monkeypatch):
    eplb = modules.eplb
    stock = _stock(7)
    slots = modules.iod.iod_expert_slots(_layer(modules, stock, ("w13_weight",)), E)
    staging = eplb.bind_staging({0: slots})
    copied = []
    copy = slots.copy
    monkeypatch.setattr(
        slots, "copy", lambda slot, out: copied.append(slot) or copy(slot, out)
    )
    plan = (
        [],
        [SimpleNamespace(src_slot=1, dst_slot=0)],
        [
            SimpleNamespace(local_slot=1, peer_rank=1, logical_expert_id=5),
            SimpleNamespace(local_slot=1, peer_rank=1, logical_expert_id=5),
            SimpleNamespace(local_slot=2, peer_rank=1, logical_expert_id=6),
        ],
        [],
    )
    monkeypatch.setattr(eplb, "_plan_single_layer_migration", lambda **kw: plan)
    sent = []
    comm = _LocalOnlyCommunicator()
    comm.add_send = lambda tensors, *args: sent.append(tensors)
    temp = [torch.empty_like(t) for t in slots]
    eplb._migrate_single_layer(
        routed_experts_weights=slots,
        temp_buffers=temp,
        old_p2l_layer=torch.arange(2 * E),
        new_p2l_layer=torch.arange(2 * E),
        num_local_physical_experts=E,
        num_gpu_per_node=2,
        rank=0,
        world_size=2,
        num_logical_experts=2 * E,
        communicator=comm,
    )
    # The local copy lands in temp, each sent slot is staged once.
    assert copied == [1, 1, 2]
    assert sent[0] is sent[1] and sent[2] is not sent[0]
    plain = eplb.ExpertSlots(eplb.collect_expert_views(SimpleNamespace(**stock), E))
    for tensors, slot in ((sent[0], 1), (sent[2], 2)):
        for t, s, ref in zip(tensors, staging, plain, strict=True):
            assert t.data_ptr() == s[slot].data_ptr() and torch.equal(t, ref[slot])
    for t, ref in zip(temp, plain, strict=True):
        assert torch.equal(t[0], ref[1])
    # Unstaged slots send live views, as before.
    assert all(t.data_ptr() == w[3].data_ptr() for t, w in zip(plain.send(3), plain))


def test_expert_weight_views_are_slots(modules):
    eplb = modules.eplb
    layer = _layer(modules, _stock(8), ())
    views = eplb.EPLBManager.expert_weight_views(layer, E)
    assert type(views) is eplb.ExpertSlots and len(views) == 5
    placed = _layer(modules, _stock(9), ("w13_weight",))
    slots = modules.iod.iod_expert_slots(placed, E)
    for provided in (list(slots), slots):
        placed.quant_method = SimpleNamespace(
            get_eplb_weight_views=lambda _, provided=provided: provided
        )
        got = eplb.EPLBManager.expert_weight_views(placed, E)
        assert isinstance(got, eplb.ExpertSlots) and list(got) == list(slots)
    assert got is slots
