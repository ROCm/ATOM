# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of EPLB slots for IOD-placed MoE weights (reversed-slot stand-in)."""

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
    placed, reads = {}, []

    def read_experts(w, s, experts, out_w, out_s):
        reads.append((w.data_ptr(), len(experts)))
        if placed.get(w.data_ptr()) is not s:
            raise ValueError("not IOD-placed together")
        out_w.copy_(w.flip(0)[experts])
        out_s.copy_(s.flip(0)[experts])

    def write_experts(w, s, experts, src_w, src_s):
        if placed.get(w.data_ptr()) is not s:
            raise ValueError("not IOD-placed together")
        w[E - 1 - experts], s[E - 1 - experts] = src_w, src_s

    for name, fn in (
        ("is_placed", lambda w: w.data_ptr() in placed),
        ("read_experts", read_experts),
        ("write_experts", write_experts),
    ):
        monkeypatch.setattr(iod_placement, name, fn)
    return SimpleNamespace(eplb=eplb, iod=iod_placement, placed=placed, reads=reads)


def _stock(seed):
    g = torch.Generator().manual_seed(seed)
    spec = (
        ("w13_weight", (E, 64, 16)),
        ("w13_weight_scale", (E, 2, 32)),
        ("w2_weight", (E, 32, 16)),
        ("w2_weight_scale", (E, 1, 32)),
        ("w13_bias", (E, 64)),
    )
    return {k: torch.randint(256, s, dtype=torch.uint8, generator=g) for k, s in spec}


def _layer(modules, stock, placed):
    layer = SimpleNamespace(**{k: v.clone() for k, v in stock.items()})
    for stage in placed:
        w, s = getattr(layer, stage), getattr(layer, stage + "_scale")
        w.copy_(w.flip(0))
        s.copy_(s.flip(0))
        modules.placed[w.data_ptr()] = s
    return layer


def _read(slots, slot):
    out = [torch.empty_like(t[slot]) for t in slots]
    slots.copy(slot, out)
    return out


def _local_comm(add_send=None):
    def fail(*_):
        raise AssertionError("single-rank migration sends/receives nothing")

    def noop(*_, **__):
        return None

    return SimpleNamespace(
        needs_recv_rows=False,
        set_stream=noop,
        set_transfer_context=noop,
        add_send=add_send or fail,
        add_recv=fail,
        execute=noop,
    )


def test_unplaced_layer_keeps_eplb_collector(modules):
    assert modules.iod.iod_expert_slots(_layer(modules, _stock(0), ()), E) is None


@pytest.mark.parametrize("placed", [("w13_weight",), ("w13_weight", "w2_weight")])
def test_slots_move_experts_between_placed_and_unplaced(modules, placed):
    eplb, stock = modules.eplb, _stock(1)
    src, dst = _layer(modules, stock, placed), _layer(modules, _stock(2), ())
    modules.reads.clear()
    slots = modules.iod.iod_expert_slots(src, E)
    assert modules.reads == [(getattr(src, s).data_ptr(), 0) for s in placed]
    bad = _layer(modules, stock, ("w13_weight",))
    bad.w13_weight_scale = bad.w13_weight_scale.clone()
    with pytest.raises(ValueError, match="not IOD-placed together"):
        modules.iod.iod_expert_slots(bad, E)
    plain = eplb.ExpertSlots(eplb.collect_expert_views(dst, E))
    ref = eplb.ExpertSlots(eplb.collect_expert_views(SimpleNamespace(**stock), E))
    for slot in range(E):
        assert all(
            torch.equal(a, b) for a, b in zip(_read(slots, slot), _read(ref, slot))
        )
    perm = [2, 0, 3, 1]
    for slot, peer in enumerate(perm):
        plain.write(slice(slot, slot + 1), [t[None] for t in _read(slots, peer)])
    assert all(torch.equal(getattr(dst, k), v[perm]) for k, v in stock.items())
    slots.write(slice(0, E), [t.clone() for t in plain])
    exp = _layer(modules, {k: v[perm] for k, v in stock.items()}, placed)
    assert all(torch.equal(getattr(src, k), getattr(exp, k)) for k in stock)


@pytest.mark.parametrize("num_local,perm", [(E, [3, 1, 0, 2]), (E - 1, [2, 0, 1])])
def test_migrate_and_commit_chunk_moves_placed_experts(modules, num_local, perm):
    eplb, stock = modules.eplb, _stock(3)
    layer = _layer(modules, stock, ("w13_weight", "w2_weight"))
    slots = modules.iod.iod_expert_slots(layer, num_local)
    updated, temp = [], [torch.empty_like(t) for t in slots]
    old_m = SimpleNamespace(
        num_logical_experts=num_local,
        physical_to_logical_map=torch.tensor([list(range(num_local))]),
    )
    new_m = SimpleNamespace(
        num_logical_experts=num_local, physical_to_logical_map=torch.tensor([perm])
    )
    live = SimpleNamespace(update=lambda _m, ids, **kw: updated.append(ids))
    eplb.migrate_and_commit_chunk(
        layer_ids=[0],
        old_meta=old_m,
        new_meta=new_m,
        expert_weights_of_layer={0: slots},
        temp_buffers=temp,
        nnodes=1,
        rank=0,
        live_meta=live,
        communicator=_local_comm(),
    )
    assert updated == [[0]]
    full = perm + list(range(num_local, E))
    exp = _layer(
        modules, {k: v[full] for k, v in stock.items()}, ("w13_weight", "w2_weight")
    )
    assert all(torch.equal(getattr(layer, k), getattr(exp, k)) for k in stock)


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
    w2 = modules.iod.iod_expert_slots(_layer(modules, _stock(6), ("w2_weight",)), E)
    layers = {4: plain[4], 5: w2}
    staging = eplb.bind_staging(layers)
    assert [t.shape for t in staging] == [t.shape for t in layers[4]]
    assert all(w.staging is staging for w in layers.values())


def test_sends_stage_each_slot_once_and_plain_sends_views(modules, monkeypatch):
    eplb, stock = modules.eplb, _stock(7)
    slots = modules.iod.iod_expert_slots(_layer(modules, stock, ("w13_weight",)), E)
    staging = eplb.bind_staging({0: slots})
    copied, copy = [], slots.copy
    monkeypatch.setattr(slots, "copy", lambda s, o: copied.append(s) or copy(s, o))
    s1 = SimpleNamespace(local_slot=1, peer_rank=1, logical_expert_id=5)
    s2 = SimpleNamespace(local_slot=2, peer_rank=1, logical_expert_id=6)
    plan = ([], [SimpleNamespace(src_slot=1, dst_slot=0)], [s1, s1, s2], [])
    monkeypatch.setattr(eplb, "_plan_single_layer_migration", lambda **kw: plan)
    sent, temp, a = [], [torch.empty_like(t) for t in slots], torch.arange(2 * E)
    comm = _local_comm(lambda ts, *_: sent.append(ts))
    eplb._migrate_single_layer(slots, temp, a, a, E, 2, 0, 2, 2 * E, communicator=comm)
    assert copied == [1, 1, 2] and sent[0] is sent[1] and sent[2] is not sent[0]
    plain = eplb.ExpertSlots(eplb.collect_expert_views(SimpleNamespace(**stock), E))
    for tensors, slot in ((sent[0], 1), (sent[2], 2)):
        for t, s, ref in zip(tensors, staging, plain, strict=True):
            assert t.data_ptr() == s[slot].data_ptr() and torch.equal(t, ref[slot])
    assert all(torch.equal(t[0], ref[1]) for t, ref in zip(temp, plain, strict=True))
    assert all(t.data_ptr() == w[3].data_ptr() for t, w in zip(plain.send(3), plain))


def test_expert_weight_views_are_slots(modules):
    eplb = modules.eplb
    views = eplb.EPLBManager.expert_weight_views(_layer(modules, _stock(8), ()), E)
    assert type(views) is eplb.ExpertSlots and len(views) == 5
    placed = _layer(modules, _stock(9), ("w13_weight",))
    slots = modules.iod.iod_expert_slots(placed, E)
    for provided in (list(slots), slots):
        placed.quant_method = SimpleNamespace(
            get_eplb_weight_views=lambda _, p=provided: p
        )
        got = eplb.EPLBManager.expert_weight_views(placed, E)
        assert isinstance(got, eplb.ExpertSlots) and list(got) == list(slots)
    assert got is slots
