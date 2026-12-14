# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of the weight arena: storages moved into one buffer, tensors
rebound in place, sharing kept."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from atom.parallel_switch.arena import ALIGN, adopt, views_in_arena


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 6)
        self.lin = nn.Linear(6, 5)
        self.head = nn.Linear(6, 10, bias=False)
        self.head.weight = self.emb.weight  # tied
        self.register_buffer("scale", torch.arange(3, dtype=torch.float16))
        # a post-load step that rebinds a weight as a plain tensor attribute
        self.packed = torch.arange(7, dtype=torch.uint8)
        # a view of another weight held as an attribute
        self.lin_rows = self.lin.weight[1:3]


def test_adopt_rebinds_in_place():
    torch.manual_seed(0)
    m = _Toy()
    before = {n: t.detach().clone() for n, t in m.state_dict().items()}
    packed, rows = m.packed.clone(), m.lin_rows.detach().clone()
    params = {n: id(p) for n, p in m.named_parameters()}
    x = torch.tensor([1, 4])
    y0 = m.lin(m.emb(x))

    arena, table = adopt(m, arena_bytes=1 << 12)
    assert arena.numel() == 1 << 12
    assert views_in_arena(m, arena) == []
    for n, t in m.state_dict().items():
        assert torch.equal(t, before[n]), n
    assert torch.equal(m.packed, packed)
    assert torch.equal(m.lin_rows, rows)
    # same Parameter objects, tie kept
    assert {n: id(p) for n, p in m.named_parameters()} == params
    assert m.head.weight.data_ptr() == m.emb.weight.data_ptr()
    # one storage per region: torch.compile does not see weights as views of
    # each other
    assert m.lin.weight.untyped_storage()._cdata != m.lin.bias.untyped_storage()._cdata
    # the view still aliases its base inside the arena
    assert m.lin_rows.data_ptr() == m.lin.weight[1].data_ptr()
    assert torch.equal(m.lin(m.emb(x)), y0)
    for r in table.regions:
        assert r.offset % ALIGN == 0
    # writes through the arena reach the module
    reg = table.region_of("lin.bias")
    arena[reg.offset : reg.offset + reg.nbytes].zero_()
    assert not m.lin.bias.any()


def test_adopt_parks_the_weights_in_host_memory_when_short(monkeypatch):
    import atom.parallel_switch.arena as arena_mod

    torch.manual_seed(0)
    m = _Toy()
    before = {n: t.detach().clone() for n, t in m.state_dict().items()}
    old = m.lin.weight.untyped_storage()
    x = torch.tensor([1, 4])
    y0 = m.lin(m.emb(x))
    monkeypatch.setattr(arena_mod, "_short_of", lambda dev, n: True)
    arena, _ = adopt(m, arena_bytes=1 << 12)
    assert old.nbytes() == 0  # the old weights were freed before the arena
    assert views_in_arena(m, arena) == []
    for n, t in m.state_dict().items():
        assert torch.equal(t, before[n]), n
    assert m.head.weight.data_ptr() == m.emb.weight.data_ptr()
    assert m.lin_rows.data_ptr() == m.lin.weight[1].data_ptr()
    assert torch.equal(m.lin(m.emb(x)), y0)


def test_adopt_include_filter():
    m = _Toy()
    arena, table = adopt(m, include=lambda n, t: n != "scale")
    assert views_in_arena(m, arena) == ["scale"]
    assert all("scale" not in r.names for r in table.regions)


def test_adopt_at_given_offsets_into_existing_arena():
    m = _Toy()
    w = m.lin.weight.detach().clone()
    shared = torch.zeros(1 << 12, dtype=torch.uint8)
    offs = {
        "emb.weight": 2048,
        "lin.weight": 0,
        "lin.bias": 512,
        "scale": 768,
        "packed": 1024,
    }
    arena, table = adopt(m, arena=shared, offsets=offs, copy=False)
    assert arena.data_ptr() == shared.data_ptr()
    assert table.region_of("lin.weight").offset == 0
    assert m.lin.weight.data_ptr() == shared.data_ptr()
    assert not m.lin.weight.any()  # not copied: the bytes come with a switch
    shared[: w.numel() * 4].copy_(w.view(-1).view(torch.uint8))
    assert torch.equal(m.lin.weight, w)
    with pytest.raises(ValueError):
        adopt(_Toy(), offsets={**offs, "lin.bias": 8})  # overlaps lin.weight
