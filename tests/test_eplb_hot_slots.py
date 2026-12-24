# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for `EPLBConfig.hot_slots_middle` (atom/model_ops/eplb.py, CPU): a GPU's
# slots ordered by load, the hottest expert in the middle.

import pytest
from aiter_stub import atom_without_aiter

torch = pytest.importorskip("torch")

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")
    EPLBConfig = _load("atom.config").EPLBConfig

LOGICAL, GPUS = 64, 8


def _load_of(seed=0):
    # Heavy-tailed, no two experts alike.
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(LOGICAL, generator=g)
    load = torch.empty(LOGICAL, dtype=torch.int64)
    load[order] = torch.tensor([20000 // (i + 1) + i for i in range(LOGICAL)])
    return load


def _held(p2l):
    return [sorted(row) for row in p2l.view(GPUS, -1).tolist()]


@pytest.mark.parametrize("policy", ("naive", "biased"))
@pytest.mark.parametrize("redundant", (0, 8, 16))
def test_same_experts_a_gpu_in_load_order(policy, redundant):
    base = eplb.resolve_placement_policy(policy)
    load, size = _load_of(), LOGICAL + redundant
    p2l, phyrank, logcnt = eplb.hot_slots_middle(base)(load, size, GPUS)
    want_p2l, _, want_cnt = base(load, size, GPUS)
    assert _held(p2l) == _held(want_p2l)
    assert torch.equal(logcnt, want_cnt)
    # Every replica keeps a rank of its own, and the map the routes read builds.
    l2p = eplb._build_logical_to_physical_map(p2l[None], phyrank[None], logcnt[None])
    for e in range(LOGICAL):
        slots = l2p[0, e, : int(logcnt[e])]
        assert (p2l[slots.long()] == e).all()
    per_replica = load[p2l.long()] / logcnt[p2l.long()]
    for own in per_replica.view(GPUS, -1).tolist():
        top = own.index(max(own))
        assert abs(top - len(own) // 2) <= 1
        assert own[: top + 1] == sorted(own[: top + 1])
        assert own[top:] == sorted(own[top:], reverse=True)


def test_biased_keeps_a_placement_with_the_same_hot_set():
    place = eplb.hot_slots_middle(eplb.resolve_placement_policy("biased"))
    load, size = _load_of(), LOGICAL + 2 * GPUS
    p2l, _, _ = place(load, size, GPUS)
    # The same two hottest experts, the others' load changed: no expert moves.
    hot = torch.topk(load, 2).indices
    other = _load_of(3).clamp(max=int(load[hot].min()) - 1)
    other[hot] = load[hot]
    again, phyrank, logcnt = place(other, size, GPUS, p2l)
    assert torch.equal(again, p2l)
    eplb._build_logical_to_physical_map(again[None], phyrank[None], logcnt[None])
    # Another hot set is placed anew.
    moved = other.clone()
    moved[hot[0]] = 0
    assert not torch.equal(place(moved, size, GPUS, p2l)[0], p2l)


def test_config():
    assert EPLBConfig().hot_slots_middle is False
    cfg = EPLBConfig.from_dict({"placement_policy": "biased", "hot_slots_middle": True})
    assert cfg.hot_slots_middle is True
    with pytest.raises(AssertionError, match="hot_slots_middle"):
        EPLBConfig.from_dict({"placement_policy": "swap", "hot_slots_middle": True})
    with pytest.raises(TypeError, match="hot_slots_middle"):
        EPLBConfig.from_dict({"hot_slots_middle": "true"})


def test_policy_factory():
    default = eplb.make_placement_policy("biased")
    assert default.place_layer is eplb.resolve_placement_policy("biased")
    placed = eplb.make_placement_policy("biased", True).place_layer(
        _load_of(), LOGICAL + GPUS, GPUS
    )
    want = eplb.hot_slots_middle(eplb.resolve_placement_policy("biased"))(
        _load_of(), LOGICAL + GPUS, GPUS
    )
    assert all(torch.equal(a, b) for a, b in zip(placed, want))
