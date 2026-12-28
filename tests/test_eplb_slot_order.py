# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# `EPLBConfig.slot_order` (atom/model_ops/eplb_slot_order.py, CPU): each GPU's
# slots by load and the GPUs that send its rows, on top of any placement policy.

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

torch = pytest.importorskip("torch")

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")
    slot_order = _load("atom.model_ops.eplb_slot_order")
    eplb_policy = _load("atom.model_ops.eplb_policy")
    EPLBConfig = _load("atom.config").EPLBConfig

LOGICAL, GPUS = 64, 8


def _load_of(seed=0, layers=2):
    # Heavy-tailed, no two experts alike, another permutation a layer.
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(layers):
        order = torch.randperm(LOGICAL, generator=g)
        load = torch.empty(LOGICAL, dtype=torch.int64)
        load[order] = torch.tensor([20000 // (i + 1) + i for i in range(LOGICAL)])
        rows.append(load)
    return torch.stack(rows)


class _Monitor:
    """The load window and pass observer of `ExpertLoadMonitor`, one rank."""

    def __init__(self, load):
        self.load = load
        self.count_all_steps = False  # ATOM_EPLB_DECODE_STATS
        self.pass_observer = None

    def set_pass_observer(self, observer):
        self.pass_observer = observer

    def dump_global_logical_load(self):
        return self.load


def _live(p2l, l2p, cnt, physical, gpus=GPUS):
    return eplb.ExpertLocationMetadata.from_rebalance_result(
        physical_to_logical_map=p2l,
        logical_to_physical_map=l2p,
        logical_replica_count=cnt,
        ep_size=gpus,
        ep_rank=0,
        max_num_replicas=physical - cnt.shape[1] + 1,
    )


def _trivial(physical, layers=2, logical=LOGICAL, gpus=GPUS):
    load = torch.ones(layers, logical, dtype=torch.int64)
    p2l, l2p, cnt = eplb.rebalance_experts(
        load,
        num_physical=physical,
        num_groups=1,
        num_nodes=1,
        num_gpus=gpus,
        enable_hierarchical=False,
    )
    return _live(p2l, l2p, cnt, physical, gpus)


def _ctx(live):
    layers = {
        i: SimpleNamespace(num_expert_group=1, quant_method=SimpleNamespace())
        for i in range(live.num_layers)
    }
    return eplb_policy.PlanContext(
        live=live, moe_layers=layers, num_nodes=1, dp_size=live.ep_size
    )


def _commit(live, plan):
    """The live placement after ``plan`` commits (``ExpertLocationMetadata``
    as `EPLBManager._new_metadata` builds it); checks the maps agree."""
    new = _live(
        plan.physical_to_logical,
        plan.logical_to_physical,
        plan.replica_count,
        live.num_physical_experts,
        live.ep_size,
    )
    p2l, l2p, cnt = (
        new.physical_to_logical_map,
        new.logical_to_physical_map,
        new.logical_replica_count,
    )
    for layer in range(new.num_layers):
        for e in range(new.num_logical_experts):
            slots = l2p[layer, e, : int(cnt[layer, e])].long()
            assert (slots >= 0).all()
            assert (p2l[layer, slots] == e).all()
            assert int((p2l[layer] == e).sum()) == int(cnt[layer, e])
    return new


def _per_gpu(row, gpus=GPUS):
    per = len(row) // gpus
    return [sorted(row[g * per : (g + 1) * per]) for g in range(gpus)]


def _keys(row, load, cnt, gpus=GPUS):
    """Each slot's per-replica load, by the GPUs without a replica."""
    per = len(row) // gpus
    out = []
    for e in row:
        without = sum(e not in row[g * per : (g + 1) * per] for g in range(gpus))
        out.append(load[e] / cnt[e] * (gpus + 2 * without))
    return out


def _assert_remote_first(row, load, cnt, gpus=GPUS):
    keys, per = _keys(row, load, cnt, gpus), len(row) // gpus
    for g in range(gpus):
        own = keys[g * per : (g + 1) * per]
        assert own == sorted(own, reverse=True)


def test_remote_first_order():
    # Two GPUs of four slots. Expert 0 is on both: no other GPU sends its rows,
    # so it counts for half of an expert on one GPU: behind expert 2 though its
    # replicas have more load, before the colder ones. A tie is as in the row.
    row = [0, 1, 2, 3, 4, 0, 5, 6]
    load = [100.0, 10.0, 30.0, 10.0, 5.0, 7.0, 9.0]
    count = [2, 1, 1, 1, 1, 1, 1]
    order = slot_order.remote_first_order(row, load, count, 4)
    assert [row[s] for s in order] == [2, 0, 1, 3, 0, 6, 5, 4]


@pytest.mark.parametrize("policy", ("naive", "biased"))
@pytest.mark.parametrize("redundant", (0, 8, 16))
def test_a_plan_holds_the_policys_experts_remote_first(policy, redundant):
    live, load = _trivial(LOGICAL + redundant), _load_of()
    want = eplb.make_placement_policy(policy).plan(_Monitor(load), _ctx(live))
    wrapped = eplb.make_placement_policy(policy, "remote_first")
    assert isinstance(wrapped, slot_order.SlotOrderPolicy)
    plan = wrapped.plan(_Monitor(load), _ctx(live))
    assert torch.equal(plan.replica_count, want.replica_count)
    assert plan.layer_ids == want.layer_ids
    new = _commit(live, plan)
    for layer in range(2):
        row = new.physical_to_logical_map[layer].tolist()
        assert _per_gpu(row) == _per_gpu(want.physical_to_logical[layer].tolist())
        _assert_remote_first(
            row, load[layer].tolist(), plan.replica_count[layer].tolist()
        )
        # A replica keeps its number: rows spread over them as in the policy's
        # plan, onto the same GPUs.
        per = len(row) // GPUS
        a, b = new.logical_to_physical_map[layer], want.logical_to_physical[layer]
        a = a[:, : b.shape[1]]
        assert torch.equal(a >= 0, b >= 0)
        assert torch.equal(a[a >= 0] // per, b[b >= 0].to(a.dtype) // per)


@pytest.mark.parametrize("gpus,ordered", ((8, False), (2, True)))
def test_a_placement_learned_on_decode_keeps_the_policys_order_on_ep8(gpus, ordered):
    # AITER's EP8 decode schedule sends every row before the GEMMs start.
    live = _trivial(LOGICAL + 8, gpus=gpus)
    monitor = _Monitor(_load_of())
    monitor.count_all_steps = True
    want = eplb.make_placement_policy("biased").plan(monitor, _ctx(live))
    plan = eplb.make_placement_policy("biased", "remote_first").plan(
        monitor, _ctx(live)
    )
    same = torch.equal(plan.physical_to_logical, want.physical_to_logical)
    assert same is not ordered
    _commit(live, plan)


def test_without_replicas_naives_order_stands():
    # Also why a draft placement (`naive`, no replicas) is not wrapped.
    live, load = _trivial(LOGICAL), _load_of()
    want = eplb.make_placement_policy("naive").plan(_Monitor(load), _ctx(live))
    plan = eplb.make_placement_policy("naive", "remote_first").plan(
        _Monitor(load), _ctx(live)
    )
    assert torch.equal(plan.physical_to_logical, want.physical_to_logical)


def test_rows_eplb_does_not_place_are_left_alone():
    # A dense layer before the first MoE one (row 0 here) is in the maps but
    # not in ctx.moe_layers: never ordered, never added to layer_ids.
    live, load = _trivial(LOGICAL + 16), _load_of()
    ctx = _ctx(live)
    del ctx.moe_layers[0]
    want = eplb.make_placement_policy("biased").plan(_Monitor(load), ctx)
    plan = eplb.make_placement_policy("biased", "remote_first").plan(
        _Monitor(load), ctx
    )
    assert plan.layer_ids == [1]
    assert torch.equal(plan.physical_to_logical[0], want.physical_to_logical[0])
    _assert_remote_first(
        plan.physical_to_logical[1].tolist(),
        load[1].tolist(),
        plan.replica_count[1].tolist(),
    )
    _commit(live, plan)


def test_same_experts_a_gpu_keep_their_live_order():
    # biased with an unchanged hot set keeps its placement; ordered once, a
    # later plan on other loads keeps the live slots: nothing moves.
    live, load = _trivial(LOGICAL + 2 * GPUS), _load_of()
    wrapped = eplb.make_placement_policy("biased", "remote_first")
    monitor = _Monitor(load)
    live = _commit(live, wrapped.plan(monitor, _ctx(live)))
    hot = torch.topk(load, 2, dim=1).indices
    other = _load_of(3).clamp(max=int(load.gather(1, hot).min()) - 1)
    other.scatter_(1, hot, load.gather(1, hot))
    monitor.load = other
    plan = wrapped.plan(monitor, _ctx(live))
    assert torch.equal(plan.physical_to_logical, live.physical_to_logical_map)
    assert torch.equal(
        _commit(live, plan).logical_to_physical_map, live.logical_to_physical_map
    )
    assert plan.layer_ids  # an empty list would stop rebalancing for good


@pytest.mark.parametrize(
    "redundant,first,then",
    (
        # Cold expert 0 gets three replicas, hot 6 and 7 two each.
        (4, [100, 1, 1, 1, 1, 1, 1000, 900], [1, 100, 1, 1, 1, 1, 1000, 900]),
        # Expert 1, not hot (one hot slot a GPU: 3), is on both GPUs too.
        (2, [1, 900, 1, 1000, 1, 1, 1, 1], [800, 900, 1, 1000, 1, 1, 1, 1]),
    ),
)
def test_biased_keeps_its_placement_as_without_a_slot_order(redundant, first, then):
    # biased keeps the live placement while its hot experts stay the same,
    # whatever the replica counts of the others.
    def plans(slot_order_name):
        live = _trivial(8 + redundant, layers=1, logical=8, gpus=2)
        policy = eplb.make_placement_policy("biased", slot_order_name)
        monitor, rows = _Monitor(torch.tensor([first])), []
        for load in (first, then):
            monitor.load = torch.tensor([load])
            plan = policy.plan(monitor, _ctx(live))
            live = _commit(live, plan)
            rows.append(live.physical_to_logical_map[0].tolist())
        return rows

    plain, ordered = plans("none"), plans("remote_first")
    assert plain[0] == plain[1]
    assert ordered[0] == ordered[1]
    assert _per_gpu(ordered[0], 2) == _per_gpu(plain[0], 2)


def test_a_live_placement_not_yet_ordered_is_ordered_in_place():
    # The same experts a GPU, but the live order is the policy's: ordered once.
    live, load = _trivial(LOGICAL + 16), _load_of()
    live = _commit(
        live, eplb.make_placement_policy("biased").plan(_Monitor(load), _ctx(live))
    )
    wrapped = eplb.make_placement_policy("biased", "remote_first")
    plan = wrapped.plan(_Monitor(load), _ctx(live))
    new = _commit(live, plan)
    for layer in range(2):
        row = new.physical_to_logical_map[layer].tolist()
        assert row != live.physical_to_logical_map[layer].tolist()
        assert _per_gpu(row) == _per_gpu(live.physical_to_logical_map[layer].tolist())
        _assert_remote_first(
            row, load[layer].tolist(), plan.replica_count[layer].tolist()
        )


class _PermutePolicy(eplb_policy.PlacementPolicy):
    """Swaps two experts across GPU 0 and 1 in layer 0 only, swap-style: a
    one-replica map, ``layer_ids`` the moved layers, its own pass observer."""

    def __init__(self, load):
        self.load = load

    def start(self, monitor, live):
        monitor.set_pass_observer(lambda c, **kw: None)

    def stop(self, monitor):
        monitor.set_pass_observer(None)

    def order_load(self, plan):
        return self.load

    def plan(self, monitor, ctx):
        p2l = ctx.live.physical_to_logical_map.clone()
        per = p2l.shape[1] // GPUS
        p2l[0, 0], p2l[0, per] = p2l[0, per].clone(), p2l[0, 0].clone()
        l2p = torch.empty(p2l.shape[0], p2l.shape[1], 1, dtype=torch.int32)
        for layer in range(p2l.shape[0]):
            l2p[layer, p2l[layer].long(), 0] = torch.arange(
                p2l.shape[1], dtype=torch.int32
            )
        return eplb_policy.PlacementPlan(
            physical_to_logical=p2l,
            logical_to_physical=l2p,
            replica_count=torch.ones_like(p2l),
            layer_ids=[0],
        )


def test_a_swap_style_policy_orders_moved_and_unordered_layers():
    live, load = _trivial(LOGICAL), _load_of()
    wrapped = slot_order.SlotOrderPolicy(_PermutePolicy(load))
    monitor = _Monitor(load)
    wrapped.start(monitor, live)
    assert monitor.pass_observer is not None  # the inner policy's
    plan = wrapped.plan(monitor, _ctx(live))
    # Layer 1 moved no expert, but its live order is not remote-first yet.
    assert plan.layer_ids == [0, 1]
    live = _commit(live, plan)
    for layer in range(2):
        _assert_remote_first(
            live.physical_to_logical_map[layer].tolist(),
            load[layer].tolist(),
            [1] * LOGICAL,
        )
    wrapped.stop(monitor)
    assert monitor.pass_observer is None


def test_swap_picks_its_order_load_only_when_asked():
    # Reading the counts back is a device sync: none unless a slot order asks.
    policy = eplb.SwapPolicy()
    prefill, decode = torch.tensor([[3, 1]]), torch.tensor([[0, 2]])
    policy.planned_counts = (prefill, decode)
    assert policy.order_load(None) is decode
    policy.planned_counts = (prefill, torch.zeros_like(decode))
    assert policy.order_load(None) is prefill


def test_config_and_factory():
    assert EPLBConfig().slot_order == "none"
    assert EPLBConfig.from_dict({"slot_order": "REMOTE_FIRST"}).slot_order == (
        "remote_first"
    )
    with pytest.raises(AssertionError, match="slot_order"):
        EPLBConfig.from_dict({"slot_order": "middle"})
    # "none" is the policy itself, no wrapper.
    plain = eplb.make_placement_policy("biased")
    assert isinstance(plain, eplb.RebalancePolicy)
    assert plain.place_layer is eplb.resolve_placement_policy("biased")
    swap = eplb.make_placement_policy("swap", "remote_first")
    assert isinstance(swap.inner, eplb.SwapPolicy)
    assert swap.places_all_layers and not swap.gated


def test_the_configured_slot_order_reaches_the_target_placement(monkeypatch):
    # EPLBConfig.slot_order -> the manager (a new one when it changes) -> the
    # target placement's policy; "none" leaves the policy unwrapped.
    cfg = SimpleNamespace(
        eplb_enable=True,
        eplb_config=EPLBConfig.from_dict({"slot_order": "remote_first"}),
    )
    monkeypatch.setattr(eplb, "get_current_atom_config", lambda: cfg)
    monkeypatch.setattr(eplb, "_MANAGER", None)
    monkeypatch.setattr(eplb, "_MONITOR", None)
    monkeypatch.setattr(eplb, "_PLACED_LAYERS", {})
    ordered = eplb._get_configured_eplb_manager()
    assert isinstance(ordered.target.policy, slot_order.SlotOrderPolicy)
    cfg.eplb_config.slot_order = "none"
    plain = eplb._get_configured_eplb_manager()
    assert plain is not ordered
    assert not isinstance(plain.target.policy, slot_order.SlotOrderPolicy)
