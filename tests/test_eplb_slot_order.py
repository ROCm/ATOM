# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# `EPLBConfig.slot_order` (atom/model_ops/eplb_slot_order.py, CPU): each GPU's
# slots ordered by load on top of any placement policy, the hottest expert in
# the middle, where the forwards' rows reach MegaMoE's large-input kernel.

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


class _Method:
    """A MoE layer's ``quant_method``: the large-input route from ``large``
    rows a rank (None: no model)."""

    def __init__(self, large=None):
        self.large = large
        self.asked = []

    def slot_ordered_route(self, rows):
        self.asked.append(rows)
        return None if self.large is None else rows >= self.large


class _Monitor:
    """The load window and pass observer of `ExpertLoadMonitor`, one rank."""

    def __init__(self, load):
        self.load = load
        self.pass_observer = None

    def set_pass_observer(self, observer):
        self.pass_observer = observer

    def all_reduce_counts(self, local):
        return local.to(torch.int64)

    def dump_global_logical_load(self):
        return self.load

    def forward(self, rows, decode=True):
        if self.pass_observer is not None:
            self.pass_observer(
                None,
                prefill_tokens=0 if decode else rows,
                decode_tokens=rows if decode else 0,
            )


def _live(p2l, l2p, cnt, physical):
    return eplb.ExpertLocationMetadata.from_rebalance_result(
        physical_to_logical_map=p2l,
        logical_to_physical_map=l2p,
        logical_replica_count=cnt,
        ep_size=GPUS,
        ep_rank=0,
        max_num_replicas=physical - LOGICAL + 1,
    )


def _trivial(physical, layers=2):
    load = torch.ones(layers, LOGICAL, dtype=torch.int64)
    p2l, l2p, cnt = eplb.rebalance_experts(
        load,
        num_physical=physical,
        num_groups=1,
        num_nodes=1,
        num_gpus=GPUS,
        enable_hierarchical=False,
    )
    return _live(p2l, l2p, cnt, physical)


def _ctx(live, method):
    layers = {
        i: SimpleNamespace(num_expert_group=1, quant_method=method)
        for i in range(live.num_layers)
    }
    return eplb_policy.PlanContext(
        live=live, moe_layers=layers, num_nodes=1, dp_size=GPUS
    )


def _commit(live, plan):
    """The live placement after ``plan`` commits (``ExpertLocationMetadata``
    as `EPLBManager._new_metadata` builds it); checks the maps agree."""
    new = _live(
        plan.physical_to_logical,
        plan.logical_to_physical,
        plan.replica_count,
        live.num_physical_experts,
    )
    p2l, l2p, cnt = (
        new.physical_to_logical_map,
        new.logical_to_physical_map,
        new.logical_replica_count,
    )
    for layer in range(new.num_layers):
        for e in range(LOGICAL):
            slots = l2p[layer, e, : int(cnt[layer, e])].long()
            assert (slots >= 0).all()
            assert (p2l[layer, slots] == e).all()
            assert int((p2l[layer] == e).sum()) == int(cnt[layer, e])
    return new


def _per_gpu(row):
    per = len(row) // GPUS
    return [sorted(row[g * per : (g + 1) * per]) for g in range(GPUS)]


def _assert_hot_middle(p2l_row, load_row, cnt_row):
    per = len(p2l_row) // GPUS
    for g in range(GPUS):
        own = [load_row[e] / cnt_row[e] for e in p2l_row[g * per : (g + 1) * per]]
        top = own.index(max(own))
        assert abs(top - (per - 1) // 2) <= 1
        assert own[: top + 1] == sorted(own[: top + 1])
        assert own[top:] == sorted(own[top:], reverse=True)


def test_hot_middle_order():
    load = [5.0, 1.0, 9.0, 3.0, 7.0]
    order = slot_order.hot_middle_order(load, list(range(5)))
    assert [load[s] for s in order] == [1.0, 5.0, 9.0, 7.0, 3.0]
    assert sorted(order) == list(range(5))


@pytest.mark.parametrize("policy", ("naive", "biased"))
@pytest.mark.parametrize("redundant", (0, 8, 16))
def test_ordered_plan_holds_the_policys_experts_in_hot_middle_order(policy, redundant):
    physical = LOGICAL + redundant
    live, load = _trivial(physical), _load_of()
    inner = eplb.make_placement_policy(policy)
    want = inner.plan(_Monitor(load), _ctx(live, _Method()))
    wrapped = eplb.make_placement_policy(policy, "hot_middle", 0)
    assert isinstance(wrapped, slot_order.SlotOrderPolicy)
    monitor = _Monitor(load)
    wrapped.start(monitor, live)
    monitor.forward(700)
    plan = wrapped.plan(monitor, _ctx(live, _Method(large=513)))
    assert torch.equal(plan.replica_count, want.replica_count)
    assert plan.layer_ids == want.layer_ids
    new = _commit(live, plan)
    for layer in range(2):
        row = new.physical_to_logical_map[layer].tolist()
        assert _per_gpu(row) == _per_gpu(want.physical_to_logical[layer].tolist())
        _assert_hot_middle(
            row, load[layer].tolist(), plan.replica_count[layer].tolist()
        )


def test_below_the_large_input_route_the_policys_order_stands():
    live, load = _trivial(LOGICAL + 8), _load_of()
    want = eplb.make_placement_policy("naive").plan(
        _Monitor(load), _ctx(live, _Method())
    )
    method = _Method(large=513)
    wrapped = eplb.make_placement_policy("naive", "hot_middle")
    monitor = _Monitor(load)
    wrapped.start(monitor, live)
    for rows in (300, 400, 500):
        monitor.forward(rows)
    monitor.forward(0)  # no rows: not a forward of the mean
    plan = wrapped.plan(monitor, _ctx(live, method))
    assert method.asked == [400]
    assert torch.equal(plan.physical_to_logical, want.physical_to_logical)
    # No row model and no slot_order_min_rows: the policy's order too.
    monitor.forward(900)
    plan = wrapped.plan(monitor, _ctx(live, _Method()))
    assert torch.equal(plan.physical_to_logical, want.physical_to_logical)


def test_slot_order_min_rows_replaces_the_kernels_threshold_only():
    live, load = _trivial(LOGICAL + 8), _load_of()
    want = eplb.make_placement_policy("naive").plan(
        _Monitor(load), _ctx(live, _Method())
    )
    method = _Method(large=10**9)
    wrapped = eplb.make_placement_policy("naive", "hot_middle", 256)
    monitor = _Monitor(load)
    wrapped.start(monitor, live)
    monitor.forward(300)
    plan = wrapped.plan(monitor, _ctx(live, method))
    assert method.asked == [300]
    _assert_hot_middle(
        plan.physical_to_logical[0].tolist(),
        load[0].tolist(),
        plan.replica_count[0].tolist(),
    )
    # A backend that takes no slot order (answers None) keeps the policy's
    # order whatever slot_order_min_rows says.
    wrapped = eplb.make_placement_policy("naive", "hot_middle", 256)
    wrapped.start(monitor, live)
    monitor.forward(300)
    plan = wrapped.plan(monitor, _ctx(live, _Method()))
    assert torch.equal(plan.physical_to_logical, want.physical_to_logical)


def test_rows_eplb_does_not_place_are_left_alone():
    # A dense layer before the first MoE one (row 0 here) is in the maps but
    # not in ctx.moe_layers: never ordered, never added to layer_ids.
    live, load = _trivial(LOGICAL + 8), _load_of()
    method = _Method(large=1)
    ctx = eplb_policy.PlanContext(
        live=live,
        moe_layers={1: SimpleNamespace(num_expert_group=1, quant_method=method)},
        num_nodes=1,
        dp_size=GPUS,
    )
    want = eplb.make_placement_policy("naive").plan(_Monitor(load), ctx)
    wrapped = eplb.make_placement_policy("naive", "hot_middle")
    monitor = _Monitor(load)
    wrapped.start(monitor, live)
    monitor.forward(700)
    plan = wrapped.plan(monitor, ctx)
    assert 0 not in plan.layer_ids
    assert torch.equal(plan.physical_to_logical[0], want.physical_to_logical[0])
    _assert_hot_middle(
        plan.physical_to_logical[1].tolist(),
        load[1].tolist(),
        plan.replica_count[1].tolist(),
    )
    _commit(live, plan)


def test_the_real_load_monitor_chains_the_observer():
    live = _trivial(LOGICAL)
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    seen = []

    def first(counts, **kw):
        seen.append(kw)

    monitor.set_pass_observer(first)
    wrapped = eplb.make_placement_policy("naive", "hot_middle")
    wrapped.start(monitor, live)
    assert monitor.pass_observer == wrapped.observe_pass
    monitor.pass_observer(None, prefill_tokens=5, decode_tokens=0)
    assert seen == [{"prefill_tokens": 5, "decode_tokens": 0}]
    assert (wrapped._rows, wrapped._forwards) == (5, 1)
    wrapped.stop(monitor)
    assert monitor.pass_observer is first


def test_same_experts_a_gpu_keep_their_live_order():
    # biased with an unchanged hot set keeps its placement; ordered once, a
    # later plan on other loads keeps the live slots: nothing moves.
    physical = LOGICAL + 2 * GPUS
    live, load = _trivial(physical), _load_of()
    wrapped = eplb.make_placement_policy("biased", "hot_middle", 1)
    monitor = _Monitor(load)
    wrapped.start(monitor, live)
    monitor.forward(700)
    live = _commit(live, wrapped.plan(monitor, _ctx(live, _Method(large=10**9))))
    hot = torch.topk(load, 2, dim=1).indices
    other = _load_of(3).clamp(max=int(load.gather(1, hot).min()) - 1)
    other.scatter_(1, hot, load.gather(1, hot))
    monitor.load = other
    monitor.forward(700)
    plan = wrapped.plan(monitor, _ctx(live, _Method(large=10**9)))
    assert torch.equal(plan.physical_to_logical, live.physical_to_logical_map)
    assert torch.equal(
        _commit(live, plan).logical_to_physical_map, live.logical_to_physical_map
    )
    assert plan.layer_ids  # an empty list would stop rebalancing for good


def test_a_live_placement_not_yet_ordered_is_ordered_in_place():
    # The same experts a GPU, but the live order is the policy's: ordered once.
    live, load = _trivial(LOGICAL), _load_of()
    inner = eplb.make_placement_policy("naive")
    live = _commit(live, inner.plan(_Monitor(load), _ctx(live, _Method())))
    wrapped = eplb.make_placement_policy("naive", "hot_middle", 1)
    monitor = _Monitor(load)
    wrapped.start(monitor, live)
    monitor.forward(700)
    plan = wrapped.plan(monitor, _ctx(live, _Method(large=10**9)))
    new = _commit(live, plan)
    for layer in range(2):
        row = new.physical_to_logical_map[layer].tolist()
        assert _per_gpu(row) == _per_gpu(live.physical_to_logical_map[layer].tolist())
        _assert_hot_middle(row, load[layer].tolist(), [1] * LOGICAL)


class _PermutePolicy(eplb_policy.PlacementPolicy):
    """Swaps two experts across GPU 0 and 1 in layer 0 only, swap-style: a
    one-replica map, ``layer_ids`` the moved layers, its own pass observer."""

    def __init__(self, load):
        self.load = load
        self.seen = []

    def start(self, monitor, live):
        monitor.set_pass_observer(lambda c, **kw: self.seen.append(kw))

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
    inner = _PermutePolicy(load)
    wrapped = slot_order.SlotOrderPolicy(inner, "hot_middle", 1)
    monitor = _Monitor(load)
    wrapped.start(monitor, live)
    monitor.forward(700)
    assert inner.seen == [{"prefill_tokens": 0, "decode_tokens": 700}]
    plan = wrapped.plan(monitor, _ctx(live, _Method(large=10**9)))
    # Layer 1 moved no expert, but its live order is not hot-middle yet.
    assert plan.layer_ids == [0, 1]
    live = _commit(live, plan)
    for layer in range(2):
        _assert_hot_middle(
            live.physical_to_logical_map[layer].tolist(),
            load[layer].tolist(),
            [1] * LOGICAL,
        )
    wrapped.stop(monitor)
    assert monitor.pass_observer is None


def test_config_and_factory():
    assert EPLBConfig().slot_order == "none"
    cfg = EPLBConfig.from_dict({"slot_order": "HOT_MIDDLE", "slot_order_min_rows": 384})
    assert (cfg.slot_order, cfg.slot_order_min_rows) == ("hot_middle", 384)
    with pytest.raises(AssertionError, match="slot_order"):
        EPLBConfig.from_dict({"slot_order": "middle"})
    with pytest.raises(AssertionError, match="slot_order_min_rows"):
        EPLBConfig.from_dict({"slot_order_min_rows": -1})
    # "none" is the policy itself: no wrapper, no observer, no extra reduce.
    plain = eplb.make_placement_policy("biased")
    assert isinstance(plain, eplb.RebalancePolicy)
    assert plain.place_layer is eplb.resolve_placement_policy("biased")
    swap = eplb.make_placement_policy("swap", "hot_middle")
    assert isinstance(swap.inner, eplb.SwapPolicy)
    assert swap.places_all_layers and not swap.gated
