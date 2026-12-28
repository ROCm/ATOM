# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The "node_swap" placement policy (atom/model_ops/eplb_node_swap.py), CPU:
the plan from given counts, the buffered move between two placements, the hooks
in `EPLBManager`, and ranks as processes over gloo that serve through a
stand-in expert launch while the policy moves the experts under it."""

import logging
import math
import os
import sys
import types

import numpy as np
import pytest
from aiter_stub import atom_without_aiter

torch = pytest.importorskip("torch")

from atom.config import EPLBConfig

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")
    node_swap = _load("atom.model_ops.eplb_node_swap")


# --- the plan ----------------------------------------------------------------


def _poisson_groups(mean, tile_rows):
    """E[ceil(X / tile_rows)] for X ~ Poisson(mean), term by term."""
    top = int(mean + 12 * math.sqrt(mean + 1) + 40)
    return sum(
        math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))
        * math.ceil(k / tile_rows)
        for k in range(1, top)
    )


@pytest.mark.parametrize("tile_rows", [32, 64, 128])
def test_expected_groups_are_the_poisson_mean(tile_rows):
    rows = np.array([0.0, 0.03, 0.37, 1.0, 5.1, 24.0, 63.9, 64.0, 128.0, 400.7, 1456.0])
    want = [0.0] + [_poisson_groups(r, tile_rows) for r in rows[1:]]
    got = node_swap.expected_groups(rows, tile_rows, 1456)
    np.testing.assert_allclose(got, want, atol=1e-3)


def _skewed_groups(seed, experts=896, rows=1456):
    share = np.random.default_rng(seed).gamma(0.35, 1.0, experts)
    mean_rows = np.minimum(share / share.sum() * rows * 16, rows)
    return node_swap.expected_groups(mean_rows, 64, rows)


def _swapped(owner, swaps):
    owner = owner.copy()
    for a, b in swaps:
        owner[a], owner[b] = owner[b], owner[a]
    return owner


@pytest.mark.parametrize("seed", range(4))
def test_a_plan_lowers_the_busiest_rank_inside_the_nodes(seed):
    groups, home = _skewed_groups(seed), np.arange(896) // 56
    swaps, saved = node_swap.plan_layer(groups, home, num_ranks=16, node_ranks=8)
    after = _swapped(home, swaps)
    before_load, after_load = (
        np.bincount(owner, weights=groups) for owner in (home, after)
    )
    assert 0 < len(swaps) <= node_swap.MAX_SWAPS and saved >= node_swap.MIN_LAYER_GAIN
    assert after_load.max() < before_load.max() - 1
    assert (np.bincount(after) == 56).all() and (after // 8 == home // 8).all()
    # The buffer of a rank holds what arrives there.
    assert np.bincount(after[after != home]).max() <= node_swap.MAX_ARRIVALS


@pytest.mark.parametrize("seed", range(4))
def test_the_same_load_ends_the_moves(seed):
    groups, owner = _skewed_groups(seed), np.arange(896) // 56
    busiest = [node_swap._busiest(np.bincount(owner, weights=groups))]
    # A plan goes on where the limits of the one before stopped it.
    for _ in range(20):
        swaps, saved = node_swap.plan_layer(groups, owner, num_ranks=16, node_ranks=8)
        if not swaps:
            break
        owner = _swapped(owner, swaps)
        busiest.append(node_swap._busiest(np.bincount(owner, weights=groups)))
        assert busiest[-2] - busiest[-1] == pytest.approx(saved, abs=1e-9)
        assert saved >= node_swap.MIN_LAYER_GAIN
    assert not swaps and saved == 0.0 and len(busiest) > 1


@pytest.mark.parametrize("seed", range(6))
def test_every_swap_is_the_best_of_its_round(monkeypatch, seed):
    monkeypatch.setattr(node_swap, "MIN_SWAP_GAIN", 0.0)
    monkeypatch.setattr(node_swap, "MIN_LAYER_GAIN", 0.0)
    rng = np.random.default_rng(seed)
    groups, owner = rng.gamma(0.5, 2.0, 40), rng.permutation(np.arange(40) // 5)
    swaps, saved = node_swap.plan_layer(groups, owner, num_ranks=8, node_ranks=4)
    assert swaps
    first = now = node_swap._busiest(np.bincount(owner, weights=groups))
    taken = np.zeros(8, int)
    for a, b in swaps:
        load, tried = np.bincount(owner, weights=groups), []
        for node in (0, 4):
            busy = node + int(load[node : node + 4].argmax())
            for x in np.flatnonzero(owner == busy):
                for y in np.flatnonzero((owner // 4 == node // 4) & (owner != busy)):
                    if max(taken[busy], taken[owner[y]]) < node_swap.MAX_ARRIVALS:
                        trial = np.bincount(_swapped(owner, [(x, y)]), weights=groups)
                        tried.append(node_swap._busiest(trial))
        taken[[owner[a], owner[b]]] += 1
        owner = _swapped(owner, [(a, b)])
        now = node_swap._busiest(np.bincount(owner, weights=groups))
        assert now == pytest.approx(min(tried), abs=1e-9)
    assert saved == pytest.approx(first - now, abs=1e-9)


def test_a_small_gain_moves_nothing(monkeypatch):
    groups, home = _skewed_groups(0), np.arange(896) // 56
    even = np.ones(896)
    assert node_swap.plan_layer(even, home, num_ranks=16, node_ranks=8) == ([], 0.0)
    _, saved = node_swap.plan_layer(groups, home, num_ranks=16, node_ranks=8)
    monkeypatch.setattr(node_swap, "MIN_LAYER_GAIN", saved + 0.01)
    assert node_swap.plan_layer(groups, home, num_ranks=16, node_ranks=8) == ([], 0.0)


# --- the move ----------------------------------------------------------------


@pytest.mark.parametrize("slots", [2, 4, 7])
def test_rounds_reach_any_placement_through_a_small_buffer(slots):
    rng = np.random.default_rng(slots)
    old = np.concatenate([rng.permutation(28), 28 + rng.permutation(28)])
    new = np.concatenate([rng.permutation(old[:28]), rng.permutation(old[28:])])
    at, rounds = old, list(eplb._exchange_rounds(old, new, 7, slots))
    for before, after in rounds:
        assert np.array_equal(before, at) and sorted(after) == list(range(56))
        assert np.bincount(np.flatnonzero(before != after) // 7).max() <= slots
        at = after
    assert np.array_equal(at, new)
    assert (len(rounds) == 1) == (slots == 7)
    assert list(eplb._exchange_rounds(new, new, 7, slots)) == []


# --- config and hooks --------------------------------------------------------


def test_the_config_takes_the_policy_and_refuses_what_it_cannot_place():
    config = EPLBConfig.from_dict(
        {
            "placement_policy": "node_swap",
            "rebalance_interval": 512,
            "load_window_size": 1,
        }
    )
    assert config.placement_policy == "node_swap"
    for more in ({"num_redundant_experts": 16}, {"include_draft_layers": True}):
        with pytest.raises(AssertionError, match="node_swap"):
            EPLBConfig.from_dict({"placement_policy": "node_swap", **more})


class _Layer(types.SimpleNamespace):
    """A MoE layer stand-in hashing by identity, as an nn.Module does."""

    __hash__ = object.__hash__


TOP_K, HIDDEN = 3, 8


def _full_weights(layer_id, num_experts):
    """Whole numbers: every product and sum below is exact in FP32, so only the
    rounding of a node's sum can tell two placements apart."""
    g = torch.Generator().manual_seed(layer_id)
    shape = (num_experts, HIDDEN, HIDDEN)
    return tuple(torch.randint(-3, 4, shape, generator=g).float() for _ in range(2))


def _layer(layer_id, num_experts, ep_size, ep_rank):
    w13, w2 = _full_weights(layer_id, num_experts)
    mine = slice(
        ep_rank * num_experts // ep_size, (ep_rank + 1) * num_experts // ep_size
    )
    return _Layer(
        layer_id=layer_id,
        use_ep=True,
        global_num_experts=num_experts,
        num_redundant_experts=0,
        num_fused_shared_experts=0,
        top_k=TOP_K,
        ep_size=ep_size,
        ep_rank=ep_rank,
        gathers_dp_rows=True,
        quant_method=types.SimpleNamespace(places_experts=True),
        w13_weight=w13[mine].clone(),
        w2_weight=w2[mine].clone(),
        full=(w13, w2),
    )


def _config(**eplb_config):
    return types.SimpleNamespace(
        eplb_enable=True,
        enable_dp_attention=True,
        eplb_config=types.SimpleNamespace(
            **{
                "load_window_size": 1,
                "rebalance_interval": 16,
                "rebalance_min_balancedness": 2.0,
                "rebalance_balancedness_agg": "min",
                "placement_policy": "node_swap",
                "rebalance_layers_per_chunk": 64,
                "p2p_batch_chunk_size": 32,
                "include_draft_layers": False,
                **eplb_config,
            }
        ),
    )


def _owner(layers):
    return types.SimpleNamespace(model=types.SimpleNamespace(modules=lambda: layers))


@pytest.fixture
def alone(monkeypatch):
    """This process as rank 1 of a two-rank EP group whose collectives are
    faked: ``alone(layers)`` starts the runtime over them."""
    ranks = [0, 1]
    group = types.SimpleNamespace(
        device_group=ranks, cpu_group="gloo", world_size=2, rank_in_group=1
    )
    groups = types.ModuleType("aiter.dist.parallel_state")
    groups.get_ep_group = groups.get_dp_group = lambda: group
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", groups)
    dist = torch.distributed
    monkeypatch.setattr(dist, "get_process_group_ranks", list)
    monkeypatch.setattr(dist, "new_group", lambda ranks, **limit: (ranks, limit))
    monkeypatch.setattr(dist, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(eplb, "_MANAGER", None)
    monkeypatch.setattr(eplb, "_MONITOR", None)
    monkeypatch.setattr(eplb, "_PLACED_LAYERS", {})
    launches = {}
    for module in (eplb, node_swap):
        monkeypatch.setattr(module, "EXPERT_LAUNCHES", launches)
    monkeypatch.setattr(eplb, "_EPLB_HAS_TRITON", False)
    monkeypatch.setattr(node_swap, "group_max_each", lambda values, group: values)
    monkeypatch.setattr(node_swap.NodeSwapPolicy, "_meet_node", lambda *args: None)

    def start(layers, launch=None, **eplb_config):
        config = _config(**eplb_config)
        monkeypatch.setattr(eplb, "get_current_atom_config", lambda: config)
        for layer in layers if launch else ():
            eplb.own_expert_launch(layer, launch)
        return eplb.initialize_eplb_runtime(_owner(layers))

    return start


LAUNCH = eplb.ExpertLaunch(tile_rows=4, max_rows=6, node_ranks=2)


def test_the_routes_stay_logical_for_the_launch_and_are_placed_for_atoms_path(alone):
    # Six slots a rank, more than the buffer holds.
    layers = [_layer(i, 12, 2, 1) for i in (1, 2)]
    manager = alone(layers, LAUNCH)
    ids = torch.tensor([[9, 0, 7], [-1, -1, -1]], dtype=torch.int32)
    placement = eplb._PLACED_LAYERS[layers[0]]
    tables = eplb.eplb_launch_tables(layers[0])
    # On layer 1 experts 6 and 9, both this rank's, trade slots.
    old, new = torch.arange(12).repeat(3, 1), torch.arange(12).repeat(3, 1)
    new[1] = torch.tensor([0, 1, 2, 3, 4, 5, 9, 7, 8, 6, 10, 11])
    old, new = (types.SimpleNamespace(physical_to_logical_map=t) for t in (old, new))
    manager._move([1], old, new)
    for weight, full in zip(
        (layers[0].w13_weight, layers[0].w2_weight), layers[0].full
    ):
        assert torch.equal(weight, full[[9, 7, 8, 6, 10, 11]])
    assert eplb.eplb_map_and_record_fused(layers[0], ids) is ids
    gathered = eplb.eplb_map_and_record_fused(layers[0], ids, gathered=True)
    assert gathered.tolist() == [[6, 0, 7], [-1, -1, -1]]
    # The launch's tables are the live ones: what a graph recorded before.
    slot_of_expert, slot_rows = tables
    assert slot_of_expert.tolist() == [0, 1, 2, 3, 4, 5, 9, 7, 8, 6, 10, 11]
    assert slot_rows.shape == (6,) and slot_rows.dtype == torch.int32
    assert slot_rows.data_ptr() == placement.policy.slot_rows[1].data_ptr()
    assert eplb.eplb_launch_tables(_layer(5, 12, 2, 1)) is None  # not placed


def test_only_this_policy_leaves_routes_and_counts_to_a_launch(alone):
    layers = [_layer(1, 8, 2, 1)]
    manager = alone(layers, placement_policy="naive")
    assert eplb.eplb_launch_tables(layers[0]) is None
    assert not manager.decode_stats and manager.armed
    assert manager._migration_group == ([0, 1], {})
    assert manager.target.temp[0].shape == layers[0].w13_weight.shape
    assert manager.monitor._expert_load_window is not None
    ids = torch.tensor([[7, 0, 3]], dtype=torch.int32)
    assert eplb.eplb_map_and_record_fused(layers[0], ids) is not ids
    assert int(manager.monitor._cur_pass_count.sum()) == 3


def test_the_schedule_needs_no_switch_and_starts_behind_the_first_real_forward(alone):
    manager = alone([_layer(i, 8, 2, 1) for i in (1, 2)], LAUNCH)
    policy = manager.policy
    # Nothing of the load window is allocated or launched, a small buffer is.
    assert manager.monitor._cur_pass_count is None
    assert manager.monitor._expert_load_window is None
    assert [len(t) for t in manager.target.temp] == [node_swap.MAX_ARRIVALS] * 2
    assert manager.decode_stats and not manager.armed
    # An exchange of weights ends, also where the groups' own limit is hours.
    limit = {"timeout": node_swap.MAX_WAIT}
    assert manager._migration_group == ([0, 1], limit)
    policy.slot_rows += 100  # warm-up
    manager.on_forward_pass_end(False, False, dp_group_tokens=0)
    assert not manager.armed
    looks = []
    policy.rebalance = lambda *args: iter(looks.append(manager._real_forwards) or ())
    manager.on_forward_pass_end(False, False, dp_group_tokens=5)
    assert manager.armed and policy._window_start.numpy().min() == 100
    for _ in range(40):
        manager.on_forward_pass_end(False, False, dp_group_tokens=5)
        manager.on_forward_pass_end(False, False, dp_group_tokens=0)  # all idle
    # interval 16: a quarter behind the first forward, then every 16.
    assert looks == [6, 22, 38]


def test_the_first_wait_behind_the_weight_load_is_on_the_cpu_group(alone, monkeypatch):
    """The nodes load at their own pace. The gloo group waits hours for the last
    of them. A device group's first exchange fetches the communicator's id from
    the TCP store, whose client gives up after 5 minutes."""
    waits = []
    dist = torch.distributed
    monkeypatch.setattr(
        node_swap,
        "group_max_each",
        lambda values, group: waits.append(group) or values,
    )
    monkeypatch.setattr(dist, "barrier", lambda group: waits.append(group))
    monkeypatch.setattr(
        node_swap.NodeSwapPolicy,
        "_meet_node",
        staticmethod(lambda group, *args: waits.append(group)),
    )
    manager = alone([_layer(1, 8, 2, 1)], LAUNCH)
    device_group = manager._migration_group
    assert waits == ["gloo", device_group, device_group]
    # Nor is a device group made for a deployment that is refused.
    made = []
    monkeypatch.setattr(dist, "new_group", lambda *args, **kwargs: made.append(args))
    monkeypatch.setattr(eplb, "_MANAGER", None)
    monkeypatch.setattr(eplb, "_MONITOR", None)
    with pytest.raises(RuntimeError, match="do not make nodes of 3"):
        alone([_layer(1, 8, 2, 1)], eplb.ExpertLaunch(4, 6, 3))
    assert not made


def _collective(monkeypatch, name, effect=lambda *tensors: None):
    """``torch.distributed.<name>`` does ``effect`` to its tensors; the policy has
    to wait for it, and not for ever."""

    def begin(*tensors, group, async_op, op=None):
        assert group == "gloo" and async_op

        def wait(limit):
            assert limit == node_swap.MAX_WAIT
            effect(*tensors)

        return types.SimpleNamespace(wait=wait)

    monkeypatch.setattr(torch.distributed, name, begin)


def test_a_window_with_few_rows_goes_on(alone, monkeypatch):
    manager = alone([_layer(1, 8, 2, 1)], LAUNCH)
    policy = manager.policy
    _collective(
        monkeypatch, "all_gather", lambda out, mine: [o.copy_(mine) for o in out]
    )
    # 16 full steps of 2 x 6 rows are asked for, each row with 3 experts.
    policy.slot_rows[1] = 16 * 12 * 3 // 8 - 1
    began = policy._window_start
    for _ in manager._execute_rebalance():
        pass
    assert policy._window_start is began and not policy._load.any()
    _collective(monkeypatch, "all_reduce")
    policy.slot_rows[1] += 1
    for _ in manager._execute_rebalance():
        pass
    assert policy._window_start is not began and policy._load[1].tolist() == [72] * 8
    assert manager.rebalance_count == 0 and not manager.rebalancing_stopped


def test_rows_by_slot_become_rows_by_expert(alone, monkeypatch):
    policy = alone([_layer(1, 8, 2, 1)], LAUNCH).policy
    rows_of_rank = np.array([[[0] * 4, [1, 2, 3, 4]], [[0] * 4, [5, 6, 7, 8]]])
    expert_of_slot = np.array([range(8), [3, 1, 2, 0, 7, 5, 6, 4]], dtype=np.int32)
    checksum = []

    def all_gather(out, mine):
        checksum.append(int(mine[-2]))
        for rank, there in enumerate(out):
            there.copy_(mine)
            there[:-2] = torch.from_numpy(rows_of_rank[rank].ravel())

    _collective(monkeypatch, "all_gather", all_gather)
    # The counters are close to the end of int32: the window's rows are not.
    policy.slot_rows.fill_(2**31 - 3)
    began = node_swap._HostCopy(policy.slot_rows)
    policy.slot_rows[1] += torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    assert int(policy.slot_rows[1].max()) < 0
    now = node_swap._HostCopy(policy.slot_rows)
    assert (now.numpy() - began.numpy()).tolist() == [[0] * 4, [5, 6, 7, 8]]
    slot_of_expert = np.argsort(expert_of_slot, axis=1).astype(np.int32)
    window = policy._gather_window(now, slot_of_expert, expert_of_slot, 2)
    assert window.dtype == np.int64
    assert window.tolist() == [[0] * 8, [4, 2, 3, 1, 8, 6, 7, 5]]
    # Another placement, another checksum.
    policy._gather_window(now, slot_of_expert[::-1], expert_of_slot[::-1], 2)
    assert checksum[0] != checksum[1]


@pytest.mark.parametrize(
    "wrong", ["exchanged", "shifted", "twice", "the other table", "elsewhere"]
)
def test_a_table_that_is_not_the_placement_stops_every_rank(alone, monkeypatch, wrong):
    """The launches put experts on slots by one table, the moves start from the
    other. Where they are not each other's inverse, rows go to a wrong expert,
    and nothing else would show it."""
    layer = _layer(1, 8, 2, 1)
    manager = alone([layer], LAUNCH)
    slot_of_expert, slot_rows = eplb.eplb_launch_tables(layer)
    expert_of_slot = manager.live_metadata.physical_to_logical_map[1]
    if wrong == "exchanged":
        slot_of_expert[:2] = slot_of_expert[:2].flip(0).clone()
    elif wrong == "shifted":
        slot_of_expert += 1
    elif wrong == "twice":
        slot_of_expert[3] = slot_of_expert[2]
    elif wrong == "the other table":
        expert_of_slot[:2] = expert_of_slot[:2].flip(0).clone()

    def all_gather(out, mine):
        for rank, there in enumerate(out):
            there.copy_(mine)
            if wrong == "elsewhere" and rank == 0:
                there[-1] = 1  # that rank's verdict on its own tables

    _collective(monkeypatch, "all_gather", all_gather)
    _collective(monkeypatch, "all_reduce")
    slot_rows += 1000  # enough for a plan
    ranks = r"\[0\]" if wrong == "elsewhere" else r"\[0, 1\]"
    with pytest.raises(
        RuntimeError, match=f"are not the live placement's on .* {ranks}"
    ):
        for _ in manager._execute_rebalance():
            pass


@pytest.mark.parametrize("forwards, planned", [(16, 12), (20, 9.6), (22, 9), (90, 9)])
def test_a_plan_is_made_for_the_rows_a_forward_had(
    alone, monkeypatch, forwards, planned
):
    """The group's rows in a forward, on average since the window began, and
    never fewer than three quarters of a full step (2 x 6 rows)."""
    manager = alone([_layer(i, 8, 2, 1) for i in (1, 2)], LAUNCH)
    policy = manager.policy
    _collective(
        monkeypatch, "all_gather", lambda out, mine: [o.copy_(mine) for o in out]
    )
    _collective(monkeypatch, "all_reduce")
    planned_rows, exact = [], node_swap.expected_groups

    def expected_groups(rows, *args):
        planned_rows.append(rows.sum() / TOP_K)
        return exact(rows, *args)

    monkeypatch.setattr(node_swap, "expected_groups", expected_groups)

    def look(forwards):
        manager._real_forwards += forwards
        policy.slot_rows += 16 * 12 * TOP_K // 8  # the rows of 16 full steps
        for _ in manager._execute_rebalance():
            manager._real_forwards += 1

    manager._real_forwards = 7
    manager._reset_load_statistics()  # as at the arm point
    look(forwards)
    # The next window began with this look, four forwards before its end.
    look(forwards - 4)
    assert planned_rows == pytest.approx([planned] * 2)


@pytest.mark.parametrize(
    "launches, layer, why",
    [
        ([None, LAUNCH], {}, "do not all run one kind"),
        ([None, None], {}, "do not all run one kind"),
        ([LAUNCH, eplb.ExpertLaunch(8, 6, 2)], {}, "do not all run one kind"),
        ([eplb.ExpertLaunch(4, 6, 3)] * 2, {}, "do not make nodes of 3"),
        ([eplb.ExpertLaunch(4, 6, 1)] * 2, {}, "do not make nodes of 1"),
        ([LAUNCH, LAUNCH], {"num_fused_shared_experts": 1}, "a shared expert"),
    ],
)
def test_layers_it_cannot_place_are_refused(alone, launches, layer, why):
    layers = [_layer(i, 8, 2, 1) for i in (1, 2)]
    for one, launch in zip(layers, launches):
        vars(one).update(layer)
        if launch is not None:
            eplb.own_expert_launch(one, launch)
    with pytest.raises(RuntimeError, match=why):
        alone(layers)


@pytest.mark.parametrize(
    "place, value, why",
    [
        (0, True, "another rank refuses"),
        (1, 512, "settings differ"),  # a rank with a larger interval
        (8, -8, "settings differ"),  # one with a smaller interval
        (None, None, None),
    ],
)
def test_a_refusal_or_another_setting_elsewhere_stops_this_rank_too(
    alone, monkeypatch, place, value, why
):
    def group_max_each(values, group):
        return [value if i == place else v for i, v in enumerate(values)]

    monkeypatch.setattr(node_swap, "group_max_each", group_max_each)
    if why is None:
        alone([_layer(1, 8, 2, 1)], LAUNCH)
        return
    with pytest.raises(RuntimeError, match=why):
        alone([_layer(1, 8, 2, 1)], LAUNCH)


@pytest.mark.parametrize("kwargs", [{"num_physical": 912}, {"dp_size": 1}])
def test_the_deployment_is_checked(kwargs):
    args = {"num_logical": 896, "num_physical": 896, "ep_size": 16, "dp_size": 16}
    node_swap.NodeSwapPolicy().check_deployment(**args)
    with pytest.raises(RuntimeError, match="one slot an expert and DP attention"):
        node_swap.NodeSwapPolicy().check_deployment(**{**args, **kwargs})


# --- ranks as processes: the experts move while they serve ---------------------

PER_RANK, ROWS = 6, 6  # slots a rank: more than the buffer holds
LAYER_IDS = (1, 2, 3)


def _rounded_by_node(parts, node_of):
    """[rows, TOP_K, HIDDEN] parts summed as the launch does: in FP32 a node, in
    top-k order, each node's sum rounded to BF16, then those added."""
    out = torch.zeros(parts.shape[0], HIDDEN)
    for node in range(2):
        out += (parts * (node_of == node)[..., None]).sum(1).to(torch.bfloat16).float()
    return out


def _experts(x, w13, w2):
    """x [n, HIDDEN] through each row's own expert."""
    h = torch.einsum("nij,nj->ni", w13, x)
    return torch.einsum("nij,nj->ni", w2, h.abs())


class _Graph:
    """The stand-in for a captured expert launch: it holds the addresses it was
    recorded with, and each replay reads what stands there."""

    def __init__(self, layer, num_ranks):
        self.rank, self.num_ranks = layer.ep_rank, num_ranks
        self.w13, self.w2 = layer.w13_weight, layer.w2_weight
        self.slot_of_expert, self.slot_rows = eplb.eplb_launch_tables(layer)

    def replay(self, x, weights, ids):
        slots = torch.where(ids >= 0, self.slot_of_expert[ids.clamp(min=0).long()], -1)
        record = torch.cat([x, weights, slots.float()], dim=1)
        records = [torch.empty_like(record) for _ in range(self.num_ranks)]
        torch.distributed.all_gather(records, record)
        x, weights, slots = torch.cat(records).split([HIDDEN, TOP_K, TOP_K], dim=1)
        slots = slots.long()
        row, entry = torch.nonzero(
            (slots >= 0) & (slots // PER_RANK == self.rank), as_tuple=True
        )
        mine = slots[row, entry] % PER_RANK
        self.slot_rows += torch.bincount(mine, minlength=PER_RANK).to(torch.int32)
        parts = torch.zeros(len(x), TOP_K, HIDDEN)
        out = _experts(x[row], self.w13[mine], self.w2[mine])
        parts[row, entry] = out * weights[row, entry][:, None]
        torch.distributed.all_reduce(parts)  # one rank has each entry, the rest 0
        first = self.rank * ROWS
        node_of = torch.where(slots >= 0, slots // (len(records) // 2 * PER_RANK), -1)
        whole = _rounded_by_node(parts, node_of)
        return whole[first : first + ROWS]


def _routes(step, layer_id, rank, num_ranks):
    """This rank's rows of a step: whole numbers for x, and TOP_K experts a row.
    One rank of each node has two hot experts; at step 90 two others on another
    rank become hot. The rows come again every fourth step."""
    later = int(step >= 90)
    rng = np.random.default_rng([step % 4, later, layer_id, rank])
    num_experts, node_ranks = PER_RANK * num_ranks, num_ranks // 2
    heat = np.ones(num_experts)
    for node in range(2):
        first = (node * node_ranks + (layer_id + later) % node_ranks) * PER_RANK
        heat[first + 2 * later : first + 2 * later + 2] = 12.0
    keys = np.log(heat) + rng.gumbel(size=(ROWS, num_experts))
    ids = np.argsort(-keys, axis=1)[:, :TOP_K].astype(np.int32)
    x = rng.integers(-4, 5, (ROWS, HIDDEN)).astype(np.float32)
    weights = rng.choice([0.25, 0.5, 1.0], (ROWS, TOP_K)).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(weights), torch.from_numpy(ids)


def _reference(layer, x, weights, ids, node_experts):
    """The rows' output from the checkpoint's experts in the loaded placement."""
    w13, w2 = layer.full
    flat = ids.clamp(min=0).long().reshape(-1)
    out = _experts(x.repeat_interleave(TOP_K, dim=0), w13[flat], w2[flat])
    parts = (out * weights.reshape(-1, 1) * (ids >= 0).reshape(-1, 1)).view(
        -1, TOP_K, HIDDEN
    )
    return _rounded_by_node(parts, torch.where(ids >= 0, ids // node_experts, -1))


def _meet(rank, num_ranks, result_dir):
    """The ranks' process group. They meet in a file: a port found free may be taken
    by the time sixteen processes have imported torch."""
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{result_dir}/meet", rank=rank, world_size=num_ranks
    )


def _join(rank, num_ranks, result_dir, **eplb_config):
    """This process as one EP rank, its runtime over LAYER_IDS started."""
    _meet(rank, num_ranks, result_dir)
    cpu_group = torch.distributed.new_group(backend="gloo")
    group = types.SimpleNamespace(
        device_group=torch.distributed.group.WORLD,
        cpu_group=cpu_group,
        world_size=num_ranks,
        rank_in_group=rank,
    )
    groups = types.ModuleType("aiter.dist.parallel_state")
    groups.get_ep_group = groups.get_dp_group = lambda: group
    sys.modules["aiter.dist.parallel_state"] = groups
    config = _config(**eplb_config)
    eplb.get_current_atom_config = lambda: config
    layers = [_layer(i, PER_RANK * num_ranks, num_ranks, rank) for i in LAYER_IDS]
    launch = eplb.ExpertLaunch(tile_rows=4, max_rows=ROWS, node_ranks=num_ranks // 2)
    for layer in layers:
        eplb.own_expert_launch(layer, launch)
    return layers, eplb.initialize_eplb_runtime(_owner(layers))


def _serve(rank, num_ranks, result_dir):
    layers, manager = _join(rank, num_ranks, result_dir)
    num_experts, node_experts = PER_RANK * num_ranks, PER_RANK * num_ranks // 2
    # The hosts' arithmetic differs in the last bits: a plan made on every rank
    # by itself would not be safe.
    exact, noise = node_swap.expected_groups, np.random.default_rng(rank)
    node_swap.expected_groups = lambda *args: (
        exact(*args) * (1 + 1e-3 * noise.random(num_experts))
    )
    graphs = [_Graph(layer, num_ranks) for layer in layers]
    live = manager.live_metadata
    moved_at, problems, said = {}, [], []
    log = logging.Handler()
    log.emit = lambda record: said.append(record.getMessage())
    eplb.logger.addHandler(log)
    eplb.logger.setLevel(logging.INFO)
    # The ranks of a node alone are in the group experts move over.
    first = rank - rank % (num_ranks // 2)
    here = torch.distributed.get_process_group_ranks(manager._migration_group)
    if here != list(range(first, first + num_ranks // 2)):
        problems.append(f"the exchange group is {here}")

    class Runner:
        @eplb.with_eplb_forward_monitor
        def forward(self, batch, rows):
            made = [g.replay(*r) for g, r in zip(graphs, rows)]
            # What a model runner's pass leaves to the policy behind it.
            torch.set_default_dtype(torch.bfloat16)
            return made

    runner = Runner()
    for step in range(210):
        dummy, all_idle = step < 3, step % 13 == 7
        # Ranks 1, 5, .. have no request in some steps: all their rows are pads.
        idle = all_idle or (rank % 4 == 1 and step % 3 == 0)
        rows = [_routes(step, i, rank, num_ranks) for i in LAYER_IDS]
        if idle:
            for _, _, ids in rows:
                ids.fill_(-1)
        tokens = [
            0 if all_idle or (r % 4 == 1 and step % 3 == 0) else ROWS
            for r in range(num_ranks)
        ]
        runner.step_dp_sync = types.SimpleNamespace(
            any_rank_has_prefill=False,
            scheduled_tokens_per_dp_rank=np.array(tokens, dtype=np.int32),
        )
        batch = types.SimpleNamespace(
            is_dummy_run=dummy,
            total_tokens_num_prefill=0,
            total_tokens_num_decode=tokens[rank],
        )
        before = live.physical_to_logical_map.clone()
        made = runner.forward(batch, rows)
        torch.set_default_dtype(torch.float32)
        for layer, row, out in zip(layers, rows, made):
            if not torch.equal(out, _reference(layer, *row, node_experts)):
                problems.append(f"step {step}: layer {layer.layer_id}: other bits")
        placed = live.physical_to_logical_map
        changed = (placed != before).any(dim=1).nonzero().flatten().tolist()
        if len(changed) > 1:
            problems.append(f"step {step}: layers {changed} moved at once")
        for layer_id in changed:
            moved_at.setdefault(step, []).append(layer_id)
        # Every rank holds the same placement, the experts are where it says,
        # and each on the node it was loaded on.
        tables = [torch.empty_like(placed) for _ in range(num_ranks)]
        torch.distributed.all_gather(tables, placed)
        if not all(torch.equal(t, placed) for t in tables):
            problems.append(f"step {step}: the ranks' placements differ")
        for layer in layers:
            row = placed[layer.layer_id].long()
            here = row[rank * PER_RANK : (rank + 1) * PER_RANK]
            if not (
                torch.equal(layer.w13_weight, layer.full[0][here])
                and torch.equal(layer.w2_weight, layer.full[1][here])
                and torch.equal(
                    live.logical_to_physical_map[layer.layer_id, row, 0],
                    torch.arange(num_experts, dtype=torch.int32),
                )
                and torch.equal(
                    row // node_experts, torch.arange(num_experts) // node_experts
                )
            ):
                problems.append(f"step {step}: layer {layer.layer_id}: map and weights")
    steps = sorted(moved_at)
    if not (steps and steps[0] < 90 and any(s >= 90 for s in steps)):
        problems.append(f"moves only at {steps}")
    # Rank 0 says which layers will move, in their order, and when they have.
    named = [line.split("in all: ")[1] for line in said if "groups in all: " in line]
    order = [str(layer_id) for step in steps for layer_id in moved_at[step]]
    if rank == 0 and " ".join(named).split() != order:
        problems.append(f"the log names layers {named}, {order} moved")
    done = [int(line.split()[2]) for line in said if "layers moved, one" in line]
    if rank == 0 and (sum(done), len(done)) != (len(order), manager.rebalance_count):
        problems.append(f"the log has {done} layers moved, {len(order)} did")
    # A restore takes every expert home, more slots a rank than the buffer has.
    eplb.restore_eplb_placement()
    for layer in layers:
        mine = slice(rank * PER_RANK, (rank + 1) * PER_RANK)
        if not torch.equal(layer.w13_weight, layer.full[0][mine]):
            problems.append(f"layer {layer.layer_id} was not restored")
    # One rank's tables are damaged, first one, then the other too, so that they
    # fit each other: every rank stops at the next look.
    for table, why in (
        (live.physical_to_logical_map, "live placement's on EP ranks [1]"),
        (live.logical_to_physical_map, "different expert placements"),
    ):
        if rank == 1:
            table[1] = table[1].flip(0)
        try:
            for _ in manager._execute_rebalance():
                pass
            problems.append(f"went unnoticed: {why}")
        except RuntimeError as error:
            if why not in str(error):
                problems.append(repr(error))
    _report(result_dir, rank, problems)


def _exchange_at_random(rank, num_ranks, result_dir):
    """Placement after placement through a buffer of four slots: a plan's swaps,
    in which an expert may move twice, and now and then any permutation."""
    slots, experts = 12, 12 * num_ranks
    _meet(rank, num_ranks, result_dir)
    random = torch.Generator().manual_seed(1)
    full = [torch.randint(256, (experts, n), generator=random) for n in (512, 64, 32)]
    full = [t.to(torch.uint8) for t in full]
    mine = slice(rank * slots, (rank + 1) * slots)
    weights = [t[mine].clone() for t in full]
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1, num_logical_experts=experts, ep_size=num_ranks, ep_rank=rank
    )
    rng, at = np.random.default_rng(7), np.arange(experts)
    problems, twice = [], 0
    for turn in range(60):
        new = rng.permutation(at) if turn % 20 == 19 else at.copy()
        swaps = np.zeros(num_ranks, int)
        for a, b in rng.integers(experts, size=(0 if turn % 20 == 19 else 12, 2)):
            ranks = [a // slots, b // slots]
            if ranks[0] != ranks[1] and swaps[ranks].max() < node_swap.MAX_ARRIVALS:
                swaps[ranks] += 1
                twice += new[a] != at[a] or new[b] != at[b]
                new[[a, b]] = new[[b, a]]
        eplb.exchange_and_commit_layer(
            layer_id=0,
            old=at,
            new=new,
            expert_weights=weights,
            temp_buffers=[torch.empty_like(w[:4]) for w in weights],
            group=torch.distributed.group.WORLD,
            ep_ranks=list(range(num_ranks)),
            live_meta=live,
        )
        at = new
        slot_of = torch.from_numpy(np.argsort(at)).to(torch.int32)
        here = torch.where(slot_of // slots == rank, slot_of, -1)
        if not (
            all(torch.equal(w, t[at[mine]]) for w, t in zip(weights, full))
            and live.physical_to_logical_map[0].tolist() == at.tolist()
            and torch.equal(live.logical_to_physical_map[0, :, 0], slot_of)
            and torch.equal(live.logical_to_rank_dispatch_physical_map[0], here)
        ):
            problems.append(f"turn {turn}")
    if not twice:
        problems.append("no expert moved twice")
    _report(result_dir, rank, problems)


def _start_with_another_interval(rank, num_ranks, result_dir):
    problems = ["it started"]
    try:
        _join(rank, num_ranks, result_dir, rebalance_interval=16 + (rank == 1))
    except RuntimeError as error:
        problems = [] if "settings differ" in str(error) else [repr(error)]
    _report(result_dir, rank, problems)


def _report(result_dir, rank, problems):
    with open(os.path.join(result_dir, f"r{rank}"), "w") as f:
        f.write("\n".join(problems) or "ok")
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def _spawn(worker, num_ranks, tmp_path):
    torch.multiprocessing.spawn(
        worker, args=(num_ranks, str(tmp_path)), nprocs=num_ranks
    )
    return {(tmp_path / f"r{r}").read_text() for r in range(num_ranks)}


@pytest.mark.parametrize("num_ranks", [4, 16])
def test_ranks_agree_and_no_output_bit_changes_while_experts_move(tmp_path, num_ranks):
    assert _spawn(_serve, num_ranks, tmp_path) == {"ok"}


def test_random_exchanges_leave_every_expert_where_the_tables_say(tmp_path):
    assert _spawn(_exchange_at_random, 4, tmp_path) == {"ok"}


def test_ranks_with_another_interval_do_not_start(tmp_path):
    assert _spawn(_start_with_another_interval, 4, tmp_path) == {"ok"}


def test_the_stand_in_launch_tells_a_node_apart():
    """The check above can fail: an expert that changes node changes bits."""
    layer = _layer(1, 4 * PER_RANK, 1, 0)
    steps = [_routes(step, 1, rank, 4) for step in range(4) for rank in range(4)]
    x, weights, ids = (torch.cat(t) for t in zip(*steps))
    flat = ids.long().reshape(-1)
    x = x.repeat_interleave(TOP_K, dim=0)
    parts = _experts(x, layer.full[0][flat], layer.full[1][flat])
    parts = (parts * weights.reshape(-1, 1)).view(-1, TOP_K, HIDDEN)
    # The first experts of ranks 1 and 3, two of the hot ones, trade nodes.
    home, one, other = ids // (2 * PER_RANK), PER_RANK, 3 * PER_RANK
    away = torch.where(ids == one, 1, torch.where(ids == other, 0, home))
    assert not torch.equal(_rounded_by_node(parts, home), _rounded_by_node(parts, away))
