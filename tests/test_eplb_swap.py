# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# The swap placement policy: its plan, its statistics and its schedule.

import math
import sys
import types

import numpy as np
import pytest
from aiter_stub import atom_without_aiter

torch = pytest.importorskip("torch")

from atom.config import EPLBConfig

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")
    eplb_swap = _load("atom.model_ops.eplb_swap")
    eplb_comm = _load("atom.model_ops.eplb_comm")


def _sync_communicator():
    """The migration transport of a manager whose migration is faked."""
    groups = eplb_comm.EplbGroups(main=None, runtime=None)
    return eplb_comm.RcclEplbCommunicator(groups=groups, p2p_batch_chunk_size=32)


class _FakeMegaMethod:
    """Stands in for a MoE layer's ``quant_method``: records every
    `decode_m_tile` call and answers a fixed tile (None: no tile model)."""

    def __init__(self, tile=32):
        self.tile = tile
        self.calls = []

    def decode_m_tile(self, rows_per_rank, *, dp_size):
        self.calls.append((rows_per_rank, dp_size))
        return self.tile


def _skewed(layers, experts, seed):
    rng = np.random.default_rng(seed)
    pf = rng.lognormal(0.0, 1.2, size=(layers, experts)) * 1e4
    dec = pf * rng.lognormal(0.0, 0.5, size=(layers, experts)) * 0.05
    return (
        torch.from_numpy(np.round(pf).astype(np.int64)),
        torch.from_numpy(np.round(dec).astype(np.int64)),
    )


def _objective(pf, dec, rows, top_k, tile_rows, p2l_row, ranks):
    """The swap objective from first principles (not `eplb_swap.swap_terms`):
    per rank, the prefill share, the expected decode M-tiles summed over a
    Poisson pmf, and the decode share, each scaled to a mean of 1."""
    pf, dec = pf.tolist(), dec.tolist()
    n = len(pf)
    tiles = []
    for d in dec:
        lam = d / sum(dec) * rows * top_k
        e = sum(
            math.ceil(k / tile_rows)
            * math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))
            for k in range(1, int(lam + 20 * math.sqrt(lam + 1) + 40))
        )
        tiles.append(e)
    per = n // ranks
    rank = [0] * n
    for slot, expert in enumerate(p2l_row.tolist()):
        rank[expert] = slot // per
    total = 0.0
    for w, term in zip(eplb_swap.SWAP_WEIGHTS, (pf, tiles, dec)):
        load = [0.0] * ranks
        for e in range(n):
            load[rank[e]] += term[e] / sum(term) * ranks
        total += w * (max(load) + eplb_swap.SWAP_SMOOTH * sum(x * x for x in load))
    return total


def test_a_plan_lowers_the_objective_and_stays_a_permutation():
    layers, experts, ranks = 2, 48, 8
    pf, dec = _skewed(layers, experts, seed=0)
    old = torch.arange(experts, dtype=torch.int32).repeat(layers, 1)
    p2l, l2p, logcnt, swaps = eplb_swap.swap_rebalance(
        pf, dec, 600.0, old, num_gpus=ranks, top_k=6, tile_rows=32
    )
    assert torch.equal(logcnt, torch.ones_like(logcnt))
    for layer in range(layers):
        assert sorted(p2l[layer].tolist()) == list(range(experts))
        slots = torch.arange(experts, dtype=torch.int32)
        assert torch.equal(l2p[layer, p2l[layer].long(), 0], slots)
        assert swaps[layer] > 0
        args = (pf[layer], dec[layer], 600.0, 6, 32)
        before = _objective(*args, old[layer], ranks)
        after = _objective(*args, p2l[layer], ranks)
        assert after < before


def test_a_moved_layer_is_ordered_cold_first_and_an_unmoved_one_is_kept():
    experts, ranks = 32, 4
    per = experts // ranks
    pf, dec = _skewed(1, experts, seed=1)
    flat = torch.full((1, experts), 1000, dtype=torch.int64)
    old = torch.randperm(experts).to(torch.int32).repeat(2, 1)
    p2l, _, _, swaps = eplb_swap.swap_rebalance(
        torch.cat([pf, flat]),
        torch.cat([dec, flat]),
        100.0,
        old,
        num_gpus=ranks,
        top_k=2,
        tile_rows=32,
    )
    assert swaps[0] > 0 and swaps[1] == 0
    assert torch.equal(p2l[1], old[1])
    for g in range(ranks):
        load = pf[0][p2l[0, g * per : (g + 1) * per].long()]
        assert torch.equal(load, load.sort().values)


def test_expected_tiles_is_the_poisson_tile_count():
    dec = np.array([1.0, 1.0, 2.0, 0.0])
    tiles = eplb_swap.expected_tiles(dec, rows=4.0, top_k=1, tile_rows=32)
    # A step of 4 rows: lambda 1, 1, 2, 0; below one tile it is P(X > 0).
    expect = 1.0 - np.exp(-np.array([1.0, 1.0, 2.0, 0.0]))
    assert np.allclose(tiles, expect, atol=1e-9)
    many = eplb_swap.expected_tiles(np.array([1.0]), rows=3200.0, top_k=1, tile_rows=32)
    assert abs(many[0] - 100.5) < 1.0


def test_expected_tiles_follows_the_tile_the_kernel_reports():
    # A coarser tile (what aiter#8623's c512 DEP8 decode runs) packs more rows
    # into one tile, so fewer tiles are expected for the same load.
    dec = np.array([1.0, 2.0, 5.0])
    finer = eplb_swap.expected_tiles(dec, rows=512.0, top_k=8, tile_rows=32)
    coarser = eplb_swap.expected_tiles(dec, rows=512.0, top_k=8, tile_rows=64)
    assert np.all(coarser <= finer) and np.any(coarser < finer)


def _counting(placement):
    """A real monitor whose passes a started swap policy counts through
    ``placement`` (the live map)."""
    layers, slots = placement.shape
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    monitor.initialize(
        num_layers=layers, num_physical=slots, device=torch.device("cpu")
    )
    policy = eplb_swap.SwapPolicy()
    live = types.SimpleNamespace(
        physical_to_logical_map=placement,
        num_layers=layers,
        num_logical_experts=slots,
    )
    policy.start(monitor, live)
    return monitor, policy


def _pass(monitor, counts, dummy=False, prefill=0, decode=0):
    monitor.on_forward_start()
    monitor._cur_pass_count.copy_(torch.tensor(counts, dtype=torch.int32))
    monitor.on_forward_end(
        dummy,
        prefill > 0 and decode == 0,
        prefill_tokens=prefill,
        decode_tokens=decode,
    )


def test_counts_accumulate_per_slot_and_fold_through_the_placement():
    placement = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32)
    monitor, policy = _counting(placement)
    assert monitor._pass_observer == policy.observe_pass
    _pass(monitor, [[1, 2, 3, 4]], prefill=7)
    # A pass adds per physical slot; nothing is folded per pass.
    assert policy.phys_prefill.tolist() == [[1, 2, 3, 4]]
    assert policy.prefill.tolist() == [[0, 0, 0, 0]]
    for i in range(eplb_swap.DECODE_SAMPLE_EVERY):
        _pass(monitor, [[1, 0, 0, 0]], decode=10 + i)
    assert policy.phys_decode.tolist() == [[1, 0, 0, 0]]
    # Only the sampled pass (the last of the eight) counts its rows.
    assert policy.window_rows == 10 + eplb_swap.DECODE_SAMPLE_EVERY - 1
    assert policy.window_samples == 1
    _pass(monitor, [[5, 5, 5, 5]], prefill=3, decode=2)  # mixed: nothing
    _pass(monitor, [[5, 5, 5, 5]], dummy=True, prefill=3)  # dummy: nothing
    assert policy.phys_prefill.tolist() == [[1, 2, 3, 4]]
    assert policy.decode_passes == eplb_swap.DECODE_SAMPLE_EVERY
    policy._fold()
    # Slot p holds expert placement[p].
    assert policy.prefill.tolist() == [[2, 4, 1, 3]]
    assert policy.decode.tolist() == [[0, 0, 1, 0]]
    assert not policy.phys_prefill.any() and not policy.phys_decode.any()


def test_counts_fold_through_the_old_placement_before_a_chunk_commits(monkeypatch):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    monitor.initialize(num_layers=2, num_physical=4, device=torch.device("cpu"))
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=2,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy="swap",
    )
    mgr.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=2,
        num_logical_experts=4,
        num_physical_experts=4,
        ep_size=2,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    mgr.target.communicator = _sync_communicator()
    mgr.policy.start(monitor, mgr.live_metadata)
    _pass(monitor, [[1, 2, 3, 4], [1, 1, 1, 1]], prefill=5)
    new = torch.tensor([[3, 2, 1, 0], [3, 2, 1, 0]], dtype=torch.int32)

    def _commit(*, layer_ids, live_meta, **_):
        for layer in layer_ids:
            live_meta.physical_to_logical_map[layer].copy_(new[layer])

    monkeypatch.setattr(eplb, "migrate_and_commit_chunk", _commit)
    _drain(mgr._migrate(None, [0], rearrange_ms=0.0))
    # Layer 0's counts were folded through the identity map it had before.
    assert mgr.policy.prefill[0].tolist() == [1, 2, 3, 4]
    assert not mgr.policy.phys_prefill[0].any()
    # Layer 1 did not migrate: its counts are still per slot.
    assert mgr.policy.phys_prefill[1].tolist() == [1, 1, 1, 1]
    assert not mgr.policy.prefill[1].any()
    # A later pass folds through the new placement.
    _pass(monitor, [[10, 20, 30, 40], [0, 0, 0, 0]], prefill=5)
    mgr.policy._fold()
    assert mgr.policy.prefill[0].tolist() == [41, 32, 23, 14]
    assert mgr.policy.prefill[1].tolist() == [1, 1, 1, 1]


def _swap_manager(monkeypatch, prefill, decode, samples, tile=32):
    monkeypatch.setattr(
        eplb, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=2,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy="swap",
    )
    layers, experts = prefill.shape
    mgr.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=layers,
        num_logical_experts=experts,
        num_physical_experts=experts,
        ep_size=4,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    mgr.target.layers = {
        i: types.SimpleNamespace(top_k=2, quant_method=_FakeMegaMethod(tile))
        for i in range(layers)
    }
    mgr._ep_group = object()
    mgr.target.communicator = _sync_communicator()
    mgr.replica_spread = (4, 0)
    mgr.policy.start(monitor, mgr.live_metadata)
    loads = {"value": (prefill, decode, 100 * samples, samples)}
    monkeypatch.setattr(mgr.policy, "group_counts", lambda monitor: loads["value"])
    migrated = []

    def _migrate(new_meta, layer_ids, *, rearrange_ms, placement=None):
        migrated.append(list(layer_ids))
        return
        yield  # pragma: no cover

    mgr._migrate = _migrate
    return mgr, loads, migrated


def _drain(gen):
    for _ in gen:
        pass


def test_a_plan_migrates_the_layers_it_moves_and_counts(monkeypatch):
    pf, dec = _skewed(2, 32, seed=2)
    pf[1] = 1000
    dec[1] = 50
    mgr, _, migrated = _swap_manager(monkeypatch, pf, dec, samples=16)
    _drain(mgr._execute_rebalance())
    assert migrated == [[0]]
    assert mgr.rebalance_count == 1
    assert not mgr.rebalancing_stopped


def test_a_plan_without_new_prefill_load_is_skipped_and_not_counted(monkeypatch):
    pf, dec = _skewed(1, 32, seed=3)
    mgr, _, migrated = _swap_manager(monkeypatch, pf, dec, samples=16)
    mgr.policy.window_rows, mgr.policy.window_samples = 300, 1
    _drain(mgr._execute_rebalance())
    assert (mgr.policy.window_rows, mgr.policy.window_samples) == (0, 0)
    mgr.policy.window_rows, mgr.policy.window_samples = 300, 1
    _drain(mgr._execute_rebalance())  # the same picks again: the window stays
    assert (mgr.policy.window_rows, mgr.policy.window_samples) == (300, 1)
    assert len(migrated) == 1
    assert mgr.rebalance_count == 1
    assert not mgr.rebalancing_stopped


def test_a_plan_without_a_gain_stops_rebalancing(monkeypatch):
    flat = torch.full((1, 32), 1000, dtype=torch.int64)
    mgr, _, migrated = _swap_manager(monkeypatch, flat, flat // 20, samples=16)
    mgr.monitor.set_pass_observer(mgr.policy.observe_pass)
    _drain(mgr._execute_rebalance())
    assert migrated == []
    assert mgr.rebalance_count == 0
    assert mgr.rebalancing_stopped
    assert mgr.monitor._pass_observer is None and mgr.policy.placement is None


@pytest.mark.parametrize("policy", ["swap", "node_swap"])
def test_the_swap_policies_admit_no_redundant_experts(policy):
    assert EPLBConfig.from_dict({"placement_policy": policy}).placement_policy == policy
    with pytest.raises(AssertionError):
        EPLBConfig.from_dict({"placement_policy": policy, "num_redundant_experts": 8})


def _group_window(ranks, rows_of_rank, passes):
    """Four real monitors, each sampling `passes` pure-decode passes of its own
    rows, reduced as the group's all-reduce would: the sums of their payloads."""
    policies = []
    for rank in range(ranks):
        monitor, policy = _counting(torch.arange(8, dtype=torch.int32).view(1, 8))
        for _ in range(passes * eplb_swap.DECODE_SAMPLE_EVERY):
            _pass(monitor, [[0] * 8], decode=rows_of_rank(rank))
        policies.append(policy)
    return sum(p.window_rows for p in policies), sum(p.window_samples for p in policies)


@pytest.mark.parametrize(
    "dp_size, rows_of_rank, group_rows",
    [
        (4, lambda rank: 100 + 20 * rank, 100 + 120 + 140 + 160),  # DEP: own rows
        (1, lambda rank: 400, 400),  # TP + EP: every rank holds the same rows
    ],
)
def test_the_decode_rows_a_step_are_the_groups(
    monkeypatch, dp_size, rows_of_rank, group_rows
):
    pf, dec = _skewed(1, 32, seed=4)
    mgr, loads, _ = _swap_manager(monkeypatch, pf, dec, samples=16)
    mgr.replica_spread = (dp_size, 0)
    rows, samples = _group_window(4, rows_of_rank, passes=3)
    loads["value"] = (pf, dec, rows, samples)
    _drain(mgr._execute_rebalance())
    assert mgr.policy.decode_rows == pytest.approx(group_rows)
    # A window without a sample keeps the last operating point.
    loads["value"] = (pf * 2, dec, 0, 0)
    _drain(mgr._execute_rebalance())
    assert mgr.policy.decode_rows == pytest.approx(group_rows)


def test_a_plan_makes_no_more_swaps_than_its_budget():
    pf, dec = _skewed(1, 64, seed=5)
    old = torch.arange(64, dtype=torch.int32).repeat(1, 1)
    _, _, _, swaps = eplb_swap.swap_rebalance(
        pf, dec, 600.0, old, num_gpus=8, top_k=6, tile_rows=32, budget=2
    )
    assert swaps[0] == 2


def test_decode_load_alone_moves_experts():
    flat = torch.full((1, 32), 1000, dtype=torch.int64)
    _, dec = _skewed(1, 32, seed=6)
    old = torch.arange(32, dtype=torch.int32).repeat(1, 1)
    _, _, _, swaps = eplb_swap.swap_rebalance(
        flat, dec, 300.0, old, num_gpus=4, top_k=2, tile_rows=32
    )
    assert swaps[0] > 0


def test_counts_past_int32_are_reduced_as_int64(monkeypatch):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    big = torch.tensor([3_000_000_000], dtype=torch.int64)
    group = types.SimpleNamespace(
        world_size=2, all_reduce=lambda t, ca_fp8_quant: t * 2
    )
    monitor.set_load_group(group)
    assert monitor.all_reduce_counts(big).tolist() == [6_000_000_000]


def _moe(layer_id):
    return types.SimpleNamespace(
        layer_id=layer_id, use_ep=True, w13_weight=0, w2_weight=0
    )


def test_the_swap_policy_places_the_layers_past_eplb_layer_end(monkeypatch):
    layers = [_moe(i) for i in range(4)]
    model = types.SimpleNamespace(eplb_layer_end=2, modules=lambda: layers)
    assert sorted(eplb.collect_ep_moe_layers(model)) == [0, 1]
    assert sorted(eplb.collect_ep_moe_layers(model, all_layers=True)) == [0, 1, 2, 3]
    asked = []

    def _collect(model, all_layers=False):
        asked.append(all_layers)
        raise StopIteration

    monkeypatch.setattr(eplb, "collect_ep_moe_layers", _collect)
    for policy in ("swap", "naive"):
        mgr = eplb.EPLBManager(
            enabled=True,
            monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=2),
            rebalance_interval=2,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            placement_policy=policy,
        )
        with pytest.raises(StopIteration):
            mgr._maybe_initialize_runtime(types.SimpleNamespace(model=model))
    assert asked == [True, False]


def test_the_forward_monitor_hands_the_pass_token_counts_on(monkeypatch):
    seen = []
    monitor = types.SimpleNamespace(
        on_forward_start=lambda: None,
        on_forward_end=lambda dummy, pure_prefill, dp_tokens, prefill, decode: (
            seen.append((pure_prefill, prefill, decode))
        ),
    )
    manager = types.SimpleNamespace(
        live_metadata=object(),
        placements=[types.SimpleNamespace(monitor=monitor)],
        decode_stats=False,
        on_forward_pass_end=lambda has_prefill, dp_any, dp_group_tokens=None: (
            flags.append(has_prefill)
        ),
    )
    flags = []
    monkeypatch.setattr(eplb, "_MANAGER", manager)

    @eplb.with_eplb_forward_monitor
    def _forward(self, batch):
        return 1

    for prefill, decode in ((0, 8), (8, 0), (8, 8)):
        batch = types.SimpleNamespace(
            is_dummy_run=False,
            total_tokens_num_prefill=prefill,
            total_tokens_num_decode=decode,
        )
        _forward(types.SimpleNamespace(step_dp_sync=None), batch)
    assert seen == [(False, 0, 8), (True, 8, 0), (False, 8, 8)]
    # The step gate advances on any prefill tokens, mixed passes included.
    assert flags == [False, True, True]


def test_an_observer_gets_the_token_counts_and_none_is_called_without_one():
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    monitor.initialize(num_layers=1, num_physical=2, device=torch.device("cpu"))
    seen = []
    monitor.set_pass_observer(lambda counts, **tokens: seen.append(tokens))
    monitor.on_forward_end(False, False, prefill_tokens=3, decode_tokens=5)
    monitor.on_forward_end(True, False, prefill_tokens=3, decode_tokens=5)
    assert seen == [{"prefill_tokens": 3, "decode_tokens": 5}]
    monitor.set_pass_observer(None)
    monitor.on_forward_end(False, True, prefill_tokens=3, decode_tokens=0)
    assert len(seen) == 1 and monitor._filled == 1


def test_padded_rows_are_not_counted():
    """Rows past the pass's scheduled count route to -1 (`num_valid_rows`
    in the topk kernels) and the recorder skips them."""
    monitor, policy = _counting(torch.arange(4, dtype=torch.int32).view(1, 4))
    monitor.on_forward_start()
    topk = torch.tensor([[0, 1], [2, 3], [-1, -1], [-1, -1]], dtype=torch.int32)
    monitor.record(layer_id=0, topk_physical=topk, num_physical=4)
    for _ in range(eplb_swap.DECODE_SAMPLE_EVERY):
        monitor.on_forward_end(False, False, prefill_tokens=0, decode_tokens=2)
    assert policy.phys_decode.tolist() == [[1, 1, 1, 1]]
    assert policy.window_rows == 2


def test_rebalance_policy_calls_rebalance_experts_with_the_live_placement(
    monkeypatch,
):
    calls = []

    def _rebalance(load, **kwargs):
        calls.append(kwargs)
        n = kwargs["num_physical"]
        p2l = torch.arange(n).repeat(load.shape[0], 1)
        return p2l, p2l.unsqueeze(-1), torch.ones_like(p2l)

    monkeypatch.setattr(eplb, "rebalance_experts", _rebalance)
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1,
        num_logical_experts=8,
        num_physical_experts=8,
        ep_size=2,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    load = torch.ones(1, 8, dtype=torch.int64)
    monitor = types.SimpleNamespace(dump_global_logical_load=lambda: load)
    for name in (None, "biased"):
        for groups in (None, 4):
            for nodes in (1, 2):
                calls.clear()
                policy = eplb.make_placement_policy(name)
                ctx = eplb.PlanContext(
                    live=live,
                    moe_layers={0: types.SimpleNamespace(num_expert_group=groups)},
                    num_nodes=nodes,
                    dp_size=2,
                )
                policy.plan(monitor, ctx)
                (kw,) = calls
                assert kw["old_p2l"] is live.physical_to_logical_map
                assert kw["num_groups"] == (groups or 1)
                assert kw["num_nodes"] == nodes
                assert kw["num_gpus"] == 2
                assert kw["enable_hierarchical"] == (groups is not None and nodes > 1)
                assert kw["policy"] is eplb.resolve_placement_policy(name)


@pytest.mark.parametrize("dp_size, ok", [(8, True), (1, False)])
def test_the_manager_hands_the_policy_its_deployment(dp_size, ok):
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=2),
        rebalance_interval=2,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy="swap",
    )
    mgr.replica_spread = (dp_size, 0)
    if ok:
        mgr._check_policy_deployment(384, 384, 8)
    else:
        with pytest.raises(RuntimeError, match="DP attention over the EP group"):
            mgr._check_policy_deployment(384, 384, 8)


def test_a_policy_is_made_by_name_and_naive_replans_every_layer():
    assert isinstance(eplb.make_placement_policy("swap"), eplb_swap.SwapPolicy)
    naive = eplb.make_placement_policy(None)
    assert isinstance(naive, eplb.RebalancePolicy) and naive.gated
    assert not naive.places_all_layers
    with pytest.raises(ValueError):
        eplb.make_placement_policy("nope")
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=2,
        num_logical_experts=8,
        num_physical_experts=8,
        ep_size=2,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    load = torch.tensor([[8, 8, 1, 1, 1, 1, 1, 1], [1] * 8])
    monitor = types.SimpleNamespace(dump_global_logical_load=lambda: load)
    ctx = eplb.PlanContext(
        live=live,
        moe_layers={
            0: types.SimpleNamespace(num_expert_group=None),
            1: types.SimpleNamespace(num_expert_group=None),
        },
        num_nodes=1,
        dp_size=2,
    )
    plan = naive.plan(monitor, ctx)
    assert plan.layer_ids == [0, 1] and plan.logical_load is load
    # The trivial placement holds both hot experts on rank 0; the plan splits them.
    hot = plan.physical_to_logical[0].tolist()
    assert {hot.index(0) // 4, hot.index(1) // 4} == {0, 1}
    monitor = types.SimpleNamespace(dump_global_logical_load=lambda: None)
    assert naive.plan(monitor, ctx) is None


def test_the_swap_policy_counts_from_the_live_placement_and_skips_the_gate(
    monkeypatch,
):
    pf, dec = _skewed(1, 32, seed=7)
    mgr, _, migrated = _swap_manager(monkeypatch, pf, dec, samples=16)
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    monitor.initialize(num_layers=1, num_physical=32, device=torch.device("cpu"))
    mgr.policy.start(monitor, mgr.live_metadata)
    assert mgr.policy.placement is mgr.live_metadata.physical_to_logical_map
    assert monitor._pass_observer == mgr.policy.observe_pass

    def _gate():
        raise AssertionError("the swap policy has no balancedness gate")

    monkeypatch.setattr(mgr.monitor, "dump_global_physical_load", _gate)
    _drain(mgr._rebalance())
    assert migrated == [[0]]


@pytest.mark.parametrize("world_size", [1, 2])
def test_the_cumulative_counts_reduce_in_one_payload(world_size):
    monitor, policy = _counting(
        torch.tensor([[1, 0, 3, 2], [0, 1, 2, 3]], dtype=torch.int32)
    )
    monitor.set_load_group(
        types.SimpleNamespace(
            world_size=world_size, all_reduce=lambda t, ca_fp8_quant: t * 2
        )
    )
    _pass(monitor, [[1, 2, 3, 4], [5, 6, 7, 8]], prefill=4)
    for _ in range(eplb_swap.DECODE_SAMPLE_EVERY):
        _pass(monitor, [[1, 0, 0, 0], [0, 0, 0, 2]], decode=7)
    policy._fold()
    prefill, decode, rows, samples = policy.group_counts(monitor)
    assert prefill.dtype == torch.int64 and decode.dtype == torch.int64
    k = world_size
    assert prefill.tolist() == [[2 * k, k, 4 * k, 3 * k], [5 * k, 6 * k, 7 * k, 8 * k]]
    assert decode.tolist() == [[0, k, 0, 0], [0, 0, 0, 2 * k]]
    assert rows == 7 * k and samples == k


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"num_logical": 385, "num_physical": 392}, "7 redundant"),
        ({"dp_size": 16}, "dp_size=16"),
        ({"dp_size": 1}, "dp_size=1"),
    ],
)
def test_the_swap_policy_needs_dep_and_one_slot_an_expert(kwargs, match):
    args = {"num_logical": 384, "num_physical": 384, "ep_size": 8, "dp_size": 8}
    args.update(kwargs)
    with pytest.raises(RuntimeError, match=match):
        eplb_swap.SwapPolicy().check_deployment(**args)
    ok = {"num_logical": 384, "num_physical": 384, "ep_size": 8, "dp_size": 8}
    eplb_swap.SwapPolicy().check_deployment(**ok)
    eplb.RebalancePolicy(None).check_deployment(
        num_logical=384, num_physical=392, ep_size=8, dp_size=1
    )


def test_a_plan_needs_a_permutation_placement():
    pf, dec = _skewed(1, 8, seed=8)
    old = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6]], dtype=torch.int32)
    with pytest.raises(ValueError, match="permutation"):
        eplb_swap.swap_rebalance(pf, dec, 10.0, old, num_gpus=2, top_k=2, tile_rows=32)


@pytest.mark.parametrize("dp_ranks", [[0], [0, 1]])
def test_the_manager_checks_and_starts_the_policy_at_init(monkeypatch, dp_ranks):
    def _group(ranks, rank=0):
        return types.SimpleNamespace(
            device_group=ranks, world_size=len(ranks), rank_in_group=rank
        )

    groups = types.ModuleType("aiter.dist.parallel_state")
    groups.get_ep_group = lambda: _group([0, 1])
    groups.get_dp_group = lambda: _group(dp_ranks)  # [0]: TP + EP, no DP attention
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", groups)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", list)
    monkeypatch.setattr(torch.distributed, "new_group", lambda ranks: object())
    monkeypatch.setattr(torch.distributed, "barrier", lambda *a, **k: None)
    # The EPLB config the runtime reads (no draft layers placed).
    monkeypatch.setattr(
        eplb,
        "get_current_atom_config",
        lambda: types.SimpleNamespace(
            eplb_config=types.SimpleNamespace(
                include_draft_layers=False,
                rebalance_layers_per_chunk=64,
                p2p_batch_chunk_size=32,
            )
        ),
    )
    # Hash by identity, as an nn.Module does (EPLB keys placements by it).
    layer_type = type("Layer", (types.SimpleNamespace,), {"__hash__": object.__hash__})
    layers = [
        layer_type(
            layer_id=i,
            use_ep=True,
            w13_weight=torch.zeros(2, 4),
            w2_weight=torch.zeros(2, 4),
            global_num_experts=4,
            num_redundant_experts=0,
            ep_size=2,
            ep_rank=0,
            quant_method=types.SimpleNamespace(places_experts=True),
        )
        for i in range(2)
    ]
    model = types.SimpleNamespace(modules=lambda: layers)
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=2),
        rebalance_interval=2,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy="swap",
    )
    started = []
    monkeypatch.setattr(mgr.policy, "start", lambda *args: started.append(args))
    if dp_ranks == [0]:
        with pytest.raises(RuntimeError, match="DP attention over the EP group"):
            mgr.bind_runtime_owner(types.SimpleNamespace(model=model))
        assert started == []
    else:
        mgr.bind_runtime_owner(types.SimpleNamespace(model=model))
        assert len(started) == 1 and started[0][1] is mgr.live_metadata


def test_a_plan_folds_the_counts_recorded_since_the_last_one(monkeypatch):
    monkeypatch.setattr(
        eplb, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1,
        num_logical_experts=32,
        num_physical_experts=32,
        ep_size=4,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    monitor.initialize(num_layers=1, num_physical=32, device=torch.device("cpu"))
    policy = eplb_swap.SwapPolicy()
    policy.start(monitor, live)
    # Rank 0's eight slots hold the hot experts.
    _pass(monitor, [[1000] * 8 + [1] * 24], prefill=100)
    ctx = eplb.PlanContext(
        live=live,
        moe_layers={0: types.SimpleNamespace(top_k=2)},
        num_nodes=1,
        dp_size=4,
    )
    plan = policy.plan(monitor, ctx)
    assert plan is not None and plan.layer_ids == [0]
    assert not policy.phys_prefill.any()
    assert int(policy.prefill.sum()) == 8 * 1000 + 24


# _counting, _pass, _swap_manager, _drain).

# The documented constants, written out so that a changed constant fails a
# test instead of moving the oracle with it.
_WEIGHTS = (1.0, 1.0, 0.25)
_SMOOTH = 1.0
_EPS = 0.005


def _reference_greedy(values, rk, num_ranks, budget):
    """`greedy_swaps` as its docstring states it, by brute force: every round
    recomputes the objective for every swap of an expert of a heaviest rank
    with an expert of another rank, in (heavy rank, other rank, expert of the
    heavy rank, expert of the other rank) order, and applies the first one
    with the largest gain if that gain exceeds the threshold."""
    rk = np.array(rk)
    n, terms = values.shape

    def loads(rk):
        out = np.zeros((num_ranks, terms))
        np.add.at(out, rk, values)
        return out

    def objective(rk):
        L = loads(rk)
        return sum(
            _WEIGHTS[m] * (L[:, m].max() + _SMOOTH * (L[:, m] ** 2).sum())
            for m in range(terms)
        )

    swaps = []
    while len(swaps) < budget:
        L = loads(rk)
        heavy = sorted({int(np.argmax(L[:, m])) for m in range(terms)})
        base = objective(rk)
        best, best_gain = None, _EPS
        for h in heavy:
            mine = [e for e in range(n) if rk[e] == h]
            for r in range(num_ranks):
                if r == h:
                    continue
                for a in mine:
                    for b in (e for e in range(n) if rk[e] == r):
                        moved = rk.copy()
                        moved[a], moved[b] = r, h
                        gain = base - objective(moved)
                        if gain > best_gain + 1e-12:
                            best, best_gain = (a, b, r, h), gain
        if best is None:
            break
        a, b, r, h = best
        rk[a], rk[b] = r, h
        swaps.append((a, b))
    return swaps, rk


def _terms(experts, ranks, seed):
    pf, dec = _skewed(1, experts, seed=seed)
    return eplb_swap.swap_terms(
        pf[0].numpy(), dec[0].numpy(), 40.0 * ranks, 2, ranks, 32
    )


@pytest.mark.parametrize(
    "values, ranks, budget",
    [
        (_terms(24, 4, seed=10), 4, 1000),  # to convergence
        (_terms(24, 4, seed=11), 4, 3),  # stopped by the budget
        (_terms(12, 2, seed=12), 2, 1000),  # two ranks: no third rank's max
        # Exact ties: the first candidate in the documented order wins.
        (np.repeat(np.array([[2, 2, 0, 2, 1, 3, 1, 2, 1.0]]).T, 3, axis=1), 3, 1),
    ],
)
def test_greedy_swaps_follows_its_documented_rule(values, ranks, budget):
    start = np.repeat(np.arange(ranks), len(values) // ranks)
    expect, expect_rk = _reference_greedy(values, start, ranks, budget)
    rk = start.copy()
    swaps = eplb_swap.greedy_swaps(values, rk, ranks, budget=budget)
    assert swaps == expect
    assert np.array_equal(rk, expect_rk)
    assert swaps, "every case moves at least one expert"


def test_tied_swaps_go_to_the_first_candidate_in_the_documented_order():
    # Rank 1 (load 6) is the heaviest; several swaps tie, and the first one in
    # (other rank, expert of rank 1, expert of the other rank) order wins:
    # expert 4 of rank 1 with expert 2 of rank 0.
    values = np.repeat(np.array([[2, 2, 0, 2, 1, 3, 1, 2, 1.0]]).T, 3, axis=1)
    rk = np.repeat(np.arange(3), 3)
    assert eplb_swap.greedy_swaps(values, rk, 3, budget=1) == [(4, 2)]


def test_a_plan_spends_the_default_budget_of_sixteen_swaps():
    pf, dec = _skewed(1, 256, seed=13)
    hot_first = pf[0].argsort(descending=True)  # rank 0 holds the hottest
    pf, dec = pf[:, hot_first], dec[:, hot_first]
    old = torch.arange(256, dtype=torch.int32).repeat(1, 1)
    _, _, _, swaps = eplb_swap.swap_rebalance(
        pf, dec, 512.0, old, num_gpus=8, top_k=8, tile_rows=32
    )
    assert swaps[0] == 16
    values = eplb_swap.swap_terms(pf[0].numpy(), dec[0].numpy(), 512.0, 8, 8, 32)
    rk = np.repeat(np.arange(8), 32)
    assert len(eplb_swap.greedy_swaps(values, rk, 8, budget=1000)) > 16


def _poisson_tiles(lam, tile_rows):
    """E[ceil(X / tile_rows)], X ~ Poisson(lam), summed term by term."""
    if lam == 0:
        return 0.0
    top = int(lam + 40 * math.sqrt(lam + 1) + 100)
    return sum(
        math.ceil(k / tile_rows)
        * math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))
        for k in range(1, top)
    )


def test_swap_terms_are_the_documented_shares():
    pf = np.array([400.0, 100.0, 300.0, 200.0, 0.0, 600.0])
    dec = np.array([50.0, 10.0, 0.0, 30.0, 70.0, 40.0])
    rows, top_k, ranks, tile_rows = 1000.0, 3, 2, 16
    values = eplb_swap.swap_terms(pf, dec, rows, top_k, ranks, tile_rows)
    tiles = np.array(
        [_poisson_tiles(d / dec.sum() * rows * top_k, tile_rows) for d in dec]
    )
    assert np.allclose(values[:, 0], pf / pf.sum() * ranks, rtol=1e-12)
    assert np.allclose(values[:, 1], tiles / tiles.sum() * ranks, rtol=1e-9)
    assert np.allclose(values[:, 2], dec / dec.sum() * ranks, rtol=1e-12)


def test_a_layer_without_prefill_load_still_moves_on_decode_load():
    _, dec = _skewed(1, 32, seed=14)
    pf = torch.zeros_like(dec)
    values = eplb_swap.swap_terms(pf[0].numpy(), dec[0].numpy(), 300.0, 2, 4, 32)
    assert np.isfinite(values).all() and not values[:, 0].any()
    assert values[:, 2].any()
    old = torch.arange(32, dtype=torch.int32).repeat(1, 1)
    p2l, _, _, swaps = eplb_swap.swap_rebalance(
        pf, dec, 300.0, old, num_gpus=4, top_k=2, tile_rows=32
    )
    assert swaps[0] > 0
    assert sorted(p2l[0].tolist()) == list(range(32))


def test_swap_rebalance_plans_each_layer_on_its_own_terms(monkeypatch):
    pf, dec = _skewed(2, 16, seed=15)
    terms, budgets = [], []
    real_terms, real_greedy = eplb_swap.swap_terms, eplb_swap.greedy_swaps

    def _terms_spy(*args):
        terms.append(args)
        return real_terms(*args)

    def _greedy_spy(values, rk, num_ranks, *, budget):
        budgets.append((num_ranks, budget))
        return real_greedy(values, rk, num_ranks, budget=budget)

    monkeypatch.setattr(eplb_swap, "swap_terms", _terms_spy)
    monkeypatch.setattr(eplb_swap, "greedy_swaps", _greedy_spy)
    old = torch.arange(16, dtype=torch.int32).repeat(2, 1)
    eplb_swap.swap_rebalance(
        pf, dec, 123.0, old, num_gpus=4, top_k=3, tile_rows=16, budget=5
    )
    assert len(terms) == 2 and budgets == [(4, 5), (4, 5)]
    for layer, (p, d, rows, top_k, ranks, tile_rows) in enumerate(terms):
        assert np.array_equal(p, pf[layer].numpy())
        assert np.array_equal(d, dec[layer].numpy())
        assert (rows, top_k, ranks, tile_rows) == (123.0, 3, 4, 16)


def test_swap_rebalance_refuses_mismatched_shapes_and_uneven_ranks():
    pf, dec = _skewed(1, 8, seed=16)
    old = torch.arange(8, dtype=torch.int32).repeat(1, 1)
    with pytest.raises(ValueError, match="as many logical experts as there are"):
        eplb_swap.swap_rebalance(
            pf[:, :7], dec[:, :7], 10.0, old, num_gpus=2, top_k=2, tile_rows=32
        )
    with pytest.raises(ValueError, match="do not split over 3 ranks"):
        eplb_swap.swap_rebalance(pf, dec, 10.0, old, num_gpus=3, top_k=2, tile_rows=32)


def test_the_plan_hands_swap_rebalance_the_groups_loads(monkeypatch):
    monkeypatch.setattr(
        eplb, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1,
        num_logical_experts=32,
        num_physical_experts=32,
        ep_size=4,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    monitor, policy = _counting(live.physical_to_logical_map)
    _pass(monitor, [[1000] * 8 + [1] * 24], prefill=100)
    for _ in range(eplb_swap.DECODE_SAMPLE_EVERY):
        _pass(monitor, [[0] * 24 + [9] * 8], decode=50)
    calls = []
    real = eplb_swap.swap_rebalance

    def _spy(prefill, decode, rows, old_p2l, **kwargs):
        calls.append((prefill.clone(), decode.clone(), rows, old_p2l, kwargs))
        return real(prefill, decode, rows, old_p2l, **kwargs)

    monkeypatch.setattr(eplb_swap, "swap_rebalance", _spy)
    method = _FakeMegaMethod(tile=64)
    ctx = eplb.PlanContext(
        live=live,
        moe_layers={0: types.SimpleNamespace(top_k=3, quant_method=method)},
        num_nodes=1,
        dp_size=4,
    )
    assert policy.plan(monitor, ctx) is not None
    ((prefill, decode, rows, old_p2l, kwargs),) = calls
    assert prefill.tolist() == [[1000] * 8 + [1] * 24]
    assert decode.tolist() == [[0] * 24 + [9] * 8]
    assert rows == 50 * 4  # a sampled pass's rows times dp_size
    assert old_p2l is live.physical_to_logical_map
    # decode_m_tile is asked for this rank's own rows (the group's rows a
    # step, 50 * 4, divided by dp_size), and its answer is the tile the
    # objective uses.
    assert method.calls == [(50, 4)]
    assert kwargs == {"num_gpus": 4, "top_k": 3, "tile_rows": 64}


def test_a_plan_drops_the_tile_term_when_decode_m_tile_has_no_model(monkeypatch):
    monkeypatch.setattr(
        eplb, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1,
        num_logical_experts=32,
        num_physical_experts=32,
        ep_size=4,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    monitor, policy = _counting(live.physical_to_logical_map)
    _pass(monitor, [[1000] * 8 + [1] * 24], prefill=100)
    for _ in range(eplb_swap.DECODE_SAMPLE_EVERY):
        _pass(monitor, [[0] * 24 + [9] * 8], decode=50)
    calls = []
    real = eplb_swap.swap_rebalance

    def _spy(prefill, decode, rows, old_p2l, **kwargs):
        calls.append(kwargs)
        return real(prefill, decode, rows, old_p2l, **kwargs)

    monkeypatch.setattr(eplb_swap, "swap_rebalance", _spy)
    method = _FakeMegaMethod(tile=None)
    ctx = eplb.PlanContext(
        live=live,
        moe_layers={0: types.SimpleNamespace(top_k=3, quant_method=method)},
        num_nodes=1,
        dp_size=4,
    )
    assert policy.plan(monitor, ctx) is not None
    assert method.calls == [(50, 4)]
    assert calls[0]["tile_rows"] is None
    values = eplb_swap.swap_terms(
        [1000] * 8 + [1] * 24, [0] * 24 + [9] * 8, 200.0, 3, 4, None
    )
    assert not values[:, 1].any()  # the tile term is dropped, not guessed


def test_rebalance_policy_passes_slots_and_ranks_not_logical_or_dp(monkeypatch):
    calls = []

    def _rebalance(load, **kwargs):
        calls.append(kwargs)
        p2l = torch.arange(12).remainder(8).repeat(load.shape[0], 1)
        return p2l, p2l.unsqueeze(-1), torch.ones(load.shape[0], 8)

    monkeypatch.setattr(eplb, "rebalance_experts", _rebalance)
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1,
        num_logical_experts=8,
        num_physical_experts=12,
        ep_size=4,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    load = torch.ones(1, 8, dtype=torch.int64)
    monitor = types.SimpleNamespace(dump_global_logical_load=lambda: load)
    ctx = eplb.PlanContext(
        live=live,
        moe_layers={0: types.SimpleNamespace(num_expert_group=None)},
        num_nodes=1,
        dp_size=2,
    )
    eplb.make_placement_policy("naive").plan(monitor, ctx)
    ((kw,),) = [calls]
    assert kw["num_physical"] == 12 and kw["num_gpus"] == 4


def _commit_into_live(monkeypatch):
    """Fake the weight movement; commit each layer's new placement into the
    live metadata the way `commit_layer` does, and record what it was given."""
    committed = []

    def _commit(*, layer_ids, new_meta, live_meta, **_):
        for layer in layer_ids:
            committed.append((layer, new_meta))
            live_meta.physical_to_logical_map[layer].copy_(
                new_meta.physical_to_logical_map[layer]
            )

    monkeypatch.setattr(eplb, "migrate_and_commit_chunk", _commit)
    return committed


def _assert_consistent(meta, layer):
    p2l = meta.physical_to_logical_map[layer].long()
    l2p = meta.logical_to_physical_map[layer, :, 0].long()
    assert torch.equal(l2p[p2l], torch.arange(len(p2l)))


def test_naive_through_the_manager_migrates_every_layer_to_a_consistent_map(
    monkeypatch,
):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=2,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
    )
    mgr.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=2,
        num_logical_experts=8,
        num_physical_experts=8,
        ep_size=2,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    mgr.target.layers = {
        i: types.SimpleNamespace(num_expert_group=None) for i in range(2)
    }
    mgr._ep_group = object()
    mgr.target.communicator = _sync_communicator()
    mgr._rebalance_layers_per_chunk = 1
    load = torch.tensor([[8, 8, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 8, 8]])
    monkeypatch.setattr(monitor, "dump_global_logical_load", lambda: load)
    committed = _commit_into_live(monkeypatch)
    _drain(mgr._execute_rebalance())
    assert [layer for layer, _ in committed] == [0, 1]
    for layer, meta in committed:
        _assert_consistent(meta, layer)
        # Each layer's hot pair ends up split across the two ranks.
        hot = load[layer].topk(2).indices.tolist()
        p2l = meta.physical_to_logical_map[layer].tolist()
        assert {p2l.index(hot[0]) // 4, p2l.index(hot[1]) // 4} == {0, 1}


def test_a_swap_plan_commits_a_consistent_map(monkeypatch):
    pf, dec = _skewed(2, 32, seed=17)
    pf[1] = 1000
    dec[1] = 50
    mgr, _, _ = _swap_manager(monkeypatch, pf, dec, samples=16)
    del mgr._migrate  # the real migration loop, with the weight movement faked
    committed = _commit_into_live(monkeypatch)
    _drain(mgr._execute_rebalance())
    assert [layer for layer, _ in committed] == [0]
    meta = committed[0][1]
    _assert_consistent(meta, 0)
    live = mgr.live_metadata.physical_to_logical_map
    assert torch.equal(live[0], meta.physical_to_logical_map[0])
    assert not torch.equal(live[0], torch.arange(32, dtype=live.dtype))
    assert torch.equal(live[1], torch.arange(32, dtype=live.dtype))


def test_a_pass_run_between_a_chunk_yield_and_its_commit_folds_through_the_old_map(
    monkeypatch,
):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    monitor.initialize(num_layers=2, num_physical=4, device=torch.device("cpu"))
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=2,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy="swap",
    )
    mgr.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=2,
        num_logical_experts=4,
        num_physical_experts=4,
        ep_size=2,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    mgr._rebalance_layers_per_chunk = 1
    mgr.target.communicator = _sync_communicator()
    mgr.policy.start(monitor, mgr.live_metadata)
    new = torch.tensor([[3, 2, 1, 0], [3, 2, 1, 0]], dtype=torch.int32)

    def _commit(*, layer_ids, live_meta, **_):
        for layer in layer_ids:
            live_meta.physical_to_logical_map[layer].copy_(new[layer])

    monkeypatch.setattr(eplb, "migrate_and_commit_chunk", _commit)
    gen = mgr._migrate(None, [0, 1], rearrange_ms=0.0)
    next(gen)  # before chunk 0: a forward pass runs on the old placement
    _pass(monitor, [[1, 2, 3, 4], [0, 0, 0, 0]], prefill=5)
    next(gen)  # chunk 0 committed; before chunk 1 another pass runs
    _pass(monitor, [[0, 0, 0, 0], [5, 6, 7, 8]], prefill=5)
    _drain(gen)
    mgr.policy._fold()
    assert mgr.policy.prefill.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_the_manager_stops_a_converged_swap_policy_once(monkeypatch):
    flat = torch.full((1, 32), 1000, dtype=torch.int64)
    mgr, _, migrated = _swap_manager(monkeypatch, flat, flat // 20, samples=16)
    stops = []
    monkeypatch.setattr(mgr.policy, "stop", lambda monitor: stops.append(1))
    for _ in range(2 + 2 * mgr.rebalance_interval):
        next(mgr._gen)  # the scheduler idles after the stop
    assert mgr.rebalancing_stopped and stops == [1] and migrated == []


def test_counts_past_int32_reduce_as_int64_on_the_process_group(monkeypatch):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    monitor.set_load_group(types.SimpleNamespace(world_size=2, device_group="ep"))
    seen = []

    def _all_reduce(tensor, op=None, group=None):
        seen.append((tensor.dtype, group))
        tensor.mul_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", _all_reduce)
    out = monitor.all_reduce_counts(torch.tensor([3_000_000_000], dtype=torch.int64))
    assert out.dtype == torch.int64 and out.tolist() == [6_000_000_000]
    out = monitor.all_reduce_counts(torch.tensor([7], dtype=torch.int32))
    assert out.dtype == torch.int64 and out.tolist() == [14]
    assert seen == [(torch.int64, "ep"), (torch.int64, "ep")]


def test_the_swap_counters_are_int64():
    _, policy = _counting(torch.arange(4, dtype=torch.int32).view(1, 4))
    for counts in (policy.phys_prefill, policy.phys_decode):
        assert counts.dtype == torch.int64
    for counts in (policy.prefill, policy.decode):
        assert counts.dtype == torch.int64


def test_the_manager_hands_the_policy_its_moe_layout():
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=2),
        rebalance_interval=2,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy="swap",
    )
    mgr.replica_spread = (8, 0)
    with pytest.raises(RuntimeError, match="7 redundant"):
        mgr._check_policy_deployment(385, 392, 8)


def test_one_pure_decode_pass_in_eight_is_sampled():
    monitor, policy = _counting(torch.arange(4, dtype=torch.int32).view(1, 4))
    for _ in range(7):
        _pass(monitor, [[1, 1, 1, 1]], decode=3)
    assert (policy.window_samples, policy.window_rows) == (0, 0)
    _pass(monitor, [[1, 1, 1, 1]], decode=3)
    assert (policy.window_samples, policy.window_rows) == (1, 3)
    for _ in range(8):
        _pass(monitor, [[1, 1, 1, 1]], decode=5)
    assert (policy.window_samples, policy.window_rows) == (2, 8)
    assert policy.phys_decode.tolist() == [[2, 2, 2, 2]]


@pytest.mark.parametrize("reset", ["start_again", "decode_arm"])
def test_a_reset_restarts_the_policy_statistics(monkeypatch, reset):
    """Both points that drop the load window drop the policy's counts and
    plan state with it, and its observer stays armed: `_start_again` (a
    weight-cache reset or restore) and the ATOM_EPLB_DECODE_STATS arm."""
    if reset == "decode_arm":
        monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
        monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "10")
    monkeypatch.setattr(
        eplb, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1,
        num_logical_experts=8,
        num_physical_experts=8,
        ep_size=2,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    monitor.initialize(num_layers=1, num_physical=8, device=torch.device("cpu"))
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=2,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy="swap",
    )
    mgr.live_metadata = live
    policy = mgr.policy
    policy.start(monitor, live)
    for _ in range(eplb_swap.DECODE_SAMPLE_EVERY):
        _pass(monitor, [[2] * 8], decode=6)
    _pass(monitor, [[5] * 8], prefill=10)
    policy._fold()
    policy.planned_prefill_picks, policy.decode_rows = 40, 12.0
    assert policy.prefill.any() and policy.decode.any() and policy.window_samples

    if reset == "start_again":
        mgr._start_again()
    else:
        mgr._dp_is_migration_group = True
        mgr._decode_step(10)
        assert mgr.armed
    assert not policy.prefill.any() and not policy.decode.any()
    assert not policy.phys_prefill.any() and not policy.phys_decode.any()
    assert (
        policy.planned_prefill_picks,
        policy.decode_rows,
        policy.window_rows,
        policy.window_samples,
        policy.decode_passes,
    ) == (0, 0.0, 0, 0, 0)
    _pass(monitor, [[1] * 8], prefill=4)
    assert int(policy.phys_prefill.sum()) == 8
