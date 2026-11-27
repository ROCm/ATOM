# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# The emax placement policy (no redundancy): minimise the mean over recorded
# steps of the busiest GPU's cost, with a per-rebalance swap budget and a gain
# gate that keeps the live placement.

import types

import pytest
from import_guard import skip_if_dependency_missing

torch = pytest.importorskip("torch")

try:
    from atom.config import EPLBConfig
    from atom.model_ops import eplb
except ImportError as _e:  # aiter/triton absent under bare non-GPU pytest
    skip_if_dependency_missing(_e, "requires full atom import env")

E, G = 16, 4  # 4 experts per GPU


def _objective(p2l, samples):
    gpu = torch.empty(E, dtype=torch.int64)
    gpu[p2l.long()] = torch.arange(E) // (E // G)
    unit = (
        eplb._EMAX_US_PER_ROW * samples.double()
        + eplb._EMAX_US_PER_TILE * torch.ceil(samples.double() / eplb._EMAX_TILE_M)
    )
    return float(eplb._emax_objective(eplb._emax_cost(unit, gpu, G)))


def _coactive_samples():
    """Experts {0,1,2,3} run hot together in even steps, {4,5,6,7} in odd ones;
    their mean loads are equal, so only per-step samples tell them apart."""
    s = torch.full((40, E), 50)
    s[0::2, 0:4] += 600
    s[1::2, 4:8] += 600
    return s


def _bad_live_placement():
    """Each co-active group packed on one GPU: GPU 0 = {0..3}, GPU 1 = {4..7}."""
    return torch.arange(E, dtype=torch.int32)


def test_emax_returns_a_permutation():
    s = _coactive_samples()
    p2l, phyrank, logcnt = eplb._placement_emax(s.float().mean(0), E, G, samples_l=s)
    assert sorted(p2l.tolist()) == list(range(E))
    assert torch.all(phyrank == 0) and torch.all(logcnt == 1)


def test_emax_separates_coactive_experts_within_budget():
    s, live = _coactive_samples(), _bad_live_placement()
    p2l, _, _ = eplb._placement_emax(
        s.float().mean(0), E, G, old_p2l_layer=live, samples_l=s, max_swaps=6
    )
    assert _objective(p2l, s) < 0.6 * _objective(live, s)
    moved = (p2l != live).sum().item()  # an unswapped expert keeps its slot
    assert 0 < moved <= 2 * 6


def test_emax_gain_gate_keeps_the_live_placement():
    s, live = _coactive_samples(), _bad_live_placement()
    best, _, _ = eplb._placement_emax(s.float().mean(0), E, G, samples_l=s)
    # Same GPU for every expert, other slots: equally good, a different map.
    same = best.view(G, -1).flip(1).reshape(-1).contiguous()
    assert not torch.equal(same, best)
    assert _objective(same, s) == pytest.approx(_objective(best, s))
    # A fresh search finds nothing better, so the gate keeps the live map
    # verbatim (no migration) rather than an equal-cost reshuffle.
    p2l, _, _ = eplb._placement_emax(
        s.float().mean(0), E, G, old_p2l_layer=same, samples_l=s, min_gain=0.0
    )
    assert torch.equal(p2l, same)
    # A bad live placement clears the gate.
    p2l, _, _ = eplb._placement_emax(
        s.float().mean(0), E, G, old_p2l_layer=live, samples_l=s, min_gain=0.1
    )
    assert not torch.equal(p2l, live)


def test_emax_is_deterministic():
    s, live = _coactive_samples(), _bad_live_placement()
    args = {"old_p2l_layer": live, "samples_l": s, "max_swaps": 4}
    a = eplb._placement_emax(s.float().mean(0), E, G, **args)[0]
    b = eplb._placement_emax(s.float().mean(0), E, G, **args)[0]
    assert torch.equal(a, b)


def test_emax_with_redundant_slots_falls_back_to_naive():
    w = torch.arange(E, dtype=torch.float32)
    got = eplb._placement_emax(w, E + G, G)
    want = eplb._placement_naive(w, E + G, G)
    for x, y in zip(got, want):
        assert torch.equal(x, y)


def test_rebalance_experts_passes_samples_to_emax():
    s = torch.stack([_coactive_samples(), _coactive_samples()], dim=1)  # 2 layers
    policy = eplb.resolve_placement_policy("emax", max_swaps_per_layer=6)
    assert getattr(policy, "uses_samples", False)
    p2l, _l2p, logcnt = eplb.rebalance_experts(
        s.float().mean(0),
        num_physical=E,
        num_groups=1,
        num_nodes=1,
        num_gpus=G,
        enable_hierarchical=False,
        policy=policy,
        old_p2l=torch.stack([_bad_live_placement()] * 2),
        samples=s,
    )
    assert p2l.shape == (2, E) and torch.all(logcnt == 1)
    for layer in range(2):
        assert _objective(p2l[layer], s[:, layer]) < _objective(
            _bad_live_placement(), s[:, layer]
        )


def test_monitor_dumps_logical_samples(monkeypatch):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=8)
    monitor.initialize(num_layers=1, num_physical=4, device=torch.device("cpu"))
    monitor.record_phase = "decode"
    for counts in ([3, 0, 1, 0], [0, 2, 0, 5]):
        monitor.on_forward_start()
        ids = [e for e, c in enumerate(counts) for _ in range(c)]
        monitor.record(
            layer_id=0,
            topk_physical=torch.tensor(ids, dtype=torch.int32).view(-1, 1),
            num_physical=4,
        )
        monitor.on_forward_end(False, False, True)
    # Physical slot p holds logical 3 - p.
    meta = types.SimpleNamespace(
        physical_to_logical_map=torch.tensor([[3, 2, 1, 0]]), num_logical_experts=4
    )
    monkeypatch.setattr(eplb, "get_live_expert_location_metadata", lambda: meta)
    monkeypatch.setattr(
        eplb, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    got = monitor.dump_global_logical_samples()
    assert got.tolist() == [[[0, 1, 0, 3]], [[5, 0, 2, 0]]]


def test_config_accepts_emax_options():
    cfg = EPLBConfig.from_dict(
        {"placement_policy": "emax", "max_swaps_per_layer": 32, "min_gain": 0.05}
    )
    assert (cfg.placement_policy, cfg.max_swaps_per_layer, cfg.min_gain) == (
        "emax",
        32,
        0.05,
    )
    with pytest.raises(AssertionError):
        EPLBConfig.from_dict({"max_swaps_per_layer": -1})
    with pytest.raises(AssertionError):
        EPLBConfig.from_dict({"min_gain": 1.0})


class _Group:
    world_size = 2
    device_group = object()


def test_samples_agree_on_one_count_before_reducing(monkeypatch):
    """Ranks may have committed different numbers of passes: the sample count
    is MIN-reduced first, so every rank reduces the same shape."""
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=8)
    monitor.initialize(num_layers=1, num_physical=4, device=torch.device("cpu"))
    for _ in range(5):  # this rank committed 5 passes, a peer only 2
        monitor.on_forward_start()
        monitor.on_forward_end(False, True, False)
    calls = []

    def fake_all_reduce(t, op=None, group=None):
        calls.append((op, tuple(t.shape)))
        if op == torch.distributed.ReduceOp.MIN:
            t.fill_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _Group())
    meta = types.SimpleNamespace(
        physical_to_logical_map=torch.tensor([[0, 1, 2, 3]]), num_logical_experts=4
    )
    monkeypatch.setattr(eplb, "get_live_expert_location_metadata", lambda: meta)
    got = monitor.dump_global_logical_samples()
    assert calls == [
        (torch.distributed.ReduceOp.MIN, (1,)),
        (torch.distributed.ReduceOp.SUM, (2, 1, 4)),
    ]
    assert got.shape == (2, 1, 4)


def test_reset_window_forgets_the_load():
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    monitor.initialize(num_layers=1, num_physical=2, device=torch.device("cpu"))
    monitor.on_forward_start()
    monitor.on_forward_end(False, True, False)
    assert monitor._filled == 1
    monitor.reset_window()
    assert (monitor._filled, monitor._slot) == (0, 0)


def test_budgeted_search_persists_past_unproductive_rounds(monkeypatch):
    """One candidate per round: most rounds find nothing, yet the budget is
    still spent on gains (it must not stop at the first empty round)."""
    monkeypatch.setattr(eplb, "_EMAX_CANDIDATES", 1)
    s, live = _coactive_samples(), _bad_live_placement()
    p2l, _, _ = eplb._placement_emax(
        s.float().mean(0), E, G, old_p2l_layer=live, samples_l=s, max_swaps=6
    )
    assert _objective(p2l, s) < 0.6 * _objective(live, s)


def test_config_rejects_emax_with_redundant_slots():
    with pytest.raises(AssertionError):
        EPLBConfig.from_dict({"placement_policy": "emax", "num_redundant_experts": 8})


def test_emax_with_prefill_phase_warns(caplog):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    with caplog.at_level("WARNING"):
        eplb.EPLBManager(
            enabled=True,
            monitor=monitor,
            rebalance_interval=8,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            placement_policy="emax",
        )
    assert "record_phase=prefill" in caplog.text


def test_runtime_rebalance_resets_the_window(monkeypatch):
    """After migrating, the window (physical slots of the old placement) is
    forgotten on every rank at the same step."""
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    monitor.initialize(num_layers=1, num_physical=E, device=torch.device("cpu"))
    monitor.on_forward_start()
    monitor.on_forward_end(False, True, False)
    assert monitor._filled == 1
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=8,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
    )
    p2l = _bad_live_placement().view(1, -1)
    manager.live_metadata = types.SimpleNamespace(
        num_physical_experts=E,
        ep_size=G,
        ep_rank=0,
        max_num_replicas=1,
        physical_to_logical_map=p2l,
    )
    manager._ep_group = object()
    manager._moe_layers = {1: types.SimpleNamespace(num_expert_group=1)}
    monkeypatch.setattr(
        monitor, "dump_global_logical_load", lambda: torch.ones(1, E, dtype=torch.int32)
    )
    monkeypatch.setattr(
        eplb.ExpertLocationMetadata, "from_rebalance_result", lambda **kw: object()
    )
    monkeypatch.setattr(eplb, "migrate_and_commit_chunk", lambda **kw: None)
    monkeypatch.setattr(manager, "_log_rebalance_metrics", lambda **kw: None)
    for _ in manager._execute_runtime_rebalance():
        pass
    assert (monitor._filled, monitor._slot) == (0, 0)
