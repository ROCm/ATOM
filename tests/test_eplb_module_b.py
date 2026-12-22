# SPDX-License-Identifier: MIT
# Tests for atom/model_ops/eplb.py (Module-B manager only)

import types

import pytest
from import_guard import skip_if_dependency_missing

torch = pytest.importorskip("torch")

try:
    from atom.model_ops import eplb
except ImportError as _e:  # aiter/triton absent under bare non-GPU pytest
    skip_if_dependency_missing(_e, "requires full atom import env")


class _FakeTPGroup:
    def __init__(self, world_size: int = 1):
        self.world_size = world_size

    def all_reduce(self, tensor, ca_fp8_quant=False):  # pragma: no cover
        _ = ca_fp8_quant
        return tensor


def _init_monitor(monitor, *, num_layers=1, num_physical=2, device=None):
    if device is None:
        device = torch.device("cpu")
    monitor.initialize(num_layers=num_layers, num_physical=num_physical, device=device)
    return monitor


def _record_single_pass(monitor, *, counts):
    if monitor._cur_pass_count is None:
        _init_monitor(monitor, num_layers=1, num_physical=len(counts))
    monitor.on_forward_start()
    pairs = []
    for expert_id, num in enumerate(counts):
        pairs.extend([expert_id] * num)
    topk = torch.tensor(pairs, dtype=torch.int32).view(-1, 1)
    monitor.record(layer_id=0, topk_physical=topk, num_physical=len(counts))
    monitor.on_forward_end(is_dummy_run=False)


def _step(mgr):
    """Advance the manager one prefill step without torch.distributed.

    Drives the dp==migration-group path (a real runtime topology, e.g. DSv4-Pro
    DP=8/TP=1): the step gate then reuses the DP-provided prefill flag directly,
    so no collective is issued and these scheduler unit tests need no dist init.
    """
    mgr._dp_is_migration_group = True
    mgr.on_forward_pass_end(local_has_prefill=True, dp_any_has_prefill=True)


def _spy_rebalance(mgr, fired):
    """Replace the runtime rebalance with a 0-yield spy that records each fire.

    The scheduler drives `_execute_rebalance`, which yields-from
    `_execute_runtime_rebalance`. Recording a fire without yielding mirrors the
    real migration's synchronous, per-call behaviour and keeps the exact
    call-count semantics these scheduler tests assert -- without needing real
    `live_metadata` / EP MoE layers / weight movement.
    """

    def _fake():
        fired.append(1)
        return
        yield  # pragma: no cover - marks this a generator (never reached)

    mgr._execute_runtime_rebalance = _fake


def test_manager_steps_with_dummy_and_triggers_by_interval(monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))

    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    # Make load imbalanced so balancedness < 0.8 and gate passes.
    _record_single_pass(monitor, counts=[4, 0])

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=8,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)

    # vllm-style warm start: first window = interval//4 = 2, so the first LIVE
    # rebalance fires on call 3; steady state then uses the full interval (8).
    _step(manager)  # 1 (first window)
    _step(manager)  # 2 (first window)
    assert fired == []
    _step(manager)  # 3 -> first rebalance
    assert fired == [1]
    assert manager.rebalance_count == 1

    # Steady state: the next rebalance is a full interval (8 calls) later.
    for _ in range(7):
        _step(manager)
    assert fired == [1]
    _step(manager)  # 8th steady call -> fire
    assert fired == [1, 1]
    assert manager.rebalance_count == 2


def test_manager_balancedness_gate_skips_when_balanced(monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))

    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    # Perfectly balanced.
    _record_single_pass(monitor, counts=[3, 3])

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)
    # Per-GPU balancedness needs ep_size from the live placement; in this
    # manager-only unit test there is no model, so provide a minimal stub.
    # counts=[3,3] with ep_size=2 -> perg=[3,3] -> mean/max = 1.0.
    manager.live_metadata = types.SimpleNamespace(ep_size=2)
    _step(manager)  # consumes interval yield
    _step(manager)  # enters _rebalance, gate skips
    assert fired == []
    assert manager.rebalance_count == 0
    assert manager.last_balancedness == pytest.approx(1.0)


def test_manager_min_vs_mean_aggregation(monkeypatch):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    # ep_size=2 -> each physical slot is one GPU; per-layer mean/max over GPUs:
    #   layer-0 [10,2] -> 6/10 = 0.6 ; layer-1 [6,6] -> 6/6 = 1.0
    #   => min=0.6, mean=0.8
    fake_load = torch.tensor([[10, 2], [6, 6]], dtype=torch.int32)
    monkeypatch.setattr(monitor, "dump_global_physical_load", lambda: fake_load)

    fired_min = []
    mgr_min = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.7,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(mgr_min, fired_min)
    mgr_min.live_metadata = types.SimpleNamespace(ep_size=2)
    _step(mgr_min)
    _step(mgr_min)
    assert fired_min == [1]  # min=0.6 < 0.7 -> rebalance

    fired_mean = []
    mgr_mean = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.7,
        rebalance_balancedness_agg="mean",
    )
    _spy_rebalance(mgr_mean, fired_mean)
    mgr_mean.live_metadata = types.SimpleNamespace(ep_size=2)
    _step(mgr_mean)
    _step(mgr_mean)
    assert fired_mean == []  # mean=0.8 >= 0.7 -> skip


def test_manager_interval_must_cover_window():
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    with pytest.raises(AssertionError, match="rebalance_interval"):
        eplb.EPLBManager(
            enabled=True,
            monitor=monitor,
            rebalance_interval=3,
            rebalance_min_balancedness=0.8,
            rebalance_balancedness_agg="min",
        )


def test_manager_trigger_offline_rebalance(monkeypatch):
    # Offline trigger bypasses the interval schedule AND the balancedness gate.
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    _record_single_pass(monitor, counts=[4, 0])

    fired = []
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=100,  # would never fire periodically
        rebalance_min_balancedness=0.0,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(mgr, fired)
    mgr.trigger_offline_rebalance(reason="test")
    assert fired == [1]
    assert mgr.rebalance_count == 1


def test_manager_stops_after_max_rebalances(monkeypatch):
    # ATOM_EPLB_MAX_REBALANCES=2: two periodic rebalances run, then the schedule
    # stops for good -- no more gate evaluations, no per-step prefill reduction.
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "2")
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    _record_single_pass(monitor, counts=[4, 0])

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=8,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)

    for _ in range(3):  # first window (interval//4 = 2) + the first rebalance
        _step(manager)
    assert fired == [1]
    assert not manager.rebalancing_stopped
    for _ in range(8):  # one full interval -> the second rebalance, then stop
        _step(manager)
    assert fired == [1, 1]
    assert manager.rebalance_count == 2
    assert manager.rebalancing_stopped

    dumps = []
    monkeypatch.setattr(monitor, "dump_global_physical_load", lambda: dumps.append(1))
    for _ in range(100):
        _step(manager)
    assert fired == [1, 1]
    assert dumps == []

    def _no_reduce(*args, **kwargs):
        raise AssertionError("a stopped manager must not reduce the prefill flag")

    # With a migration group other than the DP group every step would otherwise
    # all_reduce the has-prefill flag.
    monkeypatch.setattr(torch.distributed, "all_reduce", _no_reduce)
    manager._dp_is_migration_group = False
    manager.on_forward_pass_end(local_has_prefill=True, dp_any_has_prefill=None)


def test_manager_max_rebalances_ignores_gate_skips(monkeypatch):
    # Only rebalances that actually run count toward the limit.
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    _record_single_pass(monitor, counts=[3, 3])  # balanced -> the gate skips

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)
    manager.live_metadata = types.SimpleNamespace(ep_size=2)
    for _ in range(10):
        _step(manager)
    assert fired == []
    assert manager.rebalance_count == 0
    assert not manager.rebalancing_stopped


@pytest.mark.parametrize("value", [None, "0", "-3"])
def test_manager_max_rebalances_unset_or_nonpositive_is_unlimited(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ATOM_EPLB_MAX_REBALANCES", raising=False)
    else:
        monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", value)
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    _record_single_pass(monitor, counts=[4, 0])

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)
    for _ in range(21):  # first window (1) + 20 one-step intervals
        _step(manager)
    assert manager.max_rebalances == 0
    assert len(fired) == 20
    assert not manager.rebalancing_stopped


def test_with_eplb_forward_monitor_passthrough_when_disabled(monkeypatch):
    # When no manager is configured (EPLB off), the decorator is a transparent
    # pass-through and must not touch the monitor/scheduler.
    monkeypatch.setattr(eplb, "_MANAGER", None)

    @eplb.with_eplb_forward_monitor
    def _forward(self, batch):
        return 1

    assert _forward(object(), object()) == 1


def test_execute_rebalance_uses_default_stream_no_explicit_wait(monkeypatch):
    """Migration is enqueued on the default stream (same stream as the forward
    pass), so FIFO ordering holds without an explicit wait_stream/synchronize --
    aligned with SGLang/vllm. _execute_rebalance must never call wait_stream.
    """
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )

    def _fake():
        return
        yield  # pragma: no cover - marks this a generator

    manager._execute_runtime_rebalance = _fake

    waited = {"called": False}

    class _CurrentStream:
        def wait_stream(self, s):
            waited["called"] = True

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _CurrentStream())

    for _ in manager._execute_rebalance():
        pass
    assert not waited["called"]


def test_execute_rebalance_drains_runtime_generator():
    """_execute_rebalance must yield-from the chunked runtime rebalance so a
    forward pass can run between migration chunks.
    """
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    steps = []

    def _fake():
        steps.append("chunk0")
        yield
        steps.append("chunk1")

    manager._execute_runtime_rebalance = _fake

    gen = manager._execute_rebalance()
    next(gen)
    assert steps == ["chunk0"]
    with pytest.raises(StopIteration):
        next(gen)
    assert steps == ["chunk0", "chunk1"]


def _dump_manager(monitor, *, ep_rank, logical_calls):
    """Manager wired for a load-dump test: gate pinned open-skip, stub metadata."""
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        # Balancedness is <= 1.0 by construction, so 0.0 always SKIPs: the dump
        # path must run even when no rebalance follows (observe-only mode).
        rebalance_min_balancedness=0.0,
        rebalance_balancedness_agg="min",
    )
    manager.live_metadata = types.SimpleNamespace(
        ep_size=2,
        ep_rank=ep_rank,
        num_local_physical_experts=1,
        physical_to_logical_map=torch.tensor([[0, 1]], dtype=torch.int32),
        logical_replica_count=torch.tensor([[1, 1]], dtype=torch.int32),
    )

    def _logical():
        logical_calls.append(1)
        return torch.tensor([[10, 2]], dtype=torch.int32)

    monitor.dump_global_logical_load = _logical
    return manager


def test_load_dump_writes_snapshot_on_ep_rank_zero(monkeypatch, tmp_path):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    fake_load = torch.tensor([[10, 2]], dtype=torch.int32)
    monkeypatch.setattr(monitor, "dump_global_physical_load", lambda: fake_load)
    monkeypatch.setenv("ATOM_EPLB_LOAD_DUMP_DIR", str(tmp_path / "dumps"))

    calls = []
    manager = _dump_manager(monitor, ep_rank=0, logical_calls=calls)
    _step(manager)  # consumes interval yield
    _step(manager)  # enters _rebalance -> dump, then the gate skips

    files = sorted((tmp_path / "dumps").glob("expert_load_*.npz"))
    assert [f.name for f in files] == ["expert_load_0001.npz"]
    assert calls == [1]
    assert manager.rebalance_count == 0  # observe-only: placement untouched

    import numpy as np

    snap = np.load(files[0])
    assert snap["physical"].tolist() == [[10, 2]]
    assert snap["logical"].tolist() == [[10, 2]]
    assert int(snap["ep_size"]) == 2
    assert int(snap["num_local_physical"]) == 1


def test_load_dump_runs_the_collective_on_non_zero_ranks(monkeypatch, tmp_path):
    """Only ep_rank 0 writes, but EVERY rank must reach the (collective)
    logical-load all-reduce -- gating the collective itself would hang the EP
    group."""
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    fake_load = torch.tensor([[10, 2]], dtype=torch.int32)
    monkeypatch.setattr(monitor, "dump_global_physical_load", lambda: fake_load)
    monkeypatch.setenv("ATOM_EPLB_LOAD_DUMP_DIR", str(tmp_path / "dumps"))

    calls = []
    manager = _dump_manager(monitor, ep_rank=1, logical_calls=calls)
    _step(manager)
    _step(manager)

    assert calls == [1]
    assert not (tmp_path / "dumps").exists()


def test_load_dump_is_off_without_the_env_var(monkeypatch, tmp_path):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    fake_load = torch.tensor([[10, 2]], dtype=torch.int32)
    monkeypatch.setattr(monitor, "dump_global_physical_load", lambda: fake_load)
    monkeypatch.delenv("ATOM_EPLB_LOAD_DUMP_DIR", raising=False)

    calls = []
    manager = _dump_manager(monitor, ep_rank=0, logical_calls=calls)
    _step(manager)
    _step(manager)

    # No env var -> no dump, and no extra collective on the hot interval path.
    assert calls == []
    assert list(tmp_path.iterdir()) == []
