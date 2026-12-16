# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for the EPLB load record switched off once rebalancing stops
# (ExpertLoadMonitor.set_recording and its device flag), CPU.

import types

import pytest
from aiter_stub import atom_without_aiter

torch = pytest.importorskip("torch")

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")


class _FakeTPGroup:
    world_size = 1


@pytest.fixture(autouse=True)
def _tp(monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup())


def _monitor():
    m = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    m.initialize(num_layers=1, num_physical=2, device=torch.device("cpu"))
    return m


def _pass(m, ids):
    m.on_forward_start()
    m.record(
        layer_id=0,
        topk_physical=torch.tensor(ids, dtype=torch.int32).view(-1, 1),
        num_physical=2,
    )
    m.on_forward_end(is_dummy_run=False)


def test_flag_starts_on():
    m = _monitor()
    assert m.recording
    assert m.record_flag().tolist() == [1]
    assert m.record_flag().dtype == torch.int32


def test_flag_before_initialize_is_none():
    m = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    assert m.record_flag() is None
    m.set_recording(False)  # no device flag yet: host state only
    m.initialize(num_layers=1, num_physical=2, device=torch.device("cpu"))
    assert m.record_flag().tolist() == [0]


def test_off_keeps_the_window_and_records_nothing():
    m = _monitor()
    _pass(m, [0, 0, 1])
    before = m.dump_global_physical_load().clone()
    m.set_recording(False)
    assert m.record_flag().tolist() == [0]
    _pass(m, [1, 1, 1, 1])
    # Nothing recorded, nothing committed: the window holds what it held.
    assert torch.equal(m.dump_global_physical_load(), before)


def test_on_again_starts_from_a_zero_pass():
    m = _monitor()
    m.set_recording(False)
    # A route kernel that ran meanwhile would not have written; simulate junk.
    m._cur_pass_count.fill_(7)
    m.set_recording(True)
    assert m.record_flag().tolist() == [1]
    assert m._cur_pass_count.sum().item() == 0
    _pass(m, [1])
    assert m.dump_global_physical_load().tolist() == [[0, 1]]


def test_route_tables_carry_the_flag(monkeypatch):
    m = _monitor()
    meta = types.SimpleNamespace(
        logical_to_rank_dispatch_physical_map=torch.zeros(1, 2, dtype=torch.int32),
        logical_to_physical_map=torch.zeros(1, 2, 1, dtype=torch.int32),
        logical_replica_count=torch.ones(1, 2, dtype=torch.int32),
        num_physical_experts=2,
    )
    cfg = types.SimpleNamespace(
        eplb_enable=True, eplb_config=types.SimpleNamespace(load_window_size=2)
    )
    monkeypatch.setattr(eplb, "get_live_expert_location_metadata", lambda: meta)
    monkeypatch.setattr(eplb, "get_current_atom_config", lambda: cfg)
    monkeypatch.setattr(eplb, "get_expert_load_monitor", lambda **_: m)
    layer = types.SimpleNamespace(layer_id=0)
    tables = eplb.eplb_route_tables(layer, torch.device("cpu"))
    assert tables.load is not None
    # The fixed-address flag itself, so captured graphs follow set_recording.
    assert tables.record_on is m.record_flag()
    m.set_recording(False)
    assert tables.record_on.tolist() == [0]


def _manager(monitor):
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=4,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
    )
    mgr.live_metadata = types.SimpleNamespace(ep_size=2)
    mgr._ep_group = object()
    mgr.policy.plan = lambda monitor, ctx: types.SimpleNamespace(layer_ids=[0])

    def _migrate(plan):
        return
        yield  # pragma: no cover

    mgr._execute_runtime_rebalance = _migrate
    return mgr


def _step(mgr):
    mgr._dp_is_migration_group = True
    mgr.on_forward_pass_end(local_has_prefill=True, dp_any_has_prefill=True)


def test_max_rebalances_switches_recording_off(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    m = _monitor()
    mgr = _manager(m)
    # interval//4 = 1 first-window step, then the gate rebalances once.
    assert m.recording
    _pass(m, [0, 1])
    _step(mgr)
    assert m.recording and not mgr.rebalancing_stopped
    _pass(m, [0, 1])
    _step(mgr)
    assert mgr.rebalancing_stopped
    assert not m.recording and m.record_flag().tolist() == [0]


def test_a_plan_with_nothing_to_move_switches_recording_off():
    m = _monitor()
    mgr = _manager(m)
    mgr.policy.plan = lambda monitor, ctx: types.SimpleNamespace(
        layer_ids=[], stop_reason="no swap gains"
    )
    _pass(m, [0, 1])
    for _ in range(2):
        _step(mgr)
    assert mgr.rebalancing_stopped and not m.recording


def test_start_again_switches_recording_on(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    m = _monitor()
    mgr = _manager(m)
    mgr.policy.start = lambda monitor, live: None
    mgr._disarm = lambda: None
    for _ in range(3):
        _pass(m, [0, 1])
        _step(mgr)
    assert not m.recording
    mgr._start_again()
    assert not mgr.rebalancing_stopped
    assert m.recording and m.record_flag().tolist() == [1]
