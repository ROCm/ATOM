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


def test_off_neither_clears_nor_adds_to_the_pass():
    """Recording off: `on_forward_start` leaves the pass buffer as it is (no
    per-pass clear) and `record()` adds nothing to it."""
    m = _monitor()
    m._cur_pass_count.fill_(3)
    m.set_recording(False)
    before = m._cur_pass_count.clone()
    m.on_forward_start()
    assert torch.equal(m._cur_pass_count, before)
    m.record(
        layer_id=0,
        topk_physical=torch.tensor([[0], [1], [1]], dtype=torch.int32),
        num_physical=2,
    )
    assert torch.equal(m._cur_pass_count, before)
    # The buffer itself is still handed out: the kernels read the flag.
    assert m.pass_count_buffer(0, 2) is not None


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


class _Layer(types.SimpleNamespace):
    """A MoE layer stand-in hashing by identity, as an nn.Module does (EPLB
    keys its placements by the module)."""

    __hash__ = object.__hash__


def _placement(monitor, label=""):
    p = eplb.ExpertPlacement(monitor, policy=None, label=label)
    p.meta = types.SimpleNamespace(
        logical_to_rank_dispatch_physical_map=torch.zeros(1, 2, dtype=torch.int32),
        logical_to_physical_map=torch.zeros(1, 2, 1, dtype=torch.int32),
        logical_replica_count=torch.ones(1, 2, dtype=torch.int32),
        num_physical_experts=2,
    )
    return p


def test_route_tables_carry_the_flag(monkeypatch):
    m = _monitor()
    layer = _Layer(layer_id=0)
    monkeypatch.setattr(eplb, "_PLACED_LAYERS", {layer: _placement(m)})
    tables = eplb.eplb_route_tables(layer, torch.device("cpu"))
    assert tables.load is not None
    # The fixed-address flag itself, so captured graphs follow set_recording.
    assert tables.record_on is m.record_flag()
    assert eplb.eplb_records(layer)
    m.set_recording(False)
    assert tables.record_on.tolist() == [0]
    # The host state a route reads before it builds the tables.
    assert not eplb.eplb_records(layer)
    m.set_recording(True)
    assert eplb.eplb_records(layer)


def test_route_tables_read_their_own_placements_flag(monkeypatch):
    """A drafter's layers (eplb_config.include_draft_layers) record into
    their own placement's window: their tables carry that window's flag."""
    target, draft = _monitor(), _monitor()
    t_layer, d_layer = _Layer(layer_id=0), _Layer(layer_id=0)
    monkeypatch.setattr(
        eplb,
        "_PLACED_LAYERS",
        {t_layer: _placement(target), d_layer: _placement(draft, "draft ")},
    )
    cpu = torch.device("cpu")
    assert eplb.eplb_route_tables(t_layer, cpu).record_on is target.record_flag()
    assert eplb.eplb_route_tables(d_layer, cpu).record_on is draft.record_flag()
    assert eplb.eplb_route_tables(_Layer(layer_id=0), cpu) is None


class _RouteKernel:
    """`_eplb_route_kernel` stand-in: keeps each launch's arguments."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append((args, kwargs))


@pytest.mark.parametrize("num_shared", [0, 1], ids=["routed", "shared_appended"])
def test_route_launch_gates_its_record_on_the_placements_flag(monkeypatch, num_shared):
    """`_eplb_route` (every EPLB layer `place_experts` routes) hands the
    kernel the placement's own fixed-address flag, which gates its record, so
    a captured launch stops counting when the placement freezes."""
    m = _monitor()
    layer = _Layer(layer_id=0)
    monkeypatch.setattr(eplb, "_PLACED_LAYERS", {layer: _placement(m)})
    kernel = _RouteKernel()
    monkeypatch.setattr(eplb, "_EPLB_HAS_TRITON", True)
    monkeypatch.setattr(eplb, "_eplb_route_kernel", kernel, raising=False)

    def route():
        ids = torch.zeros(3, 1, dtype=torch.int32)
        if num_shared:
            weights = torch.ones(3, 1)
            eplb.eplb_append_shared_map_and_record_fused(
                layer, weights, ids, num_shared, 2, 1.0
            )
        else:
            eplb.eplb_map_and_record_fused(layer, ids)
        args, kwargs = kernel.launches[-1]
        # The record flag is the launch's last positional argument.
        return args[-1], kwargs

    flag, kwargs = route()
    assert flag is m.record_flag()
    assert kwargs["RECORD"]
    m.set_recording(False)
    flag, kwargs = route()
    # Same tensor, now off: the device reads it, nothing on the host changes.
    assert flag is m.record_flag() and flag.tolist() == [0]
    assert kwargs["RECORD"]


def test_one_rank_records_rows_gathered_beside_an_own_launch(monkeypatch):
    layer, kernel = _Layer(layer_id=0), _RouteKernel()
    placement = _placement(_monitor())
    placement.meta.ep_rank = 1  # not the one
    monkeypatch.setattr(eplb, "_PLACED_LAYERS", {layer: placement})
    monkeypatch.setattr(eplb, "_EPLB_HAS_TRITON", True)
    monkeypatch.setattr(eplb, "_eplb_route_kernel", kernel, raising=False)
    ids = torch.zeros(3, 1, dtype=torch.int32)
    eplb.eplb_map_and_record_fused(layer, ids, gathered=True)
    eplb.own_expert_launch(layer)
    eplb.eplb_map_and_record_fused(layer, ids)
    eplb.eplb_map_and_record_fused(layer, ids, gathered=True)
    records = [kwargs["RECORD"] for _, kwargs in kernel.launches]
    assert records == [True, True, False]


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

    def _migrate(plan, placement=None):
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


def _two_placements():
    """A manager with a target and a draft placement, each on its own window
    (as `_draft_placement` builds it)."""
    m = _monitor()
    mgr = _manager(m)
    draft = _placement(_monitor(), "draft ")
    draft.policy = types.SimpleNamespace(
        stop=lambda monitor: None, start=lambda monitor, meta: None
    )
    mgr.placements.append(draft)
    return mgr, mgr.target, draft


def test_a_stopped_placement_stops_only_its_own_record():
    mgr, target, draft = _two_placements()
    mgr._stop_placement(draft, "no swap gains")
    assert not draft.monitor.recording
    assert draft.monitor.record_flag().tolist() == [0]
    # The target still places: its routes keep recording.
    assert target.monitor.recording and not mgr.rebalancing_stopped


def test_stopping_the_schedule_stops_every_record():
    mgr, target, draft = _two_placements()
    mgr._stop_rebalancing("ATOM_EPLB_MAX_REBALANCES=1 reached")
    assert mgr.rebalancing_stopped
    assert not target.monitor.recording and not draft.monitor.recording


def test_the_last_placement_to_stop_stops_the_schedule():
    mgr, target, draft = _two_placements()
    mgr._stop_placement(draft, "no swap gains")
    mgr._stop_placement(target, "no swap gains")
    assert mgr.rebalancing_stopped
    assert not target.monitor.recording and not draft.monitor.recording


def test_start_again_switches_every_record_on():
    mgr, target, draft = _two_placements()
    mgr.policy.start = lambda monitor, live: None
    mgr._disarm = lambda: None
    mgr._stop_rebalancing("ATOM_EPLB_MAX_REBALANCES=1 reached")
    mgr._start_again()
    assert target.monitor.recording and draft.monitor.recording
    assert draft.monitor.record_flag().tolist() == [1]


def test_a_placement_done_first_stops_its_record_while_another_goes_on(
    monkeypatch,
):
    """With ATOM_EPLB_MAX_REBALANCES the target can reach its limit while the
    draft still skips empty windows: the target's routes stop recording at
    once, not only when the whole schedule ends."""
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    mgr, target, draft = _two_placements()
    # Gated with an empty window: the draft's gate skips without counting.
    draft.policy.gated = True
    draft.meta.ep_size = 2
    for _ in range(2):
        _pass(target.monitor, [0, 1])
        _step(mgr)
    assert target.rebalance_count == 1 and draft.rebalance_count == 0
    assert not mgr.rebalancing_stopped
    assert target.stop_reason is not None and draft.stop_reason is None
    assert not target.monitor.recording
    assert target.monitor.record_flag().tolist() == [0]
    # The draft still places: its routes keep recording.
    assert draft.monitor.recording
    # Later points skip the target; the draft finishing stops the schedule.
    for _ in range(4):
        _step(mgr)
    assert target.rebalance_count == 1 and not mgr.rebalancing_stopped
    _pass(draft.monitor, [0, 1])
    draft.policy.plan = lambda monitor, ctx: types.SimpleNamespace(layer_ids=[0])
    for _ in range(5):
        _step(mgr)
    assert draft.rebalance_count == 1 and mgr.rebalancing_stopped
    assert not draft.monitor.recording and not target.monitor.recording
