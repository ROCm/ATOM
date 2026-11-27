# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# EPLBConfig.record_phase: which passes feed the load window and advance the
# rebalance schedule (a PD decode node never runs a prefill pass).

import pytest
from import_guard import skip_if_dependency_missing

torch = pytest.importorskip("torch")

try:
    from atom.config import EPLBConfig
    from atom.model_ops import eplb
except ImportError as _e:  # aiter/triton absent under bare non-GPU pytest
    skip_if_dependency_missing(_e, "requires full atom import env")


def _monitor(phase):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    monitor.initialize(num_layers=1, num_physical=2, device=torch.device("cpu"))
    monitor.record_phase = phase
    return monitor


def _pass(monitor, *, prefill, decode, dummy=False):
    monitor.on_forward_start()
    topk = torch.tensor([[0], [0], [1]], dtype=torch.int32)
    monitor.record(layer_id=0, topk_physical=topk, num_physical=2)
    monitor.on_forward_end(dummy, prefill, decode)


@pytest.mark.parametrize(
    "phase, committed",
    [("prefill", ["prefill"]), ("decode", ["decode"]), ("all", ["prefill", "decode"])],
)
def test_window_commits_only_the_recorded_phase(phase, committed):
    for kind in ("prefill", "decode"):
        monitor = _monitor(phase)
        _pass(monitor, prefill=kind == "prefill", decode=kind == "decode")
        load = monitor._expert_load_window[0].sum().item() if monitor._filled else 0
        assert (load == 3) == (kind in committed), (phase, kind)
    # The default phase keeps its invariant: an unrecorded pass commits no row.
    if phase == "prefill":
        monitor = _monitor(phase)
        _pass(monitor, prefill=False, decode=True)
        assert monitor._filled == 0
    # A dummy pass never commits load, whatever the phase.
    monitor = _monitor(phase)
    _pass(monitor, prefill=False, decode=True, dummy=True)
    assert monitor._expert_load_window.sum().item() == 0


class _FakeTPGroup:
    world_size = 1

    def all_reduce(self, tensor, ca_fp8_quant=False):
        return tensor


def _manager(phase, fired, monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup())
    monitor = _monitor(phase)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=8,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        record_phase=phase,
    )

    def _fake():
        fired.append(1)
        return
        yield  # pragma: no cover - marks this a generator

    manager._execute_runtime_rebalance = _fake
    manager._dp_is_migration_group = True
    return manager


def test_decode_phase_advances_on_decode_steps(monkeypatch):
    # interval 8 -> first rebalance after interval // 4 = 2 steps, on the 3rd.
    fired = []
    manager = _manager("decode", fired, monkeypatch)
    assert manager.monitor.record_phase == "decode"
    for _ in range(3):
        manager.on_forward_pass_end(local_has_prefill=False, dp_any_has_prefill=False)
    assert fired == [1]


def test_prefill_phase_still_waits_for_prefill(monkeypatch):
    fired = []
    manager = _manager("prefill", fired, monkeypatch)
    for _ in range(5):
        manager.on_forward_pass_end(local_has_prefill=False, dp_any_has_prefill=False)
    assert fired == []
    for _ in range(3):
        manager.on_forward_pass_end(local_has_prefill=True, dp_any_has_prefill=True)
    assert fired == [1]


def test_config_validates_record_phase():
    assert EPLBConfig.from_dict({"record_phase": "Decode"}).record_phase == "decode"
    assert EPLBConfig().record_phase == "prefill"
    with pytest.raises(AssertionError):
        EPLBConfig.from_dict({"record_phase": "verify"})


@pytest.mark.parametrize("phase", ["decode", "all"])
def test_decode_phases_commit_a_row_every_step(phase):
    """Every rank commits one row per step (zeros for a dummy or unrecorded
    pass), so slot n is the same step on every rank."""
    busy, idle = _monitor(phase), _monitor(phase)
    for step in range(3):
        _pass(busy, prefill=False, decode=True)
        _pass(idle, prefill=step == 1, decode=False, dummy=step != 1)
    assert busy._filled == idle._filled == 3
    assert busy._expert_load_window[:3, 0].sum().item() == 9
    expect_idle = 3 if phase == "all" else 0  # the prefill step counts in "all"
    assert idle._expert_load_window[:3, 0].sum().item() == expect_idle
