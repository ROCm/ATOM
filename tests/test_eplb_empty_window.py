# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for the empty-window skip of the EPLB rebalance schedule in
# atom/model_ops/eplb.py (manager scheduling only, CPU).

import threading
import types

import pytest
from aiter_stub import atom_without_aiter

torch = pytest.importorskip("torch")

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")


class _FakeTPGroup:
    world_size = 1


def _monitor(window_size, counts=None):
    m = eplb.ExpertLoadMonitor(enabled=True, window_size=window_size)
    m.initialize(num_layers=1, num_physical=2, device=torch.device("cpu"))
    if counts is not None:
        _record(m, counts)
    return m


def _record(m, counts, is_dummy_run=False):
    m.on_forward_start()
    ids = []
    for expert, n in enumerate(counts):
        ids += [expert] * n
    if ids:
        m.record(
            layer_id=0,
            topk_physical=torch.tensor(ids, dtype=torch.int32).view(-1, 1),
            num_physical=len(counts),
        )
    m.on_forward_end(is_dummy_run=is_dummy_run)


def _manager(monitor, interval):
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=interval,
        rebalance_min_balancedness=2.0,  # always rebalance when the gate runs
        rebalance_balancedness_agg="min",
    )
    mgr.live_metadata = types.SimpleNamespace(ep_size=2)
    mgr._ep_group = object()
    fired = []

    # The gate and the counting are the manager's; the policy's plan and the
    # migration are faked.
    def _plan(monitor, ctx):
        fired.append(monitor.dump_global_physical_load().clone())
        return types.SimpleNamespace(layer_ids=[0])

    def _migrate(plan, placement=None):
        return
        yield  # pragma: no cover - marks this a generator

    mgr.policy.plan = _plan
    mgr._execute_runtime_rebalance = _migrate
    return mgr, fired


def _step(mgr, has_prefill=True):
    mgr._dp_is_migration_group = True
    mgr.on_forward_pass_end(
        local_has_prefill=has_prefill, dp_any_has_prefill=has_prefill
    )


@pytest.fixture(autouse=True)
def _tp(monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup())


def test_loaded_window_rebalances():
    mgr, fired = _manager(_monitor(2, [4, 0]), interval=8)
    for _ in range(3):  # interval//4 = 2 first-window steps, then fire
        _step(mgr)
    assert len(fired) == 1
    assert fired[0].tolist() == [[4, 0]]


def test_empty_window_skips_without_counting(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    mon = _monitor(2)
    mgr, fired = _manager(mon, interval=4)
    # Only dummy steps so far (e.g. start-up warm-up on the P instance of a
    # P/D deployment): the window is empty when the gate first runs.
    _record(mon, [4, 0], is_dummy_run=True)
    _step(mgr)  # first window (interval//4 = 1)
    _step(mgr)  # gate: empty window -> skip, not counted
    assert fired == [] and mgr.rebalance_count == 0
    assert not mgr.rebalancing_stopped
    # Real load arrives; the next interval rebalances once, then freezes.
    for _ in range(4):
        _record(mon, [4, 0])
        _step(mgr)
    assert len(fired) == 1 and mgr.rebalancing_stopped
    assert mgr.rebalance_count == 1


def _drain(gen):
    for _ in gen:
        pass


def test_empty_window_keeps_last_balancedness():
    mgr, fired = _manager(_monitor(2), interval=4)
    mgr.target.last_balancedness = 0.25  # from an earlier loaded window
    _drain(mgr._rebalance())
    assert fired == [] and mgr.rebalance_count == 0
    assert mgr.last_balancedness == 0.25


def test_has_load_comes_from_the_reduced_load(monkeypatch):
    # This rank recorded nothing (local window empty), but the all-reduced
    # load the gate reads carries another rank's tokens: every rank sees the
    # same reduced tensor, so every rank rebalances.
    mon = _monitor(2)
    mgr, fired = _manager(mon, interval=4)
    reduced = torch.tensor([[3, 1]], dtype=torch.int32)
    monkeypatch.setattr(mon, "dump_global_physical_load", lambda: reduced.clone())
    _drain(mgr._rebalance())
    assert len(fired) == 1 and mgr.rebalance_count == 1
    assert mgr.last_balancedness == pytest.approx(2.0 / 3.0)
    # ...and conversely a reduced all-zero window skips even if this rank's
    # own window had tokens.
    _record(mon, [4, 0])
    monkeypatch.setattr(
        mon, "dump_global_physical_load", lambda: torch.zeros(1, 2, dtype=torch.int32)
    )
    _drain(mgr._rebalance())
    assert len(fired) == 1 and mgr.rebalance_count == 1


class _ReadbackCounter:
    """The host readbacks made on the test's own thread: not those another
    thread of the process makes meanwhile."""

    def __init__(self, monkeypatch):
        self.calls = []
        thread = threading.get_ident()
        for name in ("cpu", "item", "tolist", "numpy"):
            orig = getattr(torch.Tensor, name)

            def _wrap(t, *a, _orig=orig, _name=name, **k):
                if threading.get_ident() == thread and (
                    t.device.type != "cpu" or _name != "tolist"
                ):
                    self.calls.append(_name)
                return _orig(t, *a, **k)

            monkeypatch.setattr(torch.Tensor, name, _wrap)


@pytest.mark.parametrize("counts", [[4, 0], [0, 0]])
def test_one_host_readback_per_check(monkeypatch, counts):
    mon = _monitor(2, counts)
    mgr, fired = _manager(mon, interval=4)
    load = mon.dump_global_physical_load()
    monkeypatch.setattr(mon, "dump_global_physical_load", lambda: load)
    counter = _ReadbackCounter(monkeypatch)
    _drain(mgr._rebalance())
    # tolist() of the already-CPU stacked tensor is not counted: one .cpu().
    assert counter.calls == ["cpu"]
    assert len(fired) == (1 if any(counts) else 0)


def _reference_balancedness(load, ep, agg):
    # The pre-change computation (boolean indexing, two separate readbacks).
    load_f = load.to(torch.float32)
    num_l, num_p = load_f.shape
    if ep <= 0 or num_p % ep != 0:
        return 0.0
    perg = load_f.view(num_l, ep, num_p // ep).sum(dim=2)
    per_layer_max = perg.max(dim=1).values
    per_layer_mean = perg.mean(dim=1)
    per_layer_bal = torch.ones_like(per_layer_mean)
    nonzero = per_layer_max > 0
    per_layer_bal[nonzero] = per_layer_mean[nonzero] / per_layer_max[nonzero]
    if agg == "mean":
        return float(per_layer_bal.mean().item())
    return float(per_layer_bal.min().item())


@pytest.mark.parametrize("agg", ["min", "mean"])
@pytest.mark.parametrize("ep", [1, 2, 4, 3])
def test_balancedness_matches_previous_formula(agg, ep):
    gen = torch.Generator().manual_seed(0)
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=_monitor(2),
        rebalance_interval=4,
        rebalance_min_balancedness=0.5,
        rebalance_balancedness_agg=agg,
    )
    mgr.live_metadata = types.SimpleNamespace(ep_size=ep)
    for trial in range(20):
        load = torch.randint(0, 50, (5, 8), generator=gen, dtype=torch.int32)
        load[trial % 5] = 0  # a layer with zero max
        if trial % 7 == 0:
            load[:, : 8 // 2] = 0  # sparse layers
        ref = _reference_balancedness(load, ep, agg)
        bal, has_load = mgr._compute_balancedness_stats(load)
        assert bal == ref
        assert has_load is bool(load.sum() > 0)
        assert mgr._compute_balancedness(load) == ref
    zero = torch.zeros(5, 8, dtype=torch.int32)
    assert mgr._compute_balancedness_stats(zero) == (
        _reference_balancedness(zero, ep, agg),
        False,
    )
