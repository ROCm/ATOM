# SPDX-License-Identifier: MIT
"""Save-pin budget: stale clock, retire path and held-since pruning."""

from types import SimpleNamespace

from test_offload_save_budget import _admit, _finish, _mk

from atom.kv_transfer.offload import chunked_scheduler as cs


def _clock(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(cs.time, "monotonic", lambda: clock[0])
    return clock


def test_stale_clock_starts_when_the_request_finishes(monkeypatch):
    clock = _clock(monkeypatch)
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.2, stale_s=1000.0)
    _admit(sched, bm, 1, 40)
    sched.build_connector_meta()  # pins 10 blocks
    late = _admit(sched, bm, 2, 40)  # still running: held back by the budget
    sched.build_connector_meta()
    assert (
        "2" in sched._save_tracker and "2" not in sched._held_save_since
    )  # no stamp while running
    clock[0] += 5000.0  # a long time passes while it runs
    _finish(sched, bm, late)
    sched.build_connector_meta()  # first held pass after the finish: stamp, no drop
    assert "2" in sched._save_tracker and "2" in sched._held_save_since
    assert sched.stale_saves_dropped == 0
    clock[0] += 1001.0
    sched.build_connector_meta()  # stale for longer than the limit: dropped
    assert "2" not in sched._save_tracker and "2" not in sched._held_save_since
    assert sched.stale_saves_dropped == 1 and sched.stale_saves_dropped_tokens == 40


def test_stale_drop_takes_the_retire_path_and_returns_the_teardown_lease(monkeypatch):
    clock = _clock(monkeypatch)
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.2, stale_s=10.0)
    # teardown leases the unemitted suffix when the source is not re-acquired late
    monkeypatch.setattr(type(sched), "_reacquires_late_source", lambda self: False)
    _admit(sched, bm, 1, 40)
    sched.build_connector_meta()
    done = _admit(sched, bm, 2, 40)
    protected = _finish(sched, bm, done)
    assert protected and id(done) in sched._save_lease_blocks  # leased at teardown
    sched.build_connector_meta()
    clock[0] += 11.0
    sched.build_connector_meta()
    assert "2" not in sched._save_tracker
    assert id(done) not in sched._save_lease_blocks  # lease handed back, not leaked
    released = set()
    for blocks in sched.take_source_safe_releases():
        released |= set(blocks)
    assert released and released <= set(protected)


def test_held_since_is_pruned_when_the_tracker_entry_leaves_any_other_way(monkeypatch):
    _clock(monkeypatch)
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.2, stale_s=1000.0)
    _admit(sched, bm, 1, 40)
    sched.build_connector_meta()
    done = _admit(sched, bm, 2, 40)
    _finish(sched, bm, done)
    sched.build_connector_meta()
    assert "2" in sched._held_save_since
    sched.abandon_save("2")  # e.g. a reclaimed lease
    sched.build_connector_meta()
    assert "2" not in sched._held_save_since


def test_kv_occupancy_diag_failure_never_breaks_schedule(monkeypatch, caplog):
    from atom.model_engine import kv_occupancy_diag
    from atom.model_engine.scheduler import Scheduler

    calls = []

    def boom(sched, result):
        calls.append(1)
        raise RuntimeError("diag bug")

    monkeypatch.setattr(kv_occupancy_diag, "on_schedule", boom)
    kv = SimpleNamespace(poll_fetches=lambda: None, flush=lambda: None)
    fake = SimpleNamespace(
        block_manager=SimpleNamespace(kv=kv, reserved_decode_blocks=0),
        _schedule=lambda: None,
        pd_admission=None,
        _record_throughput=lambda **_: None,
    )
    assert Scheduler.schedule(fake) is None
    assert Scheduler.schedule(fake) is None
    assert (
        calls == [1] and fake._kv_occ_diag_off is True
    )  # disabled after the first error, scheduling unaffected
