# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Engine statistics: the servers' snapshots, non-blocking polling, and the collector."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from atomrl.engine.inference.atom_ray_server import ATOMRayServer
from atomrl.engine.inference.engine_stats_poll import EngineStatsPollMixin
from atomrl.engine.inference.vllm_ray_server import VLLMRayServer
from atomrl.insight.api.engine import COUNTER_KEYS, GAUGE_KEYS
from atomrl.insight.api.plugins import StillRunning
from atomrl.insight.api.services import ENGINE_STATS_SOURCE, RuntimeServices
from atomrl.insight.core.config import OptionError
from atomrl.insight.plugins.collectors import engine as engine_collector
from atomrl.insight.plugins.collectors.engine import (
    STEP_KV_USAGE_MAX,
    STEP_PREEMPTIONS,
    EngineCollector,
)

ATOM_STATS = {
    "enabled": True,
    "requests_running": 12,
    "requests_waiting": 0,
    "requests_finished": 40,
    "prompt_tokens": 1000,
    "generation_tokens": 9000,
    "preemptions": 3,
    "kv_cache_usage_ratio": 0.71,
}


def _atom_server(stats) -> ATOMRayServer:
    server = object.__new__(ATOMRayServer)
    server.replica_rank = 2
    server._insight_instance = "abc"
    server.engine = SimpleNamespace(get_metrics_statistics=stats)
    return server


def test_atom_snapshot_maps_atom_keys() -> None:
    snapshot = _atom_server(lambda: dict(ATOM_STATS)).engine_stats()
    assert snapshot["replica"] == 2 and snapshot["instance"] == "abc"
    assert snapshot["finished_requests"] == 40 and snapshot["kv_cache_usage"] == 0.71
    assert snapshot["generation_tokens"] == 9000 and snapshot["boundaries"] == []
    assert snapshot["resolution_s"] > 0 and snapshot["read_wall_ns"] > 0


def test_atom_snapshot_reports_none_not_zero() -> None:
    for stats in (lambda: {"enabled": False, "preemptions": 0}, dict):
        snapshot = _atom_server(stats).engine_stats()
        assert all(snapshot[key] is None for key in COUNTER_KEYS + GAUGE_KEYS)

    def broken():
        raise RuntimeError("engine core gone")

    assert _atom_server(broken).engine_stats()["preemptions"] is None


def test_boundaries_are_kept_only_once_a_collector_asks() -> None:
    server = _atom_server(lambda: dict(ATOM_STATS))
    server._insight_boundary("pause")
    first = server.engine_stats()
    assert first["boundaries"] == []
    server._insight_boundary("pause")
    server._insight_boundary("resume")
    second = server.engine_stats()
    assert [b["boundary"] for b in second["boundaries"]] == ["pause", "resume"]
    assert server.engine_stats()["boundaries"] == []


def test_vllm_snapshot_is_all_none_until_p3() -> None:
    server = object.__new__(VLLMRayServer)
    server.replica_rank = 1
    snapshot = server.engine_stats()
    assert snapshot["replica"] == 1 and snapshot["boundaries"] == []
    assert all(snapshot[key] is None for key in COUNTER_KEYS + GAUGE_KEYS)


class Ref:
    def __init__(self, server: Server) -> None:
        self.replica, self.n = server.replica, server.calls
        self.fail, self.answers, self.late = server.fail, server.answers, server.late


class Server:
    """A replica; with ``answers`` set, its requests complete straight away.

    With ``late`` set, they complete only while someone waits for them.
    """

    def __init__(
        self,
        replica: int,
        fail: bool = False,
        answers: bool = False,
        late: bool = False,
    ) -> None:
        self.replica, self.fail, self.answers, self.late = replica, fail, answers, late
        self.calls = 0
        self.engine_stats = SimpleNamespace(remote=self._remote)

    def _remote(self) -> Ref:
        self.calls += 1
        return Ref(self)


class Manager(EngineStatsPollMixin):
    def __init__(self, servers) -> None:
        self.servers = servers


@pytest.fixture
def fake_ray(monkeypatch):
    import ray

    ready: set[Ref] = set()

    def wait(refs, num_returns=1, timeout=0):
        done = [r for r in refs if r in ready or r.answers or (r.late and timeout)]
        return done, [r for r in refs if r not in done]

    def get(ref):
        if ref.fail:
            raise RuntimeError("actor died")
        return {"replica": ref.replica, "n": ref.n}

    monkeypatch.setattr(ray, "wait", wait)
    monkeypatch.setattr(ray, "get", get)
    return ready


def test_poll_keeps_one_request_per_replica_even_when_it_hangs(fake_ray) -> None:
    servers = [Server(0), Server(1)]
    manager = Manager(servers)
    assert manager.poll() == []
    assert [s.calls for s in servers] == [1, 1]
    assert manager.poll() == []
    assert [s.calls for s in servers] == [1, 1], "nothing is resent while outstanding"
    fake_ray.add(manager._engine_stats_pending[0][0])
    assert manager.poll() == [{"replica": 0, "n": 1}]
    assert [s.calls for s in servers] == [2, 1], "replica 1 hangs and gets nothing new"
    assert set(manager.outstanding()) == {0, 1}


def test_a_replaced_actor_gets_a_fresh_request(fake_ray) -> None:
    servers = [Server(0)]
    manager = Manager(servers)
    manager.poll()
    servers[0] = Server(0)
    manager.poll()
    assert servers[0].calls == 1


def test_a_failed_request_is_reported(fake_ray) -> None:
    servers = [Server(0, fail=True)]
    manager = Manager(servers)
    manager.poll()
    fake_ray.add(manager._engine_stats_pending[0][0])
    assert manager.poll()[0]["error"].startswith("RuntimeError")


def test_drain_collects_what_is_left_and_one_fresh_snapshot(fake_ray) -> None:
    servers = [Server(0, answers=True), Server(1)]
    manager = Manager(servers)
    manager.poll()
    drained = manager.drain(1.0)
    # Replica 0's last request, then the fresh one sent at the drain; replica 1
    # hangs, stays outstanding, and gets nothing more.
    assert drained == [{"replica": 0, "n": 1}, {"replica": 0, "n": 2}]
    assert [s.calls for s in servers] == [2, 1]
    assert set(manager.outstanding()) == {1}


def test_a_request_from_before_the_drain_is_followed_by_a_fresh_one(fake_ray) -> None:
    servers = [Server(0, late=True)]
    manager = Manager(servers)
    manager.poll()
    drained = manager.drain(1.0)
    # The first request was sent before the drain, so its snapshot may predate
    # a final weight load; the second was sent during it and isn't repeated.
    assert drained == [{"replica": 0, "n": 1}, {"replica": 0, "n": 2}]
    assert servers[0].calls == 2
    assert manager.outstanding() == {}


class FakeSource:
    def __init__(self) -> None:
        self.batches: list[list[dict]] = []
        self.ages: dict[int, float] = {}
        self.drained: list[dict] = []

    def poll(self):
        return self.batches.pop(0) if self.batches else []

    def outstanding(self):
        return dict(self.ages)

    def drain(self, timeout_s):
        drained, self.drained = self.drained, []
        return drained


def _snap(replica=0, instance="a", boundary=None, **values):
    base = {key: values.get(key) for key in COUNTER_KEYS + GAUGE_KEYS}
    return {
        "replica": replica,
        "instance": instance,
        "read_wall_ns": 1,
        "resolution_s": 1.0,
        "boundary": boundary,
        **base,
    }


@pytest.fixture
def collector(recorder):
    source = FakeSource()
    collector = EngineCollector({"interval_s": 3600.0, "timeout_s": 5.0})
    collector.start(
        None, RuntimeServices(observer=recorder, named={ENGINE_STATS_SOURCE: source})
    )
    yield collector, source
    collector.stop()


def test_deltas_resets_and_boundaries(collector, recorder) -> None:
    collector, source = collector
    pause = _snap(boundary="pause", preemptions=10, generation_tokens=100)
    resume = _snap(boundary="resume", preemptions=14, generation_tokens=120)
    source.batches = [
        [_snap(preemptions=10, generation_tokens=100, kv_cache_usage=0.5)],
        [
            {
                **_snap(preemptions=15, generation_tokens=150, kv_cache_usage=0.9),
                "boundaries": [pause, resume],
            }
        ],
        [_snap(instance="b", preemptions=1, generation_tokens=5)],
        [_snap(instance="b", preemptions=0, generation_tokens=6)],
        [_snap(instance="b", preemptions=None, generation_tokens=9)],
    ]
    for _ in range(5):
        collector.poll_once()
    events = recorder.of("engine")
    assert [e["name"] for e in events] == [
        "poll",
        "pause",
        "resume",
        "poll",
        "poll",
        "poll",
        "poll",
    ]
    assert events[0]["deltas"] == {}
    assert events[2]["deltas"]["preemptions"] == 4  # across the weight load
    assert events[3]["deltas"] == {"preemptions": 1, "generation_tokens": 30}
    assert events[4]["reset"] is True and events[4]["deltas"] == {}  # new instance
    assert events[5]["reset"] is True  # a counter went down
    assert events[6]["deltas"] == {"generation_tokens": 3}  # None has no delta
    assert collector.health()["resets"] == 2


def test_step_metrics_omit_what_wasnt_reported(collector) -> None:
    collector, source = collector
    assert collector.take_step_metrics() == {}
    source.batches = [
        [_snap(preemptions=2, kv_cache_usage=0.4)],
        [_snap(preemptions=5, kv_cache_usage=0.8)],
    ]
    collector.poll_once()
    collector.poll_once()
    assert collector.take_step_metrics() == {
        STEP_PREEMPTIONS: 3.0,
        STEP_KV_USAGE_MAX: 0.8,
    }
    assert collector.take_step_metrics() == {}


def test_timeouts_are_counted_once_per_outstanding_request(collector) -> None:
    collector, source = collector
    source.ages = {0: 6.0, 1: 1.0}
    collector.poll_once()
    collector.poll_once()
    assert collector.health()["timeouts"] == 1
    source.ages = {1: 1.0}
    collector.poll_once()
    source.ages = {0: 7.0}
    collector.poll_once()
    health = collector.health()
    assert health["timeouts"] == 2 and health["timed_out_now"] == 1


def test_a_replacement_request_that_runs_late_counts_again(collector) -> None:
    collector, source = collector
    source.ages = {0: 6.0}
    collector.poll_once()
    source.ages = {0: 0.01}  # completed, and poll() sent the next request
    collector.poll_once()
    assert collector.health()["timed_out_now"] == 0
    source.ages = {0: 5.5}
    collector.poll_once()
    health = collector.health()
    assert health["timeouts"] == 2 and health["timed_out_now"] == 1


@pytest.mark.parametrize(
    "options",
    [{"interval_s": 0.0}, {"interval_s": -1.0}, {"timeout_s": 0}, {"interval_s": None}],
)
def test_a_collector_that_would_spin_or_never_poll_is_refused(options) -> None:
    with pytest.raises(OptionError):
        EngineCollector(options)


def test_stopping_drains_what_the_last_poll_missed(collector, recorder) -> None:
    collector, source = collector
    source.batches = [[_snap(preemptions=1)]]
    collector.poll_once()
    loaded = _snap(boundary="weights_loaded", preemptions=3)
    source.drained = [{**_snap(preemptions=3), "boundaries": [loaded]}]
    source.ages = {1: 0.4}  # replica 1 didn't answer the drain
    collector.stop()
    names = [e["name"] for e in recorder.of("engine")]
    assert names == ["poll", "weights_loaded", "poll"]
    assert collector.health()["final_drain"] == {
        "snapshots": 1,
        "replicas_unanswered": 1,
    }


def test_a_source_without_drain_still_stops(recorder) -> None:
    class Source(FakeSource):
        drain = None

    collector = EngineCollector({"interval_s": 3600.0})
    collector.start(
        None,
        RuntimeServices(observer=recorder, named={ENGINE_STATS_SOURCE: Source()}),
    )
    collector.stop()
    assert collector.health()["final_drain"] is None


def test_a_poll_still_running_at_stop_is_reported_and_not_drained(
    monkeypatch, recorder
) -> None:
    entered, release = threading.Event(), threading.Event()

    class Stuck(FakeSource):
        def poll(self):
            entered.set()
            release.wait(5.0)
            return []

    source = Stuck()
    source.drained = [_snap()]
    monkeypatch.setattr(engine_collector, "STOP_TIMEOUT_S", 0.05)
    collector = EngineCollector({"interval_s": 0.01})
    collector.start(
        None, RuntimeServices(observer=recorder, named={ENGINE_STATS_SOURCE: source})
    )
    try:
        assert entered.wait(1.0)
        with pytest.raises(StillRunning, match="no final drain"):
            collector.stop()
        assert source.drained, "the drain would have raced the poll"
        assert collector.health()["final_drain"] is None
    finally:
        release.set()


def test_errors_are_counted(collector) -> None:
    collector, source = collector
    source.batches = [[{"replica": 0, "error": "RuntimeError: died"}]]
    collector.poll_once()
    assert collector.health()["errors"] == 1


def test_a_run_without_a_source_fails_to_start(recorder) -> None:
    collector = EngineCollector({})
    with pytest.raises(RuntimeError, match="no engine statistics source"):
        collector.start(None, RuntimeServices(observer=recorder))
