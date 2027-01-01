# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.engine.inference.atom_ray_server import ATOMRayServer, ATOMReplicaManager
from atomrl.trainer import rl_trainer as rl_trainer_module
from atomrl.trainer.rl_trainer import RLTrainer


class _RemoteMethod:
    def __init__(self, value):
        self.value = value

    def remote(self):
        return self.value


class _StatsServer:
    def __init__(self, stats):
        self.get_mtp_statistics = _RemoteMethod(stats)


class _Ray:
    @staticmethod
    def get(value):
        return value


def _stats(*, draft, accepted, distribution):
    return {
        "enabled": True,
        "total_draft_tokens": draft,
        "total_accepted_tokens": accepted,
        "distribution": distribution,
    }


def test_server_sync_and_async_mtp_statistics_rpc_return_engine_snapshot():
    expected = _stats(draft=12, accepted=7, distribution={0: 1, 2: 3})
    server = object.__new__(ATOMRayServer)
    server.engine = SimpleNamespace(get_mtp_statistics=lambda: expected)

    assert server._get_mtp_statistics_sync() == expected
    assert asyncio.run(server.get_mtp_statistics()) == expected


def test_server_mtp_statistics_rpc_is_disabled_before_launch():
    server = object.__new__(ATOMRayServer)
    server.engine = None

    assert server._get_mtp_statistics_sync() == {"enabled": False}
    assert asyncio.run(server.get_mtp_statistics()) == {"enabled": False}


def test_manager_aggregates_cumulative_statistics_across_all_replicas(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    manager = object.__new__(ATOMReplicaManager)
    manager.servers = [
        _StatsServer(_stats(draft=10, accepted=4, distribution={0: 2, 1: 1, 2: 1})),
        _StatsServer(_stats(draft=15, accepted=8, distribution={0: 1, 2: 4})),
        _StatsServer(_stats(draft=5, accepted=2, distribution={0: 1, 2: 1})),
    ]

    stats = manager.get_mtp_statistics()

    assert stats == {
        "enabled": True,
        "replica_statistics": [
            _stats(draft=10, accepted=4, distribution={0: 2, 1: 1, 2: 1}),
            _stats(draft=15, accepted=8, distribution={0: 1, 2: 4}),
            _stats(draft=5, accepted=2, distribution={0: 1, 2: 1}),
        ],
        "total_steps": 11,
        "total_draft_tokens": 30,
        "total_accepted_tokens": 14,
        "acceptance_rate": pytest.approx(14 / 30),
        "average_tokens_per_forward": pytest.approx(1 + 14 / 11),
        "distribution": {0: 4, 1: 1, 2: 6},
        "distribution_percent": {
            0: pytest.approx(4 / 11),
            1: pytest.approx(1 / 11),
            2: pytest.approx(6 / 11),
        },
    }


def test_manager_rejects_mixed_enabled_state_across_dp8(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    manager = object.__new__(ATOMReplicaManager)
    manager.servers = [
        _StatsServer(
            _stats(draft=i + 1, accepted=i, distribution={0: 1})
            if i not in {2, 6}
            else {"enabled": False}
        )
        for i in range(8)
    ]

    with pytest.raises(
        RuntimeError,
        match=r"mixed speculative statistics.*enabled=\[0, 1, 3, 4, 5, 7\].*disabled=\[2, 6\]",
    ):
        manager.get_mtp_statistics()


def test_manager_returns_disabled_for_policy_only_replicas(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    manager = object.__new__(ATOMReplicaManager)
    manager.servers = [_StatsServer({"enabled": False}) for _ in range(8)]

    assert manager.get_mtp_statistics() == {"enabled": False}


class _SnapshotManager:
    def __init__(self, snapshots, events):
        self.snapshots = iter(snapshots)
        self.events = events

    def get_mtp_statistics(self):
        self.events.append("stats")
        return next(self.snapshots)


def _trainer(snapshots, events, *, draft_enabled=True):
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(draft=SimpleNamespace(enabled=draft_enabled))
    )
    trainer._ray_rollout_mgr = _SnapshotManager(snapshots, events)
    trainer._ray_vllm_engine = SimpleNamespace(sleep=lambda: events.append("sleep"))
    trainer._release_actor_cached_memory = lambda **_kw: events.append("release")
    trainer._collect_rollout_batch = lambda step, _: (
        events.append(f"rollout:{step}") or (f"batch:{step}",)
    )
    trainer._last_rollout_spec_snapshot = None
    return trainer


def test_sync_rollout_reports_exact_cumulative_delta_and_distribution():
    events = []
    trainer = _trainer(
        [
            _stats(draft=100, accepted=50, distribution={0: 10, 1: 20, 2: 10}),
            _stats(draft=124, accepted=65, distribution={0: 12, 1: 23, 2: 15}),
        ],
        events,
    )

    assert trainer._collect_sync_rollout_and_sleep(0, 1) == ("batch:0",)
    assert events == ["release", "stats", "rollout:0", "stats", "sleep"]
    assert trainer._last_rollout_spec_metrics == {
        "rollout/spec_enabled": 1.0,
        "rollout/spec_total_steps": 10.0,
        "rollout/spec_total_draft_tokens": 24.0,
        "rollout/spec_total_accepted_tokens": 15.0,
        "rollout/spec_acceptance_rate": pytest.approx(15 / 24),
        "rollout/spec_acceptance_length": 2.5,
        "rollout/spec_distribution_count/0": 2.0,
        "rollout/spec_distribution_count/1": 3.0,
        "rollout/spec_distribution_count/2": 5.0,
        "rollout/spec_distribution_percent/0": pytest.approx(0.2),
        "rollout/spec_distribution_percent/1": pytest.approx(0.3),
        "rollout/spec_distribution_percent/2": pytest.approx(0.5),
    }


def test_rollout_step_zero_precedes_update_zero_and_step_one_uses_updated_pair():
    events = []
    trainer = _trainer(
        [
            _stats(draft=0, accepted=0, distribution={}),
            _stats(draft=4, accepted=1, distribution={0: 1, 1: 1}),
            _stats(draft=4, accepted=1, distribution={0: 1, 1: 1}),
            _stats(draft=8, accepted=4, distribution={0: 1, 1: 2, 2: 1}),
        ],
        events,
    )

    trainer._collect_sync_rollout_and_sleep(0, 1)
    step0 = dict(trainer._last_rollout_spec_metrics)
    events.append("update:0")
    trainer._collect_sync_rollout_and_sleep(1, 1)
    step1 = dict(trainer._last_rollout_spec_metrics)

    assert events.index("rollout:0") < events.index("update:0")
    assert events.index("update:0") < events.index("rollout:1")
    assert step0["rollout/spec_total_accepted_tokens"] == 1
    assert step1["rollout/spec_total_accepted_tokens"] == 3


def test_sleep_between_rollouts_does_not_reset_cumulative_counters():
    events = []
    trainer = _trainer(
        [
            _stats(draft=0, accepted=0, distribution={}),
            _stats(draft=4, accepted=2, distribution={1: 2}),
            _stats(draft=4, accepted=2, distribution={1: 2}),
            _stats(draft=9, accepted=5, distribution={1: 3, 2: 1}),
        ],
        events,
    )

    trainer._collect_sync_rollout_and_sleep(0, 1)
    trainer._collect_sync_rollout_and_sleep(1, 1)

    assert trainer._last_rollout_spec_metrics["rollout/spec_total_draft_tokens"] == 5
    assert trainer._last_rollout_spec_metrics["rollout/spec_total_accepted_tokens"] == 3


def test_increases_between_rollout_windows_are_allowed_but_not_reported():
    events = []
    trainer = _trainer(
        [
            _stats(draft=0, accepted=0, distribution={0: 0, 1: 0}),
            _stats(draft=4, accepted=2, distribution={0: 1, 1: 2}),
            # Validation generation between windows advances cumulative stats.
            _stats(draft=10, accepted=5, distribution={0: 2, 1: 5}),
            _stats(draft=16, accepted=9, distribution={0: 3, 1: 7, 2: 1}),
        ],
        events,
    )

    trainer._collect_sync_rollout_and_sleep(0, 1)
    trainer._collect_sync_rollout_and_sleep(1, 1)

    assert trainer._last_rollout_spec_metrics["rollout/spec_total_draft_tokens"] == 6
    assert trainer._last_rollout_spec_metrics["rollout/spec_total_accepted_tokens"] == 4
    assert trainer._last_rollout_spec_metrics["rollout/spec_total_steps"] == 4


@pytest.mark.parametrize(
    "reset_before",
    [
        _stats(draft=3, accepted=4, distribution={0: 3, 1: 4}),
        _stats(draft=12, accepted=6, distribution={0: 1, 1: 6}),
    ],
)
def test_cross_window_counter_reset_is_rejected_before_measured_rollout(reset_before):
    events = []
    previous_after = _stats(
        draft=12,
        accepted=6,
        distribution={0: 3, 1: 6},
    )
    trainer = _trainer(
        [
            _stats(draft=0, accepted=0, distribution={0: 0, 1: 0}),
            previous_after,
            reset_before,
        ],
        events,
    )

    trainer._collect_sync_rollout_and_sleep(0, 1)
    with pytest.raises(RuntimeError, match=r"before rollout step 1.*regressed"):
        trainer._collect_sync_rollout_and_sleep(1, 1)

    assert "rollout:1" not in events
    assert events[-1] == "sleep"
    assert trainer._last_rollout_spec_snapshot == previous_after
    assert trainer._last_rollout_spec_metrics == {
        "rollout/spec_enabled": 0.0,
        "rollout/spec_valid": 0.0,
    }


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            _stats(draft=10, accepted=4, distribution={0: 2, 1: 4}),
            _stats(draft=9, accepted=5, distribution={0: 2, 1: 5}),
        ),
        (
            _stats(draft=10, accepted=4, distribution={0: 2, 1: 4}),
            _stats(draft=11, accepted=3, distribution={0: 3, 1: 3}),
        ),
        (
            _stats(draft=10, accepted=4, distribution={0: 2, 1: 4}),
            _stats(draft=11, accepted=5, distribution={0: 1, 1: 6}),
        ),
    ],
)
def test_counter_regression_raises_instead_of_emitting_negative_metrics(before, after):
    events = []
    trainer = _trainer([before, after], events)

    with pytest.raises(RuntimeError, match="regressed"):
        trainer._collect_sync_rollout_and_sleep(0, 1)

    assert events[-1] == "sleep"
    assert trainer._last_rollout_spec_metrics == {
        "rollout/spec_enabled": 0.0,
        "rollout/spec_valid": 0.0,
    }


def test_single_replica_restart_cannot_be_hidden_by_other_replica_growth():
    events = []
    trainer = _trainer(
        [
            {
                **_stats(draft=20, accepted=10, distribution={0: 5, 1: 10}),
                "replica_statistics": [
                    _stats(draft=10, accepted=5, distribution={0: 2, 1: 5}),
                    _stats(draft=10, accepted=5, distribution={0: 3, 1: 5}),
                ],
            },
            {
                **_stats(draft=25, accepted=13, distribution={0: 7, 1: 13}),
                "replica_statistics": [
                    _stats(draft=2, accepted=1, distribution={0: 1, 1: 1}),
                    _stats(draft=23, accepted=12, distribution={0: 6, 1: 12}),
                ],
            },
        ],
        events,
    )

    with pytest.raises(RuntimeError, match="replica 0.*regressed"):
        trainer._collect_sync_rollout_and_sleep(0, 1)


def test_policy_only_rollout_emits_only_disabled_diagnostic():
    events = []
    trainer = _trainer(
        [{"enabled": False}, {"enabled": False}],
        events,
        draft_enabled=False,
    )

    trainer._collect_sync_rollout_and_sleep(0, 1)

    assert trainer._last_rollout_spec_metrics == {"rollout/spec_enabled": 0.0}
    assert trainer._last_rollout_spec_snapshot == {"enabled": False}
    assert events == ["stats", "rollout:0", "stats", "sleep"]


def test_setup_and_resume_reset_retained_spec_tracking_state():
    trainer = object.__new__(RLTrainer)
    trainer._last_rollout_spec_metrics = {"rollout/spec_enabled": 1.0}
    trainer._last_rollout_spec_snapshot = _stats(
        draft=10,
        accepted=4,
        distribution={0: 2, 1: 4},
    )

    trainer._reset_rollout_spec_tracking()

    assert trainer._last_rollout_spec_metrics == {}
    assert trainer._last_rollout_spec_snapshot is None


def test_metric_rpc_overhead_is_excluded_from_generation_time(monkeypatch):
    clock = [0.0]
    events = []
    trainer = _trainer(
        [
            _stats(draft=0, accepted=0, distribution={}),
            _stats(draft=2, accepted=1, distribution={1: 1}),
        ],
        events,
    )
    original_stats = trainer._ray_rollout_mgr.get_mtp_statistics

    def timed_stats():
        clock[0] += 7.0
        return original_stats()

    def timed_rollout(step, _):
        clock[0] += 3.0
        events.append(f"rollout:{step}")
        return ("batch",)

    trainer._ray_rollout_mgr.get_mtp_statistics = timed_stats
    trainer._collect_rollout_batch = timed_rollout
    monkeypatch.setattr(rl_trainer_module.time, "time", lambda: clock[0])

    trainer._collect_sync_rollout_and_sleep(0, 1)

    assert clock[0] == 17.0
    assert trainer._last_sync_rollout_gen_time == 3.0
