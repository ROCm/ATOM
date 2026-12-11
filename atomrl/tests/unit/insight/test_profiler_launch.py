# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The RTL plugin's safety policy, launch patches, graceful exit and annotations."""

from __future__ import annotations

import hashlib
import logging
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import ray
from atomrl.controller import graceful_exit
from atomrl.controller import ray_worker_group as rwg
from atomrl.core.config import InsightConfig
from atomrl.engine.inference import atom_ray_server, vllm_ray_server
from atomrl.insight.api.context import RunContext
from atomrl.insight.api.launch import LaunchPatch, WorkerSpec
from atomrl.insight.api.markers import ANNOTATIONS_ENV
from atomrl.insight.core.artifact_store import not_gathered, scan
from atomrl.insight.core.config import InsightSettings
from atomrl.insight.core.health import HEALTH_FILE
from atomrl.insight.core.manager import InsightManager
from atomrl.insight.core.manifest import MANIFEST_FILE, read_json
from atomrl.insight.plugins.annotations import roctx
from atomrl.insight.plugins.profilers import rtl
from atomrl.workers.actor_worker import AtomActorWorker
from atomrl.workers.ref_worker import RefPolicyWorker


@pytest.fixture
def rtl_env(monkeypatch, tmp_path):
    """RTL "installed" as a stub library, ROCm 7.2, and a probe that writes a trace."""
    library = tmp_path / "lib" / "librtl.so"
    library.parent.mkdir()
    library.write_bytes(b"")
    monkeypatch.setattr(rtl, "locate_rtl", lambda: library)
    monkeypatch.setattr(rtl, "rocm_version", lambda: "7.2.3")
    outcome = {"returncode": 0, "kernels": 1, "write": True}

    def fake_run(cmd, env, **kwargs):
        assert env["HSA_TOOLS_LIB"] == str(library)
        assert env["LD_PRELOAD"].startswith(str(library))
        if outcome["write"]:
            database = Path(env["RTL_OUTPUT"].replace("%p", "4242"))
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE rocpd_op (id INTEGER)")
                connection.executemany(
                    "INSERT INTO rocpd_op VALUES (?)",
                    [(i,) for i in range(outcome["kernels"])],
                )
        return subprocess.CompletedProcess(cmd, outcome["returncode"], "", "boom")

    monkeypatch.setattr(rtl.subprocess, "run", fake_run)
    return SimpleNamespace(library=library, outcome=outcome, tmp=tmp_path)


def _context(tmp_path, steps=10) -> RunContext:
    attempt = tmp_path / "attempt"
    attempt.mkdir(exist_ok=True)
    return RunContext("run", 0, str(attempt), options={"num_training_steps": steps})


def _profiler(**options) -> rtl.RtlProfiler:
    return rtl.RtlProfiler({"force": True, "max_trace_gb": 0.0, **options})


def test_rtl_must_be_installed(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(rtl, "locate_rtl", lambda: None)
    result = _profiler().preflight(_context(tmp_path))
    assert not result.ok and "isn't installed" in result.reason


def test_full_mode_needs_rocm_7_13_even_when_forced(rtl_env) -> None:
    result = _profiler(mode="full").preflight(_context(rtl_env.tmp))
    assert not result.ok and "7.13" in result.reason


def test_unvalidated_long_and_low_disk_runs_need_force(rtl_env, monkeypatch) -> None:
    strict = {"force": False, "max_trace_gb": 0.0}
    result = rtl.RtlProfiler({**strict, "max_steps": 5}).preflight(
        _context(rtl_env.tmp, steps=6)
    )
    assert not result.ok and "max_steps" in result.reason
    result = rtl.RtlProfiler(strict).preflight(_context(rtl_env.tmp))
    assert not result.ok and "no validated environment" in result.reason
    monkeypatch.setattr(
        rtl,
        "VALIDATED_ENVIRONMENTS",
        (rtl.ValidatedEnvironment("training", "lite", (7, 0), (7, 9)),),
    )
    assert rtl.RtlProfiler(strict).preflight(_context(rtl_env.tmp)).ok
    monkeypatch.setattr(
        rtl.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e9)
    )
    result = rtl.RtlProfiler({**strict, "max_trace_gb": 100.0}).preflight(
        _context(rtl_env.tmp)
    )
    assert not result.ok and "GB free" in result.reason


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"returncode": 3}, "no GPU"),
        ({"returncode": 1}, "exited with 1"),
        ({"write": False}, "wasn't written"),
        ({"kernels": 0}, "no kernel"),
    ],
)
def test_preflight_failures(rtl_env, change, reason) -> None:
    rtl_env.outcome.update(change)
    result = _profiler().preflight(_context(rtl_env.tmp))
    assert not result.ok and reason in result.reason


def test_a_passing_preflight_and_the_worker_patch(rtl_env) -> None:
    profiler = _profiler(roles=["actor"], ranks=[0], mode="standard")
    context = _context(rtl_env.tmp)
    result = profiler.preflight(context)
    assert result.ok and result.details["forced"] == "True"
    patch = profiler.prepare_worker(
        WorkerSpec(role="actor+ref", rank=0, launch_id="a0l3")
    )
    assert patch.env["HSA_TOOLS_LIB"] == str(rtl_env.library)
    assert patch.env["RTL_OUTPUT"].endswith("profilers/rtl/actor+ref-r0-a0l3-%p.db")
    assert patch.env["RTL_MODE"] == "standard"
    assert patch.env[ANNOTATIONS_ENV] == "atomrl.insight.plugins.annotations.roctx"
    assert patch.env_prepend == {"LD_PRELOAD": str(rtl_env.library)}
    assert patch.graceful_exit_s == rtl.GRACEFUL_EXIT_S
    assert profiler.prepare_worker(WorkerSpec(role="actor", rank=1)) is None
    assert profiler.prepare_worker(WorkerSpec(role="ref", rank=0)) is None
    assert profiler.capabilities().supports_collective_trace is True


def test_rollout_servers_need_force(rtl_env) -> None:
    rollout = WorkerSpec(role="rollout", rank=0, spawns_children=True, launch_id="a0l0")
    profiler = rtl.RtlProfiler(
        {"force": False, "roles": ["rollout"], "max_trace_gb": 0.0}
    )
    profiler._library, profiler._context = rtl_env.library, _context(rtl_env.tmp)
    assert profiler.prepare_worker(rollout) is None
    forced = _profiler(roles=["rollout"])
    assert forced.preflight(_context(rtl_env.tmp)).ok
    assert forced.prepare_worker(rollout) is not None


def test_a_validated_rollout_entry_lifts_the_rollout_skip(rtl_env, monkeypatch) -> None:
    monkeypatch.setattr(
        rtl,
        "VALIDATED_ENVIRONMENTS",
        (rtl.ValidatedEnvironment("rollout", "lite", (7, 2)),),
    )
    profiler = rtl.RtlProfiler(
        {"force": False, "roles": ["rollout"], "max_trace_gb": 0.0}
    )
    assert profiler.preflight(_context(rtl_env.tmp)).ok
    rollout = WorkerSpec(role="rollout", rank=0, spawns_children=True, launch_id="a0l0")
    assert profiler.prepare_worker(rollout) is not None


def test_count_kernels_reads_paths_with_uri_characters(tmp_path) -> None:
    folder = tmp_path / "run?a#b %20"
    folder.mkdir()
    database = folder / "actor-r0-a0l0-1.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("CREATE TABLE rocpd_op (id INTEGER)")
        connection.executemany("INSERT INTO rocpd_op VALUES (?)", [(1,), (2,)])
        connection.commit()
    assert rtl.count_kernels([database, database]) == 4


def test_config_defaults_match_the_plugin() -> None:
    options = dict(InsightConfig().profilers["rtl"])
    assert options.pop("enabled") is False
    assert options == rtl.DEFAULTS


def test_capabilities_per_mode() -> None:
    lite, full = rtl.capabilities_for("lite"), rtl.capabilities_for("full")
    assert lite.requires_preload and lite.records_annotations
    assert not lite.supports_collective_trace and not lite.supports_graph_trace
    assert full.supports_graph_trace and not full.supports_hardware_counters
    with pytest.raises(ValueError):
        rtl.RtlProfiler({"mode": "turbo"})


def test_artifacts_and_trace_budget(rtl_env) -> None:
    profiler = _profiler()
    context = _context(rtl_env.tmp)
    assert profiler.preflight(context).ok
    trace_dir = Path(context.attempt_dir) / rtl.ARTIFACT_DIR
    (trace_dir / "actor-r0-a0l0-123.db").write_bytes(b"x" * 10)
    (trace_dir / "actor-r0-a0l0-123.db-wal").write_bytes(b"y")
    (trace_dir / "actor-r0-a0l0-123.db-journal").write_bytes(b"")
    database, log = profiler.artifacts()
    assert (database.role, database.rank, database.launch_id, database.pid) == (
        "actor",
        0,
        "a0l0",
        123,
    )
    assert database.metadata["mode"] == "lite"
    assert database.metadata["finalized"] is False
    assert log.path == f"{database.path}-wal" and log.launch_id == "a0l0"
    assert log.metadata["sidecar_of"] == database.path
    assert profiler.health() == {"trace_bytes": 11, "over_budget": True}


# A trace writer that exits cleanly, or dies before SQLite merges its log.
TRACE_WRITER = """
import os, sqlite3, sys
path, rows, ending = sys.argv[1], int(sys.argv[2]), sys.argv[3]
connection = sqlite3.connect(path)
connection.execute("PRAGMA journal_mode=WAL")
connection.execute("PRAGMA wal_autocheckpoint=0")
connection.execute("CREATE TABLE rocpd_op (id INTEGER)")
connection.executemany("INSERT INTO rocpd_op VALUES (?)", [(i,) for i in range(rows)])
connection.commit()
if ending == "killed":
    os._exit(0)
connection.close()
"""


def test_only_the_listed_files_rebuild_every_ranks_trace(rtl_env) -> None:
    settings = InsightSettings.from_mapping(
        {
            "output_dir": str(rtl_env.tmp / "out"),
            "sinks": {},
            "profilers": {
                "rtl": {
                    "enabled": True,
                    "force": True,
                    "max_trace_gb": 0.0,
                    "ranks": [0, 1],
                }
            },
        }
    )
    manager = InsightManager(settings, context_options={"num_training_steps": 10})
    manager.open()
    rows = {0: 3, 1: 2}
    for rank, ending in ((0, "killed"), (1, "closed")):
        patch = manager.launch_hook.prepare_worker(WorkerSpec(role="actor", rank=rank))
        database = patch.env["RTL_OUTPUT"].replace("%p", str(4000 + rank))
        subprocess.check_call(
            [sys.executable, "-c", TRACE_WRITER, database, str(rows[rank]), ending]
        )
    manager.close("complete")
    listed = [
        artifact
        for artifact in read_json(manager.attempt_dir / MANIFEST_FILE)["artifacts"]
        if artifact["gathered"]
    ]
    copy = rtl_env.tmp / "copy"
    for artifact in listed:
        target = copy / artifact["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(manager.attempt_dir / artifact["path"], target)
        assert target.stat().st_size == artifact["size_bytes"]
        assert hashlib.sha256(target.read_bytes()).hexdigest() == artifact["sha256"]
    databases = {a["rank"]: a for a in listed if "sidecar_of" not in a["metadata"]}
    for rank, artifact in sorted(databases.items()):
        with closing(sqlite3.connect(copy / artifact["path"])) as connection:
            count = connection.execute("SELECT COUNT(*) FROM rocpd_op").fetchone()[0]
        assert count == rows[rank]
    assert {rank: a["metadata"]["finalized"] for rank, a in databases.items()} == {
        0: False,
        1: True,
    }
    # Rank 0's database alone, without the log beside it, has lost its data.
    alone = rtl_env.tmp / "alone.db"
    shutil.copyfile(manager.attempt_dir / databases[0]["path"], alone)
    with (
        closing(sqlite3.connect(alone)) as connection,
        pytest.raises(sqlite3.OperationalError, match="no such table"),
    ):
        connection.execute("SELECT COUNT(*) FROM rocpd_op")


def test_artifacts_left_on_hosts_without_the_directory(tmp_path) -> None:
    manifest = {
        "launches": {
            "a0l0": {"role": "actor", "rank": 0, "plugins": ["rtl"]},
            "a0l1": {"role": "actor", "rank": 1, "plugins": ["rtl"]},
            "a0l2": {"role": "ref", "rank": 0, "plugins": []},
        },
        "sources": {
            "actor-r0": {"host": "a", "attempt_dir_visible": True},
            "actor-r1": {"host": "b", "attempt_dir_visible": False},
        },
    }
    [missing] = not_gathered(manifest, "rtl", "profilers/rtl")
    assert missing.host == "b" and not missing.gathered and missing.launch_id == "a0l1"
    assert scan(tmp_path, "profilers/rtl", "rtl", ".db") == []


def test_the_manager_routes_the_rtl_patch(rtl_env) -> None:
    settings = InsightSettings.from_mapping(
        {
            "output_dir": str(rtl_env.tmp / "out"),
            "sinks": {},
            "profilers": {"rtl": {"enabled": True, "force": True, "max_trace_gb": 0.0}},
        }
    )
    manager = InsightManager(settings, context_options={"num_training_steps": 10})
    manager.open()
    patch = manager.launch_hook.prepare_worker(WorkerSpec(role="actor", rank=0))
    assert patch.launch_id == "a0l0" and "-a0l0-%p.db" in patch.env["RTL_OUTPUT"]
    conflict = manager.launch_hook.prepare_worker(
        WorkerSpec(role="actor", rank=0, env={"HSA_TOOLS_LIB": "/other/tool.so"})
    )
    assert conflict.empty
    manager.add_source(
        "actor-r0",
        {"role": "actor", "rank": 0, "host": "far", "attempt_dir_visible": False},
    )
    manager.close("complete")
    manifest = read_json(manager.attempt_dir / MANIFEST_FILE)
    assert manifest["launches"]["a0l1"]["conflicts"] == [
        {"plugin": "rtl", "variables": "HSA_TOOLS_LIB"}
    ]
    [left] = manifest["artifacts"]
    assert (left["launch_id"], left["host"], left["gathered"]) == ("a0l0", "far", False)
    health = read_json(manager.attempt_dir / HEALTH_FILE)
    assert health["profilers"]["rtl"] == {"trace_bytes": 0, "over_budget": False}


class FakeFunction:
    def __init__(self, calls, name) -> None:
        self.calls, self.name = calls, name

    def __call__(self, *args):
        self.calls.append((self.name, args))
        return 0


def test_roctx_backend_calls_the_library() -> None:
    calls: list = []
    library = SimpleNamespace(
        roctxRangePushA=FakeFunction(calls, "push"),
        roctxRangePop=FakeFunction(calls, "pop"),
    )
    backend = roctx.RoctxBackend(library)
    backend.push("rl.stage.update_actor")
    backend.pop()
    assert calls == [("push", (b"rl.stage.update_actor",)), ("pop", ())]
    with pytest.raises(OSError):
        roctx.load_library(("/no/such/libroctx.so",))


class Actor:
    """Exits ``exits_after`` seconds after it's asked to; ``None`` never does."""

    def __init__(self, clock, name, exits_after=None, fail=False) -> None:
        self.clock, self.name, self.exits_after, self.fail = (
            clock,
            name,
            exits_after,
            fail,
        )
        self.__ray_terminate__ = SimpleNamespace(remote=self._terminate)

    def __repr__(self) -> str:
        return self.name

    def _terminate(self):
        if self.fail:
            raise RuntimeError("gone")
        self.clock.log.append(("terminate", self.name, self.clock.now))
        return self


class Clock:
    """Fake time for stop_actors: ray.wait advances it to the next exit."""

    def __init__(self) -> None:
        self.now = 0.0
        self.log: list = []

    def monotonic(self) -> float:
        return self.now

    def wait(self, refs, num_returns, timeout):
        assert num_returns == 1
        exits = [r for r in refs if r.exits_after is not None]
        first = min(exits, key=lambda r: r.exits_after, default=None)
        if first is not None and first.exits_after <= self.now + timeout:
            self.now = first.exits_after
            return [first], [r for r in refs if r is not first]
        self.now += timeout
        return [], list(refs)

    def kill(self, actor) -> None:
        self.log.append(("kill", actor.name, self.now))


def test_stop_actors_honors_each_actors_own_budget(monkeypatch) -> None:
    clock = Clock()
    monkeypatch.setattr(graceful_exit.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(graceful_exit.ray, "wait", clock.wait)
    monkeypatch.setattr(graceful_exit.ray, "kill", clock.kill)
    short = Actor(clock, "short")  # never exits; its own 1 s budget applies
    long = Actor(clock, "long", exits_after=5.0)  # exits within its 60 s
    plain = Actor(clock, "plain")
    broken = Actor(clock, "broken", fail=True)
    graceful_exit.stop_actors([short, long, plain, broken], [1.0, 60.0, 0.0, 5.0])
    assert clock.log == [
        ("terminate", "short", 0.0),
        ("terminate", "long", 0.0),
        ("kill", "short", 1.0),
        ("kill", "short", 5.0),
        ("kill", "long", 5.0),
        ("kill", "plain", 5.0),
        ("kill", "broken", 5.0),
    ]
    clock.log.clear()
    graceful_exit.stop_actors([short, plain])
    assert clock.log == [("kill", "short", 5.0), ("kill", "plain", 5.0)]


class Watcher:
    """A watch on an actor's process that ends at ``exits_after`` with ``outcome``."""

    def __init__(self, exits_after: float, outcome: str) -> None:
        self.exits_after, self.outcome = exits_after, outcome


def test_stop_actors_waits_for_the_process_not_rays_reply(monkeypatch, caplog) -> None:
    clock = Clock()
    monkeypatch.setattr(graceful_exit.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(graceful_exit.ray, "wait", clock.wait)
    monkeypatch.setattr(graceful_exit.ray, "kill", clock.kill)
    monkeypatch.setattr(graceful_exit.ray, "get", lambda ref: ref.outcome)
    # Ray replies to every exit request at once; the processes end later.
    traced = Actor(clock, "traced", exits_after=0.05)
    stuck = Actor(clock, "stuck", exits_after=0.05)
    unlocated = Actor(clock, "unlocated", exits_after=0.05)
    ends = {
        "traced": (3.0, graceful_exit.EXITED),
        "stuck": (2.0, graceful_exit.KILLED),  # still exiting at its 2 s budget
    }
    monkeypatch.setattr(
        graceful_exit,
        "_locate",
        lambda actors: {
            i: (a.name, 0, "t") for i, a in enumerate(actors) if a.name in ends
        },
    )
    monkeypatch.setattr(
        graceful_exit, "_watch", lambda place, timeout_s: Watcher(*ends[place[0]])
    )
    with caplog.at_level(logging.WARNING, logger=graceful_exit.__name__):
        graceful_exit.stop_actors([traced, stuck, unlocated], [30.0, 2.0, 30.0])
    assert clock.log == [
        ("terminate", "traced", 0.0),
        ("terminate", "stuck", 0.0),
        ("terminate", "unlocated", 0.0),
        ("kill", "traced", 3.0),
        ("kill", "stuck", 3.0),
        ("kill", "unlocated", 3.0),
    ]
    assert "stuck was still exiting" in caplog.text and "traced" not in caplog.text


def test_a_process_is_waited_for_and_killed_at_its_deadline() -> None:
    quick = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])
    slow = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        identity = graceful_exit.process_identity(quick.pid)
        assert identity is not None
        started = time.monotonic()
        outcome = graceful_exit.wait_until_gone(quick.pid, identity, 10.0)
        assert outcome == graceful_exit.EXITED and time.monotonic() - started < 5.0
        # A different start time means the PID now belongs to another process.
        assert graceful_exit.wait_until_gone(slow.pid, "0", 0.0) == graceful_exit.EXITED
        assert slow.poll() is None
        identity = graceful_exit.process_identity(slow.pid)
        outcome = graceful_exit.wait_until_gone(slow.pid, identity, 0.2)
        assert outcome == graceful_exit.KILLED and slow.wait(timeout=5) == -9
    finally:
        for process in (quick, slow):
            if process.poll() is None:
                process.kill()
            process.wait()


class Hook:
    def prepare_worker(self, spec):
        return LaunchPatch(
            env={"RTL_MODE": f"{spec.role}-{spec.rank}"}, graceful_exit_s=30.0
        )


def test_worker_groups_apply_the_hook_and_exit_gracefully(monkeypatch) -> None:
    pool = SimpleNamespace(world_size=2, detached=False, name="actor_pool")
    group = rwg.RayWorkerGroup(object, pool, 2, role="actor", launch_hook=Hook())
    assert group._launch_options(1, {}) == {
        "runtime_env": {"env_vars": {"RTL_MODE": "actor-1"}}
    }
    plain = rwg.RayWorkerGroup(object, pool, 2)
    assert plain.role == "object" and plain._launch_options(0, {"num_cpus": 1}) == {
        "num_cpus": 1
    }
    seen = {}
    monkeypatch.setattr(
        rwg,
        "stop_actors",
        lambda actors, budgets: seen.update(actors=list(actors), budgets=list(budgets)),
    )
    group._actors = ["w1"]
    group.stop()
    assert seen == {"actors": ["w1"], "budgets": [30.0]}
    assert group._actors == [] and group._graceful_exit_s == []


class RecordingHook(Hook):
    def __init__(self) -> None:
        self.specs: list = []

    def prepare_worker(self, spec):
        self.specs.append(spec)
        return super().prepare_worker(spec)


def test_the_patch_merges_into_runtime_env_the_options_already_have() -> None:
    pool = SimpleNamespace(world_size=1, detached=False, name="actor_pool")
    hook = RecordingHook()
    group = rwg.RayWorkerGroup(object, pool, 1, role="actor", launch_hook=hook)
    options = {
        "num_cpus": 1,
        "runtime_env": {"env_vars": {"KEEP": "1"}, "working_dir": "/w"},
    }
    merged = group._launch_options(0, options)
    assert merged == {
        "num_cpus": 1,
        "runtime_env": {
            "env_vars": {"KEEP": "1", "RTL_MODE": "actor-0"},
            "working_dir": "/w",
        },
    }
    assert hook.specs[0].env == {"KEEP": "1"}
    assert options["runtime_env"]["env_vars"] == {"KEEP": "1"}  # not modified


def test_spawned_views_keep_the_role_hook_and_exit_budgets(monkeypatch) -> None:
    pool = SimpleNamespace(world_size=2, detached=False, name="actor_pool")
    fused = rwg.RayWorkerGroup(object, pool, 2, role="actor+ref", launch_hook=Hook())
    fused._actors.extend(["w0", "w1"])
    fused._graceful_exit_s.extend([30.0, 30.0])
    views = fused.spawn(["actor", "ref"])
    for view in views.values():
        assert view.role == "actor+ref" and view.launch_hook is fused.launch_hook
        assert view.actors is fused.actors
    stopped: list = []
    monkeypatch.setattr(
        rwg,
        "stop_actors",
        lambda actors, budgets: stopped.append((list(actors), list(budgets))),
    )
    views["actor"].stop()
    views["ref"].stop()
    assert stopped == [(["w0", "w1"], [30.0, 30.0]), ([], [])]
    assert fused.actors == []


def test_replica_managers_stop_their_servers_gracefully(monkeypatch) -> None:
    monkeypatch.setattr(ray, "get", lambda refs: None)
    for module, cls in (
        (atom_ray_server, atom_ray_server.ATOMReplicaManager),
        (vllm_ray_server, vllm_ray_server.VLLMReplicaManager),
    ):
        seen: dict = {}
        monkeypatch.setattr(
            module,
            "stop_actors",
            lambda actors, budgets, seen=seen: seen.update(budgets=list(budgets)),
        )
        manager = object.__new__(cls)
        manager.servers = [
            SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: None))
        ]
        manager._graceful_exit_s = [30.0]
        manager.rdma_group_name = None
        manager._rdma_capabilities = None
        manager.shutdown()
        assert seen == {"budgets": [30.0]} and manager.servers == []


def test_worker_entry_points_carry_stage_markers() -> None:
    for method in (
        AtomActorWorker.compute_log_probs,
        AtomActorWorker.compute_ref_log_probs,
        AtomActorWorker.update_policy,
        AtomActorWorker.send_weights_rdma,
        AtomActorWorker.update_weights_ipc_send,
        AtomActorWorker.export_state_dict_safetensors,
        RefPolicyWorker.compute_log_probs,
    ):
        assert hasattr(method, "__wrapped__"), method.__name__
