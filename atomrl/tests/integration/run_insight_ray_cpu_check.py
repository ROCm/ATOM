# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Check Insight's Ray integration on a local, CPU-only Ray cluster.

The unit tests stand in for Ray. This runs the real thing without a GPU:

- A launch hook's patch reaches a ``RayWorkerGroup`` actor's environment,
  including a ``${VAR}`` prepend that Ray expands from the inherited value.
- A worker proves it shares the attempt directory only by reading its token,
  and reports whether the ``HSA_TOOLS_LIB`` it was given is loaded.
- A graceful-exit budget lets an actor run its exit handlers, which is how
  rocm-trace-lite writes its last records, and ``stop()`` returns only once
  they've finished; ``ray.kill`` alone skips them. A process still exiting
  when its budget runs out is killed.
- ``EngineStatsPollMixin`` never waits, keeps one request per replica, and the
  engine collector counts a hung replica's timeout once.
- A clock probe through an actor calibrates to an offset near zero.

Usage:
    python atomrl/tests/integration/run_insight_ray_cpu_check.py
"""

from __future__ import annotations

import atexit
import functools
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import ray
from atomrl.controller.graceful_exit import process_identity, stop_actors
from atomrl.controller.ray_cluster import ResourcePool
from atomrl.controller.ray_worker_group import RayWorkerGroup
from atomrl.engine.inference.engine_stats_poll import EngineStatsPollMixin
from atomrl.insight.api.engine import BOUNDARIES, COUNTER_KEYS, GAUGE_KEYS
from atomrl.insight.api.launch import EMPTY_PATCH, LaunchPatch, WorkerSpec
from atomrl.insight.api.services import ENGINE_STATS_SOURCE, RuntimeServices
from atomrl.insight.core.clock import calibrate
from atomrl.insight.core.manifest import open_attempt
from atomrl.insight.integration.callback import clock_probe
from atomrl.insight.plugins.collectors.engine import EngineCollector
from atomrl.utils.process_info import process_info

logger = logging.getLogger(__name__)

ENV = "INSIGHT_CHECK_ENV"
PATH_LIST = "INSIGHT_CHECK_PATH"
EXIT_BUDGET_S = 10.0
EXIT_WORK_S = 2.0  # an exit handler's work, like RTL closing its trace
SHORT_BUDGET_S = 1.0
HANG_S = 60.0


def _exit_handler(marker: Path, work_s: float) -> None:
    """Register an exit handler that takes ``work_s`` and then leaves ``marker``."""

    def finish() -> None:
        time.sleep(work_s)
        marker.write_text("exit handlers ran")

    atexit.register(finish)


class CheckWorker:
    """A worker that reports its environment and leaves a mark when it exits."""

    def __init__(self, rank: int, world_size: int, marker_dir: str) -> None:
        self.rank = rank
        _exit_handler(Path(marker_dir) / f"exited-r{rank}", EXIT_WORK_S)

    def env(self) -> dict[str, str | None]:
        return {name: os.environ.get(name) for name in (ENV, PATH_LIST)}

    def process_info(self, attempt_dir: str, token: str) -> dict[str, Any]:
        return process_info(attempt_dir, token)

    def wall_time_ns(self) -> int:
        return time.time_ns()


class CheckHook:
    """Rank 0 gets the traced worker's patch, rank 1 none, rank 2 a tools
    library it never loads."""

    def __init__(self, loaded_library: str) -> None:
        self.loaded_library = loaded_library

    def prepare_worker(self, spec: WorkerSpec) -> LaunchPatch:
        if spec.rank == 1:
            return EMPTY_PATCH
        if spec.rank == 2:
            return LaunchPatch(env={"HSA_TOOLS_LIB": "/nonexistent/librtl.so"})
        return LaunchPatch(
            launch_id="a0l0",
            env={
                ENV: f"{spec.role}-r{spec.rank}",
                "HSA_TOOLS_LIB": self.loaded_library,
            },
            env_prepend={PATH_LIST: "/front"},
            graceful_exit_s=EXIT_BUDGET_S,
        )


def _libc() -> str:
    """The C library this machine's Python processes all have mapped."""
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1]
        if path.startswith("/") and ("/libc.so" in path or "/libc-" in path):
            return path
    raise RuntimeError("no libc in /proc/self/maps")


@ray.remote(num_cpus=0, max_concurrency=4)
class StatsServer:
    """A replica whose statistics take ``delay_s`` to read."""

    def __init__(self, replica: int, delay_s: float) -> None:
        self.replica = replica
        self.delay_s = delay_s
        self.requests = 0

    def engine_stats(self) -> dict[str, Any]:
        self.requests += 1
        time.sleep(self.delay_s)
        return {
            "replica": self.replica,
            "instance": "check",
            "read_wall_ns": time.time_ns(),
            "resolution_s": 1.0,
            "boundary": None,
            **{key: None for key in COUNTER_KEYS + GAUGE_KEYS},
            BOUNDARIES: [],
        }

    def request_count(self) -> int:
        return self.requests


class Replicas(EngineStatsPollMixin):
    def __init__(self, servers: list[Any]) -> None:
        self.servers = servers


class NullObserver:
    enabled = True

    def emit(self, *args: Any, **kwargs: Any) -> None:
        pass


def _wait_for(predicate, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def check_launch_hook_and_graceful_exit(marker_dir: str) -> dict[str, bool]:
    attempt = open_attempt(marker_dir, "insight-check")
    pool = ResourcePool(name="insight_check", num_gpus=0, process_on_nodes=[3])
    group = RayWorkerGroup(
        CheckWorker,
        pool,
        3,
        worker_kwargs={"marker_dir": marker_dir},
        role="actor",
        launch_hook=CheckHook(_libc()),
    )
    group.start()
    patched, plain, _ = ray.get([actor.env.remote() for actor in group.actors])
    logger.info("rank 0 environment: %s", patched)
    logger.info("rank 1 environment: %s", plain)
    attempt_dir = str(attempt.attempt_dir)
    infos = ray.get(
        [
            actor.process_info.remote(attempt_dir, attempt.token)
            for actor in group.actors
        ]
    )
    wrong_token = ray.get(group.actors[0].process_info.remote(attempt_dir, "0" * 32))
    for rank, info in enumerate(infos):
        logger.info(
            "rank %d: attempt_dir_visible=%s hsa_tools_lib_loaded=%s",
            rank,
            info["attempt_dir_visible"],
            info["hsa_tools_lib_loaded"],
        )
    probe = clock_probe(functools.partial(group.call_single_async, 0, "wall_time_ns"))
    estimate = calibrate(probe)
    logger.info(
        "clock probe through an actor: offset %.3f ms, uncertainty %.3f ms",
        estimate.offset_ns / 1e6,
        estimate.uncertainty_ns / 1e6,
    )
    group.stop()
    marker = Path(marker_dir)
    finished_by_stop = (marker / "exited-r0").exists()
    graceful = _wait_for((marker / "exited-r0").exists, EXIT_BUDGET_S)
    time.sleep(EXIT_WORK_S + 1.0)
    killed_clean = not any((marker / f"exited-r{r}").exists() for r in (1, 2))
    logger.info(
        "exit handlers: rank 0 (10 s budget) ran=%s, finished when stop() returned=%s, "
        "ranks 1-2 (ray.kill) ran=%s",
        graceful,
        finished_by_stop,
        not killed_clean,
    )
    return {
        "patch reaches the patched actor": patched[ENV] == "actor-r0",
        "${VAR} prepend keeps the inherited value": patched[PATH_LIST]
        == "/front:/base",
        "an unpatched actor is unchanged": plain == {ENV: None, PATH_LIST: "/base"},
        "a worker reads the attempt's token": infos[0]["attempt_dir_visible"] is True,
        "a wrong token isn't shared storage": wrong_token["attempt_dir_visible"]
        is False,
        "a loaded HSA_TOOLS_LIB is seen as loaded": infos[0]["hsa_tools_lib_loaded"]
        is True,
        "an HSA_TOOLS_LIB never loaded is reported": infos[2]["hsa_tools_lib_loaded"]
        is False,
        "clock offset on one machine is near zero": abs(estimate.offset_ns) < 50e6,
        "graceful exit runs exit handlers": graceful,
        "stop() returns after the exit handlers finish": finished_by_stop,
        "ray.kill skips exit handlers": killed_clean,
    }


@ray.remote(num_cpus=0)
class SlowExit:
    """An actor whose exit handler takes longer than its budget."""

    def __init__(self, marker: str, work_s: float) -> None:
        _exit_handler(Path(marker), work_s)

    def pid(self) -> int:
        return os.getpid()


def check_a_process_still_exiting_at_its_deadline(marker_dir: str) -> dict[str, bool]:
    marker = Path(marker_dir) / "slow-exit"
    slow_exit_s = EXIT_WORK_S * 3
    actor = SlowExit.remote(str(marker), slow_exit_s)
    pid = ray.get(actor.pid.remote())
    started = time.monotonic()
    stop_actors([actor], [SHORT_BUDGET_S])
    took = time.monotonic() - started
    gone = process_identity(pid) is None
    time.sleep(slow_exit_s)
    logger.info(
        "a %.0f s exit under a %.0f s budget: stop took %.1f s, process gone=%s, "
        "exit handler finished=%s",
        slow_exit_s,
        SHORT_BUDGET_S,
        took,
        gone,
        marker.exists(),
    )
    return {
        "a process still exiting at its deadline is killed": took < slow_exit_s
        and gone
        and not marker.exists(),
    }


def check_polling() -> dict[str, bool]:
    servers = [StatsServer.remote(0, 0.0), StatsServer.remote(1, HANG_S)]
    replicas = Replicas(servers)
    collector = EngineCollector({"interval_s": 3600.0, "timeout_s": 1.0})
    collector.start(
        None,
        RuntimeServices(observer=NullObserver(), named={ENGINE_STATS_SOURCE: replicas}),
    )
    longest_poll_s = 0.0
    for _ in range(15):
        started = time.perf_counter()
        collector.poll_once()
        longest_poll_s = max(longest_poll_s, time.perf_counter() - started)
        time.sleep(0.2)
    snapshots_before_stop = collector.health()["snapshots"]
    collector.stop()  # includes the final drain
    requests = ray.get([server.request_count.remote() for server in servers])
    time.sleep(1.0)
    requests_later = ray.get([server.request_count.remote() for server in servers])
    health = collector.health()
    logger.info(
        "polling: longest poll %.1f ms, requests per replica %s, health %s",
        longest_poll_s * 1e3,
        requests,
        health,
    )
    for server in servers:
        ray.kill(server)
    drain = health["final_drain"] or {}
    return {
        "poll never waits on a replica": longest_poll_s < 0.25,
        "a healthy replica is polled repeatedly": requests[0] >= 10,
        "a hung replica gets no second request": requests[1] == 1,
        "the hung replica's timeout counts once": health["timeouts"] == 1
        and health["timed_out_now"] == 1,
        "stopping drains the healthy replica's last snapshots": drain.get(
            "snapshots", 0
        )
        >= 1
        and health["snapshots"] > snapshots_before_stop,
        "the drain reports the hung replica unanswered": drain.get(
            "replicas_unanswered"
        )
        == 1,
        "nothing is sent after the drain": requests_later == requests,
    }


def check_drain_after_a_late_request() -> dict[str, bool]:
    server = StatsServer.remote(0, 0.5)
    replicas = Replicas([server])
    replicas.poll()  # still running when the drain starts
    snapshots = replicas.drain(5.0)
    requests = ray.get(server.request_count.remote())
    logger.info(
        "drain after a late request: %d snapshots, %d requests",
        len(snapshots),
        requests,
    )
    ray.kill(server)
    return {
        "a request from before the drain is followed by a fresh one": requests == 2
        and len(snapshots) == 2
        and not replicas.outstanding(),
    }


def main() -> int:
    """Run the checks on a fresh local Ray cluster and log each result."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.environ[PATH_LIST] = "/base"  # inherited by the cluster's workers
    ray.init(num_cpus=4, include_dashboard=False, log_to_driver=False)
    try:
        with tempfile.TemporaryDirectory() as marker_dir:
            results = check_launch_hook_and_graceful_exit(marker_dir)
            results.update(check_a_process_still_exiting_at_its_deadline(marker_dir))
        results.update(check_polling())
        results.update(check_drain_after_a_late_request())
    finally:
        ray.shutdown()
    for name, passed in results.items():
        logger.info("%s  %s", "PASS" if passed else "FAIL", name)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
