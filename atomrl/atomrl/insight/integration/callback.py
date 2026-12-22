# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``InsightCallback``: records workers and step metrics, starts collectors.

It serves every trainer ``main.py`` runs; a trainer without Ray worker groups
or a rollout manager just has fewer sources. Closing Insight isn't the
callback's job: ``on_train_end`` isn't reached when training raises, so
``main.py`` closes it in its ``finally`` block.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping
from typing import Any

import ray

from atomrl.insight.api.events import KIND_STEP
from atomrl.insight.core.manager import InsightManager
from atomrl.insight.core.manifest import process_identity
from atomrl.insight.integration.runtime_services import controller_services
from atomrl.trainer.callbacks import Callback

logger = logging.getLogger(__name__)

PROCESS_INFO_TIMEOUT_S = 120.0
CLOCK_PROBE_TIMEOUT_S = 5.0
_SCALARS = (bool, int, float, str, type(None))


def same_machine(info: Mapping[str, Any], local: Mapping[str, Any]) -> bool:
    """Whether a worker shares this process's machine, and so its clock.

    Containers on one machine share the kernel's boot id, so it decides when
    both sides report one; otherwise the host names do.
    """
    if info.get("boot_id") and local.get("boot_id"):
        return info["boot_id"] == local["boot_id"]
    return info.get("host") == local.get("host")


def clock_probe(
    request: Callable[[], Any], timeout_s: float = CLOCK_PROBE_TIMEOUT_S
) -> Callable[[], int]:
    """A probe of a remote process's wall clock: ``request()`` returns a Ray ref."""

    def probe() -> int:
        return int(ray.get(request(), timeout=timeout_s))

    return probe


def scalar_metrics(metrics: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    """Keep the metrics an event can carry; return them and how many were skipped."""
    kept: dict[str, Any] = {}
    skipped = 0
    for key, value in metrics.items():
        if isinstance(value, _SCALARS):
            kept[str(key)] = value
        else:
            skipped += 1
    return kept, skipped


class InsightCallback(Callback):
    """Feeds the training loop's step boundaries into an open Insight attempt.

    Args:
        manager: The open attempt.
    """

    def __init__(self, manager: InsightManager) -> None:
        self._manager = manager
        self._engine_collector: Any = None

    def on_train_begin(self, trainer: Any) -> None:
        """Record every worker's identity and start the collectors."""
        try:
            self._record_processes(trainer)
        except Exception as exc:  # noqa: BLE001 -- Insight must never stop training
            logger.warning("Insight couldn't record the run's processes: %s", exc)
        self._manager.start_collectors(controller_services(trainer))
        self._engine_collector = self._manager.collector("engine")

    def _record_processes(self, trainer: Any) -> None:
        attempt_dir = str(self._manager.attempt_dir)
        token = self._manager.attempt_token
        local = process_identity()
        seen: set[int] = set()
        unshared: set[str] = set()
        not_loaded: list[str] = []
        # One clock probe per remote machine. A rollout server is preferred: it
        # answers concurrently, while a training worker runs one call at a time.
        worker_probes: dict[str, Callable[[], int]] = {}
        server_probes: dict[str, Callable[[], int]] = {}

        def note(source_id: str, info: Mapping[str, Any]) -> None:
            self._manager.add_source(source_id, info)
            if info.get("attempt_dir_visible") is False:
                unshared.add(str(info.get("host")))
            # A profiler injected at launch that the process never loaded.
            if info.get("hsa_tools_lib") and info.get("hsa_tools_lib_loaded") is False:
                not_loaded.append(source_id)

        for default_role, attr in (("actor", "_actor_wg"), ("ref", "_ref_wg")):
            group = getattr(trainer, attr, None)
            if group is None:
                continue
            # Views over one fused group share their actors; record them once.
            key = id(getattr(group, "actors", group))
            if key in seen:
                continue
            seen.add(key)
            # The group's own role, such as actor+ref, matches its launches.
            role = str(getattr(group, "role", default_role))
            try:
                infos = ray.get(
                    group.execute_all_async("get_process_info", attempt_dir, token),
                    timeout=PROCESS_INFO_TIMEOUT_S,
                )
            except Exception as exc:  # noqa: BLE001 -- identity is best-effort
                logger.warning("Insight couldn't read %s process info: %s", role, exc)
                continue
            call = getattr(group, "call_single_async", None)
            for rank, info in enumerate(infos):
                note(f"{role}-r{rank}", {"role": role, "rank": rank, **info})
                if (
                    callable(call)
                    and info.get("host")
                    and not same_machine(info, local)
                ):
                    worker_probes.setdefault(
                        str(info["host"]),
                        clock_probe(functools.partial(call, rank, "wall_time_ns")),
                    )
        manager = getattr(trainer, "_ray_rollout_mgr", None)
        servers = list(getattr(manager, "servers", None) or [])
        if servers:
            try:
                infos = ray.get(
                    [
                        server.get_process_info.remote(attempt_dir, token)
                        for server in servers
                    ],
                    timeout=PROCESS_INFO_TIMEOUT_S,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Insight couldn't read rollout process info: %s", exc)
                infos = []
            for replica, info in enumerate(infos):
                note(
                    f"rollout-r{replica}", {"role": "rollout", "rank": replica, **info}
                )
                method = getattr(servers[replica], "wall_time_ns", None)
                remote = getattr(method, "remote", None)
                if (
                    callable(remote)
                    and info.get("host")
                    and not same_machine(info, local)
                ):
                    server_probes.setdefault(str(info["host"]), clock_probe(remote))
        for host, probe in {**worker_probes, **server_probes}.items():
            self._manager.add_clock_probe(host, probe)
        if unshared:
            logger.warning(
                "Insight: hosts %s can't see %s; their artifacts won't be gathered",
                sorted(unshared),
                attempt_dir,
            )
        if not_loaded:
            logger.warning(
                "Insight: %s were launched with HSA_TOOLS_LIB but haven't loaded it, "
                "so no profiler is tracing them",
                not_loaded,
            )
        self._manager.update_manifest(
            storage={"unshared_hosts": sorted(unshared)},
            hsa_tools_not_loaded=not_loaded,
        )

    def on_step_end(self, trainer: Any, step: int, metrics: dict[str, float]) -> None:
        """Add the engine's step metrics, then publish the step's metrics.

        The metrics are added to the dict in place: it's how the callbacks
        after this one, W&B's logger among them, see them. ``main.py``
        installs this callback first so that they do.
        """
        if self._engine_collector is not None:
            metrics.update(self._engine_collector.take_step_metrics())
        kept, skipped = scalar_metrics(metrics)
        observer = self._manager.observer
        observer.emit(KIND_STEP, step=step, metrics=kept, skipped_metrics=skipped)
        observer.mark_stage(None, step=step)
