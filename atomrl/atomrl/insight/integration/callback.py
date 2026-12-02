# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``InsightCallback``: records workers and step metrics, starts collectors.

Closing Insight isn't the callback's job: ``on_train_end`` isn't reached when
training raises, so ``main.py`` closes it in its ``finally`` block.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import ray

from atomrl.insight.api.events import KIND_STEP
from atomrl.insight.core.manager import InsightManager
from atomrl.insight.integration.runtime_services import controller_services
from atomrl.trainer.callbacks import Callback

logger = logging.getLogger(__name__)

PROCESS_INFO_TIMEOUT_S = 120.0
_SCALARS = (bool, int, float, str, type(None))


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
        self._record_processes(trainer)
        self._manager.start_collectors(controller_services(trainer))
        self._engine_collector = self._manager.collector("engine")

    def _record_processes(self, trainer: Any) -> None:
        attempt_dir = str(self._manager.attempt_dir)
        seen: set[int] = set()
        unshared: set[str] = set()
        for default_role, group in (
            ("actor", trainer._actor_wg),
            ("ref", trainer._ref_wg),
        ):
            if group is None or id(group) in seen:
                continue
            seen.add(id(group))
            # The group's own role, such as actor+ref, matches its launches.
            role = str(getattr(group, "role", default_role))
            try:
                infos = group.execute_all_sync("get_process_info", attempt_dir)
            except Exception as exc:  # noqa: BLE001 -- identity is best-effort
                logger.warning("Insight couldn't read %s process info: %s", role, exc)
                continue
            for rank, info in enumerate(infos):
                self._manager.add_source(
                    f"{role}-r{rank}", {"role": role, "rank": rank, **info}
                )
                if info.get("attempt_dir_visible") is False:
                    unshared.add(str(info.get("host")))
        manager = getattr(trainer, "_ray_rollout_mgr", None)
        servers = list(getattr(manager, "servers", None) or [])
        if servers:
            try:
                infos = ray.get(
                    [server.get_process_info.remote(attempt_dir) for server in servers],
                    timeout=PROCESS_INFO_TIMEOUT_S,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Insight couldn't read rollout process info: %s", exc)
                infos = []
            for replica, info in enumerate(infos):
                self._manager.add_source(
                    f"rollout-r{replica}", {"role": "rollout", "rank": replica, **info}
                )
                if info.get("attempt_dir_visible") is False:
                    unshared.add(str(info.get("host")))
        if unshared:
            logger.warning(
                "Insight: hosts %s can't see %s; their artifacts won't be gathered",
                sorted(unshared),
                attempt_dir,
            )
        self._manager.update_manifest(storage={"unshared_hosts": sorted(unshared)})

    def on_step_end(self, trainer: Any, step: int, metrics: dict[str, float]) -> None:
        """Add the engine's step metrics, then publish the step's metrics."""
        if self._engine_collector is not None:
            metrics.update(self._engine_collector.take_step_metrics())
        kept, skipped = scalar_metrics(metrics)
        observer = self._manager.observer
        observer.emit(KIND_STEP, step=step, metrics=kept, skipped_metrics=skipped)
        observer.mark_stage(None, step=step)
