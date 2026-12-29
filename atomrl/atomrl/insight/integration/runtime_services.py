# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The controller's process-local services for Insight's collectors."""

from __future__ import annotations

from typing import Any

from atomrl.insight.api.services import ENGINE_STATS_SOURCE


def controller_services(trainer: Any) -> dict[str, Any]:
    """Name the controller's services that collectors may use.

    The Ray rollout's replica manager is the engine-statistics source when it
    implements ``poll`` and ``outstanding``.
    """
    services: dict[str, Any] = {}
    manager = getattr(trainer, "_ray_rollout_mgr", None)
    if callable(getattr(manager, "poll", None)) and callable(
        getattr(manager, "outstanding", None)
    ):
        services[ENGINE_STATS_SOURCE] = manager
    return services
