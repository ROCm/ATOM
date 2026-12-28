# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Plugin states and calls bounded by a deadline.

Python can't stop a thread. A call still running at its deadline is left on
a daemon thread, so it can't keep the process alive, and is reported as
abandoned.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

STATE_CREATED = "created"
STATE_RUNNING = "running"
STATE_STOPPED = "stopped"
STATE_FAILED = "failed"
STATE_DISABLED = "disabled"  # refused by policy, such as a failed preflight
STATE_ABANDONED = "abandoned"  # still running at the shutdown deadline


@dataclass
class PluginHandle:
    """A plugin instance and what happened to it, for the manifest and health record."""

    category: str
    name: str
    plugin: Any
    state: str = STATE_CREATED
    reason: str = ""

    def set_state(self, state: str, reason: str = "") -> None:
        """Record a state change."""
        self.state = state
        self.reason = reason

    def describe(self) -> dict[str, str]:
        """Return the state for the manifest and the health record."""
        info = {"category": self.category, "name": self.name, "state": self.state}
        if self.reason:
            info["reason"] = self.reason
        return info


@dataclass(frozen=True)
class DeadlineOutcome:
    """How a bounded call ended."""

    completed: bool
    error: BaseException | None = None

    @property
    def abandoned(self) -> bool:
        """Whether the call was still running at the deadline."""
        return not self.completed


def call_with_deadline(
    func: Callable[[], Any], timeout_s: float, name: str
) -> DeadlineOutcome:
    """Run ``func`` on a daemon thread and wait at most ``timeout_s`` for it.

    Args:
        func: The call, such as a collector's ``stop``.
        timeout_s: How long to wait.
        name: For the thread name and the log.

    Returns:
        Whether it completed, and the exception it raised if any.
    """
    result: dict[str, BaseException] = {}

    def target() -> None:
        try:
            func()
        except BaseException as exc:  # noqa: BLE001 -- reported to the caller
            result["error"] = exc

    thread = threading.Thread(target=target, name=f"insight-{name}", daemon=True)
    thread.start()
    thread.join(max(0.0, timeout_s))
    if thread.is_alive():
        logger.warning(
            "Insight: %s didn't finish in %.1f s; abandoned", name, timeout_s
        )
        return DeadlineOutcome(completed=False)
    return DeadlineOutcome(completed=True, error=result.get("error"))
