# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How plugins add launch-time settings to a worker without launcher code."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class WorkerSpec:
    """Describes a worker about to be launched.

    Attributes:
        role: ``actor``, ``ref``, ``actor+ref``, ``rollout`` and so on.
        rank: The worker's rank in its group.
        engine: For rollout servers, ``atom`` or ``vllm``.
        spawns_children: Whether the worker starts child processes, as
            rollout servers do.
        env: The environment the launcher already sets for the worker. A
            patch never overrides one of these with a different value.
        launch_id: Set by Insight before profilers see the spec, so their
            artifacts can be named after the launch.
    """

    role: str
    rank: int
    engine: str | None = None
    spawns_children: bool = False
    env: Mapping[str, str] = field(default_factory=dict)
    launch_id: str = ""


@dataclass(frozen=True)
class LaunchPatch:
    """Settings to add to a worker's Ray ``runtime_env``.

    Attributes:
        launch_id: An id for this launch, unique in the attempt.
        env: Variables to set.
        env_prepend: Path-list variables to prepend to, such as ``LD_PRELOAD``.
            What the launcher already sets is kept.
        graceful_exit_s: Above zero, stop the worker with a normal exit and
            wait at most this long before killing it.
    """

    launch_id: str = ""
    env: Mapping[str, str] = field(default_factory=dict)
    env_prepend: Mapping[str, str] = field(default_factory=dict)
    graceful_exit_s: float = 0.0

    @property
    def empty(self) -> bool:
        """Whether the patch changes nothing."""
        return not (self.env or self.env_prepend or self.graceful_exit_s > 0)


EMPTY_PATCH = LaunchPatch()


@runtime_checkable
class LaunchHook(Protocol):
    """Called by a launcher for each worker before it starts."""

    def prepare_worker(self, spec: WorkerSpec) -> LaunchPatch:
        """Return the settings for this worker, ``EMPTY_PATCH`` for none."""


class NullLaunchHook:
    """The hook used when Insight is off."""

    def prepare_worker(self, spec: WorkerSpec) -> LaunchPatch:
        """Return ``EMPTY_PATCH``."""
        return EMPTY_PATCH


NULL_LAUNCH_HOOK = NullLaunchHook()


def apply_patch(
    runtime_env: Mapping[str, Any] | None, patch: LaunchPatch
) -> dict[str, Any]:
    """Return ``runtime_env`` with ``patch`` applied; the input isn't changed.

    ``env`` entries are added. ``env_prepend`` entries go in front of what the
    launcher set, or of the worker's inherited value through the ``${VAR}``
    reference that Ray's ``runtime_env`` expands.

    Args:
        runtime_env: The launcher's ``runtime_env``, or ``None``.
        patch: The patch from ``LaunchHook.prepare_worker``.

    Returns:
        A new ``runtime_env`` dictionary.
    """
    merged: dict[str, Any] = dict(runtime_env or {})
    if patch.empty:
        return merged
    env_vars = dict(merged.get("env_vars") or {})
    env_vars.update(patch.env)
    for name, value in patch.env_prepend.items():
        current = env_vars.get(name)
        env_vars[name] = f"{value}:{current or '${' + name + '}'}"
    merged["env_vars"] = env_vars
    return merged
