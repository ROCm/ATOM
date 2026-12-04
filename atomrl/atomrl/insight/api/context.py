# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The serializable description of a run that every scope is built from."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

CONTROLLER_SOURCE = "controller"

# The file an attempt directory keeps its token in. A process that reads the
# same token there shares the controller's storage; a directory of that name
# alone proves nothing, since a profiler creates its output's parents locally.
ATTEMPT_MARKER = ".attempt-token"


@dataclass(frozen=True)
class RunContext:
    """Identifies a run, an attempt and the process an observer runs in.

    It holds only plain values, so it can cross into a Ray worker. Live
    objects such as the event bus belong to ``RuntimeServices``.

    Attributes:
        run_id: The run, shared by its attempts.
        attempt_id: The attempt, from 0.
        attempt_dir: Where the attempt's files go.
        source_id: The process that produces events, ``controller`` or a
            launched worker's id.
        role: ``controller``, ``actor``, ``ref``, ``rollout`` and so on.
        rank: The worker's rank, if it has one.
        launch_id: The id the controller created for this launch.
        options: Plain options for the plugins in this scope.
    """

    run_id: str
    attempt_id: int
    attempt_dir: str
    source_id: str = CONTROLLER_SOURCE
    role: str = CONTROLLER_SOURCE
    rank: int | None = None
    launch_id: str = ""
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the context as a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "attempt_dir": self.attempt_dir,
            "source_id": self.source_id,
            "role": self.role,
            "rank": self.rank,
            "launch_id": self.launch_id,
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunContext:
        """Build a context from :meth:`to_dict` output."""
        return cls(
            run_id=str(data["run_id"]),
            attempt_id=int(data["attempt_id"]),
            attempt_dir=str(data["attempt_dir"]),
            source_id=str(data.get("source_id", CONTROLLER_SOURCE)),
            role=str(data.get("role", CONTROLLER_SOURCE)),
            rank=None if data.get("rank") is None else int(data["rank"]),
            launch_id=str(data.get("launch_id", "")),
            options=dict(data.get("options", {})),
        )
