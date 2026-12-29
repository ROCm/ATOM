# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Descriptions of the files profilers and collectors leave in a run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TraceArtifact:
    """A profiler artifact, named ``<role>-r<rank>-<launch_id>-<pid>``.

    Attributes:
        path: Where the file is, relative to the attempt directory when it
            was written there.
        producer: The plugin that arranged it, such as ``rtl``.
        role: The worker's role.
        rank: The worker's rank.
        launch_id: The launch the file belongs to.
        pid: The process that wrote it, when known.
        host: The host it was written on.
        gathered: Whether it's in the attempt directory. A worker that can't
            see the directory leaves its files node-local.
        size_bytes: Its size when the run closed.
        sha256: Its checksum when the run closed.
        metadata: Profiler-specific facts, such as the mode and coverage.
    """

    path: str
    producer: str
    role: str = ""
    rank: int | None = None
    launch_id: str = ""
    pid: int | None = None
    host: str = ""
    gathered: bool = True
    size_bytes: int | None = None
    sha256: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the artifact as a JSON-compatible dictionary."""
        data = asdict(self)
        data["metadata"] = dict(self.metadata)
        return data
