# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Profiler artifacts in an attempt: their names, listing, sizes, and what wasn't gathered.

An artifact is named ``<role>-r<rank>-<launch_id>-<pid>``. The launch id makes
the name unique across hosts and attempts, and the PID separates a worker
from the child processes it spawns.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.artifacts import TraceArtifact

_NAME = re.compile(r"^(?P<role>.+)-r(?P<rank>\d+)-(?P<launch>a\d+l\d+)-(?P<pid>\d+)$")


def artifact_stem(role: str, rank: int, launch_id: str) -> str:
    """The name of a worker's artifacts before the PID: ``<role>-r<rank>-<launch_id>``."""
    return f"{role}-r{rank}-{launch_id}"


def scan(
    attempt_dir: Path,
    subdir: str,
    producer: str,
    suffix: str,
    metadata: Mapping[str, Any] | None = None,
) -> list[TraceArtifact]:
    """List a producer's artifacts under ``attempt_dir / subdir``.

    Args:
        attempt_dir: The attempt directory; paths are made relative to it.
        subdir: Where the producer writes, such as ``profilers/rtl``.
        producer: The plugin's name.
        suffix: The artifact files' suffix, such as ``.db``.
        metadata: Facts to attach to every artifact, such as the mode.
    """
    found = []
    for path in sorted((attempt_dir / subdir).glob(f"*{suffix}")):
        match = _NAME.match(path.name[: -len(suffix)] if suffix else path.name)
        found.append(
            TraceArtifact(
                path=str(path.relative_to(attempt_dir)),
                producer=producer,
                role=match["role"] if match else "",
                rank=int(match["rank"]) if match else None,
                launch_id=match["launch"] if match else "",
                pid=int(match["pid"]) if match else None,
                metadata=dict(metadata or {}),
            )
        )
    return found


def directory_bytes(path: Path) -> int:
    """The total size of the regular files under ``path``."""
    if not path.is_dir():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def not_gathered(
    manifest: Mapping[str, Any], producer: str, subdir: str
) -> list[TraceArtifact]:
    """Artifacts a producer's launches wrote where the controller can't see them.

    A launch whose worker reported that it can't see the attempt directory
    leaves its files on its own host; they're listed with that host.
    """
    sources = manifest.get("sources", {})
    missing = []
    for launch_id, launch in manifest.get("launches", {}).items():
        if producer not in launch.get("plugins", []):
            continue
        source = sources.get(f"{launch.get('role')}-r{launch.get('rank')}", {})
        if source.get("attempt_dir_visible") is not False:
            continue
        stem = artifact_stem(
            str(launch.get("role")), int(launch.get("rank", 0)), launch_id
        )
        missing.append(
            TraceArtifact(
                path=f"{subdir}/{stem}-*",
                producer=producer,
                role=str(launch.get("role")),
                rank=int(launch.get("rank", 0)),
                launch_id=launch_id,
                host=str(source.get("host", "")),
                gathered=False,
            )
        )
    return missing


def launches_without_artifacts(
    manifest: Mapping[str, Any], producer: str, artifacts: Iterable[TraceArtifact]
) -> list[str]:
    """Launches a producer patched that left nothing where the controller looks.

    A profiler injected into a worker that never loaded it, or a worker that
    died before writing, shows up here. Launches on hosts that can't see the
    attempt directory are left out: they're listed as not gathered instead.
    """
    found = {artifact.launch_id for artifact in artifacts}
    sources = manifest.get("sources", {})
    missing = []
    for launch_id, launch in manifest.get("launches", {}).items():
        if producer not in launch.get("plugins", []) or launch_id in found:
            continue
        source = sources.get(f"{launch.get('role')}-r{launch.get('rank')}", {})
        if source.get("attempt_dir_visible") is not False:
            missing.append(launch_id)
    return sorted(missing)
