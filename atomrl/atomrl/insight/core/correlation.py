# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Lifecycle joins calculated once, including updates published in one sync."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from atomrl.insight.api.events import InsightEvent


@dataclass
class CorrelationIndex:
    """Attempt-local identities and first-publication events."""

    batches: dict[int, InsightEvent] = field(default_factory=dict)
    groups: dict[int, InsightEvent] = field(default_factory=dict)
    updates: dict[int, InsightEvent] = field(default_factory=dict)
    update_starts: dict[int, InsightEvent] = field(default_factory=dict)
    published: dict[int, InsightEvent] = field(default_factory=dict)
    group_batches: dict[int, list[int]] = field(default_factory=dict)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)


def correlate(events: Sequence[InsightEvent]) -> CorrelationIndex:
    """Link completed updates through proven version ancestry to first sync.

    Numeric version order alone does not prove ancestry. Every edge requires
    a matching started/completed update and its consumed batch.
    """
    result = CorrelationIndex()
    syncs = []
    invalid_ids: set[tuple[str, str, int]] = set()
    for event in sorted(
        events, key=lambda e: (e.wall_time_ns, e.source_id, e.sequence_id)
    ):
        attrs = event.attrs
        target = None
        key = None
        if event.kind == "batch":
            target, key = result.batches, attrs.get("batch_id")
        elif event.kind == "group":
            target, key = result.groups, attrs.get("group_id")
        elif event.kind == "update" and event.name in ("started", "completed"):
            target = (
                result.updates if event.name == "completed" else result.update_starts
            )
            key = attrs.get("update_id")
        elif event.kind == "weight_sync" and event.name == "completed":
            syncs.append(event)
        if target is not None:
            identity = (event.kind, event.name if event.kind == "update" else "", key)
            if type(key) is not int or key in target or identity in invalid_ids:
                result.diagnostics.append(
                    {
                        "reason": "invalid_or_duplicate_identity",
                        "kind": event.kind,
                        "id": key,
                    }
                )
                if type(key) is int:
                    invalid_ids.add(identity)
                    target.pop(key, None)
            else:
                target[key] = event
    for batch_id, batch in result.batches.items():
        for group_id in batch.attrs.get("group_ids") or ():
            if type(group_id) is int:
                result.group_batches.setdefault(group_id, []).append(batch_id)
    by_version: dict[int, tuple[int, int]] = {}
    ambiguous: set[int] = set()
    for update_id, event in result.updates.items():
        start = result.update_starts.get(update_id)
        version = event.attrs.get("policy_version")
        previous = start.attrs.get("policy_version") if start else None
        if (
            type(version) is int
            and type(previous) is int
            and version == previous + 1
            and event.attrs.get("batch_id") in result.batches
            and start.attrs.get("batch_id") == event.attrs.get("batch_id")
            and start.wall_time_ns <= event.wall_time_ns
        ):
            if version in by_version or version in ambiguous:
                result.diagnostics.append(
                    {"reason": "ambiguous_version", "version": version}
                )
                ambiguous.add(version)
                by_version.pop(version, None)
            else:
                by_version[version] = (update_id, previous)
        else:
            result.diagnostics.append(
                {"reason": "incomplete_update_link", "update_id": update_id}
            )
    for sync in syncs:
        version = sync.attrs.get("activated_version")
        seen: set[int] = set()
        while type(version) is int and version in by_version and version not in seen:
            seen.add(version)
            update_id, previous = by_version[version]
            if update_id in result.published:
                break
            if result.updates[update_id].wall_time_ns > sync.wall_time_ns:
                result.diagnostics.append(
                    {"reason": "sync_precedes_update", "update_id": update_id}
                )
                break
            result.published[update_id] = sync
            version = previous
        if type(version) is int and version > 0 and version not in by_version:
            result.diagnostics.append(
                {"reason": "missing_version_ancestor", "version": version}
            )
    return result
