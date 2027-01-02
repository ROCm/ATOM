# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Integer-preserving conversion of trace clocks into controller wall time."""

from __future__ import annotations

import bisect
import itertools
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from atomrl.insight.api.events import InsightEvent
from atomrl.insight.core.clock import OffsetEstimate, OffsetTimeline


def _remote_keys(ordered: Sequence[OffsetEstimate]) -> list[int]:
    return [e.local_wall_ns + e.offset_ns for e in ordered]


def is_monotonic(estimates: Sequence[OffsetEstimate]) -> bool:
    """Whether every remote timestamp maps back to one controller timestamp."""
    keys = _remote_keys(sorted(estimates, key=lambda e: e.local_wall_ns))
    return all(b > a for a, b in itertools.pairwise(keys))


def remote_to_controller(
    remote_ns: int, estimates: Sequence[OffsetEstimate]
) -> tuple[int, int, bool]:
    """Invert remote = local + offset(local), including linear drift.

    Returns:
        Controller timestamp, uncertainty, and whether nearest-point extrapolation was used.
    """
    ordered = sorted(estimates, key=lambda e: e.local_wall_ns)
    if not ordered:
        raise ValueError("no clock calibration")
    if not is_monotonic(ordered):
        raise ValueError("nonmonotonic clock calibration")
    remote_keys = _remote_keys(ordered)
    i = bisect.bisect_left(remote_keys, remote_ns)
    if i == 0 or i == len(ordered):
        e = ordered[0 if i == 0 else -1]
        return (
            remote_ns - e.offset_ns,
            e.uncertainty_ns,
            remote_ns != remote_keys[0 if i == 0 else -1],
        )
    before, after = ordered[i - 1], ordered[i]
    numerator = (remote_ns - remote_keys[i - 1]) * (
        after.local_wall_ns - before.local_wall_ns
    )
    denominator = remote_keys[i] - remote_keys[i - 1]
    local = before.local_wall_ns + (numerator + denominator // 2) // denominator
    estimate = OffsetTimeline(ordered[i - 1 : i + 1]).at(local)
    return local, estimate.uncertainty_ns, False


class ClockAlignment:
    """Resolve sources only from manifest identities and same-host anchors."""

    def __init__(
        self, manifest: Mapping[str, Any], records: Sequence[InsightEvent]
    ) -> None:
        self.sources = dict(manifest.get("sources", {}))
        if manifest.get("controller"):
            self.sources.setdefault("controller", manifest["controller"])
        self.anchors = defaultdict(list)
        self.estimates = defaultdict(list)
        for event in records:
            self.anchors[event.source_id].append(event)
            if event.kind == "clock":
                attrs = event.attrs
                if all(
                    type(attrs.get(k)) is int
                    for k in ("offset_ns", "uncertainty_ns", "local_wall_ns")
                ):
                    self.estimates[attrs.get("host")].append(
                        OffsetEstimate(
                            attrs["offset_ns"],
                            attrs["uncertainty_ns"],
                            attrs["local_wall_ns"],
                        )
                    )
        for host, attrs in manifest.get("clocks", {}).items():
            if not self.estimates[host] and all(
                type(attrs.get(k)) is int
                for k in ("offset_ns", "uncertainty_ns", "local_wall_ns")
            ):
                self.estimates[host].append(
                    OffsetEstimate(
                        attrs["offset_ns"],
                        attrs["uncertainty_ns"],
                        attrs["local_wall_ns"],
                    )
                )
        # A clock stepped backwards leaves its host's timestamps ambiguous: that
        # host is unaligned, the rest of the attempt stays readable.
        self.nonmonotonic_hosts = sorted(
            str(host)
            for host, estimates in self.estimates.items()
            if not is_monotonic(estimates)
        )
        for host in list(self.estimates):
            if str(host) in self.nonmonotonic_hosts:
                del self.estimates[host]
        self.controller = self.sources.get("controller", {})
        self.anchor_sources = {}
        self.anchor_keys = {}
        for source in sorted(set(self.sources) | set(self.anchors)):
            info = self.sources.get(source, {})
            anchors = self.anchors.get(source, [])
            if not anchors and info.get("boot_id"):
                anchors = next(
                    (
                        self.anchors.get(other, [])
                        for other, meta in self.sources.items()
                        if meta.get("boot_id") == info["boot_id"]
                        and meta.get("host") == info.get("host")
                        and self.anchors.get(other)
                    ),
                    [],
                )
            self.anchor_sources[source] = sorted(
                anchors, key=lambda event: event.monotonic_time_ns
            )
            self.anchor_keys[source] = [
                event.monotonic_time_ns for event in self.anchor_sources[source]
            ]

    def convert(
        self, source: str, timestamp: int, clock: str
    ) -> tuple[int, int, bool] | None:
        """Return no timestamp when clock identity cannot be established."""
        info = self.sources.get(source, {})
        if clock not in ("wall", "mono"):
            return None
        if clock == "mono":
            anchors = self.anchor_sources.get(source, [])
            if not anchors:
                return None
            position = bisect.bisect_left(self.anchor_keys[source], timestamp)
            nearby = anchors[max(0, position - 1) : min(len(anchors), position + 1)]
            anchor = min(nearby, key=lambda e: abs(e.monotonic_time_ns - timestamp))
            timestamp += anchor.wall_time_ns - anchor.monotonic_time_ns
        if source == "controller" or (
            info.get("host")
            and info.get("host") == self.controller.get("host")
            and info.get("boot_id") == self.controller.get("boot_id")
        ):
            return timestamp, 0, False
        estimates = self.estimates.get(info.get("host"), [])
        return remote_to_controller(timestamp, estimates) if estimates else None
