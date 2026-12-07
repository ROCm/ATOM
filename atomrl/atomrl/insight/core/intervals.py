# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Half-open integer intervals shared by analysis and timeline export."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping

Interval = tuple[int, int]


def union(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge overlapping intervals; zero-length intervals contribute no time."""
    result: list[Interval] = []
    for start, end in sorted((a, b) for a, b in intervals if b > a):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def intersection(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Intersect two interval unions in linear time after sorting."""
    a, b = union(left), union(right)
    i = j = 0
    result = []
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            result.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def duration(intervals: Iterable[Interval]) -> int:
    """Return union time, never the sum of concurrent work."""
    return sum(end - start for start, end in union(intervals))


def difference(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Subtract an interval union without double counting overlapping exclusions."""
    excluded = union(right)
    result = []
    index = 0
    for start, end in union(left):
        while index < len(excluded) and excluded[index][1] <= start:
            index += 1
        cursor = start
        current = index
        while current < len(excluded) and excluded[current][0] < end:
            a, b = excluded[current]
            if a > cursor:
                result.append((cursor, a))
            cursor = max(cursor, b)
            if cursor >= end:
                break
            current += 1
        if cursor < end:
            result.append((cursor, end))
    return result


def exclusive_durations(
    labels: Mapping[str, Iterable[Interval]],
) -> tuple[dict[str, int], int]:
    """Partition labeled unions into unique ownership and ambiguous overlaps."""
    endpoints = defaultdict(list)
    totals = dict.fromkeys(labels, 0)
    for name, intervals in labels.items():
        for start, end in union(intervals):
            endpoints[start].append((name, 1))
            endpoints[end].append((name, -1))
    active = set()
    previous = None
    ambiguous = 0
    for timestamp, changes in sorted(endpoints.items()):
        if previous is not None:
            if len(active) == 1:
                totals[next(iter(active))] += timestamp - previous
            elif len(active) > 1:
                ambiguous += timestamp - previous
        for name, change in changes:
            if change > 0:
                active.add(name)
            else:
                active.discard(name)
        previous = timestamp
    return totals, ambiguous


class IntervalMeasure:
    """Prefix integrals answer repeated stage intersections in logarithmic time."""

    def __init__(self, intervals: Iterable[Interval]) -> None:
        self.intervals = union(intervals)
        self.starts = [start for start, _ in self.intervals]
        self.prefix = [0]
        for start, end in self.intervals:
            self.prefix.append(self.prefix[-1] + end - start)

    def before(self, timestamp: int) -> int:
        """Union duration strictly before a timestamp."""
        index = bisect_right(self.starts, timestamp) - 1
        if index < 0:
            return 0
        start, end = self.intervals[index]
        return self.prefix[index] + min(timestamp, end) - start

    def within(self, intervals: Iterable[Interval]) -> int:
        """Duration intersecting the supplied interval union."""
        return sum(
            self.before(end) - self.before(start) for start, end in union(intervals)
        )
