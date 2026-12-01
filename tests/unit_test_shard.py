# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which test files a CI shard of the unit suite runs.

A shard is named by UNIT_TEST_SHARD="i/n" (1-based). Files go whole to a
shard, the longest first, each to the shard with the least time so far
(longest-processing-time first), by the per-file times in
unit_test_file_durations.json, which .github/scripts/unit_test_durations.py
writes from a run's JUnit reports (--file-durations-json); a file the table
does not list counts as the table's median. Every process of a run computes
the same assignment from the same collected files.
"""

import json
import os
import statistics
from pathlib import Path

SHARD_ENV = "UNIT_TEST_SHARD"
FILE_DURATIONS = Path(__file__).with_name("unit_test_file_durations.json")


def requested_shard() -> tuple[int, int] | None:
    """(index, count) from UNIT_TEST_SHARD, 1-based; None when unset."""
    text = os.environ.get(SHARD_ENV, "").strip()
    if not text:
        return None
    index, _, count = text.partition("/")
    shard = (int(index), int(count))
    if not 1 <= shard[0] <= shard[1]:
        raise ValueError(f"{SHARD_ENV}={text!r}: want i/n with 1 <= i <= n")
    return shard


def file_durations() -> dict[str, float]:
    return json.loads(FILE_DURATIONS.read_text(encoding="utf-8"))


def assign(files: list[str], seconds: dict[str, float], count: int) -> dict[str, int]:
    """Each file's shard (1-based) of ``count``."""
    known = [seconds[f] for f in files if f in seconds]
    unknown = statistics.median(known) if known else 1.0
    cost = {f: seconds.get(f, unknown) for f in files}
    load = [0.0] * count
    shard_of = {}
    for f in sorted(files, key=lambda f: (-cost[f], f)):
        least = min(range(count), key=lambda s: (load[s], s))
        shard_of[f] = least + 1
        load[least] += cost[f]
    return shard_of
