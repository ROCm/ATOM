# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Streaming JSONL reader with explicit record loss and source isolation."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.events import KNOWN_KINDS, SCHEMA_VERSION, InsightEvent
from atomrl.insight.core.schema import HEADER_KEY, accepts_schema, decode_event


class JsonlReader:
    """Read each source without mistaking unknown or corrupt records for zero."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        if options:
            raise ValueError(f"unknown JSONL reader options: {sorted(options)}")
        self.diagnostics: list[dict[str, Any]] = []

    def read(self, attempt_dir: Path) -> Iterator[InsightEvent]:
        """Yield unique records ordered by source and sequence.

        Newer schema versions fail explicitly. Bad source headers isolate a
        file; malformed records and a crash-truncated final line are counted.
        """
        self.diagnostics = []
        identities: set[tuple[str, int]] = set()
        for path in sorted(attempt_dir.glob("events.*.jsonl")):
            records: dict[int, InsightEvent] = {}
            counts: Counter[str] = Counter()
            with path.open(encoding="utf-8") as stream:
                line = stream.readline()
                try:
                    header = json.loads(line)
                    if not isinstance(header, dict):
                        raise TypeError("header is not an object")
                    version = header.get("schema_version")
                    if type(version) is int and version > SCHEMA_VERSION:
                        raise RuntimeError(
                            f"unsupported newer schema {version}: {path}"
                        )
                    if (
                        not line.endswith("\n")
                        or header.get(HEADER_KEY) != 1
                        or not accepts_schema(version)
                        or type(header.get("attempt_id")) is not int
                        or not isinstance(header.get("run_id"), str)
                        or not isinstance(header.get("source_id"), str)
                    ):
                        raise ValueError("invalid header")
                except (ValueError, TypeError):
                    self.diagnostics.append(
                        {"file": path.name, "reason": "invalid_header"}
                    )
                    continue
                identities.add((header["run_id"], header["attempt_id"]))
                if len(identities) > 1:
                    raise ValueError("event files mix run/attempt identities")
                for line in stream:
                    if not line.endswith("\n"):
                        counts["truncated_final_line"] += 1
                        continue
                    if not line.strip():
                        continue
                    try:
                        raw = json.loads(line)
                        version = (
                            raw.get("schema_version") if isinstance(raw, dict) else None
                        )
                        if type(version) is int and version > SCHEMA_VERSION:
                            raise RuntimeError(
                                f"unsupported newer schema {version}: {path}"
                            )
                        event = decode_event(raw, header)
                        if (
                            event.sequence_id < 0
                            or event.end_ns is not None
                            and (
                                event.start_ns is None or event.end_ns < event.start_ns
                            )
                        ):
                            raise ValueError("invalid interval or sequence")
                    except (ValueError, TypeError, KeyError, OverflowError):
                        counts["invalid_records"] += 1
                        continue
                    previous = records.get(event.sequence_id)
                    if previous is not None:
                        if previous != event:
                            raise ValueError(
                                f"conflicting source sequence in {path.name}"
                            )
                        counts["duplicates"] += 1
                    else:
                        records[event.sequence_id] = event
                keys = sorted(records)
                counts["sequence_gaps"] = sum(
                    max(0, b - a - 1) for a, b in itertools.pairwise(keys)
                )
                for key in keys:
                    event = records[key]
                    if event.kind not in KNOWN_KINDS:
                        counts["unknown_kinds"] += 1
                        continue
                    yield event
            if any(counts.values()):
                self.diagnostics.append({"file": path.name, **dict(counts)})
