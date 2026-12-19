# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Streaming JSONL reader with explicit record loss and source isolation."""

from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.events import KNOWN_KINDS, SCHEMA_VERSION, InsightEvent
from atomrl.insight.core.schema import HEADER_KEY, accepts_schema, decode_event

COUNT_FIELDS = frozenset(
    {
        "batch_id",
        "update_id",
        "group_id",
        "sync_id",
        "sync_retry",
        "policy_version",
        "activated_version",
        "start_version",
        "finish_version",
        "generation_version",
        "rows",
        "prompt_tokens",
        "response_tokens",
        "admitted_tokens",
        "tokens_generated",
        "tokens_kept",
        "tokens_truncated",
        "tokens_expired",
        "tokens_queued",
        "groups_queued",
        "groups_inflight",
        # The spelling fully_async_rollout emits.
        "groups_in_flight",
    }
)


def validate_fields(event: InsightEvent) -> None:
    """Validate present analysis fields without inventing missing observations."""
    for key, value in event.attrs.items():
        if (
            key in COUNT_FIELDS
            and value is not None
            and (type(value) is not int or value < 0)
        ):
            raise ValueError(f"invalid nonnegative count: {key}")
        if (
            key in ("metrics", "counters", "gauges", "deltas", "lengths")
            and not (key == "lengths" and value is None)
            and not isinstance(value, Mapping)
        ):
            raise TypeError(f"invalid mapping: {key}")
        if (
            key in ("group_ids", "group_response_tokens", "group_admitted_tokens")
            and value is not None
            and (
                not isinstance(value, (list, tuple))
                or any(
                    item is not None and (type(item) is not int or item < 0)
                    for item in value
                )
            )
        ):
            raise ValueError(f"invalid count sequence: {key}")
    if (
        event.kind == "span"
        and event.start_ns is not None
        and event.clock not in ("wall", "mono")
    ):
        raise ValueError("invalid span clock")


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
        sources: dict[str, dict[int, InsightEvent]] = defaultdict(dict)
        statistics: dict[str, Counter[str]] = defaultdict(Counter)
        for path in sorted(attempt_dir.glob("events.*.jsonl")):
            # Binary lines: a crash can cut the final line inside a UTF-8
            # sequence, so each line is decoded inside its own try.
            with path.open("rb") as stream:
                line = stream.readline()
                try:
                    header = json.loads(line.decode("utf-8"))
                    if not isinstance(header, dict):
                        raise TypeError("header is not an object")
                    version = header.get("schema_version")
                    if type(version) is int and version > SCHEMA_VERSION:
                        raise RuntimeError(
                            f"unsupported newer schema {version}: {path}"
                        )
                    if (
                        not line.endswith(b"\n")
                        or header.get(HEADER_KEY) != 1
                        or type(version) is not int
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
                records = sources[header["source_id"]]
                counts = statistics[header["source_id"]]
                for line in stream:
                    if not line.endswith(b"\n"):
                        counts["truncated_final_line"] += 1
                        continue
                    if not line.strip():
                        continue
                    try:
                        raw = json.loads(line.decode("utf-8"))
                        version = (
                            raw.get("schema_version") if isinstance(raw, dict) else None
                        )
                        if type(version) is int and version > SCHEMA_VERSION:
                            raise RuntimeError(
                                f"unsupported newer schema {version}: {path}"
                            )
                        if type(version) is not int:
                            raise ValueError("invalid event schema version")
                        event = decode_event(raw, header)
                        validate_fields(event)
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
        for source, records in sorted(sources.items()):
            counts = statistics[source]
            keys = sorted(records)
            counts["sequence_gaps"] = sum(
                max(0, b - a - 1) for a, b in itertools.pairwise(keys)
            )
            counts["missing_initial_sequences"] = keys[0] if keys else 0
            for key in keys:
                event = records[key]
                if event.kind not in KNOWN_KINDS:
                    counts["unknown_kinds"] += 1
                    continue
                yield event
            if any(counts.values()):
                self.diagnostics.append({"source_id": source, **dict(counts)})
