# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Payload validation and freezing, the JSONL line format, and compatibility."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from atomrl.insight.api.events import (
    MAX_ATTRS,
    MAX_SEQUENCE_LENGTH,
    MAX_STRING_LENGTH,
    SCHEMA_VERSION,
    InsightEvent,
)

HEADER_KEY = "insight_header"

_SCALARS = (bool, int, float, str, type(None))
_EVENT_FIELDS = (
    "kind",
    "name",
    "sequence_id",
    "wall_time_ns",
    "monotonic_time_ns",
    "step",
    "start_ns",
    "end_ns",
    "clock",
    "attrs",
)


class PayloadError(ValueError):
    """An event's attributes break the payload limits."""


def _check_scalar(key: str, value: Any) -> Any:
    if not isinstance(value, _SCALARS):
        raise PayloadError(
            f"attribute {key!r}: {type(value).__name__} isn't a number, boolean, "
            "None or string"
        )
    if isinstance(value, str) and len(value) > MAX_STRING_LENGTH:
        raise PayloadError(
            f"attribute {key!r}: string of {len(value)} characters exceeds "
            f"{MAX_STRING_LENGTH}"
        )
    return value


def _freeze_sequence(key: str, value: Any) -> tuple[Any, ...]:
    if len(value) > MAX_SEQUENCE_LENGTH:
        raise PayloadError(
            f"attribute {key!r}: {len(value)} items exceed {MAX_SEQUENCE_LENGTH}"
        )
    return tuple(_check_scalar(key, item) for item in value)


def _freeze_value(key: str, value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return _freeze_sequence(key, value)
    if isinstance(value, Mapping):
        if len(value) > MAX_SEQUENCE_LENGTH:
            raise PayloadError(
                f"attribute {key!r}: {len(value)} entries exceed {MAX_SEQUENCE_LENGTH}"
            )
        frozen: dict[str, Any] = {}
        for sub_key, sub_value in value.items():
            name = f"{key}.{sub_key}"
            if not isinstance(sub_key, str):
                raise PayloadError(f"attribute {name!r}: keys must be strings")
            frozen[sub_key] = (
                _freeze_sequence(name, sub_value)
                if isinstance(sub_value, (list, tuple))
                else _check_scalar(name, sub_value)
            )
        return MappingProxyType(frozen)
    return _check_scalar(key, value)


def freeze_attrs(attrs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate attributes and return a deep, read-only copy.

    Values are scalars, flat lists of scalars, or dictionaries whose values
    are scalars or flat lists. Lists become tuples and dictionaries become
    read-only mappings, so a caller that later changes its own containers
    can't change what a sink writes.

    Raises:
        PayloadError: If a value breaks the payload limits.
    """
    if len(attrs) > MAX_ATTRS:
        raise PayloadError(f"{len(attrs)} attributes exceed {MAX_ATTRS}")
    return MappingProxyType(
        {key: _freeze_value(key, value) for key, value in attrs.items()}
    )


def estimate_bytes(attrs: Mapping[str, Any]) -> int:
    """Cheaply estimate an event's encoded size, for the queues' byte bounds."""
    size = 160  # the fixed fields
    for key, value in attrs.items():
        size += len(key) + 4
        if isinstance(value, str):
            size += len(value) + 2
        elif isinstance(value, (tuple, list)):
            size += 12 * len(value) + 2
        elif isinstance(value, Mapping):
            size += sum(
                len(k) + (12 * len(v) if isinstance(v, (tuple, list)) else 12)
                for k, v in value.items()
            )
        else:
            size += 12
    return size


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def header_line(run_id: str, attempt_id: int, source_id: str) -> str:
    """Return the JSONL header line that names the file's run, attempt and source."""
    return json.dumps(
        {
            HEADER_KEY: 1,
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "source_id": source_id,
        },
        separators=(",", ":"),
    )


def event_line(event: InsightEvent) -> str:
    """Encode an event as one JSONL line, without its run, attempt and source."""
    record = {"schema_version": event.schema_version}
    for name in _EVENT_FIELDS:
        value = getattr(event, name)
        if value is None and name in ("step", "start_ns", "end_ns", "clock"):
            continue
        record[name] = _plain(value)
    # NaN and infinities are kept: a NaN loss is a signal. Python's json reads
    # them back.
    return json.dumps(record, separators=(",", ":"), default=str)


def accepts_schema(version: int) -> bool:
    """Whether a reader of this schema can read records of ``version``."""
    return isinstance(version, int) and 1 <= version <= SCHEMA_VERSION


def decode_event(record: Mapping[str, Any], header: Mapping[str, Any]) -> InsightEvent:
    """Rebuild an event from a decoded JSONL record and its file's header.

    Raises:
        ValueError: If the record is from a newer schema or lacks a field.
    """
    version = record.get("schema_version")
    if not accepts_schema(version):
        raise ValueError(f"unsupported schema version {version!r}")
    for name in ("kind", "sequence_id", "wall_time_ns", "monotonic_time_ns"):
        if name not in record:
            raise ValueError(f"record lacks {name!r}")
    return InsightEvent(
        schema_version=int(version),
        kind=str(record["kind"]),
        name=str(record.get("name", "")),
        run_id=str(header["run_id"]),
        attempt_id=int(header["attempt_id"]),
        source_id=str(header["source_id"]),
        sequence_id=int(record["sequence_id"]),
        wall_time_ns=int(record["wall_time_ns"]),
        monotonic_time_ns=int(record["monotonic_time_ns"]),
        step=record.get("step"),
        start_ns=record.get("start_ns"),
        end_ns=record.get("end_ns"),
        clock=record.get("clock"),
        attrs=freeze_attrs(record.get("attrs", {})),
    )


@dataclass
class ReadStats:
    """What reading an events file skipped."""

    truncated_final_line: bool = False
    invalid_records: int = 0
    unknown_kinds: dict[str, int] = field(default_factory=dict)


def read_events_file(
    path: str | Path, known_kinds: frozenset[str] | None = None
) -> tuple[list[InsightEvent], ReadStats]:
    """Read one source's JSONL file, tolerating what a crash leaves behind.

    A final line without its newline, which a crash can leave, is skipped and
    noted. An invalid record is counted and skipped, never fatal. Kinds not in
    ``known_kinds`` are counted and skipped.

    Raises:
        ValueError: If the file doesn't start with a valid header.
    """
    stats = ReadStats()
    events: list[InsightEvent] = []
    text = Path(path).read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] != "":
        stats.truncated_final_line = True
    complete = lines[:-1]
    if not complete:
        raise ValueError(f"{path}: no header line")
    header = json.loads(complete[0])
    if header.get(HEADER_KEY) != 1 or not accepts_schema(header.get("schema_version")):
        raise ValueError(f"{path}: not an Insight events file of a supported version")
    for line in complete[1:]:
        if not line:
            continue
        try:
            event = decode_event(json.loads(line), header)
        except (ValueError, TypeError, KeyError):
            stats.invalid_records += 1
            continue
        if known_kinds is not None and event.kind not in known_kinds:
            stats.unknown_kinds[event.kind] = stats.unknown_kinds.get(event.kind, 0) + 1
            continue
        events.append(event)
    events.sort(key=lambda e: e.sequence_id)
    return events, stats
