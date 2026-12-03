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


# What an event is charged against the queues' byte bounds, at or above what
# CPython holds: the event with its fixed fields and attribute mapping, and for
# each value a reference plus a small object (a str's header alone is 49
# bytes), then each string's characters.
_EVENT_BYTES = 512
_VALUE_BYTES = 56
_OTHER_SCALARS = (bool, int, float, type(None))


def _not_scalar(key: str, value: Any) -> PayloadError:
    return PayloadError(
        f"attribute {key!r}: {type(value).__name__} isn't a number, boolean, "
        "None or string"
    )


def _text_bytes(key: str, text: str) -> int:
    """Check a string's length; return its characters' bytes."""
    if len(text) > MAX_STRING_LENGTH:
        raise PayloadError(
            f"attribute {key!r}: string of {len(text)} characters exceeds "
            f"{MAX_STRING_LENGTH}"
        )
    # CPython stores up to four bytes a character for text that isn't ASCII.
    return len(text) if text.isascii() else 4 * len(text)


def _scalar_bytes(key: str, value: Any) -> int:
    if isinstance(value, str):
        return _VALUE_BYTES + _text_bytes(key, value)
    if not isinstance(value, _OTHER_SCALARS):
        raise _not_scalar(key, value)
    return _VALUE_BYTES


def _freeze_sequence(key: str, value: Any) -> tuple[tuple[Any, ...], int]:
    if len(value) > MAX_SEQUENCE_LENGTH:
        raise PayloadError(
            f"attribute {key!r}: {len(value)} items exceed {MAX_SEQUENCE_LENGTH}"
        )
    size = _VALUE_BYTES * (len(value) + 1)
    for item in value:
        if isinstance(item, str):
            size += _text_bytes(key, item)
        elif not isinstance(item, _OTHER_SCALARS):
            raise _not_scalar(key, item)
    return tuple(value), size


def _freeze_value(key: str, value: Any) -> tuple[Any, int]:
    if isinstance(value, (list, tuple)):
        return _freeze_sequence(key, value)
    if isinstance(value, Mapping):
        if len(value) > MAX_SEQUENCE_LENGTH:
            raise PayloadError(
                f"attribute {key!r}: {len(value)} entries exceed {MAX_SEQUENCE_LENGTH}"
            )
        frozen: dict[str, Any] = {}
        size = _VALUE_BYTES * (len(value) + 1)
        for sub_key, sub_value in value.items():
            name = f"{key}.{sub_key}"
            if not isinstance(sub_key, str):
                raise PayloadError(f"attribute {name!r}: keys must be strings")
            if isinstance(sub_value, (list, tuple)):
                frozen[sub_key], sub_size = _freeze_sequence(name, sub_value)
            else:
                frozen[sub_key], sub_size = sub_value, _scalar_bytes(name, sub_value)
            size += len(sub_key) + sub_size
        return MappingProxyType(frozen), size
    return value, _scalar_bytes(key, value)


def freeze_and_measure(attrs: Mapping[str, Any]) -> tuple[Mapping[str, Any], int]:
    """Validate attributes; return a deep, read-only copy and its size.

    Values are scalars, flat lists of scalars, or dictionaries whose values
    are scalars or flat lists. Lists become tuples and dictionaries become
    read-only mappings, so a caller that later changes its own containers
    can't change what a sink writes. The size, for the queues' byte bounds,
    counts strings' characters wherever they are, so the bound holds for
    text-heavy payloads; it's computed in the same pass as the copy.

    Raises:
        PayloadError: If a value breaks the payload limits.
    """
    if len(attrs) > MAX_ATTRS:
        raise PayloadError(f"{len(attrs)} attributes exceed {MAX_ATTRS}")
    frozen: dict[str, Any] = {}
    size = _EVENT_BYTES + _VALUE_BYTES * (len(attrs) + 1)
    for key, value in attrs.items():
        frozen[key], value_size = _freeze_value(key, value)
        size += len(key) + value_size
    return MappingProxyType(frozen), size


def freeze_attrs(attrs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate attributes and return a deep, read-only copy.

    Raises:
        PayloadError: If a value breaks the payload limits.
    """
    return freeze_and_measure(attrs)[0]


def estimate_bytes(attrs: Mapping[str, Any]) -> int:
    """The size ``freeze_and_measure`` charges for these attributes."""
    return freeze_and_measure(attrs)[1]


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


def _integer(value: Any, name: str, optional: bool = False) -> int | None:
    """A JSON integer field. A float is invalid, even a whole or an infinite one."""
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, not {value!r}")
    return value


def decode_event(record: Mapping[str, Any], header: Mapping[str, Any]) -> InsightEvent:
    """Rebuild an event from a decoded JSONL record and its file's header.

    Raises:
        TypeError: If the record or its attributes aren't a JSON object, or a
            field that holds an integer holds something else.
        ValueError: If the record is from a newer schema or lacks a field.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"a record is a JSON object, not {type(record).__name__}")
    attrs = record.get("attrs", {})
    if not isinstance(attrs, Mapping):
        raise TypeError(f"attrs is a JSON object, not {type(attrs).__name__}")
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
        attempt_id=_integer(header["attempt_id"], "attempt_id"),
        source_id=str(header["source_id"]),
        sequence_id=_integer(record["sequence_id"], "sequence_id"),
        wall_time_ns=_integer(record["wall_time_ns"], "wall_time_ns"),
        monotonic_time_ns=_integer(record["monotonic_time_ns"], "monotonic_time_ns"),
        step=_integer(record.get("step"), "step", optional=True),
        start_ns=_integer(record.get("start_ns"), "start_ns", optional=True),
        end_ns=_integer(record.get("end_ns"), "end_ns", optional=True),
        clock=record.get("clock"),
        attrs=freeze_attrs(attrs),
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
    if (
        not isinstance(header, Mapping)
        or header.get(HEADER_KEY) != 1
        or not accepts_schema(header.get("schema_version"))
    ):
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
