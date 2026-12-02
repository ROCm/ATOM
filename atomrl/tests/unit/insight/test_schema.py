# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Payload freezing and limits, the JSONL line format, and compatibility."""

from __future__ import annotations

import json
import math

import pytest
from atomrl.insight.api.events import (
    MAX_ATTRS,
    MAX_SEQUENCE_LENGTH,
    MAX_STRING_LENGTH,
    SCHEMA_VERSION,
    InsightEvent,
)
from atomrl.insight.core.schema import (
    PayloadError,
    accepts_schema,
    decode_event,
    estimate_bytes,
    event_line,
    freeze_attrs,
    header_line,
)


def _event(**attrs) -> InsightEvent:
    return InsightEvent(
        schema_version=SCHEMA_VERSION,
        kind="batch",
        name="",
        run_id="r",
        attempt_id=0,
        source_id="controller",
        sequence_id=7,
        wall_time_ns=10,
        monotonic_time_ns=5,
        step=3,
        start_ns=None,
        end_ns=None,
        clock=None,
        attrs=freeze_attrs(attrs),
    )


def test_freeze_copies_nested_containers() -> None:
    groups = [1, 2]
    hist = {"counts": [3, 4]}
    frozen = freeze_attrs({"groups": groups, "hist": hist})
    groups.append(9)
    hist["counts"].append(9)
    hist["extra"] = 1
    assert frozen["groups"] == (1, 2)
    assert dict(frozen["hist"]) == {"counts": (3, 4)}
    with pytest.raises(TypeError):
        frozen["hist"]["counts"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        frozen["new"] = 1  # type: ignore[index]


@pytest.mark.parametrize(
    "attrs",
    [
        {f"k{i}": i for i in range(MAX_ATTRS + 1)},
        {"s": "x" * (MAX_STRING_LENGTH + 1)},
        {"l": list(range(MAX_SEQUENCE_LENGTH + 1))},
        {"nested": {"inner": {"too": "deep"}}},
        {"list_of_lists": [[1], [2]]},
        {"obj": object()},
        {"d": {1: "non-string key"}},
    ],
)
def test_payload_limits(attrs) -> None:
    with pytest.raises(PayloadError):
        freeze_attrs(attrs)


def test_size_estimate_grows_with_payload() -> None:
    small = estimate_bytes(freeze_attrs({"a": 1}))
    large = estimate_bytes(freeze_attrs({"a": list(range(1000))}))
    assert large > small > 0


def test_line_round_trip_keeps_nan() -> None:
    event = _event(groups=[1, 2], loss=float("nan"), hist={"counts": [1]})
    header = json.loads(header_line("r", 0, "controller"))
    decoded = decode_event(json.loads(event_line(event)), header)
    assert decoded.kind == "batch" and decoded.sequence_id == 7 and decoded.step == 3
    assert decoded.attrs["groups"] == (1, 2)
    assert math.isnan(decoded.attrs["loss"])
    assert decoded.source_id == "controller" and decoded.run_id == "r"


def test_lines_omit_run_attempt_and_source() -> None:
    record = json.loads(event_line(_event()))
    assert not {"run_id", "attempt_id", "source_id"} & set(record)
    assert "start_ns" not in record


def test_compatibility_rules() -> None:
    assert accepts_schema(SCHEMA_VERSION)
    assert not accepts_schema(SCHEMA_VERSION + 1)
    assert not accepts_schema("1")  # type: ignore[arg-type]
    header = json.loads(header_line("r", 0, "controller"))
    record = json.loads(event_line(_event()))
    record["schema_version"] = SCHEMA_VERSION + 1
    with pytest.raises(ValueError):
        decode_event(record, header)
