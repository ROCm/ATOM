# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The JSONL sink: header, round trips and what a crash leaves behind."""

from __future__ import annotations

import json

import pytest
from atomrl.insight.api.context import RunContext
from atomrl.insight.api.events import KNOWN_KINDS, SCHEMA_VERSION, InsightEvent
from atomrl.insight.core.config import OptionError
from atomrl.insight.core.schema import HEADER_KEY, freeze_attrs, read_events_file
from atomrl.insight.plugins.sinks.jsonl import JsonlSink, events_file_name


def _event(seq: int, kind: str = "step", **attrs) -> InsightEvent:
    return InsightEvent(
        SCHEMA_VERSION,
        kind,
        "",
        "run",
        0,
        "controller",
        seq,
        100 + seq,
        50 + seq,
        seq,
        None,
        None,
        None,
        freeze_attrs(attrs),
    )


@pytest.fixture
def sink(tmp_path):
    sink = JsonlSink({"flush_interval_s": 1.0})
    sink.open(RunContext(run_id="run", attempt_id=0, attempt_dir=str(tmp_path)))
    yield sink
    sink.close()


def test_header_then_events(sink, tmp_path) -> None:
    sink.write_batch([_event(0, loss=1.0), _event(1, kind="batch", groups=[1, 2])])
    sink.flush()
    lines = (tmp_path / events_file_name("controller")).read_text().splitlines()
    header = json.loads(lines[0])
    assert header[HEADER_KEY] == 1 and header["source_id"] == "controller"
    assert [json.loads(line)["sequence_id"] for line in lines[1:]] == [0, 1]


def test_round_trip_through_the_reader(sink, tmp_path) -> None:
    sink.write_batch([_event(i, loss=float(i)) for i in range(5)])
    sink.close()
    events, stats = read_events_file(
        tmp_path / events_file_name("controller"), KNOWN_KINDS
    )
    assert [e.sequence_id for e in events] == list(range(5))
    assert events[3].attrs["loss"] == 3.0 and events[3].run_id == "run"
    assert not stats.truncated_final_line and stats.invalid_records == 0


def test_truncated_final_line_is_skipped_and_noted(sink, tmp_path) -> None:
    sink.write_batch([_event(0), _event(1)])
    sink.close()
    path = tmp_path / events_file_name("controller")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"schema_version":1,"kind":"step","seq')
    events, stats = read_events_file(path)
    assert len(events) == 2 and stats.truncated_final_line


def test_invalid_and_unknown_records_are_counted(sink, tmp_path) -> None:
    sink.write_batch([_event(0), _event(1, kind="future_kind")])
    sink.close()
    path = tmp_path / events_file_name("controller")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("not json\n")
    events, stats = read_events_file(path, KNOWN_KINDS)
    assert [e.sequence_id for e in events] == [0]
    assert stats.invalid_records == 1 and stats.unknown_kinds == {"future_kind": 1}


@pytest.mark.parametrize(
    "field",
    [
        '"sequence_id": 1e999',
        '"wall_time_ns": Infinity',
        '"monotonic_time_ns": NaN',
        '"sequence_id": 7.0',
        '"step": 1e999',
        '"start_ns": 1.5',
        '"end_ns": true',
    ],
)
def test_a_number_that_isnt_an_integer_is_counted_not_raised(
    sink, tmp_path, field
) -> None:
    sink.write_batch([_event(0)])
    sink.close()
    path = tmp_path / events_file_name("controller")
    record = {
        "schema_version": 1,
        "kind": "step",
        "sequence_id": 9,
        "wall_time_ns": 1,
        "monotonic_time_ns": 1,
    }
    name = field.split(":")[0].strip('"')
    record.pop(name, None)
    line = json.dumps(record)[:-1] + f", {field}}}\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.write(json.dumps({**record, name: 10, "sequence_id": 10}) + "\n")
    events, stats = read_events_file(path)
    assert [e.sequence_id for e in events] == [0, 10]
    assert stats.invalid_records == 1


def test_unknown_option_is_an_error() -> None:
    with pytest.raises(OptionError, match="unknown option"):
        JsonlSink({"path": "/tmp/x"})


def test_fsync_option(tmp_path) -> None:
    sink = JsonlSink({"fsync": True})
    sink.open(RunContext(run_id="run", attempt_id=0, attempt_dir=str(tmp_path)))
    sink.write_batch([_event(0)])
    sink.flush()
    sink.close()
    events, _ = read_events_file(tmp_path / events_file_name("controller"))
    assert len(events) == 1
