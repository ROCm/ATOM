# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Offline integrity, lifecycle ancestry, and real SQLite WAL recovery."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from atomrl.insight.api.artifacts import TraceArtifact
from atomrl.insight.api.events import InsightEvent
from atomrl.insight.core.correlation import correlate
from atomrl.insight.core.dataset_builder import build_dataset
from atomrl.insight.core.intervals import duration, intersection
from atomrl.insight.core.registry import builtin_registry
from atomrl.insight.core.schema import event_line, header_line
from atomrl.insight.plugins.readers.jsonl import JsonlReader
from atomrl.insight.plugins.readers.rtl import RtlReader


def event(
    sequence: int, kind: str, name: str = "", step: int | None = None, **attrs
) -> InsightEvent:
    """A deterministic v1 source record."""
    return InsightEvent(
        1,
        kind,
        name,
        "test",
        0,
        "controller",
        sequence,
        sequence * 1_000_000_000,
        sequence * 1_000_000_000,
        step,
        None,
        None,
        None,
        attrs,
    )


def write_events(directory: Path, events: list[InsightEvent], tail: str = "") -> None:
    """Write genuine P1 encoding, not an independent imitation of its schema."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "events.controller.jsonl").write_text(
        header_line("test", 0, "controller")
        + "\n"
        + "".join(event_line(e) + "\n" for e in events)
        + tail,
        encoding="utf-8",
    )
    (directory / "manifest.json").write_text(
        json.dumps({"run_id": "test", "attempt_id": 0}), encoding="utf-8"
    )
    (directory / "health.json").write_text('{"state":"complete"}', encoding="utf-8")


def test_reader_counts_gaps_unknown_duplicates_and_truncation(tmp_path: Path) -> None:
    first = event(1, "step", step=0, metrics={"timing_s/step": 1})
    write_events(tmp_path, [event(4, "future_kind"), first, first], '{"unfinished":')
    reader = JsonlReader({})
    assert list(reader.read(tmp_path)) == [first]
    assert reader.diagnostics[0]["sequence_gaps"] == 2
    assert reader.diagnostics[0]["unknown_kinds"] == 1
    assert reader.diagnostics[0]["duplicates"] == 1
    assert reader.diagnostics[0]["truncated_final_line"] == 1


def test_conflicting_sequence_fails(tmp_path: Path) -> None:
    write_events(tmp_path, [event(1, "step"), event(1, "batch")])
    with pytest.raises(ValueError, match="conflicting"):
        list(JsonlReader({}).read(tmp_path))


def test_nullable_p1_batch_fields_are_valid(tmp_path: Path) -> None:
    batch = event(
        0,
        "batch",
        batch_id=0,
        lengths=None,
        group_ids=[1, 2],
        group_response_tokens=[None, 12],
    )
    write_events(tmp_path, [batch])
    reader = JsonlReader({})
    records = list(reader.read(tmp_path))
    assert len(records) == 1
    assert records[0].attrs["lengths"] is None
    assert records[0].attrs["group_response_tokens"] == (None, 12)
    assert not reader.diagnostics


def test_newer_schema_is_not_silently_skipped(tmp_path: Path) -> None:
    write_events(tmp_path, [event(1, "step")])
    path = tmp_path / "events.controller.jsonl"
    path.write_text(
        path.read_text().replace('"schema_version":1', '"schema_version":2'),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="newer schema"):
        list(JsonlReader({}).read(tmp_path))


def test_manifest_identity_mismatch_fails(tmp_path: Path) -> None:
    write_events(tmp_path, [event(1, "step")])
    (tmp_path / "manifest.json").write_text('{"run_id":"another"}', encoding="utf-8")
    with pytest.raises(ValueError, match="identities"):
        build_dataset(tmp_path, builtin_registry())


def test_publishing_one_version_includes_all_ancestor_updates_once() -> None:
    events = []
    for index, tokens in enumerate((100, 200, 300)):
        events.extend(
            [
                event(index * 3, "batch", batch_id=index, admitted_tokens=tokens),
                event(
                    index * 3 + 1,
                    "update",
                    "started",
                    update_id=index,
                    batch_id=index,
                    policy_version=index,
                ),
                event(
                    index * 3 + 2,
                    "update",
                    "completed",
                    update_id=index,
                    batch_id=index,
                    policy_version=index + 1,
                ),
            ]
        )
    first_sync = event(10, "weight_sync", "completed", sync_id=0, activated_version=3)
    events += [
        first_sync,
        event(11, "weight_sync", "completed", sync_id=1, activated_version=3),
    ]
    links = correlate(events)
    assert set(links.published) == {0, 1, 2}
    assert all(sync is first_sync for sync in links.published.values())
    assert (
        sum(links.batches[key].attrs["admitted_tokens"] for key in links.published)
        == 600
    )


def test_failed_sync_does_not_uncommit_update() -> None:
    events = [
        event(1, "batch", batch_id=0, admitted_tokens=50),
        event(2, "update", "started", update_id=0, batch_id=0, policy_version=0),
        event(3, "update", "completed", update_id=0, batch_id=0, policy_version=1),
        event(4, "weight_sync", "started", sync_id=0, policy_version=1),
    ]
    links = correlate(events)
    assert 0 in links.updates
    assert not links.published


def test_intervals_do_not_double_count_concurrency() -> None:
    assert duration([(0, 7), (4, 10)]) == 10
    assert duration(intersection([(0, 7)], [(4, 10)])) == 3
    assert intersection([(0, 7)], [(5, 10)]) == [(5, 7)]


def test_rtl_recovers_committed_wal_without_changing_source(tmp_path: Path) -> None:
    database = tmp_path / "trace.db"
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA wal_autocheckpoint=0")
    connection.executescript(
        "CREATE TABLE rocpd_string(id INTEGER, string TEXT); CREATE TABLE rocpd_op(gpuId INTEGER,start INTEGER,end INTEGER,description_id INTEGER);"
    )
    connection.execute("INSERT INTO rocpd_string VALUES(1,'gemm')")
    connection.execute("INSERT INTO rocpd_op VALUES(0,10,20,1)")
    connection.commit()
    paths = [database, Path(str(database) + "-wal")]
    artifacts = []
    before = {}
    for path in paths:
        data = path.read_bytes()
        before[path] = data
        artifacts.append(
            TraceArtifact(
                path.name,
                "rtl",
                size_bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                metadata={
                    "finalized": False,
                    **({"sidecar_of": "trace.db"} if path != database else {}),
                },
            ).to_dict()
        )
    reader = RtlReader({"attempt_dir": str(tmp_path), "artifacts": artifacts})
    records = list(reader.read(TraceArtifact(**artifacts[0])))
    assert [(r.name, r.start_ns, r.end_ns) for r in records] == [("gemm", 10, 20)]
    assert all(path.read_bytes() == data for path, data in before.items())
    assert reader.diagnostics[-1]["reason"] == "trace_unfinalized"
    connection.close()


def test_rtl_rejects_escaping_artifact(tmp_path: Path) -> None:
    reader = RtlReader({"attempt_dir": str(tmp_path)})
    assert list(reader.read(TraceArtifact("../outside.db", "rtl"))) == []
    assert reader.diagnostics[0]["reason"] == "trace_unavailable"


def test_split_source_files_deduplicate_and_check_gaps_globally(tmp_path: Path) -> None:
    records = [event(i, "step", step=i) for i in range(4)]
    write_events(tmp_path, [records[0], records[2]])
    (tmp_path / "events.controller.rotated.jsonl").write_text(
        header_line("test", 0, "controller")
        + "\n"
        + "".join(
            event_line(item) + "\n" for item in [records[1], records[2], records[3]]
        ),
        encoding="utf-8",
    )
    reader = JsonlReader({})
    assert list(reader.read(tmp_path)) == records
    assert reader.diagnostics[0]["duplicates"] == 1
    assert reader.diagnostics[0]["sequence_gaps"] == 0


def test_ambiguous_version_is_quarantined_instead_of_publishing_first() -> None:
    records = []
    for key in (0, 1):
        records.extend(
            [
                event(key * 3, "batch", batch_id=key, admitted_tokens=100),
                event(
                    key * 3 + 1,
                    "update",
                    "started",
                    batch_id=key,
                    update_id=key,
                    policy_version=0,
                ),
                event(
                    key * 3 + 2,
                    "update",
                    "completed",
                    batch_id=key,
                    update_id=key,
                    policy_version=1,
                ),
            ]
        )
    records.append(event(7, "weight_sync", "completed", activated_version=1))
    links = correlate(records)
    assert links.published == {}
    assert any(item["reason"] == "ambiguous_version" for item in links.diagnostics)


def test_invalid_schema_boolean_is_not_version_one(tmp_path: Path) -> None:
    write_events(tmp_path, [event(0, "run")])
    path = tmp_path / "events.controller.jsonl"
    lines = path.read_text().splitlines()
    lines[0] = lines[0].replace('"schema_version":1', '"schema_version":true')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reader = JsonlReader({})
    assert list(reader.read(tmp_path)) == []
    assert reader.diagnostics[0]["reason"] == "invalid_header"
