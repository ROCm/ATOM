# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reader crash tolerance and Perfetto flow binding."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from pathlib import Path

from atomrl.insight.api.artifacts import TraceArtifact
from atomrl.insight.api.dataset import Annotation, KernelInterval
from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.registry import builtin_registry
from atomrl.insight.core.schema import event_line
from atomrl.insight.plugins.readers.jsonl import JsonlReader
from atomrl.insight.plugins.readers.rtl import RtlReader

from .test_offline_analysis import dataset
from .test_offline_data import event, write_events


def test_truncated_multibyte_final_line_is_counted_not_raised(tmp_path: Path) -> None:
    first, second = event(1, "step", step=0), event(3, "step", step=1)
    write_events(tmp_path, [first])
    path = tmp_path / "events.controller.jsonl"
    with path.open("ab") as stream:
        stream.write(b'{"bad":"\xff\xfe"}\n')  # a corrupt middle line
    with path.open("a", encoding="utf-8") as stream:
        stream.write(event_line(second) + "\n")
    with path.open("ab") as stream:
        stream.write('{"name":"é'.encode()[:-1])  # cut inside a UTF-8 sequence
    reader = JsonlReader({})
    assert list(reader.read(tmp_path)) == [first, second]
    assert reader.diagnostics[0]["truncated_final_line"] == 1
    assert reader.diagnostics[0]["invalid_records"] == 1


def rpd(path: Path, rows, op_type: bool = False) -> TraceArtifact:
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE rocpd_string(id INTEGER, string TEXT);"
        "CREATE TABLE rocpd_op(gpuId INTEGER,start INTEGER,end INTEGER,"
        "description_id INTEGER" + (",opType_id INTEGER" if op_type else "") + ");"
    )
    connection.executemany(
        "INSERT INTO rocpd_string VALUES(?,?)",
        [(1, "gemm"), (2, "rl.stage.gen"), (3, "UserMarker"), (4, "KernelExecution")],
    )
    marks = "?,?,?,?,?" if op_type else "?,?,?,?"
    connection.executemany(f"INSERT INTO rocpd_op VALUES({marks})", rows)
    connection.commit()
    connection.close()
    return TraceArtifact(path.name, "rtl")


def test_null_gpu_id_row_is_skipped_with_diagnostic(tmp_path: Path) -> None:
    artifact = rpd(
        tmp_path / "trace.db", [(None, 1, 2, 1), (0, 10, 20, 1), (-1, 5, 30, 2)]
    )
    reader = RtlReader({"attempt_dir": str(tmp_path)})
    records = list(reader.read(artifact))
    assert [type(r) for r in records] == [Annotation, KernelInterval]
    invalid = [d for d in reader.diagnostics if d["reason"] == "invalid_trace_interval"]
    assert invalid == [
        {"artifact": "trace.db", "reason": "invalid_trace_interval", "rows": 1}
    ]


def test_user_marker_is_recognized_by_op_type(tmp_path: Path) -> None:
    artifact = rpd(
        tmp_path / "trace.db",
        [(0, 5, 30, 2, 3), (0, 10, 20, 1, 4), (-1, 1, 2, 1, 4)],
        op_type=True,
    )
    records = list(RtlReader({"attempt_dir": str(tmp_path)}).read(artifact))
    assert [(type(r), r.name) for r in records] == [
        (Annotation, "rl.stage.gen"),
        (KernelInterval, "gemm"),
    ]


def test_failing_artifact_yields_no_partial_records(tmp_path: Path) -> None:
    artifact = rpd(tmp_path / "trace.db", [(0, 10, 20, 1)])

    class Corrupt(RtlReader):
        def _records(self, connection, artifact):
            yield KernelInterval("gemm", "s", 0, 10, 20, "mono")
            raise sqlite3.DatabaseError("database disk image is malformed")

    reader = Corrupt({"attempt_dir": str(tmp_path)})
    assert list(reader.read(artifact)) == []
    assert reader.diagnostics[-1]["reason"] == "trace_unavailable"


def at(record, seconds: float):
    return dataclasses.replace(record, wall_time_ns=int(seconds * 1e9))


def group(seq, group_id, start, end, version):
    return at(
        event(
            seq,
            "group",
            group_id=group_id,
            replica=0,
            submitted_wall_ns=int(start * 1e9),
            finished_wall_ns=int(end * 1e9),
            start_version=version,
        ),
        end,
    )


def timeline(tmp_path: Path, records) -> list[dict]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    builtin_registry().create("reporter", "perfetto", {}).render(
        ReportContext([dataset(records)], {}), tmp_path
    )
    return json.loads((tmp_path / "timeline.json").read_text())["traceEvents"]


def flow_run():
    """Group 0 feeds two batches, batch 0 takes two groups, one sync."""
    return [
        group(0, 0, 0.1, 1.0, 0),
        group(1, 1, 0.2, 1.5, 0),
        at(event(2, "batch", batch_id=0, group_ids=[0, 1]), 2.0),
        at(event(3, "batch", batch_id=1, group_ids=[0]), 2.5),
        at(
            event(4, "update", "started", update_id=0, batch_id=0, policy_version=0),
            3.0,
        ),
        at(
            event(5, "update", "completed", update_id=0, batch_id=0, policy_version=1),
            3.5,
        ),
        at(
            event(
                6,
                "weight_sync",
                "completed",
                sync_id=0,
                activated_version=1,
                duration_s=0.5,
            ),
            4.5,
        ),
        group(7, 2, 4.2, 6.0, 1),
    ]


def test_flows_bind_to_slices_with_unique_ids(tmp_path: Path) -> None:
    trace = timeline(tmp_path, flow_run())
    flows = [e for e in trace if e["ph"] in ("s", "f", "t")]
    slices = [e for e in trace if e["ph"] == "X"]
    ids = {}
    for flow in flows:
        assert any(
            s["pid"] == flow["pid"]
            and s["tid"] == flow["tid"]
            and s["ts"] - 1e-9 <= flow["ts"] <= s["ts"] + s["dur"] + 1e-9
            for s in slices
        ), flow
        ids.setdefault(flow["id"], []).append(flow)
    assert all(sorted(f["ph"] for f in pair) == ["f", "s"] for pair in ids.values())
    assert all(f.get("bp") == "e" for f in flows if f["ph"] == "f")
    names = sorted(pair[0]["name"] for pair in ids.values())
    assert names == [
        "batch-update",
        "group-batch",
        "group-batch",
        "group-batch",
        "sync-activated-version",
        "update-sync",
    ]
    assert not any(e["ph"] == "i" and e["name"].startswith("batch/") for e in trace)


def test_sync_activation_arrow_is_never_zero_length(tmp_path: Path) -> None:
    trace = timeline(tmp_path, flow_run())
    pair = [e for e in trace if e["name"] == "sync-activated-version"]
    start = next(e for e in pair if e["ph"] == "s")
    end = next(e for e in pair if e["ph"] == "f")
    assert end["ts"] > start["ts"]
    assert end["ts"] == 4.2e6
    # Without a group on the activated version the arrow is dropped.
    trace = timeline(tmp_path / "none", flow_run()[:-1])
    assert not any(e["name"] == "sync-activated-version" for e in trace)
