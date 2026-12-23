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


def enclosing(trace, flow):
    """The slice Perfetto binds a flow endpoint to: the innermost on its track."""
    around = [
        s
        for s in trace
        if s["ph"] == "X"
        and (s["pid"], s["tid"]) == (flow["pid"], flow["tid"])
        and s["ts"] <= flow["ts"] < s["ts"] + s["dur"]
    ]
    return min(around, key=lambda s: s["dur"])


def bound_flows(trace, kind):
    """(source args, target args) of every arrow of a kind, as Perfetto binds it."""
    pairs = {}
    for flow in trace:
        if flow["ph"] in ("s", "f") and flow["name"] == kind:
            pairs.setdefault(flow["id"], {})[flow["ph"]] = enclosing(trace, flow)
    return [(pair["s"]["args"], pair["f"]["args"]) for pair in pairs.values()]


def assert_tracks_are_stacks(trace) -> None:
    """Slices of one track nest or are apart; Perfetto can't draw anything else."""
    tracks = {}
    for item in trace:
        if item["ph"] == "X":
            tracks.setdefault((item["pid"], item["tid"]), []).append(item)
    for items in tracks.values():
        items.sort(key=lambda s: (s["ts"], -s["dur"]))
        for i, outer in enumerate(items):
            end = outer["ts"] + outer["dur"]
            for inner in items[i + 1 :]:
                if inner["ts"] >= end:
                    break
                assert inner["ts"] + inner["dur"] <= end, (outer, inner)


def concurrent_run():
    """Six groups in flight at once on two replicas; each batch takes three."""
    records = [
        dataclasses.replace(
            group(i, i, 0.1 * i + 0.1, 2.0 + (0.3 * i) % 1, 0),
            attrs={
                **group(i, i, 0.1 * i + 0.1, 2.0 + (0.3 * i) % 1, 0).attrs,
                "replica": i % 2,
                "kept": i != 5,
            },
        )
        for i in range(6)
    ]
    records += [
        at(event(10, "batch", batch_id=0, group_ids=[0, 3, 4]), 3.5),
        at(event(11, "batch", batch_id=1, group_ids=[1, 2]), 3.6),
        at(
            event(12, "update", "started", update_id=0, batch_id=0, policy_version=0),
            4.0,
        ),
        at(
            event(13, "update", "completed", update_id=0, batch_id=0, policy_version=1),
            5.0,
        ),
        at(
            event(
                14,
                "weight_sync",
                "completed",
                sync_id=0,
                activated_version=1,
                duration_s=0.5,
            ),
            6.0,
        ),
        # Still running on the old version when the new one is activated.
        group(15, 6, 3.0, 8.0, 0),
        group(16, 7, 5.8, 7.0, 1),
        group(17, 8, 5.9, 7.5, 1),
    ]
    return records


def test_flows_bind_to_the_identities_they_link(tmp_path: Path) -> None:
    trace = timeline(tmp_path, concurrent_run())
    assert_tracks_are_stacks(trace)
    consumed = sorted(
        (source["group_id"], target["batch_id"])
        for source, target in bound_flows(trace, "group-batch")
    )
    assert consumed == [(0, 0), (1, 1), (2, 1), (3, 0), (4, 0)]
    ((source, target),) = bound_flows(trace, "sync-activated-version")
    assert (source["activated_version"], target["start_version"]) == (1, 1)
    assert target["group_id"] == 7
    ((source, target),) = bound_flows(trace, "batch-update")
    assert (source["batch_id"], target["update_id"]) == (0, 0)
    ((source, target),) = bound_flows(trace, "update-sync")
    assert (source["update_id"], target["sync_id"]) == (0, 0)


def test_engine_pause_does_not_share_the_stages_track(tmp_path: Path) -> None:
    def span(seq, name, start, end):
        return dataclasses.replace(
            at(event(seq, "span", name, step=0), end),
            start_ns=int(start * 1e9),
            end_ns=int(end * 1e9),
            clock="wall",
        )

    # The pause starts before the weight load and ends after it began.
    trace = timeline(
        tmp_path,
        [
            span(1, "rl.sync.pause", 1.0, 3.0),
            span(2, "rl.stage.update_weights", 2.0, 4.0),
        ],
    )
    assert_tracks_are_stacks(trace)


def snapshot(seq, seconds, replica, running, **attrs):
    return at(
        event(
            seq,
            "engine",
            "poll",
            replica=replica,
            gauges={"requests_running": running, "kv_cache_usage": float("nan")},
            counters={"preemptions": 0},
            **attrs,
        ),
        seconds,
    )


def test_engine_counters_are_per_replica_at_the_servers_read_time(
    tmp_path: Path,
) -> None:
    host = {"host": "h", "boot_id": "boot"}
    sources = {
        "controller": host,
        "rollout-r0": {**host, "role": "rollout", "replica": 0},
    }
    records = [
        # Recorded two seconds after the server read it.
        snapshot(1, 4.0, 0, 5, read_wall_ns=2_000_000_000),
        # No aligned read time: drawn when it was recorded.
        snapshot(2, 4.0, 1, 7, read_wall_ns=None),
    ]
    builtin_registry().create("reporter", "perfetto", {}).render(
        ReportContext([dataset(records, manifest={"sources": sources})], {}), tmp_path
    )
    document = json.loads((tmp_path / "timeline.json").read_text())
    counters = {
        e["name"]: (e["ts"], e["args"])
        for e in document["traceEvents"]
        if e["ph"] == "C"
    }
    # A non-finite sample is dropped: a counter value must be a number.
    assert counters == {
        "engine/replica-0": (2e6, {"requests_running": 5, "preemptions": 0}),
        "engine/replica-1": (4e6, {"requests_running": 7, "preemptions": 0}),
    }
    assert document["metadata"]["engine_snapshots_at_recording_time"] == 1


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


def test_timeline_keeps_nonfinite_metrics_as_strings(tmp_path: Path) -> None:
    # P1 keeps NaN/Inf step metrics; strict JSON can't encode them.
    records = flow_run() + [
        at(
            event(
                8,
                "step",
                step=0,
                metrics={"actor/grad_norm": float("nan"), "x": float("inf")},
            ),
            5.0,
        )
    ]
    trace = timeline(tmp_path, records)
    step = next(e for e in trace if e["name"] == "step")
    assert step["args"]["metrics"] == {"actor/grad_norm": "nan", "x": "inf"}


def test_groups_in_flight_counter_is_drawn(tmp_path: Path) -> None:
    records = flow_run() + [
        at(
            event(
                8,
                "rollout_state",
                "submitting",
                groups_in_flight=3,
                groups_queued=1,
                tokens_queued=40,
            ),
            1.0,
        )
    ]
    trace = timeline(tmp_path, records)
    counter = next(e for e in trace if e["ph"] == "C" and e["name"] == "rollout_state")
    assert counter["args"] == {
        "groups_in_flight": 3,
        "groups_queued": 1,
        "tokens_queued": 40,
    }


def test_timeline_tracks_are_grouped_into_layered_processes(tmp_path: Path) -> None:
    trace = timeline(tmp_path, flow_run())
    processes = {
        e["pid"]: e["args"]["name"] for e in trace if e["name"] == "process_name"
    }
    threads = {e["args"]["name"]: e["pid"] for e in trace if e["name"] == "thread_name"}
    assert processes[threads["controller/batch"]] == "1 RL controller"
    assert processes[threads["controller/update"]] == "2 learner"
    assert processes[threads["rollout/0/groups/0"]] == "3 rollout groups"
    assert processes[threads["controller/weight_sync"]] == "4 weight sync"
    assert processes[threads["controller/versions"]] == "5 active policy"
    order = {
        e["pid"]: e["args"]["sort_index"]
        for e in trace
        if e["name"] == "process_sort_index"
    }
    assert sorted(processes.values()) == [
        processes[p] for p in sorted(processes, key=order.get)
    ]
    # Every slice and flow sits in a named process.
    assert all(
        e["pid"] in processes for e in trace if e["ph"] in ("X", "C", "s", "f", "i")
    )
