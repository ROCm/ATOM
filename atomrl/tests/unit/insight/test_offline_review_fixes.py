# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Review findings on ROCm/ATOM#4287: timeline, sync outcomes, pools, HTML, CLI."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from atomrl.insight import cli
from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.report_model import build_report_model
from atomrl.insight.plugins.analyzers.communication.weight_sync import WeightSync
from atomrl.insight.plugins.reporters.html import render_html

from .test_offline_analysis import dataset, ten_second_run
from .test_offline_data import event, write_events
from .test_offline_readers_timeline import flow_run, timeline


def at(record, seconds: float):
    return dataclasses.replace(record, wall_time_ns=int(seconds * 1e9))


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
    assert processes[threads["rollout/0/groups"]] == "3 rollout groups"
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


def test_started_sync_without_completion_is_unfinished() -> None:
    records = [
        event(1, "weight_sync", "started", sync_id=0, sync_retry=0),
        event(2, "weight_sync", "completed", sync_id=0, sync_retry=0, duration_s=1.0),
        event(3, "weight_sync", "started", sync_id=1, sync_retry=0),
    ]
    output = WeightSync({}).analyze(dataset(records), {})
    assert output.values["details"]["outcomes"] == {
        "completed": 1,
        "failed": 0,
        "unfinished": 1,
    }
    assert output.values["metrics"]["rl.sync.unfinished"]["value"] == 1
    assert output.values["metrics"]["rl.sync.attempts"]["value"] == 2


def test_pools_count_fused_learner_and_real_replicas() -> None:
    data = ten_second_run()
    sources = {
        "controller": {"host": "node-a", "boot_id": "a"},
        "actor+ref": {
            "host": "node-a",
            "boot_id": "a",
            "role": "actor+ref",
            "gpus": [{"index": i, "uuid": f"GPU-{i}"} for i in range(2)],
        },
    }
    # One TP8 replica: eight workers, one rollout source.
    sources["rollout-r0"] = {
        "host": "node-b",
        "boot_id": "b",
        "role": "rollout",
        "replica": 0,
        "gpus": [{"index": i, "uuid": f"GPU-r{i}"} for i in range(8)],
    }
    data.manifest = {
        **data.manifest,
        "sources": sources,
        "config": {"snapshot": {"controller.ray.rollout.num_workers": 8}},
    }
    model = build_report_model(ReportContext([data], {}))
    pools = model["header"]["pools"]
    assert pools["learner_gpus"] == 2
    assert pools["rollout_gpus"] == 8
    assert pools["rollout_replicas"] == 1
    assert pools["nodes"] == 2
    assert pools["node_names"] == ["node-a", "node-b"]


def test_html_overview_is_readable_line_by_line() -> None:
    from .test_offline_report import synthetic_results

    data = ten_second_run()
    page = render_html(build_report_model(ReportContext([data], synthetic_results())))
    overview = page.split('<section id="overview">', 1)[1].split("</section>", 1)[0]
    # Model and nodes; top-1 named inside the bar; one row per stage with
    # seconds per step and share; only the primary finding; coverage rows.
    assert "<dt>model</dt>" in overview and "<dt>nodes</dt>" in overview
    assert '<span class="in-bar">top-1 wait_rollout 60.0%</span>' in overview
    stages = overview.split('<table class="stages">', 1)[1].split("</table>", 1)[0]
    first = stages.split("<tbody>", 1)[1].split("</tr>", 1)[0]
    assert "wait_rollout" in first and ">30 s<" in first and ">60.0%<" in first
    assert "finding secondary" not in overview and "SECONDARY" not in overview
    primary = overview.split('<div class="finding primary">', 1)[1]
    assert primary.split("</div></div>", 1)[0].count("<div") >= 2
    assert "<td>RL events captured</td>" in overview
    assert "<td>MORI RAS</td>" in overview
    assert "timeline.json" in overview
    assert "font:18px" in page


def test_cli_report_writes_timeline_and_rejects_comparison(tmp_path: Path) -> None:
    source = tmp_path / "attempt"
    write_events(source, list(ten_second_run().records))
    assert cli.main(["report", str(source)]) == 0
    trace = json.loads((source / "report" / "timeline.json").read_text())
    assert trace["traceEvents"]
    assert cli.main(["report", str(source), "--analyzers", "comparison"]) == 2
