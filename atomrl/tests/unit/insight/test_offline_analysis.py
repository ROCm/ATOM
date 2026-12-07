# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Hand-calculated analysis contracts and CLI integration, without GPUs."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from atomrl.insight.api.analysis import AnalysisResult, CompareOptions, DataRequirements
from atomrl.insight.api.dataset import KernelInterval
from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.cli import main
from atomrl.insight.core.alignment import remote_to_controller
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.clock import OffsetEstimate
from atomrl.insight.core.comparison_runner import compare_runs
from atomrl.insight.core.dataset_builder import IndexedDataset, Window
from atomrl.insight.core.registry import PluginRegistry, builtin_registry
from atomrl.insight.core.report_model import build_report_model
from atomrl.insight.core.status import inspect_status
from atomrl.insight.plugins.analyzers.pipeline.rollout import Rollout
from atomrl.insight.plugins.analyzers.pipeline.staleness import Staleness
from atomrl.insight.plugins.analyzers.pipeline.token_flow import TokenFlow
from atomrl.insight.plugins.analyzers.quality.learning import Learning

from .test_offline_data import event, write_events


def dataset(records, window=(0, 10), manifest=None):
    """Ten seconds, two physical GPUs shared by learner and rollout."""
    sources = {"controller": {"host": "h", "boot_id": "boot"}}
    for role in ("actor", "rollout"):
        sources[role] = {
            "host": "h",
            "boot_id": "boot",
            "role": role,
            "gpus": [{"index": i, "uuid": f"GPU-{i}"} for i in range(2)],
        }
    data = IndexedDataset(
        Path("."),
        {"run_id": "test", "attempt_id": 0, "sources": sources, **(manifest or {})},
        {"state": "complete"},
        records,
    )
    data.window = Window(int(window[0] * 1e9), int(window[1] * 1e9))
    return data


def value(results, analyzer, name):
    return results[analyzer].values["metrics"][name]["value"]


def ten_second_run():
    """600 consumed / 450 admitted; 400 committed; 300 first published."""
    records = [
        event(0, "run", "started"),
        event(
            1, "rollout_round", "round", step=0, tokens_generated=1000, tokens_kept=800
        ),
        event(2, "rollout_round", "trim", step=0, tokens_truncated=200),
    ]
    for i, tokens in enumerate((300, 100, 50)):
        batch = event(
            3 + i,
            "batch",
            step=i,
            batch_id=i,
            response_tokens=(400, 150, 50)[i],
            admitted_tokens=tokens,
        )
        start = dataclasses.replace(
            event(
                10 + i,
                "update",
                "started",
                step=i,
                update_id=i,
                batch_id=i,
                policy_version=i,
            ),
            wall_time_ns=batch.wall_time_ns + 100,
        )
        records.extend([batch, start])
        if i < 2:
            records.append(
                dataclasses.replace(
                    event(
                        20 + i,
                        "update",
                        "completed",
                        step=i,
                        update_id=i,
                        batch_id=i,
                        policy_version=i + 1,
                    ),
                    wall_time_ns=batch.wall_time_ns + 200,
                )
            )
    records.append(event(8, "weight_sync", "completed", activated_version=1, sync_id=0))
    records.append(event(9, "weight_sync", "started", policy_version=2, sync_id=1))
    records.append(
        dataclasses.replace(
            event(30, "step", step=0, metrics={"timing_s/step": 10}),
            wall_time_ns=9_999_999_999,
        )
    )
    return dataset(records)


def test_admitted_committed_published_and_colocation():
    results = run_analysis(ten_second_run(), builtin_registry(), ["goodput"])
    assert value(results, "token_flow", "rl.token.admitted") == 450
    assert value(results, "token_flow", "rl.token.masked") == 150
    assert value(results, "goodput", "rl.token.admitted_goodput") == 45
    assert value(results, "goodput", "rl.token.committed_goodput") == 40
    assert value(results, "goodput", "rl.token.published_goodput") == 30
    assert value(results, "goodput", "rl.allocated.gpu_hours") == pytest.approx(
        20 / 3600
    )
    assert value(results, "goodput", "rl.token.published_per_gpu_hour") == 54000


def test_publication_is_assigned_to_sync_window():
    data = ten_second_run()
    data.window = Window(7_000_000_000, 10_000_000_000)
    results = run_analysis(data, builtin_registry(), ["goodput"])
    assert value(results, "goodput", "rl.token.committed") == 0
    assert value(results, "goodput", "rl.token.published") == 300


def test_staleness_group_and_response_token_weights_differ():
    data = dataset(
        [
            event(1, "group", group_id=1, start_version=10, finish_version=10),
            event(2, "group", group_id=2, start_version=0, finish_version=2),
            event(
                3,
                "batch",
                step=10,
                batch_id=0,
                group_ids=[1, 2],
                group_response_tokens=[100, 10],
            ),
        ]
    )
    results = {"staleness": Staleness({}).analyze(data, {})}
    assert value(results, "staleness", "rl.staleness.s_max_mean") == 5
    assert value(
        results, "staleness", "rl.staleness.s_max_token_mean"
    ) == pytest.approx(100 / 110)
    assert value(
        results, "staleness", "rl.staleness.s_min_token_mean"
    ) == pytest.approx(80 / 110)


def test_async_consuming_previous_window_never_reports_two_hundred_percent_yield():
    data = dataset(
        [
            event(
                1,
                "group",
                group_id=1,
                submitted_wall_ns=0,
                response_tokens=200,
                kept=True,
            ),
            event(
                3,
                "group",
                group_id=2,
                submitted_wall_ns=2_000_000_000,
                response_tokens=100,
                kept=True,
            ),
            event(
                4,
                "batch",
                batch_id=0,
                group_ids=[1],
                group_response_tokens=[200],
                group_admitted_tokens=[200],
                response_tokens=200,
                admitted_tokens=200,
            ),
            event(
                8,
                "batch",
                batch_id=1,
                group_ids=[2],
                group_response_tokens=[100],
                group_admitted_tokens=[80],
                response_tokens=100,
                admitted_tokens=80,
            ),
        ],
        window=(2, 6),
    )
    output = TokenFlow({}).analyze(data, {})
    assert output.values["metrics"]["rl.token.generated"]["value"] == 100
    assert output.values["metrics"]["rl.token.consumed"]["value"] == 200
    assert output.values["metrics"]["rl.token.cohort_yield"]["value"] == 0.8


def test_partial_group_consumption_is_pending():
    data = dataset(
        [
            event(
                1,
                "group",
                group_id=0,
                submitted_wall_ns=0,
                response_tokens=100,
                kept=True,
            ),
            event(
                2,
                "batch",
                batch_id=0,
                group_ids=[0],
                group_response_tokens=[40],
                group_admitted_tokens=[30],
                admitted_tokens=30,
                response_tokens=40,
            ),
        ]
    )
    output = TokenFlow({}).analyze(data, {})
    assert output.values["details"]["cohort"]["pending"] == 1
    assert output.values["metrics"]["rl.token.cohort_yield"]["value"] is None


def test_drift_inverts_remote_domain():
    estimates = [
        OffsetEstimate(0, 100, 0),
        OffsetEstimate(10_000_000, 200, 10_000_000_000),
    ]
    assert remote_to_controller(5_005_000_000, estimates) == (5_000_000_000, 200, False)
    assert remote_to_controller(11_010_000_000, estimates) == (
        11_000_000_000,
        200,
        True,
    )


def test_engine_reset_and_long_gap_do_not_invent_capacity():
    records = []
    for seq, stamp, instance, reset, delta in (
        (0, 0, "a", False, None),
        (1, 1, "a", False, 10),
        (2, 2, "b", True, 100),
        (3, 9, "b", False, 90),
    ):
        records.append(
            dataclasses.replace(
                event(
                    seq,
                    "engine",
                    "poll",
                    replica=0,
                    instance=instance,
                    resolution_s=1,
                    gauges={
                        "requests_running": 1,
                        "requests_waiting": 0,
                        "kv_cache_usage": 0.2,
                    },
                    deltas={} if delta is None else {"generation_tokens": delta},
                    reset=reset,
                ),
                wall_time_ns=stamp * 1_000_000_000,
            )
        )
    output = Rollout({}).analyze(dataset(records), {})
    row = output.values["tables"]["rollout_replicas"][0]
    assert row["counter_tokens"] == 10
    assert row["observed_s"] == 1
    assert row["metrics"]["capacity_utilization"]["value"] is None
    assert row["metrics"]["activity"]["value"] == 1
    assert output.status == "partial"


def test_quality_smoothing_sparse_points_and_censoring():
    data = dataset(
        [
            event(1, "step", step=0, metrics={"val/accuracy": 0.2}),
            event(2, "step", step=1, metrics={}),
            event(3, "step", step=2, metrics={"val/accuracy": 0.6}),
            event(4, "step", step=3, metrics={"val/accuracy": 0.8}),
        ]
    )
    output = Learning(
        {"metric": "val/accuracy", "target": 0.5, "smoothing": 2}
    ).analyze(data, {})
    assert output.values["metrics"]["rl.quality.time_to_target"]["value"] == 4
    output = Learning(
        {"metric": "val/accuracy", "target": 0.9, "smoothing": 2}
    ).analyze(data, {})
    assert output.values["metrics"]["rl.quality.time_to_target"]["value"] is None
    assert output.values["details"]["censored"] is True
    assert output.values["details"]["observation_s"] == 10


def test_overlapping_kernels_are_unioned_and_split_across_stages():
    data = dataset(
        [
            dataclasses.replace(
                event(1, "span", "rl.stage.gen"),
                start_ns=0,
                end_ns=5_000_000_000,
                clock="wall",
            ),
            dataclasses.replace(
                event(2, "span", "rl.stage.update_actor"),
                start_ns=5_000_000_000,
                end_ns=10_000_000_000,
                clock="wall",
            ),
        ],
        manifest={"artifacts": [{"producer": "rtl"}]},
    )
    data._kernels = [
        KernelInterval("gemm", "controller", 0, 0, 7_000_000_000, "wall"),
        KernelInterval("rccl", "controller", 0, 4_000_000_000, 10_000_000_000, "wall"),
    ]
    output = run_analysis(data, builtin_registry(), ["kernels"])["kernels"]
    row = output.values["tables"]["gpu_devices"][0]
    assert row["observed_busy_ratio"] == 1
    assert row["overlap_s"] == 3
    assert row["exposed_communication_s"] == 3
    assert row["idle_s"] is None
    assert [r["observed_busy_s"] for r in output.values["tables"]["gpu_stages"]] == [
        5,
        5,
    ]


def test_dag_executes_shared_dependency_once_and_detects_cycles():
    registry = PluginRegistry()
    calls = []

    class Fake:
        def __init__(self, name, deps=()):
            self.name, self.deps = name, deps

        def requirements(self):
            return DataRequirements(analyzers=self.deps)

        def analyze(self, dataset, upstream):
            calls.append(self.name)
            return AnalysisResult(self.name, "ok")

    registry.register("analyzer", "shared", lambda _: Fake("shared"))
    registry.register("analyzer", "a", lambda _: Fake("a", ("shared",)))
    registry.register("analyzer", "b", lambda _: Fake("b", ("shared",)))
    run_analysis(dataset([]), registry, ["a", "b"])
    assert calls == ["shared", "a", "b"]
    registry.register("analyzer", "cycle", lambda _: Fake("cycle", ("cycle",)))
    with pytest.raises(ValueError, match="cycle"):
        run_analysis(dataset([]), registry, ["cycle"])


def test_status_stale_remote_is_unknown_not_failed():
    data = ten_second_run()
    data.health = {
        "state": "running",
        "updated_wall_ns": 0,
        "stage_in_progress": {"name": "update_actor", "started_wall_ns": 0},
    }
    output = inspect_status(data, now_ns=1000_000_000_000)
    assert output["state"] == "unknown"
    data.health["updated_wall_ns"] = 1000_000_000_000
    assert inspect_status(data, now_ns=1000_000_000_000)["state"] == "suspected_stalled"


def test_compare_preserves_windows_until_budget_is_requested():
    a, b = ten_second_run(), ten_second_run()
    b.window = Window(0, 20_000_000_000)
    selected, output = compare_runs([a, b], builtin_registry(), CompareOptions())
    assert selected[1].window.end_ns == 20_000_000_000
    assert output.values["details"]["warnings"]
    selected, output = compare_runs(
        [a, b], builtin_registry(), CompareOptions(mode="wall", budget=5)
    )
    assert [d.window.wall_time_s for d in selected] == [5, 5]
    selected, output = compare_runs(
        [a, b], builtin_registry(), CompareOptions(mode="tokens", budget=350)
    )
    assert output.values["tables"]["runs"][0]["budget"]["actual"] == 300
    assert selected[0].window.end_ns == 3_000_000_001


def test_cli_report_timeline_status_and_strict(tmp_path, capsys):
    source, out = tmp_path / "input", tmp_path / "output"
    write_events(source, list(ten_second_run().records))
    assert main(["report", str(source), "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["summary_schema_version"] == 1
    assert "## L2 Pipeline" in (out / "report.md").read_text(encoding="utf-8")
    assert main(["report", str(source), "--out-dir", str(out), "--strict"]) == 1
    assert main(["timeline", str(source), "-o", str(out / "timeline.json")]) == 0
    timeline = json.loads((out / "timeline.json").read_text())
    assert any(e["ph"] == "s" for e in timeline["traceEvents"])
    assert main(["status", str(source)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "complete"
    assert (
        main(["report", str(source), "--analyzers", "typo", "--out-dir", str(out)]) == 2
    )


def test_summary_rejects_metric_collisions():
    data = ten_second_run()
    outputs = {
        name: AnalysisResult(
            name, "ok", {"metrics": {"same": {"value": 1, "status": "ok"}}}
        )
        for name in ("a", "b")
    }
    with pytest.raises(ValueError, match="duplicate"):
        build_report_model(ReportContext([data], outputs))
