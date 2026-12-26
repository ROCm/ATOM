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
from atomrl.insight.api.dataset import Annotation, KernelInterval
from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.cli import main
from atomrl.insight.core.alignment import remote_to_controller
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.clock import OffsetEstimate
from atomrl.insight.core.comparison_runner import compare_runs
from atomrl.insight.core.dataset_builder import IndexedDataset, Window
from atomrl.insight.core.intervals import (
    IntervalMeasure,
    difference,
    exclusive_durations,
)
from atomrl.insight.core.registry import PluginRegistry, builtin_registry
from atomrl.insight.core.report_model import build_report_model
from atomrl.insight.core.status import inspect_status
from atomrl.insight.plugins.analyzers.pipeline.bottleneck import Bottleneck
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


def test_terminal_cohort_requires_lifecycle_evidence():
    data = ten_second_run()
    results = run_analysis(data, builtin_registry(), ["goodput"])
    assert value(results, "goodput", "rl.token.cohort_uncommitted") == 50
    assert value(results, "goodput", "rl.token.cohort_unpublished") == 100
    for missing in (("update", "weight_sync"), ("weight_sync",)):
        data = dataset(
            [
                record
                for record in ten_second_run().records
                if record.kind not in missing
            ]
        )
        results = run_analysis(data, builtin_registry(), ["goodput"])
        assert value(results, "goodput", "rl.token.cohort_unpublished") is None
        if "update" in missing:
            assert value(results, "goodput", "rl.token.cohort_uncommitted") is None


def test_cli_rejects_source_overwrite(tmp_path):
    write_events(tmp_path, [event(0, "run", "started"), event(1, "step", step=0)])
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert (
        main(
            ["timeline", str(tmp_path), "-o", str(tmp_path / "events.controller.jsonl")]
        )
        == 2
    )
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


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


def test_local_kernel_markers_override_controller_and_keep_unattributed():
    data = dataset(
        [
            dataclasses.replace(
                event(0, "span", "rl.stage.gen"),
                start_ns=0,
                end_ns=8_000_000_000,
                clock="wall",
            )
        ],
        manifest={"artifacts": [{"producer": "rtl"}]},
    )
    data._kernels = [KernelInterval("gemm", "controller", 0, 0, 10_000_000_000, "wall")]
    data._annotations = [
        Annotation(
            "rl.stage.update_actor", "controller", 4_000_000_000, 7_000_000_000, "wall"
        )
    ]
    output = run_analysis(data, builtin_registry(), ["kernels"])["kernels"]
    rows = {row["stage"]: row for row in output.values["tables"]["gpu_stages"]}
    assert rows["rl.stage.gen"]["observed_busy_s"] == 5
    assert rows["rl.stage.update_actor"]["observed_busy_s"] == 3
    assert rows["unattributed"]["observed_busy_s"] == 2
    assert difference([(0, 10), (15, 20)], [(2, 4), (3, 7), (9, 16)]) == [
        (0, 2),
        (7, 9),
        (16, 20),
    ]


def test_unaligned_trace_is_separate_and_update_span_is_retained(tmp_path):
    data = ten_second_run()
    data._annotations = [Annotation("remote stage", "unknown-worker", 100, 300, "mono")]
    builtin_registry().create("reporter", "perfetto", {}).render(
        ReportContext([data], {}), tmp_path
    )
    report = json.loads((tmp_path / "timeline.json").read_text())
    remote = next(
        item for item in report["traceEvents"] if item["name"] == "remote stage"
    )
    assert remote["pid"] != 1
    assert remote["dur"] == 0.2
    assert remote["args"]["alignment"] == "unavailable"
    assert any(
        item["name"] == "learner update" and item["ph"] == "X"
        for item in report["traceEvents"]
    )


def test_learning_invalid_histogram_and_maximum():
    data = dataset(
        [
            event(0, "step", metrics={"rollout_is_max": 2}),
            event(1, "step", metrics={"rollout_is_max": 8}),
            event(2, "batch", batch_id=0, lengths={"edges": ["bad"], "counts": [1, 1]}),
        ]
    )
    output = Learning({}).analyze(data, {})
    assert output.values["metrics"]["rl.learning.is_max"]["value"] == 8
    assert output.values["metrics"]["rl.learning.response_length_p50"]["value"] is None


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
        0,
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
    # The step outlives the next admission, whose tokens aren't in the budget.
    assert selected[0].window.end_ns == 4_000_000_000


def test_cli_report_timeline_status_and_strict(tmp_path, capsys):
    source, out = tmp_path / "input", tmp_path / "output"
    write_events(source, list(ten_second_run().records))
    assert main(["report", str(source), "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["summary_schema_version"] == 1
    assert "## L2 PIPELINE" in (out / "report.md").read_text(encoding="utf-8")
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


def test_histogram_quantiles_are_bounds_not_exact_samples():
    data = dataset(
        [
            event(
                0, "batch", batch_id=0, lengths={"edges": [10, 20], "counts": [2, 3, 5]}
            ),
            event(1, "step", step=0, metrics={"timing_s/step": 1}),
        ]
    )
    output = Learning({}).analyze(data, {})
    assert output.values["metrics"]["rl.learning.response_length_p50"]["value"] == {
        "lower": 11,
        "upper": 20,
    }
    assert output.values["metrics"]["rl.learning.response_length_p95"]["value"] == {
        "lower": 21,
        "upper": None,
    }
    assert (
        output.values["metrics"]["rl.learning.response_length_p95"]["status"]
        == "partial"
    )


def test_gpu_allocation_partition_conserves_physical_seconds():
    outputs = run_analysis(ten_second_run(), builtin_registry(), ["allocation"])
    rows = outputs["allocation"].values["tables"]["gpu_allocation"]
    assert len(rows) == 2
    assert sum(row["allocated_s"] for row in rows) == 20
    assert all(
        (row["observed_busy_s"] or 0) + row["unknown_s"] == row["allocated_s"]
        for row in rows
    )
    assert all(row["roles"] == ["actor", "rollout"] for row in rows)


def test_prefix_interval_measure_matches_integer_ground_truth():
    intervals = [(2, 9), (5, 12), (20, 30), (29, 40), (50, 51)]
    truth = {i for a, b in intervals for i in range(a, b)}
    measure = IntervalMeasure(intervals)
    for start in range(55):
        for end in range(start, 56):
            assert measure.within([(start, end)]) == len(truth & set(range(start, end)))


def test_analyzer_failure_does_not_hide_other_results():
    registry = PluginRegistry()

    class Broken:
        def requirements(self):
            return DataRequirements()

        def analyze(self, dataset, upstream):
            raise ArithmeticError("fixture fault")

    registry.register("analyzer", "broken", lambda _: Broken())
    registry.register("analyzer", "tokens", lambda _: TokenFlow({}))
    results = run_analysis(ten_second_run(), registry, ["broken", "tokens"])
    assert results["broken"].reason == "analyzer_error"
    assert results["tokens"].values["metrics"]["rl.token.admitted"]["value"] == 450


def test_exclusive_stages_leave_ambiguous_overlap_untracked():
    assert exclusive_durations({"a": [(0, 7)], "b": [(4, 10)]}) == ({"a": 4, "b": 3}, 3)
    data = dataset(
        [
            dataclasses.replace(
                event(1, "span", "rl.stage.gen"),
                start_ns=0,
                end_ns=7_000_000_000,
                clock="wall",
            ),
            dataclasses.replace(
                event(2, "span", "rl.stage.update_actor"),
                start_ns=4_000_000_000,
                end_ns=10_000_000_000,
                clock="wall",
            ),
            event(10, "step", step=0, metrics={"timing_s/step": 10}),
        ],
        window=(0, 11),
    )
    output = run_analysis(data, builtin_registry(), ["stage_timing"])["stage_timing"]
    assert output.values["details"]["untracked_s"] == 3
    assert output.values["details"]["stage_totals_s"] == {"gen": 4, "update_actor": 3}
    assert output.values["metrics"]["rl.step.duration"]["status"] == "partial"


def test_remote_event_clock_is_inverted_once_and_source_anchor_retained(tmp_path):
    clocks = [
        event(
            0, "clock", host="remote", offset_ns=0, uncertainty_ns=1, local_wall_ns=0
        ),
        event(
            10,
            "clock",
            host="remote",
            offset_ns=10_000_000,
            uncertainty_ns=2,
            local_wall_ns=10_000_000_000,
        ),
    ]
    remote = dataclasses.replace(
        event(1, "span", "rl.stage.remote"),
        source_id="worker",
        wall_time_ns=5_005_000_000,
        start_ns=4_004_000_000,
        end_ns=5_005_000_000,
        clock="wall",
    )
    data = dataset(
        clocks + [remote],
        manifest={"sources": {"worker": {"host": "remote", "boot_id": "remote-boot"}}},
    )
    span = data.events("span")[0]
    assert span.wall_time_ns == 5_000_000_000
    assert span.start_ns == 4_000_000_000
    builtin_registry().create("reporter", "perfetto", {}).render(
        ReportContext([data], {}), tmp_path
    )
    traces = json.loads((tmp_path / "timeline.json").read_text())["traceEvents"]
    rendered = next(item for item in traces if item.get("name") == "rl.stage.remote")
    assert rendered["ts"] == 4_000_000
    assert rendered["dur"] == 1_000_000
    assert rendered["args"]["original_start_ns"] == 4_004_000_000


def test_one_step_staleness_uses_generation_version_with_group_ids():
    data = dataset(
        [
            event(
                1,
                "batch",
                step=4,
                batch_id=4,
                generation_version=3,
                group_ids=[0, 1],
                group_response_tokens=[60, 40],
            )
        ]
    )
    output = Staleness({}).analyze(data, {})
    assert output.values["metrics"]["rl.staleness.s_max_token_mean"]["value"] == 1
    assert output.values["metrics"]["rl.staleness.s_min_token_mean"]["value"] == 1


def test_opportunity_serial_and_calibrated_async_formulas():
    upstream = {
        "stage_timing": AnalysisResult(
            "stage_timing",
            "ok",
            {
                "details": {
                    "step_total_s": 10,
                    "step_count": 1,
                    "untracked_s": 0,
                    "stage_totals_s": {
                        "gen": 6,
                        "update_actor": 3,
                        "update_weights": 1,
                    },
                }
            },
        ),
        "rollout": AnalysisResult(
            "rollout",
            "ok",
            {
                "metrics": {"rl.rollout.capacity": {"value": 100}},
                "tables": {
                    "rollout_replicas": [
                        {"metrics": {"busy_generation_rate": {"value": 50}}}
                    ]
                },
            },
        ),
        "token_flow": AnalysisResult(
            "token_flow", "ok", {"metrics": {"rl.token.generated": {"value": 500}}}
        ),
        "goodput": AnalysisResult("goodput", "ok"),
    }
    serial = Bottleneck({}).analyze(dataset([]), upstream)
    estimate = next(
        row
        for row in serial.values["tables"]["opportunities"]
        if row["stage"] == "gen" and row["fraction_reduction"] == 0.5
    )
    assert estimate["step_seconds_lower"] == estimate["step_seconds_upper"] == 7
    upstream["stage_timing"] = AnalysisResult(
        "stage_timing",
        "ok",
        {
            "details": {
                "step_total_s": 10,
                "step_count": 1,
                "untracked_s": 0,
                "stage_totals_s": {
                    "wait_rollout": 3,
                    "update_actor": 4,
                    "old_log_prob": 2,
                    "update_weights": 1,
                },
            }
        },
    )
    data = dataset(
        [event(1, "group", group_id=0)],
        manifest={
            "sources": {
                "a": {"host": "h", "role": "actor", "gpus": [{"uuid": "a"}]},
                "r": {"host": "h", "role": "rollout", "gpus": [{"uuid": "r"}]},
            }
        },
    )
    output = Bottleneck({}).analyze(data, upstream)
    estimate = next(
        row
        for row in output.values["tables"]["opportunities"]
        if row["stage"] == "update_actor" and row["fraction_reduction"] == 0.5
    )
    assert estimate["step_seconds_lower"] == estimate["step_seconds_upper"] == 6


def test_comparison_runs_each_token_analysis_once(monkeypatch):
    calls = []
    analyze = TokenFlow.analyze

    def counted(self, data, upstream):
        calls.append(data)
        return analyze(self, data, upstream)

    monkeypatch.setattr(TokenFlow, "analyze", counted)
    compare_runs(
        [ten_second_run(), ten_second_run()], builtin_registry(), CompareOptions()
    )
    assert len(calls) == 2


def test_cli_report_writes_timeline_and_rejects_comparison(tmp_path: Path) -> None:
    source = tmp_path / "attempt"
    write_events(source, list(ten_second_run().records))
    assert main(["report", str(source)]) == 0
    trace = json.loads((source / "report" / "timeline.json").read_text())
    assert trace["traceEvents"]
    assert main(["report", str(source), "--analyzers", "comparison"]) == 2


def test_token_budget_covers_the_training_of_its_last_batch():
    """Five 10 s steps; each batch is admitted 2 s into its step."""

    def run(steps_finished):
        records = []
        for i in range(5):
            batch = event(
                2 * i,
                "batch",
                step=i,
                batch_id=i,
                response_tokens=600,
                admitted_tokens=600,
            )
            step = event(2 * i + 1, "step", step=i, metrics={"timing_s/step": 10})
            records.append(
                dataclasses.replace(batch, wall_time_ns=(10 * i + 2) * 10**9)
            )
            if i < steps_finished:
                records.append(
                    dataclasses.replace(step, wall_time_ns=(10 * i + 10) * 10**9)
                )
        return dataset(records, window=(0, 60))

    options = CompareOptions(mode="tokens", budget=1800)
    selected, output = compare_runs([run(5), run(2)], builtin_registry(), options)
    assert output.values["tables"]["runs"][0]["budget"]["actual"] == 1800
    assert selected[0].window.end_ns == 30_000_000_001
    # The third step never finished: charged up to the next admission.
    assert selected[1].window.end_ns == 32_000_000_000


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), True])
def test_nonfinite_step_time_does_not_break_step_selection(tmp_path, bad):
    write_events(
        tmp_path,
        [
            event(1, "step", step=0, metrics={"timing_s/step": 1}),
            event(3, "step", step=1, metrics={"timing_s/step": bad}),
        ],
    )
    out = str(tmp_path / "report")
    assert main(["report", str(tmp_path), "--steps", "1:1", "--out-dir", out]) == 0
    window = json.loads((tmp_path / "report" / "summary.json").read_text())["window"]
    assert window["start_ns"] == 3_000_000_000


def test_clock_stepped_backwards_leaves_only_its_host_unaligned():
    def clock(seq, host, offset_ns, local_s):
        return event(
            seq,
            "clock",
            host=host,
            offset_ns=offset_ns,
            uncertainty_ns=1,
            local_wall_ns=local_s * 10**9,
        )

    def remote(seq, source):
        return dataclasses.replace(
            event(seq, "engine", "poll", replica=0), source_id=source
        )

    sources = {
        "controller": {"host": "c", "boot_id": "c"},
        "stepped": {"host": "s", "boot_id": "s"},
        "steady": {"host": "t", "boot_id": "t"},
    }
    data = dataset(
        [
            clock(0, "s", 0, 0),
            clock(1, "s", -20 * 10**9, 10),
            clock(2, "t", 0, 0),
            clock(3, "t", 0, 10),
            event(4, "step", step=0),
            remote(5, "stepped"),
            remote(6, "steady"),
        ],
        manifest={"sources": sources},
    )
    assert [e.source_id for e in data.events("engine")] == ["steady"]
    assert data.events("step")
    reasons = {item["reason"]: item for item in data.diagnostics}
    assert reasons["nonmonotonic_clock_calibration"]["host"] == "s"
    assert reasons["unaligned_events"]["sources"] == ["stepped"]


def test_cli_reports_unusable_runs_and_windows(tmp_path, capsys):
    (tmp_path / "empty" / "attempts").mkdir(parents=True)
    assert main(["report", str(tmp_path / "empty")]) == 2
    assert "run has no attempts" in capsys.readouterr().err
    source = tmp_path / "attempt"
    write_events(source, [event(0, "run", "started")])
    # No step at all still reports; a window without events can't.
    assert main(["report", str(source), "--analyzers", "stage_timing, goodput"]) == 0
    assert main(["report", str(source), "--steps", "3:4"]) == 2
    assert "no events in selected steps" in capsys.readouterr().err
