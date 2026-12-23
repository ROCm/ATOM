# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reference report layout, value formatting, side files and CLI rules."""

from __future__ import annotations

import dataclasses
import json
import re

import pytest
from atomrl.insight import cli
from atomrl.insight.api.analysis import AnalysisResult
from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.registry import builtin_registry
from atomrl.insight.core.report_model import build_report_model
from atomrl.insight.core.report_view import (
    build_view,
    format_metric,
    format_value,
    text_of,
)
from atomrl.insight.plugins.reporters.html import Html, render_html
from atomrl.insight.plugins.reporters.markdown import Markdown, render_markdown
from atomrl.insight.plugins.reporters.summary_json import SummaryJson

from .test_offline_analysis import dataset, ten_second_run
from .test_offline_data import event, write_events
from .test_offline_html import InspectHtml, resolve


def metric(value, unit, status="ok", reason=None):
    item = {"value": value, "unit": unit, "status": status}
    if reason:
        item["reason"] = reason
    return item


def synthetic_results():
    """An async step: wait_rollout primary, update_actor secondary."""
    primary = {
        "kind": "rollout_starved",
        "stage": "wait_rollout",
        "seconds": 60.0,
        "seconds_per_step": 30.0,
        "share": 0.6,
        "hint": "learner waits for groups",
    }
    secondary = {
        "kind": "update_actor",
        "stage": "update_actor",
        "seconds": 30.0,
        "seconds_per_step": 15.0,
        "share": 0.3,
        "hint": "learner compute bound",
    }
    return {
        "stage_timing": AnalysisResult(
            "stage_timing",
            "ok",
            {
                "metrics": {
                    "rl.step.duration": metric(50.0, "s"),
                    "rl.step.untracked": metric(5.0, "s"),
                    "rl.stage.wait_rollout.duration": metric(30.0, "s"),
                    "rl.stage.update_actor.duration": metric(15.0, "s"),
                    "rl.trainer.wait": metric(30.0, "s"),
                    "rl.trainer.wait_share": metric(0.6, "ratio"),
                    "rl.trainer.starvation": metric(30.0, "s"),
                    "rl.trainer.sync_drain": metric(0.0, "s"),
                },
                "details": {
                    "stage_totals_s": {"wait_rollout": 60.0, "update_actor": 30.0},
                    "step_total_s": 100.0,
                    "untracked_s": 10.0,
                    "step_count": 2,
                },
            },
        ),
        "bottleneck": AnalysisResult(
            "bottleneck",
            "ok",
            {
                "tables": {
                    "pipeline_evidence": [primary, secondary],
                    "opportunities": [
                        {
                            "stage": "update_actor",
                            "fraction_reduction": 0.5,
                            "step_seconds_lower": 42.5,
                            "step_seconds_upper": 50.0,
                            "model": "ideal_overlap_opportunity_range",
                            "reason": None,
                        }
                    ],
                },
                "details": {"primary": primary, "secondary": secondary},
            },
        ),
        "rollout": AnalysisResult(
            "rollout",
            "partial",
            {
                "metrics": {
                    "rl.rollout.engine.busy": metric(0.93, "ratio"),
                    "rl.rollout.engine.paused": metric(0.06, "ratio"),
                    "rl.rollout.engine.idle": metric(0.01, "ratio"),
                    "rl.rollout.preemptions_per_sync": metric(
                        21.0, "requests/replica", "partial", "approximate"
                    ),
                    "rl.rollout.kv_usage_p50": metric(0.71, "ratio"),
                    "rl.rollout.kv_usage_max": metric(0.97, "ratio"),
                    "rl.rollout.state.submitting": metric(61.0, "s"),
                    "rl.rollout.state.budget_blocked": metric(39.0, "s"),
                    "rl.rollout.capacity": metric(
                        None,
                        "tokens/s/replica",
                        "unavailable",
                        "capacity_not_calibrated",
                    ),
                },
                "tables": {
                    "rollout_replicas": [{"replica": 0, "resets": 1, "metrics": {}}]
                },
            },
            reason="incomplete_inputs",
        ),
        "weight_sync": AnalysisResult(
            "weight_sync",
            "partial",
            {"details": {"outcomes": {"completed": 1, "failed": 1, "unfinished": 0}}},
            reason="incomplete_inputs",
        ),
        "staleness": AnalysisResult(
            "staleness",
            "ok",
            {
                "metrics": {
                    "rl.staleness.age_p50": metric(71.0, "s"),
                    "rl.staleness.age_p95": metric(148.0, "s"),
                },
                "details": {"staleness_threshold": 2.0},
            },
        ),
        "learning": AnalysisResult(
            "learning",
            "partial",
            {
                "metrics": {
                    "rl.learning.reward": metric(0.238, "scalar"),
                    "rl.learning.response_length_p50": metric(
                        {"lower": 257, "upper": 512},
                        "tokens",
                        "partial",
                        "bucketed_response_lengths",
                    ),
                    "rl.quality.time_to_target": metric(
                        None, "s", "unavailable", "target_not_supplied"
                    ),
                }
            },
            reason="incomplete_inputs",
        ),
        "kernels": AnalysisResult("kernels", "unavailable", reason="missing_inputs"),
    }


def render_all(tmp_path, results=None, data=None):
    data = data or ten_second_run()
    context = ReportContext([data], results or synthetic_results())
    for reporter in (SummaryJson({}), Markdown({}), Html({})):
        reporter.render(context, tmp_path)
    return build_report_model(context)


def test_format_values_with_units_and_reasons():
    assert format_value(0.9386, "ratio") == "93.9%"
    assert format_value(1422611, "tokens") == "1.42M tokens"
    assert format_value(448.3, "tokens/s") == "448 tok/s"
    assert format_value(69.0029, "s") == "69 s"
    assert format_value({"lower": 257, "upper": 512}, "tokens") == "257-512 tokens"
    assert format_value({"lower": 1025, "upper": None}, "tokens") == ">= 1,025 tokens"
    assert format_metric(metric(None, "s", "unavailable", "target_not_supplied")) == (
        "n/a (target_not_supplied)"
    )
    assert format_metric(
        metric(21.0, "requests/replica", "partial", "approximate")
    ) == ("21 requests/replica (partial: approximate)")


def test_markdown_follows_reference_layout_without_reprs_or_html_escapes(tmp_path):
    data = ten_second_run()
    data.manifest = {**data.manifest, "run_id": "a<b & 'c'"}
    render_all(tmp_path, data=data)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "a<b & 'c'" in text
    assert "&lt;" not in text and "&amp;" not in text and "&#" not in text
    assert not re.search(r"\{'|\['|\bNone\b|\{\"", text)
    lines = text.splitlines()
    step = lines.index("**STEP TIME**")
    table = lines[step : step + 10]
    assert any(line.startswith("| wait_rollout | 30 s | 60.0% |") for line in table)
    assert any(line.startswith("| untracked | 5 s | 10.0% |") for line in table)
    assert (
        "- primary wait_rollout (rollout_starved) 30 s per step, 60.0% of the step: hint: learner waits for groups"
        in lines
    )
    assert (
        "- secondary update_actor 15 s per step, 30.0% of the step: hint: learner compute bound"
        in lines
    )
    assert "- engine busy 93.0%, paused 6.0%, idle 1.0%" in lines
    assert "- submission submitting 61.0%, budget_blocked 39.0%" in lines
    assert "- KV cache use P50 71.0%, max 97.0%" in lines
    assert "- age from submission P50 71 s, P95 148 s" in lines
    assert (
        "- time n/a (target_not_supplied), GPU-hours n/a (not_computed), admitted tokens n/a (not_computed)"
        in lines
    )
    assert (
        "| update_actor | 50.0% | 42.5 s to 50 s | ideal_overlap_opportunity_range |"
        in lines
    )
    not_run = text.split("## NOT RUN", 1)[1]
    assert "kernels: missing_inputs" in not_run
    assert "rl.quality.time_to_target: n/a (target_not_supplied)" in not_run


def test_html_primary_finding_names_stage_and_numbers_match_summary(tmp_path):
    render_all(tmp_path)
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    parsed = InspectHtml()
    parsed.feed(page)
    assert parsed.bindings
    for path, value in parsed.bindings:
        assert value == resolve(summary, path)
    assert not parsed.external
    finding = page.split("PRIMARY FINDING", 1)[1].split("</div>", 2)[0]
    assert "wait_rollout" in finding
    assert page.startswith(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    )
    assert page.isascii()
    assert "&middot;" in page.split("<footer>", 1)[1]


def test_incidents_and_kernel_csv_written_beside_reports(tmp_path):
    model = render_all(tmp_path)
    incidents = json.loads((tmp_path / "incidents.json").read_text(encoding="utf-8"))
    kinds = {item["kind"] for item in incidents["incidents"]}
    assert {"engine_reset", "weight_sync_failed"} <= kinds
    assert incidents["incidents"] == model["incidents"]
    assert not (tmp_path / "kernels.csv").exists()
    results = synthetic_results()
    results["kernels"] = AnalysisResult(
        "kernels",
        "ok",
        {
            "tables": {
                "kernels": [
                    {
                        "device": "gpu0",
                        "name": "gemm",
                        "category": "gemm",
                        "duration_s": 1.5,
                        "calls": 3,
                    }
                ]
            },
            "details": {"unaligned_records": 2},
        },
    )
    model = render_all(tmp_path, results)
    assert "unaligned_kernels" in {item["kind"] for item in model["incidents"]}
    assert (tmp_path / "kernels.csv").read_text(encoding="utf-8").splitlines()[1] == (
        "gpu0,gemm,gemm,1.5,3"
    )
    text = render_markdown(model)
    assert "| gemm | gemm | gpu0 | 1.5 s | 3 |" in text


def test_cli_default_output_formats_and_attempt_directory_rules(tmp_path, monkeypatch):
    source = tmp_path / "attempt"
    write_events(source, list(ten_second_run().records))
    assert cli.main(["report", str(source)]) == 0
    for name in ("summary.json", "report.md", "report.html", "incidents.json"):
        assert (source / "report" / name).is_file()
    assert cli.main(["report", str(source), "--out-dir", str(source / "other")]) == 2
    assert (
        cli.main(["report", str(source), "--out-dir", str(source / "report" / "x")])
        == 0
    )
    assert cli.main(["timeline", str(source), "-o", str(source / "timeline.json")]) == 2
    assert cli.main(["compare", str(source)]) == 2

    def broken(*args, **kwargs):
        raise KeyError("boom")

    monkeypatch.setattr(cli, "run_analysis", broken)
    assert cli.main(["report", str(source), "--out-dir", str(tmp_path / "out")]) == 2


def test_cli_compare_two_runs_writes_comparison_section(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    write_events(first, list(ten_second_run().records))
    write_events(second, list(ten_second_run().records))
    assert cli.main(["compare", str(first), str(second)]) == 0
    text = (first / "report" / "compare" / "report.md").read_text(encoding="utf-8")
    assert "## COMPARISON" in text


@pytest.mark.parametrize("missing", ["stage_timing", "bottleneck"])
def test_missing_analyzers_render_as_not_run(tmp_path, missing):
    results = synthetic_results()
    results.pop(missing)
    model = render_all(tmp_path, results)
    text = render_markdown(model)
    assert "not run (analyzer not selected)" in text
    assert not re.search(r"\bNone\b", text)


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
    # A separate critic trains too.
    sources["critic"] = {
        "host": "node-a",
        "boot_id": "a",
        "role": "critic",
        "gpus": [{"index": 2, "uuid": "GPU-2"}],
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
    assert pools["learner_gpus"] == 3
    assert pools["rollout_gpus"] == 8
    assert pools["rollout_replicas"] == 1
    assert pools["nodes"] == 2
    assert pools["node_names"] == ["node-a", "node-b"]


def test_report_shows_unowned_time_and_data_quality() -> None:
    def span(seq, name, start, end):
        return dataclasses.replace(
            event(seq, "span", name, step=0),
            start_ns=int(start * 1e9),
            end_ns=int(end * 1e9),
            clock="wall",
        )

    records = [
        span(1, "rl.stage.gen", 0, 7),
        span(2, "rl.stage.validation", 8.5, 9.5),
        event(8, "step", step=0, metrics={"timing_s/step": 8}),
    ]
    data = dataset(records)
    results = run_analysis(data, builtin_registry(), ["bottleneck"])
    text = "\n".join(
        text_of(line)
        for section in build_view(build_report_model(ReportContext([data], results)))
        for block in section.blocks
        for line in block.lines + [cell for row in block.rows for cell in row]
    )
    assert "stage time outside every step, in no share below: 1 s" in text
    assert "data quality: unknown 1 s per step, 12.5% of the step" in text
    assert "an async run shows wait_rollout" in text


def test_summary_rejects_a_table_two_analyzers_write() -> None:
    outputs = {
        name: AnalysisResult(name, "ok", {"tables": {"same": []}}) for name in "ab"
    }
    with pytest.raises(ValueError, match="duplicate report table"):
        build_report_model(ReportContext([ten_second_run()], outputs))


def test_html_overview_is_readable_line_by_line() -> None:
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
