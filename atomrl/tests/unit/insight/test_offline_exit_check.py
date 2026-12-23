# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The P2 exit check fails on missing observations instead of skipping them."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.registry import builtin_registry

from .test_offline_analysis import dataset
from .test_offline_data import event
from .test_offline_p2_analyzers import async_step, at, fully_async, span
from .test_offline_readers_timeline import concurrent_run

PROBE = Path(__file__).parents[2] / "integration" / "check_insight_p2_exit.py"
spec = importlib.util.spec_from_file_location("check_insight_p2_exit", PROBE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def statuses(records, manifest=None, timeline=False, window=(0, 11)):
    registry = builtin_registry()
    data = dataset(records, window=window, manifest=manifest)
    results = run_analysis(data, registry)
    return {
        name: check["status"]
        for name, check in probe.run_checks(data, results, registry, timeline).items()
    }


def test_missing_observations_fail() -> None:
    step = at(event(9, "step", step=0, metrics={"timing_s/step": 10}), 10)
    checks = statuses([step])
    assert checks["steps.recorded"] == "PASS"
    for name in ("stage_total.gen", "stage_total.update_actor"):
        assert checks[name] == "FAIL"
    assert checks["tokens.engine_reconciliation"] == "FAIL"
    # A synchronous run has neither versions per group nor a trainer wait.
    assert checks["staleness.s_max_mean"] == "NOT_APPLICABLE"
    assert checks["trainer_wait.identity"] == "NOT_APPLICABLE"
    assert statuses([])["steps.recorded"] == "FAIL"


def test_checks_follow_the_run_mode() -> None:
    checks = statuses(async_step(5.5), fully_async(enabled=True))
    assert checks["stage_total.gen"] == "NOT_APPLICABLE"
    assert checks["stage_total.update_actor"] == "PASS"
    assert checks["stage_total.ref"] == "NOT_APPLICABLE"
    assert checks["trainer_wait.identity"] == "PASS"
    assert checks["staleness.s_max_mean"] == "FAIL"
    # The recorded wait alone satisfies the identity; its spans must be there.
    checks = statuses(async_step(5.5)[1:], fully_async(enabled=True))
    assert checks["trainer_wait.identity"] == "FAIL"


def test_stage_that_disagrees_with_its_timer_fails() -> None:
    records = [
        span(1, "rl.stage.gen", 0, 4, step=0),
        at(
            event(9, "step", step=0, metrics={"timing_s/step": 10, "timing_s/gen": 5}),
            10,
        ),
    ]
    assert statuses(records)["stage_total.gen"] == "FAIL"


def test_unreadable_run_is_a_clean_error(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["probe", str(tmp_path / "nonexistent")])
    assert probe.main() == 2
    assert capsys.readouterr().err.startswith("error: ")


@pytest.mark.skipif(probe.TraceProcessor is None, reason="needs the perfetto package")
def test_perfetto_imports_the_links_the_events_record() -> None:
    checks = statuses(concurrent_run(), fully_async(enabled=True), timeline=True)
    timeline = {k: v for k, v in checks.items() if k.startswith("timeline.")}
    assert set(timeline.values()) == {"PASS"}, json.dumps(timeline)
    assert len(timeline) == 5
