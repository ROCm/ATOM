# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""P2 analyzer identities found while validating against real runs."""

from __future__ import annotations

import dataclasses

import pytest
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.analysis_utils import run_mode
from atomrl.insight.core.registry import builtin_registry
from atomrl.insight.plugins.analyzers.communication.weight_sync import WeightSync
from atomrl.insight.plugins.analyzers.execution.kernels import classify
from atomrl.insight.plugins.analyzers.pipeline.rollout import Rollout
from atomrl.insight.plugins.analyzers.pipeline.token_flow import TokenFlow

from .test_offline_analysis import dataset, value
from .test_offline_data import event

S = 1_000_000_000


def at(record, seconds: float):
    return dataclasses.replace(record, wall_time_ns=int(seconds * S))


def span(seq: int, name: str, start: float, end: float, step=None, **attrs):
    return dataclasses.replace(
        event(seq, "span", name, step=step, **attrs),
        wall_time_ns=int(end * S),
        start_ns=int(start * S),
        end_ns=int(end * S),
        clock="wall",
    )


def async_step(trainer_wait: float):
    """One 10 s async step: 3 s starved, 2 s draining, 1 s updating."""
    return [
        span(1, "rl.stage.wait_rollout", 0, 3, step=0),
        span(2, "rl.sync.drain", 3, 5),
        span(3, "rl.stage.update_actor", 5, 6, step=0),
        span(4, "rl.stage.update_weights", 6, 6.5, step=0),
        at(
            event(
                9,
                "step",
                step=0,
                metrics={
                    "timing_s/step": 10,
                    "timing_s/update_actor": 1,
                    "async/trainer_wait_s": trainer_wait,
                },
            ),
            10,
        ),
    ]


def test_trainer_wait_splits_into_starvation_and_drain():
    results = run_analysis(
        dataset(async_step(5), window=(0, 11)), builtin_registry(), ["stage_timing"]
    )
    timing = results["stage_timing"].values
    assert value(results, "stage_timing", "rl.trainer.wait") == pytest.approx(5)
    assert value(results, "stage_timing", "rl.trainer.starvation") == pytest.approx(3)
    assert value(results, "stage_timing", "rl.trainer.sync_drain") == pytest.approx(2)
    assert value(results, "stage_timing", "rl.trainer.sync_pause") == 0
    assert value(results, "stage_timing", "rl.trainer.wait_share") == pytest.approx(
        0.5
    )
    row = timing["tables"]["step_timing"][0]
    # The step is the sum of its stages plus what no stage covers.
    assert sum(row["stages_s"].values()) + row["untracked_s"] == pytest.approx(10)
    assert row["stages_s"]["sync_drain"] == pytest.approx(2)
    assert timing["details"]["trainer_wait_s"]["sync_pause"] == 0


def test_trainer_wait_below_its_spans_is_flagged():
    results = run_analysis(
        dataset(async_step(4.0), window=(0, 11)), builtin_registry(), ["stage_timing"]
    )
    wait = results["stage_timing"].values["metrics"]["rl.trainer.wait"]
    assert wait["reason"] == "trainer_wait_below_recorded_spans"


def test_bottleneck_ranks_stages_not_sync_overhead():
    records = [
        span(1, "rl.stage.gen", 0, 2, step=0),
        span(2, "rl.stage.update_weights", 2, 9, step=0),
        span(3, "rl.stage.update_actor", 9, 10, step=0),
        at(event(9, "step", step=0, metrics={"timing_s/step": 10}), 10),
    ]
    results = run_analysis(
        dataset(records, window=(0, 11)), builtin_registry(), ["bottleneck"]
    )
    details = results["bottleneck"].values["details"]
    evidence = results["bottleneck"].values["tables"]["pipeline_evidence"]
    assert evidence[0]["stage"] == "update_weights"
    assert details["primary"]["stage"] == "gen"
    assert details["primary"]["hint"]
    assert details["secondary"]["stage"] == "update_actor"


def poll(seq, seconds, generated, delta=None, name="poll", running=1, **attrs):
    return at(
        event(
            seq,
            "engine",
            name,
            replica=0,
            instance="a",
            resolution_s=1,
            gauges={"requests_running": running, "kv_cache_usage": 0.1 * seq},
            counters={
                "generation_tokens": generated,
                "preemptions": attrs.pop("preemptions", 0),
            },
            deltas={} if delta is None else {"generation_tokens": delta},
            **attrs,
        ),
        seconds,
    )


def test_engine_tokens_before_first_poll_are_boundary_tokens():
    records = [
        poll(0, 0, 40),
        poll(1, 1, 100, 60),
        poll(2, 2, 100, 0, name="pause", running=0, preemptions=3),
        poll(3, 3, 100, 0, name="resume", running=0, preemptions=5),
        poll(4, 4, 150, 50, running=0),
    ]
    output = Rollout({}).analyze(dataset(records, window=(0, 4.5)), {})
    row = output.values["tables"]["rollout_replicas"][0]
    reconciliation = output.values["tables"]["engine_token_reconciliation"][0]
    assert row["counter_tokens"] == 110
    assert reconciliation["boundary_or_reset_tokens"] == 40
    states = output.values["details"]["engine_state_seconds"]
    assert states == {"busy": 2, "paused": 1, "idle": 1}
    metrics = output.values["metrics"]
    assert metrics["rl.rollout.engine.paused"]["value"] == pytest.approx(0.25)
    assert metrics["rl.rollout.preemptions_per_sync"]["value"] == 2
    assert metrics["rl.rollout.kv_usage_max"]["value"] == pytest.approx(0.4)


def fully_async(**options):
    return {"config": {"snapshot": {"controller.ray.fully_async": options}}}


@pytest.mark.parametrize(
    "manifest, name, reason",
    [
        (fully_async(enabled=False), "poll", "engine_not_paused_at_sync"),
        (
            fully_async(enabled=True, partial_rollout=False),
            "poll",
            "engine_not_paused_at_sync",
        ),
        # Partial rollout pauses, so no pair means records are missing.
        (fully_async(enabled=True, partial_rollout=True), "poll", "missing_data"),
        # A recorded pause without its resume is missing data in any mode.
        (fully_async(enabled=False), "pause", "missing_data"),
        # The mode isn't recorded.
        ({}, "poll", "missing_data"),
    ],
)
def test_preemptions_say_why_there_is_no_sample(manifest, name, reason):
    records = [poll(0, 0, 40), poll(1, 1, 100, 60, name=name)]
    data = dataset(records, window=(0, 2), manifest=manifest)
    metrics = Rollout({}).analyze(data, {}).values["metrics"]
    preemptions = metrics["rl.rollout.preemptions_per_sync"]
    assert preemptions["value"] is None
    assert preemptions["reason"] == reason


@pytest.mark.parametrize(
    "manifest, advice",
    [
        (fully_async(enabled=True, partial_rollout=False), "consider partial rollout"),
        # Partial rollout isn't an option of one-step off-policy by itself.
        (fully_async(enabled=False), "fully async mode with partial rollout"),
    ],
)
def test_drain_hint_fits_the_mode(manifest, advice):
    results = run_analysis(
        dataset(async_step(5.5), window=(0, 11), manifest=manifest),
        builtin_registry(),
        ["bottleneck"],
    )
    evidence = results["bottleneck"].values["tables"]["pipeline_evidence"]
    drain = next(row for row in evidence if row["kind"] == "sync_drain")
    assert advice in drain["hint"]


def group(seq, finished, tokens, kept=True):
    return event(
        seq,
        "group",
        group_id=seq,
        kept=kept,
        response_tokens=tokens,
        submitted_wall_ns=0,
        finished_wall_ns=int(finished * S),
        start_version=0,
        finish_version=0,
    )


def test_queue_delta_rebuilds_the_ready_queue_from_events():
    records = [
        group(1, 2, 100),
        group(2, 3, 30, kept=False),
        group(3, 6, 50),
        at(
            event(
                5,
                "batch",
                step=0,
                batch_id=0,
                group_ids=[1],
                group_response_tokens=[100],
                group_admitted_tokens=[100],
                response_tokens=100,
                admitted_tokens=100,
            ),
            5,
        ),
        at(
            event(
                8,
                "rollout_state",
                "closed",
                tokens_expired=50,
                tokens_queued=50,
                groups_cancelled=0,
                groups_unresolved=0,
            ),
            8,
        ),
    ]
    output = TokenFlow({}).analyze(dataset(records), {})
    metrics = output.values["metrics"]
    assert metrics["rl.token.queue_delta"]["value"] == 0
    assert metrics["rl.token.retained_residual"]["value"] == 0
    assert output.values["details"]["queue_check"]["agrees"] is True


@pytest.mark.parametrize(
    "name, category",
    [
        # Names seen in an RTL trace of an FSDP2 Qwen3 update on MI355X.
        ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1", "gemm"),
        ("ncclDevKernel_Generic_1", "communication"),
        ("at::native::elementwise_kernel_manual_unroll<128, 8>", "pointwise"),
        ("gemma_rotary_kernel", "other"),
        ("dgemm_kernel", "gemm"),
        ("unknown_kernel", "other"),
    ],
)
def test_kernel_name_categories(name, category):
    assert classify(name) == category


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


def ten_second_step(*spans, step_s=10, ended=12):
    return [
        *spans,
        at(event(99, "step", step=0, metrics={"timing_s/step": step_s}), ended),
    ]


@pytest.mark.parametrize("tagged", [0, None])
@pytest.mark.parametrize("start", [0, 12.5])
def test_span_outside_every_step_is_unowned(tagged, start):
    # The step runs from 2 s to 12 s; the validation is before or after it.
    records = ten_second_step(
        span(1, "rl.stage.update_actor", 2, 12, step=0),
        span(2, "rl.stage.validation", start, start + 2, step=tagged),
    )
    results = run_analysis(
        dataset(records, window=(0, 15)), builtin_registry(), ["stage_timing"]
    )
    timing = results["stage_timing"]
    assert timing.status == "ok"
    details = timing.values["details"]
    assert details["stage_totals_s"] == {"update_actor": 10}
    assert details["untracked_s"] == 0
    assert details["unowned_s"] == details["spans_outside_steps"] * 2 == 2
    assert value(results, "stage_timing", "rl.stage.unowned") == 2
    row = timing.values["tables"]["step_timing"][0]
    assert row["untracked_s"] == details["untracked_s"]


def test_stage_running_past_its_step_counts_only_inside_it():
    records = ten_second_step(
        span(1, "rl.stage.update_actor", 2, 11, step=0),
        span(2, "rl.stage.validation", 11, 14, step=0),
    )
    results = run_analysis(
        dataset(records, window=(0, 15)), builtin_registry(), ["stage_timing"]
    )
    details = results["stage_timing"].values["details"]
    assert details["stage_totals_s"] == {"update_actor": 9, "validation": 1}
    assert (details["untracked_s"], details["unowned_s"]) == (0, 2)


def test_step_recorded_late_keeps_its_first_stage_whole():
    # The callback recorded the step 0.2 s after its timer stopped.
    records = ten_second_step(
        span(1, "rl.stage.gen", 2, 6, step=0),
        span(2, "rl.stage.update_actor", 6, 12, step=0),
        ended=12.2,
    )
    results = run_analysis(
        dataset(records, window=(0, 15)), builtin_registry(), ["stage_timing"]
    )
    details = results["stage_timing"].values["details"]
    assert details["stage_totals_s"] == {"gen": 4, "update_actor": 6}
    assert details["unowned_s"] == 0


def test_untracked_time_is_a_data_quality_finding_not_the_bottleneck():
    records = ten_second_step(
        span(1, "rl.stage.wait_rollout", 2, 11.4, step=0),
        span(2, "rl.stage.update_actor", 11.4, 11.6, step=0),
    )
    results = run_analysis(
        dataset(records, window=(0, 15)), builtin_registry(), ["bottleneck"]
    )
    details = results["bottleneck"].values["details"]
    evidence = results["bottleneck"].values["tables"]["pipeline_evidence"]
    # 94% waiting, 2% updating, 4% untracked.
    assert details["primary"]["stage"] == "wait_rollout"
    assert details["secondary"]["stage"] == "update_actor"
    assert details["data_quality"]["kind"] == "unknown"
    assert details["data_quality"]["share"] == pytest.approx(0.04)
    assert [row["kind"] for row in evidence] == [
        "rollout_starved",
        "unknown",
        "update_actor",
    ]


def test_stages_longer_than_the_step_are_a_data_quality_finding():
    # The recorded trainer wait claims more time than the step has left.
    records = [
        span(1, "rl.stage.wait_rollout", 2, 3, step=0),
        span(2, "rl.stage.update_actor", 3, 12, step=0),
        span(3, "rl.sync.pause", 4, 5),
        at(
            event(
                9,
                "step",
                step=0,
                metrics={"timing_s/step": 10, "async/trainer_wait_s": 3},
            ),
            12,
        ),
    ]
    results = run_analysis(
        dataset(records, window=(0, 15), manifest=fully_async(enabled=True, partial_rollout=True)),
        builtin_registry(),
        ["bottleneck"],
    )
    details = results["bottleneck"].values["details"]
    assert details["primary"]["stage"] == "update_actor"
    assert details["data_quality"]["kind"] == "overlapping_stage_times"
    assert details["data_quality"]["seconds"] == pytest.approx(-2)
    metrics = results["bottleneck"].values["metrics"]
    assert metrics["rl.bottleneck.primary_seconds"]["value"] == pytest.approx(9)


def test_staleness_budget_is_evidence_not_a_stage():
    records = ten_second_step(
        span(1, "rl.stage.update_actor", 2, 12, step=0),
        at(event(2, "rollout_state", "budget_blocked"), 0),
    )
    results = run_analysis(
        dataset(records, window=(0, 15), manifest=fully_async(enabled=True, partial_rollout=True)),
        builtin_registry(),
        ["bottleneck"],
    )
    details = results["bottleneck"].values["details"]
    evidence = results["bottleneck"].values["tables"]["pipeline_evidence"]
    assert evidence[0]["kind"] == "staleness_budget"
    assert details["primary"]["stage"] == "update_actor"
    assert "compute bound" not in details["primary"]["hint"]


def test_tokens_generated_before_the_window_are_not_its_boundary_tokens():
    records = [
        poll(0, 0, 40),
        poll(1, 1, 100, 60),
        poll(2, 2, 150, 50),
        poll(3, 3, 210, 60),
    ]
    output = Rollout({}).analyze(dataset(records, window=(1, 3.5)), {})
    row = output.values["tables"]["rollout_replicas"][0]
    assert row["counter_tokens"] == 110
    assert row["boundary_tokens"] == 0


@pytest.mark.parametrize(
    "closed, expired, residual",
    [
        # Nothing expires before the rollout closes.
        ([], 0, 0),
        # A close without the count: unknown, not zero.
        ([{}], None, None),
        ([{"tokens_expired": 50, "tokens_queued": 50}], 50, 0),
    ],
)
def test_expired_tokens_without_a_close_are_zero(closed, expired, residual):
    records = [
        group(1, 2, 100),
        group(2, 6, 50),
        at(
            event(
                5,
                "batch",
                step=0,
                batch_id=0,
                group_ids=[1],
                response_tokens=100,
                admitted_tokens=100,
            ),
            5,
        ),
        *(at(event(8, "rollout_state", "closed", **attrs), 8) for attrs in closed),
    ]
    metrics = TokenFlow({}).analyze(dataset(records), {}).values["metrics"]
    assert metrics["rl.token.expired"]["value"] == expired
    assert metrics["rl.token.retained_residual"]["value"] == residual


@pytest.mark.parametrize(
    "snapshot, records, mode",
    [
        ({"controller.ray.fully_async": {"enabled": True}}, [], "fully_async"),
        ({"controller.ray.one_step_off_policy": True}, [], "one_step"),
        (
            {
                "controller.ray.one_step_off_policy": False,
                "controller.ray.fully_async": {"enabled": False},
            },
            [],
            "sync",
        ),
        # Without a recorded configuration, by what the pipelines record.
        ({}, [event(1, "group", group_id=0)], "fully_async"),
        ({}, [span(1, "rl.stage.wait_rollout", 0, 1)], "one_step"),
        ({}, [span(1, "rl.stage.gen", 0, 1)], "sync"),
    ],
)
def test_run_mode(snapshot, records, mode):
    data = dataset(records, manifest={"config": {"snapshot": snapshot}})
    assert run_mode(data) == mode
