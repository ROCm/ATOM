# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""P2 analyzer identities found while validating against real runs."""

from __future__ import annotations

import dataclasses

import pytest
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.registry import builtin_registry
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


def test_trainer_wait_splits_into_starvation_drain_and_pause():
    results = run_analysis(
        dataset(async_step(5.5), window=(0, 11)), builtin_registry(), ["stage_timing"]
    )
    timing = results["stage_timing"].values
    assert value(results, "stage_timing", "rl.trainer.wait") == pytest.approx(5.5)
    assert value(results, "stage_timing", "rl.trainer.starvation") == pytest.approx(3)
    assert value(results, "stage_timing", "rl.trainer.sync_drain") == pytest.approx(2)
    assert value(results, "stage_timing", "rl.trainer.sync_pause") == pytest.approx(0.5)
    assert value(results, "stage_timing", "rl.trainer.wait_share") == pytest.approx(
        0.55
    )
    row = timing["tables"]["step_timing"][0]
    # The step is the sum of its stages plus what no stage covers.
    assert sum(row["stages_s"].values()) + row["untracked_s"] == pytest.approx(10)
    assert row["stages_s"]["sync_drain"] == pytest.approx(2)
    assert timing["details"]["stage_totals_s"]["sync_pause"] == pytest.approx(0.5)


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
        ("unknown_kernel", "other"),
    ],
)
def test_kernel_name_categories(name, category):
    assert classify(name) == category
