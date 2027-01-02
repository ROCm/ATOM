# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A stage held to its memory plan once startup is over (`ATOM_KV_MEMORY_PLAN`): it
fails closed when its worst step would not fit, raises a plan its idle stage already
passes, reports its live bytes, and keeps the plan's margin under one torch cap."""

import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_engine.memory_plan import (
    DeviceMemory,
    StageMemoryReport,
    StagePlan,
    margin_floor,
)

GIB = 1 << 30


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


def _settling_runner(runner_module, monkeypatch, used, free_valid=True):
    # the plain idle peak unless a test sets the slack itself
    monkeypatch.setenv("ATOM_STAGE_MEMORY_SLACK_GIB", "0")
    total = 288 * GIB
    reading = DeviceMemory(
        total=total,
        free=(total - used) if free_valid else None,
        reserved=used - 8 * GIB,
        allocated=used - 8 * GIB,
    )
    monkeypatch.setattr(runner_module, "read_device_memory", lambda device: reading)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.device = "cpu"
    runner.rank = 0
    runner.label = "stage7"
    runner.config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=7, pp_stage_memory_addr=""
        )
    )
    runner.memory_plan = StagePlan(
        total=total,
        planned_peak=250 * GIB,
        workspace=10 * GIB,
        non_torch=8 * GIB,
        margin=margin_floor(total),
        kv_bytes=40 * GIB,
    )
    return runner


def test_startup_fails_closed_when_the_worst_step_would_not_fit(
    runner_module, monkeypatch
):
    floor = margin_floor(288 * GIB)
    runner = _settling_runner(runner_module, monkeypatch, 288 * GIB - floor)
    with pytest.raises(RuntimeError, match="short of the margin"):
        runner._settle_memory_plan("the eager cache warmup")
    # settled once: a recapture after sleep never refuses
    runner._settle_memory_plan("CUDA graph capture")


@pytest.mark.parametrize("eager", [True, False])
def test_the_eager_cache_warmup_settles_the_plan_only_under_enforce_eager(
    runner_module, monkeypatch, eager
):
    """Without capture the eager cache warmup is the last startup allocation."""
    runner = _settling_runner(runner_module, monkeypatch, 288 * GIB)
    runner.config.enforce_eager = eager
    monkeypatch.setattr(runner_module, "warmup_mixed_cache", lambda runner: True)
    settled = []
    monkeypatch.setattr(runner, "_settle_memory_plan", settled.append, raising=False)
    assert runner.warmup_kv_cache() is True
    assert settled == (["the eager cache warmup"] if eager else [])


def test_the_remedy_names_a_utilization_that_shrinks_the_pool_by_the_shortfall(
    runner_module, monkeypatch
):
    # 1.5 GiB short: the pool shrinks by it once the cap is under the 250 GiB
    # planned peak by that much, 248.5 / 288 -> 0.86, whatever sized the pool.
    floor = margin_floor(288 * GIB)
    runner = _settling_runner(
        runner_module, monkeypatch, 288 * GIB - floor - 10 * GIB + 3 * GIB // 2
    )
    with pytest.raises(RuntimeError, match="at most 0.86$"):
        runner._settle_memory_plan("CUDA graph capture")


def test_the_settle_keeps_the_primed_cache(runner_module, monkeypatch):
    """Its free blocks are credited, not thrown away for the reading."""
    runner = _settling_runner(runner_module, monkeypatch, 240 * GIB)
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    runner._settle_memory_plan("CUDA graph capture")
    assert emptied == []


def test_a_graph_pool_larger_than_its_estimate_fails_closed(runner_module, monkeypatch):
    """288 GiB, 2.88 GiB margin, 272 GiB live, 6 GiB workspace, and 8 GiB of graph
    pool blocks free: an eager step cannot allocate from those, so it reaches
    286 GiB and leaves 2 GiB; served, the pool's blocks count in the report."""
    total = 288 * GIB
    reading = DeviceMemory(
        total=total, free=8 * GIB, reserved=272 * GIB, allocated=264 * GIB
    )
    runner = _settling_runner(runner_module, monkeypatch, 240 * GIB)
    monkeypatch.setattr(runner_module, "read_device_memory", lambda device: reading)
    runner.graph_pool_free_bytes = 8 * GIB  # read at the end of the capture
    runner.memory_plan = replace(
        runner.memory_plan, workspace=6 * GIB, non_torch=0, planned_peak=270 * GIB
    )
    with pytest.raises(RuntimeError, match="short of the margin"):
        runner._settle_memory_plan("CUDA graph capture")
    report = StageMemoryReport.from_wire(runner.memory_report())
    assert report.graph_pool_free == 8 * GIB
    assert report.next_step_peak == 286 * GIB


def test_every_capture_rereads_the_graph_pools_the_report_counts(
    runner_module, monkeypatch
):
    """A recapture (or rollout wake) after the once-only settle changes the
    pools' free blocks; the report follows it."""
    runner = _settling_runner(runner_module, monkeypatch, 240 * GIB)
    monkeypatch.setattr(runner, "_cap_torch_allocator", lambda primed: None)
    for pool_free in (2 * GIB, 5 * GIB):
        monkeypatch.setattr(runner_module, "graph_pool_free", lambda n=pool_free: n)
        runner._after_capture_memory(0)
        assert runner.memory_report()["graph_pool_free"] == pool_free
    assert runner._memory_plan_settled


def test_a_stage_within_plan_reports_its_live_bytes(runner_module, monkeypatch):
    runner = _settling_runner(runner_module, monkeypatch, 240 * GIB)
    runner._settle_memory_plan("CUDA graph capture")
    report = runner.memory_report()
    assert report["planned_peak"] == 250 * GIB and report["pp_rank"] == 7
    assert report["allocated"] == 232 * GIB and report["non_torch"] == 8 * GIB


def test_a_stage_idle_over_its_plan_is_planned_from_its_idle_state(
    runner_module, monkeypatch, caplog
):
    # 237 GiB allocated + 8 non-torch + 10 workspace: 5 GiB past its 250 GiB plan.
    runner = _settling_runner(runner_module, monkeypatch, 245 * GIB)
    with caplog.at_level(logging.WARNING, logger="atom"):
        runner._settle_memory_plan("CUDA graph capture")
    assert "raised to 255.00GB" in caplog.text
    report = StageMemoryReport.from_wire(runner.memory_report())
    assert report.planned_peak == 255 * GIB and not report.exceeds_plan


def test_the_idle_peak_keeps_a_slack_above_it_by_default(runner_module, monkeypatch):
    # 255 GiB idle peak against a 250 GiB plan: the plan is the idle peak plus the
    # 1 GiB default slack, so live bytes that move a little leave the gate open
    runner = _settling_runner(runner_module, monkeypatch, 245 * GIB)
    monkeypatch.delenv("ATOM_STAGE_MEMORY_SLACK_GIB")
    runner._settle_memory_plan("CUDA graph capture")
    report = StageMemoryReport.from_wire(runner.memory_report())
    assert report.planned_peak == 256 * GIB and report.headroom == 1 * GIB
    wobbled = replace(report, allocated=report.allocated + int(0.78 * GIB))
    assert not wobbled.exceeds_plan
    assert replace(report, allocated=report.allocated + int(1.01 * GIB)).exceeds_plan


def test_a_stage_with_room_under_its_plan_keeps_the_plan(runner_module, monkeypatch):
    runner = _settling_runner(runner_module, monkeypatch, 235 * GIB)
    monkeypatch.setenv("ATOM_STAGE_MEMORY_SLACK_GIB", "1")
    runner._settle_memory_plan("CUDA graph capture")
    assert runner.memory_report()["planned_peak"] == 250 * GIB


def test_the_slack_never_takes_the_plan_past_where_the_margin_is_free(
    runner_module, monkeypatch
):
    total = 288 * GIB
    # idle peak = used + 10 GiB workspace = 0.5 GiB under total - margin
    used = total - margin_floor(total) - 10 * GIB - GIB // 2
    runner = _settling_runner(runner_module, monkeypatch, used)
    monkeypatch.setenv("ATOM_STAGE_MEMORY_SLACK_GIB", "8")
    runner._settle_memory_plan("CUDA graph capture")
    report = StageMemoryReport.from_wire(runner.memory_report())
    assert report.planned_peak == total - margin_floor(total)
    assert report.headroom == GIB // 2


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "33", "one GiB"])
def test_the_slack_env_refuses_values_outside_its_domain(monkeypatch, value):
    from atom.utils import envs

    monkeypatch.setenv("ATOM_STAGE_MEMORY_SLACK_GIB", value)
    with pytest.raises(ValueError, match="ATOM_STAGE_MEMORY_SLACK_GIB"):
        _ = envs.ATOM_STAGE_MEMORY_SLACK_GIB


def test_the_slack_env_defaults_to_one_gib_and_accepts_its_bounds(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_STAGE_MEMORY_SLACK_GIB", raising=False)
    assert envs.ATOM_STAGE_MEMORY_SLACK_GIB == 1.0
    for value, want in (("0", 0.0), ("32", 32.0), ("0.5", 0.5), ("", 1.0)):
        monkeypatch.setenv("ATOM_STAGE_MEMORY_SLACK_GIB", value)
        assert envs.ATOM_STAGE_MEMORY_SLACK_GIB == want


def test_the_plan_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_KV_MEMORY_PLAN", raising=False)
    assert envs.ATOM_KV_MEMORY_PLAN is False


def test_an_invalid_free_reading_falls_back_to_the_plans_non_torch(
    runner_module, monkeypatch
):
    runner = _settling_runner(runner_module, monkeypatch, 240 * GIB, free_valid=False)
    runner._settle_memory_plan("CUDA graph capture")
    assert runner.memory_report()["non_torch"] == 8 * GIB


@pytest.mark.parametrize(
    ("env_gib", "planned", "want"),
    [(0.0, False, 0.0), (4.0, False, 4.0), (0.0, True, 2.0), (4.0, True, 4.0)],
)
def test_one_torch_cap_keeps_the_larger_of_its_headroom_and_the_margin(
    runner_module, monkeypatch, env_gib, planned, want
):
    """The plan does not add a second cap: it raises `ATOM_TORCH_CAP_HEADROOM_GIB`'s
    headroom to its margin when the margin is larger."""
    from atom.utils import torch_reserved_cap

    monkeypatch.setenv("ATOM_TORCH_CAP_HEADROOM_GIB", str(env_gib))
    seen = {}
    monkeypatch.setattr(
        torch_reserved_cap,
        "apply",
        lambda headroom, room=0, cached=0: seen.setdefault("headroom", headroom),
    )
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.profiled_activation_bytes = GIB
    if planned:
        runner.memory_plan = StagePlan(
            total=200 * GIB,
            planned_peak=150 * GIB,
            workspace=GIB,
            non_torch=GIB,
            margin=2 * GIB,
            kv_bytes=GIB,
        )
    runner._cap_torch_allocator()
    assert seen["headroom"] == want


def test_a_plan_cap_with_the_switch_at_zero_is_lifted_for_a_recapture(
    runner_module, monkeypatch
):
    """The plan's margin set the cap: a recapture runs uncapped, then caps again."""
    from atom.utils import torch_reserved_cap

    monkeypatch.delenv("ATOM_TORCH_CAP_HEADROOM_GIB", raising=False)
    monkeypatch.setattr(torch_reserved_cap, "_capped", False)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (40 * GIB, 200 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 150 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 150 * GIB)
    fractions = []
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: fractions.append(fraction),
    )
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.profiled_activation_bytes = GIB
    runner.memory_plan = StagePlan(
        total=200 * GIB,
        planned_peak=150 * GIB,
        workspace=GIB,
        non_torch=GIB,
        margin=2 * GIB,
        kv_bytes=GIB,
    )
    capped = pytest.approx((200 - 10 - 2) / 200)
    assert runner._cap_torch_allocator() == capped
    torch_reserved_cap.lift()  # `capture_cudagraph`'s first step
    assert runner._cap_torch_allocator() == capped  # captured, or failed to eager
    assert fractions == [capped, 1.0, capped]


def test_no_report_before_a_plan(runner_module):
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    assert runner.memory_report() == {}
    runner._settle_memory_plan("anything")
