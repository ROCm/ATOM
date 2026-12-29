# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A stage's memory plan from measured bytes (`atom/model_engine/memory_plan.py`)."""

import pytest
import torch

from atom.model_engine import memory_plan
from atom.model_engine.memory_plan import (
    CONNECTOR_RESERVE,
    MemoryPlan,
    StageMemoryReport,
    StagePlan,
    margin_floor,
    measured_margin,
)

GIB = 1 << 30
TOTAL = 288 * GIB
DECODE_BLOCK = 1 << 18


def plan(**kw):
    fields = {
        "total": TOTAL,
        "budget": TOTAL,
        "peak_torch": 180 * GIB,
        "workspace": 2 * GIB,
        "non_torch": 8 * GIB,
        "reserves": (("cudagraph", GIB // 2), (CONNECTOR_RESERVE, 0)),
        "margin": margin_floor(TOTAL),
        "free": 100 * GIB,
    }
    fields.update(kw)
    return MemoryPlan(**fields)


def test_decode_entries_come_from_the_measured_peak_not_a_fixed_share():
    """At the operator's full cap the pool takes all HBM but the measured non-KV
    peak and the margin; a 0.95 + 2% formula leaves more than 16 GiB of it idle here."""
    p = plan(free=120 * GIB)
    free = p.total - p.margin - p.non_kv_peak
    entries = min(p.kv_by_budget, p.free_after_runtime) // DECODE_BLOCK
    assert entries == free // DECODE_BLOCK
    fixed_ratio = int(0.95 * TOTAL) - (p.non_kv_peak + int(TOTAL * 0.02))
    assert entries * DECODE_BLOCK - fixed_ratio > 16 * GIB
    # the measured margin is what stays free at the worst step
    stage = p.stage_plan(entries * DECODE_BLOCK)
    assert stage.total - stage.planned_peak >= p.margin


def test_the_utilization_flag_still_caps_the_plan():
    p = plan(budget=int(0.95 * TOTAL))
    assert p.kv_by_budget == int(0.95 * TOTAL) - p.non_kv_peak
    # and the margin binds a cap above it
    assert plan().kv_by_budget == TOTAL - margin_floor(TOTAL) - plan().non_kv_peak


def test_every_named_reserve_comes_off_the_plan():
    """The plan holds every allocation made after the pool, by name: dropping one
    from the sum would plan the pool into memory that is not there."""
    reserves = (("cudagraph", 3 * GIB), ("extra", 5 * GIB), (CONNECTOR_RESERVE, GIB))
    p = plan(reserves=reserves)
    assert p.reserved_bytes == 9 * GIB
    assert p.non_kv_peak == p.peak_torch + p.non_torch + 9 * GIB
    for i in range(len(reserves)):
        fewer = plan(reserves=reserves[:i] + reserves[i + 1 :])
        assert fewer.kv_by_budget - p.kv_by_budget == reserves[i][1]


def test_the_free_clamp_charges_the_worst_step_and_the_margin():
    p = plan(free=40 * GIB, workspace=10 * GIB, margin=3 * GIB)
    # the connector reserve is `connector_headroom`'s to take from free
    assert p.free_after_runtime == 40 * GIB - 10 * GIB - GIB // 2 - 3 * GIB
    assert plan(free=GIB, workspace=2 * GIB).free_after_runtime == 0


def test_the_margin_is_derived_from_the_measurement():
    assert margin_floor(TOTAL) == int(TOTAL * memory_plan.MARGIN_FLOOR_FRACTION)
    assert measured_margin(TOTAL, 0) == margin_floor(TOTAL)
    # a worst step that allocated outside torch on first use keeps as much again
    assert measured_margin(TOTAL, 9 * GIB) == 9 * GIB


def stage(planned_peak=250 * GIB, workspace=10 * GIB):
    return StagePlan(
        total=TOTAL,
        planned_peak=planned_peak,
        workspace=workspace,
        non_torch=8 * GIB,
        margin=margin_floor(TOTAL),
        kv_bytes=50 * GIB,
    )


def test_startup_refuses_when_the_worst_step_leaves_less_than_the_floor():
    s = stage()
    floor = margin_floor(TOTAL)
    # within plan: the plan's own peak is what the check holds it to
    assert s.predicted_peak(240 * GIB, 0) == s.planned_peak
    assert s.startup_shortfall(240 * GIB, 0) == 0
    # the device already holds more than planned: the worst step comes on top
    used = TOTAL - floor - 5 * GIB
    assert s.predicted_peak(used, 0) == used + 10 * GIB
    assert s.startup_shortfall(used, 0) == 5 * GIB
    # cached free blocks the allocator holds take the step's workspace first
    assert s.startup_shortfall(used, 10 * GIB) == 0


def test_startup_keeps_the_plans_margin():
    """A margin over the floor is free HBM the plan kept for what the worst step
    allocated outside torch: startup holds the stage to it, not to the floor."""
    s = StagePlan(
        total=TOTAL,
        planned_peak=TOTAL - 9 * GIB,
        workspace=0,
        non_torch=8 * GIB,
        margin=9 * GIB,
        kv_bytes=50 * GIB,
    )
    assert s.startup_shortfall(TOTAL - 9 * GIB, 0) == 0
    # 6 GiB free at the worst step clears the 1% floor, not the margin
    assert 6 * GIB > margin_floor(TOTAL)
    assert s.startup_shortfall(TOTAL - 6 * GIB, 0) == 3 * GIB


def report(allocated, non_torch=8 * GIB, workspace=10 * GIB, planned=250 * GIB):
    return StageMemoryReport(
        pp_rank=7,
        tp_rank=0,
        total=TOTAL,
        planned_peak=planned,
        workspace=workspace,
        margin=margin_floor(TOTAL),
        kv_bytes=50 * GIB,
        reserved=allocated + GIB,
        allocated=allocated,
        non_torch=non_torch,
    )


def test_a_stage_whose_next_step_passes_its_plan_stops_admission():
    """`stage_memory`: live bytes plus the worst step's workspace against the plan;
    the allocator's cached blocks do not count, so a drained stage reopens."""
    within = report(allocated=232 * GIB)
    over = report(allocated=233 * GIB)
    assert within.headroom == 0 and not within.exceeds_plan
    assert over.headroom == -GIB and over.exceeds_plan
    assert StageMemoryReport.from_wire(over.to_wire()) == over


def test_an_impossible_free_reading_is_not_trusted(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (5, 4))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 3)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 2)
    reading = memory_plan.read_device_memory()
    assert reading.free is None
    assert reading.non_torch(fallback=7) == 7
    assert reading.device_used(non_torch_fallback=7) == 10
    assert reading.cached_free == 1


def test_a_reading_carries_the_allocators_retries_and_ooms(monkeypatch):
    """A stage at its allocator cap frees its cache (a device sync) and retries
    before it raises; the counts make that visible."""
    stats = {"num_alloc_retries": 4, "num_ooms": 1}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1, 4))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 2)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 2)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device=None: stats)
    reading = memory_plan.read_device_memory()
    assert (reading.alloc_retries, reading.ooms) == (4, 1)


@pytest.mark.parametrize("free", [0, 1])
def test_a_valid_free_reading_gives_the_non_torch_bytes(monkeypatch, free):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (free, 4))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 2)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 2)
    reading = memory_plan.read_device_memory()
    assert reading.free == free
    assert reading.non_torch(fallback=99) == 4 - free - 2


def test_the_settled_peak_is_the_idle_peak_plus_the_slack_inside_the_margin():
    from atom.model_engine.memory_plan import settled_planned_peak

    total, margin = 288 * GIB, margin_floor(288 * GIB)
    settle = lambda planned, idle, slack: settled_planned_peak(
        planned * GIB, idle * GIB, total, margin, slack * GIB
    )
    assert settle(250, 255, 1) == 256 * GIB  # idle past the plan: idle + slack
    assert settle(250, 250, 1) == 251 * GIB  # no headroom: slack made
    assert settle(250, 245, 1) == 250 * GIB  # room enough: the plan stays
    assert settle(250, 255, 0) == 255 * GIB  # no slack: the plain idle peak
    assert settle(250, 284, 8) == total - margin  # capped where the margin ends
    assert settle(250, 287, 8) == 287 * GIB  # past it already: never below idle
    assert settle(250, 255, -3) == 255 * GIB  # a negative slack is none
