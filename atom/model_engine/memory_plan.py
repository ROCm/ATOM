# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A stage's memory plan, from measured bytes (`ATOM_KV_MEMORY_PLAN`): what its KV
pool may take, and whether the stage still fits it while serving (the PP head's
``stage_memory`` gate)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

# Free HBM a stage keeps at its planned peak, for what no startup step allocates.
MARGIN_FLOOR_FRACTION = 0.01
# The reserve `agree_kv_budget` takes from free HBM itself.
CONNECTOR_RESERVE = "kv_connector"


def margin_floor(total: int) -> int:
    """The least free HBM a stage may keep at its planned peak."""
    return int(total * MARGIN_FLOOR_FRACTION)


def settled_planned_peak(
    planned_peak: int, idle_peak: int, total: int, margin: int, slack: int
) -> int:
    """The plan's peak once startup is over: at least the idle stage's next step peak
    (bytes allocated after the plan stay), and ``slack`` above it, so a stage whose live
    bytes move a little between steps (the last stage's held outputs) does not close
    its gate against a peak set at its own high point. Never above where the margin
    stops being free (``total - margin``), and never below the idle peak itself: a
    stage already past that is refused at startup, not here."""
    return max(planned_peak, idle_peak, min(idle_peak + max(slack, 0), total - margin))


def measured_margin(total: int, lazy_non_torch: int) -> int:
    """The floor, or what the worst step allocated outside torch on first use if more:
    a serving step of another shape can allocate as much again."""
    return max(margin_floor(total), lazy_non_torch)


@dataclass(frozen=True)
class MemoryPlan:
    """The inputs of one stage's KV budget, every byte measured or named."""

    total: int
    # The operator's cap, ``--gpu-memory-utilization`` x total.
    budget: int
    # Weights and persistent buffers plus the worst step's torch high-water.
    peak_torch: int
    # What the worst step allocates on top of the steady state.
    workspace: int
    non_torch: int
    # Allocated after the KV pool is sized, by name.
    reserves: tuple[tuple[str, int], ...]
    margin: int
    # Free HBM measured with the worst step's workspace released.
    free: int

    @property
    def reserved_bytes(self) -> int:
        return sum(nbytes for _, nbytes in self.reserves)

    @property
    def non_kv_peak(self) -> int:
        return self.peak_torch + self.non_torch + self.reserved_bytes

    @property
    def kv_by_budget(self) -> int:
        """KV bytes the cap allows once the non-KV peak and the margin are kept."""
        return min(self.budget, self.total - self.margin) - self.non_kv_peak

    @property
    def free_after_runtime(self) -> int:
        """KV bytes free HBM allows: what the worst step and the reserves (but the
        connector's) take again, and the margin, come off what is free now."""
        later = sum(n for name, n in self.reserves if name != CONNECTOR_RESERVE)
        return max(self.free - self.workspace - later - self.margin, 0)

    def stage_plan(self, kv_bytes: int) -> StagePlan:
        return StagePlan(
            total=self.total,
            planned_peak=self.non_kv_peak + kv_bytes,
            workspace=self.workspace,
            non_torch=self.non_torch,
            margin=self.margin,
            kv_bytes=kv_bytes,
        )


@dataclass(frozen=True)
class StagePlan:
    """What a stage planned to hold at its worst step, the KV pool included."""

    total: int
    planned_peak: int
    workspace: int
    non_torch: int
    margin: int
    kv_bytes: int
    # Free blocks the CUDA graphs' pools keep after startup (`graph_pool_free`).
    graph_pool_free: int = 0

    def predicted_peak(self, device_used: int, cached_free: int) -> int:
        """The stage at its worst step from now: what the device holds plus the
        workspace its cached free blocks cannot hold, and never below the plan."""
        step = device_used + max(self.workspace - cached_free, 0)
        return max(self.planned_peak, step)

    def startup_shortfall(self, device_used: int, cached_free: int) -> int:
        """Bytes by which the stage's worst step leaves less than its margin free."""
        free = self.total - self.predicted_peak(device_used, cached_free)
        return max(self.margin - free, 0)


@dataclass(frozen=True)
class StageMemoryReport:
    """A stage's live bytes against its plan, as its PP head reads them."""

    pp_rank: int
    tp_rank: int
    total: int
    planned_peak: int
    workspace: int
    margin: int
    kv_bytes: int
    reserved: int
    allocated: int
    non_torch: int
    # torch's mallocs that freed its cache to retry (a device sync), and that failed.
    alloc_retries: int = 0
    ooms: int = 0
    graph_pool_free: int = 0

    @property
    def next_step_peak(self) -> int:
        """Live bytes, the graph pools' free blocks their replays fill, and the
        worst step's workspace: the stage's next step at most."""
        return self.allocated + self.graph_pool_free + self.non_torch + self.workspace

    @property
    def headroom(self) -> int:
        """Bytes the next step may still grow by before the stage passes its plan."""
        return self.planned_peak - self.next_step_peak

    @property
    def exceeds_plan(self) -> bool:
        """Admitting more work could push this stage past its plan (``stage_memory``)."""
        return self.headroom < 0

    def to_wire(self) -> dict:
        return asdict(self)

    @classmethod
    def from_wire(cls, wire: dict) -> StageMemoryReport:
        return cls(**wire)


@dataclass(frozen=True)
class DeviceMemory:
    """One reading of the device and its torch allocator; ``free`` None when the
    driver's answer is not a free byte count (more free than total)."""

    total: int
    free: int | None
    reserved: int
    allocated: int
    alloc_retries: int = 0
    ooms: int = 0

    @property
    def cached_free(self) -> int:
        return max(self.reserved - self.allocated, 0)

    def non_torch(self, fallback: int) -> int:
        if self.free is None:
            return fallback
        return max(self.total - self.free - self.reserved, 0)

    def device_used(self, non_torch_fallback: int) -> int:
        return self.reserved + self.non_torch(non_torch_fallback)


def graph_pool_free() -> int:
    """Free blocks of every pool but the default one (the CUDA graphs'): an eager
    step cannot allocate from them, and a replay fills them."""
    return sum(
        seg["total_size"] - seg["allocated_size"]
        for seg in torch.cuda.memory_snapshot()
        if tuple(seg["segment_pool_id"]) != (0, 0)
    )


def read_device_memory(device=None) -> DeviceMemory:
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    return DeviceMemory(
        total=int(total),
        free=int(free) if 0 <= free <= total else None,
        reserved=int(torch.cuda.memory_reserved(device)),
        allocated=int(torch.cuda.memory_allocated(device)),
        alloc_retries=int(stats.get("num_alloc_retries", 0)),
        ooms=int(stats.get("num_ooms", 0)),
    )


__all__ = [
    "CONNECTOR_RESERVE",
    "DeviceMemory",
    "MemoryPlan",
    "StageMemoryReport",
    "StagePlan",
    "graph_pool_free",
    "margin_floor",
    "measured_margin",
    "read_device_memory",
    "settled_planned_peak",
]
