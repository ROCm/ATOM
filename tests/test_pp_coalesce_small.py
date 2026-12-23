# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A P/D prefill server's PP head holds a small launch only while the
pipeline is already busy, and only for a bounded time."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.model_engine import small_launch_coalescing
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
    from atom.model_engine.small_launch_coalescing import SmallLaunchCoalescing


def head(
    monkeypatch,
    *,
    producer=True,
    inflight=4,
    pending=500,
    clock=None,
    pp_size=4,
    max_batched=8192,
):
    now = clock if clock is not None else [100.0]
    monkeypatch.setattr(small_launch_coalescing.time, "monotonic", lambda: now[0])
    core = PPEngineCoreProc.__new__(PPEngineCoreProc)
    core.launch_hold = SmallLaunchCoalescing() if producer else None
    core.pp_size = pp_size
    core._in_flight = [object()] * inflight
    core.scheduler = SimpleNamespace(
        max_num_batched_tokens=max_batched,
        _waiting_new_token_count=lambda: pending,
        _partial_prefill_remaining_tokens=lambda: 0,
    )
    return core, now


def held(core) -> bool:
    """The head's hold decision, as `_pp_head_step` asks it."""
    hold = core.launch_hold
    return hold is not None and hold.holds(
        len(core._in_flight), core.pp_size, core.scheduler
    )


@pytest.mark.parametrize("inflight", [0, 3])
def test_a_pipeline_short_of_the_depth_is_never_held(monkeypatch, inflight):
    core, _ = head(monkeypatch, inflight=inflight)
    assert not held(core)


def test_a_pp8_pipeline_holds_only_with_every_stage_busy(monkeypatch):
    # Eight stages: four in flight leave four stages idle.
    core, _ = head(monkeypatch, inflight=4, pp_size=8)
    assert not held(core)
    core, _ = head(monkeypatch, inflight=7, pp_size=8)
    assert not held(core)
    core, _ = head(monkeypatch, inflight=8, pp_size=8)
    assert held(core)


@pytest.mark.parametrize("pending", [0, 2048, 9000])
def test_nothing_or_a_full_step_queued_is_not_held(monkeypatch, pending):
    core, _ = head(monkeypatch, pending=pending)
    assert not held(core)


def test_a_queue_that_fills_a_smaller_step_budget_is_not_held(monkeypatch):
    # A 1024-token step budget: 1024 queued fill the next step already.
    core, _ = head(monkeypatch, pending=1024, max_batched=1024)
    assert not held(core)
    core, _ = head(monkeypatch, pending=500, max_batched=1024)
    assert held(core)


def test_a_small_launch_is_held_for_at_most_the_window(monkeypatch):
    core, now = head(monkeypatch)
    assert held(core)
    now[0] += 0.009
    assert held(core)
    now[0] += 0.002  # 11 ms from the first held pass
    assert not held(core)
    # The window restarts from the next held pass.
    assert held(core)


def test_the_window_restarts_once_the_queue_fills(monkeypatch):
    core, now = head(monkeypatch)
    assert held(core)
    core.scheduler._waiting_new_token_count = lambda: 4096
    assert not held(core)
    core.scheduler._waiting_new_token_count = lambda: 100
    now[0] += 0.009
    assert held(core)  # a fresh window, not 9 ms into the old


def test_a_non_producer_head_never_holds(monkeypatch):
    core, _ = head(monkeypatch, producer=False)
    assert not held(core)


class _Launched(Exception):
    """The head asked the scheduler for a step: it did not hold."""


@pytest.mark.parametrize("pp_size", [2, 4])
def test_a_head_capped_at_the_stage_count_never_holds(monkeypatch, pp_size):
    """With the default cap (in flight <= stage count, no IPC boundary) the
    head reaches the hold check with fewer than 4 batches in flight: a
    PP<=4 pipeline launches as it always did."""
    core, _ = head(monkeypatch, inflight=pp_size - 1, pp_size=pp_size)
    core.pp_max_inflight = pp_size

    def schedule():
        raise _Launched

    core.scheduler.schedule = schedule
    with pytest.raises(_Launched):
        core._pp_head_step()


def test_a_held_head_launches_nothing_below_a_raised_cap(monkeypatch):
    """With an in-flight cap above the stage count (an IPC boundary raises it),
    a held head asks the scheduler for no step at all: the hold is checked
    before `schedule()` takes a batch off the queue."""
    core, _ = head(monkeypatch)  # producer, 4 in flight, 4 stages, 500 queued
    core.pp_max_inflight = 8
    assert held(core)
    core.launch_hold = SmallLaunchCoalescing()  # a fresh window

    def schedule():
        raise _Launched

    core.scheduler.schedule = schedule
    core.runner_mgr = MagicMock()
    core._poll_kv_transfer_progress = lambda: None
    core._poll_dynamic_chunking_calibration = lambda: None
    core._collect_pp_completions = lambda poll_ms: None
    core._pp_head_step()
    core.runner_mgr.call_func.assert_called_once_with("flush_pp_send", wait_out=True)


_ROLES = {
    "producer": {"kv_connector": "mooncake", "kv_role": "kv_producer"},
    "decode": {"kv_connector": "mooncake", "kv_role": "kv_consumer"},
    "offload": {"kv_connector": "mooncake_store", "kv_role": "kv_producer"},
    "mixed": {},
}


@pytest.mark.parametrize(
    ("rank", "role", "coalesces"),
    [
        (0, "producer", True),
        (0, "decode", False),
        (0, "offload", False),  # an offload tier's kv_producer is no P/D role
        (0, "mixed", False),
        (1, "producer", False),
    ],
)
def test_only_a_producers_head_coalesces(monkeypatch, rank, role, coalesces):
    """The real constructor decides it from its config's P/D role
    (`pd_roles`): a P/D prefill server's PP head, never a decode or mixed head,
    never a downstream stage."""
    monkeypatch.setenv("ATOM_PP_IPC", "0")

    def engine_core_init(self, config, input_address, output_address):
        self.label = "pp-stage"
        self.scheduler = SimpleNamespace(
            block_manager=SimpleNamespace(enable_prefix_caching=False),
        )

    monkeypatch.setitem(
        PPEngineCoreProc.__init__.__globals__, "PPStageTransport", MagicMock()
    )
    monkeypatch.setattr(PPEngineCoreProc.__bases__[0], "__init__", engine_core_init)
    config = SimpleNamespace(
        pipeline_parallel_size=2,
        tensor_parallel_size=1,
        kv_transfer_config=_ROLES[role],
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=rank, pp_meta_addrs=[], pp_token_addr=""
        ),
    )
    core = PPEngineCoreProc(config, "in", "out")
    assert (core.launch_hold is not None) is coalesces
