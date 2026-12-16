# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PP_COALESCE_SMALL: the PP head holds a small launch only while the
pipeline is already busy, and only for a bounded time."""

from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.model_engine import pp_engine_core
    from atom.model_engine.pp_engine_core import PPEngineCoreProc


def head(monkeypatch, *, on=True, inflight=4, pending=500, clock=None):
    monkeypatch.setenv("ATOM_PP_COALESCE_SMALL", "1" if on else "0")
    monkeypatch.setenv("ATOM_PP_COALESCE_MIN_INFLIGHT", "4")
    monkeypatch.setenv("ATOM_PP_COALESCE_TOKENS", "2048")
    monkeypatch.setenv("ATOM_PP_COALESCE_MAX_MS", "10")
    now = clock if clock is not None else [100.0]
    monkeypatch.setattr(pp_engine_core.time, "monotonic", lambda: now[0])
    core = PPEngineCoreProc.__new__(PPEngineCoreProc)
    core._in_flight = [object()] * inflight
    core.scheduler = SimpleNamespace(
        _waiting_new_token_count=lambda: pending,
        _partial_prefill_remaining_tokens=lambda: 0,
    )
    return core, now


def test_off_never_holds(monkeypatch):
    core, _ = head(monkeypatch, on=False)
    assert not core._holds_small_launch()


@pytest.mark.parametrize("inflight", [0, 3])
def test_a_pipeline_short_of_the_depth_is_never_held(monkeypatch, inflight):
    core, _ = head(monkeypatch, inflight=inflight)
    assert not core._holds_small_launch()


@pytest.mark.parametrize("pending", [0, 2048, 9000])
def test_nothing_or_a_full_step_queued_is_not_held(monkeypatch, pending):
    core, _ = head(monkeypatch, pending=pending)
    assert not core._holds_small_launch()


def test_a_small_launch_is_held_for_at_most_the_window(monkeypatch):
    core, now = head(monkeypatch)
    assert core._holds_small_launch()
    now[0] += 0.009
    assert core._holds_small_launch()
    now[0] += 0.002  # 11 ms from the first held pass
    assert not core._holds_small_launch()
    # The window restarts from the next held pass.
    assert core._holds_small_launch()


def test_the_window_restarts_once_the_queue_fills(monkeypatch):
    core, now = head(monkeypatch)
    assert core._holds_small_launch()
    core.scheduler._waiting_new_token_count = lambda: 4096
    assert not core._holds_small_launch()
    core.scheduler._waiting_new_token_count = lambda: 100
    now[0] += 0.009
    assert core._holds_small_launch()  # a fresh window, not 9 ms into the old
