# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests for the scheduler stall watchdog's deferred-output flush handling."""

from __future__ import annotations

import logging

from atom.model_engine import f1_diag


class _Batch:
    is_dummy_run = False


class _KV:
    def eviction_stats(self):
        return {
            "blocks_used": 10,
            "blocks_total": 100,
            "blocks_free": 90,
            "blocks_free_reusable": 0,
        }


class _BM:
    kv = _KV()
    swa = None


class _FakeSched:
    def __init__(self, owes: bool, running: int = 1):
        self.running = [object() for _ in range(running)]
        self.waiting = []
        self.block_manager = _BM()
        self.kv_connector = None
        self._num_parked_remote_kv = 0
        self._partial_prefill_count = 0
        self.f1_decode_blocked_steps = 0
        self._checkpoint_holds = {}
        self._inflight_prefix_wait = {}
        self._inflight_token_block = set()
        self.admission_policy = None
        self.prefill_delayer = None
        self._f1_block_reason = ""
        self._owes = owes

    def owes_output(self):
        return self._owes


def test_stall_threshold_is_unchanged():
    assert f1_diag.STALL_MIN_S == 1.0


def test_owed_output_flush_tick_is_progress_not_stall(caplog):
    sched = _FakeSched(owes=True)
    with caplog.at_level(logging.INFO, logger="atom"):
        f1_diag.on_schedule(sched, (_Batch(), {}))
        assert sched._f1_diag.stall_since is None
        assert sched._f1_diag.stalls == 0
        sched._f1_diag.last_fwd -= 2.0
        f1_diag.on_schedule(sched, (_Batch(), {}))
    assert sched._f1_diag.stall_since is None
    assert any("[KV-FLUSH]" in rec.getMessage() for rec in caplog.records)


def test_none_result_with_owed_output_is_progress():
    sched = _FakeSched(owes=True)
    f1_diag.on_schedule(sched, None)
    assert sched._f1_diag.stall_since is None
    assert sched._f1_diag.stalls == 0


def test_real_empty_batch_still_reports_stall(caplog):
    sched = _FakeSched(owes=False)
    sched._f1_block_reason = "decode_pages_pinned_by_save"
    with caplog.at_level(logging.WARNING, logger="atom"):
        f1_diag.on_schedule(sched, (_Batch(), {}))
        assert sched._f1_diag.stall_since is not None
        assert sched._f1_diag.stalls == 0
        sched._f1_diag.stall_since -= 2.0
        f1_diag.on_schedule(sched, (_Batch(), {1: object()}))
    assert sched._f1_diag.stall_since is None
    assert sched._f1_diag.stalls == 1
    assert any("[KV-STALL] end" in rec.getMessage() for rec in caplog.records)
    assert any(
        "reason=decode_pages_pinned_by_save" in rec.getMessage()
        for rec in caplog.records
    )
