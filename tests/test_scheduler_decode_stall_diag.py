# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The decode stall a pinned save causes is counted and reported, and the
step resumes when the pin goes away. Mirrors test_scheduler's pinned-current case."""

import logging

from conftest import MockConfig
from test_scheduler import _OffloadMixinStub

from atom.kv_transfer.disaggregation.types import KVConnectorOutput, SaveOperationId
from atom.model_engine import kv_occupancy_diag
from atom.model_engine.scheduler import Scheduler


def _stalled_scheduler(seq_factory):
    sched = Scheduler(MockConfig(num_kvcache_blocks=1, kv_cache_block_size=4))
    pinned = seq_factory([1, 2, 3, 4])
    sched.add(pinned)
    sched.schedule()
    pinned.num_cached_tokens = pinned.num_prompt_tokens
    pinned.append_token(9)
    operation = SaveOperationId(pinned.id, 51)

    class _Connector(_OffloadMixinStub):
        is_producer = False
        is_offload = True
        _do_load = False

        def __init__(self):
            self.pending = {operation}

        def should_defer_free(self, seq):
            return seq is pinned and operation in self.pending

        def save_finished(self, value):
            self.pending.discard(value)

        def build_connector_meta(self):
            return None

        def save_pressure(self):
            return {
                "pinned": 1 if self.pending else 0,
                "inflight": len(self.pending),
                "budget_skips": 0,
                "held_dropped": 0,
            }

    sched.kv_connector = _Connector()
    return sched, pinned, operation


def test_blocked_decode_is_counted_and_attributed(seq_factory):
    sched, _pinned, _operation = _stalled_scheduler(seq_factory)
    assert sched.decode_blocked_steps == 0
    blocked, _ = sched.schedule()
    assert list(blocked.req_ids) == []
    assert sched.decode_blocked_steps == 1
    # The reason belongs to the step that was blocked; it is cleared afterwards, so
    # a later stall cannot inherit it.
    assert sched._decode_block_reason == ""
    assert kv_occupancy_diag.decode_block_reason(sched) == "decode_pages_pinned_by_save"
    snap = kv_occupancy_diag.snapshot(sched)
    assert (
        snap["dec_blocked"] == 1 and snap["save_pinned"] == 1 and snap["running"] == 1
    )


def test_stall_is_reported_when_the_pin_clears(seq_factory, monkeypatch, caplog):
    sched, _pinned, operation = _stalled_scheduler(seq_factory)
    clock = [5000.0]
    monkeypatch.setattr(kv_occupancy_diag.time, "monotonic", lambda: clock[0])
    sched._kv_occ_diag = None
    with caplog.at_level(logging.WARNING, logger="atom"):
        sched.schedule()  # blocked, stall starts
        clock[0] += 3.0
        sched.schedule()
        clock[0] += 1.5
        sched._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_saving={operation})
        )
        sched.schedule()  # preempts the (now free) request
        sched.kv_connector = None
        replacement = seq_factory([10, 11, 12, 13])
        sched.add(replacement)
        clock[0] += 0.1
        batch, _seqs = sched.schedule()  # a forward again: the stall is over
        assert list(batch.req_ids) == [replacement.id]
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "[KV-STALL] end dur=4.6s reason=decode_pages_pinned_by_save" in text


def test_block_reason_follows_the_actual_blocker(seq_factory):
    sched, _pinned, operation = _stalled_scheduler(seq_factory)
    assert kv_occupancy_diag.decode_block_reason(sched) == "decode_pages_pinned_by_save"
    sched.kv_connector.save_finished(operation)  # the save no longer pins anything
    sched.deferred_free_blocks = {7: [1]}
    assert kv_occupancy_diag.decode_block_reason(sched) == "decode_pages_deferred_free"
    sched.deferred_free_blocks = {}
    assert kv_occupancy_diag.decode_block_reason(sched) == "decode_no_free_pages"
    # a connector that keeps no save budget reports unknown, not zero
    sched.kv_connector = None
    snap = kv_occupancy_diag.snapshot(sched)
    assert snap["save_pinned"] == snap["save_inflight"] == snap["budget_skips"] == -1
