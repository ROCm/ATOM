# SPDX-License-Identifier: MIT
"""Prefill pull (`ATOM_PREFILL_PULL`): what a rank reports it can take, and what
the CoreManager's ledger makes of it."""

import sys
from queue import Queue
from types import ModuleType, SimpleNamespace

import pytest

from atom.model_engine.engine_core_protocol import EngineCoreRequestType
from atom.model_engine.prefill_pull import (
    PullLedger,
    RankPull,
    pull_charge,
    pull_room,
    scheduled_prefill_tokens,
)


def _scheduler(waiting=(), running=(), budget=1000, max_num_seqs=8):
    """A scheduler whose every waiting or running request has `seq.left` prefill
    tokens to compute."""
    return SimpleNamespace(
        waiting=list(waiting),
        running=list(running),
        max_num_batched_tokens=budget,
        max_num_seqs=max_num_seqs,
        pending_prefill_tokens=lambda seq, estimate: seq.left,
    )


def _seq(left, **fields):
    seq = SimpleNamespace(
        left=left, status=None, num_completion_tokens=0, is_partial_prefill=False
    )
    vars(seq).update(fields)
    return seq


def test_an_idle_rank_asks_for_a_full_step():
    assert pull_room(_scheduler(), 0, 1.0) == (1000, 8, 0)


def test_room_is_what_the_backlog_after_this_step_leaves():
    # 600 run now and 300 wait: after the step 300 are left, so 700 more fit.
    scheduler = _scheduler(waiting=[_seq(300)], running=[_seq(600)])
    assert pull_room(scheduler, 600, 1.0) == (700, 6, 900)
    # Nothing scheduled (the rank is blocked): the whole backlog stays.
    assert pull_room(scheduler, 0, 1.0) == (100, 6, 900)


def test_room_never_goes_below_zero_and_scales_with_the_horizon():
    scheduler = _scheduler(waiting=[_seq(900), _seq(900)], running=[_seq(1000)])
    assert pull_room(scheduler, 1000, 1.0) == (0, 5, 2800)
    assert pull_room(scheduler, 1000, 2.0) == (200, 5, 2800)


def test_a_full_rank_has_no_slot():
    scheduler = _scheduler(waiting=[_seq(1)] * 3, running=[_seq(1)] * 6)
    assert pull_room(scheduler, 6, 1.0)[1] == 0


def test_a_decoding_request_holds_a_slot_and_no_backlog():
    decoding = _seq(0, num_completion_tokens=5)
    assert pull_room(_scheduler(running=[decoding]), 0, 1.0) == (1000, 7, 0)


@pytest.mark.parametrize(
    ("result", "tokens"),
    [
        (None, 0),
        ((None, {}), 0),
        ((SimpleNamespace(total_tokens_num_prefill=7), {}), 7),
    ],
)
def test_scheduled_prefill_tokens_reads_every_schedule_result(result, tokens):
    assert scheduled_prefill_tokens(result) == tokens


@pytest.mark.parametrize(
    ("params", "charge"),
    [
        (None, 100),
        ({}, 100),
        ({"est_cached_tokens": 60}, 40),
        ({"est_cached_tokens": 500}, 0),
        ({"est_cached_tokens": True}, 100),
        ({"est_cached_tokens": "60"}, 100),
        ({"est_cached_tokens": -1}, 100),
    ],
)
def test_a_request_is_charged_its_prompt_less_the_expected_reuse(params, charge):
    assert pull_charge(100, params) == charge


def _sent(tokens, **params):
    return SimpleNamespace(num_prompt_tokens=tokens, kv_transfer_params=params or None)


def test_a_rank_that_has_not_reported_is_not_in_the_snapshot():
    ledger = PullLedger(2)
    ledger.note_sent(0, [_sent(10)])
    assert ledger.snapshot() == []
    ledger.on_report(1, 0, 1000, 8, 0)
    assert ledger.snapshot() == [RankPull(1, 1000, 8, 0)]


def test_what_was_sent_after_a_report_comes_off_it():
    ledger = PullLedger(1)
    ledger.on_report(0, 0, 1000, 8, 0)
    ledger.note_sent(0, [_sent(300), _sent(200, est_cached_tokens=150)])
    assert ledger.snapshot() == [RankPull(0, 650, 6, 350)]
    # The rank ingested the first: its report counts it, the second is on its way.
    ledger.on_report(0, 1, 700, 7, 300)
    assert ledger.snapshot() == [RankPull(0, 650, 6, 350)]
    ledger.on_report(0, 2, 650, 6, 350)
    assert ledger.snapshot() == [RankPull(0, 650, 6, 350)]


def test_a_report_made_before_the_send_was_counted_still_pops_it():
    # The rank ingested and reported before `note_sent` ran.
    ledger = PullLedger(1)
    ledger.on_report(0, 1, 700, 7, 300)
    ledger.note_sent(0, [_sent(300)])
    assert ledger.snapshot() == [RankPull(0, 700, 7, 300)]


def test_more_on_the_way_than_room_asks_for_nothing():
    ledger = PullLedger(1)
    ledger.on_report(0, 0, 100, 1, 0)
    ledger.note_sent(0, [_sent(300), _sent(300)])
    assert ledger.snapshot() == [RankPull(0, 0, 0, 600)]


def _engine(monkeypatch, scheduler, horizon=1.0):
    # The pull report builds no AITER-backed worker RPC manager: the import
    # boundary of the engine scheduling tests.
    async_proc = ModuleType("atom.model_engine.async_proc")
    async_proc.AsyncIOProcManager = object
    monkeypatch.setitem(sys.modules, "atom.model_engine.async_proc", async_proc)
    from atom.model_engine import engine_core

    engine = engine_core.EngineCore.__new__(engine_core.EngineCore)
    engine.output_queue = Queue()
    engine._ingested_seqs = 3
    engine._pull_horizon = horizon
    engine.scheduler = scheduler
    return engine


def test_the_engine_reports_after_a_schedule_and_only_a_change(monkeypatch):
    scheduler = _scheduler(waiting=[_seq(300)], running=[_seq(600)])
    engine = _engine(monkeypatch, scheduler)
    engine._report_prefill_pull(600)
    assert engine.output_queue.get_nowait() == ("PREFILL_PULL", (3, 700, 6, 900))
    engine._report_prefill_pull(600)
    assert engine.output_queue.empty()
    scheduler.waiting.clear()
    engine._report_prefill_pull(600)
    assert engine.output_queue.get_nowait() == ("PREFILL_PULL", (3, 1000, 7, 600))


def test_an_idle_loop_reports_at_most_every_interval(monkeypatch):
    scheduler = _scheduler()
    engine = _engine(monkeypatch, scheduler)
    engine._report_prefill_pull(now=10.0)
    assert engine.output_queue.get_nowait() == ("PREFILL_PULL", (3, 1000, 8, 0))
    scheduler.waiting.append(_seq(400))
    engine._report_prefill_pull(now=10.0 + engine.BACKLOG_REPORT_INTERVAL_S / 2)
    assert engine.output_queue.empty()
    engine._report_prefill_pull(now=10.0 + engine.BACKLOG_REPORT_INTERVAL_S)
    assert engine.output_queue.get_nowait() == ("PREFILL_PULL", (3, 600, 7, 400))


def test_a_held_engine_asks_for_nothing(monkeypatch):
    engine = _engine(monkeypatch, _scheduler())
    engine._report_prefill_pull(held=True, now=1.0)
    assert engine.output_queue.get_nowait() == ("PREFILL_PULL", (3, 0, 8, 0))


def test_the_reuse_a_router_expected_stands_for_a_request_and_is_not_kept(monkeypatch):
    scheduler = _scheduler()
    engine = _engine(monkeypatch, scheduler)
    seq = SimpleNamespace(
        num_tokens=1000,
        dp_est_cached_tokens=0,
        kv_transfer_params={"est_cached_tokens": 600},
    )
    engine._recent_request_ids = []
    engine._note_routed_requests([seq])
    assert seq.dp_est_cached_tokens == 600
    # The scheduler notes what the request reused for a CoreManager that
    # routes by it; this engine's takes none.
    scheduler.dp_reuse_reports = [(1, 512)]
    scheduler.postprocess = lambda seqs, fwd_out, stream_output_queue, batch: []
    engine.stream_output_queue = Queue()
    engine._postprocess([], None, None)
    assert scheduler.dp_reuse_reports == []


def test_an_engine_without_prefill_pull_reports_nothing(monkeypatch):
    engine = _engine(monkeypatch, _scheduler(), horizon=None)
    engine._report_prefill_pull(600)
    engine._report_prefill_pull(now=1.0)
    assert engine.output_queue.empty()


def _manager(pull):
    from atom.model_engine.engine_core_mgr import CoreManager

    manager = CoreManager.__new__(CoreManager)
    manager.label = "CoreManager"
    manager._pull = pull
    manager.sent = []
    manager._send_request = lambda rank, frame: manager.sent.append((rank, frame))
    return manager


def test_the_manager_counts_each_add_it_sends_and_tells_its_listener():
    manager = _manager(PullLedger(2))
    heard = []
    manager._pull_notify_fn = lambda: heard.append(manager.prefill_pull())
    manager._note_prefill_pull(1, (0, 1000, 8, 0))
    assert heard == [[RankPull(1, 1000, 8, 0)]]
    manager._send_add(1, [_sent(400)], b"frame")
    assert manager.sent == [(1, b"frame")]
    assert manager.prefill_pull() == [RankPull(1, 600, 7, 400)]


def test_a_manager_without_prefill_pull_sends_as_before():
    manager = _manager(None)
    manager._send_add(0, [_sent(400)], b"frame")
    manager._note_prefill_pull(0, (0, 1000, 8, 0))
    assert manager.sent == [(0, b"frame")]
    assert manager.prefill_pull() is None


def test_prefill_pull_has_a_wire_type_of_its_own():
    values = [kind.value for kind in EngineCoreRequestType]
    assert len(values) == len(set(values))
    assert EngineCoreRequestType.PREFILL_PULL.value == b"\x0d"
