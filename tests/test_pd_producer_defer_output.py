# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A P/D producer, also one with recurrent state, keeps deferred output
(in-flight prefill) unless PP > 1 and holds each request's T0 instead of
decoding it. There is no opt-out switch.

Covers the one decision (`defers_output`), the scheduler's hold (never decoded,
never preempted, released by its T0 or its end), the runner taking the
previous step's ids on a step that samples nothing, the engine's idle flush and
the state copy queued behind the final chunk only. CPU only.
"""

import logging
from collections import OrderedDict, deque
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import MockConfig

from atom.model_engine.scheduler import (
    ScheduledBatchOutput,
    Scheduler,
    defers_output,
)
from atom.model_engine.sequence import SequenceStatus
from atom.sampling_params import SamplingParams

PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
CONSUMER = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}


def _cfg(kv, pp=1):
    return SimpleNamespace(pipeline_parallel_size=pp, kv_transfer_config=kv)


# ── defers_output ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("kv", [PRODUCER, CONSUMER, {}])
def test_every_role_defers_unless_under_pp(kv):
    assert defers_output(_cfg(kv)) is True
    # Never under PP (Kimi-K3 PP2 verifies its own drafts on the host path).
    assert defers_output(_cfg(kv, pp=2)) is False


# ── Scheduler: the held T0 ──────────────────────────────────────────────────


def _sched(hold=True, **overrides):
    config = {
        "num_kvcache_blocks": 32,
        "kv_cache_block_size": 4,
        "max_num_batched_tokens": 64,
        "max_model_len": 64,
        **overrides,
    }
    sched = Scheduler(MockConfig(**config))
    assert sched.is_deferred_out
    # The decision itself is `defers_output` + the producer role (above); a
    # producer scheduler needs a connector, so the hold is armed directly.
    sched.holds_t0 = hold
    return sched


def _out(ids_tokens, deferred=True):
    req_ids = [rid for rid, _ in ids_tokens]
    n = len(req_ids)
    return ScheduledBatchOutput(
        req_ids=req_ids,
        token_ids=[tuple(tok) for _, tok in ids_tokens],
        num_rejected=np.zeros(n, np.int32),
        num_bonus=np.zeros(n, np.int32),
        draft_token_ids=None,
        is_deferred_out=deferred,
    )


def _prefill_to_held(sched, seq_factory, max_tokens=1, prompt=6):
    seq = seq_factory(
        list(range(prompt)), sampling_params=SamplingParams(max_tokens=max_tokens)
    )
    sched.add(seq)
    batch, seqs = sched.schedule()
    assert batch.total_seqs_num_prefill == 1 and seq.id in seqs
    # Deferred: this step's output is the previous step's (nothing yet).
    finished = sched.postprocess(list(seqs.values()), _out([]), batch=batch)
    assert finished == []
    return seq


def _scheduled_ids(result):
    if result is None or result[0] is None:
        return []
    return list(result[0].req_ids)


def test_a_final_chunk_holds_its_request_until_t0(seq_factory):
    sched = _sched()
    seq = _prefill_to_held(sched, seq_factory)
    assert sched.has_held_t0() and seq.id in sched._t0_inflight
    assert list(seq.output_tokens) == [sched.eos_token_id]  # the placeholder

    # Not decoded for its T0: the decode that would write T0 into its state.
    assert seq.id not in _scheduled_ids(sched.schedule())
    assert seq in sched.running
    # Not preemptable while its T0 is in flight.
    assert not sched._is_preemptable(seq)
    assert not sched.preempt(seq)

    # T0 arrives with a later step (a flush: no batch) and finishes it.
    finished = sched.postprocess((), _out([(seq.id, (42,))]), batch=None)
    assert finished == [seq]
    assert list(seq.output_tokens) == [42]
    assert seq.leave_reason == "max_tokens"
    assert not sched.has_held_t0()


def test_a_request_with_more_tokens_decodes_after_its_t0(seq_factory):
    sched = _sched()
    seq = _prefill_to_held(sched, seq_factory, max_tokens=3)
    assert seq.id not in _scheduled_ids(sched.schedule())
    sched.postprocess((), _out([(seq.id, (42,))]), batch=None)
    assert not sched.has_held_t0()
    assert list(seq.output_tokens) == [42]
    # Now an ordinary decode, from the host's T0.
    assert _scheduled_ids(sched.schedule()) == [seq.id]


def test_an_aborted_held_request_ends_without_its_t0(seq_factory):
    sched = _sched()
    seq = _prefill_to_held(sched, seq_factory)
    assert sched.abort_request(seq.id)
    finished = sched.postprocess((), _out([]), batch=None)
    assert finished == [seq]
    assert not sched.has_held_t0()
    # A late T0 for it lands on nothing.
    assert sched.postprocess((), _out([(seq.id, (42,))]), batch=None) == []


def test_a_hold_whose_request_left_running_is_dropped(seq_factory):
    sched = _sched()
    _prefill_to_held(sched, seq_factory)
    sched.running = deque()
    sched.postprocess((), _out([]), batch=None)
    assert not sched.has_held_t0()


def test_a_middle_chunk_is_not_held(seq_factory):
    sched = _sched(max_num_batched_tokens=16, enable_chunked_prefill=True)
    seq = seq_factory(list(range(40)), sampling_params=SamplingParams(max_tokens=1))
    sched.add(seq)
    batch, seqs = sched.schedule()
    assert list(batch.is_final_chunk) == [False]
    sched.postprocess(list(seqs.values()), _out([]), batch=batch)
    assert not sched.has_held_t0()
    # Its last chunk is what holds it.
    for _ in range(3):
        batch, seqs = sched.schedule()
        sched.postprocess(list(seqs.values()), _out([]), batch=batch)
        if list(batch.is_final_chunk) == [True]:
            break
    assert sched._t0_inflight == {seq.id}


def test_a_scheduler_without_the_hold_decodes_for_its_t0(seq_factory):
    sched = _sched(hold=False)
    seq = _prefill_to_held(sched, seq_factory)
    assert not sched.has_held_t0()
    # A non-producer's deferred path: the next step decodes it.
    assert _scheduled_ids(sched.schedule()) == [seq.id]


# ── Runner: the previous step's ids on a step that samples nothing ──────────


_MODS = {}


@pytest.fixture(scope="module")
def _stand_ins():
    """The real runner and engine modules, AITER stood in for (one context)."""
    with atom_without_aiter() as load:
        _MODS["runner"] = load("atom.model_engine.model_runner")
        _MODS["engine"] = load("atom.model_engine.engine_core")
        yield _MODS


@pytest.fixture
def runner_mod(_stand_ins):
    return _stand_ins["runner"]


@pytest.fixture
def engine_mod(_stand_ins):
    return _stand_ins["engine"]


class _FakeGpuTensor:
    def __init__(self, values):
        self.values = values

    def to(self, device, non_blocking=False):
        return self.values.clone()


@pytest.fixture
def processor(runner_mod, monkeypatch):
    original_empty = torch.empty

    def empty(*args, pin_memory=False, **kwargs):
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
    monkeypatch.setattr(torch.cuda, "current_stream", mock.Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: mock.MagicMock())
    proc = object.__new__(runner_mod.tokenIDProcessor)
    proc.async_copy_stream = mock.Mock()
    proc._output_request_capacity = 4
    proc.num_spec_tokens = 0
    proc.is_deferred_out = True
    proc.holds_t0 = True
    proc.clean()
    return proc


def _batch(req_ids):
    return SimpleNamespace(
        req_ids=list(req_ids),
        total_seqs_num=len(req_ids),
        return_logprobs=[False] * len(req_ids),
    )


def test_take_prev_output_hands_back_the_previous_steps_ids(processor):
    a = _batch([10, 11])
    ids = _FakeGpuTensor(torch.tensor([5, 6], dtype=torch.int32))
    assert processor.prepare_sampled_ids(a, ids, mock.Mock()) == ({}, None)
    assert processor.take_prev_output() is not None


def test_take_prev_output_then_the_next_step_owes_nothing(processor):
    a = _batch([10, 11])
    processor.prepare_sampled_ids(
        a, _FakeGpuTensor(torch.tensor([5, 6], dtype=torch.int32)), mock.Mock()
    )
    taken = processor.take_prev_output()
    token_ids, logprobs, rejected, bonus, drafts = taken
    assert token_ids == {10: (5,), 11: (6,)}
    assert logprobs is None and drafts is None
    assert rejected.tolist() == [0, 0] and bonus.tolist() == [0, 0]
    assert processor.prev_batch is None and processor.token_ids_cpu == []
    # Nothing is owed twice.
    assert processor.take_prev_output() is None
    # The next sampling step starts as a first one: no stale ids.
    b = _batch([12])
    got, _ = processor.prepare_sampled_ids(
        b, _FakeGpuTensor(torch.tensor([7], dtype=torch.int32)), mock.Mock()
    )
    assert got == {}
    got, _ = processor.prepare_sampled_ids(
        _batch([13]),
        _FakeGpuTensor(torch.tensor([8], dtype=torch.int32)),
        mock.Mock(),
    )
    assert got == {12: (7,)}


def test_take_prev_output_takes_the_status_queued_with_the_ids(processor):
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    processor.spec_status_queue.send(torch.tensor([[1], [0]], dtype=torch.int32))
    _, _, rejected, bonus, _ = processor.take_prev_output()
    assert rejected.tolist() == [0] and bonus.tolist() == [1]
    assert processor.recv_spec_status() == (None, None)


def test_take_prev_output_is_off_when_undeferred(processor):
    processor.is_deferred_out = False
    processor.prev_batch = _batch([1])
    assert processor.take_prev_output() is None


def test_flush_deferred_output_is_empty_when_nothing_is_owed(runner_mod, processor):
    runner = object.__new__(runner_mod.ModelRunner)
    runner.tokenID_processor = processor
    out = runner.flush_deferred_output()
    assert out.req_ids == [] and out.token_ids == []
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    out = runner.flush_deferred_output()
    assert out.req_ids == [10] and out.token_ids == [(5,)]
    assert out.is_deferred_out is True and out.get_idx(10) == 0


def test_the_state_copy_waits_only_for_its_final_chunk(runner_mod, monkeypatch):
    main, side = mock.Mock(name="main"), mock.Mock(name="side")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: main)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: side)
    entered = []

    class _Ctx:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            entered.append(self.stream)

        def __exit__(self, *exc):
            entered.pop()

    monkeypatch.setattr(torch.cuda, "stream", _Ctx)
    runner = object.__new__(runner_mod.ModelRunner)
    runner.device = "cuda:0"
    final = object()
    runner._final_chunk_ready = OrderedDict({7: final})
    calls = []
    runner.attn_metadata_builder = SimpleNamespace(
        state_owner=None,
        relocate_state_slots=lambda pairs: calls.append(("copy", entered[-1], pairs)),
    )
    connector = SimpleNamespace(
        note_state_stages=lambda stages: calls.append(("note", entered[-1], stages))
    )
    stages = {7: (3, 60), 8: (4, 61)}
    runner._relocate_behind_final_chunks(connector, stages)
    side.wait_event.assert_called_once_with(final)
    # No record for 8: as before, behind this stream.
    side.wait_stream.assert_called_once_with(main)
    assert calls == [("copy", side, [(3, 60), (4, 61)]), ("note", side, stages)]
    main.wait_stream.assert_called_once_with(side)
    assert 7 not in runner._final_chunk_ready


# ── EngineCore: the idle flush ──────────────────────────────────────────────


@pytest.mark.parametrize("held", [False, True])
def test_an_idle_step_flushes_a_held_t0(engine_mod, held):
    core = object.__new__(engine_mod.EngineCore)
    core.scheduler = SimpleNamespace(holds_t0=True, has_held_t0=lambda: held)
    out = object()
    core.runner_mgr = SimpleNamespace(call_func=mock.Mock(return_value=out))
    core._postprocess = mock.Mock()
    assert engine_mod.flush_held_t0(core) is held
    if held:
        core.runner_mgr.call_func.assert_called_once_with(
            "flush_deferred_output", wait_out=True
        )
        core._postprocess.assert_called_once_with((), out, None)
    else:
        core.runner_mgr.call_func.assert_not_called()


def test_a_scheduler_without_the_hold_is_never_flushed(engine_mod):
    core = object.__new__(engine_mod.EngineCore)
    for scheduler in (SimpleNamespace(), mock.Mock(), SimpleNamespace(holds_t0=False)):
        core.scheduler = scheduler
        core.runner_mgr = SimpleNamespace(call_func=mock.Mock())
        assert engine_mod.flush_held_t0(core) is False
        core.runner_mgr.call_func.assert_not_called()


def test_an_empty_schedule_flushes_before_idling(engine_mod):
    core = object.__new__(engine_mod.EngineCore)
    core.kv_transfer_enabled = False
    core.step_hooks = []
    core.scheduler = SimpleNamespace(
        schedule=lambda: None,
        take_rejected=list,
        holds_t0=True,
        has_held_t0=lambda: True,
    )
    order = []
    core.runner_mgr = SimpleNamespace(
        call_func=lambda *a, **k: order.append(a[0]) or "out"
    )
    core._postprocess = lambda *a: order.append("postprocess")
    core._advance_idle_kv_transfer = lambda *a, **k: order.append("idle")
    assert core._process_engine_step_inner() is False
    assert order == ["flush_deferred_output", "postprocess", "idle"]


def test_held_status_does_not_leak_into_running(seq_factory):
    sched = _sched()
    seq = _prefill_to_held(sched, seq_factory)
    assert seq.status == SequenceStatus.RUNNING


# ── Watchdog and rate-limited warnings (observe only) ───────────────────────


def _defer_warnings(caplog, text):
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


def test_a_t0_held_too_long_warns_once_per_interval(seq_factory, caplog):
    import atom.model_engine.scheduler as sched_mod

    sched = _sched()
    seq = _prefill_to_held(sched, seq_factory, max_tokens=1)
    t0 = 1.0e9  # past any real monotonic clock, so later real scans are gated
    with caplog.at_level(logging.WARNING, logger="atom"):
        sched._watch_t0_holds(now=t0)  # first seen
        assert sched.t0_holds_stuck == 0
        sched._watch_t0_holds(now=t0 + sched_mod._T0_HOLD_WARN_S + 1)
        assert sched.t0_holds_stuck == 1
        # Within the warning interval: counted, not logged again.
        sched._watch_t0_holds(now=t0 + sched_mod._T0_HOLD_WARN_S + 5)
        assert sched.t0_holds_stuck == 1
        # Scans faster than `_T0_HOLD_SCAN_S` are skipped.
        sched._watch_t0_holds(now=t0 + sched_mod._T0_HOLD_WARN_S + 5.5)
    msgs = _defer_warnings(caplog, "waiting for T0")
    assert len(msgs) == 1 and f"oldest {seq.id} " in msgs[0]

    # Observe only: still held and not decoded; its T0 still releases it.
    assert seq.id not in _scheduled_ids(sched.schedule())
    assert sched.has_held_t0()
    finished = sched.postprocess((), _out([(seq.id, (42,))]), batch=None)
    assert finished == [seq] and list(seq.output_tokens) == [42]
    sched.postprocess((), _out([]), batch=None)
    assert sched._t0_held_since == {} and sched.t0_holds_stuck == 0


def test_the_watchdog_costs_nothing_without_a_hold(seq_factory):
    sched = _sched(hold=False)
    _prefill_to_held(sched, seq_factory)
    assert sched._t0_held_since == {} and sched._t0_scan_at == 0.0


def test_decoding_a_handoff_request_warns_once_per_interval(caplog):
    import atom.model_engine.scheduler as sched_mod

    sched = _sched()
    with caplog.at_level(logging.WARNING, logger="atom"):
        for i in range(5):
            sched._warn_handoff_decode(7, now=100.0 + i)
        sched._warn_handoff_decode(8, now=100.0 + sched_mod._PD_DEFER_WARN_INTERVAL_S)
    msgs = _defer_warnings(caplog, "decoding handoff request")
    assert sched.handoff_decodes == 6
    assert msgs == [
        "[PD-PRODUCER-DEFER] decoding handoff request 7 (1 so far)",
        "[PD-PRODUCER-DEFER] decoding handoff request 8 (6 so far)",
    ]


def test_the_schedule_path_rate_limits_the_handoff_decode_warning(seq_factory, caplog):
    sched = _sched()
    seq = _prefill_to_held(sched, seq_factory, max_tokens=8)
    seq.kv_transfer_params = {"do_remote_decode": True}
    sched.postprocess((), _out([(seq.id, (42,))]), batch=None)
    with caplog.at_level(logging.WARNING, logger="atom"):
        for tok in range(43, 46):
            batch, seqs = sched.schedule()
            assert list(batch.req_ids) == [seq.id]
            sched.postprocess(
                list(seqs.values()), _out([(seq.id, (tok,))]), batch=batch
            )
    assert sched.handoff_decodes == 3
    assert len(_defer_warnings(caplog, "decoding handoff request")) == 1
