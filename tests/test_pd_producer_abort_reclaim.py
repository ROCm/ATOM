# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Mooncake producer reclaims a finished request D will never pull.

A non-chunked TP-TP producer parks a finished request in
`deferred_free_blocks` until its send claim (`_awaiting_send`) is retired, and
only a successful write retired it. Three ways that write never comes, all seen
when a router->D gRPC GOAWAY dropped hundreds of in-flight requests at c2048:

- the request is aborted after P finished but before D pulled
  (`Scheduler.abort_request` searched only `waiting` and `running`);
- D never sends the write request at all (it never got the request, or it
  ended it before the pull) and nobody tells P;
- D goes away mid-pull: the write fails and reports no `done_sending`.

Each kept the blocks and the state slot for ever; `has_pending_kv_work()`
stayed True and the stalled-save reconciler logged "survived 12 release
attempts". These drive the real `Scheduler`, the real Mooncake scheduler
connector and the real Mooncake worker bookkeeping, RDMA and ZMQ stubbed.
"""

from __future__ import annotations

import contextlib
import copy
import threading
import time
from functools import partial
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_scheduler import _ConnectorNamespace

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.model_engine.engine_core import EngineCore

TIMEOUT_S = 5.0


def _connector_scheduler():
    """The real Mooncake scheduler connector, minus a live backend."""
    cls = mc.MooncakeConnectorScheduler
    sched = cls.__new__(cls)
    sched.is_producer = True
    sched._awaiting_send = set()
    sched._aborted_sends = set()
    sched._source_numbers = mc.itertools.count()
    sched._pending_chunked_admissions = {}
    sched._chunked_waiting = {}
    sched._chunked_ready = set()
    sched._producer_admission_undo = {}
    sched._reqs_need_save = {}
    sched._reqs_need_recv = {}
    sched.request_id_to_transfer_id = {}
    sched.transfer_id_to_request_id = {}
    for name, value in {
        "engine_id": "e0",
        "host_ip": "10.0.0.1",
        "handshake_port": 6300,
        "base_handshake_port": 6301,
        "tp_size": 1,
        "dp_rank": 0,
        "block_size": 4,
        "dcp_size": 1,
        "hash_block_size": 4,
        "pp_size": 1,
        "_speculative": False,
    }.items():
        setattr(sched, name, value)
    return sched


def _worker(monkeypatch):
    """The real Mooncake producer worker's transfer state, no engine or ports."""
    cls = mc.MooncakeConnector
    worker = cls.__new__(cls)
    worker.is_producer, worker.is_consumer = True, False
    worker._init_transfer_state()
    worker.pp_size = 1
    worker._send_transfer = SimpleNamespace(posted=False)
    worker._send_phase_metrics = SimpleNamespace(record=lambda timer, ok: None)
    worker.notified = []
    monkeypatch.setattr(worker, "_dispatch_ready_chunked_requests", lambda: None)
    monkeypatch.setattr(
        worker,
        "_notify_transfer_result",
        lambda data, **kw: worker.notified.append((data["request_id"], kw)),
    )
    return worker


def _record_into(served):
    """A `_serve_transfer` stand-in that only records the request."""
    return lambda request_data, transfer_id, timer: served.append(request_data)


class _Clock:
    """`time` as the Mooncake module sees it, with a monotonic clock the test
    advances. Every idle stamp and expiry check then comes from production
    code reading this clock; no test edits the worker's timers."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


class _Rig:
    """Scheduler + Mooncake scheduler connector + one Mooncake worker."""

    def __init__(self, monkeypatch, slots=1, timeout=TIMEOUT_S):
        monkeypatch.setenv("ATOM_PD_SEND_TIMEOUT_S", str(timeout))
        self.clock = _Clock()
        monkeypatch.setattr(mc, "time", self.clock)
        self.sched = Scheduler(
            MockConfig(
                max_num_seqs=2,
                max_model_len=64,
                max_num_batched_tokens=64,
                kv_cache_block_size=4,
                num_kvcache_blocks=32,
                pool_entries={STATE_SLOT_CLASS: slots},
            )
        )
        self.mc = _connector_scheduler()
        mcs = self.mc
        hooks = {
            "is_producer": True,
            "request_finished": mcs.request_finished,
            "should_defer_free": mcs.should_defer_free,
            "send_finished": mcs.send_finished,
            "abort_send": mcs.abort_send,
            "abort_advertised_send": mcs.abort_advertised_send,
        }
        self.sched.kv_connector = _ConnectorNamespace(**hooks)
        self.worker = _worker(monkeypatch)
        self.free_blocks = self._num_free_blocks()

    def _num_free_blocks(self):
        free = self.sched.block_manager.kv.num_reusable_free
        return free() if callable(free) else free

    def finish_prefill(self):
        """Run one P/D producer request to its handoff token and publish it."""
        seq = Sequence(
            list(range(1, 9)),
            4,
            sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
            kv_transfer_params={"do_remote_decode": True},
            has_per_req_cache=True,
        )
        self.sched.add(seq)
        self.sched.schedule()
        assert seq.block_table and seq.state_slot >= 0
        finished = self.sched.postprocess(
            list(self.sched.running),
            ScheduledBatchOutput(
                req_ids=[seq.id],
                token_ids=[(42,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
        )
        assert finished == [seq]
        assert self.sched.deferred_free_blocks.get(seq.id) is seq
        self.dispatch()
        assert self.source_key(seq) in self.worker._unpulled.idle_since  # clocked
        return seq

    def source_key(self, seq):
        """How the worker keys ``seq``'s source: at TP-TP, its request id."""
        return seq.id

    def dispatch(self):
        """What the step (or idle drain) does with the scheduler's metadata."""
        meta = self.mc.build_connector_meta()
        self.worker.start_load_kv(meta)

    def poll(self):
        """The engine's KV progress poll: the worker's real `get_finished`
        (which runs the expiry sweep, also when P is idle) to the scheduler.
        Nothing here sweeps by itself, so a `get_finished` without the sweep
        leaves every timeout test below holding its source."""
        output = self.worker.get_finished()
        self.sched._update_from_kv_xfer_finished(output)

    def advance(self, seconds):
        self.clock.now += seconds

    def has_pending_kv_work(self):
        core = EngineCore.__new__(EngineCore)
        core.kv_transfer_enabled = True
        core.scheduler = self.sched
        return core.has_pending_kv_work()

    def assert_reclaimed(self, seq):
        assert not self.sched.deferred_free_blocks
        assert not seq.block_table and seq.state_slot == -1
        assert self._num_free_blocks() == self.free_blocks
        assert not self.mc.should_defer_free(seq)
        assert not self.has_pending_kv_work()

    def assert_held(self, seq):
        assert self.sched.deferred_free_blocks == {seq.id: seq}
        assert seq.block_table and seq.state_slot >= 0
        assert self.mc.should_defer_free(seq)
        assert self.has_pending_kv_work()

    def write_request(self, seq):
        return {
            "request_id": f"d-{seq.id}",
            "transfer_id": seq.id,
            "notify_host": "d",
            "notify_port": 1,
            "_received_at": 0.0,
        }


@pytest.fixture
def rig(monkeypatch):
    return _Rig(monkeypatch)


def test_abort_before_pull_frees_blocks_and_state_slot(rig):
    seq = rig.finish_prefill()
    rig.poll()
    rig.assert_held(seq)

    assert rig.sched.abort_request(seq.id) is True, "parked requests must be found"
    rig.dispatch()
    rig.poll()

    rig.assert_reclaimed(seq)
    # The pool has one state slot: the next request gets it back.
    rig.finish_prefill()


def test_unpulled_send_expires_without_any_abort(rig):
    """D never got the request (the GOAWAY case): no abort reaches P."""
    seq = rig.finish_prefill()
    rig.advance(TIMEOUT_S / 2)
    rig.poll()
    rig.assert_held(seq)  # inside the window D may still pull

    rig.advance(TIMEOUT_S)
    rig.poll()
    rig.assert_reclaimed(seq)


class _ListenerStop(BaseException):
    """Ends the write listener's loop after the iterations a test asks for."""


def _run_listener_idle(worker, monkeypatch, iterations=1):
    """Run the real `_write_listener` loop with no message arriving (P idle),
    ZMQ stubbed, for ``iterations`` polls; the send process runs only this
    loop, never `get_finished`."""
    polls = []

    class _IdleSocket:
        def poll(self, timeout=None):
            polls.append(timeout)
            if len(polls) > iterations:
                raise _ListenerStop
            return 0

    @contextlib.contextmanager
    def _socket_ctx(*args, **kwargs):
        yield _IdleSocket()

    monkeypatch.setattr(mc, "zmq_socket_ctx", _socket_ctx)
    worker._side_channel_port = 0
    worker._listener_bound = threading.Event()
    worker._listener_error = None
    with pytest.raises(_ListenerStop):
        worker._write_listener()
    assert len(polls) == iterations + 1


def test_listener_alone_expires_an_unpulled_send(rig, monkeypatch):
    """The send process path: no `get_finished` runs in that process, so the
    write listener's idle poll loop must retire the source by itself."""
    seq = rig.finish_prefill()
    rig.advance(TIMEOUT_S / 2)
    _run_listener_idle(rig.worker, monkeypatch)
    with rig.worker._completion_lock:
        assert seq.id not in rig.worker.done_sending  # still in D's window

    rig.advance(TIMEOUT_S)
    _run_listener_idle(rig.worker, monkeypatch)
    # Retired by the listener loop alone, before any `get_finished`.
    with rig.worker._completion_lock:
        assert seq.id in rig.worker.done_sending
    assert seq.id not in rig.worker._completed_prefills
    rig.poll()
    rig.assert_reclaimed(seq)


def test_d_gone_mid_pull_frees_after_the_failed_write(rig, monkeypatch):
    seq = rig.finish_prefill()
    data = rig.write_request(seq)

    def failed_write(request_data, transfer_id, timer):
        # While the write runs no clock may free its source.
        rig.advance(1e9)
        rig.worker._expire_unpulled_sends()
        rig.advance(-1e9)
        with rig.worker._completion_lock:
            assert not rig.worker.done_sending
        rig.worker._notify_transfer_result(request_data, success=False)

    monkeypatch.setattr(rig.worker, "_serve_transfer", failed_write, raising=False)
    rig.advance(TIMEOUT_S * 0.75)
    rig.worker._execute_transfer(data)
    rig.poll()
    rig.assert_held(seq)

    # Idle counts from the failed write's exit, not from the park: 1.5x the
    # timeout after the park, 0.75x after the write, D may still pull.
    rig.advance(TIMEOUT_S * 0.75)
    rig.poll()
    rig.assert_held(seq)

    rig.advance(TIMEOUT_S * 0.5)
    rig.poll()
    rig.assert_reclaimed(seq)


def test_a_write_exit_restarts_only_its_own_idle_clock(monkeypatch):
    """Two unpulled sources parked together; a failed write of one restarts
    that one's clock. The sweep that retires the other keeps it."""
    rig = _Rig(monkeypatch, slots=2)
    kept = rig.finish_prefill()
    other = rig.finish_prefill()
    monkeypatch.setattr(
        rig.worker,
        "_serve_transfer",
        lambda data, transfer_id, timer: rig.worker._notify_transfer_result(
            data, success=False
        ),
        raising=False,
    )
    rig.advance(TIMEOUT_S * 0.75)
    rig.worker._execute_transfer(rig.write_request(kept))

    rig.advance(TIMEOUT_S * 0.5)
    rig.poll()
    assert set(rig.sched.deferred_free_blocks) == {kept.id}
    assert not other.block_table and other.state_slot == -1
    assert kept.block_table and kept.state_slot >= 0

    rig.advance(TIMEOUT_S * 0.5)
    rig.poll()
    rig.assert_reclaimed(kept)


def test_an_abort_waits_for_every_overlapping_write(rig, monkeypatch):
    """D TP > P TP: two decode ranks read one source at the same time. The
    first one's exit does not free what the second still reads."""
    seq = rig.finish_prefill()
    data = rig.write_request(seq)

    def second_write(request_data, transfer_id, timer):
        pass

    def first_write(request_data, transfer_id, timer):
        monkeypatch.setattr(rig.worker, "_serve_transfer", second_write)
        rig.worker._execute_transfer(data)
        assert rig.sched.abort_request(seq.id) is True
        rig.dispatch()
        rig.poll()
        rig.assert_held(seq)  # one write exited, this one still reads

    monkeypatch.setattr(rig.worker, "_serve_transfer", first_write, raising=False)
    rig.worker._execute_transfer(data)
    rig.poll()
    rig.assert_reclaimed(seq)


@pytest.mark.parametrize("abort", ["during the write", "after the write"])
def test_an_abort_around_a_write_that_succeeds_leaves_no_mark(rig, monkeypatch, abort):
    """The send ends by its success. A mark left behind would retire a later
    request under this id at once, and make every sweep scan."""
    seq = rig.finish_prefill()

    def abort_now():
        assert rig.sched.abort_request(seq.id) is True
        rig.dispatch()

    def write(request_data, transfer_id, timer):
        if abort == "during the write":
            abort_now()
            assert rig.worker._unpulled.abort_requested == {seq.id}
        with rig.worker._completion_lock:
            rig.worker._mark_done_sending(seq.id)
        rig.worker._drop_completed_prefill(seq.id)

    monkeypatch.setattr(rig.worker, "_serve_transfer", write, raising=False)
    rig.worker._execute_transfer(rig.write_request(seq))
    if abort == "after the write":
        abort_now()  # before the scheduler hears of the success
    assert not rig.worker._unpulled.abort_requested
    assert not rig.worker._unpulled.retired
    rig.poll()
    rig.assert_reclaimed(seq)


def test_late_write_request_after_retirement_is_refused(rig, monkeypatch):
    seq = rig.finish_prefill()
    rig.sched.abort_request(seq.id)
    rig.dispatch()
    rig.poll()
    rig.assert_reclaimed(seq)

    served = []
    monkeypatch.setattr(
        rig.worker, "_serve_transfer", _record_into(served), raising=False
    )
    rig.worker._execute_transfer(rig.write_request(seq))

    assert served == [], "the source pages may already hold another request"
    assert rig.worker.notified == [
        (f"d-{seq.id}", {"success": False, "started_writes": False})
    ]


def test_a_save_under_a_retired_id_is_served(rig, monkeypatch):
    """Sequence ids come round again, and the transfer id is the sequence id:
    the refusal belongs to the retired request, not to the id."""
    seq = rig.finish_prefill()
    data = rig.write_request(seq)
    rig.sched.abort_request(seq.id)
    rig.dispatch()
    rig.poll()
    rig.assert_reclaimed(seq)

    rig.worker.cache_saved_prefills({seq.id: {}})
    served = []
    monkeypatch.setattr(
        rig.worker, "_serve_transfer", _record_into(served), raising=False
    )
    rig.worker._execute_transfer(data)

    assert served == [data]


def test_a_write_request_ahead_of_its_save_is_served_once_the_id_can_repeat(
    rig, monkeypatch
):
    """Decode can ask before the worker holds the new request's save. The
    refusal of the id's retired owner has run out by the time ids repeat."""
    seq = rig.finish_prefill()
    data = rig.write_request(seq)
    rig.sched.abort_request(seq.id)
    rig.dispatch()
    rig.poll()
    rig.assert_reclaimed(seq)
    served = []
    monkeypatch.setattr(
        rig.worker, "_serve_transfer", _record_into(served), raising=False
    )

    rig.advance(mc.RETIRED_SEND_REFUSE_S - 1)
    rig.worker._execute_transfer(data)
    assert served == [], "still the retired request's late write"

    rig.advance(1)
    rig.worker._execute_transfer(data)
    assert served == [data]


def test_a_partly_served_fan_out_drops_its_count_when_retired(rig, monkeypatch):
    """D TP > P TP: two decode ranks read one source. One read it and the
    other never came; retiring the source drops its fan-out count too, so the
    count map does not keep an entry for every such request."""
    seq = rig.finish_prefill()

    def first_of_two_reads(request_data, transfer_id, timer):
        # `_serve_transfer`'s fan-out count after the first of two readers.
        with rig.worker._transfer_refcount_lock:
            rig.worker._transfer_refcount[request_data["transfer_id"]] = 1

    monkeypatch.setattr(
        rig.worker, "_serve_transfer", first_of_two_reads, raising=False
    )
    rig.worker._execute_transfer(rig.write_request(seq))
    rig.poll()
    rig.assert_held(seq)  # the second reader may still come

    rig.advance(TIMEOUT_S)
    rig.poll()
    rig.assert_reclaimed(seq)
    assert seq.id not in rig.worker._transfer_refcount


def test_the_retired_set_keeps_only_the_newest(rig, monkeypatch):
    """Retired ids are kept to refuse late write requests, up to a cap."""
    monkeypatch.setattr(mc, "RETIRED_SEND_LIMIT", 1)
    first = rig.finish_prefill()
    rig.advance(TIMEOUT_S)
    rig.poll()
    rig.assert_reclaimed(first)
    second = rig.finish_prefill()
    rig.advance(TIMEOUT_S)
    rig.poll()
    rig.assert_reclaimed(second)
    assert list(rig.worker._unpulled.retired) == [second.id]


def test_timeout_zero_keeps_the_old_rule(monkeypatch):
    rig = _Rig(monkeypatch, timeout=0)  # read once, when the worker starts
    seq = rig.finish_prefill()
    rig.advance(1e9)
    rig.poll()
    rig.assert_held(seq)
    # An explicit abort still retires it.
    rig.sched.abort_request(seq.id)
    rig.dispatch()
    rig.poll()
    rig.assert_reclaimed(seq)


def test_an_abort_the_connector_cannot_retire_is_not_found(rig):
    """A chunked source keeps its own release rule: nothing is queued, so the
    abort reports not found and the source stays held."""
    seq = rig.finish_prefill()
    params = seq.kv_transfer_params
    seq.kv_transfer_params = dict(params, chunked_transfer=True)
    assert rig.sched.abort_request(seq.id) is False
    seq.kv_transfer_params = params
    rig.dispatch()
    rig.poll()
    rig.assert_held(seq)


def test_abort_of_unknown_or_released_request_is_not_found(rig):
    seq = rig.finish_prefill()
    rig.sched.abort_request(seq.id)
    rig.dispatch()
    rig.poll()
    rig.assert_reclaimed(seq)
    assert rig.sched.abort_request(seq.id) is False
    assert rig.sched.abort_request(10**9) is False


def _multi(*subs):
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = list(subs)
    return multi


def test_multi_connector_forwards_the_abort_to_the_sub_that_owns_the_send(rig):
    """P/D plus an offload sub: the abort reaches the Mooncake sub through
    `MultiConnectorScheduler`, whatever the other sub has, and is found only
    when that sub queued the retirement."""
    seq = rig.finish_prefill()
    offload_sub = SimpleNamespace(  # the base class's default: keeps the claim
        abort_advertised_send=partial(
            KVConnectorSchedulerBase.abort_advertised_send, None
        )
    )
    multi = _multi(offload_sub, rig.mc)
    hooks = dict(rig.sched.kv_connector.__dict__)
    hooks["abort_advertised_send"] = multi.abort_advertised_send
    rig.sched.kv_connector = _ConnectorNamespace(**hooks)

    params = seq.kv_transfer_params
    seq.kv_transfer_params = dict(params, chunked_transfer=True)
    assert rig.sched.abort_request(seq.id) is False  # queues nothing: not found
    seq.kv_transfer_params = params
    rig.dispatch()
    rig.poll()
    rig.assert_held(seq)

    assert rig.sched.abort_request(seq.id) is True
    rig.dispatch()
    rig.poll()
    rig.assert_reclaimed(seq)


def test_multi_connector_asks_every_sub():
    calls = []

    def sub(answer):
        return SimpleNamespace(
            abort_advertised_send=lambda seq: calls.append(answer) or answer
        )

    assert _multi(sub(False), sub(True), sub(False)).abort_advertised_send(None)
    assert calls == [False, True, False]
    assert not _multi(sub(False), sub(False)).abort_advertised_send(None)


def test_an_aborted_load_cleanup_keeps_its_own_path(rig):
    """A parked request already waiting for its aborted load's cleanup is not
    handed to the connector again: that path frees it."""
    seq = rig.finish_prefill()
    seen = []
    hooks = dict(rig.sched.kv_connector.__dict__)
    hooks["abort_advertised_send"] = lambda s: seen.append(s.id) or True
    rig.sched.kv_connector = _ConnectorNamespace(**hooks)
    seq._awaiting_aborted_load_cleanup = True

    assert rig.sched.abort_request(seq.id) is False
    assert seen == []
    rig.assert_held(seq)


# --- A PP prefill: stage 0 decides, every stage must stop writing first ---

PORT = 7000


class _PPRig(_Rig):
    """The rig at PP=2: the worker is stage 0 (it hears the releases and
    reports to the scheduler) and `stage1` is the later stage. Each step's
    metadata reaches stage 0, then stage 1 unless `stage1_behind` keeps it
    back (`catch_up`). Their side messages are delivered at once, through
    each stage's own handlers, unless `mail_held` keeps them back."""

    def __init__(self, monkeypatch):
        super().__init__(monkeypatch)
        self.mc.pp_size = 2
        self.stage1 = _worker(monkeypatch)
        self.mail, self.mail_held = [], False
        self.behind, self.stage1_behind = [], False
        self.sent = []
        self.metas = []
        for rank, worker in enumerate((self.worker, self.stage1)):
            worker.pp_rank, worker.pp_size = rank, 2
            worker.dp_rank = worker.tp_rank = 0
            worker.dp_size = worker.tp_size = 1
            worker.local_ip = "10.0.0.1"
            worker.base_handshake_port = PORT
            worker._side_channel_port = PORT + rank
            worker._release_count = {}
            monkeypatch.setattr(worker, "_send_on_socket", self._post, raising=False)
        # A write request for a source a stage does not hold is refused at once.
        monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 0)

    def dispatch(self):
        meta = self.mc.build_connector_meta()
        self.metas.append(meta)
        self.worker.start_load_kv(meta)
        self.behind.append(meta)
        if not self.stage1_behind:
            self.catch_up()

    def tid(self, seq):
        """The transfer id P advertised for ``seq``'s source."""
        return seq.kv_transfer_params_output["transfer_id"]

    source_key = tid

    def write_request(self, seq):
        return dict(super().write_request(seq), transfer_id=self.tid(seq))

    def catch_up(self):
        while self.behind:
            self.stage1.start_load_kv(self.behind.pop(0))

    def _post(self, addr, parts):
        assert addr.startswith("tcp://10.0.0.1:")
        self.sent.append(parts)
        self.mail.append((int(addr.rsplit(":", 1)[1]) - PORT, parts))
        if not self.mail_held:
            self.deliver()

    def deliver(self):
        while self.mail:
            rank, (kind, payload) = self.mail.pop(0)
            worker = (self.worker, self.stage1)[rank]
            data = mc.msgpack.loads(payload)
            if kind == mc.MSG_RETIRE_SOURCE:
                worker._on_retire_source(data["transfer_id"], data["answer"])
            else:
                assert kind == mc.MSG_SOURCE_RETIRED
                worker._on_source_retired(data["transfer_id"], data["pp_rank"])

    def asked(self):
        return [
            p
            for p in self.sent
            if p[0] == mc.MSG_RETIRE_SOURCE and mc.msgpack.loads(p[1])["answer"]
        ]

    def assert_forgotten(self):
        """No record of any source is left on either stage, but the bounded
        record of ids each let go (`let_go_ids`)."""
        for worker in (self.worker, self.stage1):
            state = worker._unpulled
            assert not (
                state.held
                or state.retiring
                or state.idle_since
                or state.abort_requested
                or state.answer_when_idle
                or state.outbox
                or state.owner
                or state.source_of
                or state.active
                or state.let_go_before_save
            )
            assert not worker._release_count and not worker._transfer_refcount
            assert not worker._kv_cache_ready_events


@pytest.fixture
def pp(monkeypatch):
    return _PPRig(monkeypatch)


def _served_by(pp, monkeypatch, seq):
    """Which stages serve a write request for ``seq`` now."""
    served = []
    for rank, stage in enumerate((pp.worker, pp.stage1)):
        monkeypatch.setattr(
            stage,
            "_serve_transfer",
            lambda request_data, transfer_id, timer, rank=rank: served.append(rank),
            raising=False,
        )
        stage._execute_transfer(pp.write_request(seq))
    return served


def test_pp_every_stage_serves_a_source_it_holds(pp, monkeypatch):
    seq = pp.finish_prefill()
    # Stage 0 alone keeps the clock and looks a source up by its request.
    assert not pp.stage1._unpulled.idle_since
    assert not pp.stage1._unpulled.source_of
    assert _served_by(pp, monkeypatch, seq) == [0, 1]


@pytest.mark.parametrize("how", ["timeout", "abort", "release"])
def test_pp_a_freed_source_is_refused_on_every_stage(pp, monkeypatch, how):
    seq = pp.finish_prefill()
    if how == "timeout":
        pp.advance(TIMEOUT_S)
    elif how == "abort":
        assert pp.sched.abort_request(seq.id) is True
        pp.dispatch()
    else:
        pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    pp.assert_forgotten()
    assert len(pp.asked()) == (0 if how == "release" else 1)
    pp.advance(mc.RETIRED_SEND_REFUSE_S + 1)  # no window: the refusal holds
    assert _served_by(pp, monkeypatch, seq) == []


def test_pp_a_stage_still_writing_holds_the_source_until_its_write_exits(
    pp, monkeypatch
):
    seq = pp.finish_prefill()

    def stage1_write(request_data, transfer_id, timer):
        pp.advance(TIMEOUT_S)
        pp.poll()
        pp.assert_held(seq)  # stage 1 still reads these pages
        assert pp.worker._unpulled.retiring
        pp.advance(mc.PP_RETIRE_ASK_INTERVAL_S)
        pp.poll()  # asked again while the write still runs
        pp.assert_held(seq)

    monkeypatch.setattr(pp.stage1, "_serve_transfer", stage1_write, raising=False)
    pp.stage1._execute_transfer(pp.write_request(seq))
    pp.poll()
    pp.assert_reclaimed(seq)
    pp.assert_forgotten()


def test_pp_stage_0_refuses_a_source_it_is_retiring(pp, monkeypatch):
    seq = pp.finish_prefill()
    pp.mail_held = True
    pp.advance(TIMEOUT_S)
    pp.poll()
    pp.assert_held(seq)  # stage 1 has not answered
    served = []
    monkeypatch.setattr(
        pp.worker, "_serve_transfer", _record_into(served), raising=False
    )
    pp.worker._execute_transfer(pp.write_request(seq))
    assert served == []


def test_pp_a_stage_that_does_not_answer_is_asked_again(pp):
    seq = pp.finish_prefill()
    pp.mail_held = True
    pp.advance(TIMEOUT_S)
    pp.poll()
    pp.assert_held(seq)
    pp.mail.clear()  # lost
    pp.advance(mc.PP_RETIRE_ASK_INTERVAL_S - 1)
    pp.poll()
    assert len(pp.asked()) == 1
    pp.advance(1)
    pp.mail_held = False
    pp.poll()
    assert len(pp.asked()) == 2
    pp.poll()
    pp.assert_reclaimed(seq)


@pytest.mark.parametrize("how", ["abort", "release"])
def test_pp_a_later_stage_behind_stage_0_never_takes_a_freed_source(
    pp, monkeypatch, how
):
    """Stage 1 runs behind: stage 0 frees the source (on the abort, or on
    decode's releases) before stage 1 took its save. Stage 1 lets it go at
    once, and its save that comes later does not take it."""
    pp.stage1_behind = True
    seq = pp.finish_prefill()
    if how == "abort":
        assert pp.sched.abort_request(seq.id) is True
        pp.dispatch()
    else:
        pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    pp.catch_up()  # its save, then the later steps
    pp.assert_forgotten()
    assert _served_by(pp, monkeypatch, seq) == []


def test_pp_a_save_behind_a_full_let_go_record_does_not_take_its_source(
    pp, monkeypatch
):
    """Stage 1 lets a source go before its save arrived, then lets go more
    sources than the let-go record keeps. The save that comes after does not
    take the freed source."""
    monkeypatch.setattr(mc, "PP_LET_GO_LIMIT", 2)
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 0.1)  # its write waits
    pp.stage1_behind = True
    seq = pp.finish_prefill()
    assert pp.sched.abort_request(seq.id) is True
    pp.dispatch()
    pp.poll()
    pp.assert_reclaimed(seq)
    for other in ("x.1", "x.2", "x.3"):
        pp.stage1._on_retire_source(other, answer=False)
    assert pp.tid(seq) not in pp.stage1._unpulled.let_go_ids
    for other in ("x.1", "x.2", "x.3"):  # no save comes for these
        del pp.stage1._unpulled.let_go_before_save[other]
    pp.catch_up()
    pp.assert_forgotten()
    assert _served_by(pp, monkeypatch, seq) == []


def test_pp_a_retire_ask_after_the_let_go_record_dropped_a_saved_source(
    pp, monkeypatch
):
    """Stage 1 took the save, let the source go, and its let-go record has
    since dropped it. A retire ask repeated now reads as one ahead of its
    save; that record, whose save never comes, goes after
    `RETIRED_SEND_REFUSE_S`, so such records do not pile up."""
    monkeypatch.setattr(mc, "PP_LET_GO_LIMIT", 2)
    seq = pp.finish_prefill()
    pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    pending = pp.stage1._unpulled.let_go_before_save
    for other in ("x.1", "x.2", "x.3"):
        pp.stage1._on_retire_source(other, answer=False)
    assert pp.tid(seq) not in pp.stage1._unpulled.let_go_ids
    pp.stage1._on_retire_source(pp.tid(seq), answer=True)
    pp.poll()
    assert list(pending) == ["x.1", "x.2", "x.3", pp.tid(seq)]
    pp.advance(mc.RETIRED_SEND_REFUSE_S + 1)
    pp.stage1._on_retire_source("x.4", answer=False)
    assert list(pending) == ["x.4"]


def test_pp_a_write_request_ahead_of_its_save_waits_for_it(pp, monkeypatch):
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 30)
    pp.stage1_behind = True
    seq = pp.finish_prefill()
    served = []
    monkeypatch.setattr(
        pp.stage1, "_serve_transfer", _record_into(served), raising=False
    )
    writer = threading.Thread(
        target=pp.stage1._execute_transfer, args=(pp.write_request(seq),)
    )
    writer.start()
    writer.join(0.2)
    assert writer.is_alive() and not served
    pp.catch_up()
    writer.join(10)
    assert not writer.is_alive() and len(served) == 1


def test_pp_an_abort_reaches_stage_0(pp):
    seq = pp.finish_prefill()
    assert pp.sched.abort_request(seq.id) is True
    pp.dispatch()
    pp.poll()
    pp.assert_reclaimed(seq)


def test_pp_releases_while_the_stages_are_asked_free_it_once(pp):
    seq = pp.finish_prefill()
    pp.mail_held = True
    pp.advance(TIMEOUT_S)
    pp.poll()
    pp.assert_held(seq)
    pp.worker._record_release(pp.tid(seq), 1)  # decode's release came after all
    pp.poll()
    pp.assert_reclaimed(seq)
    assert not pp.worker._unpulled.retiring  # nobody is asked again
    pp.deliver()  # the stage's late answer
    assert not pp.worker.done_sending
    pp.poll()
    pp.assert_forgotten()


def test_pp_a_released_source_is_never_retired(pp):
    seq = pp.finish_prefill()
    pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    pp.advance(TIMEOUT_S)
    pp.poll()
    assert pp.asked() == []
    pp.assert_forgotten()  # stage 1 was told too


def test_pp_a_duplicate_or_stray_release_frees_nothing(pp):
    seq = pp.finish_prefill()
    pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    pp.worker._record_release(pp.tid(seq), 1)  # a duplicate
    pp.worker._record_release(77, 1)  # a source never saved here
    assert not pp.worker.done_sending
    pp.assert_forgotten()


@pytest.mark.parametrize("how", ["timeout", "abort", "release"])
def test_pp_a_reissued_id_is_reclaimed_like_a_new_one(pp, monkeypatch, how):
    """Sequence ids come round again, but each PP source has a transfer id of
    its own. A later request under the id of a source every stage let go is
    held on every stage, with the let-go record left at its full size: an
    abort or the timeout retires it, its own release frees it."""
    seq = pp.finish_prefill()
    save = pp.metas[-1]
    pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    assert pp.tid(seq) in pp.worker._unpulled.let_go_ids

    # The later request's save: the same request id, the next source number.
    later = copy.deepcopy(save)
    ((req_id, meta),) = later.reqs_to_save.items()
    assert req_id == seq.id
    meta.transfer_id = pp.mc._source_transfer_id(seq.id)
    assert meta.transfer_id != pp.tid(seq)
    for stage in (pp.worker, pp.stage1):
        stage.start_load_kv(later)
    request = dict(pp.write_request(seq), transfer_id=meta.transfer_id)
    served = []
    for stage in (pp.worker, pp.stage1):
        monkeypatch.setattr(stage, "_serve_transfer", _record_into(served))
        stage._execute_transfer(request)
    assert len(served) == 2
    if how == "timeout":
        pp.advance(TIMEOUT_S)
    elif how == "abort":
        pp.worker._abort_unpulled_sends([seq.id])
    else:
        pp.worker._record_release(meta.transfer_id, 1)
    assert pp.worker.get_finished().finished_sending == {seq.id}
    pp.assert_forgotten()


def test_pp_freeing_an_earlier_source_keeps_a_later_one_abortable(pp):
    """A later source of the same request is saved while the earlier one is
    still held. Freeing the earlier one leaves the later one's reverse map,
    so an abort naming the request retires the later source at once."""
    seq = pp.finish_prefill()
    later = copy.deepcopy(pp.metas[-1])
    ((req_id, meta),) = later.reqs_to_save.items()
    assert req_id == seq.id
    meta.transfer_id = pp.mc._source_transfer_id(seq.id)
    for stage in (pp.worker, pp.stage1):
        stage.start_load_kv(later)
    pp.worker._record_release(pp.tid(seq), 1)  # the earlier source is freed
    assert pp.worker.get_finished().finished_sending == {seq.id}
    assert meta.transfer_id in pp.stage1._unpulled.held
    pp.worker._abort_unpulled_sends([seq.id])
    assert pp.worker.get_finished().finished_sending == {seq.id}
    pp.assert_forgotten()


def test_p_gives_each_pp_source_a_transfer_id_of_its_own(pp):
    seq = pp.finish_prefill()
    assert pp.tid(seq) != seq.id
    assert pp.mc._source_transfer_id(seq.id) not in (pp.tid(seq), seq.id)
    ((meta),) = pp.metas[-1].reqs_to_save.values()
    assert meta.transfer_id == pp.tid(seq)


def test_pp_records_are_bounded_by_the_sources_alive(pp, monkeypatch):
    """Each record goes with its source: after many sources freed every way,
    neither stage keeps anything but its newest let-go ids."""
    monkeypatch.setattr(mc, "PP_LET_GO_LIMIT", 4)
    for i in range(30):
        seq = pp.finish_prefill()
        if i % 3 == 0:
            pp.worker._record_release(pp.tid(seq), 2)  # one of two decode ranks
            pp.advance(TIMEOUT_S)
        elif i % 3 == 1:
            assert pp.sched.abort_request(seq.id) is True
            pp.dispatch()
        else:
            pp.worker._record_release(pp.tid(seq), 2)
            pp.worker._record_release(pp.tid(seq), 2)
        pp.poll()
        pp.assert_reclaimed(seq)
    pp.assert_forgotten()
    assert len(pp.worker._unpulled.let_go_ids) == 4
    assert len(pp.stage1._unpulled.let_go_ids) == 4


def test_pp_stage_0_waits_for_every_later_stage(pp):
    seq = pp.finish_prefill()
    pp.worker.pp_size = 3
    pp.mail_held = True
    pp.advance(TIMEOUT_S)
    pp.poll()
    pp.mail.clear()
    pp.worker._on_source_retired(pp.tid(seq), 2)
    pp.poll()
    pp.assert_held(seq)  # stage 1 may still write
    pp.worker._on_source_retired(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)


@pytest.mark.parametrize("how", ["timeout", "release"])
def test_pp_a_later_stage_drops_a_partly_served_fan_out_count(pp, monkeypatch, how):
    """D TP > P TP: one of two decode ranks read stage 1's part. Once stage 1
    lets the source go, its count entry goes too."""
    seq = pp.finish_prefill()

    def first_of_two_reads(request_data, transfer_id, timer):
        with pp.stage1._transfer_refcount_lock:
            pp.stage1._transfer_refcount[request_data["transfer_id"]] = 1

    monkeypatch.setattr(pp.stage1, "_serve_transfer", first_of_two_reads, raising=False)
    pp.stage1._execute_transfer(pp.write_request(seq))
    if how == "timeout":
        pp.advance(TIMEOUT_S)
    else:
        pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    pp.assert_forgotten()


def _run_listener_on(worker, monkeypatch, messages):
    """Run the real `_write_listener` loop over ``messages``, then stop."""
    queue = list(messages)

    class _Socket:
        def poll(self, timeout=None):
            if not queue:
                raise _ListenerStop
            return 1

        def recv_multipart(self):
            return [b"peer", *queue.pop(0)]

    @contextlib.contextmanager
    def _socket_ctx(*args, **kwargs):
        yield _Socket()

    monkeypatch.setattr(mc, "zmq_socket_ctx", _socket_ctx)
    worker._listener_bound = threading.Event()
    worker._listener_error = None
    with pytest.raises(_ListenerStop):
        worker._write_listener()


def test_the_write_listener_stamps_a_requests_receipt(rig, monkeypatch):
    request = rig.write_request(rig.finish_prefill())
    rig.advance(5.0)
    submitted = []
    submit = SimpleNamespace(submit=lambda _, data: submitted.append(data))
    rig.worker._side_channel_port, rig.worker._send_executor = 0, submit
    message = (mc.MSG_WRITE_REQUEST, mc.msgpack.dumps(request))
    _run_listener_on(rig.worker, monkeypatch, [message])
    assert [data["_received_at"] for data in submitted] == [mc.time.monotonic()]


def test_pp_the_stages_hear_each_other_on_their_write_listeners(pp, monkeypatch):
    seq = pp.finish_prefill()
    pp.mail_held = True
    pp.advance(TIMEOUT_S)
    pp.poll()
    ((rank, ask),) = pp.mail
    pp.mail.clear()
    assert rank == 1
    _run_listener_on(pp.stage1, monkeypatch, [ask])
    ((rank, answer),) = pp.mail
    pp.mail.clear()
    assert rank == 0 and answer[0] == mc.MSG_SOURCE_RETIRED
    _run_listener_on(pp.worker, monkeypatch, [answer])
    pp.poll()
    pp.assert_reclaimed(seq)


def _fail_once(pp, monkeypatch, worker, kind, answer=None):
    """Make ``worker``'s next send of a ``kind`` side message raise."""
    post, failed = pp._post, []

    def send(addr, parts):
        data = mc.msgpack.loads(parts[1])
        if (
            not failed
            and parts[0] == kind
            and (answer is None or data.get("answer") == answer)
        ):
            failed.append(parts)
            raise OSError("send failed")
        post(addr, parts)

    monkeypatch.setattr(worker, "_send_on_socket", send, raising=False)
    return failed


def test_pp_a_lost_answer_is_repeated_by_the_next_retire_request(pp, monkeypatch):
    seq = pp.finish_prefill()
    _fail_once(pp, monkeypatch, pp.stage1, mc.MSG_SOURCE_RETIRED)
    pp.advance(TIMEOUT_S)
    pp.poll()
    pp.assert_held(seq)
    assert not pp.stage1._unpulled.outbox  # the answer is not kept to resend
    pp.advance(mc.PP_RETIRE_ASK_INTERVAL_S)
    pp.poll()
    pp.poll()
    pp.assert_reclaimed(seq)


def test_pp_a_lost_retire_ask_is_asked_again(pp, monkeypatch):
    seq = pp.finish_prefill()
    failed = _fail_once(pp, monkeypatch, pp.worker, mc.MSG_RETIRE_SOURCE, True)
    pp.advance(TIMEOUT_S)
    pp.poll()
    assert failed
    pp.assert_held(seq)
    assert not pp.worker._unpulled.outbox  # the ask is not kept to resend
    pp.advance(mc.PP_RETIRE_ASK_INTERVAL_S)
    pp.poll()
    pp.poll()
    pp.assert_reclaimed(seq)
    pp.assert_forgotten()


def test_pp_a_release_after_an_abort_during_a_write_forgets_the_abort(pp, monkeypatch):
    """The abort reaches stage 0 while a write runs, so the sweep leaves the
    source; decode's release then frees it, and the abort goes with it."""
    seq = pp.finish_prefill()

    def write(request_data, transfer_id, timer):
        assert pp.sched.abort_request(seq.id) is True
        pp.dispatch()
        assert pp.tid(seq) in pp.worker._unpulled.abort_requested
        pp.worker._record_release(pp.tid(seq), 1)

    monkeypatch.setattr(pp.worker, "_serve_transfer", write, raising=False)
    pp.worker._execute_transfer(pp.write_request(seq))
    pp.poll()
    pp.assert_reclaimed(seq)
    pp.assert_forgotten()


def test_pp_a_lost_release_notice_is_sent_again(pp, monkeypatch):
    seq = pp.finish_prefill()
    failed = _fail_once(pp, monkeypatch, pp.worker, mc.MSG_RETIRE_SOURCE, False)
    pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    assert failed and pp.tid(seq) in pp.stage1._unpulled.held
    pp.worker._resend_stage_messages()
    pp.assert_forgotten()


def test_pp_the_write_listener_sends_failed_stage_messages_again(pp, monkeypatch):
    seq = pp.finish_prefill()
    _fail_once(pp, monkeypatch, pp.worker, mc.MSG_RETIRE_SOURCE, False)
    pp.worker._record_release(pp.tid(seq), 1)
    _run_listener_on(pp.worker, monkeypatch, [])
    pp.assert_forgotten()


@pytest.mark.parametrize("how", ["timeout", "release"])
def test_pp_a_let_go_source_is_refused_without_waiting(pp, monkeypatch, how):
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 30)
    seq = pp.finish_prefill()
    if how == "timeout":
        pp.advance(TIMEOUT_S)
    else:
        pp.worker._record_release(pp.tid(seq), 1)
    pp.poll()
    pp.assert_reclaimed(seq)
    started = time.monotonic()
    assert _served_by(pp, monkeypatch, seq) == []
    assert time.monotonic() - started < 5


def test_pp_a_write_waiting_for_its_save_is_refused_once_let_go(pp, monkeypatch):
    """A write request ahead of its save waits for it, but is woken and
    refused as soon as the stage lets the source go."""
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 30)
    pp.stage1_behind = True
    seq = pp.finish_prefill()
    served = []
    monkeypatch.setattr(pp.stage1, "_serve_transfer", _record_into(served))
    writer = threading.Thread(
        target=pp.stage1._execute_transfer, args=(pp.write_request(seq),)
    )
    writer.start()
    writer.join(0.2)
    assert writer.is_alive()
    pp.worker._record_release(pp.tid(seq), 1)  # stage 1 hears it is freed
    writer.join(5)
    assert not writer.is_alive() and served == []


def test_pp_a_later_stage_drops_the_ready_event_of_a_source_it_lets_go(pp):
    seq = pp.finish_prefill()
    pp.stage1._kv_cache_ready_events[seq.id] = object()  # its request's event
    pp.worker._record_release(pp.tid(seq), 1)
    assert seq.id not in pp.stage1._kv_cache_ready_events
