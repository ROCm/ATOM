# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Mooncake producer rank's saved prefill between its save and a completed send.

The scheduler frees a finished P/D request's source once every rank reports
the transfer in `finished_sending`. A legacy (non-chunked) TP-TP send reported
it only after every consumer's write succeeded, so a request whose decode leg
was gone -- cancelled before decode asked for the KV, or failed by a write --
kept its pages and its state slot for good, and enough of them stopped a
prefill rank from admitting anything. Such a source is given back: at once
after a failed write, after `unpulled_source_timeout_s` with no consumer at
all, and never while a write request for it is queued or running.

Stage 0 of a PP prefill frees a source on its decode ranks' releases, which a
decode rank sends whether its transfer was served or failed, and waited for
them for good. Once they are that long overdue it gives the source back: it
refuses later write requests, tells every other stage to, and reports the
source only when each answered that no write request of it is queued or
running there, since every stage reads the blocks a write request names. It
serves a write request only for a prefill whose releases it awaits.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from concurrent.futures import Future
from contextlib import nullcontext

import msgpack
import pytest
from aiter_stub import stubbed_aiter
from wait_helpers import WAIT_S, wait_until

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

TIMEOUT_S = 30.0
SAVED = {"block_ids": [3, 4], "swa_block_ids": [], "slot_index": -1}


class _Pool:
    """The send pool: runs what is submitted at once, or when the test says."""

    def __init__(self, hold=False):
        self.hold, self.held = hold, []

    def submit(self, fn, *args, **kwargs):
        future = Future()

        def run():
            try:
                future.set_result(fn(*args, **kwargs))
            except SystemError as exc:  # what a pool thread keeps for its caller
                future.set_exception(exc)

        self.held.append(run) if self.hold else run()
        return future

    def run_next(self):
        self.held.pop(0)()


class _Clock:
    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr(mc.time, "monotonic", lambda: self.now)

    def pass_(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    return _Clock(monkeypatch)


def _producer(timeout_s=TIMEOUT_S, hold=False):
    conn = object.__new__(mc.MooncakeConnector)
    conn.is_producer = True
    conn.pp_size, conn.pp_rank, conn.tp_size, conn.tp_rank, conn.dcp_size = (
        1,
        0,
        1,
        0,
        1,
    )
    conn._side_channel_port = 1
    conn._init_transfer_state()
    conn._unpulled_source_timeout_s = timeout_s
    conn._send_executor = _Pool(hold)
    conn.write_done = []  # (decode's request id, success, started_writes)
    conn._send_write_done = (
        lambda host, port, req_id, *_a, **kw: conn.write_done.append(
            (req_id, kw["success"], kw["started_writes"])
        )
    )
    conn.executed = []  # the write requests a send worker ran
    return conn


def _served(conn, transfer_id, *, last=True):
    """A send worker's transfer that wrote: what `_execute_transfer` does once
    the consumer was told, for the rank's last consumer or an earlier one."""

    def execute(request):
        conn.executed.append(request["request_id"])
        if last:
            with conn._completion_lock:
                conn._mark_done_sending(transfer_id)
            conn._drop_completed_prefill(transfer_id)
        else:
            with conn._transfer_refcount_lock:
                conn._transfer_refcount[transfer_id] = 1
        return True

    return execute


def _failing(conn):
    """A send worker's transfer that failed before it wrote anything."""

    def execute(request):
        conn.executed.append(request["request_id"])
        conn._notify_transfer_result(request, success=False, started_writes=False)

    return execute


def _write_request(transfer_id, request_id="decode-1"):
    return {
        "request_id": request_id,
        "transfer_id": transfer_id,
        "consumer_host": "10.0.0.2",
        "consumer_rpc_port": 42000,
        "notify_host": "10.0.0.2",
        "notify_port": 42001,
        "write_nonce": 1,
    }


def _receive(monkeypatch, conn, *requests):
    """Run the write listener over these messages, as they arrive: a write
    request, or what another stage of a PP prefill sends, (type, body)."""

    class _Stop(Exception):
        pass

    messages = [
        (
            [mc.MSG_WRITE_REQUEST, msgpack.dumps(m)]
            if isinstance(m, dict)
            else [m[0], msgpack.dumps(m[1])]
        )
        for m in requests
    ]

    class _Socket:
        def poll(self, timeout):
            if not messages:
                raise _Stop
            return mc.zmq.POLLIN

        def recv_multipart(self):
            return [b"peer", *messages.pop(0)]

    monkeypatch.setattr(mc, "zmq_socket_ctx", lambda *_a, **_k: nullcontext(_Socket()))
    with pytest.raises(_Stop):
        conn._write_listener()


def _sent(conn):
    """What this rank reports to the scheduler as sent, as a step collects it."""
    return conn.get_finished().finished_sending


def test_a_saved_prefill_no_consumer_asks_for_is_given_back_after_the_timeout(clock):
    conn = _producer()
    conn.cache_saved_prefills({7: dict(SAVED)})

    clock.pass_(TIMEOUT_S - 1)
    assert _sent(conn) == set(), "a consumer may still come"

    clock.pass_(1)
    assert _sent(conn) == {7}, "the scheduler frees a finished source on this report"
    assert 7 not in conn._completed_prefills
    assert _sent(conn) == set(), "reported once"


def test_the_idle_write_listener_gives_it_back_too(monkeypatch, clock):
    # A prefill rank with nothing to run polls nothing: the listener's own
    # turn has to do it, as it expires the chunked lookups.
    conn = _producer()
    conn.cache_saved_prefills({7: dict(SAVED)})
    clock.pass_(TIMEOUT_S)

    _receive(monkeypatch, conn)

    assert conn.done_sending == {7}


def test_a_write_request_for_a_source_given_back_is_refused_before_any_read(
    monkeypatch, clock
):
    conn = _producer()
    conn._execute_transfer = _served(conn, 7)
    conn.cache_saved_prefills({7: dict(SAVED)})
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == {7}

    _receive(monkeypatch, conn, _write_request(7))

    assert conn.executed == [], "its pages may hold another request's KV by now"
    # It wrote nothing, so decode fails the request without holding its pages.
    assert conn.write_done == [("decode-1", False, False)]
    assert _sent(conn) == set()


def test_a_failed_write_gives_the_source_back_at_once(monkeypatch, clock):
    # Decode aborts a request any of whose producer ranks failed its write, so
    # no consumer comes back for this source.
    conn = _producer()
    conn._execute_transfer = _failing(conn)
    conn.cache_saved_prefills({7: dict(SAVED)})

    _receive(monkeypatch, conn, _write_request(7))

    assert conn.executed == ["decode-1"]
    assert conn.write_done == [("decode-1", False, False)]
    assert _sent(conn) == {7}
    assert 7 not in conn._completed_prefills


def test_a_transfer_that_raises_gives_the_source_back_too(monkeypatch, clock):
    conn = _producer()

    def execute(request):
        raise SystemError("a send worker died in its transfer")

    conn._execute_transfer = execute
    conn.cache_saved_prefills({7: dict(SAVED)})

    _receive(monkeypatch, conn, _write_request(7))

    assert _sent(conn) == {7}


def test_a_source_with_a_write_request_queued_or_running_is_not_given_back(
    monkeypatch, clock
):
    # The request may wait behind the send pool for longer than the timeout;
    # freeing the source then would let the write read another request's KV.
    conn = _producer(hold=True)
    conn._execute_transfer = _served(conn, 7)
    conn.cache_saved_prefills({7: dict(SAVED)})
    _receive(monkeypatch, conn, _write_request(7))

    clock.pass_(10 * TIMEOUT_S)
    assert _sent(conn) == set()
    assert 7 in conn._completed_prefills

    conn._send_executor.run_next()
    assert conn.executed == ["decode-1"]
    assert _sent(conn) == {7}, "by the transfer itself, once"
    clock.pass_(10 * TIMEOUT_S)
    assert _sent(conn) == set()


def test_a_write_request_ahead_of_its_save_stops_the_clock(monkeypatch, clock):
    # Decode can ask before this rank's step delivered the save: the transfer
    # waits for it (`_wait_for_prefill_data`), and the save must not start a
    # clock the request already answered.
    conn = _producer(hold=True)
    conn._execute_transfer = _served(conn, 7)
    _receive(monkeypatch, conn, _write_request(7))
    conn.cache_saved_prefills({7: dict(SAVED)})

    clock.pass_(10 * TIMEOUT_S)
    assert _sent(conn) == set()

    conn._send_executor.run_next()
    assert _sent(conn) == {7}


def test_a_rank_some_of_whose_consumers_never_come_waits_the_timeout_again(
    monkeypatch, clock
):
    # Two decode ranks read from this prefill rank; the first was served.
    conn = _producer()
    conn._execute_transfer = _served(conn, 7, last=False)
    conn.cache_saved_prefills({7: dict(SAVED)})
    clock.pass_(TIMEOUT_S - 1)
    _receive(monkeypatch, conn, _write_request(7, "decode-1/rank0"))

    clock.pass_(TIMEOUT_S - 1)
    assert _sent(conn) == set(), "the timeout counts from the last write's end"

    clock.pass_(1)
    assert _sent(conn) == {7}
    assert 7 not in conn._transfer_refcount, "no count left for a transfer that is over"


def test_a_failed_write_waits_for_the_writes_still_running(monkeypatch, clock):
    conn = _producer(hold=True)
    outcomes = iter([_failing(conn), _served(conn, 7, last=False)])
    conn._execute_transfer = lambda request: next(outcomes)(request)
    conn.cache_saved_prefills({7: dict(SAVED)})
    _receive(
        monkeypatch,
        conn,
        _write_request(7, "decode-1/rank0"),
        _write_request(7, "decode-1/rank1"),
    )

    conn._send_executor.run_next()  # rank0's write fails
    assert _sent(conn) == set(), "rank1's write still reads the source"

    conn._send_executor.run_next()
    assert _sent(conn) == {7}


def test_a_timeout_of_zero_keeps_the_source_until_a_consumer_comes(monkeypatch, clock):
    conn = _producer(timeout_s=0)
    conn._execute_transfer = _served(conn, 7)
    conn.cache_saved_prefills({7: dict(SAVED)})

    clock.pass_(10_000)
    assert _sent(conn) == set()

    _receive(monkeypatch, conn, _write_request(7))
    assert _sent(conn) == {7}


def test_the_sources_given_back_are_remembered_up_to_a_bound(monkeypatch, clock):
    monkeypatch.setattr(mc, "PD_RETIRED_SOURCES_MAX", 2)
    conn = _producer()
    conn._execute_transfer = _served(conn, 0)
    conn.cache_saved_prefills({i: dict(SAVED) for i in range(3)})
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == {0, 1, 2}

    assert list(conn._source_life.retired) == [1, 2], "the oldest is forgotten first"


def test_a_later_request_issued_the_id_of_a_source_given_back_is_served(
    monkeypatch, clock
):
    # A legacy transfer id is the producer's sequence id, and a front-end
    # worker, a gRPC Session window or a --grpc-port API process issues an id
    # again after 2^24 newer requests: the save under it then is the new
    # request's.
    conn = _producer()
    conn._execute_transfer = _served(conn, 7)
    conn.cache_saved_prefills({7: dict(SAVED)})
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == {7}, "the first request of id 7 was given back"

    conn.cache_saved_prefills({7: dict(SAVED)})
    _receive(monkeypatch, conn, _write_request(7, "decode-new"))

    assert conn.executed == ["decode-new"]
    assert conn.write_done == []
    assert _sent(conn) == {7}, "by its transfer"


def test_a_source_given_back_is_forgotten_after_a_while(monkeypatch, clock):
    # Then a request issued its id is served even when decode asks before
    # this rank has its save. A late write request of the first owner is no
    # longer refused here: its transfer finds no saved prefill, or the save
    # of a later request issued the id, which it is then taken for.
    conn = _producer(hold=True)
    conn._execute_transfer = _served(conn, 7)
    conn.cache_saved_prefills({7: dict(SAVED)})
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == {7}

    clock.pass_(mc.PD_RETIRED_SOURCE_TTL_S - 1)
    _receive(monkeypatch, conn, _write_request(7, "decode-late"))
    conn._send_executor.run_next()  # the refusal's notification
    assert conn.write_done == [("decode-late", False, False)]
    assert conn.executed == []

    clock.pass_(1)
    _receive(monkeypatch, conn, _write_request(7, "decode-new"))
    assert 7 not in conn._source_life.retired
    conn.cache_saved_prefills({7: dict(SAVED)})
    conn._send_executor.run_next()

    assert conn.executed == ["decode-new"]
    assert _sent(conn) == {7}


def test_sources_given_back_long_ago_are_forgotten_when_another_is(clock):
    # So that they are not kept for want of a write request to forget them at.
    conn = _producer()
    conn.cache_saved_prefills({7: dict(SAVED), 8: dict(SAVED)})
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == {7, 8}

    clock.pass_(mc.PD_RETIRED_SOURCE_TTL_S - TIMEOUT_S)
    conn.cache_saved_prefills({9: dict(SAVED)})
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == {9}

    assert list(conn._source_life.retired) == [9]


def test_a_write_request_with_an_unhashable_id_fails_in_its_transfer(
    monkeypatch, clock
):
    # As it did before, and not in the listener, which every transfer needs
    # (the transfer's side: `unhashable-transfer-id` in test_pd_pp.py).
    conn = _producer()
    conn._execute_transfer = conn.executed.append
    broken = _write_request(7) | {"transfer_id": [7]}

    _receive(monkeypatch, conn, broken, _write_request(8, "decode-2"))

    assert [r["transfer_id"] for r in conn.executed] == [[7], 8]


@pytest.mark.parametrize("queued", [0, 1])
def test_a_write_request_a_shut_down_pool_refuses_is_not_counted(queued):
    # A source with a write request counted in flight is never given back.
    conn = _producer(hold=True)
    conn._execute_transfer = _served(conn, 7)
    conn.cache_saved_prefills({7: dict(SAVED)})
    for _ in range(queued):
        conn._submit_legacy_write(_write_request(7))

    def shut_down(*_args, **_kwargs):
        raise RuntimeError("cannot schedule new futures after shutdown")

    conn._send_executor.submit = shut_down
    with pytest.raises(RuntimeError, match="after shutdown"):
        conn._submit_legacy_write(_write_request(7, "decode-2"))

    in_flight = {7: queued} if queued else {}
    assert conn._source_life.writers == in_flight, "the requests the pool took"


# ---- A PP prefill: stage 0 waits for the decode ranks' releases, every stage
# ---- reads the blocks a write request names

STAGE_HOST = "10.0.0.1"
STAGE_PORT = 4000  # stage 0's listener; stage k's is k further at TP 1, DP 1


def _stage(pp_rank, pp_size=2, hold=False):
    """A stage of a PP prefill whose transfers write. What it sends to another
    stage's listener is kept: (address, message type, body)."""
    conn = _producer(hold=hold)
    conn.pp_size, conn.pp_rank = pp_size, pp_rank
    conn.dp_rank, conn.dp_size, conn.local_ip = 0, 1, STAGE_HOST
    conn._side_channel_port = STAGE_PORT + pp_rank

    def execute(request):
        conn.executed.append(request["request_id"])
        return True

    conn._execute_transfer = execute
    conn.to_stages = []
    conn._send_on_socket = lambda addr, parts, repeat=1: conn.to_stages.append(
        (addr, parts[0], msgpack.loads(parts[1]))
    )
    return conn


def _stage0(hold=False, pp_size=2):
    """Stage 0, which the decode ranks release to."""
    return _stage(0, pp_size, hold)


def _listener(pp_rank):
    return f"tcp://{STAGE_HOST}:{STAGE_PORT + pp_rank}"


def _asked(conn):
    """The stages stage 0 has told to retire sources since the last look, and
    which: {pp_rank: [transfer ids]}."""
    asked = {}
    for addr, kind, body in conn.to_stages:
        assert kind == mc.MSG_RETIRE_SOURCE
        pp_rank = int(addr.rsplit(":", 1)[1]) - STAGE_PORT
        asked.setdefault(pp_rank, []).extend(body["transfer_ids"])
    conn.to_stages.clear()
    return asked


def _given_back(conn):
    """What stage 0 reports once every stage it asked has answered."""
    for pp_rank, transfer_ids in _asked(conn).items():
        conn._record_stage_retired(transfer_ids, pp_rank)
    return _sent(conn)


def _pass_on(monkeypatch, sender, receiver):
    """Deliver what ``sender`` sent to ``receiver``'s listener."""
    addr = _listener(receiver.pp_rank)
    mine = [(kind, body) for to, kind, body in sender.to_stages if to == addr]
    sender.to_stages = [m for m in sender.to_stages if m[0] != addr]
    _receive(monkeypatch, receiver, *mine)
    return mine


def _release(conn, transfer_id, decode_ranks=2):
    for _ in range(decode_ranks):
        conn._record_release(transfer_id, decode_ranks)


def test_a_pp_stage_past_0_serves_what_it_is_asked_and_gives_nothing_back(
    monkeypatch, clock
):
    # It keeps no saved prefill and hears neither of a prefill's end nor of
    # its releases: stage 0 owns the page table, and answers for the source.
    conn = _stage(1)

    _receive(monkeypatch, conn, _write_request(7), _write_request(7, "decode-2"))
    clock.pass_(10 * TIMEOUT_S)

    assert conn.executed == ["decode-1", "decode-2"]
    assert _sent(conn) == set()
    assert conn.to_stages == []


def test_a_pp_prefill_no_decode_rank_releases_is_given_back_once_the_other_stage_answered(
    monkeypatch, clock
):
    conn = _stage0()
    conn.await_release([7])

    clock.pass_(TIMEOUT_S - 1)
    assert _sent(conn) == set(), "the decode ranks may still come"
    assert conn.to_stages == []

    clock.pass_(1)
    assert _sent(conn) == set(), "the other stage may hold a write request of it"
    assert conn.to_stages == [
        (_listener(1), mc.MSG_RETIRE_SOURCE, {"transfer_ids": [7]})
    ]

    _receive(
        monkeypatch, conn, (mc.MSG_SOURCE_RETIRED, {"transfer_ids": [7], "pp_rank": 1})
    )
    assert conn.done_sending == {7}, "the scheduler frees a finished source on this"
    assert _sent(conn) == {7}
    assert _sent(conn) == set(), "reported once"
    life = conn._source_life
    assert not life.awaiting_release and not life.retiring


def test_stage_0_gives_a_pp_prefill_back_only_when_every_other_stage_answered(clock):
    conn = _stage0(pp_size=3)
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()
    assert _asked(conn) == {1: [7], 2: [7]}

    conn._record_stage_retired([7], 2)
    conn._record_stage_retired([7], 2)  # a repeat counts for no other stage
    assert _sent(conn) == set(), "stage 1 may still write it"

    conn._record_stage_retired([7], 1)
    assert _sent(conn) == {7}
    conn._record_stage_retired([7], 1)  # an answer to a second ask
    assert _sent(conn) == set()


def test_a_stage_that_holds_a_write_request_answers_once_it_ended(monkeypatch, clock):
    # Decode sends a write request to every stage. Stage 0 served its own long
    # ago; this stage's still waits behind its send pool when stage 0's wait
    # for the releases ends. Freed now, the pages it names would be another
    # request's by the time it is written, and decode would take them for its own.
    stage0, stage1 = _stage0(), _stage(1, hold=True)
    stage0.await_release([7])
    _receive(monkeypatch, stage1, _write_request(7))
    clock.pass_(TIMEOUT_S)
    assert _sent(stage0) == set()

    _pass_on(monkeypatch, stage0, stage1)
    assert stage1.to_stages == [], "its write request is still to run"
    clock.pass_(10 * TIMEOUT_S)
    assert _sent(stage0) == set(), "held for as long as that takes"
    assert not stage0.done_sending

    stage1._send_executor.run_next()
    assert stage1.executed == ["decode-1"], "it read pages the request still owned"
    assert stage1.to_stages == [
        (_listener(0), mc.MSG_SOURCE_RETIRED, {"transfer_ids": [7], "pp_rank": 1})
    ]
    _pass_on(monkeypatch, stage1, stage0)
    assert _sent(stage0) == {7}


def test_a_stage_answers_after_the_last_of_its_write_requests_served_or_failed(
    monkeypatch, clock
):
    stage1 = _stage(1, hold=True)
    served = stage1._execute_transfer
    outcomes = iter([_failing(stage1), served])
    stage1._execute_transfer = lambda request: next(outcomes)(request)
    _receive(
        monkeypatch,
        stage1,
        _write_request(7, "decode-1/rank0"),
        _write_request(7, "decode-1/rank1"),
        (mc.MSG_RETIRE_SOURCE, {"transfer_ids": [7]}),
    )

    stage1._send_executor.run_next()  # rank0's write fails
    assert stage1.to_stages == [], "rank1's write request still reads the source"

    stage1._send_executor.run_next()
    assert [kind for _, kind, _ in stage1.to_stages] == [mc.MSG_SOURCE_RETIRED]
    assert not stage1._source_life.answer_after_write


def test_a_stage_with_no_write_request_of_a_source_answers_at_once_and_refuses_later_ones(
    monkeypatch, clock
):
    stage1 = _stage(1)

    _receive(monkeypatch, stage1, (mc.MSG_RETIRE_SOURCE, {"transfer_ids": [7, 8]}))
    assert stage1.to_stages == [
        (_listener(0), mc.MSG_SOURCE_RETIRED, {"transfer_ids": [7, 8], "pp_rank": 1})
    ]

    _receive(monkeypatch, stage1, _write_request(7), _write_request(9, "decode-2"))
    assert stage1.executed == ["decode-2"], "7's pages may be another request's by now"
    assert stage1.write_done == [("decode-1", False, False)]

    stage1.to_stages.clear()
    _receive(monkeypatch, stage1, (mc.MSG_RETIRE_SOURCE, {"transfer_ids": [7]}))
    assert len(stage1.to_stages) == 1, "stage 0 asked again: its answer may be lost"


def test_a_stage_that_answered_keeps_nothing_of_the_source(monkeypatch, clock):
    # As stage 0 keeps nothing of a source it gives back: a later owner of
    # the id starts from nothing here too.
    stage1 = _stage(1)
    stage1._kv_cache_ready_events[7] = object()  # its final chunk's
    stage1._transfer_refcount[7] = 1  # one of its two decode ranks was served

    _receive(monkeypatch, stage1, (mc.MSG_RETIRE_SOURCE, {"transfer_ids": [7]}))

    assert 7 not in stage1._kv_cache_ready_events
    assert 7 not in stage1._transfer_refcount


def test_stage_0_takes_no_other_stage_s_word_to_retire_a_source(monkeypatch, clock):
    # It alone hears the releases; a message that strays to it changes nothing.
    conn = _stage0()
    conn.await_release([7])

    _receive(monkeypatch, conn, (mc.MSG_RETIRE_SOURCE, {"transfer_ids": [7]}))
    _receive(monkeypatch, conn, _write_request(7))

    assert conn.to_stages == []
    assert conn.executed == ["decode-1"]
    assert 7 in conn._source_life.awaiting_release


def test_stage_0_asks_a_silent_stage_again_and_keeps_the_source(clock, caplog):
    conn = _stage0(pp_size=3)
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()
    assert _asked(conn) == {1: [7], 2: [7]}
    conn._record_stage_retired([7], 1)

    clock.pass_(mc.PD_RETIRE_ASK_INTERVAL_S - 1)
    assert _sent(conn) == set() and _asked(conn) == {}

    with caplog.at_level(logging.WARNING, logger="atom"):
        clock.pass_(1)
        assert _sent(conn) == set()
        assert _asked(conn) == {2: [7]}, "the stage that answered is not asked again"
        assert "stage(s) [2]" not in caplog.text

        clock.pass_(mc.PD_RETIRE_STALL_LOG_S)
        assert _sent(conn) == set() and _asked(conn) == {2: [7]}
        clock.pass_(mc.PD_RETIRE_ASK_INTERVAL_S)
        assert _sent(conn) == set() and _asked(conn) == {2: [7]}

    assert caplog.text.count("stage(s) [2]") == 1, "said once"
    assert not conn.done_sending, "never freed on stage 0's word alone"


def test_each_source_is_asked_about_again_on_its_own_turn(clock):
    conn = _stage0()
    conn.await_release([7])
    clock.pass_(3)
    conn.await_release([8])
    clock.pass_(TIMEOUT_S - 3)
    assert _sent(conn) == set() and _asked(conn) == {1: [7]}
    clock.pass_(3)
    assert _sent(conn) == set() and _asked(conn) == {1: [8]}

    clock.pass_(mc.PD_RETIRE_ASK_INTERVAL_S - 3)
    assert _sent(conn) == set() and _asked(conn) == {1: [7]}, "8 was asked 2 s ago"
    clock.pass_(3)
    assert _sent(conn) == set() and _asked(conn) == {1: [8]}, "7 was asked 3 s ago"


def test_stage_0_asks_the_stages_of_its_own_rank(clock):
    # A stage's listeners are a port a (DP, TP) rank apart, and the stages
    # dp_size * tp_size ports apart, as a consumer reaches them.
    conn = _stage0(pp_size=3)
    conn.tp_size, conn.tp_rank, conn.dp_size, conn.dp_rank = 2, 1, 2, 1
    conn._side_channel_port = STAGE_PORT + 3  # dp_rank * tp_size + tp_rank
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()

    assert sorted(addr for addr, _, _ in conn.to_stages) == [
        f"tcp://{STAGE_HOST}:{STAGE_PORT + 3 + 4}",
        f"tcp://{STAGE_HOST}:{STAGE_PORT + 3 + 8}",
    ]
    stage2 = _stage(2, pp_size=3)
    stage2.tp_size, stage2.tp_rank, stage2.dp_size, stage2.dp_rank = 2, 1, 2, 1
    stage2._side_channel_port = STAGE_PORT + 3 + 8
    assert stage2._stage_listener(0) == f"tcp://{STAGE_HOST}:{STAGE_PORT + 3}"


def _free_neighbouring_ports():
    """A free port whose next one is free too: the stages of a prefill listen
    on neighbouring ports at TP 1, DP 1."""
    for _ in range(64):
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                second.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port
    raise AssertionError("found no two free neighbouring ports")


def test_two_stages_settle_a_give_back_over_their_listeners():
    # Real sockets and threads: stage 0's idle listener ends the wait, tells
    # stage 1 at its port, and frees the source on the answer to its own.
    port = _free_neighbouring_ports()
    stages = []
    for pp_rank in (0, 1):
        conn = _producer(timeout_s=0.05)
        conn.pp_size, conn.pp_rank = 2, pp_rank
        conn.dp_rank, conn.dp_size, conn.local_ip = 0, 1, "127.0.0.1"
        conn._side_channel_port = port + pp_rank
        conn._execute_transfer = conn.executed.append
        # No stop: a daemon thread, it ends with pytest.
        threading.Thread(target=conn._write_listener, daemon=True).start()
        conn._await_listener()
        stages.append(conn)
    stage0, stage1 = stages

    stage0.await_release([7])
    wait_until(lambda: 7 in stage0.done_sending, "stage 0 to give the source back")
    assert 7 in stage1._source_life.retired

    write_request = msgpack.dumps(_write_request(7))  # as a decode rank sends it
    stage0._send_on_socket(
        stage0._stage_listener(1), [mc.MSG_WRITE_REQUEST, write_request]
    )
    wait_until(lambda: stage1.write_done, "stage 1's refusal")
    assert stage1.write_done == [("decode-1", False, False)]
    assert stage1.executed == []


def test_the_decode_ranks_releases_free_a_pp_prefill_once(clock):
    conn = _stage0()
    conn.await_release([7])

    conn._record_release(7, 2)
    assert _sent(conn) == set(), "the other decode rank still receives"
    conn._record_release(7, 2)
    assert _sent(conn) == {7}
    life = conn._source_life
    assert not life.awaiting_release and not life.unpulled_since, "its wait is over"

    clock.pass_(10 * TIMEOUT_S)
    conn._record_release(7, 2)  # a duplicate
    assert _sent(conn) == set(), "neither the bound nor a late release frees it again"
    assert conn.to_stages == [], "and no stage is asked about it"


def test_releases_that_complete_while_the_stages_are_asked_free_a_pp_prefill_once(
    clock,
):
    # A decode rank releases once every stage's write of it ended, so the
    # releases need no stage's answer.
    conn = _stage0()
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()

    _release(conn, 7)
    assert _sent(conn) == {7}
    assert not conn._source_life.retiring, "nothing is left to ask about"

    assert _given_back(conn) == set(), "the other stage's answer finds it released"
    clock.pass_(mc.PD_RETIRE_ASK_INTERVAL_S)
    assert _sent(conn) == set() and conn.to_stages == []


def test_a_release_recorded_as_the_bound_ends_frees_a_pp_prefill_once(clock):
    # The releases come on the listener's thread, the bound may end on the
    # scheduler's, and the other stage answers when it can: whichever records
    # the source first frees it.
    conn = _stage0()
    conn.await_release([7])
    conn._record_release(7, 2)
    clock.pass_(TIMEOUT_S)
    drop, reports = conn._drop_completed_prefill, []

    def between(transfer_id):  # the last release's two locked sections
        reports.append(_sent(conn))  # a step: it takes the release, the bound ends
        reports.append(_given_back(conn))  # the other stage answers at once
        drop(transfer_id)

    conn._drop_completed_prefill = between
    conn._record_release(7, 2)

    assert reports == [{7}, set()], "the release freed it; the bound finds it released"
    life = conn._source_life
    assert not life.retiring and not life.awaiting_release and not life.unpulled_since
    assert _sent(conn) == set()


def test_a_pp_prefill_being_written_waits_and_then_waits_again_for_its_release(
    monkeypatch, clock
):
    conn = _stage0(hold=True)
    conn.await_release([7])
    _receive(monkeypatch, conn, _write_request(7))

    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set() and conn.to_stages == [], "its pages are being read"

    conn._send_executor.run_next()
    assert conn.executed == ["decode-1"]
    clock.pass_(TIMEOUT_S - 1)
    assert _sent(conn) == set(), "the decode rank's release may still come"
    assert conn.to_stages == []
    clock.pass_(1)
    assert _sent(conn) == set()
    assert _given_back(conn) == {7}


def test_a_write_request_ahead_of_a_pp_prefill_s_end_stops_its_clock(
    monkeypatch, clock
):
    conn = _stage0(hold=True)
    _receive(monkeypatch, conn, _write_request(7))
    conn.await_release([7])

    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set() and conn.to_stages == [], "its pages are being read"

    conn._send_executor.run_next()
    assert conn.executed == ["decode-1"]
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()
    assert _given_back(conn) == {7}


def test_a_failed_write_leaves_a_pp_prefill_to_the_decode_ranks_release(
    monkeypatch, clock
):
    # A decode rank releases the request it fails, so stage 0 waits for that
    # and gives nothing back at once, as a TP-TP rank does.
    conn = _stage0()
    conn._execute_transfer = _failing(conn)
    conn.await_release([7])

    _receive(monkeypatch, conn, _write_request(7))
    assert conn.write_done == [("decode-1", False, False)]
    assert _sent(conn) == set() and conn.to_stages == []

    _release(conn, 7)
    assert _sent(conn) == {7}
    clock.pass_(10 * TIMEOUT_S)
    assert _sent(conn) == set()


def test_a_write_request_for_a_pp_prefill_given_back_is_refused_and_its_release_ignored(
    monkeypatch, clock
):
    conn = _stage0()
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()

    # From the moment stage 0 tells the other stages, not only once they answered.
    _receive(monkeypatch, conn, _write_request(7))
    assert conn.executed == [], "the other stages were told it is given back"
    assert conn.write_done == [("decode-1", False, False)]
    assert _given_back(conn) == {7}

    _receive(monkeypatch, conn, _write_request(7, "decode-2"))
    assert conn.executed == [], "its pages may hold another request's KV by now"
    # Stage 0's refusal fails the request on decode, whatever the other stages wrote.
    assert conn.write_done[1:] == [("decode-2", False, False)]

    _release(conn, 7)  # the decode ranks release the request they failed
    assert _sent(conn) == set()


def test_a_pp_prefill_released_before_its_end_is_reported_waits_for_nothing(clock):
    # The decode ranks can be done before the stage's next step reports the
    # end, where the stage's send process serves them on its word of the KV.
    conn = _stage0()
    _release(conn, 7)
    assert _sent(conn) == {7}

    clock.pass_(mc.PREFILL_LOOKUP_TIMEOUT - 1)
    conn.await_release([7])
    clock.pass_(10 * TIMEOUT_S)
    assert _sent(conn) == set() and conn.to_stages == []


def test_a_pp_prefill_issued_the_id_of_one_released_before_is_freed_as_its_own(clock):
    # Sequence ids come round again: the record of an earlier owner's release
    # stands neither for the later request's releases nor for its bound.
    conn = _stage0()
    _release(conn, 7)
    assert _sent(conn) == {7}

    clock.pass_(mc.PREFILL_LOOKUP_TIMEOUT)
    conn.await_release([7])
    _release(conn, 7)
    assert _sent(conn) == {7}, "the later request's own releases"

    clock.pass_(mc.PREFILL_LOOKUP_TIMEOUT)
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()
    assert _given_back(conn) == {7}, "and the one after it, which no rank releases"


def test_a_later_pp_prefill_issued_the_id_of_one_given_back_is_served(
    monkeypatch, clock
):
    conn = _stage0()
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()
    assert _given_back(conn) == {7}, "the first request of id 7 was given back"

    clock.pass_(mc.PREFILL_LOOKUP_TIMEOUT)
    conn.await_release([7])
    _receive(monkeypatch, conn, _write_request(7, "decode-new"))

    assert conn.executed == ["decode-new"]
    assert conn.write_done == []


def test_a_pp_prefill_given_back_after_one_release_leaves_a_later_owner_no_count(clock):
    # Two decode ranks; the first request's second never released it.
    conn = _stage0()
    conn.await_release([7])
    conn._record_release(7, 2)
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()
    assert _given_back(conn) == {7}

    clock.pass_(mc.PREFILL_LOOKUP_TIMEOUT)
    conn.await_release([7])
    conn._record_release(7, 2)
    assert _sent(conn) == set(), "the later request's other rank still receives"
    conn._record_release(7, 2)
    assert _sent(conn) == {7}


def test_a_later_pp_prefill_is_not_held_by_what_the_first_owner_of_its_id_left(clock):
    # A stage that never answered leaves the first owner's source held and
    # its question open; the id's next owner starts its own wait.
    conn = _stage0()
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set() and _asked(conn) == {1: [7]}

    conn.await_release([7])
    assert not conn._source_life.retiring
    clock.pass_(TIMEOUT_S - 1)
    assert _sent(conn) == set() and conn.to_stages == [], "counted from its own end"
    clock.pass_(1)
    assert _sent(conn) == set()
    assert _given_back(conn) == {7}


def test_a_timeout_of_zero_keeps_a_pp_prefill_until_its_releases(clock):
    conn = _stage0()
    conn._unpulled_source_timeout_s = 0.0
    conn.await_release([7])

    clock.pass_(100 * TIMEOUT_S)
    assert _sent(conn) == set() and conn.to_stages == []
    _release(conn, 7)
    assert _sent(conn) == {7}


@pytest.mark.parametrize("pp_rank, waits", [(0, True), (1, False)])
def test_only_stage_0_waits_for_a_whole_prompt_prefill_s_releases(
    pp_rank, waits, clock
):
    # The other stages hold no claim: stage 0 owns the page table.
    conn = _stage(pp_rank)
    metadata = mc.ConnectorMetadata()
    metadata.add_new_req_to_save(7, [3, 4], {})

    conn.start_load_kv(metadata)

    assert 7 not in conn._completed_prefills, "a PP stage keeps no saved prefill"
    assert (7 in conn._source_life.awaiting_release) is waits
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()
    assert bool(conn.to_stages) is waits, "stage 0 gives it back; it asks the other"


def test_the_releases_are_remembered_up_to_a_bound(monkeypatch, clock):
    monkeypatch.setattr(mc, "PD_RETIRED_SOURCES_MAX", 2)
    conn = _stage0()
    for transfer_id in (1, 2, 3):
        _release(conn, transfer_id)
    assert list(conn._released_transfers) == [2, 3]

    clock.pass_(mc.PD_RETIRED_SOURCE_TTL_S)
    _release(conn, 4)
    assert list(conn._released_transfers) == [4]


# ---- Stage 0 of a PP prefill serves a write request only for a prefill it awaits


def test_stage_0_serves_a_write_request_ahead_of_the_prefill_s_end_once_it_hears_of_it(
    caplog,
):
    # Decode can ask before the stage's next step reports the end: its send
    # worker waits for that word, as a TP-TP transfer waits for its save.
    conn = _stage0()
    worker = threading.Thread(
        target=conn._serve_legacy_write, args=(_write_request(7), 7), daemon=True
    )
    with caplog.at_level(logging.DEBUG, logger="atom"):
        worker.start()
        wait_until(
            lambda: conn._completed_prefills_cv._waiters, "the send worker to wait"
        )
        assert conn.executed == []

        conn.await_release([7])
        worker.join(WAIT_S / 4)  # woken by that word, not by the end of its wait

    assert not worker.is_alive()
    assert conn.executed == ["decode-1"]
    assert conn.write_done == []
    assert "for word of its prefill's end" in caplog.text, "how long it waited"

    with caplog.at_level(logging.DEBUG, logger="atom"):
        caplog.clear()
        assert conn._serve_legacy_write(_write_request(7, "decode-2"), 7)
    assert "for word of its prefill's end" not in caplog.text, "this one did not wait"


def test_stage_0_fails_a_write_request_for_a_prefill_it_never_hears_the_end_of(
    monkeypatch, clock
):
    # Nothing but the request names its blocks: reading them would send
    # whatever request owns them now.
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 0.05)
    conn = _stage0()

    _receive(monkeypatch, conn, _write_request(7))

    assert conn.executed == []
    assert conn.write_done == [("decode-1", False, False)], "no page of D's to hold"
    assert not conn._source_life.writers


def test_stage_0_waits_no_longer_than_the_write_request_s_deadline(clock):
    conn = _stage0()
    request = _write_request(7) | {"_deadline": clock.now - 1}
    started = time.perf_counter()

    assert conn._serve_legacy_write(request, 7) is None

    assert time.perf_counter() - started < mc.PREFILL_LOOKUP_TIMEOUT / 2
    assert conn.executed == []


def test_stage_0_fails_a_write_request_for_a_pp_prefill_its_decode_ranks_released(
    monkeypatch, clock
):
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 0.05)
    conn = _stage0()
    conn.await_release([7])
    _release(conn, 7)
    assert _sent(conn) == {7}

    _receive(monkeypatch, conn, _write_request(7))

    assert conn.executed == [], "its pages may hold another request's KV by now"
    assert conn.write_done == [("decode-1", False, False)]


def test_stage_0_fails_a_write_request_for_a_pp_prefill_it_gave_back_and_forgot(
    monkeypatch, clock
):
    # The refusal at once lasts as long as the give-back is remembered. After
    # that the request is not served either: stage 0 does not await the prefill.
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 0.05)
    conn = _stage0()
    conn.await_release([7])
    clock.pass_(TIMEOUT_S)
    assert _sent(conn) == set()
    assert _given_back(conn) == {7}

    clock.pass_(mc.PD_RETIRED_SOURCE_TTL_S)
    _receive(monkeypatch, conn, _write_request(7, "decode-late"))

    assert 7 not in conn._source_life.retired, "forgotten"
    assert conn.executed == [], "its pages may hold another request's KV by now"
    assert conn.write_done == [("decode-late", False, False)]


def test_a_tp_tp_source_given_back_twice_under_one_id_is_reported_each_time(clock):
    # Only a PP prefill's stage 0 keeps a record of what was released: a TP-TP
    # rank's report of an id says nothing of the id's next owner.
    conn = _producer()
    for _owner in range(2):
        conn.cache_saved_prefills({7: dict(SAVED)})
        clock.pass_(TIMEOUT_S)
        assert _sent(conn) == {7}


def test_the_oldest_wait_ends_first_and_a_younger_one_is_not_looked_at(clock):
    # A step and the idle listener both end the waits that are due, under the
    # lock the send workers take: they stop at the first that is not.
    conn = _producer()
    conn.cache_saved_prefills({1: dict(SAVED)})
    clock.pass_(1)
    conn.cache_saved_prefills({2: dict(SAVED), 3: dict(SAVED)})
    clock.pass_(1)
    conn.cache_saved_prefills({1: dict(SAVED), 4: dict(SAVED)})  # 1 again: newest
    life = conn._source_life
    assert list(life.unpulled_since) == [2, 3, 1, 4]

    class _Looked(dict):
        looked = 0

        def items(self):
            for item in super().items():
                _Looked.looked += 1
                yield item

    life.unpulled_since = _Looked(life.unpulled_since)
    clock.pass_(TIMEOUT_S - 1)
    assert _sent(conn) == {2, 3}
    assert _Looked.looked == 3, "the two that were due and the first that was not"


@pytest.mark.parametrize(
    "config, expected", [({}, None), ({"unpulled_source_timeout_s": 45}, 45.0)]
)
def test_the_timeout_is_the_producer_configs_or_the_default(config, expected):
    if expected is None:  # Read here, so that the file collects without it.
        expected = mc.PD_UNPULLED_SOURCE_TIMEOUT_S
    assert mc.unpulled_source_timeout_s(config) == expected


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), "soon", None, True])
def test_a_timeout_that_is_no_duration_is_refused(value):
    with pytest.raises(ValueError, match="unpulled_source_timeout_s"):
        mc.unpulled_source_timeout_s({"unpulled_source_timeout_s": value})
