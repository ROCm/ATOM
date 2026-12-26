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
"""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import nullcontext

import msgpack
import pytest
from aiter_stub import stubbed_aiter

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
    """Run the write listener over these write requests, as they arrive."""

    class _Stop(Exception):
        pass

    messages = [msgpack.dumps(request) for request in requests]

    class _Socket:
        def poll(self, timeout):
            if not messages:
                raise _Stop
            return mc.zmq.POLLIN

        def recv_multipart(self):
            return [b"peer", mc.MSG_WRITE_REQUEST, messages.pop(0)]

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


def test_a_pp_stage_serves_its_write_requests_as_before(monkeypatch, clock):
    # A PP stage keeps no saved prefill (stage 0 frees on the consumer's
    # releases), so nothing of its is ever given back or refused.
    conn = _producer()
    conn.pp_size = 2
    conn._execute_transfer = _failing(conn)

    _receive(monkeypatch, conn, _write_request(7), _write_request(7, "decode-2"))
    clock.pass_(10 * TIMEOUT_S)

    assert conn.executed == ["decode-1", "decode-2"]
    assert _sent(conn) == set()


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
