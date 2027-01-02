# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PD_RECV_STAGE_LIMIT: prefill stages take turns writing into a decode rank. A
turn ends with the stage's write-done or by itself, though the write may go on. A prefill
that does not answer, or is not connected, is asked nothing more, and what waits for it
fails in the end."""

import logging
import threading
import time
from math import inf
from types import SimpleNamespace

import msgpack
import pytest
import zmq
from aiter_stub import stubbed_aiter
from pd_mla_helpers import _Dest
from test_pd_pp import _one_row_staging_consumer
from zmq import Context  # before that helper replaces it

from atom.kv_transfer.disaggregation.mooncake import landing as landing_module
from atom.kv_transfer.disaggregation.types import ConnectorMetadata
from atom.utils import get_open_port

STAGES = 8


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


class _Clock(threading.Condition):
    """The connector's clock, which only `later` moves, and its `_write_cv`."""

    now, wakes, sleep = 1000.0, inf, staticmethod(time.sleep)

    def monotonic(self):
        return self.now

    def wait(self, timeout=None):
        self.wakes = inf if timeout is None else self.now + timeout
        return super().wait()

    def later(self, seconds):
        with self:
            self.now += seconds
            if self.now >= self.wakes:
                self.notify_all()


@pytest.fixture
def consumer(monkeypatch):
    """A decode rank's real connector without RDMA or sockets, on a `_Clock`. `settled`
    starts its write-request thread. `conn.sent` lists the stages whose write request
    went out, `conn.away` the hosts that are not connected."""
    made = []

    def make(limit, dp_rank=0, landing=False):
        from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

        clock = _Clock()
        monkeypatch.setattr(mc, "time", clock)
        monkeypatch.setattr(landing_module, "time", clock)
        monkeypatch.setenv("ATOM_PD_RECV_STAGE_LIMIT", str(limit))
        monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
        conn = _one_row_staging_consumer(monkeypatch, send=None)
        conn._has_slot_regions = False  # so its receives take no staging row
        conn.dp_rank, conn.sent, conn.away = dp_rank, [], set()
        conn._send_release = lambda req_id: None
        if landing:  # a slot for every stage of one prefill and one of the next
            conn._landing = _Dest(pool_slots=STAGES + 1).recv
            conn._landing._finish = conn._complete_recv

        def send(addr, parts):
            body = msgpack.loads(parts[1])
            stage = int(addr.rsplit(":", 1)[1]) - 6301
            conn.sent.append((body["request_id"], stage, body["write_nonce"]))

        def socket(_):
            sock = SimpleNamespace(setsockopt=lambda *_: None)
            sock.connect = lambda addr: setattr(sock, "addr", addr)
            sock.getsockopt = lambda _: (
                0 if any(host in sock.addr for host in conn.away) else zmq.POLLOUT
            )
            sock.send_multipart = lambda parts, _: send(sock.addr, parts)
            return sock

        conn._send_on_socket, conn._write_cv, conn.later = send, clock, clock.later
        conn.zmq_context = SimpleNamespace(socket=socket)
        conn._write_thread = threading.Thread(target=conn._write_request_loop)
        made.append(conn)
        return conn

    yield make
    for conn in made:
        conn.close()  # wakes its thread, whatever that waits for
        if conn._write_thread.ident:
            conn._write_thread.join(5)
            assert not conn._write_thread.is_alive()


def receive(
    conn, *rids, chunked=False, host="192.0.2.1", tp=1, stages=STAGES, port=6301
):
    for rid in rids:
        meta = ConnectorMetadata._build_req_meta(
            req_id=rid,
            local_block_ids=[0],
            kv_transfer_params={
                "remote_block_ids": [1],
                "remote_host": host,
                "remote_handshake_port": port,
                "tp_size": tp,
                "remote_pp_size": stages,
                "transfer_id": 9,
                "chunked_transfer": chunked,
            },
        )
        metadata = SimpleNamespace(
            request_id_to_transfer_id={rid: 9}, reqs_to_recv={rid: meta}
        )
        conn.start_load_kv(metadata)


def write_done(conn, i, other=0, **kw):
    """What the notification listener does with a MSG_WRITE_DONE of `conn.sent[i]`."""
    rid, stage, nonce = conn.sent[i]
    conn._record_write_done(rid, stage, 0, nonce ^ other, landed_slots=[], **kw)


def ack(conn, i):
    """What it does with its MSG_WRITE_ACK."""
    rid, stage, nonce = conn.sent[i]
    data = {"request_id": rid, "pp_rank": stage, "write_nonce": nonce}
    conn._record_write_ack({**data, "write_window_s": 210.0})


def until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def settled(conn, n):
    """n write requests went out, and no more do."""
    if not conn._write_thread.ident:
        conn._write_thread.start()
    until(lambda: len(conn.sent) >= n)
    time.sleep(0.02)
    assert len(conn.sent) == n


def ended(conn, finished=frozenset(), failed=frozenset()):
    """`get_finished` reports these in the end, and no other."""
    done, lost, deadline = set(), set(), time.monotonic() + 5
    while True:
        out = conn.get_finished()
        done, lost = done | out.finished_recving, lost | out.failed_recving
        assert done <= finished and lost <= failed and time.monotonic() < deadline
        if (done, lost) == (finished, failed):
            return


def test_off_sends_every_stage_at_once_with_the_old_entries(consumer):
    conn = consumer(0, dp_rank=3)
    receive(conn, "r0")
    assert conn._stage_turns is None
    assert all(len(entry) == 2 for entry in conn._write_queue)
    settled(conn, STAGES)
    assert [stage for _, stage, _ in conn.sent] == list(range(STAGES))


@pytest.mark.parametrize("limit", [1, 3])
def test_no_more_than_the_limit_have_their_turn(consumer, limit):
    conn = consumer(limit)
    receive(conn, "r0", "r1")
    settled(conn, limit)
    assert len(conn._ask_links) == STAGES  # all connected ahead of their turns
    conn._record_write_fence = lambda: SimpleNamespace(query=lambda: False)
    receive(conn, "r2")  # the GPU is not done with its pages: no turn waits for that
    write_done(conn, 0, other=1)  # another attempt's ends none
    for done in range(2 * STAGES):
        # `done` turns ended: that many plus the limit went out, no more.
        settled(conn, min(done + limit, 2 * STAGES))
        for _ in range(3):  # the producer sends each one three times
            write_done(conn, done)
    # Both receives, in order, every stage once.
    assert [rid for rid, _, _ in conn.sent] == ["r0"] * STAGES + ["r1"] * STAGES
    assert sorted(s for _, s, _ in conn.sent[:STAGES]) == list(range(STAGES))
    ended(conn, finished={"r0", "r1"})


@pytest.mark.parametrize("landing", [False, True])
def test_a_failed_stage_is_the_last_one_asked_of_its_receive(consumer, landing):
    """The rest would write for nothing, or, asked of a prefill that came back without
    the source, wait for it. The receive fails once what was asked has ended."""
    conn = consumer(2, landing=landing)
    receive(conn, "r0", "r1")
    settled(conn, 2)
    write_done(conn, 0, success=False, started_writes=False)
    settled(conn, 3)
    ended(conn)
    write_done(conn, 1)
    ended(conn, failed={"r0"})
    settled(conn, 4)
    assert [rid for rid, _, _ in conn.sent] == ["r0", "r0", "r1", "r1"]


@pytest.mark.parametrize("row", [False, True])
def test_a_receive_that_takes_no_turn_waits_for_none(consumer, row):
    """The stages of a chunked one report only when its prefill ends. And for one that
    holds a staging row the runner thread would wait, once all rows are taken."""
    conn = consumer(1)
    receive(conn, "r0", stages=1)  # has the only turn
    if row:
        conn._has_slot_regions = True
        conn._staging_slots, conn._staging_pool_size = type(conn._staging_slots)(1), 1
    receive(conn, "r1", chunked=not row)
    conn._has_slot_regions = False
    receive(conn, "r2")
    settled(conn, 1 + STAGES)
    assert [e[:2] for e in conn.sent[1:]] == [("r1", s) for s in range(STAGES)]


def test_the_stages_of_a_chunked_receive_may_take_short_turns(
    consumer, monkeypatch, caplog
):
    """Each lets the next one go with its report, or after the turn's length, a second at
    most, and holds nothing back. First stage first, on every decode rank: the pipeline
    has their pages ready in that order. A full turn goes on beside them."""
    monkeypatch.setenv("ATOM_PD_RECV_CHUNKED_TURN_MS", "5000")
    with caplog.at_level(logging.INFO, logger="atom"):
        conn = consumer(2, dp_rank=11)
    assert "for at most 1000 ms" in caplog.text
    receive(conn, "r0", stages=1)
    receive(conn, "r1", chunked=True)
    receive(conn, "r2")
    settled(conn, 2)
    ack(conn, 0)
    for i in range(STAGES):
        if i % 2:
            write_done(conn, 1 + i)
        else:
            conn.later(0.5)
            settled(conn, 2 + i)
            conn.later(0.5)
        settled(conn, 3 + i)
    assert [e[:2] for e in conn.sent[1:-1]] == [("r1", s) for s in range(STAGES)]
    assert conn.sent[-1][:2] == ("r2", 3)


# All read from the one rank of each stage; from its two in turn; DP ranks, from its first.
@pytest.mark.parametrize("tp, remote_tp, sources", [(8, 1, 1), (8, 2, 2), (1, 4, 1)])
def test_ranks_that_read_one_prefill_gpu_are_spread_over_the_stages(
    consumer, tp, remote_tp, sources
):
    for rank in range(8):
        conn = consumer(8, dp_rank=rank // tp)
        conn.tp_rank, conn.tp_size = rank % tp, tp
        receive(conn, "r0", tp=remote_tp)
        ports = [int(ask.addr.rsplit(":", 1)[1]) for ask in conn._write_queue]
        stages = [(port - 6301) // remote_tp for port in ports]
        assert stages == [(rank // sources + i) % STAGES for i in range(STAGES)]


@pytest.mark.parametrize("landing", [False, True])
@pytest.mark.parametrize("acked, turn_s", [(True, 30), (False, 1)])
def test_a_silent_prefill_costs_one_turn_and_its_receives_fail(
    consumer, landing, acked, turn_s
):
    """It is asked nothing after the stage that went silent, and after a write window its
    receives fail, the one that only waited as well. Not so one with a stage that did not
    even acknowledge: that may still get the request and write."""
    conn = consumer(1, landing=landing)
    receive(conn, "r0", "r1")
    receive(conn, "other", host="192.0.2.9")
    settled(conn, 1)
    if acked:
        ack(conn, 0)
    conn.later(turn_s - 0.5)
    settled(conn, 1)
    conn.later(0.5)
    for i in range(1, 1 + STAGES):
        settled(conn, i + 1)
        write_done(conn, i)
    assert {rid for rid, _, _ in conn.sent[1:]} == {"other"}
    ended(conn, finished={"other"})
    conn.later(209.5 - turn_s)
    settled(conn, 1 + STAGES)
    ended(conn)
    conn.later(1)
    ended(conn, failed={"r0", "r1"} if acked else {"r1"})
    if not acked:
        ack(conn, 0)
        conn.later(211)
        ended(conn, failed={"r0"})
    receive(conn, "r2", stages=1)  # it may be back: what was before does not count
    settled(conn, 2 + STAGES)
    conn.later(30)  # nor does a turn that ran out while nothing waited
    receive(conn, "r3", stages=1)
    settled(conn, 3 + STAGES)
    assert {rid for rid, _, _ in conn._stage_turns.asked} == {"r2", "r3"}
    assert not (landing and conn._landing._cannot_land)


@pytest.mark.parametrize("answer, turn_s", [(ack, 1), (write_done, 30)])
def test_a_late_answer_puts_its_prefill_back_in_front(consumer, answer, turn_s):
    """Of a live stage that acknowledged late, or whose write outlasted its turn."""
    conn = consumer(1)
    receive(conn, "r0", "r1")
    receive(conn, "other", host="192.0.2.9", stages=2)
    settled(conn, 1)
    if answer is write_done:
        ack(conn, 0)
    conn.later(turn_s)
    settled(conn, 2)
    answer(conn, 0)
    settled(conn, 2)  # the other one has the turn
    for i in range(1, 2 * STAGES + 2):
        settled(conn, i + 1)
        write_done(conn, i)
    order = ["r0", "other"] + ["r0"] * 7 + ["r1"] * 8 + ["other"]
    assert [rid for rid, _, _ in conn.sent] == order
    write_done(conn, 0)
    ended(conn, finished={"r0", "r1", "other"})


@pytest.mark.parametrize("away_s", [9, 10])
def test_a_prefill_without_a_connection_is_not_asked(consumer, monkeypatch, away_s):
    """Nor do its stages keep a turn. What waits for it is asked if it is back within 10 s
    and fails otherwise, at once if nothing of it was asked, whoever has the turn."""
    conn = consumer(1)
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "60")
    receive(conn, "r0", stages=2)
    receive(conn, "other", host="192.0.2.9", stages=2)
    settled(conn, 1)
    ack(conn, 0)
    conn.away.add("192.0.2.1")
    conn.later(0.05)
    settled(conn, 2)
    ack(conn, 1)
    receive(conn, "r1", stages=1)
    until(lambda: len(conn._stage_turns.queue) == 3)  # taken in though a turn runs
    conn.later(away_s)
    settled(conn, 2)
    if away_s == 10:
        ended(conn, failed={"r1"})
        return
    conn.away.clear()
    for i in range(5):
        write_done(conn, i)
        conn.later(0.05)
        settled(conn, min(i + 2, 5))
    assert [rid for rid, _, _ in conn.sent] == ["r0", "other", "r0", "other", "r1"]
    ended(conn, finished={"r0", "r1", "other"})


def test_a_first_contact_takes_no_turn_from_its_prefill(consumer):
    conn = consumer(1)
    conn.away.add("192.0.2.1:6302")  # its second stage is still connecting
    receive(conn, "r0", stages=2)
    receive(conn, "other", host="192.0.2.9")
    settled(conn, 1)


def test_no_request_is_kept_for_whoever_comes_up_at_the_address(consumer):
    """On real sockets, as it rests on what theirs does without a connection."""
    conn, port = consumer(1), get_open_port()
    with Context() as conn.zmq_context:
        receive(conn, "r0", host="127.0.0.1", stages=1, port=port)
        settled(conn, 0)  # its thread runs
        until(lambda: conn.later(0.05) or conn.failed_recving)
        prefill = conn.zmq_context.socket(zmq.ROUTER)
        prefill.bind(f"tcp://127.0.0.1:{port}")
        until(lambda: conn._away_since(f"tcp://127.0.0.1:{port}") is None)
        receive(conn, "r1", host="127.0.0.1", stages=1, port=port)
        until(lambda: conn.later(0.05) or prefill.poll(1))
        assert msgpack.loads(prefill.recv_multipart()[2])["request_id"] == "r1"
        conn.close()
        conn._write_thread.join(5)
        conn.zmq_context.destroy(linger=0)
