# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PD_RECV_STAGE_LIMIT: prefill stages take turns writing into a decode rank. The
write requests of its receives wait for a turn, which the stage's write-done ends; one
that runs out first ends too, though the write may go on, and the rest of that receive
waits for the stage."""

import logging
import threading
import time
from math import inf
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from pd_mla_helpers import _Dest
from test_pd_pp import _one_row_staging_consumer

from atom.kv_transfer.disaggregation.mooncake import landing as landing_module
from atom.kv_transfer.disaggregation.types import ConnectorMetadata

STAGES = 8


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


@pytest.fixture
def consumer(monkeypatch):
    """A decode rank's real connector without RDMA or sockets, on a clock that only
    `conn.later` moves. The test starts its write-request thread; `sent` lists the
    stages whose write request went out."""
    made = []

    def make(limit, dp_rank=0, landing=False):
        from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

        clock = SimpleNamespace(now=1000.0, sleep=time.sleep)
        clock.monotonic = lambda: clock.now
        monkeypatch.setattr(mc, "time", clock)
        monkeypatch.setattr(landing_module, "time", clock)
        monkeypatch.setenv("ATOM_PD_RECV_STAGE_LIMIT", str(limit))
        monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
        conn = _one_row_staging_consumer(monkeypatch, send=None)
        conn._has_slot_regions = False  # so its receives take no staging row
        conn.dp_rank = dp_rank
        conn._send_release = lambda req_id: None
        if landing:  # a slot for every stage of one prefill and one of the next
            conn._landing = _Dest(pool_slots=STAGES + 1).recv
            conn._landing._finish = conn._complete_recv
        sent, wait, wakes = [], conn._write_cv.wait, [inf]

        def send(addr, parts):
            body = mc.msgpack.loads(parts[1])
            stage = int(addr.rsplit(":", 1)[1]) - 6301
            sent.append((body["request_id"], stage, body["write_nonce"]))

        def wait_on_clock(timeout):
            wakes[0] = clock.now + (inf if timeout is None else timeout)
            return wait()

        def later(seconds):
            with conn._write_cv:
                clock.now += seconds
                if clock.now >= wakes[0]:
                    conn._write_cv.notify_all()

        conn._send_on_socket, conn.later = send, later
        conn._write_cv.wait = wait_on_clock
        conn._write_thread = threading.Thread(
            target=conn._write_request_loop, daemon=True
        )
        made.append(conn)
        return conn, sent

    yield make
    for conn in made:
        conn.close()  # wakes its thread, whatever that waits for
        if conn._write_thread.ident:
            conn._write_thread.join(5)
            assert not conn._write_thread.is_alive()


def receive(conn, rid, chunked=False, host="192.0.2.1", tp=1, stages=STAGES):
    meta = ConnectorMetadata._build_req_meta(
        req_id=rid,
        local_block_ids=[0],
        kv_transfer_params={
            "remote_block_ids": [1],
            "remote_host": host,
            "remote_handshake_port": 6301,
            "tp_size": tp,
            "remote_pp_size": stages,
            "transfer_id": 9,
            "chunked_transfer": chunked,
        },
    )
    conn.start_load_kv(
        SimpleNamespace(request_id_to_transfer_id={rid: 9}, reqs_to_recv={rid: meta})
    )


def write_done(conn, entry, *, success=True, nonce=None):
    """What the notification listener does with one MSG_WRITE_DONE."""
    rid, stage, sent_nonce = entry
    nonce = sent_nonce if nonce is None else nonce
    conn._end_stage_turn(rid, nonce, stage)
    conn._record_write_done(rid, stage, 0, nonce, success=success, landed_slots=[])


def ack(conn, entry):
    """What it does with one MSG_WRITE_ACK."""
    rid, stage, nonce = entry
    conn._record_write_ack(
        {
            "request_id": rid,
            "pp_rank": stage,
            "write_nonce": nonce,
            "write_window_s": 210.0,
        }
    )


def settled(sent, n):
    """`sent` holds n entries and stays there."""
    deadline = time.monotonic() + 5
    while len(sent) < n:
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)
    time.sleep(0.02)
    assert len(sent) == n


def test_off_sends_every_stage_at_once_with_the_old_entries(consumer):
    conn, sent = consumer(0, dp_rank=3)
    receive(conn, "r0")
    assert conn._stage_turns is None
    assert all(len(entry) == 2 for entry in conn._write_queue)
    conn._write_thread.start()
    settled(sent, STAGES)
    assert [stage for _, stage, _ in sent] == list(range(STAGES))


@pytest.mark.parametrize("limit", [1, 3])
def test_no_more_than_the_limit_have_their_turn(consumer, limit):
    """A stage that fails passes its turn on, and fails only its receive."""
    conn, sent = consumer(limit)
    receive(conn, "r0")
    receive(conn, "r1")
    conn._write_thread.start()
    for done in range(2 * STAGES):
        # `done` turns ended: that many plus the limit went out, no more.
        settled(sent, min(done + limit, 2 * STAGES))
        write_done(conn, sent[done], success=done != 2)
    # Both receives, in order, every stage once.
    assert [rid for rid, _, _ in sent] == ["r0"] * STAGES + ["r1"] * STAGES
    assert sorted(s for _, s, _ in sent[:STAGES]) == list(range(STAGES))
    out = conn.get_finished()
    assert out.failed_recving == {"r0"} and out.finished_recving == {"r1"}


def test_a_chunked_receive_takes_no_turn(consumer):
    """Its stages report only when its prefill ends: a turn would make every other
    receive of this rank wait for that. Nor does it wait for one."""
    conn, sent = consumer(1)
    receive(conn, "r0", stages=1)  # has the only turn
    receive(conn, "r1", chunked=True)
    receive(conn, "r2")
    conn._write_thread.start()
    settled(sent, 1 + STAGES)
    assert [entry[:2] for entry in sent[1:]] == [("r1", s) for s in range(STAGES)]


def test_the_stages_of_a_chunked_receive_may_take_short_turns(consumer, monkeypatch):
    """Each lets the next one go after the turn's length, and holds nothing back. First
    stage first, on every decode rank: the pipeline has their pages ready in that order.
    The full turn of another receive goes on beside them."""
    monkeypatch.setenv("ATOM_PD_RECV_CHUNKED_TURN_MS", "500")
    conn, sent = consumer(2, dp_rank=11)
    receive(conn, "r0", stages=1)
    receive(conn, "r1", chunked=True)
    receive(conn, "r2")
    conn._write_thread.start()
    settled(sent, 2)
    ack(conn, sent[0])
    for i in range(STAGES):
        conn.later(0.25)
        settled(sent, 2 + i)
        conn.later(0.25)
        settled(sent, 3 + i)
    assert [e[:2] for e in sent[1:-1]] == [("r1", s) for s in range(STAGES)]
    assert sent[-1][:2] == ("r2", 3)


def test_a_chunked_turn_ends_after_a_second_or_with_a_report(
    consumer, monkeypatch, caplog
):
    """A prefill that is over sends all it has and reports at once: nobody waits."""
    monkeypatch.setenv("ATOM_PD_RECV_CHUNKED_TURN_MS", "5000")
    with caplog.at_level(logging.INFO, logger="atom"):
        conn, sent = consumer(1)
    assert "counts for 1000 ms" in caplog.text
    receive(conn, "r0", chunked=True)
    conn._write_thread.start()
    settled(sent, 1)
    conn.later(1)
    for i in range(1, STAGES):
        settled(sent, i + 1)
        write_done(conn, sent[i])


@pytest.mark.parametrize(
    "tp, remote_tp, want",
    [
        (8, 1, [0, 1, 2, 3, 4, 5, 6, 7]),  # all from the one rank of each stage
        (8, 2, [0, 0, 1, 1, 2, 2, 3, 3]),  # from two ranks of it in turn
        (1, 4, [0, 1, 2, 3, 4, 5, 6, 7]),  # DP ranks, all from its first one
    ],
)
def test_ranks_that_read_one_prefill_gpu_are_spread_over_the_stages(
    consumer, tp, remote_tp, want
):
    first = []
    for rank in range(8):
        conn, _ = consumer(8, dp_rank=rank // tp)
        conn.tp_rank, conn.tp_size = rank % tp, tp
        receive(conn, "r0", tp=remote_tp)
        ports = [int(addr.rsplit(":", 1)[1]) for addr, *_ in conn._write_queue]
        stages = [(port - 6301) // remote_tp for port in ports]
        first.append(stages[0])
        assert stages == [(stages[0] + i) % STAGES for i in range(STAGES)]
    assert first == want


def test_a_receive_with_a_staging_row_takes_no_turn(consumer):
    """The runner thread waits for a row when all are taken, so it would wait for the
    turns of the receives that hold them."""
    conn, sent = consumer(1)
    conn._has_slot_regions = True
    conn._staging_slots, conn._staging_pool_size = type(conn._staging_slots)(2), 2
    receive(conn, "r0")
    receive(conn, "r1")
    conn._write_thread.start()
    settled(sent, 2 * STAGES)  # none has answered


def test_a_repeated_or_foreign_write_done_ends_no_other_turn(consumer):
    conn, sent = consumer(1)
    receive(conn, "r0")
    conn._write_thread.start()
    settled(sent, 1)
    write_done(conn, sent[0], nonce=sent[0][2] ^ 1)  # another attempt's
    settled(sent, 1)
    for _ in range(3):  # the producer sends each one three times
        write_done(conn, sent[0])
    settled(sent, 2)


@pytest.mark.parametrize("landing", [False, True])
def test_a_receive_whose_prefill_died_costs_one_turn_and_fails(consumer, landing):
    """Its first stage acknowledged and went silent. The others were never asked, so
    they wait behind it and write nothing, and it fails once the write window is over.
    """
    conn, sent = consumer(1, landing=landing)
    receive(conn, "r0")
    receive(conn, "r1", host="192.0.2.9")
    conn._write_thread.start()
    settled(sent, 1)
    ack(conn, sent[0])
    conn.later(29.5)
    settled(sent, 1)
    assert conn.get_finished().failed_recving == set()
    conn.later(0.5)
    for i in range(1, 1 + STAGES):
        settled(sent, i + 1)
        write_done(conn, sent[i])
    assert [rid for rid, _, _ in sent[1:]] == ["r1"] * STAGES
    conn.later(180)
    out = conn.get_finished()
    assert out.finished_recving == {"r1"} and out.failed_recving == set()
    conn.later(0.5)
    # Dropped under the lock that decides: a late report gets no stage asked.
    turns = conn._stage_turns
    drop, lock = turns.drop, conn._landing._lock if landing else conn._completion_lock
    turns.drop = lambda *args: lock.locked() and drop(*args)
    assert conn.get_finished().failed_recving == {"r0"}
    assert not (turns.queue or turns._open or turns._overdue)
    write_done(conn, sent[0])
    settled(sent, 1 + STAGES)
    assert not (landing and conn._landing._requests)


@pytest.mark.parametrize("landing", [False, True])
def test_a_stage_that_was_asked_and_never_acknowledged_keeps_the_pages(
    consumer, landing
):
    """It may still get the request and write, however long ago its turn ended."""
    conn, sent = consumer(2, landing=landing)
    receive(conn, "r0")
    conn._write_thread.start()
    settled(sent, 2)
    ack(conn, sent[0])
    conn.later(1000)
    assert conn.get_finished().failed_recving == set()
    settled(sent, 2)
    ack(conn, sent[1])
    conn.later(211)
    assert conn.get_finished().failed_recving == {"r0"}


def test_a_late_acknowledgment_puts_the_rest_of_its_receive_back_in_front(consumer):
    conn, sent = consumer(1)
    receive(conn, "r0")
    receive(conn, "r1")
    conn._write_thread.start()
    settled(sent, 1)
    conn.later(0.5)
    settled(sent, 1)
    conn.later(0.5)  # a live stage acknowledges within 1 s
    settled(sent, 2)
    ack(conn, sent[0])
    settled(sent, 2)  # r1 has the turn
    for i in range(1, 2 * STAGES):
        settled(sent, i + 1)
        write_done(conn, sent[i])
    assert [rid for rid, _, _ in sent] == ["r0", "r1"] + ["r0"] * 7 + ["r1"] * 7
    write_done(conn, sent[0])
    assert conn.get_finished().finished_recving == {"r0", "r1"}


@pytest.mark.parametrize("answer", [ack, write_done])
def test_a_late_answer_lets_its_receive_go_on(consumer, answer):
    """With nothing else to ask, it wakes the thread."""
    conn, sent = consumer(1)
    receive(conn, "r0")
    conn._write_thread.start()
    settled(sent, 1)
    if answer is write_done:  # a write that outlasts its turn
        ack(conn, sent[0])
    conn.later(30)
    settled(sent, 1)
    answer(conn, sent[0])
    for i in range(1, STAGES):
        settled(sent, i + 1)
        write_done(conn, sent[i])
    write_done(conn, sent[0])
    assert conn.get_finished().finished_recving == {"r0"}
