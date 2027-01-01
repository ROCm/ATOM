# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PD_RECV_STAGE_LIMIT: a decode rank lets only so many prefill stages write
into its NIC at once. The write requests of its receives wait for a turn, which
a stage's write-done ends."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from aiter_stub import stubbed_aiter

from atom.kv_transfer.disaggregation.types import ConnectorMetadata
from atom.utils import mooncake_hca

STAGES = 8


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


@pytest.fixture
def consumer(monkeypatch):
    """A decode rank's real connector (TP1, DP16) without RDMA, sockets or its
    threads; `sent` lists the stages whose write request went out."""
    made = []

    def make(limit, dp_rank=0):
        from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

        monkeypatch.setenv("ATOM_PD_RECV_STAGE_LIMIT", str(limit))
        monkeypatch.setenv("ATOM_PD_WRITE_EVENT_FENCE", "0")
        monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
        monkeypatch.setenv("ATOM_HOST_IP", "192.0.2.2")
        monkeypatch.setattr(mc.torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(mc.torch.cuda, "synchronize", lambda *a: None)
        monkeypatch.setattr(mc, "gpu_pci_bdf", lambda i: "0000:65:00.0")
        monkeypatch.setattr(mooncake_hca, "rail_rdma_device", lambda bdf: "rdma2")
        monkeypatch.setattr(mooncake_hca, "ib_device_exists", lambda name: True)
        group = SimpleNamespace(rank_in_group=0, world_size=1)
        monkeypatch.setattr(mc, "get_tp_group", lambda: group)
        monkeypatch.setattr(
            mc,
            "get_dp_group",
            lambda: SimpleNamespace(rank_in_group=dp_rank, world_size=16),
        )
        engine = MagicMock()
        engine.initialize.return_value = 0
        engine.get_rpc_port.return_value = 16578
        monkeypatch.setattr(mc, "_MOONCAKE_AVAILABLE", True)
        monkeypatch.setattr(mc, "TransferEngine", lambda: engine, raising=False)
        monkeypatch.setattr(mc, "get_open_port", lambda: 41000)
        monkeypatch.setattr(mc.zmq, "Context", MagicMock())
        conn = mc.MooncakeConnector(
            SimpleNamespace(
                parallel_config=SimpleNamespace(pipeline_parallel_rank=0),
                pipeline_parallel_size=1,
                hf_config=SimpleNamespace(num_hidden_layers=2, model_type="llama"),
                kv_cache_block_size=16,
                decode_context_parallel_size=1,
                dcp_config=SimpleNamespace(interleave_size=1),
                kv_transfer_config={"kv_role": "kv_consumer", "protocol": "rdma"},
            )
        )
        conn._notification_port = 42000
        conn._write_thread = object()  # driven by the test
        conn._send_release = lambda req_id: None
        sent = []

        def send(addr, parts):
            body = mc.msgpack.loads(parts[1])
            stage = int(addr.rsplit(":", 1)[1]) - 6301
            sent.append((body["request_id"], stage, body["write_nonce"]))

        conn._send_on_socket = send
        made.append(conn)
        return mc, conn, sent

    yield make
    for conn in made:
        conn.close()  # no thread waits on for a turn


def receive(conn, *req_ids, chunked=False, host="192.0.2.1", dp_rank=0):
    metas = {
        rid: ConnectorMetadata._build_req_meta(
            req_id=rid,
            local_block_ids=[0],
            kv_transfer_params={
                "remote_block_ids": [1],
                "remote_host": host,
                "remote_dp_rank": dp_rank,
                "remote_handshake_port": 6301,
                "tp_size": 1,
                "remote_pp_size": STAGES,
                "transfer_id": 9,
                "chunked_transfer": chunked,
            },
        )
        for rid in req_ids
    }
    conn.start_load_kv(
        SimpleNamespace(
            request_id_to_transfer_id=dict.fromkeys(req_ids, 9), reqs_to_recv=metas
        )
    )


def write_done(conn, entry, *, success=True, nonce=None):
    """What the notification listener does with one MSG_WRITE_DONE."""
    rid, stage, sent_nonce = entry
    nonce = sent_nonce if nonce is None else nonce
    conn._end_stage_turn(rid, nonce, stage)
    conn._record_write_done(rid, stage, 0, nonce, success=success)


def ack(conn, entry, window_s=210.0):
    """What it does with one MSG_WRITE_ACK."""
    rid, stage, nonce = entry
    conn._record_write_ack(
        {
            "request_id": rid,
            "pp_rank": stage,
            "write_nonce": nonce,
            "write_window_s": window_s,
        }
    )


class Posting:
    """The write-request thread, run for one queued batch."""

    def __init__(self, conn):
        self.result = None
        self.thread = threading.Thread(target=self._run, args=(conn,), daemon=True)
        self.thread.start()

    def _run(self, conn):
        self.result = conn._post_queued_write_requests()

    def join(self):
        self.thread.join(5)
        assert not self.thread.is_alive()
        return self.result


def wait_for(cond):
    deadline = time.monotonic() + 5
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def settled(sent, n):
    """`sent` holds n entries and stays there."""
    wait_for(lambda: len(sent) >= n)
    time.sleep(0.02)
    assert len(sent) == n


def test_off_sends_every_stage_at_once_with_the_old_entries(consumer):
    _, conn, sent = consumer(0)
    receive(conn, "r0")
    assert conn._stage_turns is None
    assert all(len(entry) == 2 for entry in conn._write_queue)
    assert Posting(conn).join() is True
    assert [stage for _, stage, _ in sent] == list(range(STAGES))


@pytest.mark.parametrize("limit", [1, 3])
def test_no_more_than_the_limit_write_at_once(consumer, limit):
    _, conn, sent = consumer(limit)
    receive(conn, "r0", "r1")
    posting = Posting(conn)
    for done in range(2 * STAGES):
        # `done` turns ended: that many plus the limit went out, no more.
        settled(sent, min(done + limit, 2 * STAGES))
        write_done(conn, sent[done])
    assert posting.join() is True
    # Both receives, in order, every stage once.
    assert [rid for rid, _, _ in sent] == ["r0"] * STAGES + ["r1"] * STAGES
    assert sorted(s for _, s, _ in sent[:STAGES]) == list(range(STAGES))
    assert conn.get_finished().finished_recving == {"r0", "r1"}


def test_a_chunked_receive_takes_no_turn(consumer):
    """Its stages report only when its prefill ends: a turn would make every
    other receive of this rank wait for that."""
    _, conn, sent = consumer(1, dp_rank=3)
    receive(conn, "r0", chunked=True)
    receive(conn, "r1")
    posting = Posting(conn)
    # All of r0 without a write-done, then one stage of r1.
    settled(sent, STAGES + 1)
    assert [entry[:2] for entry in sent[:STAGES]] == [("r0", s) for s in range(STAGES)]
    assert sent[STAGES][:2] == ("r1", 3)
    conn.close()
    assert posting.join() is False


def test_the_stages_of_a_chunked_receive_may_take_short_turns(
    consumer, monkeypatch, caplog
):
    """None of them reports before its prefill ends: each lets the next one go after
    the turn's length. First stage first, on every decode rank: the pipeline has the
    pages of a stage ready in that order."""
    turn_s = 0.04
    monkeypatch.setenv("ATOM_PD_RECV_CHUNKED_TURN_MS", str(turn_s * 1000))
    _, conn, sent = consumer(2, dp_rank=3)
    began, begin = [], conn._stage_turns.begin
    conn._stage_turns.begin = lambda key, now, *args: (
        began.append(now),
        begin(key, now, *args),
    )
    receive(conn, "r0", chunked=True)
    receive(conn, "r1")
    posting = Posting(conn)
    settled(sent, STAGES + 2)  # then r1's first two stages, whose turns are full ones
    assert [entry[:2] for entry in sent[:STAGES]] == [("r0", s) for s in range(STAGES)]
    assert [entry[:2] for entry in sent[STAGES:]] == [("r1", 3), ("r1", 4)]
    for first, third in zip(began[:STAGES], began[2:]):
        assert third - first >= turn_s - 1e-6
    assert not [r for r in caplog.records if r.levelname == "ERROR"]  # none is dead
    conn.close()
    assert posting.join() is False


def test_a_chunked_stage_that_reports_ends_its_turn(consumer, monkeypatch):
    """A prefill that is over sends all it has and reports at once: nobody waits."""
    monkeypatch.setenv("ATOM_PD_RECV_CHUNKED_TURN_MS", "1e9")  # the 30 s bound holds
    mc, conn, sent = consumer(1)
    assert conn._stage_turns.chunked_turn_s == mc.STAGE_TURN_MAX_S
    receive(conn, "r0", chunked=True)
    posting = Posting(conn)
    for i in range(STAGES):
        settled(sent, i + 1)
        rid, stage, nonce = sent[i]
        conn._end_stage_turn(rid, nonce, stage)
    assert posting.join() is True


@pytest.mark.parametrize("limit, turn_ms", [(1, "0"), (2, "10")])
def test_a_chunked_receive_does_not_wait_for_a_silent_stage_before_it(
    consumer, monkeypatch, limit, turn_ms
):
    """The full turn of another receive stays open: nothing to one without turns, and
    with them only its own short ones count."""
    monkeypatch.setenv("ATOM_PD_RECV_CHUNKED_TURN_MS", turn_ms)
    _, conn, sent = consumer(limit)
    receive(conn, "r0")
    receive(conn, "r1", chunked=True)
    posting = Posting(conn)
    for i in range(STAGES - 1):
        wait_for(lambda i=i: len(sent) > i)
        write_done(conn, sent[i])
    assert posting.join() is True  # the last stage of r0 never reported
    assert [rid for rid, _, _ in sent[STAGES:]] == ["r1"] * STAGES


def test_decode_ranks_start_on_different_stages(consumer):
    _, conn, sent = consumer(8, dp_rank=11)
    receive(conn, "r0")
    assert Posting(conn).join() is True
    assert [stage for _, stage, _ in sent] == [3, 4, 5, 6, 7, 0, 1, 2]


def test_the_tp_ranks_of_one_start_on_different_stages_too(consumer):
    """A TP8 decode takes its KV from the one rank of each TP1 stage."""
    first = []
    for tp_rank in range(8):
        _, conn, sent = consumer(8)
        conn.tp_rank, conn.tp_size = tp_rank, 8
        receive(conn, "r0")
        assert Posting(conn).join() is True
        first.append(sent[0][1])
    assert first == list(range(8))


def test_a_repeated_or_foreign_write_done_ends_no_other_turn(consumer):
    _, conn, sent = consumer(1)
    receive(conn, "r0")
    posting = Posting(conn)
    settled(sent, 1)
    write_done(conn, sent[0], nonce=sent[0][2] ^ 1)  # another attempt's
    settled(sent, 1)
    write_done(conn, sent[0])
    settled(sent, 2)
    write_done(conn, sent[0])  # the producer sends each one three times
    write_done(conn, sent[0])
    settled(sent, 2)
    for i in range(1, STAGES):
        wait_for(lambda i=i: len(sent) > i)
        write_done(conn, sent[i])
    assert posting.join() is True


def test_a_failed_stage_passes_the_turn_on_and_fails_only_its_receive(consumer):
    _, conn, sent = consumer(1)
    receive(conn, "r0", "r1")
    posting = Posting(conn)
    for i in range(2 * STAGES):
        wait_for(lambda i=i: len(sent) > i)
        write_done(conn, sent[i], success=i != 2)
    assert posting.join() is True
    out = conn.get_finished()
    assert out.failed_recving == {"r0"} and out.finished_recving == {"r1"}


def test_a_dead_prefill_holds_the_others_for_one_turn(consumer, monkeypatch, caplog):
    """None of its stages ever reports: the first one's turn runs out, and no other
    request to it takes one. Those to another prefill go on in turns."""
    mc, conn, sent = consumer(1)
    monkeypatch.setattr(mc, "STAGE_TURN_MAX_S", 0.05)
    receive(conn, "dead0", "dead1")
    posting = Posting(conn)
    assert posting.join() is True
    assert len(sent) == 2 * STAGES
    assert len([m for m in caplog.messages if "has not answered" in m]) == 1
    assert conn._pending_recv_expected["dead0"] == STAGES  # still awaited
    monkeypatch.setattr(mc, "STAGE_TURN_MAX_S", 30.0)
    receive(conn, "dead2")
    receive(conn, "alive", host="192.0.2.9")
    receive(conn, "dead3")
    posting = Posting(conn)
    settled(sent, 3 * STAGES + 1)  # `alive` waits for the write-done of its first
    for i in range(STAGES - 1):
        wait_for(lambda i=i: len(sent) > 3 * STAGES + i)
        write_done(conn, sent[3 * STAGES + i])
    assert posting.join() is True  # `dead3` did not wait for the last of `alive`


def test_an_answer_speaks_for_its_own_prefill(consumer):
    mc, conn, _ = consumer(1)
    turns = conn._stage_turns
    turns.begin(("r0", 1, 0), 0.0, False, ("a",))
    turns.begin(("r1", 1, 0), 0.0, False, ("b",))
    turns.heard(("r0", 1, 0))
    assert turns.free_in(mc.STAGE_TURN_MAX_S, ("b",)) == 0.0
    assert turns._dead == {("b",)}


@pytest.mark.parametrize("answer", [ack, write_done])
def test_a_prefill_takes_turns_again_once_it_answers(consumer, monkeypatch, answer):
    """One answer does, whatever else it was asked while it was silent."""
    mc, conn, sent = consumer(1)
    monkeypatch.setattr(mc, "STAGE_TURN_MAX_S", 0.05)
    receive(conn, "r0")
    assert Posting(conn).join() is True
    time.sleep(0.06)  # all of them have run out
    answer(conn, sent[3])
    monkeypatch.setattr(mc, "STAGE_TURN_MAX_S", 30.0)
    receive(conn, "r1")
    Posting(conn)
    settled(sent, STAGES + 1)


def test_a_slow_prefill_is_not_dead(consumer, monkeypatch, caplog):
    """It acknowledges what it is asked: its turns run out one by one."""
    mc, conn, sent = consumer(1)
    monkeypatch.setattr(mc, "STAGE_TURN_MAX_S", 0.05)
    receive(conn, "r0")
    posting = Posting(conn)
    for i in range(STAGES):
        wait_for(lambda i=i: len(sent) > i)
        assert len(sent) == i + 1
        ack(conn, sent[i])
    assert posting.join() is True
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


def test_the_ranks_of_another_dp_replica_are_not_dead_with_one(consumer, monkeypatch):
    mc, conn, sent = consumer(1)
    monkeypatch.setattr(mc, "STAGE_TURN_MAX_S", 0.05)
    receive(conn, "r0")
    assert Posting(conn).join() is True
    monkeypatch.setattr(mc, "STAGE_TURN_MAX_S", 30.0)
    receive(conn, "r1", dp_rank=1)
    Posting(conn)
    settled(sent, STAGES + 1)


def test_an_expired_receive_gives_its_turn_back(consumer):
    """Its last stage acknowledged and went silent: it fails once that stage's write
    window is over, and the next receive has the turn."""
    _, conn, sent = consumer(1)
    receive(conn, "r0", "r1")
    posting = Posting(conn)
    for i in range(STAGES - 1):
        wait_for(lambda i=i: len(sent) > i)
        write_done(conn, sent[i])
    settled(sent, STAGES)
    ack(conn, sent[-1], window_s=0.01)
    time.sleep(0.02)
    assert conn.get_finished().failed_recving == {"r0"}
    settled(sent, STAGES + 1)
    assert sent[-1][0] == "r1"
    conn.close()
    assert posting.join() is False


def test_close_wakes_a_thread_waiting_for_a_turn(consumer):
    _, conn, sent = consumer(1)
    receive(conn, "r0")
    posting = Posting(conn)
    settled(sent, 1)
    conn.close()
    assert posting.join() is False
    assert len(sent) == 1
