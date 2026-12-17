# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A P/D producer's source when no decode asks for its push.

MoRI-IO holds a finished prefill's source, its blocks and, with per-request
state (the DSpark draft window's ring, `draft_window_state`), its state slot,
until a consumer releases it. A decode that dropped the request before asking
for the push never did, so each such request held its source for the life of
the producer, and with every state slot held the producer admits nothing.

- The decode: a receive its scheduler ends before allocating it (aborted, or
  refused as unschedulable, while it waits) reaches the worker with the next
  metadata, and the worker tells the producer to release it as it does for a
  receive that failed before asking: under PP, a RELEASE to stage 0.
- The producer, for a decode that cannot tell it (restarted, never reached):
  every rank refuses an ask later than ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S
  after its prefill, and the source goes back a drain later, through the
  scheduler's ordinary send completion, blocks and state slot.
- A push asked for in time is served and released as before.

CPU only: the write path of `test_moriio_connector.py` on the aiter stand-ins,
and the real schedulers.
"""

from __future__ import annotations

import logging
import threading
import types
from contextlib import contextmanager
from functools import partial
from unittest import mock

import msgpack
import pytest
import torch
from aiter_stub import atom_under_stubs
from conftest import MockConfig

from atom.kv_transfer.disaggregation.types import ConnectorMetadata, KVConnectorOutput
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

TIMEOUT_S = 30.0
DRAIN_S = 5.0
P_HOST = "10.0.0.1"
P_PORT = 7301


@pytest.fixture(scope="module")
def moriio():
    """MoRI-IO's connector module, on the stand-ins: its import chain reaches
    aiter and triton."""
    with atom_under_stubs() as load:
        return load("atom.kv_transfer.disaggregation.moriio.moriio_connector")


@pytest.fixture
def write_path(moriio):
    """`tests/test_moriio_connector.py`'s write-path connector, on the stand-ins."""
    import test_moriio_connector as moriio_tests

    host = types.SimpleNamespace(connector=moriio.MoRIIOConnector, torch=torch)
    return types.SimpleNamespace(
        make=partial(moriio_tests.WritePathTest.make, host),
        push_request=partial(moriio_tests.WritePathTest.push_request, host),
        FakeStatus=moriio_tests.FakeStatus,
    )


class Clock:
    """Stands in for the connector module's `time`."""

    def __init__(self, now: float = 1000.0):
        self.now = now

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now


class ReadyEvent:
    """Stands in for torch.cuda.Event: the prefill's forward has finished."""

    def __init__(self, *args, **kwargs):
        pass

    def record(self, stream=None):
        pass

    def query(self):
        return True


@contextmanager
def at(moriio, clock):
    """The connector's clock and CUDA events, under the test's control."""
    with (
        mock.patch.object(moriio, "time", clock),
        mock.patch("torch.cuda.Event", ReadyEvent),
        mock.patch("torch.cuda.current_stream", lambda *a: None),
    ):
        yield


def producer(moriio, write_path, *, stage=None, timeout_s=TIMEOUT_S):
    """A write-mode producer rank keeping its unasked sends; every push it
    posts lands. ``stage``: a TP1 rank of a two-stage PP prefill."""
    conn = write_path.make(producer=True)
    if stage is not None:
        conn.tp_size, conn.tp_rank = 1, 0
        conn.pp_size, conn.pp_rank = 2, stage
    # Ready only once `record_kv_cache_ready` says so.
    conn._kv_ready_events = {}
    conn._unasked_sends = moriio._UnaskedSends(timeout_s, DRAIN_S)
    conn._write_target_ready = lambda request: True
    conn.pushed = []

    def write_blocks(request, engine_id):
        conn.pushed.append(int(request["transfer_id"]))
        return [write_path.FakeStatus("ok")]

    conn._write_blocks = write_blocks
    return conn


def reports(conn):
    """Every WRITE_DONE the producer sent, decoded."""
    return [
        msgpack.loads(f[1]) for f, _host, _port in conn.sent if f[0] == b"write_done"
    ]


def ask(conn, write_path, transfer_id=9, **extra):
    conn._write_requests.put(write_path.push_request(transfer_id=transfer_id, **extra))
    conn._service_write_requests()


def moriio_scheduler(moriio, role, *, pp_size=1):
    """The real scheduler half, from the config fields it reads."""
    config = types.SimpleNamespace(
        kv_transfer_config={
            "kv_role": role,
            "kv_connector": "moriio",
            "protocol": "fabric",
            "moriio_mode": "write",
            "handshake_port": P_PORT,
        },
        tensor_parallel_size=1,
        pipeline_parallel_size=pp_size,
        parallel_config=types.SimpleNamespace(
            data_parallel_size=1, data_parallel_rank=0
        ),
        kv_cache_block_size=4,
        decode_context_parallel_size=1,
        state_transfer_slots=0,
        speculative_config=None,
    )
    return moriio.MoRIIOConnectorScheduler(config)


def relayed(handoff: dict) -> dict:
    """The prefill's handoff as the router hands it to the decode."""
    params = dict(handoff)
    params["remote_dp_rank"] = params.pop("dp_rank")
    params["remote_dp_size"] = 1
    return params


def remote_params(transfer_id=9, *, pp_size=2, tp_size=1, **extra) -> dict:
    """A decode request's params, as `relayed` leaves them."""
    params = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_block_ids": [1, 2],
        "remote_slot_index": 0,
        "remote_engine_id": "None",
        "remote_host": P_HOST,
        "remote_port": 5555,
        "remote_handshake_port": P_PORT,
        "remote_pp_size": pp_size,
        "tp_size": tp_size,
        "remote_dp_rank": 0,
        "remote_dp_size": 1,
        "transfer_id": transfer_id,
        "first_token_id": 42,
        "draft_token_ids": [],
    }
    params.update(extra)
    return params


def output(seq_id, tokens):
    return ScheduledBatchOutput(
        req_ids=[seq_id],
        token_ids=[tuple(tokens)],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )


# ---------------------------------------------------------------------------
# The bookkeeping itself
# ---------------------------------------------------------------------------


class TestUnaskedSends:
    def test_an_ask_in_time_ends_the_wait(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        sends.ready(9, now=0.0)
        assert sends.ask(9, now=TIMEOUT_S)
        assert sends.expire(now=1e9) == []
        # A second consumer rank asking for the same transfer is not refused.
        assert sends.ask(9, now=1e9)

    def test_a_late_ask_is_refused_and_the_source_held_for_the_drain(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        sends.ready(9, now=0.0)
        assert not sends.ask(9, now=TIMEOUT_S + 1)
        assert sends.expire(now=TIMEOUT_S + DRAIN_S - 1) == []
        assert sends.expire(now=TIMEOUT_S + DRAIN_S) == [9]
        assert not sends.ask(9, now=TIMEOUT_S + DRAIN_S + 1)
        assert sends.expire(now=1e9) == []

    def test_waits_expire_oldest_first_and_no_later(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        for transfer_id, ready_at in ((1, 0.0), (2, 1.0), (3, 2.0)):
            sends.ready(transfer_id, now=ready_at)
        assert sends.expire(now=TIMEOUT_S + DRAIN_S + 1.5) == [1, 2]
        assert sends.expire(now=TIMEOUT_S + DRAIN_S + 2) == [3]

    def test_an_ask_before_the_ready_event_starts_no_wait(self, moriio):
        """A consumer asks once the head rank answered, which can be before
        this rank recorded its forward (`_source_ready`)."""
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        assert sends.ask(9, now=0.0)
        sends.ready(9, now=1.0)
        assert sends.expire(now=1e9) == []

    def test_a_release_before_any_ask_refuses_a_later_one(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        sends.ready(9, now=0.0)
        assert sends.release(9)
        assert not sends.ask(9, now=1.0)
        # A late ready event, or the timeout, does not release it twice.
        sends.ready(9, now=2.0)
        assert sends.expire(now=1e9) == []

    def test_a_release_after_the_ask_is_the_ordinary_one(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        sends.ready(9, now=0.0)
        assert sends.ask(9, now=1.0)
        assert not sends.release(9)

    def test_what_it_remembers_is_bounded(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S, kept=2)
        for transfer_id in (1, 2, 3):
            sends.ready(transfer_id, now=0.0)
            sends.release(transfer_id)
        assert len(sends._released) == 2
        assert not sends.ask(3, now=1.0)
        # Forgotten: the producer no longer has its ready event either
        # (`_forget_unasked`), so its push would wait and time out.
        assert sends.ask(1, now=1.0)


class TestConfiguration:
    def test_by_default_a_write_producer_waits_an_hour(self, moriio, monkeypatch):
        monkeypatch.delenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", raising=False)
        sends = moriio._UnaskedSends.for_producer("write", drain_s=660.0)
        assert moriio.MoRIIOConstants.ABORT_REQUEST_TIMEOUT == 3600
        assert (sends.timeout_s, sends.drain_s) == (3600.0, 660.0)

    def test_read_mode_keeps_none(self, moriio, monkeypatch):
        """A consumer's reads never ask, so a timeout would free a source a
        read may still be reading."""
        monkeypatch.delenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", raising=False)
        assert moriio._UnaskedSends.for_producer("read", drain_s=660.0) is None

    @pytest.mark.parametrize("value, timeout_s", [("0", None), ("12.5", 12.5)])
    def test_the_env_overrides_it_and_0_turns_it_off(
        self, moriio, monkeypatch, value, timeout_s
    ):
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", value)
        sends = moriio._UnaskedSends.for_producer("write", drain_s=1.0)
        assert (sends and sends.timeout_s) == timeout_s

    @pytest.mark.parametrize("value", ["-1", "soon", "inf"])
    def test_a_bad_value_is_refused(self, moriio, monkeypatch, value):
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", value)
        with pytest.raises(ValueError, match="ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S"):
            moriio._UnaskedSends.for_producer("write", drain_s=1.0)

    def test_a_connector_built_without_init_keeps_every_source(self, moriio):
        assert moriio.MoRIIOConnector._unasked_sends is None


# ---------------------------------------------------------------------------
# The producer: asks in time, late asks, and the release
# ---------------------------------------------------------------------------


class TestProducer:
    def test_a_push_asked_for_in_time_is_unchanged(self, moriio, write_path):
        """Served and released once, as without the timeout, and nothing is
        released again once the timeout has passed."""
        outcomes = []
        for keeps_unasked in (False, True):
            clock = Clock()
            conn = producer(moriio, write_path)
            if not keeps_unasked:
                conn._unasked_sends = None
            with at(moriio, clock):
                conn.record_kv_cache_ready([9])
                clock.now += TIMEOUT_S - 1
                ask(conn, write_path)
                conn._service_write_requests()
                assert conn.done_sending == {9}
                conn.done_sending.clear()
                clock.now += 1e6
                conn._service_write_requests()
            assert conn.done_sending == set()
            outcomes.append((conn.pushed, reports(conn), conn.sent))
        assert outcomes[0] == outcomes[1]
        assert outcomes[1][0] == [9] and outcomes[1][1] == [
            {"decode_req_id": "d1", "ok": True}
        ]

    def test_a_late_ask_is_refused_and_the_source_released_after_the_drain(
        self, moriio, write_path
    ):
        clock = Clock()
        conn = producer(moriio, write_path)
        with at(moriio, clock):
            conn.record_kv_cache_ready([9])
            clock.now += TIMEOUT_S + 1
            ask(conn, write_path)
            # Refused before anything is posted; the consumer is told.
            assert conn.pushed == [] and conn._pending_writes == []
            assert reports(conn) == [{"decode_req_id": "d1", "ok": False}]
            assert (9, 0, 1) not in conn._write_ids
            # Held until the drain.
            assert conn.done_sending == set()
            clock.now += DRAIN_S
            conn._service_write_requests()
            assert conn.done_sending == {9}
            assert 9 not in conn._kv_ready_events
            assert not conn._source_ready(9)
            conn.done_sending.clear()
            # Asked again: refused again, and released only once.
            ask(conn, write_path)
            clock.now += 1e6
            conn._service_write_requests()
        assert conn.pushed == []
        assert [r["ok"] for r in reports(conn)] == [False, False]
        assert conn.done_sending == set()

    def test_an_unasked_source_is_released_and_its_late_ask_refused(
        self, moriio, write_path, caplog
    ):
        """The decode never asks (it went away): the scheduler gets it back."""
        clock = Clock()
        conn = producer(moriio, write_path)
        with at(moriio, clock), caplog.at_level(logging.WARNING, logger="atom"):
            conn.record_kv_cache_ready([9, 10])
            clock.now += TIMEOUT_S + DRAIN_S
            out = conn.get_finished()
            ask(conn, write_path)
        assert out.finished_sending == {9, 10}
        assert conn.pushed == []
        assert reports(conn) == [{"decode_req_id": "d1", "ok": False}]
        assert "ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S" in caplog.text

    def test_every_stage_refuses_a_late_ask_and_only_stage_0_releases(
        self, moriio, write_path
    ):
        clock = Clock()
        stages = [producer(moriio, write_path, stage=s) for s in (0, 1)]
        with at(moriio, clock):
            for conn in stages:
                conn.record_kv_cache_ready([9])
            clock.now += TIMEOUT_S + 1
            for conn in stages:
                ask(conn, write_path, decode_tp_size=1, decode_tp_rank=0)
            assert [reports(conn) for conn in stages] == [
                [{"decode_req_id": "d1", "ok": False, "pp_rank": s}] for s in (0, 1)
            ]
            clock.now += DRAIN_S
            for conn in stages:
                conn._service_write_requests()
        assert [conn.pushed for conn in stages] == [[], []]
        # Stage 0's scheduler owns the block table and the slots every stage
        # reads; a later stage only forgets the source.
        assert [conn.done_sending for conn in stages] == [{9}, set()]
        assert all(9 not in conn._kv_ready_events for conn in stages)

    def test_stage_0_releases_only_once_a_later_stage_push_has_drained(
        self, moriio, write_path
    ):
        """A later stage records its forward after stage 0's, so its own
        timeout ends later: an ask it takes then may still be pushing when
        stage 0's ends. Stage 0 waits the drain on top."""
        clock = Clock()
        stage0, stage1 = (producer(moriio, write_path, stage=s) for s in (0, 1))
        stage1.statuses = [write_path.FakeStatus("progress")]
        stage1._write_blocks = lambda request, engine_id: stage1.statuses
        with at(moriio, clock):
            stage0.record_kv_cache_ready([9])
            clock.now += 2.0
            stage1.record_kv_cache_ready([9])
            clock.now += TIMEOUT_S - 1
            for conn in (stage0, stage1):
                ask(conn, write_path, decode_tp_size=1, decode_tp_rank=0)
            assert reports(stage0) == [
                {"decode_req_id": "d1", "ok": False, "pp_rank": 0}
            ]
            assert (9, 0, 0) in stage1._sending_writes  # still pushing
            clock.now += DRAIN_S - 2
            stage0._service_write_requests()
            assert stage0.done_sending == set()
            stage1.statuses[0].state = "ok"
            stage1._service_write_requests()
            assert reports(stage1) == [
                {"decode_req_id": "d1", "ok": True, "pp_rank": 1}
            ]
            clock.now += 2.0
            stage0._service_write_requests()
        assert stage0.done_sending == {9}
        assert stage1.done_sending == set()

    def test_a_consumers_release_before_asking_ends_the_wait(self, moriio, write_path):
        """Stage 0 hands the source back on the RELEASE, once; a late ask is
        refused, and the timeout releases nothing more."""
        clock = Clock()
        conn = producer(moriio, write_path, stage=0)
        with at(moriio, clock):
            conn.record_kv_cache_ready([9])
            conn._record_release(9, 1, 0)
            assert conn.done_sending == {9}
            assert not conn._source_ready(9)
            conn.done_sending.clear()
            ask(conn, write_path, decode_tp_size=1, decode_tp_rank=0)
            clock.now += 1e6
            conn._service_write_requests()
            conn._record_release(9, 1, 0)
        assert conn.pushed == []
        assert [r["ok"] for r in reports(conn)] == [False]
        assert conn.done_sending == set()

    def test_the_listener_forgets_a_released_transfer(self, moriio, write_path):
        """POP_DONE_RECV (a consumer at equal TP without PP) and RELEASE, as the
        handshake listener receives them."""

        class Stop(Exception):
            pass

        clock = Clock()
        conn = producer(moriio, write_path)
        frames = [
            [b"peer", moriio.MoRIIOConstants.POP_DONE_RECV, b"9"],
            [
                b"peer",
                moriio.MoRIIOConstants.RELEASE,
                msgpack.dumps({"transfer_id": 10, "consumers": 1, "decode_tp_rank": 0}),
            ],
        ]

        class Socket:
            def recv_multipart(self):
                if not frames:
                    raise Stop
                return frames.pop(0)

            def send_multipart(self, parts):
                raise AssertionError("no reply is due")

        @contextmanager
        def socket(_type, _path):
            yield Socket()

        metadata = moriio.MoRIIOAgentMetadata(engine_id="p", agent_metadata=b"a")
        with at(moriio, clock), mock.patch.object(moriio, "_zmq_ctx", socket):
            conn.record_kv_cache_ready([9, 10])
            with pytest.raises(Stop):
                conn._handshake_listener(metadata, threading.Event(), 0, 1, 0, {})
            assert conn.done_sending == {9, 10}
            conn.done_sending.clear()
            ask(conn, write_path, transfer_id=9)
            ask(conn, write_path, transfer_id=10)
            clock.now += 1e6
            conn._service_write_requests()
        assert conn.pushed == []
        assert [r["ok"] for r in reports(conn)] == [False, False]
        assert conn.done_sending == set()


# ---------------------------------------------------------------------------
# The decode: a receive ended before allocation reaches the producer
# ---------------------------------------------------------------------------


class TestDecodeScheduler:
    @pytest.fixture
    def decode(self, moriio, monkeypatch):
        monkeypatch.setenv("ATOM_HOST_IP", "10.0.0.2")
        return moriio_scheduler(moriio, "kv_consumer")

    @staticmethod
    def seq(**params):
        return types.SimpleNamespace(
            id=7,
            block_table=[],
            output_tokens=[],
            spec_token_ids=None,
            kv_transfer_params=params,
        )

    def test_a_receive_ended_before_allocation_rides_the_next_metadata(
        self, moriio, decode
    ):
        seq = self.seq(**remote_params())
        decode.request_finished(seq)
        meta = decode.build_connector_meta()
        assert type(meta) is moriio.MoRIIOConnectorMetadata and meta.has_work()
        [(req_id, release)] = meta.reqs_to_release.items()
        assert req_id == 7 and not meta.reqs_to_recv
        assert (release.transfer_id, release.remote_host) == (9, P_HOST)
        assert (release.remote_handshake_port, release.remote_pp_size) == (P_PORT, 2)
        assert (release.tp_size, release.remote_dp_rank) == (1, 0)
        # Once: the request no longer waits for a remote prefill.
        assert seq.kv_transfer_params["do_remote_prefill"] is False
        decode.request_finished(seq)
        after = decode.build_connector_meta()
        assert type(after) is ConnectorMetadata and not after.has_work()

    def test_a_receive_allocated_or_never_remote_releases_nothing(self, decode):
        allocated = self.seq(**remote_params())
        allocated.block_table, allocated.state_slot = [3, 4], 1
        allocated.num_cached_tokens = 0
        allocated.has_per_req_cache = False
        decode.update_state_after_alloc(allocated)
        decode.request_finished(allocated)
        local = self.seq()
        local.id = 8
        decode.request_finished(local)
        meta = decode.build_connector_meta()
        # The worker asks for the allocated one's push, and releases through
        # that; a local request has no producer.
        assert type(meta) is ConnectorMetadata
        assert set(meta.reqs_to_recv) == {7}

    def test_params_that_name_no_producer_are_logged_not_raised(self, decode, caplog):
        seq = self.seq(**remote_params(remote_dp_size="many"))
        with caplog.at_level(logging.WARNING, logger="atom"):
            decode.request_finished(seq)
        assert not decode.build_connector_meta().has_work()
        assert "name no producer" in caplog.text

    def test_a_producer_sends_no_release_of_its_own(self, moriio, monkeypatch):
        monkeypatch.setenv("ATOM_HOST_IP", P_HOST)
        prefill = moriio_scheduler(moriio, "kv_producer")
        seq = self.seq(**remote_params())
        seq.leave_reason = "max_tokens"
        prefill.request_finished(seq)
        assert not prefill.build_connector_meta().has_work()


def decode_rank(write_path, *, tp=(1, 0)):
    conn = write_path.make(producer=False)
    conn.tp_size, conn.tp_rank = tp
    return conn


def release_meta(transfer_id=9, **params):
    return ConnectorMetadata._build_req_meta(
        7, [], remote_params(transfer_id, **params)
    )


class TestDecodeWorker:
    def test_it_releases_stage_0_of_a_pp_prefill_without_failing_anything(
        self, moriio, write_path
    ):
        conn = decode_rank(write_path)
        meta = moriio.MoRIIOConnectorMetadata()
        meta.reqs_to_release = {7: release_meta()}
        conn.start_load_kv(meta)
        [(frames, host, port)] = conn.sent
        assert frames[0] == moriio.MoRIIOConstants.RELEASE
        assert msgpack.loads(frames[1]) == {
            "transfer_id": 9,
            "consumers": 1,
            "decode_tp_rank": 0,
        }
        stage0 = moriio.side_channel_port_offset(0, 0, 1, 0, 2, 1)
        assert (host, port) == (P_HOST, P_PORT + stage0)
        # Nothing was asked for, and the scheduler has finished the request.
        assert conn._failed_before_read == set() and not conn._awaiting_write
        assert not conn._gated_writes

    def test_it_notifies_an_equal_tp_prefill(self, moriio, write_path):
        conn = decode_rank(write_path, tp=(8, 1))
        meta = moriio.MoRIIOConnectorMetadata()
        meta.reqs_to_release = {7: release_meta(pp_size=1, tp_size=8)}
        conn.start_load_kv(meta)
        assert conn.sent == []
        rank1 = moriio.side_channel_port_offset(0, 1, 8, 0, 1, 1)
        assert conn.notified == [(9, P_HOST, P_PORT + rank1)]

    def test_each_rank_of_a_wider_decode_releases_its_share(self, moriio, write_path):
        conn = decode_rank(write_path, tp=(8, 1))
        meta = moriio.MoRIIOConnectorMetadata()
        meta.reqs_to_release = {7: release_meta(pp_size=1, tp_size=1)}
        conn.start_load_kv(meta)
        [(frames, _host, port)] = conn.sent
        assert msgpack.loads(frames[1]) == {
            "transfer_id": 9,
            "consumers": 8,
            "decode_tp_rank": 1,
        }
        # The prefill's one rank holds this rank's heads.
        assert port == P_PORT + moriio.side_channel_port_offset(0, 0, 1, 0, 1, 1)

    def test_a_bad_entry_does_not_take_down_the_rank(self, moriio, write_path, caplog):
        conn = decode_rank(write_path)
        meta = moriio.MoRIIOConnectorMetadata()
        meta.reqs_to_release = {7: release_meta(tp_size="wide"), 8: release_meta(10)}
        with caplog.at_level(logging.ERROR, logger="atom"):
            conn.start_load_kv(meta)
        assert [msgpack.loads(f[1])["transfer_id"] for f, _, _ in conn.sent] == [10]
        assert "could not tell its producer" in caplog.text


# ---------------------------------------------------------------------------
# End to end: the real schedulers, a window-sized state pool on the prefill
# ---------------------------------------------------------------------------


@pytest.fixture
def prefill(moriio, monkeypatch):
    """A PP2 prefill's head: its scheduler, holding one state slot (as each
    request holds a draft window ring slot), and stage 0's connector."""
    monkeypatch.setenv("ATOM_HOST_IP", P_HOST)
    sched = Scheduler(
        MockConfig(pool_entries={"state": 1}, pool_entries_per_req={"state": 1})
    )
    sched.kv_connector = moriio_scheduler(moriio, "kv_producer", pp_size=2)
    return sched


def prefilled(sched, prompt=(1, 2, 3, 4)):
    """A request run through its prefill, finished and handed off: its source
    is held for the push (and so is the only state slot)."""
    seq = Sequence(
        list(prompt),
        4,
        sampling_params=SamplingParams(max_tokens=1),
        has_per_req_cache=True,
    )
    sched.add(seq)
    sched.schedule()
    sched.postprocess(list(sched.running), output(seq.id, [10]))
    assert seq.id in sched.deferred_free_blocks
    assert seq.block_table and seq.state_slot >= 0
    return seq


def admits_another(sched) -> bool:
    nxt = Sequence([5, 6, 7, 8], 4, has_per_req_cache=True)
    return sched.block_manager.can_allocate(nxt, record=False) >= 0


class TestEndToEnd:
    @pytest.mark.parametrize("how", ["aborted", "unschedulable"])
    def test_a_decode_ends_the_receive_and_the_prefill_gets_it_back(
        self, moriio, write_path, prefill, monkeypatch, how
    ):
        clock = Clock()
        seq = prefilled(prefill)
        assert not admits_another(prefill)
        stage0 = producer(moriio, write_path, stage=0)
        with at(moriio, clock):
            stage0.record_kv_cache_ready([seq.id])

        # The decode: the request waits for blocks there, then ends.
        monkeypatch.setenv("ATOM_HOST_IP", "10.0.0.2")
        decode = Scheduler(MockConfig(num_kvcache_blocks=100))
        decode.kv_connector = moriio_scheduler(moriio, "kv_consumer")
        prompt = list(range(80 if how == "unschedulable" else 8))
        d_seq = Sequence(
            prompt, 4, kv_transfer_params=relayed(seq.kv_transfer_params_output)
        )
        decode.add(d_seq)
        if how == "aborted":
            assert decode.abort_request(d_seq.id)
        batch, _ = decode.schedule()
        assert decode.take_rejected() == [d_seq]
        meta = batch.connector_meta_output
        assert meta.has_work() and set(meta.reqs_to_release) == {d_seq.id}

        # Its worker tells stage 0, as the listener would hear it.
        d_rank = decode_rank(write_path)
        d_rank.start_load_kv(meta)
        [(frames, _host, _port)] = d_rank.sent
        release = msgpack.loads(frames[1])
        with at(moriio, clock):
            stage0._record_release(
                int(release["transfer_id"]),
                int(release["consumers"]),
                int(release["decode_tp_rank"]),
            )
            out = stage0.get_finished()
        assert out.finished_sending == {seq.id}

        prefill._update_from_kv_xfer_finished(out)
        assert not seq.block_table and seq.id not in prefill.deferred_free_blocks
        assert admits_another(prefill)

    def test_a_prefill_no_decode_asks_for_gets_its_blocks_and_slot_back(
        self, moriio, write_path, prefill
    ):
        clock = Clock()
        seq = prefilled(prefill)
        stage0 = producer(moriio, write_path, stage=0)
        with at(moriio, clock):
            stage0.record_kv_cache_ready([seq.id])
            clock.now += TIMEOUT_S + DRAIN_S - 1
            prefill._update_from_kv_xfer_finished(stage0.get_finished())
            assert seq.id in prefill.deferred_free_blocks
            assert not admits_another(prefill)
            clock.now += 1
            out = stage0.get_finished()
        assert out.finished_sending == {seq.id}
        prefill._update_from_kv_xfer_finished(out)
        assert not seq.block_table and not prefill.deferred_free_blocks
        assert admits_another(prefill)

    def test_a_late_completion_after_the_release_frees_nothing_else(
        self, moriio, write_path, prefill
    ):
        """The send is retired once: a second report of it finds nothing, so
        the request admitted into the freed slot keeps it."""
        seq = prefilled(prefill)
        prefill._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_sending={seq.id})
        )
        nxt = prefilled(prefill, prompt=(5, 6, 7, 8))
        prefill._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_sending={seq.id})
        )
        assert nxt.block_table and nxt.id in prefill.deferred_free_blocks
