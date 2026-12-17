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
- Either mode: each decode picks its own, so a prefill keeps the wait in
  either; a decode in read mode starts no read past the deadline the handoff
  names, and its done-notify ends the wait.
- The wait starts at the handoff, which the prefill's scheduler tells its
  workers with the next metadata, not at the forward: a request ended
  without a handoff takes none, and a hold between the forward and the
  handoff neither shortens the decode's read window nor releases the source
  before it is handed off.
- A decode rank that runs no further step after an abort still sends the
  release: the idle drain builds and dispatches it.
- A push asked for in time is served and released as before.

CPU only: the write path of `test_moriio_connector.py` on the aiter stand-ins,
and the real schedulers.
"""

from __future__ import annotations

import inspect
import logging
import queue
import threading
import types
from contextlib import contextmanager
from functools import partial
from unittest import mock

import msgpack
import pytest
import torch
from aiter_stub import atom_under_stubs, stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer.disaggregation.types import ConnectorMetadata, KVConnectorOutput
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.model_engine import engine_core, pp_engine_core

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


def hand_off(moriio, conn, *transfer_ids):
    """The scheduler's word that it handed these off, as its next metadata
    carries it to the worker: the wait starts now."""
    meta = moriio.MoRIIOConnectorMetadata()
    meta.handed_off_sends = set(transfer_ids)
    conn.start_load_kv(meta)


def ask(conn, write_path, transfer_id=9, **extra):
    conn._write_requests.put(write_path.push_request(transfer_id=transfer_id, **extra))
    conn._service_write_requests()


class _Stop(Exception):
    """Ends `listen`'s run of the handshake listener."""


def listen(moriio, conn, frames):
    """Run the producer's handshake listener over ``frames``, as it receives
    them from its peers."""
    pending = list(frames)

    class Socket:
        def recv_multipart(self):
            if not pending:
                raise _Stop
            return pending.pop(0)

        def send_multipart(self, parts):
            raise AssertionError("no reply is due")

    @contextmanager
    def socket(_type, _path):
        yield Socket()

    metadata = moriio.MoRIIOAgentMetadata(engine_id="p", agent_metadata=b"a")
    with mock.patch.object(moriio, "_zmq_ctx", socket), pytest.raises(_Stop):
        conn._handshake_listener(metadata, threading.Event(), 0, 1, 0, {})


def done_notify(moriio, transfer_id):
    """A consumer's done-notify: its reads finished, or it never took them."""
    return [b"peer", moriio.MoRIIOConstants.POP_DONE_RECV, str(transfer_id).encode()]


def moriio_scheduler(moriio, role, *, pp_size=1, slots=0):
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
        state_transfer_slots=slots,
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
        sends.handed_off(9, now=0.0)
        assert sends.ask(9, now=TIMEOUT_S)
        assert sends.expire(now=1e9) == []
        # A second consumer rank asking for the same transfer is not refused.
        assert sends.ask(9, now=1e9)

    def test_a_late_ask_is_refused_and_the_source_held_for_the_drain(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        sends.handed_off(9, now=0.0)
        assert not sends.ask(9, now=TIMEOUT_S + 1)
        assert sends.expire(now=TIMEOUT_S + DRAIN_S - 1) == []
        assert sends.expire(now=TIMEOUT_S + DRAIN_S) == [9]
        assert not sends.ask(9, now=TIMEOUT_S + DRAIN_S + 1)
        assert sends.expire(now=1e9) == []

    def test_waits_expire_oldest_first_and_no_later(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        for transfer_id, ready_at in ((1, 0.0), (2, 1.0), (3, 2.0)):
            sends.handed_off(transfer_id, now=ready_at)
        assert sends.expire(now=TIMEOUT_S + DRAIN_S + 1.5) == [1, 2]
        assert sends.expire(now=TIMEOUT_S + DRAIN_S + 2) == [3]

    def test_an_ask_before_the_word_of_the_handoff_starts_no_wait(self, moriio):
        """A consumer acts on the scheduler's answer, which can beat the
        metadata that tells the workers of it."""
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        assert sends.ask(9, now=0.0)
        sends.handed_off(9, now=1.0)
        assert sends.expire(now=1e9) == []

    def test_a_release_before_any_ask_refuses_a_later_one(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        sends.handed_off(9, now=0.0)
        assert sends.release(9)
        assert not sends.ask(9, now=1.0)
        # A late word of the handoff, or the timeout, does not release it twice.
        sends.handed_off(9, now=2.0)
        assert sends.expire(now=1e9) == []

    def test_a_release_before_the_word_of_the_handoff_starts_no_wait(self, moriio):
        """A read's done-notify can beat the metadata telling the workers of
        the handoff it was read from."""
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        assert sends.release(9)
        sends.handed_off(9, now=1.0)
        assert sends.expire(now=1e9) == []
        assert not sends.ask(9, now=2.0)

    def test_a_release_after_the_ask_is_the_ordinary_one(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S)
        sends.handed_off(9, now=0.0)
        assert sends.ask(9, now=1.0)
        assert not sends.release(9)

    def test_what_it_remembers_is_bounded(self, moriio):
        sends = moriio._UnaskedSends(TIMEOUT_S, DRAIN_S, kept=2)
        for transfer_id in (1, 2, 3):
            sends.handed_off(transfer_id, now=0.0)
            sends.release(transfer_id)
        assert len(sends._released) == 2
        assert not sends.ask(3, now=1.0)
        # Forgotten: the producer no longer has its ready event either
        # (`_forget_unasked`), so its push would wait and time out.
        assert sends.ask(1, now=1.0)


class TestConfiguration:
    def test_by_default_a_producer_waits_an_hour(self, moriio, monkeypatch):
        """In either of its own modes: each decode picks its own."""
        monkeypatch.delenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", raising=False)
        sends = moriio._UnaskedSends.for_producer(drain_s=660.0)
        assert moriio.MoRIIOConstants.ABORT_REQUEST_TIMEOUT == 3600
        assert (sends.timeout_s, sends.drain_s) == (3600.0, 660.0)

    @pytest.mark.parametrize("value, timeout_s", [("0", None), ("12.5", 12.5)])
    def test_the_env_overrides_it_and_0_turns_it_off(
        self, moriio, monkeypatch, value, timeout_s
    ):
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", value)
        sends = moriio._UnaskedSends.for_producer(drain_s=1.0)
        assert (sends and sends.timeout_s) == timeout_s

    @pytest.mark.parametrize("value", ["-1", "soon", "inf"])
    def test_a_bad_value_is_refused(self, moriio, monkeypatch, value):
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", value)
        with pytest.raises(ValueError, match="ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S"):
            moriio._UnaskedSends.for_producer(drain_s=1.0)

    def test_a_connector_built_without_init_keeps_every_source(self, moriio):
        assert moriio.MoRIIOConnector._unasked_sends is None

    def test_init_keeps_the_wait_on_every_producer(self, moriio):
        """Pinned at the source: `__init__` needs the GPU groups to run. The
        producer's own moriio_mode does not decide, its decodes' do."""
        source = inspect.getsource(moriio.MoRIIOConnector.__init__)
        call = source.index("_UnaskedSends.for_producer(")
        guard = source[source.rindex("if ", 0, call) : call]
        assert guard.split(":")[0].strip() == "if self.is_producer"
        assert "transfer_mode" not in source[call : source.index(")", call)]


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
                hand_off(moriio, conn, 9)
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
            hand_off(moriio, conn, 9)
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
            hand_off(moriio, conn, 9, 10)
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
                hand_off(moriio, conn, 9)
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
        """A later stage hears of the handoff after stage 0, so its own
        timeout ends later: an ask it takes then may still be pushing when
        stage 0's ends. Stage 0 waits the drain on top."""
        clock = Clock()
        stage0, stage1 = (producer(moriio, write_path, stage=s) for s in (0, 1))
        stage1.statuses = [write_path.FakeStatus("progress")]
        stage1._write_blocks = lambda request, engine_id: stage1.statuses
        with at(moriio, clock):
            stage0.record_kv_cache_ready([9])
            hand_off(moriio, stage0, 9)
            # The head's metadata reaches a later stage behind its batches.
            clock.now += 2.0
            stage1.record_kv_cache_ready([9])
            hand_off(moriio, stage1, 9)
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
            hand_off(moriio, conn, 9)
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

    @pytest.mark.parametrize("own_mode", ["write", "read"])
    def test_the_listener_forgets_a_released_transfer(
        self, moriio, write_path, own_mode
    ):
        """A done-notify (a consumer at equal TP without PP: a read that
        finished, or one never taken) and a RELEASE, as the handshake listener
        receives them, in either of the producer's own modes."""
        clock = Clock()
        conn = producer(moriio, write_path)
        conn.transfer_mode = own_mode
        release = {"transfer_id": 10, "consumers": 1, "decode_tp_rank": 0}
        frames = [
            done_notify(moriio, 9),
            [b"peer", moriio.MoRIIOConstants.RELEASE, msgpack.dumps(release)],
        ]
        with at(moriio, clock):
            conn.record_kv_cache_ready([9, 10])
            hand_off(moriio, conn, 9, 10)
            listen(moriio, conn, frames)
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
        meta = prefill.build_connector_meta()
        # Only the word of its handoff, for its own workers.
        assert not meta.reqs_to_release and meta.handed_off_sends == {7}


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


def scheduled(sched, prompt=(1, 2, 3, 4)):
    """A request whose prefill the scheduler has just scheduled."""
    seq = Sequence(
        list(prompt),
        4,
        sampling_params=SamplingParams(max_tokens=1),
        has_per_req_cache=True,
    )
    sched.add(seq)
    sched.schedule()
    return seq


def finish(sched, seq):
    """The step's output reaches the scheduler: the request finishes, and is
    handed off unless it was aborted."""
    sched.postprocess(list(sched.running), output(seq.id, [10]))


def prefilled(sched, rank=None, prompt=(1, 2, 3, 4)):
    """A request run through its prefill, finished and handed off: its source
    is held for the push (and so is the only state slot). ``rank``, a producer
    rank, records the forward and then hears of the handoff from the
    scheduler's next metadata."""
    seq = scheduled(sched, prompt)
    if rank is not None:
        rank.record_kv_cache_ready([seq.id])
    finish(sched, seq)
    assert seq.id in sched.deferred_free_blocks
    assert seq.block_table and seq.state_slot >= 0
    if rank is not None:
        rank.start_load_kv(sched.kv_connector.build_connector_meta())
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
        stage0 = producer(moriio, write_path, stage=0)
        with at(moriio, clock):
            seq = prefilled(prefill, stage0)
        assert not admits_another(prefill)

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
        stage0 = producer(moriio, write_path, stage=0)
        with at(moriio, clock):
            seq = prefilled(prefill, stage0)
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


# ---------------------------------------------------------------------------
# Either mode: each decode picks the mode its requests move in
# ---------------------------------------------------------------------------


def read_rank(write_path, *, tp=(1, 0)):
    """A decode rank in read mode whose reads are recorded, not posted."""
    conn = decode_rank(write_path, tp=tp)
    conn.transfer_mode = "read"
    conn.reads = []
    conn._read_blocks = lambda **read: conn.reads.append(read["request_id"])
    return conn


def read_meta(req_id="d1", **params):
    """A receive from a prefill without PP, at TP1 like the reading rank."""
    return ConnectorMetadata._build_req_meta(
        req_id, [5], remote_params(9, pp_size=1, tp_size=1, **params)
    )


def ended_prefill(**attrs):
    """A finished request as the prefill's scheduler connector sees it."""
    seq = TestDecodeScheduler.seq()
    seq.output_tokens = [42]
    seq.__dict__.update(attrs)
    return seq


class TestEitherMode:
    def test_a_prefill_at_the_default_read_mode_keeps_the_wait(
        self, moriio, write_path, monkeypatch
    ):
        """It still serves a write-mode decode's pushes, so it bounds them and
        releases a source no decode took. Built as `__init__` builds it."""
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", str(TIMEOUT_S))
        clock = Clock()
        conn = producer(moriio, write_path)
        conn.transfer_mode = "read"
        conn._unasked_sends = moriio._UnaskedSends.for_producer(drain_s=DRAIN_S)
        with at(moriio, clock):
            conn.record_kv_cache_ready([9])
            hand_off(moriio, conn, 9)
            clock.now += TIMEOUT_S + 1
            ask(conn, write_path)
            clock.now += DRAIN_S
            out = conn.get_finished()
        assert out.finished_sending == {9}
        assert conn.pushed == []
        assert reports(conn) == [{"decode_req_id": "d1", "ok": False}]

    def test_the_handoff_names_when_the_source_goes(self, moriio, monkeypatch):
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", str(TIMEOUT_S))
        monkeypatch.setenv("ATOM_HOST_IP", P_HOST)
        prefill = moriio_scheduler(moriio, "kv_producer")
        seq = ended_prefill(leave_reason="max_tokens")
        with mock.patch.object(moriio, "time", Clock(5000.0)):
            prefill.request_finished(seq)
        handoff = seq.kv_transfer_params_output
        assert handoff["source_deadline"] == 5000.0 + TIMEOUT_S
        meta = ConnectorMetadata._build_req_meta(7, [5], relayed(handoff))
        assert meta.source_deadline == handoff["source_deadline"]
        # The workers hear of it with the next metadata, idle or not.
        assert prefill.has_pending_work()
        assert prefill.build_connector_meta().handed_off_sends == {7}
        assert not prefill.has_pending_work()

    def test_without_a_timeout_none_is_named_and_reads_go_as_before(
        self, moriio, write_path, monkeypatch
    ):
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", "0")
        monkeypatch.setenv("ATOM_HOST_IP", P_HOST)
        prefill = moriio_scheduler(moriio, "kv_producer")
        seq = ended_prefill(leave_reason="max_tokens")
        prefill.request_finished(seq)
        assert "source_deadline" not in seq.kv_transfer_params_output
        assert not prefill.has_pending_work()
        rank = read_rank(write_path)
        with mock.patch.object(moriio, "time", Clock(1e12)):
            rank._issue_read_for_req("d1", read_meta())
        assert rank.reads == ["d1"] and not rank._failed_before_read

    def test_a_decode_reads_only_before_the_deadline(self, moriio, write_path):
        rank = read_rank(write_path)
        clock = Clock(1000.0)
        with mock.patch.object(moriio, "time", clock):
            rank._issue_read_for_req("d1", read_meta("d1", source_deadline=1000.0))
            clock.now += 1
            rank._issue_read_for_req("d2", read_meta("d2", source_deadline=1000.0))
            rank._issue_read_for_req("d3", read_meta("d3", source_deadline="soon"))
        assert rank.reads == ["d1"]
        # Failed before reading, and the prefill told, so it releases at once.
        assert rank._failed_before_read == {"d2", "d3"}
        port = P_PORT + moriio.side_channel_port_offset(0, 0, 1, 0, 1, 1)
        assert rank.notified == [(9, P_HOST, port)] * 2

    def test_a_read_mode_pair_never_reads_a_source_past_its_deadline(
        self, moriio, write_path, monkeypatch
    ):
        """End to end with the real prefill scheduler and its one state slot:
        the receive waits on the decode past the deadline its handoff names, is
        refused before any read, and its done-notify gives the prefill its
        blocks and slot back."""
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", str(TIMEOUT_S))
        monkeypatch.setenv("ATOM_HOST_IP", P_HOST)
        sched = Scheduler(
            MockConfig(pool_entries={"state": 1}, pool_entries_per_req={"state": 1})
        )
        sched.kv_connector = moriio_scheduler(moriio, "kv_producer")
        clock = Clock()
        p_rank = producer(moriio, write_path)
        p_rank.transfer_mode = "read"
        with at(moriio, clock):
            seq = prefilled(sched, p_rank)
        handoff = relayed(seq.kv_transfer_params_output)
        meta = ConnectorMetadata._build_req_meta("d1", [5], handoff)
        rank = read_rank(write_path)
        with at(moriio, clock):
            clock.now += TIMEOUT_S + 1
            rank._issue_read_for_req("d1", meta)
            [(transfer_id, _host, _port)] = rank.notified
            listen(moriio, p_rank, [done_notify(moriio, transfer_id)])
            out = p_rank.get_finished()
        assert rank.reads == []
        assert out.finished_sending == {seq.id}
        sched._update_from_kv_xfer_finished(out)
        assert not seq.block_table and admits_another(sched)


# ---------------------------------------------------------------------------
# The wait starts at the handoff, not at the prefill's forward
# ---------------------------------------------------------------------------


def one_slot_prefill(moriio, monkeypatch):
    """A prefill without PP: the real scheduler, holding one state slot, at
    the test's timeout."""
    monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", str(TIMEOUT_S))
    monkeypatch.setenv("ATOM_HOST_IP", P_HOST)
    sched = Scheduler(
        MockConfig(pool_entries={"state": 1}, pool_entries_per_req={"state": 1})
    )
    sched.kv_connector = moriio_scheduler(moriio, "kv_producer")
    return sched


class TestTheWaitStartsAtTheHandoff:
    def test_a_hold_before_the_handoff_leaves_the_read_window_whole(
        self, moriio, write_path, monkeypatch
    ):
        """The output reaches the scheduler a hold after the forward (a
        deferred output, a paused engine), longer than the drain. A decode
        reads until the deadline the handoff names, so the source must stay
        until a drain past it, not a drain past the wait from the forward."""
        sched = one_slot_prefill(moriio, monkeypatch)
        clock = Clock()
        p_rank = producer(moriio, write_path)
        with at(moriio, clock):
            seq = scheduled(sched)
            p_rank.record_kv_cache_ready([seq.id])
            clock.now += 2 * DRAIN_S
            finish(sched, seq)
            p_rank.start_load_kv(sched.kv_connector.build_connector_meta())
            deadline = seq.kv_transfer_params_output["source_deadline"]
            clock.now = deadline - 1
            assert p_rank.get_finished().finished_sending == set()
            rank = read_rank(write_path)
            handoff = relayed(seq.kv_transfer_params_output)
            rank._issue_read_for_req(
                "d1", ConnectorMetadata._build_req_meta("d1", [5], handoff)
            )
            assert rank.reads == ["d1"]
            # The read may still be running until a drain past the deadline.
            clock.now = deadline + DRAIN_S - 0.5
            assert p_rank.get_finished().finished_sending == set()
            clock.now = deadline + DRAIN_S
            out = p_rank.get_finished()
        assert out.finished_sending == {seq.id}
        sched._update_from_kv_xfer_finished(out)
        assert not seq.block_table and admits_another(sched)

    def test_a_hold_past_the_whole_wait_still_hands_the_source_off(
        self, moriio, write_path, monkeypatch
    ):
        """Longer than the wait and the drain together: nothing is released
        before the handoff (whose report would find no claim, and leave the
        claim taken after it unreleased), and a push asked for in time after
        it is served."""
        sched = one_slot_prefill(moriio, monkeypatch)
        clock = Clock()
        p_rank = producer(moriio, write_path)
        with at(moriio, clock):
            seq = scheduled(sched)
            p_rank.record_kv_cache_ready([seq.id])
            clock.now += TIMEOUT_S + DRAIN_S + 5
            assert p_rank.get_finished().finished_sending == set()
            finish(sched, seq)
            assert seq.id in sched.deferred_free_blocks
            p_rank.start_load_kv(sched.kv_connector.build_connector_meta())
            clock.now += 1
            ask(p_rank, write_path, transfer_id=seq.id)
            out = p_rank.get_finished()
        assert p_rank.pushed == [seq.id]
        assert reports(p_rank) == [{"decode_req_id": "d1", "ok": True}]
        assert out.finished_sending == {seq.id}
        sched._update_from_kv_xfer_finished(out)
        assert not seq.block_table and admits_another(sched)

    def test_an_abort_after_the_final_forward_takes_no_wait(
        self, moriio, write_path, prefill, caplog
    ):
        """Its forward ran on every stage, but the abort hands nothing off: no
        claim, its blocks freed, nothing for the workers to wait for, and
        nothing released or logged an hour later."""
        clock = Clock()
        seq = scheduled(prefill)
        stages = [producer(moriio, write_path, stage=s) for s in (0, 1)]
        with at(moriio, clock):
            for conn in stages:
                conn.record_kv_cache_ready([seq.id])
        assert prefill.abort_request(seq.id)
        finish(prefill, seq)
        assert seq.leave_reason == "aborted"
        assert seq.kv_transfer_params_output is None
        assert seq.id not in prefill.deferred_free_blocks
        assert not prefill.kv_connector.has_pending_work()
        with at(moriio, clock), caplog.at_level(logging.WARNING, logger="atom"):
            clock.now += TIMEOUT_S + DRAIN_S + 1
            outs = [conn.get_finished() for conn in stages]
        assert [out.finished_sending for out in outs] == [set(), set()]
        assert "not taken by a decode" not in caplog.text

    def test_without_a_timeout_no_handoff_is_told(self, moriio, monkeypatch):
        monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", "0")
        monkeypatch.setenv("ATOM_HOST_IP", P_HOST)
        prefill = moriio_scheduler(moriio, "kv_producer")
        prefill.request_finished(ended_prefill(leave_reason="max_tokens"))
        assert not prefill.has_pending_work()
        assert not prefill.build_connector_meta().has_work()

    def test_a_prefill_with_transfer_slots_tells_its_handoffs_too(
        self, moriio, monkeypatch
    ):
        monkeypatch.setenv("ATOM_HOST_IP", P_HOST)
        prefill = moriio_scheduler(moriio, "kv_producer", slots=8)
        prefill.request_finished(ended_prefill(leave_reason="max_tokens"))
        meta = prefill.build_connector_meta()
        assert meta.handed_off_sends == {7} and not meta.state_stages


# ---------------------------------------------------------------------------
# A decode rank that runs no further step still sends its releases
# ---------------------------------------------------------------------------


GROUP_TICK = PrefillDecision(allow=True, prefillable_ranks=1)


class _PeerPrefills:
    """A DP>1 prefill delayer (never local) whose group decision is fixed: a
    peer prefills this tick, so a rank with no prefill of its own keeps it
    company and its pass returns before building any metadata."""

    is_local = False
    max_queue_ms = None
    ttft_max_ticks = 10
    rank_prefill_costs = ()

    def __init__(self, decision):
        self.decision = decision

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, **kwargs):
        return self.decision

    def notify_idle(self):
        pass

    def notify_prefill_executed(self, *args, **kwargs):
        pass


def grouped_decode(moriio, monkeypatch):
    """A decode DP rank with prefill token graphs, on a group prefill tick,
    holding the release of a receive aborted while it waited."""
    monkeypatch.setenv("ATOM_HOST_IP", "10.0.0.2")
    sched = Scheduler(MockConfig(num_kvcache_blocks=100), prefill_token_graphs=True)
    sched.kv_connector = moriio_scheduler(moriio, "kv_consumer")
    sched.set_prefill_delayer(_PeerPrefills(GROUP_TICK))
    d_seq = Sequence(list(range(8)), 4, kv_transfer_params=remote_params())
    sched.add(d_seq)
    assert sched.abort_request(d_seq.id)
    return sched, d_seq


def worker_rpcs(owner):
    """Worker RPCs recorded on ``owner.sent``, none run."""
    owner.sent = []

    class Runner:
        def call_func(self, name, *args, **kwargs):
            owner.sent.append((name, args))

        def call_func_with_aggregation(self, name, *args, **kwargs):
            return KVConnectorOutput()

    return Runner()


def dp_engine(sched):
    """A bare decode `DPEngineCoreProc` over ``sched``."""
    eng = object.__new__(engine_core.DPEngineCoreProc)
    eng.__dict__.update(
        kv_transfer_enabled=True,
        _wake_event=threading.Event(),
        step_hooks=(),
        scheduler=sched,
        output_queue=queue.Queue(),
        _release_attention_requests=False,
        _next_idle_kv_drain=0.0,
        _last_requested_pool_progress=0,
        _is_rl_weights_offloaded=False,
        label="d-rank0",
    )
    eng.runner_mgr = worker_rpcs(eng)
    return eng


def dispatched(owner):
    return [
        args[0] for name, args in owner.sent if name == "process_kvconnector_output"
    ]


class TestIdleDispatch:
    def test_a_release_a_group_tick_left_unbuilt_is_dispatched(
        self, moriio, monkeypatch
    ):
        sched, d_seq = grouped_decode(moriio, monkeypatch)
        eng = dp_engine(sched)
        assert eng.has_pending_kv_work()
        # The pass returns None, and the step drains the connector instead.
        assert eng._process_engine_step_inner() is False
        [meta] = dispatched(eng)
        assert set(meta.reqs_to_release) == {d_seq.id}
        assert not eng.has_pending_kv_work()

    def test_a_rank_gone_idle_still_sends_it(self, moriio, monkeypatch):
        sched, d_seq = grouped_decode(moriio, monkeypatch)
        assert sched.schedule() is None
        assert sched.take_rejected() == [d_seq]
        assert sched.is_finished() and sched.schedule() is None
        eng = dp_engine(sched)
        # So the busy loop drains rather than waiting for input.
        assert eng.has_pending_kv_work()
        eng._advance_idle_kv_transfer()
        [meta] = dispatched(eng)
        assert set(meta.reqs_to_release) == {d_seq.id}
        assert not eng.has_pending_kv_work()

    def test_a_pp_head_fans_it_out_to_every_stage(self, moriio, monkeypatch):
        sched, d_seq = grouped_decode(moriio, monkeypatch)
        assert sched.schedule() is None
        sched.take_rejected()
        head = object.__new__(pp_engine_core.PPEngineCoreProc)
        head.kv_transfer_enabled = True
        head.scheduler = sched
        head.runner_mgr = worker_rpcs(head)
        shipped = []
        head.pp_transport = types.SimpleNamespace(send_metadata=shipped.append)
        head._dispatch_idle_offload_work()
        [meta] = dispatched(head)
        [batch] = shipped
        assert batch.connector_meta_output is meta
        assert set(meta.reqs_to_release) == {d_seq.id}

    def test_which_connectors_the_idle_drain_builds_for(self):
        builds = engine_core.builds_idle_connector_metadata
        connector = partial(types.SimpleNamespace, is_offload=False, is_producer=False)
        assert builds(connector(is_offload=True))
        assert builds(connector(is_producer=True))
        assert not builds(connector())
        assert builds(connector(has_pending_work=lambda: True))
        assert not builds(connector(has_pending_work=lambda: False))
