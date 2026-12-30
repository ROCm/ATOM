# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A MoRIIO prefill that restarts under a living decode, or a decode under a living
prefill.

Requests that wait on the decode still name the prefill they were answered by. Its
request ids and its blocks start over with the restart, so theirs belong to other
requests now. A decode's request ids and memory start over with it in the same way.

The real schedulers and connectors, on the AITER stand-ins.
"""

import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from unittest import mock

import msgpack
import pytest
import torch
from conftest import MockConfig
from test_moriio_fabric import (
    MoRIIOConnector,
    MoRIIOConnectorScheduler,
    MoRIIOConstants,
    MoRIIOFabricConnector,
    build_worker,
    make_config,
    moriio_connector,
    moriio_engine,
)

from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
    KVTransferRegion,
    KVTransferTensors,
    PageRegion,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

P_HOST, P_PORT = "10.0.0.1", 7301
# The prefill's `server_instance_id`, and its next one after a restart.
P_ID, NEXT_ID = "5f0c", "a91e"


def kv_config(role, mode="write", server_id=P_ID):
    config = make_config(
        {"kv_role": role, "moriio_mode": mode, "handshake_port": P_PORT},
        tensor_parallel_size=1,
    )
    is_producer = role == "kv_producer"
    config.parallel_config.server_instance_id = server_id if is_producer else "d1d1"
    return config


def prefill_scheduler(server_id=P_ID):
    """A real scheduler with its real MoRIIO half."""
    sched = Scheduler(MockConfig())
    with mock.patch.object(moriio_connector, "get_ip", lambda: P_HOST):
        config = kv_config("kv_producer", server_id=server_id)
        sched.kv_connector = MoRIIOConnectorScheduler(config)
    return sched


@pytest.fixture
def worker():
    """Builds an engine's worker; the frames of what it sends are on ``sent``."""
    case = unittest.TestCase()

    def build(role, cls=MoRIIOConnector, mode="write", server_id=P_ID):
        config = kv_config(role, mode, server_id)
        conn, wrapper = build_worker(case, config, cls=cls)
        conn.sent = []
        real = object.__new__(moriio_engine.MoRIIOWrapper)
        socket = SimpleNamespace(send_multipart=conn.sent.append)
        real._sockets_lock = threading.Lock()
        real._dealer = lambda host, port: (f"{host}:{port}", socket)
        wrapper.send_notify.side_effect = real.send_notify
        wrapper.send_message.side_effect = real.send_message
        return conn

    yield build
    case.doCleanups()


class _Stop(Exception):
    """Ends `hear`'s run of the listener."""


def hear(conn, messages) -> list:
    """``messages`` reach ``conn``'s handshake listener; what it answers."""
    socket = mock.MagicMock()
    received = [[b"peer", *frames] for frames in messages]
    socket.__enter__.return_value.recv_multipart.side_effect = [*received, _Stop]
    with (
        mock.patch.object(moriio_connector, "_zmq_ctx", return_value=socket),
        pytest.raises(_Stop),
    ):
        conn._handshake_listener(
            getattr(conn, "metadata", None), threading.Event(), P_PORT, 0, 0, {}
        )
    sends = socket.__enter__.return_value.send_multipart.call_args_list
    return [list(call.args[0][1:]) for call in sends]


def shake_hands(conn, other, peer=f"{P_HOST}:{P_PORT}_dp0"):
    """``conn``'s handshake with ``other``, which registers one layer and which it
    knows as ``peer``."""
    other._start_handshake_listener = partial(setattr, other, "metadata")
    layer = SimpleNamespace(
        per_request_state=False, k_cache=torch.zeros(4, 8), v_cache=torch.zeros(4, 8)
    )
    other.register_kv_caches({"layer": layer})
    socket = mock.MagicMock()
    socket.__enter__.return_value.recv_multipart.side_effect = hear(
        other, [[MoRIIOConstants.GET_META_MSG]]
    )
    with mock.patch.object(moriio_connector, "_zmq_ctx", return_value=socket):
        return type(conn)._execute_handshake(conn, P_HOST, P_PORT, 1, peer)


def prefilled(sched, req_id=None):
    """Run one request through its prefill and hand it off."""
    params = SamplingParams(max_tokens=1)
    seq = Sequence([1, 2, 3, 4], 4, sampling_params=params, id=req_id)
    sched.add(seq)
    sched.schedule()
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[seq.id],
            token_ids=[(10,)],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
    )
    return seq


def receive_of(seq, **answered):
    """The decode's receive of ``seq``'s KV, from the prefill's answer as the
    router relays it, with the fields of ``answered`` changed."""
    params = {**seq.kv_transfer_params_output, **answered}
    params["remote_dp_rank"] = params.pop("dp_rank")
    params["remote_dp_size"] = 1
    return ConnectorMetadata._build_req_meta("d1", [5], params)


@pytest.mark.parametrize(
    "answered_by, running",
    [(P_ID, P_ID), ("", ""), (P_ID, NEXT_ID), (None, NEXT_ID)],
    ids=["same", "no-server-id", "restarted", "upgraded"],
)
@pytest.mark.parametrize(
    "message, cls",
    [
        ("release", MoRIIOConnector),
        ("push", MoRIIOConnector),
        ("push", MoRIIOFabricConnector),
    ],
)
def test_a_message_counts_only_for_the_prefill_that_answered(
    worker, message, cls, answered_by, running
):
    prefill = prefill_scheduler(answered_by)
    p_rank = worker("kv_producer", cls, server_id=running)
    d_rank = worker("kv_consumer", cls)
    seq = prefilled(prefill)
    # A version before this check answered with the request id alone.
    receive = receive_of(
        seq, **({"transfer_id": seq.id} if answered_by is None else {})
    )
    restarted = answered_by != running
    if restarted:
        prefill = prefill_scheduler(running)
        seq = prefilled(prefill, req_id=seq.id)
    if message == "release":
        d_rank._notify_producer("d1", receive)
    else:
        d_rank._request_write("d1", receive)
    hear(p_rank, d_rank.sent)
    # Refused by the listener: an idle engine does not poll its workers.
    assert bool(p_rank.sent) == (message == "push" and restarted)
    pushed = mock.MagicMock(return_value=[])
    with mock.patch.multiple(
        p_rank, _write_target_ready=lambda _: True, _write_blocks=pushed
    ):
        done = p_rank.get_finished().finished_sending
    prefill._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending=done))
    assert pushed.called == (message == "push" and not restarted)
    if message == "push":
        ((_, report),) = p_rank.sent
        assert msgpack.loads(report)["ok"] != restarted
    # What the id names now is another request's.
    assert bool(seq.block_table) == restarted


@pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
@pytest.mark.parametrize("report_by", ["same", "restarted", "older-prefill"])
def test_a_report_counts_only_for_the_decode_that_asked(worker, cls, report_by):
    """The decode's request ids start over with it too."""
    p_rank, asked_by = worker("kv_producer", cls), worker("kv_consumer", cls)
    asked_by._request_write("d1", receive_of(prefilled(prefill_scheduler())))
    hear(p_rank, asked_by.sent)
    with mock.patch.multiple(
        p_rank, _write_target_ready=lambda _: True, _write_blocks=lambda *_: []
    ):
        p_rank.get_finished()
    ((kind, report),) = p_rank.sent
    if report_by == "older-prefill":
        fields = msgpack.loads(report)
        del fields["decode_server_id"]
        report = msgpack.dumps(fields)
    decode = asked_by
    if report_by == "restarted":
        decode = worker("kv_consumer", cls)
        decode._server_id = "d2d2"
        decode._request_write("d1", receive_of(prefilled(prefill_scheduler())))
    hear(decode, [[kind, report]])
    done = decode.get_finished().finished_recving
    assert done == (set() if report_by == "restarted" else {"d1"})


class Decodes:
    """Two decodes that run one after the other, and the prefill rank that pushes to
    them and shakes hands with the one that is ``running``."""

    def __init__(self, worker, cls=MoRIIOConnector):
        self.p_rank = worker("kv_producer", cls)
        self.ranks = {name: worker("kv_consumer") for name in ("first", "second")}
        for name, rank in self.ranks.items():
            rank._server_id = name
        self.running, self.handshakes = "first", []
        self.p_rank._execute_handshake = self.handshake
        self.p_rank._handshake_executor = SimpleNamespace(submit=self.submit)
        self.p_rank._write_blocks = mock.MagicMock(return_value=[])

    def handshake(self, _host, _port, _tp_size, peer, _dp_rank):
        self.handshakes.append(self.running)
        return shake_hands(self.p_rank, self.ranks[self.running], peer)

    @staticmethod
    def submit(fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except ValueError as exc:
            future.set_exception(exc)
        return future

    def of_older_version(self, name):
        """``name`` does not say who it is, in its handshake or its requests."""
        self.ranks[name]._server_id = ""

    def ask(self, name):
        rank = self.ranks[name]
        rank._request_write("d1", receive_of(prefilled(prefill_scheduler())))
        kind, request = rank.sent.pop()
        if not rank._server_id:
            fields = msgpack.loads(request)
            del fields["decode_server_id"]
            request = msgpack.dumps(fields)
        hear(self.p_rank, [[kind, request]])

    def pushed_for(self, name):
        """Whether what ``name`` asks for is pushed."""
        rank = self.ranks[name]
        self.ask(name)
        pushes = self.p_rank._write_blocks.call_count
        self.p_rank.get_finished()
        report = msgpack.loads(self.p_rank.sent.pop()[1])
        assert report["ok"] == (self.p_rank._write_blocks.call_count > pushes)
        # So that a decode that runs after this one can tell.
        assert report["decode_server_id"] == rank._server_id
        return report["ok"]


def test_a_push_goes_to_the_decode_that_asked_and_no_other(worker):
    """A decode restarts while nothing is on its way to it, so no push fails and
    tells the prefill."""
    pd = Decodes(worker)
    assert pd.pushed_for("first")
    pd.running = "second"
    assert pd.pushed_for("second")
    # What the first one asked for goes to nobody, and the handshake stays.
    assert not pd.pushed_for("first")
    assert pd.pushed_for("second")
    assert pd.handshakes == ["first", "second"]


@pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
def test_a_new_handshake_leaves_no_session_with_the_one_before(worker, cls):
    """Also when nothing used the last one, so that nothing dropped it: the fabric
    connector builds its session as part of the handshake."""
    p_rank, peer = worker("kv_producer", cls), f"{P_HOST}:{P_PORT}_dp0"
    fabric = cls is MoRIIOFabricConnector
    sessions = p_rank._page_sessions if fabric else p_rank._built_sessions
    sessions[peer] = ("to the first decode", [], [])
    p_rank._get_or_build_page_session = mock.MagicMock()
    shake_hands(p_rank, worker("kv_consumer"), peer)
    assert peer not in sessions
    assert len(p_rank._retired_sessions) == 1  # a push may still run over it


@pytest.mark.parametrize("ended", ["shaken", "failed", "incompatible"])
def test_a_handshake_begun_for_a_decode_that_is_gone_is_made_again(worker, ended):
    """Its pushes expired while the handshake ran, so nothing used the outcome."""
    fabric = ended == "incompatible"
    pd = Decodes(worker, MoRIIOFabricConnector if fabric else MoRIIOConnector)
    page_session = pd.p_rank._get_or_build_page_session = mock.MagicMock()
    begun = Future()
    pd.p_rank._handshake_executor = SimpleNamespace(submit=lambda *_: begun)
    pd.ranks["first"]._write_timeout_s = -1.0
    pd.ask("first")
    peer = pd.p_rank._write_engine_id(pd.p_rank._write_requests.queue[0])
    assert pd.p_rank._write_target_ready(pd.p_rank._write_requests.queue[0]) is None
    pd.p_rank.get_finished()
    assert not msgpack.loads(pd.p_rank.sent.pop()[1])["ok"]
    if ended == "shaken":
        begun.set_result(pd.handshake(None, None, None, peer, 0))
    elif ended == "failed":
        begun.set_exception(TimeoutError("no reply"))
    else:
        page_session.side_effect = ValueError("no PAGE layout")
        failed = pd.submit(pd.handshake, None, None, None, peer, 0)
        begun.set_exception(failed.exception())
        page_session.side_effect = None
    pd.p_rank._handshake_executor = SimpleNamespace(submit=pd.submit)
    pd.running = "second"
    assert pd.pushed_for("second") and pd.pushed_for("second")


def test_a_decode_is_not_refused_for_an_incompatible_one_before_it(worker):
    pd = Decodes(worker, MoRIIOFabricConnector)
    page_session = pd.p_rank._get_or_build_page_session = mock.MagicMock()
    page_session.side_effect = ValueError("no PAGE layout")
    assert not pd.pushed_for("first") and not pd.pushed_for("first")
    assert pd.handshakes == ["first"]
    page_session.side_effect = None
    pd.running = "second"
    assert pd.pushed_for("second") and pd.pushed_for("second")
    assert pd.handshakes == ["first", "second"]


def test_a_handshake_that_ends_as_the_next_decode_asks_is_not_its_own(worker):
    pd = Decodes(worker)
    # Ends, for the decode that is gone, right after the rank asked whether it did.
    ends = mock.MagicMock(**{"done.side_effect": [False, True]})
    ends.result.side_effect = TimeoutError("no reply")
    pd.ask("second")
    (request,) = pd.p_rank._write_requests.queue
    peer = pd.p_rank._write_engine_id(request)
    pd.p_rank._write_handshakes[peer] = ("first", ends)
    pd.running = "second"
    assert pd.p_rank._write_target_ready(request) is None
    assert pd.p_rank._write_target_ready(request)


def test_a_first_handshake_that_finds_another_decode_refuses_the_push(worker):
    pd = Decodes(worker)
    pd.running = "second"
    assert not pd.pushed_for("first")
    assert pd.handshakes == ["second"]


@pytest.mark.parametrize("older", ["first", "second"])
def test_a_decode_that_changes_its_version_gets_its_pushes(worker, older):
    pd = Decodes(worker)
    pd.of_older_version(older)
    assert pd.pushed_for("first") and pd.pushed_for("first")
    pd.running = "second"
    assert pd.pushed_for("second") and pd.pushed_for("second")
    assert pd.handshakes == ["first", "second"]


def test_a_second_handshake_with_a_decode_does_not_replace_it(worker):
    """A failed push drops the first one, while the handshake with another DP rank
    may still be from before the decode restarted."""
    pd = Decodes(worker)

    def pushed_for(name, dp_rank):
        pd.ranks[name].dp_rank = dp_rank
        return pd.pushed_for(name)

    assert pushed_for("first", 0) and pushed_for("first", 1)
    pd.running = "second"
    assert pushed_for("second", 0)
    (dp0,) = (peer for peer in pd.p_rank._remote_agents if peer.endswith("_dp0"))
    pd.p_rank._forget_peer(dp0)
    assert pushed_for("second", 0) and pushed_for("second", 1)
    assert pd.handshakes == ["first"] * 2 + ["second"] * 3


def test_an_id_no_prefill_gave_is_dropped(worker):
    p_rank, d_rank = worker("kv_producer"), worker("kv_consumer")
    seq = prefilled(prefill_scheduler())
    d_rank._request_write("d1", receive_of(seq, transfer_id="none"))
    d_rank._notify_producer("d1", receive_of(seq, transfer_id="none"))
    d_rank._notify_producer("d1", receive_of(seq))
    hear(p_rank, d_rank.sent)
    assert p_rank.get_finished().finished_sending == {seq.id}
    assert not p_rank.sent


def test_a_push_request_whose_server_id_is_no_string_is_dropped(worker):
    pd = Decodes(worker)
    pd.ranks["first"]._server_id = ["first"]
    pd.ask("first")
    assert pd.p_rank._write_requests.empty()


@pytest.mark.parametrize("use", ["send_message", "send_notify", "shutdown"])
def test_one_thread_at_a_time_uses_the_sockets(use):
    wrapper = moriio_engine.MoRIIOWrapper()
    args = {
        "send_message": ([b"report"], P_HOST, P_PORT),
        "send_notify": ("d1", P_HOST, P_PORT),
        "shutdown": (),
    }[use]
    socket = mock.MagicMock()
    wrapper._sockets[f"tcp://{P_HOST}:{P_PORT}"] = socket
    with ThreadPoolExecutor(1) as other:
        with wrapper._sockets_lock:
            waits = other.submit(getattr(wrapper, use), *args)
            with pytest.raises(TimeoutError):
                waits.result(timeout=0.2)
            assert not socket.method_calls
        waits.result(timeout=10)
    assert len(socket.method_calls) == 1


def test_the_listener_and_the_worker_thread_never_send_at_once():
    """Both report pushes to a decode, and a ZMQ socket is not thread-safe."""
    wrapper = moriio_engine.MoRIIOWrapper()
    sending, overlaps, sent = threading.Lock(), [], []

    def send(frames):
        if not sending.acquire(blocking=False):
            overlaps.append(frames)
            return
        time.sleep(0.001)
        sent.append(frames)
        sending.release()

    socket = mock.MagicMock()
    socket.send_multipart.side_effect = send
    with mock.patch.object(
        moriio_engine, "make_zmq_socket", return_value=socket
    ) as made:

        def report(_thread):
            for _ in range(20):
                wrapper.send_message([b"report"], P_HOST, P_PORT)

        with ThreadPoolExecutor(2) as threads:
            list(threads.map(report, range(2)))
    made.assert_called_once()
    assert len(sent) == 40 and not overlaps


def test_a_decode_reads_only_what_the_running_prefill_answered(worker):
    """The prefill cannot refuse a read, so its handshake names its server. A
    decode that shook hands before a restart does so again."""
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    peer = d_rank._engine_name_with_dp(f"{P_HOST}:{P_PORT}", 0)

    def shaken(server_id):
        shake_hands(d_rank, worker("kv_producer", server_id=server_id))
        d_rank._remote_agents[peer] = {"agent"}

    def shaken_again(req_id, _, receive):
        shaken(NEXT_ID)
        d_rank._ready_requests.put((req_id, receive, True, None))

    d_rank._initiate_background_handshake = shaken_again
    shaken(P_ID)
    d_rank._built_sessions[peer] = [("to the old prefill", None)]
    meta = ConnectorMetadata()
    for req_id, server_id in (("new", NEXT_ID), ("old", P_ID)):
        seq = prefilled(prefill_scheduler(server_id))
        meta.reqs_to_recv[req_id] = receive_of(seq)
    d_rank.start_load_kv(meta)
    assert d_rank.get_finished().failed_recving == {"old"}
    (read,) = d_rank._read_blocks.call_args_list
    assert read.kwargs["request_id"] == "new"
    assert peer not in d_rank._built_sessions


def test_a_read_whose_handshake_was_dropped_again_waits_for_the_next(worker):
    """An old answer reaches the decode after a new one, between the new one's
    handshake and its read."""
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    peer = d_rank._engine_name_with_dp(f"{P_HOST}:{P_PORT}", 0)
    asked = []
    d_rank._initiate_background_handshake = lambda *entry: asked.append(entry)

    def handshake_ends():
        shake_hands(d_rank, worker("kv_producer", server_id=NEXT_ID))
        d_rank._remote_agents[peer] = {"agent"}
        while asked:
            req_id, _, receive = asked.pop(0)
            d_rank._ready_requests.put((req_id, receive, True, None))

    def arrives(req_id, server_id):
        meta = ConnectorMetadata()
        seq = prefilled(prefill_scheduler(server_id))
        meta.reqs_to_recv[req_id] = receive_of(seq)
        d_rank.start_load_kv(meta)

    arrives("new", NEXT_ID)
    deadline, _ = d_rank._awaiting_handshake["new"]
    handshake_ends()
    arrives("old", P_ID)
    assert not d_rank.get_finished().failed_recving
    assert [req_id for req_id, *_ in asked] == ["old", "new"]
    assert d_rank._awaiting_handshake["new"][0] == deadline
    handshake_ends()
    assert d_rank.get_finished().failed_recving == {"old"}
    (read,) = d_rank._read_blocks.call_args_list
    assert read.kwargs["request_id"] == "new"


@pytest.mark.parametrize("ended", ["failed", "shaken"])
def test_a_read_does_not_take_the_handshake_begun_for_the_prefill_before(worker, ended):
    """The first prefill stops before or after it answers the handshake; the next one
    answers a request while the decode still waits."""
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    begun = []

    def submit(*_):
        begun.append(Future())
        return begun[-1]

    d_rank._handshake_executor = SimpleNamespace(submit=submit)
    meta = ConnectorMetadata()
    for req_id, server_id in (("old", P_ID), ("new", NEXT_ID)):
        seq = prefilled(prefill_scheduler(server_id))
        meta.reqs_to_recv[req_id] = receive_of(seq)
    d_rank.start_load_kv(meta)
    (first,) = begun
    deadline, _ = d_rank._awaiting_handshake["new"]
    if ended == "failed":
        first.set_exception(TimeoutError("no reply"))
    else:
        first.set_result(shake_hands(d_rank, worker("kv_producer")))
    failed = d_rank.get_finished().failed_recving
    read = [call.kwargs["request_id"] for call in d_rank._read_blocks.mock_calls]
    assert (failed, read) == (({"old"}, []) if ended == "failed" else (set(), ["old"]))
    assert d_rank._awaiting_handshake["new"][0] == deadline
    _, second = begun
    second.set_result(shake_hands(d_rank, worker("kv_producer", server_id=NEXT_ID)))
    assert not d_rank.get_finished().failed_recving
    assert d_rank._read_blocks.call_args.kwargs["request_id"] == "new"


def test_an_old_answer_that_joined_the_handshake_with_the_next_prefill_fails(worker):
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    shake_hands(d_rank, worker("kv_producer"))  # dropped when a read failed
    begun = Future()
    d_rank._handshake_executor = mock.MagicMock(**{"submit.return_value": begun})
    meta = ConnectorMetadata()
    for req_id, server_id in (("new", NEXT_ID), ("old", P_ID)):
        seq = prefilled(prefill_scheduler(server_id))
        meta.reqs_to_recv[req_id] = receive_of(seq)
    d_rank.start_load_kv(meta)
    begun.set_result(shake_hands(d_rank, worker("kv_producer", server_id=NEXT_ID)))
    assert d_rank.get_finished().failed_recving == {"old"}
    assert d_rank._read_blocks.call_args.kwargs["request_id"] == "new"
    d_rank._handshake_executor.submit.assert_called_once()


def test_a_read_fails_with_the_handshake_begun_for_its_own_prefill(worker):
    d_rank = worker("kv_consumer", mode="read")
    failed = Future()
    failed.set_exception(TimeoutError("no reply"))
    d_rank._handshake_executor = mock.MagicMock(**{"submit.return_value": failed})
    meta = ConnectorMetadata()
    meta.reqs_to_recv["d1"] = receive_of(prefilled(prefill_scheduler()))
    d_rank.start_load_kv(meta)
    assert d_rank.get_finished().failed_recving == {"d1"}
    d_rank._handshake_executor.submit.assert_called_once()


def test_a_handshake_dropped_as_it_ended_is_made_again(worker):
    """The peer's agent is noted after its metadata, on another thread than the one
    that drops both."""
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    d_rank._initiate_background_handshake = mock.MagicMock()
    d_rank._remote_agents[f"{P_HOST}:{P_PORT}_dp0"] = {"agent"}
    meta = ConnectorMetadata()
    meta.reqs_to_recv["d1"] = receive_of(prefilled(prefill_scheduler()))
    d_rank.start_load_kv(meta)
    d_rank._initiate_background_handshake.assert_called_once()
    assert not d_rank.get_finished().failed_recving
    d_rank._read_blocks.assert_not_called()


def test_no_handshake_ends_between_the_check_of_a_read_and_the_read(worker):
    d_rank, peer = worker("kv_consumer", mode="read"), f"{P_HOST}:{P_PORT}_dp0"
    shake_hands(d_rank, worker("kv_producer"))
    d_rank._remote_agents[peer] = {"agent"}
    restarted = worker("kv_producer", server_id=NEXT_ID)
    read_from = []
    with ThreadPoolExecutor(1) as handshakes:

        def read_blocks(**_kwargs):
            ended = handshakes.submit(shake_hands, d_rank, restarted)
            with pytest.raises(TimeoutError):
                ended.result(timeout=0.2)
            read_from.append(d_rank.remote_moriio_metadata[peer].server_id)

        d_rank._read_blocks = read_blocks
        meta = ConnectorMetadata()
        meta.reqs_to_recv["d1"] = receive_of(prefilled(prefill_scheduler()))
        d_rank.start_load_kv(meta)
    assert read_from == [P_ID]
    assert d_rank.remote_moriio_metadata[peer].server_id == NEXT_ID


def test_an_old_answer_fails_without_a_handshake_once_its_server_is_known_replaced(
    worker,
):
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    d_rank._initiate_background_handshake = mock.MagicMock()
    peer = d_rank._engine_name_with_dp(f"{P_HOST}:{P_PORT}", 0)
    for server_id in (P_ID, NEXT_ID):
        shake_hands(d_rank, worker("kv_producer", server_id=server_id))
        d_rank._remote_agents[peer] = {"agent"}
    meta = ConnectorMetadata()
    meta.reqs_to_recv["old"] = receive_of(prefilled(prefill_scheduler()))
    d_rank.start_load_kv(meta)
    assert d_rank.get_finished().failed_recving == {"old"}
    d_rank._initiate_background_handshake.assert_not_called()
    assert peer in d_rank._remote_agents and not d_rank._read_blocks.called


def test_a_prefill_put_back_to_a_version_without_a_server_id_is_read_again(worker):
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    peer = f"{P_HOST}:{P_PORT}_dp0"

    def shaken_again(req_id, _, receive):
        shaken("")
        d_rank._ready_requests.put((req_id, receive, True, None))

    def shaken(server_id):
        shake_hands(d_rank, worker("kv_producer", server_id=server_id))
        d_rank._remote_agents[peer] = {"agent"}

    d_rank._initiate_background_handshake = shaken_again
    shaken("")
    shaken(NEXT_ID)
    meta = ConnectorMetadata()
    seq = prefilled(prefill_scheduler(""))
    meta.reqs_to_recv["d1"] = receive_of(seq, transfer_id=seq.id)
    d_rank.start_load_kv(meta)
    assert not d_rank.get_finished().failed_recving
    d_rank._read_blocks.assert_called_once()


@pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
def test_a_prefill_registered_by_regions_names_its_server_too(worker, cls):
    """No read is served from one. A decode that asks for one is told so, and not
    that the prefill restarted."""
    p_rank = worker("kv_producer", cls)
    p_rank._start_handshake_listener = partial(setattr, p_rank, "metadata")
    view = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
    page = PageRegion(region=KVTransferRegion(0x1040, 128, 16), view=view)
    tensors = KVTransferTensors(pages=[page])
    p_rank.register_kv_caches({}, transfer_tensors=tensors, num_blocks=8)
    assert p_rank.metadata.region_layout
    assert p_rank.metadata.server_id == P_ID


@pytest.mark.parametrize("version", ["this", "before"])
def test_a_decode_reads_from_a_prefill_that_did_not_restart(worker, version):
    """One of a version before this check names no server, in either place."""
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    seq = prefilled(prefill_scheduler())
    this = version == "this"
    receive = receive_of(seq, **({} if this else {"transfer_id": seq.id}))
    receive.remote_engine_id = f"{P_HOST}:{P_PORT}"
    shake_hands(d_rank, worker("kv_producer", server_id=P_ID if this else ""))
    d_rank._issue_read_for_req("d1", receive)
    d_rank._read_blocks.assert_called_once()
    assert not d_rank._failed_before_read
