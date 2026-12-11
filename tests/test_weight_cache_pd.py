# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A weight cache daemon's stop, load and restore on a server with a KV
connector. One that only moves KV between servers (P/D) takes them with
nothing in flight and ends no request; one that keeps KV takes none
(test_pause_generation.py); the daemon tells such servers first."""

import queue
import threading
import time
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter, stubbed_aiter
from conftest import MockConfig, atom_config_double
from test_pause_generation import _answering_runners, _engine, _run, _running

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.kv_transfer.pool.umbp.connector import UmbpPoolConnectorScheduler
from atom.model_engine import engine_utility
from atom.model_engine.engine_utility import WEIGHTS_IN_USE_CMD, WEIGHTS_STOPPED_CMD
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence
from atom.model_loader.weight_cache import session, transport
from atom.sampling_params import SamplingParams

_WHY = "server_abort: other weights are loaded"


class Moves:
    """A scheduler's KV connector that only moves a request's KV between
    servers, as a P/D producer's or consumer's."""

    only_moves_kv = True
    dropped = 0
    # Whether it still owns a request's blocks (a producer's, until its
    # consumer has read them): such a request cannot be preempted.
    holds = False

    def drop_cached_kv(self):
        self.dropped += 1
        return True

    def should_defer_free(self, seq):
        return self.holds


def _pd_engine(sched):
    engine = _engine(sched)
    engine.kv_transfer_enabled = True
    engine.output_queue = queue.Queue()
    engine.runner_mgr = SimpleNamespace(call_func=lambda name, *ids: None)
    sched.kv_connector = Moves()
    return engine


def _request():
    return Sequence([30, 31, 32], 4, SamplingParams(max_tokens=40))


def test_only_the_connectors_that_move_kv_between_servers_say_so():
    # What `weights_stop_refusal` asks: the P/D ones, not a tier or a pool.
    with atom_without_aiter() as load:
        moriio = load("atom.kv_transfer.disaggregation.moriio.moriio_connector")
    moves, keeps = mc.MooncakeConnectorScheduler, LMCacheOffloadConnectorScheduler
    assert moves.only_moves_kv and moriio.MoRIIOConnectorScheduler.only_moves_kv
    assert not keeps.only_moves_kv and not UmbpPoolConnectorScheduler.only_moves_kv
    # Several at once: only where each of them does.
    multi = object.__new__(MultiConnectorScheduler)
    for subs, only in (([moves, moves], True), ([moves, keeps], False)):
        multi._connectors = subs
        assert multi.only_moves_kv is only


def test_an_idle_pd_engine_takes_a_stop_and_other_weights_and_ends_no_request():
    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    engine, asked = _pd_engine(sched), []

    stop = {"abort": _WHY}
    reply = _run(engine, WEIGHTS_STOPPED_CMD, stop, _answering_runners(asked))

    assert reply["aborted"] == (0, 0) and engine._generation_paused
    assert asked == ["await_forwards"]
    # One that comes while it is stopped waits, as on any server.
    later = _request()
    sched.add(later)
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, _answering_runners())
    assert not engine._generation_paused and sched.kv_connector.dropped == 1
    assert list(sched.waiting) == [later] and engine.output_queue.empty()


@pytest.mark.parametrize("queued", [False, True], ids=["running", "waiting"])
def test_a_pd_engine_with_a_request_in_flight_refuses_a_stop_and_serves_on(queued):
    # The node it exchanges KV with is not told of a request ended here:
    # refused before it pauses, asks or ends anything.
    if queued:
        sched, seqs = Scheduler(MockConfig(num_kvcache_blocks=64)), [_request()]
        sched.add(seqs[0])
    else:
        sched, seqs = _running(2)
    engine, asked = _pd_engine(sched), []
    # As a producer's requests are: preempting one raises (below), which is
    # never tried for a stop that is refused.
    sched.kv_connector.holds = True
    sched.preempt_running = lambda: pytest.fail("preempted what a connector holds")

    stop = {"abort": _WHY}
    reply = _run(engine, WEIGHTS_STOPPED_CMD, stop, _answering_runners(asked))

    assert "(Moves) exchanges KV" in reply["error"]
    assert f"{len(seqs)} request(s) in flight: drain it" in reply["error"]
    assert not asked and "aborted" not in reply and not engine._generation_paused
    assert [*sched.running, *sched.waiting] == seqs and engine.output_queue.empty()
    # Asked as it starts to serve, or held for a restore's undo: no request
    # ends for either, so neither is refused for those in flight.
    for held in ({"rewrite": True}, {"undo": True}):
        reply = _run(engine, WEIGHTS_STOPPED_CMD, held, _answering_runners())
        assert "error" not in reply and engine._generation_paused
        _run(engine, WEIGHTS_IN_USE_CMD, {"changed": False}, _answering_runners())


@pytest.mark.parametrize("reports", [True, False])
def test_a_pd_engine_waits_for_its_kv_transfers_before_it_answers_a_stop(
    monkeypatch, reports
):
    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    engine, polled = _pd_engine(sched), []
    # A finished request whose KV its peer still reads.
    sched.deferred_free_blocks[7] = _request()

    def poll(dispatch_new=True):
        polled.append(dispatch_new)
        if reports:
            sched.deferred_free_blocks.clear()

    engine._advance_idle_kv_transfer = poll
    # Not for as long as the command may take: a stuck one is refused soon.
    monkeypatch.setattr(engine_utility, "_KV_QUIESCE_TIMEOUT_S", 0.05)
    stop, began = {"abort": _WHY, "timeout": 3.0}, time.monotonic()
    reply = _run(engine, WEIGHTS_STOPPED_CMD, stop, _answering_runners())

    assert polled and not any(polled)  # reported back; none is started
    assert time.monotonic() - began < 1.5
    if reports:
        assert reply["aborted"] == (0, 0) and engine._generation_paused
    else:
        assert "KV transfers in flight: drain it" in reply["error"]
        assert not engine._generation_paused


def test_a_stopped_pd_engine_whose_weights_are_gone_ends_what_came_since():
    # No weights are left to serve them: not refused for having them.
    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    engine = _pd_engine(sched)
    _run(engine, WEIGHTS_STOPPED_CMD, {"abort": _WHY}, _answering_runners())
    later = _request()
    sched.add(later)
    why = "server_abort: the weights are gone"

    gone = {"abort": why, "closed": True}
    reply = _run(engine, WEIGHTS_STOPPED_CMD, gone, _answering_runners())

    assert reply["aborted"] == (0, 1) and engine._ends_new == why
    assert engine.output_queue.get_nowait() == [later] and later.leave_reason == why


def test_requests_a_kv_connector_holds_are_not_ended_and_the_engine_lives():
    # The one stop that reaches a P/D engine with requests: its weights are
    # gone for good. What a connector holds cannot be preempted
    # (`Scheduler.preempt_running` raises): answered, not raised out of the
    # engine's loop, with every request kept.
    sched, seqs = _running(2)
    engine = _pd_engine(sched)
    sched.kv_connector.holds = True

    gone = {"abort": _WHY, "closed": True}
    reply = _run(engine, WEIGHTS_STOPPED_CMD, gone, _answering_runners())

    assert "cannot preempt 2 running sequence(s) whose KV a connector holds" in (
        reply["error"]
    )
    assert "aborted" not in reply and engine._ends_new is None
    assert list(sched.running) == seqs and engine.output_queue.empty()
    # Held, as after any stop that failed: its launch tells it to go on.
    assert engine._generation_paused
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": False}, _answering_runners())
    assert not engine._generation_paused and list(sched.running) == seqs


# ── the daemon and the launch ──────────────────────────────────────────────


def _daemon(monkeypatch, **launches):
    """A daemon's server whose launches all serve: ``name=(has a KV
    connector, answer)``, ``answer(event)`` being why it could not do as told.
    Returns it and what each was told, in order."""
    server = object.__new__(transport._Server)
    server._lock, server.stopped = threading.Lock(), False
    server._stops_itself = None
    server.users, server.holders, server.keys = {}, {}, {}
    server.launches = {
        name: {
            "launch": name,
            "peer": name,
            "replies": queue.Queue(),
            "serves": True,
            "rewrite": None,
            "kv_connector": kv_connector,
            "unfollowed": False,
            "answer": answer,
        }
        for name, (kv_connector, answer) in launches.items()
    }
    told = []

    def send(conn, event):  # a launch's connection is its name here
        told.append((conn, event["event"]))
        launch = server.launches[conn]
        launch["replies"].put({"why": launch["answer"](event)})

    monkeypatch.setattr(transport, "_send", send)
    return server, told


def test_a_stop_a_pd_server_refuses_ends_no_request_on_another_server(monkeypatch):
    busy = lambda event: "drain it" * (event["event"] == "stop")
    server, told = _daemon(
        monkeypatch, plain=(False, lambda event: None), pd=(True, busy)
    )

    assert server.stop(load="/b") == ["the server of pd: drain it"]

    # The one without a KV connector, which would have ended its requests,
    # was not told to stop; every server is told to go on.
    assert told[0] == ("pd", "stop") and ("plain", "stop") not in told
    assert sorted(told[1:]) == [("pd", "use"), ("plain", "use")]
    assert not server.stopped


def test_a_stop_every_pd_server_takes_reaches_the_others_after_them(monkeypatch):
    done = lambda event: None
    server, told = _daemon(
        monkeypatch, plain=(False, done), pd_a=(True, done), pd_b=(True, done)
    )

    assert server.stop() == [] and server.stopped

    assert sorted(told[:2]) == [("pd_a", "stop"), ("pd_b", "stop")]
    assert told[2:] == [("plain", "stop")]


def test_a_firm_stop_reaches_every_server_whatever_a_pd_server_answers(monkeypatch):
    # The weights are not fit to use: none goes on with them.
    busy = lambda event: "drain it"
    server, told = _daemon(
        monkeypatch, plain=(False, lambda event: None), pd=(True, busy)
    )
    monkeypatch.setattr(server, "_tell", lambda gpu, message: None)

    assert server.stop(firm=True) == ["the server of pd: drain it"]

    assert told == [("pd", "stop"), ("plain", "stop")] and server.stopped


def test_a_launch_tells_its_daemon_that_its_engines_have_a_kv_connector(monkeypatch):
    config = atom_config_double(kv_transfer_config={"kv_role": "kv_producer"})
    found = {"launch": "1_1.0", "paths": [], "pid": 7, "socket": "/x/daemon_7.sock"}
    sent = []
    for name, value in {
        "_session": None,
        "_kv_connector": False,
        "_across": False,
        "_tell": None,
        "_control": "the daemon",
        "unsupported": lambda config: [],
        "record_launch": lambda model, kwargs: "1_1.0",
        "_ranks": lambda config: [],
        "_find_or_start": lambda ranks, launch: dict(found),
        "_send": lambda conn, said: sent.append((conn, said)),
        "_listen": lambda conn, tell: None,
    }.items():
        monkeypatch.setattr(session, name, value)

    assert session.open_session(config, "m", {}) is True
    assert session.serve_notices(lambda cmd, **kw: [{}]) is True

    said = {"serves": True, "rewrite": None, "kv_connector": True}
    assert sent == [("the daemon", said)]
    # And the daemon keeps it with the launch (`_Server._attached`).
    server = object.__new__(transport._Server)
    server._lock, server.users, server.label = threading.Lock(), {}, "test"
    launch = {"launch": "1_1.0", "replies": queue.Queue(), "kv_connector": False}
    server.launches = {"conn": launch}
    heard = iter([said])

    def recv(conn, limit):
        try:
            return next(heard)
        except StopIteration:
            raise OSError("gone") from None

    monkeypatch.setattr(transport, "_recv", recv)
    monkeypatch.setattr(transport, "_send", lambda conn, said: None)
    monkeypatch.setattr(server, "_placement", dict)
    server._attached("conn", "pid 1")
    assert launch["serves"] and launch["kv_connector"] is True


@pytest.mark.parametrize(
    "events, serves_on",
    [
        ([("stop", True)], True),
        ([("stop", False)], False),
        ([("stop", False), ("stop", True)], False),
        ([("undo", False), ("stop", True)], True),
    ],
    ids=["refused", "stopped", "refused once stopped", "held, then refused"],
)
def test_a_launch_that_refused_a_stop_serves_on_when_its_daemon_goes(
    monkeypatch, events, serves_on
):
    # A stop refused from in use, or from a restore's hold, is followed by no
    # write: its daemon gone before it told the launch to go on, the launch is
    # not lost (its health check). One that stopped, or was stopped before,
    # may have been written.
    told, answers = [], iter([refuses for _, refuses in events])

    def tell(cmd, **kw):
        told.append((cmd, kw.get("changed")))
        if cmd == WEIGHTS_STOPPED_CMD and next(answers, False):
            raise RuntimeError("drain it at the router first")
        return [{"aborted": (0, 0), "result": []}]

    stop = {"load": "/b", "restore": False}
    events = iter([{"event": kind, **stop} for kind, _ in events])

    def recv(conn, limit):
        try:
            return next(events)
        except StopIteration:
            raise OSError("the daemon has gone") from None

    for name, value in {
        "_control": "the daemon",
        "_stopped": False,
        "_unfollowed": True,
        "_lost": None,
        "_recv": recv,
        "_send": lambda conn, said: None,
    }.items():
        monkeypatch.setattr(session, name, value)

    session._listen("the daemon", tell)

    if serves_on:
        assert told[-1] == (WEIGHTS_IN_USE_CMD, False)
        assert session.lost() is None and not session._stopped
        assert not session._unfollowed
    else:  # it serves nothing more
        assert (WEIGHTS_IN_USE_CMD, False) not in told
        assert session.lost() == session._ENDED_BY_LOSS and session._stopped
