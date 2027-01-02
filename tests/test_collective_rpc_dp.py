# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The DP half: request-id routing for collective and ordinary utility calls."""

import pickle
import threading
import time
import uuid
from contextlib import ExitStack

import pytest
import zmq
from wait_helpers import WAIT_S, wait_until

from atom.model_engine.collective_rpc import (
    COLLECTIVE_RPC_CMD,
    RpcResponseRouter,
    RpcResult,
    engine_budget,
)
from atom.model_engine.engine_core_mgr import CoreManager, DisaggCoreManager
from atom.model_engine.engine_core_protocol import EngineCoreRequestType

# ── harness ────────────────────────────────────────────────────────────────


class _Socket:
    closed = False


def _mgr(engine_count=2, tp=1, cls=CoreManager):
    """A ``CoreManager`` with only what the RPC path reads.

    ``__init__`` spawns engine processes and binds sockets, so it cannot run
    here; the fan-out and correlation logic is what is under test.
    """
    mgr = object.__new__(cls)
    mgr.label = "test-mgr"
    mgr.control_sockets = [_Socket() for _ in range(engine_count)]
    mgr._rpc_router = RpcResponseRouter()
    mgr._engine_failed = threading.Event()
    mgr._drain_lock = threading.Lock()
    mgr._weight_sync_lock = threading.RLock()
    mgr._weight_sync_context = threading.local()
    mgr._weight_sync_dispatch_token = object()
    mgr._group_command_lock = threading.Lock()
    mgr.pp_size = 1
    mgr._rpc_ranks_per_engine = tp
    mgr._weight_syncs_unavailable = {}
    mgr.sent = []
    mgr.broadcast_utility_command = lambda cmd, **kw: mgr.sent.append((cmd, kw))
    # What reaches one rank at a time, as a failed sync's cleanup does.
    mgr._send_control = lambda dp_rank, payload, copy=False: mgr.sent.append(
        _on_rank(dp_rank, payload)
    )
    return mgr


def _on_rank(dp_rank, payload):
    """One control message, recorded like a broadcast plus the rank it reached."""
    _, body = pickle.loads(payload)
    body = dict(body)
    return body.pop("cmd"), {**body, "dp_rank": dp_rank}


def _discarded(mgr):
    """The DP ranks told to discard a failed sync."""
    return [
        kw["dp_rank"] for cmd, kw in mgr.sent if cmd == "discard_failed_weight_sync"
    ]


def _tp_body(request_id, method="m", results=None, error=None):
    body = {"cmd": COLLECTIVE_RPC_CMD, "request_id": request_id, "method": method}
    if error is not None:
        body["error"] = error
    else:
        body["results"] = results or []
    return body


def _tp(rank, value=None, error=None):
    return {"tp_rank": rank, "value": value, "error": error}


def _answer_after(mgr, delay, dp_rank, *bodies):
    """Deliver *bodies* from a thread, in order, the way a DP rank's one
    output thread really does."""

    def run():
        time.sleep(delay)
        for body in bodies:
            mgr._route_utility_response(dp_rank, body)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


# ── the router ─────────────────────────────────────────────────────────────


def test_the_router_isolates_concurrent_ids():
    r = RpcResponseRouter()
    with r.register("a") as qa, r.register("b") as qb:
        assert r.route("a", 1) is True
        assert r.route("b", 2) is True
        assert qa.get_nowait() == 1
        assert qb.get_nowait() == 2
    assert r.in_flight() == 0


def test_the_router_refuses_a_duplicate_id():
    r = RpcResponseRouter()
    with ExitStack() as stack:
        stack.enter_context(r.register("dup"))
        with pytest.raises(RuntimeError, match="already in flight"), r.register("dup"):
            pass


def test_the_router_drops_a_reply_nobody_awaits():
    """This is the whole point: on the shared queue it became someone else's."""
    r = RpcResponseRouter()
    with r.register("live"):
        pass  # unregistered on exit, as a timed-out caller would be
    assert r.route("live", "late") is False


def test_the_router_unregisters_even_when_the_body_raises():
    r = RpcResponseRouter()
    with pytest.raises(ValueError), r.register("x"):
        raise ValueError("caller blew up")
    assert r.in_flight() == 0
    assert r.route("x", "late") is False


# ── routing at the manager ─────────────────────────────────────────────────


def test_a_reply_reaches_the_caller_holding_its_id():
    mgr = _mgr(1)
    with mgr._rpc_router.register("r1") as replies:
        mgr._route_utility_response(0, _tp_body("r1", results=[_tp(0, "v")]))
        assert replies.get_nowait()[0] == 0


def test_a_message_the_output_thread_cannot_decode_does_not_end_it():
    """Every request on a DP rank waits on its output thread, which had no
    guard around pickle.loads: one reply naming a class this process cannot
    import ended the thread and hung that rank's requests."""
    mgr = _mgr(1)
    mgr.ctx = zmq.Context()
    tag = uuid.uuid4().hex
    out_addr, stop_addr = f"inproc://out-{tag}", f"inproc://stop-{tag}"
    pull = mgr.ctx.socket(zmq.PULL)
    pull.bind(out_addr)
    push = mgr.ctx.socket(zmq.PUSH)
    push.connect(out_addr)
    stop = mgr.ctx.socket(zmq.PAIR)
    stop.connect(stop_addr)
    thread = mgr._create_output_thread(0, pull, stop_addr)
    thread.start()
    try:
        with mgr._rpc_router.register("after") as replies:
            push.send(b"cno_module_this_process_has\nGone\n.")
            push.send(
                pickle.dumps(
                    (
                        EngineCoreRequestType.UTILITY_RESPONSE,
                        {"cmd": "clear_kv_cache", "request_id": "after", "result": 1},
                    )
                )
            )
            dp_rank, body = replies.get(timeout=WAIT_S)
        assert (dp_rank, body["result"]) == (0, 1)
        assert thread.is_alive()
    finally:
        try:
            stop.send(b"", zmq.NOBLOCK)
        except zmq.Again:
            pass  # the thread already ended, which the assertions report
        thread.join(timeout=WAIT_S)
        mgr.ctx.destroy(linger=0)


def test_a_reply_nobody_waits_for_is_dropped_without_raising():
    """Routing runs on the output thread, which a raise would end, and an
    unhashable id made the router's dict lookup raise. A reply with no id comes
    from a sender that never waits; one with an unknown id is late."""
    mgr = _mgr(1)
    for body in (
        {"cmd": "clear_kv_cache", "result": True},
        {"cmd": COLLECTIVE_RPC_CMD, "request_id": ["not", "hashable"]},
        {"cmd": "update_weights", "request_id": "", "error": "x"},
        {"cmd": "update_weights", "request_id": "nobody-waiting", "error": "x"},
        "not even a dict",
    ):
        mgr._route_utility_response(0, body)
    assert mgr._rpc_router.in_flight() == 0


# ── collective_rpc ─────────────────────────────────────────────────────────


def test_it_flattens_dp_major_then_tp_rank():
    mgr = _mgr(2)

    # The request id is minted inside collective_rpc, so replies have to be sent
    # reactively from the broadcast hook. DP 1 answers first, to prove the order
    # comes from the rank and not from arrival.
    def broadcast_and_answer(cmd, **kw):
        mgr.sent.append((cmd, kw))
        rid = kw["request_id"]
        for dp in (1, 0):
            _answer_after(
                mgr,
                0.02,
                dp,
                _tp_body(rid, results=[_tp(0, f"dp{dp}tp0"), _tp(1, f"dp{dp}tp1")]),
            )

    mgr.broadcast_utility_command = broadcast_and_answer
    results = mgr.collective_rpc("m", timeout=WAIT_S)

    assert [r.value for r in results] == ["dp0tp0", "dp0tp1", "dp1tp0", "dp1tp1"]
    assert [r.tp_rank for r in results] == [0, 1, 0, 1]
    assert all(r.ok for r in results)


def test_the_broadcast_carries_the_full_request():
    mgr = _mgr(1)

    def broadcast_and_answer(cmd, **kw):
        mgr.sent.append((cmd, kw))
        _answer_after(mgr, 0.01, 0, _tp_body(kw["request_id"], results=[_tp(0, 1)]))

    mgr.broadcast_utility_command = broadcast_and_answer
    mgr.collective_rpc("meth", args=(1, 2), kwargs={"k": "v"}, barrier=True, timeout=9)

    cmd, kw = mgr.sent[0]
    assert cmd == COLLECTIVE_RPC_CMD
    assert kw["method"] == "meth"
    assert kw["args"] == (1, 2)
    assert kw["kwargs"] == {"k": "v"}
    assert kw["barrier"] is True
    assert kw["timeout"] == engine_budget(9)
    assert time.time() < kw["deadline"] <= time.time() + 9
    assert kw["request_id"]


def _syncing_mgr(engines):
    """The real `broadcast_utility_command_sync` and `broadcast_utility_command`; what
    each engine was sent is recorded and ``answer`` replies for it."""
    mgr = _mgr(engines)
    del mgr.broadcast_utility_command  # drop _mgr's recording stub
    mgr.pp_size = 1
    sent = []
    mgr.answers = threading.Event()  # set: the engines answer at once

    def answer(dp_rank, body):
        mgr._route_utility_response(
            dp_rank, {"cmd": body["cmd"], "request_id": body["request_id"], "result": 1}
        )

    def send(dp_rank, payload, copy=False):
        body = pickle.loads(payload)[1]
        sent.append((dp_rank, body))
        threading.Thread(
            target=lambda: (mgr.answers.wait(10), answer(dp_rank, body)), daemon=True
        ).start()

    mgr._send_control = send
    return mgr, sent


def test_a_dp_sync_command_goes_to_every_engine_with_its_request_id_and_deadline():
    mgr, sent = _syncing_mgr(3)
    mgr.answers.set()

    replies = mgr.broadcast_utility_command_sync("recapture", dp_sync=True, timeout=5)

    assert len(replies) == 3 and [rank for rank, _ in sent] == [0, 1, 2]
    assert len({body["request_id"] for _, body in sent}) == 1
    assert all(body["dp_sync"] is True and body["deadline"] for _, body in sent)


def test_a_dp_sync_command_cannot_be_sent_without_the_round_trip_that_serializes_it():
    mgr = _mgr(2)
    del mgr.broadcast_utility_command

    with pytest.raises(ValueError, match="broadcast_utility_command_sync"):
        mgr.broadcast_utility_command("recapture", dp_sync=True)


def test_a_second_dp_sync_command_waits_for_the_first_to_end():
    mgr, sent = _syncing_mgr(2)
    results = {}

    def send(name):
        results[name] = mgr.broadcast_utility_command_sync(
            "recapture", dp_sync=True, timeout=10
        )

    first = threading.Thread(target=send, args=("a",))
    first.start()
    deadline = time.monotonic() + 5
    while len(sent) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    second = threading.Thread(target=send, args=("b",))
    second.start()
    time.sleep(0.3)

    assert len(sent) == 2, "the second has not been sent: the first holds the lock"
    mgr.answers.set()
    first.join(10)
    second.join(10)
    assert not first.is_alive() and not second.is_alive()
    assert len(sent) == 4 and sent[0][1]["request_id"] != sent[2][1]["request_id"]
    assert sent[1][1]["request_id"] == sent[0][1]["request_id"]


def test_a_dp_sync_command_that_timed_out_frees_the_lock_for_the_next():
    mgr, sent = _syncing_mgr(2)

    with pytest.raises(TimeoutError):
        mgr.broadcast_utility_command_sync("recapture", dp_sync=True, timeout=0.3)
    mgr.answers.set()
    replies = mgr.broadcast_utility_command_sync("recapture", dp_sync=True, timeout=5)

    assert len(replies) == 2 and len(sent) == 4


def test_a_plain_utility_command_does_not_take_the_dp_sync_lock():
    mgr, _ = _syncing_mgr(2)
    mgr.answers.set()

    with mgr._group_command_lock:  # a dp_sync command is in flight
        replies = mgr.broadcast_utility_command_sync("clear_kv_cache", timeout=5)

    assert len(replies) == 2


def test_a_silent_dp_engine_yields_a_placeholder_not_a_short_list():
    """A short list would make the caller attribute results to the wrong rank."""
    mgr = _mgr(2)
    # Only DP 0 ever answers, inside the broadcast, so only DP 1 is waited on.
    mgr.broadcast_utility_command = _answering(
        mgr, [_tp_body(None, results=[_tp(0, "ok")])], ranks=[0]
    )
    results = mgr.collective_rpc("m", timeout=0.4)

    assert len(results) == 2
    assert results[0].ok and results[0].value == "ok"
    assert not results[1].ok
    assert "DP rank 1" in results[1].error and not results[1].engine_stopped


def test_a_silent_dp_engine_fails_every_one_of_its_tp_ranks():
    """One placeholder for a whole engine left the list DP x TP short, so every
    position after it named the wrong rank -- and under TP>1 nothing said which
    of that engine's ranks had not been reached."""
    mgr = _mgr(2, tp=2)
    # Only DP 0 ever answers, inside the broadcast, so only DP 1 is waited on.
    mgr.broadcast_utility_command = _answering(
        mgr, [_tp_body(None, results=[_tp(0, "a"), _tp(1, "b")])], ranks=[0]
    )
    results = mgr.collective_rpc("m", timeout=0.4)

    assert len(results) == 4, "one result per DP x TP rank, answered or not"
    assert [r.tp_rank for r in results] == [0, 1, 0, 1]
    assert [r.ok for r in results] == [True, True, False, False]
    assert all("DP rank 1" in r.error for r in results[2:])


def _held_past_the_deadline(broadcast, seconds):
    """*broadcast*, after which the caller is held *seconds* before it
    collects, as a busy host can hold it: the replies are already queued."""

    def held(cmd, **kw):
        broadcast(cmd, **kw)
        time.sleep(seconds)

    return held


def test_a_reply_that_arrived_by_the_deadline_is_taken_after_it():
    """A reply queued before the deadline answered the call; reporting its DP
    rank as silent because the caller got to it late was a false failure."""
    mgr = _mgr(2)
    answers = [_tp_body(None, results=[_tp(0, v)]) for v in ("a", "b")]
    mgr.broadcast_utility_command = _held_past_the_deadline(
        _answering(mgr, answers), 0.3
    )
    results = mgr.collective_rpc("m", timeout=0.1)

    assert [r.ok for r in results] == [True, True]
    assert [r.value for r in results] == ["a", "b"]


def test_sync_takes_a_reply_that_arrived_by_the_deadline_after_it():
    mgr = _mgr(1)

    def broadcast(cmd, **kw):
        mgr.sent.append((cmd, kw))
        mgr._route_utility_response(
            0,
            {"cmd": "release_memory", "result": "mine", "request_id": kw["request_id"]},
        )

    mgr.broadcast_utility_command = _held_past_the_deadline(broadcast, 0.3)
    (reply,) = mgr.broadcast_utility_command_sync("release_memory", timeout=0.1)
    assert reply["result"] == "mine"


def test_a_later_pp_phase_is_not_sent_once_the_deadline_has_passed():
    """The head answered, but the caller reached its reply past the deadline:
    sending the later stages a command with no time left to answer would let
    them act on it while this call reports a timeout."""
    mgr = _mgr(2)
    mgr.pp_size = 2
    phases = []

    def broadcast(cmd, **kw):
        phases.append(list(kw["_ranks"]))
        for dp_rank in kw["_ranks"]:
            mgr._route_utility_response(
                dp_rank, {"cmd": cmd, "result": True, "request_id": kw["request_id"]}
            )

    mgr.broadcast_utility_command = _held_past_the_deadline(broadcast, 0.3)
    with pytest.raises(TimeoutError, match=r"DP rank\(s\) \[1\]"):
        mgr.broadcast_utility_command_sync("pause_generation", timeout=0.1)
    assert phases == [[0]], "only the head may have been sent the command"


def test_an_engine_level_error_fails_every_tp_rank_of_that_engine():
    mgr = _mgr(1, tp=2)

    def broadcast_and_answer(cmd, **kw):
        _answer_after(
            mgr, 0.01, 0, _tp_body(kw["request_id"], error="RuntimeError: shm gone")
        )

    mgr.broadcast_utility_command = broadcast_and_answer
    results = mgr.collective_rpc("m", timeout=WAIT_S)

    assert [r.tp_rank for r in results] == [0, 1]
    assert not any(r.ok for r in results)
    assert all(r.error == "RuntimeError: shm gone" for r in results)


def test_worker_failures_arrive_as_failures_not_exceptions():
    mgr = _mgr(1)

    def broadcast_and_answer(cmd, **kw):
        _answer_after(
            mgr,
            0.01,
            0,
            _tp_body(
                kw["request_id"],
                results=[_tp(0, "fine"), _tp(1, error="ValueError: boom")],
            ),
        )

    mgr.broadcast_utility_command = broadcast_and_answer
    results = mgr.collective_rpc("m", timeout=WAIT_S)

    assert results[0].ok
    assert not results[1].ok
    assert results[1].error == "ValueError: boom"


def test_a_duplicate_dp_reply_is_ignored():
    mgr = _mgr(1)

    def broadcast_and_answer(cmd, **kw):
        rid = kw["request_id"]
        _answer_after(
            mgr,
            0.01,
            0,
            _tp_body(rid, results=[_tp(0, "first")]),
            _tp_body(rid, results=[_tp(0, "second")]),
        )

    mgr.broadcast_utility_command = broadcast_and_answer
    results = mgr.collective_rpc("m", timeout=WAIT_S)
    assert [r.value for r in results] == ["first"]


def test_two_overlapping_calls_keep_their_own_replies():
    """The bug the router exists to close."""
    mgr = _mgr(1)
    ids = []

    def capture(cmd, **kw):
        ids.append(kw["request_id"])

    mgr.broadcast_utility_command = capture

    done = {}

    def caller(tag):
        def run():
            done[tag] = mgr.collective_rpc("m", timeout=WAIT_S)

        return run

    t1 = threading.Thread(target=caller("a"), daemon=True)
    t1.start()
    wait_until(lambda: ids, "the first call's broadcast")
    first_id = ids[0]

    t2 = threading.Thread(target=caller("b"), daemon=True)
    t2.start()
    wait_until(lambda: len(ids) == 2, "the second call's broadcast")
    second_id = ids[1]

    # Answer in the opposite order to the calls.
    mgr._route_utility_response(0, _tp_body(second_id, results=[_tp(0, "for-b")]))
    mgr._route_utility_response(0, _tp_body(first_id, results=[_tp(0, "for-a")]))
    t1.join(timeout=WAIT_S)
    t2.join(timeout=WAIT_S)

    assert done["a"][0].value == "for-a"
    assert done["b"][0].value == "for-b"


def test_the_id_is_released_so_it_can_be_reused_serially():
    mgr = _mgr(1)

    def broadcast_and_answer(cmd, **kw):
        _answer_after(mgr, 0.01, 0, _tp_body(kw["request_id"], results=[_tp(0, "v")]))

    mgr.broadcast_utility_command = broadcast_and_answer
    for _ in range(3):
        assert mgr.collective_rpc("m", timeout=WAIT_S)[0].value == "v"
    assert mgr._rpc_router.in_flight() == 0, "a completed call must not leak its slot"


def test_results_are_rpcresult_instances():
    """RpcResult is the public return contract for .ok/.value/.error."""
    mgr = _mgr(1)

    def broadcast_and_answer(cmd, **kw):
        _answer_after(mgr, 0.01, 0, _tp_body(kw["request_id"], results=[_tp(0, "v")]))

    mgr.broadcast_utility_command = broadcast_and_answer
    (result,) = mgr.collective_rpc("m", timeout=WAIT_S)
    assert isinstance(result, RpcResult)
    assert result.ok and result.value == "v"


# ── engines that are not DP ranks ──────────────────────────────────────────


def test_pipeline_stages_are_refused_rather_than_reported_as_dp_ranks():
    """Under PP there is one engine per stage, each holding a slice of the
    layers. Their replies came back labelled DP 0, DP 1, ..., with nothing to
    say which stage a result was from."""
    mgr = _mgr(2)
    mgr.pp_size = 2
    with pytest.raises(NotImplementedError, match="pipeline stages"):
        mgr.collective_rpc("m", timeout=1)
    assert mgr.sent == [], "nothing may be broadcast for a refused call"


def test_prefill_and_decode_engines_are_refused_too():
    mgr = _mgr(2, cls=DisaggCoreManager)
    with pytest.raises(NotImplementedError, match="prefill and decode"):
        mgr.collective_rpc("m", timeout=1)
    assert mgr.sent == []


@pytest.mark.parametrize("timeout", [float("nan"), float("inf")])
def test_a_timeout_no_deadline_can_be_built_from_is_refused(timeout):
    """remaining <= 0 is never true of NaN, so the call polled forever for an
    engine that did not answer."""
    mgr = _mgr(2)
    with pytest.raises(ValueError, match="finite"):
        mgr.collective_rpc("m", timeout=timeout)
    assert mgr.sent == [], "nothing may be broadcast for a refused call"


# ── the synchronous utility path ───────────────────────────────────────────


def _answering(mgr, replies, ranks=None):
    """A broadcast whose engines answer with *replies*, each stamped with the
    request id it was sent, as EngineUtilityHandler does."""

    def broadcast(cmd, **kw):
        mgr.sent.append((cmd, kw))
        for dp_rank, body in zip(ranks or range(len(replies)), replies):
            mgr._route_utility_response(
                dp_rank, {**body, "request_id": kw["request_id"]}
            )

    return broadcast


def _bodies(responses):
    return [{k: v for k, v in r.items() if k != "request_id"} for r in responses]


def test_sync_refuses_a_fire_and_forget_command_up_front():
    """abort_request never answers. Waiting on it used to cost the full timeout;
    making it answer instead left replies nobody asked for on the shared queue,
    for the next synchronous caller to take as its own."""
    mgr = _mgr(1)
    with pytest.raises(ValueError, match="fire-and-forget"):
        mgr.broadcast_utility_command_sync("abort_request", req_id="r")
    assert mgr.sent == [], "nothing may be sent for a call that cannot complete"


@pytest.mark.parametrize("request_id", [None, "forged-id"])
def test_weight_broadcast_cannot_bypass_its_finish_or_abort_owner(request_id):
    mgr = _mgr(1)
    kwargs = {"is_last": False}
    if request_id is not None:
        kwargs["request_id"] = request_id
    with pytest.raises(ValueError, match="cannot be sent directly"):
        CoreManager.broadcast_utility_command(mgr, "update_weights_shm", **kwargs)
    assert mgr.sent == []


@pytest.mark.parametrize(
    ("send", "refusal"),
    [
        pytest.param(
            lambda mgr: CoreManager.broadcast_utility_command(
                mgr, "finish_weight_sync"
            ),
            "cannot be sent directly",
            id="broadcast a finish",
        ),
        pytest.param(
            lambda mgr: CoreManager.broadcast_utility_command(
                mgr, "discard_failed_weight_sync"
            ),
            "cannot be sent directly",
            id="broadcast an abort",
        ),
        pytest.param(
            lambda mgr: mgr.broadcast_utility_command_sync(
                "finish_weight_sync", completed_request_id="forged"
            ),
            "commits a weight sync",
            id="wait on a finish",
        ),
        pytest.param(
            lambda mgr: mgr.broadcast_utility_command_sync(
                "discard_failed_weight_sync"
            ),
            "aborts the weight sync in flight",
            id="wait on an abort outside its session",
        ),
        pytest.param(
            lambda mgr: mgr.send_utility_command("finish_weight_sync"),
            "cannot be sent directly",
            id="send a finish",
        ),
        pytest.param(
            lambda mgr: mgr.send_utility_command("update_weights", dp_rank=0),
            "cannot be sent directly",
            id="send an update to one rank",
        ),
    ],
)
def test_no_caller_can_finish_or_abort_a_sync_it_does_not_own(send, refusal):
    """A finish lifts the fence on every engine, so one from anything but the
    sync it commits could serve a model that was only partly written. An abort
    from outside could land between another caller's buckets."""
    mgr = _mgr(2)
    mgr.broadcast_utility_command = _answering(mgr, [{"result": True}] * 2)
    with pytest.raises(ValueError, match=refusal):
        send(mgr)
    assert mgr.sent == []


def test_the_session_that_owns_a_sync_can_still_abort_it():
    """The bucket senders abandon a sync from inside their own session, and
    nothing more of that sync can follow."""
    mgr = _mgr(2)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "discard_failed_weight_sync", "result": True}] * 2
    )
    with mgr.weight_sync_session():
        mgr.broadcast_utility_command_sync(
            "discard_failed_weight_sync", timeout=5, failed_cmd="update_weights_shm"
        )
        with pytest.raises(RuntimeError, match="already failed"):
            mgr.broadcast_utility_command_sync("update_weights_shm", is_last=True)
    assert [cmd for cmd, _ in mgr.sent] == ["discard_failed_weight_sync"]


def test_a_failed_session_sends_none_of_the_rest_of_its_sync():
    """The caller swallowed the failed bucket's RuntimeError and went on, and
    the last bucket then committed the sync as though the failed one landed."""
    mgr = _mgr(1)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "update_weights_shm", "error": "RuntimeError: boom"}]
    )
    with mgr.weight_sync_session():
        with pytest.raises(RuntimeError, match="boom"):
            mgr.broadcast_utility_command_sync("update_weights_shm", is_last=False)
        mgr.broadcast_utility_command = _answering(
            mgr, [{"cmd": "update_weights_shm", "result": 1}]
        )
        with pytest.raises(RuntimeError, match="already failed"):
            mgr.broadcast_utility_command_sync("update_weights_shm", is_last=True)
    assert [cmd for cmd, _ in mgr.sent] == [
        "update_weights_shm",
        "discard_failed_weight_sync",
    ]

    # A new session is a new sync, and that one can complete.
    with mgr.weight_sync_session():
        mgr.broadcast_utility_command_sync("update_weights_shm", is_last=True)
    assert mgr.sent[-1][0] == "finish_weight_sync"


def test_a_sync_keeps_one_id_from_its_first_bucket_to_its_finish():
    """The id is all that tells the engines where a sync starts."""
    mgr = _mgr(1)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "update_weights_shm", "result": 1}]
    )
    with mgr.weight_sync_session():
        mgr.broadcast_utility_command_sync("update_weights_shm", is_last=False)
        mgr.broadcast_utility_command_sync("update_weights_shm", is_last=True)
        mgr.broadcast_utility_command_sync("update_weights_shm", is_last=True)
    mgr.broadcast_utility_command_sync("update_weights", named_tensors=[])

    # bucket, bucket, finish | the session's next sync: bucket, finish |
    # outside any session: update, finish
    ids = [kw["sync_id"] for _, kw in mgr.sent]
    assert len(ids) == 7
    assert ids[0] == ids[1] == ids[2]
    assert ids[3] == ids[4] != ids[0]
    assert ids[5] == ids[6] not in (ids[0], ids[3])


def test_sync_raises_the_cause_when_an_engine_reports_an_error():
    mgr = _mgr(2)
    mgr.broadcast_utility_command = _answering(
        mgr,
        [
            {"cmd": "update_weights", "result": 3},
            {"cmd": "update_weights", "error": "RuntimeError: loader rejected"},
        ],
    )
    with pytest.raises(RuntimeError, match="1 of 2 engine.*loader rejected"):
        mgr.broadcast_utility_command_sync("update_weights", named_tensors=[])
    assert _discarded(mgr) == [0, 1]


def test_sync_says_once_what_every_engine_says_alike():
    mgr = _mgr(2)
    refused = {"cmd": "update_weights", "error": "RuntimeError: loader rejected"}
    mgr.broadcast_utility_command = _answering(mgr, [refused, refused])
    with pytest.raises(RuntimeError, match="2 of 2 engine") as raised:
        mgr.broadcast_utility_command_sync("update_weights", named_tensors=[])
    assert str(raised.value).count("loader rejected") == 1


def test_a_timeout_cleans_update_scratch_on_every_dp_engine_too():
    mgr = _mgr(2)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "update_weights_ipc", "result": 3}], ranks=[0]
    )
    with pytest.raises(TimeoutError, match=r"DP rank\(s\) \[1\]"):
        mgr.broadcast_utility_command_sync("update_weights_ipc", timeout=0.2)
    assert _discarded(mgr) == [0, 1]


def test_an_update_whose_send_fails_partway_is_discarded_where_it_landed():
    """Rank 0 took the update before rank 1's socket failed, and the raise left
    the call before any cleanup ran, so rank 0 stayed fenced on a sync nothing
    would finish or abort. Rank 2 still hears the abort: one failed send must
    not keep the rest from it."""
    mgr = _mgr(3)
    del mgr.broadcast_utility_command  # the real fan-out, so it can fail partway
    record = mgr._send_control

    def send(dp_rank, payload, copy=False):
        if dp_rank == 1:
            raise zmq.ZMQError(zmq.EHOSTUNREACH)
        record(dp_rank, payload, copy)

    mgr._send_control = send
    with pytest.raises(zmq.ZMQError):
        mgr.broadcast_utility_command_sync(
            "update_weights", named_tensors=[], timeout=5
        )

    assert [(cmd, kw["dp_rank"]) for cmd, kw in mgr.sent] == [
        ("update_weights", 0),
        ("discard_failed_weight_sync", 0),
        ("discard_failed_weight_sync", 2),
    ]


def test_a_complete_weight_sync_finishes_only_after_every_dp_engine_succeeds():
    mgr = _mgr(2)
    mgr.broadcast_utility_command = _answering(
        mgr,
        [
            {"cmd": "update_weights_ipc", "result": 3},
            {"cmd": "update_weights_ipc", "result": 3},
        ],
    )

    mgr.broadcast_utility_command_sync("update_weights_ipc", timeout=5, is_last=True)

    assert [cmd for cmd, _ in mgr.sent] == [
        "update_weights_ipc",
        "finish_weight_sync",
    ]
    assert mgr.sent[1][1]["timeout"] == engine_budget(30.0)
    # The engines commit only the update this names.
    assert mgr.sent[1][1]["completed_request_id"] == mgr.sent[0][1]["request_id"]


def test_a_weight_stream_is_finished_like_any_other_sync():
    mgr = _mgr(1)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "receive_weights_rdma", "result": 435}]
    )

    mgr.broadcast_utility_command_sync(
        "receive_weights_rdma", timeout=5, group_name="g", version=1
    )

    assert [cmd for cmd, _ in mgr.sent] == [
        "receive_weights_rdma",
        "finish_weight_sync",
    ]


def test_a_weight_stream_that_outlasts_its_caller_is_unknown_not_discarded():
    """The engine still waits for its runners to decide the stream; a discard
    reached it once they had written it, and fenced it over a version the
    caller had been told failed."""
    mgr = _mgr(1)
    mgr.broadcast_utility_command = _answering(mgr, [], ranks=[])

    with pytest.raises(TimeoutError, match="unknown"):
        mgr.broadcast_utility_command_sync(
            "receive_weights_rdma", timeout=0.2, group_name="g", version=1
        )

    assert _discarded(mgr) == []


def test_a_nonfinal_bucket_stays_fenced_for_the_rest_of_its_sync():
    mgr = _mgr(2)
    mgr.broadcast_utility_command = _answering(
        mgr,
        [
            {"cmd": "update_weights_shm", "result": 3},
            {"cmd": "update_weights_shm", "result": 3},
        ],
    )

    with mgr.weight_sync_session():
        mgr.broadcast_utility_command_sync(
            "update_weights_shm", timeout=5, is_last=False
        )

    assert [cmd for cmd, _ in mgr.sent] == ["update_weights_shm"]


def test_a_raw_nonfinal_bucket_requires_an_owned_session():
    mgr = _mgr(1)
    with pytest.raises(ValueError, match="weight_sync_session"):
        mgr.broadcast_utility_command_sync("update_weights_ipc", is_last=False)
    assert mgr.sent == []


def test_weight_sync_abort_claim_is_once_per_outer_session():
    mgr = _mgr(1)

    with mgr.weight_sync_session():
        assert mgr.claim_weight_sync_abort()
        with mgr.weight_sync_session():
            assert not mgr.claim_weight_sync_abort()

    with mgr.weight_sync_session():
        assert mgr.claim_weight_sync_abort()


def test_overlapping_weight_sync_sessions_cannot_interleave_their_buckets():
    mgr = _mgr(1)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "update_weights_shm", "result": 1}]
    )
    first_bucket_done = threading.Event()
    finish_first = threading.Event()
    second_done = threading.Event()

    def first_sync():
        with mgr.weight_sync_session():
            mgr.broadcast_utility_command_sync("update_weights_shm", is_last=False)
            first_bucket_done.set()
            assert finish_first.wait(timeout=WAIT_S)
            mgr.broadcast_utility_command_sync("update_weights_shm", is_last=True)

    def second_sync():
        assert first_bucket_done.wait(timeout=WAIT_S)
        mgr.broadcast_utility_command_sync("update_weights", named_tensors=[])
        second_done.set()

    first = threading.Thread(target=first_sync)
    second = threading.Thread(target=second_sync)
    first.start()
    second.start()
    assert first_bucket_done.wait(timeout=WAIT_S)
    time.sleep(0.05)
    assert not second_done.is_set(), "the second session entered between A's buckets"
    finish_first.set()
    first.join(timeout=WAIT_S)
    second.join(timeout=WAIT_S)
    assert not first.is_alive() and not second.is_alive()

    assert [cmd for cmd, _ in mgr.sent] == [
        "update_weights_shm",
        "update_weights_shm",
        "finish_weight_sync",
        "update_weights",
        "finish_weight_sync",
    ]


def test_no_argument_lets_an_update_skip_another_sessions_lock():
    """`_weight_sync_locked=True` was a public parameter that skipped the lock,
    so any caller could commit an update between another session's buckets."""
    mgr = _mgr(1)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "update_weights_shm", "result": 1}]
    )
    with mgr.weight_sync_session():
        mgr.broadcast_utility_command_sync("update_weights_shm", is_last=False)
        intruder = threading.Thread(
            target=mgr.broadcast_utility_command_sync,
            args=("update_weights_shm",),
            kwargs={"is_last": True, "_weight_sync_locked": True},
        )
        intruder.start()
        intruder.join(timeout=0.2)
        assert intruder.is_alive(), "an update ran between the session's buckets"
        mgr.broadcast_utility_command_sync("update_weights_shm", is_last=True)
    intruder.join(timeout=WAIT_S)
    assert not intruder.is_alive()

    assert [cmd for cmd, _ in mgr.sent] == [
        "update_weights_shm",
        "update_weights_shm",
        "finish_weight_sync",
        "update_weights_shm",
        "finish_weight_sync",
    ]


def test_sync_still_returns_every_reply_when_all_succeed():
    mgr = _mgr(2)
    replies = [{"cmd": "clear_kv_cache", "result": True}] * 2
    mgr.broadcast_utility_command = _answering(mgr, replies)
    assert _bodies(mgr.broadcast_utility_command_sync("clear_kv_cache")) == replies


def test_sync_takes_only_replies_carrying_its_own_id():
    """Replies were taken by position off one shared queue, so a stray one --
    a fire-and-forget clear_kv_cache's answer, or a call's that gave up --
    became the next caller's, and every later reply shifted by one."""
    mgr = _mgr(1)

    def broadcast(cmd, **kw):
        mgr.sent.append((cmd, kw))
        mgr._route_utility_response(0, {"cmd": "clear_kv_cache", "result": True})
        mgr._route_utility_response(
            0, {"cmd": "update_weights", "request_id": "an-earlier-call", "error": "x"}
        )
        mgr._route_utility_response(
            0,
            {"cmd": "release_memory", "result": "mine", "request_id": kw["request_id"]},
        )

    mgr.broadcast_utility_command = broadcast
    (reply,) = mgr.broadcast_utility_command_sync("release_memory", timeout=5)
    assert reply["result"] == "mine"


def test_a_late_error_from_a_call_that_gave_up_does_not_fail_the_next():
    mgr = _mgr(1)
    first = {}

    def silent(cmd, **kw):
        first.update(kw)

    mgr.broadcast_utility_command = silent
    with pytest.raises(TimeoutError):
        mgr.broadcast_utility_command_sync("update_weights_shm", timeout=0.2)

    mgr._route_utility_response(
        0,
        {
            "cmd": "update_weights_shm",
            "request_id": first["request_id"],
            "error": "late",
        },
    )
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "clear_kv_cache", "result": 1}]
    )
    assert _bodies(mgr.broadcast_utility_command_sync("clear_kv_cache", timeout=5)) == [
        {"cmd": "clear_kv_cache", "result": 1}
    ]


def test_sync_names_the_engines_that_did_not_answer():
    mgr = _mgr(3)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "clear_kv_cache", "result": 1}], ranks=[1]
    )
    with pytest.raises(TimeoutError, match=r"DP rank\(s\) \[0, 2\]"):
        mgr.broadcast_utility_command_sync("clear_kv_cache", timeout=0.3)


def test_sync_returns_replies_in_dp_order():
    mgr = _mgr(2)
    mgr.broadcast_utility_command = _answering(
        mgr,
        [
            {"cmd": "clear_kv_cache", "result": "dp1"},
            {"cmd": "clear_kv_cache", "result": "dp0"},
        ],
        ranks=[1, 0],
    )
    replies = mgr.broadcast_utility_command_sync("clear_kv_cache", timeout=5)
    assert [r["result"] for r in replies] == ["dp0", "dp1"]


def test_engines_get_an_absolute_deadline_inside_their_callers():
    """The engine's per-rank account of a timeout arrived as the caller gave
    up, so it was dropped and the caller learned only that it had waited."""
    mgr = _mgr(1)
    mgr.broadcast_utility_command = _answering(
        mgr, [{"cmd": "clear_kv_cache", "result": 1}]
    )
    mgr.broadcast_utility_command_sync("clear_kv_cache", timeout=60)
    ((_, kw),) = mgr.sent
    assert 0 < kw["timeout"] < 60
    assert time.time() < kw["deadline"] <= time.time() + 60
