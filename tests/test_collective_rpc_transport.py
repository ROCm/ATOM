# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The generic collective-RPC transport in ``AsyncIOProc``.

Every failure mode here is a *hang* in the pre-existing code, not an exception:

- ``busy_loop`` forwards a worker return only ``if out is not None``, and
  ``call_func(wait_out=True)`` blocks on an untimed ``outputs_queue.get()``, so
  a method returning ``None`` strands its caller.
- ``getattr(runner, name, None)`` skips an unknown method silently, so a typo
  produces the same strand rather than an error.
- an unpicklable return kills the socket sender thread, which strands every
  later caller too.

So these tests assert that the generic path *always answers*, and that the
pre-existing non-payload path is left bit-for-bit alone.
"""

import pickle
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.model_engine.collective_rpc import (
    COLLECTIVE_RPC_METHODS,
    WeightReloadRefused,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    import atom.model_engine.async_proc as async_proc_module
    from atom.model_engine.async_proc import (
        AsyncIOProc,
        AsyncIOProcManager,
        RpcPayload,
        RpcResult,
    )


# ── helpers ────────────────────────────────────────────────────────────────


def test_worker_death_reports_failure_before_blocking_cleanup(monkeypatch):
    mgr = object.__new__(AsyncIOProcManager)
    proc = SimpleNamespace(
        sentinel=17, name="ModelRunner0", exitcode=1, join=lambda timeout: None
    )
    mgr.procs = [proc]
    mgr._dead_ranks = {}
    mgr.runner_label = mgr.label = "test"
    calls = []
    mgr.on_worker_failure = lambda: calls.append("notify")
    mgr.exit = lambda: calls.append("cleanup")
    targets = []
    monkeypatch.setattr(
        async_proc_module,
        "Thread",
        lambda **kw: SimpleNamespace(start=lambda: targets.append(kw["target"])),
    )
    monkeypatch.setattr(
        async_proc_module.multiprocessing.connection,
        "wait",
        lambda sentinels, timeout=None: [17],
    )
    mgr.monitor_procs()
    targets[0]()
    assert calls == ["notify", "cleanup"]
    assert mgr._dead_ranks == {0: 1}


def test_expected_worker_shutdown_does_not_report_failure(monkeypatch):
    mgr = object.__new__(AsyncIOProcManager)
    mgr.procs = [SimpleNamespace(sentinel=17)]
    mgr.runner_label = "test"
    targets = []
    monkeypatch.setattr(
        async_proc_module,
        "Thread",
        lambda **kw: SimpleNamespace(start=lambda: targets.append(kw["target"])),
    )
    monkeypatch.setattr(
        async_proc_module.multiprocessing.connection,
        "wait",
        lambda sentinels, timeout=None: [17],
    )
    mgr.monitor_procs()
    mgr.keep_monitoring = False
    targets[0]()  # Must return without notifying or running failure cleanup.


class _Runner:
    """Stand-in for a ModelRunner: one method per outcome under test."""

    def returns_none(self):
        return None

    def returns_value(self, a, b=0):
        return a + b

    def raises(self):
        raise ValueError("boom")


class _Barrier:
    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1


def _proc(
    rank: int = 0, *, runners=None, barrier=None, primary_out=True, rpc_channel=True
):
    """An ``AsyncIOProc`` with only the attributes the dispatch path reads.

    ``__init__`` spawns threads and then calls ``busy_loop`` forever, so it
    cannot be used here; the dispatch logic is what is under test.
    """
    proc = object.__new__(AsyncIOProc)
    proc.label = f"test-rank-{rank}"
    proc.rank = rank
    proc.runners = [_Runner()] if runners is None else runners
    proc.all_ranks_barrier = barrier
    proc.io_addrs = (None, "ipc:///tmp/fake" if primary_out else None)
    proc.io_queues = (queue.Queue(), queue.Queue())
    proc.kv_queue = None
    proc.rpc_queue = queue.Queue() if rpc_channel else None
    return proc


def _drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def _drive(proc, calls):
    """Run ``busy_loop`` over a fixed script of ``(func_name, args)`` calls.

    A trailing ``exit`` breaks the loop, which is how the real worker stops.
    Returns ``(primary_replies, rpc_replies)``.
    """
    script = list(calls) + [("exit", [])]
    it = iter(script)
    proc.get_func = lambda: next(it)
    proc.busy_loop()
    rpc = _drain(proc.rpc_queue) if proc.rpc_queue is not None else []
    return _drain(proc.io_queues[1]), rpc


# ── the three hangs ────────────────────────────────────────────────────────


def test_a_none_return_still_answers():
    """The original deadlock: `if out is not None` drops the only reply."""
    proc = _proc()
    payload = RpcPayload(request_id="r1")
    out = proc._run_generic_rpc(proc.runners[0], "returns_none", (), {}, payload)

    assert isinstance(out, RpcResult)
    assert out.ok, out.error
    assert out.value is None
    assert out.request_id == "r1"
    assert out.tp_rank == 0

    # And it must actually reach the reply channel, not be filtered on the way.
    primary, rpc = _drive(_proc(), [("returns_none", [payload])])
    assert rpc == [out]
    assert primary == [], "generic replies belong on the per-rank channel"


def test_an_unknown_method_is_an_error_not_a_silent_skip():
    proc = _proc()
    out = proc._run_generic_rpc(
        proc.runners[0], "no_such_method", (), {}, RpcPayload(request_id="r2")
    )
    assert not out.ok
    assert "no_such_method" in out.error
    assert "_Runner" in out.error

    # The strand this replaces: the non-payload path still skips silently, so
    # nothing is queued and a wait_out caller would block.
    assert _drive(_proc(), [("no_such_method", [])]) == ([], [])


def test_a_name_that_cannot_be_looked_up_is_an_error_not_a_dead_worker():
    """getattr's default covers AttributeError only. A non-string name raised
    TypeError outside every handler, and the worker's loop ended with it."""
    first = RpcPayload(request_id="r9")
    second = RpcPayload(request_id="r10", args=(1,))
    _, rpc = _drive(_proc(), [(123, [first]), ("returns_value", [second])])

    assert [r.request_id for r in rpc] == ["r9", "r10"]
    assert not rpc[0].ok and "TypeError" in rpc[0].error
    assert rpc[1].ok and rpc[1].value == 1, "the loop must keep serving"


class _BrokenBarrier:
    def wait(self):
        raise threading.BrokenBarrierError


def test_a_broken_barrier_is_answered_not_raised():
    """The manager breaks the barrier when a rank dies. A survivor has to
    answer with that rather than die of it, and keep serving."""
    first = RpcPayload(request_id="w1", args=(1,), barrier=True)
    second = RpcPayload(request_id="w2", args=(2,))
    proc = _proc(barrier=_BrokenBarrier())
    _, rpc = _drive(proc, [("returns_value", [first]), ("returns_value", [second])])

    assert [r.request_id for r in rpc] == ["w1", "w2"]
    assert not rpc[0].ok and "barrier broke" in rpc[0].error
    assert rpc[1].ok and rpc[1].value == 2


def test_aborting_the_real_barrier_releases_a_blocked_party():
    """What the worker's except clause relies on: the manager's abort wakes a
    party blocked in the same multiprocessing barrier, with the threading
    exception type."""
    import multiprocessing

    barrier = multiprocessing.get_context("spawn").Barrier(2)
    raised = []

    def party():
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            raised.append(True)

    waiter = threading.Thread(target=party, daemon=True)
    waiter.start()
    time.sleep(0.2)  # let it block; an abort before the wait also raises
    barrier.abort()
    waiter.join(timeout=5)

    assert raised == [True]
    assert barrier.broken


def test_a_raising_target_is_reported_not_propagated():
    proc = _proc()
    out = proc._run_generic_rpc(
        proc.runners[0], "raises", (), {}, RpcPayload(request_id="r3")
    )
    assert not out.ok
    assert out.error == "ValueError: boom"
    assert out.value is None


def test_an_unpicklable_result_becomes_an_error():
    """The sender serializes once and replaces a bad value without dying."""
    proc = _proc()
    request_id, body = proc._serialize_rpc_result(RpcResult("r4", 0, value=lambda x: x))
    wire = pickle.loads(body)
    assert request_id == b"r4"
    assert not wire.ok
    assert "unpicklable" in wire.error


class _OnlyTheWorkerImports:
    pass


class _TaggedDict(dict):
    pass


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(_OnlyTheWorkerImports(), id="a class of the worker's"),
        pytest.param({"nested": [_OnlyTheWorkerImports()]}, id="one inside plain data"),
        pytest.param(_TaggedDict(a=1), id="a subclass of a builtin"),
        pytest.param(torch.zeros(2), id="a tensor"),
        pytest.param(lambda x: x, id="a function"),
    ],
)
def test_a_return_that_is_not_plain_data_is_refused_on_the_worker(value):
    """A reply is unpickled in EngineCore and again in the API server. A class
    only the worker imports ended the API server's output thread for that DP
    rank, and a CUDA tensor was rebuilt on its device in both processes, each
    with a HIP context of its own."""
    runner = SimpleNamespace(returns=lambda: value)
    out = _proc(runners=[runner])._run_generic_rpc(
        runner, "returns", (), {}, RpcPayload("not-plain")
    )
    assert not out.ok
    assert "not plain data" in out.error


class _NotWritten(WeightReloadRefused):
    pass


@pytest.mark.parametrize(
    ("exc", "refused"),
    [
        (WeightReloadRefused("MLA"), True),
        (_NotWritten("a subclass"), True),
        (RuntimeError("WeightReloadRefused: only the text"), False),
    ],
    ids=["refusal", "subclass", "lookalike-text"],
)
def test_a_refusal_before_writing_is_marked_on_the_reply(exc, refused):
    """The engine read the refusal off the error text, which a subclass's
    name changes and any message could imitate."""

    def raise_it():
        raise exc

    runner = SimpleNamespace(raise_it=raise_it)
    out = _proc(runners=[runner])._run_generic_rpc(
        runner, "raise_it", (), {}, RpcPayload("refused")
    )
    assert not out.ok
    assert out.refused_before_writing is refused


@pytest.mark.parametrize(
    "value",
    [None, True, 7, 2.5, "text", b"bytes", [1, (2, "x")], {"k": [1, {"n": None}]}],
)
def test_plain_data_crosses_as_it_was_returned(value):
    runner = SimpleNamespace(returns=lambda: value)
    out = _proc(runners=[runner])._run_generic_rpc(
        runner, "returns", (), {}, RpcPayload("plain")
    )
    assert out.ok, out.error
    assert out.value == value


# ── the payload contract ───────────────────────────────────────────────────


def test_args_and_kwargs_both_reach_the_target():
    proc = _proc()
    payload = RpcPayload(request_id="r5", args=(1,), kwargs={"b": 41})
    out = proc._run_generic_rpc(
        proc.runners[0], "returns_value", (1,), {"b": 41}, payload
    )
    assert out.ok, out.error
    assert out.value == 42

    # Through busy_loop, which is what unpacks the payload.
    _, rpc = _drive(_proc(), [("returns_value", [payload])])
    assert rpc[0].value == 42


def test_without_a_dedicated_channel_it_falls_back_rather_than_discards():
    """A manager that predates the per-rank channel still gets its reply."""
    proc = _proc(rpc_channel=False)
    primary, rpc = _drive(
        proc, [("returns_value", [RpcPayload("r5b", args=(2,), kwargs={"b": 3})])]
    )
    assert rpc == []
    assert [r.value for r in primary] == [5]


def test_kwargs_default_to_empty_when_omitted():
    payload = RpcPayload(request_id="r6")
    assert payload.call_kwargs() == {}
    assert payload.kwargs is None  # frozen dataclass: no mutable default


def test_the_barrier_is_driven_by_the_payload_not_the_name():
    """A generic RPC reusing the IPC buffers needs the barrier too, and its
    method name alone must not make an ordinary call wait."""
    barrier = _Barrier()
    proc = _proc(barrier=barrier)
    _drive(proc, [("returns_value", [RpcPayload("r7", args=(1,), barrier=True)])])
    assert barrier.waits == 1

    barrier = _Barrier()
    proc = _proc(barrier=barrier)
    _drive(proc, [("returns_value", [RpcPayload("r8", args=(1,), barrier=False)])])
    assert barrier.waits == 0


# ── the untouched path ─────────────────────────────────────────────────────


def test_a_lone_non_payload_arg_is_not_mistaken_for_a_payload():
    """Only an ``RpcPayload`` selects the generic path. A single ordinary
    argument -- which plenty of existing call sites send -- must not."""

    class _One:
        def takes_one(self, value):
            return {"got": value}

    proc = _proc(runners=[_One()])
    primary, rpc = _drive(proc, [("takes_one", ["plain-string"])])
    assert primary == [{"got": "plain-string"}]
    assert rpc == [], "an ordinary arg must not be routed as a generic reply"


def test_the_legacy_path_still_drops_none():
    """Deliberately unchanged: fixing it here would alter the semantics every
    existing ``call_func`` caller was written against."""
    proc = _proc()
    assert _drive(proc, [("returns_none", [])]) == ([], [])


@pytest.mark.parametrize("field", ["request_id", "tp_rank", "value", "error"])
def test_the_reply_carries_what_the_manager_needs_to_route(field):
    assert field in RpcResult.__dataclass_fields__


def test_both_protocol_types_survive_pickle():
    """They cross a ZMQ socket, so this is the wire format working at all."""
    payload = RpcPayload(request_id="r9", args=(1, "x"), kwargs={"k": 2}, barrier=True)
    assert pickle.loads(pickle.dumps(payload)) == payload

    result = RpcResult(request_id="r9", tp_rank=3, value={"a": 1})
    assert pickle.loads(pickle.dumps(result)) == result


# ── the manager side: one reply per rank ───────────────────────────────────


class _Alive:
    def is_alive(self):
        return True


class _Dead:
    def is_alive(self):
        return False


class _Closable:
    """Alive until teardown closes it; then is_alive raises, as a closed
    ``multiprocessing.Process`` does."""

    def __init__(self):
        self.closed = False

    def is_alive(self):
        if self.closed:
            raise ValueError("process object is closed")
        return True


class _Mq:
    def __init__(self):
        self.sent = []

    def enqueue(self, msg):
        self.sent.append(msg)


_STAND_IN_METHODS = frozenset({"m", "some_method", "slow_method"})


def _mgr(proc_num=4, *, procs=None):
    """An ``AsyncIOProcManager`` with only what ``collective_rpc`` reads.

    ``__init__`` spawns worker processes and ZMQ threads, so it cannot be used
    here; the collection logic is what is under test.
    """
    mgr = object.__new__(AsyncIOProcManager)
    mgr.label = "test-mgr"
    mgr.proc_num = mgr.local_proc_num = proc_num
    # The transport tests drive stand-in method names.
    mgr._PUBLIC_RPC_METHODS = COLLECTIVE_RPC_METHODS | _STAND_IN_METHODS
    mgr.rpc_broadcast_mq = _Mq()
    mgr.rpc_outputs_queues = [queue.Queue() for _ in range(proc_num)]
    mgr.procs = [_Alive() for _ in range(proc_num)] if procs is None else procs
    mgr._rpc_lock = threading.Lock()
    mgr._dead_ranks = {}
    mgr.still_running = True
    return mgr


def _reply(mgr, rank, request_id, **kw):
    mgr.rpc_outputs_queues[rank].put_nowait(RpcResult(request_id, rank, **kw))


def test_every_rank_answers_and_order_is_rank_order():
    """The point of the whole channel: not just rank 0."""
    mgr = _mgr(4)
    payload = RpcPayload(request_id="m1")
    # Deliberately reply out of order; the result list must still be by rank.
    for rank in (2, 0, 3, 1):
        _reply(mgr, rank, "m1", value=f"rank{rank}")

    results = mgr.collective_rpc("some_method", payload, timeout=5)

    assert [r.tp_rank for r in results] == [0, 1, 2, 3]
    assert [r.value for r in results] == ["rank0", "rank1", "rank2", "rank3"]
    assert all(r.ok for r in results)
    assert mgr.rpc_broadcast_mq.sent == [("some_method", payload)]


def test_a_payload_is_required():
    mgr = _mgr(1)
    with pytest.raises(TypeError, match="RpcPayload"):
        mgr.collective_rpc("m", {"not": "a payload"})


def test_forward_cannot_go_around_the_block_table_encoder():
    """Forwards travel as appends to rows each worker caches, which only works
    while the encoder sees every one of them."""
    mgr = _mgr(1)
    with pytest.raises(ValueError, match="forward"):
        mgr.collective_rpc("forward", RpcPayload(request_id="f1"))
    assert mgr.rpc_broadcast_mq.sent == [], "nothing may reach the workers"


@pytest.mark.parametrize(
    "name",
    [
        "exit",
        "async_proc_aggregation",
        "update_weights",
        "update_weights_from_shm",
        "update_weights_from_ipc",
        "discard_failed_weight_sync",
        "release_memory",
        "resume_memory",
        "clear_kv_cache",
    ],
)
def test_names_the_engine_protocol_owns_are_refused(name):
    """Protocol names and methods whose utility handlers own engine state
    cannot be driven around those owners."""
    mgr = _mgr(1)
    with pytest.raises(ValueError, match="not open to collective_rpc"):
        mgr.collective_rpc(name, RpcPayload(request_id="x1"))
    assert mgr.rpc_broadcast_mq.sent == [], "nothing may reach the workers"


@pytest.mark.parametrize(
    "name", ["_discard_failed_weight_sync", "_finalize_expert_weight_sync"]
)
def test_private_worker_methods_are_not_a_public_rpc_surface(name):
    mgr = _mgr(1)
    with pytest.raises(ValueError, match="not open to collective_rpc"):
        mgr.collective_rpc(name, RpcPayload("private"), timeout=5)
    assert mgr.rpc_broadcast_mq.sent == []


@pytest.mark.parametrize(
    "name",
    [
        "start_profiler",
        "dummy_execution",
        "capture_cudagraph",
        "allocate_kv_cache",
        "model",
    ],
)
def test_a_runner_attribute_that_is_not_listed_is_refused(name):
    """A blocklist let these through: each has engine state around it that a
    direct call bypasses, and under DP a dummy forward on one engine waits on
    peers that never join it."""
    mgr = _mgr(1)
    with pytest.raises(ValueError, match="not open to collective_rpc"):
        mgr.collective_rpc(name, RpcPayload("unlisted"), timeout=5)
    assert mgr.rpc_broadcast_mq.sent == []


@pytest.mark.parametrize("name", ["forward", "exit", "async_proc_aggregation"])
def test_the_utility_transport_still_refuses_the_wire_protocol(name):
    mgr = _mgr(1)
    with pytest.raises(ValueError, match="reserved"):
        mgr.utility_rpc(name, RpcPayload("protocol"), timeout=5)
    assert mgr.rpc_broadcast_mq.sent == []


def test_nothing_the_engine_owns_is_listed_as_public():
    assert not COLLECTIVE_RPC_METHODS & AsyncIOProcManager._RESERVED_RPC_NAMES
    assert not any(name.startswith("_") for name in COLLECTIVE_RPC_METHODS)
    assert AsyncIOProcManager._PUBLIC_RPC_METHODS is COLLECTIVE_RPC_METHODS


@pytest.mark.parametrize(
    "name",
    ["update_weights", "update_weights_from_shm", "update_weights_from_ipc"],
)
def test_the_utility_handler_can_use_the_reserved_all_rank_transport(name):
    mgr = _mgr(1)
    _reply(mgr, 0, "utility", value=1)
    results = mgr.utility_rpc(name, RpcPayload("utility"), timeout=5)
    assert results[0].value == 1
    assert mgr.rpc_broadcast_mq.sent[0][0] == name


def test_the_reserved_names_track_the_worker_loop():
    """Built from the loop's own KV names, so a new one cannot be missed."""
    assert AsyncIOProc._KV_FUNC_NAMES <= AsyncIOProcManager._RESERVED_RPC_NAMES
    assert {"forward", "exit"} <= AsyncIOProcManager._RESERVED_RPC_NAMES


def test_a_broken_barrier_is_not_reused_or_unsafely_reset():
    """A barrier breaks because a rank died. Resetting it around that missing
    process makes the next call hang; sending into it makes every rank report
    another BrokenBarrierError."""
    mgr = _mgr(2)
    mgr.all_ranks_barrier = SimpleNamespace(broken=True)

    results = mgr.collective_rpc("m", RpcPayload("br", barrier=True), timeout=5)

    assert all("restart the runner manager" in r.error for r in results)
    assert mgr.rpc_broadcast_mq.sent == []


def test_a_barrier_call_is_refused_when_ranks_run_on_other_nodes():
    mgr = _mgr(8)
    mgr.local_proc_num = 4

    results = mgr.collective_rpc("m", RpcPayload("mn", barrier=True), timeout=5)

    assert all("share no barrier" in r.error for r in results)
    assert mgr.rpc_broadcast_mq.sent == []


def test_an_unreadable_reply_fails_one_call_without_ending_its_thread(monkeypatch):
    """A CUDA tensor or corrupt frame that pickle cannot load used to escape
    the socket loop and permanently end that rank's reply thread."""
    mgr = _mgr(1)

    class _Socket:
        def recv_multipart(self, copy=False):
            mgr.still_running = False
            return [b"bad", b"not a pickle"]

        def close(self, linger=0):
            pass

    socket = _Socket()

    class _Poller:
        def register(self, *args):
            pass

        def poll(self, timeout=0):
            return [(socket, 1)]

    monkeypatch.setattr(async_proc_module, "make_zmq_socket", lambda *a, **k: socket)
    monkeypatch.setattr(async_proc_module.zmq, "Poller", _Poller)
    mgr.zmq_ctx = object()
    mgr.rpc_output_threads = []
    mgr.process_rpc_output_sockets("ipc:///test", 0)

    mgr.still_running = True
    (result,) = mgr.collective_rpc("m", RpcPayload("bad"), timeout=5)
    assert "could not decode RPC reply from TP rank 0" in result.error


def test_an_unreadable_late_reply_keeps_the_request_id_it_belongs_to():
    mgr = _mgr(1)
    mgr.rpc_outputs_queues[0].put_nowait(
        async_proc_module._RpcReceiveError("old", "old body was corrupt")
    )
    _reply(mgr, 0, "new", value="right")

    (result,) = mgr.collective_rpc("m", RpcPayload("new"), timeout=5)

    assert result.value == "right"


class _AnsweringMq:
    """Workers that answer every call, in the order they receive it."""

    def __init__(self, mgr):
        self.mgr = mgr

    def enqueue(self, msg):
        _, payload = msg

        def answer():
            time.sleep(0.05)
            for rank, q in enumerate(self.mgr.rpc_outputs_queues):
                q.put_nowait(
                    RpcResult(payload.request_id, rank, value=payload.request_id)
                )

        threading.Thread(target=answer, daemon=True).start()


def test_concurrent_callers_each_get_their_own_replies():
    """Every caller reads the same per-rank channels, so two outstanding calls
    took each other's replies, dropped them as stale, and timed out."""
    mgr = _mgr(2)
    mgr.rpc_broadcast_mq = _AnsweringMq(mgr)
    results = {}

    def call(tag):
        results[tag] = mgr.collective_rpc("m", RpcPayload(request_id=tag), timeout=5)

    callers = [threading.Thread(target=call, args=(tag,)) for tag in "abc"]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(timeout=30)

    for tag in "abc":
        assert [r.value for r in results[tag]] == [tag, tag], results[tag]


def test_a_generic_call_leaves_the_forward_decoder_alone():
    """Every message a worker dequeues passes the block-table decoder, so a
    generic call must come through untouched and keep the cached rows the
    next forward's appends are relative to."""
    from atom.model_engine.block_table_codec import BlockTableDeltaDecoder
    from atom.model_engine.sequence import BlockTable

    payload = RpcPayload(request_id="g1")
    proc = _proc()
    proc.rpc_broadcast_mq = SimpleNamespace(dequeue=lambda: ("some_method", payload))
    proc._block_table_decoder = BlockTableDeltaDecoder()
    row = BlockTable([4, 5, 6])
    proc._block_table_decoder._rows = {7: row}

    assert proc.get_func() == ("some_method", [payload])
    assert proc._block_table_decoder._rows == {7: row}


def test_a_dead_rank_is_named_not_waited_out():
    """Without the liveness probe this would burn the whole timeout and then
    report a timeout, which does not say the worker died."""
    mgr = _mgr(2, procs=[_Alive(), _Dead()])
    _reply(mgr, 0, "m2", value="ok")

    started = time.monotonic()
    results = mgr.collective_rpc("m", RpcPayload("m2"), timeout=30)
    elapsed = time.monotonic() - started

    assert results[0].ok
    assert not results[1].ok
    assert "died" in results[1].error
    assert "rank 1" in results[1].error
    assert elapsed < 10, "a dead rank should be reported promptly, not at the deadline"


class _Abortable:
    """A barrier whose abort releases the survivor, as the real one does."""

    def __init__(self, on_abort):
        self.broken = False
        self._on_abort = on_abort

    def abort(self):
        self.broken = True
        self._on_abort()


def test_a_dead_rank_breaks_the_barrier_so_the_survivors_answer():
    """With barrier=True the survivor sat in the barrier waiting for a rank
    that would never arrive, so it never answered: the call ran to its
    deadline and then reported timeouts, without naming the dead rank."""
    mgr = _mgr(2, procs=[_Alive(), _Dead()])
    mgr.all_ranks_barrier = _Abortable(
        on_abort=lambda: _reply(mgr, 0, "b1", error="barrier broke")
    )

    started = time.monotonic()
    results = mgr.collective_rpc("m", RpcPayload("b1", barrier=True), timeout=30)

    assert time.monotonic() - started < 10, "released promptly, not at the deadline"
    assert mgr.all_ranks_barrier.broken
    assert results[0].error == "barrier broke"
    assert "died" in results[1].error


@pytest.mark.parametrize("unsent", ["past its deadline", "broken barrier"])
def test_a_call_that_was_never_sent_wrote_nothing(unsent):
    """A sync's first update that waited in the engine's queue past its
    deadline ran on no rank, yet its replies read as written, and a healthy
    engine was marked not whole."""
    mgr = _mgr(2)
    if unsent == "broken barrier":
        mgr.all_ranks_barrier = _Abortable(on_abort=lambda: None)
        mgr.all_ranks_barrier.broken = True
        results = mgr.collective_rpc("m", RpcPayload("u1", barrier=True), timeout=5)
    else:
        results = mgr.collective_rpc("m", RpcPayload("u2"), timeout=0)

    assert mgr.rpc_broadcast_mq.sent == []
    assert all(not r.ok and r.refused_before_writing for r in results)


def test_a_slow_rank_does_not_break_the_barrier():
    """Only death does. A slow rank can still arrive, and a broken barrier
    stays broken for every later call that needs one."""
    mgr = _mgr(2)
    mgr.all_ranks_barrier = _Abortable(on_abort=lambda: None)

    results = mgr.collective_rpc("m", RpcPayload("b2", barrier=True), timeout=0.3)

    assert not mgr.all_ranks_barrier.broken
    assert all("timed out" in r.error for r in results)


def test_a_rank_that_died_is_named_even_after_the_deadline():
    """Waiting on a silent rank can use up the budget before the dead one's
    turn comes, and that turn then reported a timeout instead of the death."""
    mgr = _mgr(2, procs=[_Alive(), _Dead()])
    results = mgr.collective_rpc("m", RpcPayload("d1"), timeout=0.3)
    assert "timed out" in results[0].error
    assert "died" in results[1].error


def test_a_rank_that_died_is_named_even_once_teardown_has_begun():
    """A worker's death makes the monitor run exit(), which emptied self.procs
    and closed every process while the call was still waiting. The dead rank
    could no longer be found, and every rank left was reported as a timeout,
    at the deadline."""
    procs = [_Closable() for _ in range(3)]
    mgr = _mgr(3, procs=procs)
    _reply(mgr, 0, "e1", value="ok")

    def monitor_sees_rank_1_die():
        mgr._dead_ranks[1] = -11
        mgr.still_running = False
        for proc in procs:
            proc.closed = True
        mgr.procs = []

    threading.Timer(0.1, monitor_sees_rank_1_die).start()
    started = time.monotonic()
    results = mgr.collective_rpc("m", RpcPayload("e1"), timeout=30)

    assert time.monotonic() - started < 10, "reported promptly, not at the deadline"
    assert results[0].value == "ok"
    assert results[1].error == "TP rank 1 died before answering 'm' (exitcode=-11)"
    assert results[2].error == (
        "TP rank 2 was shut down before answering 'm', after TP rank(s) [1] died"
    )


def test_teardown_neither_breaks_the_barrier_nor_trips_on_closed_processes():
    """is_alive() on a closed process raises rather than answering, and with
    every rank being stopped there is nobody left to release."""
    procs = [_Closable(), _Closable()]
    for proc in procs:
        proc.closed = True
    mgr = _mgr(2, procs=procs)
    mgr.all_ranks_barrier = _Abortable(on_abort=lambda: None)
    mgr.still_running = False

    results = mgr.collective_rpc("m", RpcPayload("e2", barrier=True), timeout=5)

    assert not mgr.all_ranks_barrier.broken
    assert [r.error for r in results] == [
        "TP rank 0 was shut down before answering 'm'",
        "TP rank 1 was shut down before answering 'm'",
    ]


def test_the_monitor_records_the_rank_that_died_before_tearing_down():
    """exit() empties self.procs, so this record is all a call in flight has
    left to name the rank that died."""
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=time.sleep, args=(60,)),
        ctx.Process(target=sys.exit, args=(3,)),
    ]
    for proc in procs:
        proc.start()
    mgr = _mgr(2, procs=procs)
    mgr.runner_label = "test"
    seen = []
    exited = threading.Event()

    def exit_():
        seen.append(dict(mgr._dead_ranks))
        exited.set()

    mgr.exit = exit_
    try:
        mgr.monitor_procs()
        assert exited.wait(timeout=60), "the monitor never acted on the death"
    finally:
        procs[0].terminate()
        for proc in procs:
            proc.join(timeout=10)
    assert seen == [{1: 3}]


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), "soon"])
def test_a_timeout_no_deadline_can_be_built_from_is_refused(timeout):
    """Every comparison with NaN is false, so its deadline never passed and
    the call waited forever on any rank that stayed silent. The utility
    handler hands this manager whatever timeout the command carried."""
    mgr = _mgr(1)
    with pytest.raises(ValueError, match="finite"):
        mgr.collective_rpc("m", RpcPayload("t1"), timeout=timeout)
    assert mgr.rpc_broadcast_mq.sent == [], "nothing may reach the workers"


def test_a_reply_that_arrived_is_taken_even_after_the_deadline():
    """Ranks are collected in turn against one deadline, so a silent rank can
    spend all of it before the next rank's turn. That rank answered meanwhile,
    and with no time left the poll still takes what is already queued."""
    mgr = _mgr(2)
    threading.Timer(
        0.05, _reply, args=(mgr, 1, "r1"), kwargs={"value": "answered"}
    ).start()

    results = mgr.collective_rpc("m", RpcPayload("r1"), timeout=0.3)

    assert "timed out" in results[0].error
    assert results[1].value == "answered"


def test_a_barrier_call_that_times_out_still_releases_the_survivors():
    """The deadline branch returned before the barrier check, so a rank found
    dead on the last poll left the others waiting after the call had given up
    on them -- and every later call to them hung too."""
    mgr = _mgr(2, procs=[_Alive(), _Dead()])
    mgr.all_ranks_barrier = _Abortable(on_abort=lambda: None)

    results = mgr.collective_rpc("m", RpcPayload("t1", barrier=True), timeout=0.05)

    assert mgr.all_ranks_barrier.broken
    assert "timed out" in results[0].error
    assert "died" in results[1].error


@pytest.mark.parametrize(
    ("rpc", "name"), [("collective_rpc", "m"), ("utility_rpc", "resume_memory")]
)
def test_a_call_whose_deadline_has_passed_is_never_sent(rpc, name):
    """With no time left the call still went out: every rank ran it while the
    reply wait gave up at once, so the caller heard a failure for work that
    happened. A resume took effect while the engine kept the weights marked
    offloaded, and a retry ran a non-idempotent call a second time."""
    mgr = _mgr(2)

    results = getattr(mgr, rpc)(name, RpcPayload("late"), timeout=0)

    assert mgr.rpc_broadcast_mq.sent == [], "no rank may run it"
    assert [r.tp_rank for r in results] == [0, 1]
    assert all("no TP rank ran it" in r.error for r in results)


def test_any_call_that_finds_a_rank_dead_releases_the_barrier():
    """A barrier call that timed out on a slow rank leaves the rest waiting. If
    that rank dies afterwards, only a later call, barrier or not, is there to
    notice and let them answer."""
    mgr = _mgr(2, procs=[_Alive(), _Dead()])
    mgr.all_ranks_barrier = _Abortable(
        on_abort=lambda: _reply(mgr, 0, "n1", value="served")
    )

    results = mgr.collective_rpc("m", RpcPayload("n1"), timeout=30)

    assert mgr.all_ranks_barrier.broken
    assert results[0].value == "served"
    assert "died" in results[1].error


def test_a_silent_rank_times_out_naming_itself():
    mgr = _mgr(2)
    _reply(mgr, 0, "m3", value="ok")

    results = mgr.collective_rpc("slow_method", RpcPayload("m3"), timeout=0.2)

    assert results[0].ok
    assert not results[1].ok
    assert "timed out" in results[1].error
    assert "slow_method" in results[1].error
    assert "rank 1" in results[1].error


def test_the_result_list_is_always_full_length():
    """A short list would make the caller index the wrong rank."""
    mgr = _mgr(3, procs=[_Alive(), _Dead(), _Alive()])
    _reply(mgr, 0, "m4", value="a")
    _reply(mgr, 2, "m4", value="c")
    results = mgr.collective_rpc("m", RpcPayload("m4"), timeout=5)
    assert len(results) == 3
    assert [r.tp_rank for r in results] == [0, 1, 2]


def test_a_stale_reply_is_dropped_and_the_right_one_still_lands():
    """The bug this closes: the KV channel matches by count, so a late reply
    from an abandoned call is handed to the next caller as its own."""
    mgr = _mgr(1)
    _reply(mgr, 0, "OLD-abandoned", value="wrong")
    _reply(mgr, 0, "m5", value="right")

    results = mgr.collective_rpc("m", RpcPayload("m5"), timeout=5)

    assert results[0].ok
    assert results[0].value == "right"
    assert results[0].request_id == "m5"


def test_two_ids_do_not_take_each_others_replies():
    mgr = _mgr(1)
    _reply(mgr, 0, "first", value=1)
    first = mgr.collective_rpc("m", RpcPayload("first"), timeout=5)
    _reply(mgr, 0, "second", value=2)
    second = mgr.collective_rpc("m", RpcPayload("second"), timeout=5)

    assert first[0].value == 1
    assert second[0].value == 2


def test_a_rank_mismatch_is_reported():
    """A reply on rank 1's socket claiming to be rank 0 means the channels are
    crossed, which would silently attribute results to the wrong GPU."""
    mgr = _mgr(2)
    _reply(mgr, 0, "m6", value="ok")
    mgr.rpc_outputs_queues[1].put_nowait(RpcResult("m6", 0, value="mislabelled"))

    results = mgr.collective_rpc("m", RpcPayload("m6"), timeout=5)

    assert results[0].ok
    assert not results[1].ok
    assert "mismatch" in results[1].error


def test_a_non_result_reply_is_reported():
    mgr = _mgr(1)
    mgr.rpc_outputs_queues[0].put_nowait("just a string")
    results = mgr.collective_rpc("m", RpcPayload("m7"), timeout=5)
    assert not results[0].ok
    assert "unexpected reply type" in results[0].error


def test_worker_errors_survive_the_trip_as_failures():
    """An error on one rank must not look like success, and must not raise
    either -- the caller needs the ranks that did succeed."""
    mgr = _mgr(2)
    _reply(mgr, 0, "m8", value="fine")
    _reply(mgr, 1, "m8", error="ValueError: boom")

    results = mgr.collective_rpc("m", RpcPayload("m8"), timeout=5)

    assert results[0].ok
    assert not results[1].ok
    assert results[1].error == "ValueError: boom"


# ── wiring: the reply address must not reach the runner ────────────────────


def test_rpc_output_addr_is_keyword_only_on_the_worker():
    """It is passed via ``kwargs``, and ``AsyncIOProc`` forwards ``*args`` and
    ``**kwargs`` to the runner's constructor. Keyword-only is what stops it
    being handed to the runner as a stray argument."""
    import inspect

    sig = inspect.signature(AsyncIOProc.__init__)
    param = sig.parameters["rpc_output_addr"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None

    # And it must sit after *args, or it would shift the positional contract.
    names = list(sig.parameters)
    var_positional = next(
        n for n, p in sig.parameters.items() if p.kind is p.VAR_POSITIONAL
    )
    assert names.index("rpc_output_addr") > names.index(var_positional)


# ── "model.<method>": the model's own methods, opened by its class ──────────


class _Model:
    COLLECTIVE_RPC_METHODS = frozenset({"rebind", "sees_args"})

    def __init__(self):
        self.rebound = 0

    def rebind(self):
        self.rebound += 1
        return self.rebound

    def sees_args(self, a, b=0):
        return a + b

    def private_state(self):
        return "not listed"


class _ModelRunner(_Runner):
    def __init__(self, model):
        self.model = model


def _model_proc():
    model = _Model()
    return _proc(runners=[_ModelRunner(model)]), model


def test_a_model_method_its_class_lists_runs_on_the_model():
    proc, model = _model_proc()

    first = proc._run_generic_rpc(
        proc.runners[0], "model.rebind", (), {}, RpcPayload(request_id="m1")
    )
    args = proc._run_generic_rpc(
        proc.runners[0], "model.sees_args", (2,), {"b": 3}, RpcPayload("m2")
    )

    assert first.ok and first.value == 1 and model.rebound == 1
    assert args.ok and args.value == 5


def test_a_model_method_its_class_does_not_list_is_refused_with_the_reason():
    proc, _ = _model_proc()

    out = proc._run_generic_rpc(
        proc.runners[0], "model.private_state", (), {}, RpcPayload("m3")
    )

    assert not out.ok
    assert "_Model does not list 'private_state' in COLLECTIVE_RPC_METHODS" in out.error


def test_a_model_without_a_list_opens_nothing():
    runner = _ModelRunner(SimpleNamespace(rebind=lambda: 1))
    proc = _proc(runners=[runner])

    out = proc._run_generic_rpc(runner, "model.rebind", (), {}, RpcPayload("m4"))

    assert not out.ok and "does not list 'rebind'" in out.error


def test_the_manager_forwards_a_model_name_and_still_refuses_other_unlisted_ones():
    mgr = _mgr(1)
    mgr._PUBLIC_RPC_METHODS = COLLECTIVE_RPC_METHODS  # nothing stands in

    _reply(mgr, 0, "mm1", value=7)
    (reply,) = mgr.collective_rpc("model.rebind", RpcPayload("mm1"), timeout=5)
    assert reply.value == 7
    assert mgr.rpc_broadcast_mq.sent, "the worker, which has the model, decides"

    sent = len(mgr.rpc_broadcast_mq.sent)
    for name in ("model", "model.", "model.not an identifier", "models.rebind"):
        with pytest.raises(ValueError, match="not open to collective_rpc"):
            mgr.collective_rpc(name, RpcPayload("mm2"), timeout=5)
    assert len(mgr.rpc_broadcast_mq.sent) == sent
