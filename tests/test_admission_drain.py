# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Drain: stop admitting, let the running finish, hold, resume."""

import ast
import pathlib
import queue
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from atom.model_engine import admission_drain as ad


@pytest.fixture
def engine_core(monkeypatch):
    # The engine core's imports reach the aiter-backed worker RPC; these tests
    # only drive the drain logic.
    async_proc = ModuleType("atom.model_engine.async_proc")
    async_proc.AsyncIOProcManager = object
    monkeypatch.setitem(sys.modules, "atom.model_engine.async_proc", async_proc)
    from atom.model_engine import engine_core

    return engine_core


def make_engine(engine_core, *, finished=True, pending_kv=False, held=False, cls=None):
    """An EngineCore with only what the drain touches."""
    cls = cls or engine_core.EngineCore
    engine = cls.__new__(cls)
    engine.label = "test"
    engine.input_queue = queue.Queue()
    engine.output_queue = queue.Queue()
    engine.utility_queue = queue.Queue()
    engine._wake_event = threading.Event()
    engine._ingested_seqs = 0
    engine._admission_closed = False
    engine._held_reqs = []
    engine._drain = None
    engine._is_rl_weights_offloaded = False
    engine._weight_sync_fenced = False
    engine._generation_paused = held
    engine.state = SimpleNamespace(finished=finished, pending_kv=pending_kv)
    engine.scheduler = SimpleNamespace(
        extend=lambda seqs: engine.scheduled.extend(seqs),
        is_finished=lambda: engine.state.finished,
    )
    engine.scheduled = []
    engine.has_pending_kv_work = lambda: engine.state.pending_kv
    engine._apply_prefix_credit_updates = lambda credits: None
    return engine


def seq(i, status=None):
    from atom.model_engine.sequence import SequenceStatus

    return SimpleNamespace(id=i, status=status or SequenceStatus.WAITING)


def replies(engine):
    out = []
    while not engine.output_queue.empty():
        out.append(engine.output_queue.get())
    return out


# -- the engine ----------------------------------------------------------------------


def test_without_a_drain_nothing_changes(engine_core):
    engine = make_engine(engine_core)
    engine.input_queue.put([seq(1), seq(2)])
    assert engine.pull_and_process_input_queue() is False
    assert [s.id for s in engine.scheduled] == [1, 2] and engine._held_reqs == []
    engine._service_drain(1.0)
    assert replies(engine) == []


def test_a_drain_answers_when_the_scheduler_is_empty_and_holds_new_requests(
    engine_core,
):
    engine = make_engine(engine_core, finished=False)
    assert engine.begin_drain("rid", wait_s=10.0, hold_s=100.0) is None
    now = engine._drain.started
    engine.input_queue.put([seq(1), seq(2)])
    engine.pull_and_process_input_queue()
    assert engine.scheduled == [] and [s.id for s in engine._held_reqs] == [1, 2]
    engine._service_drain(now + 1)
    assert replies(engine) == []  # a request is still running
    engine.state.finished = True
    engine.state.pending_kv = True
    engine._service_drain(now + 2)
    assert replies(engine) == []  # a KV transfer is still pending
    engine.state.pending_kv = False
    engine._service_drain(now + 3)
    ((kind, reply),) = replies(engine)
    assert kind == "UTILITY_RESPONSE"
    assert reply["cmd"] == ad.DRAIN_CMD and reply["request_id"] == "rid"
    assert reply["drained"] is True and reply["held_requests"] == 2
    engine._service_drain(now + 4)
    assert replies(engine) == []  # answered once


def test_resume_releases_the_held_requests_in_arrival_order(engine_core):
    engine = make_engine(engine_core)
    engine.begin_drain("rid", 10.0, 100.0)
    engine.input_queue.put([seq(1)])
    engine.pull_and_process_input_queue()
    engine.input_queue.put([seq(2), seq(3)])
    engine.pull_and_process_input_queue()
    assert engine.end_drain() == 3
    assert [s.id for s in engine.scheduled] == [1, 2, 3]
    assert engine._ingested_seqs == 3 and engine._wake_event.is_set()
    assert engine._admission_closed is False and engine._drain is None
    assert engine.end_drain() == 0  # idempotent
    engine.input_queue.put([seq(4)])
    engine.pull_and_process_input_queue()
    assert [s.id for s in engine.scheduled] == [1, 2, 3, 4]


def test_the_running_requests_have_a_timeout_after_which_the_admission_opens(
    engine_core,
):
    engine = make_engine(engine_core, finished=False)
    engine.begin_drain("rid", wait_s=5.0, hold_s=100.0)
    start = engine._drain.started
    engine.input_queue.put([seq(1)])
    engine.pull_and_process_input_queue()
    engine._service_drain(start + 4.9)
    assert replies(engine) == [] and engine._admission_closed
    engine._service_drain(start + 5.1)
    ((_, reply),) = replies(engine)
    assert "did not finish within 5s" in reply["error"] and reply["request_id"] == "rid"
    assert engine._admission_closed is False and engine._drain is None
    assert [s.id for s in engine.scheduled] == [1]  # the held request was released


def test_a_drained_engine_opens_by_itself_after_the_hold(engine_core):
    engine = make_engine(engine_core)
    engine.begin_drain("rid", wait_s=5.0, hold_s=30.0)
    start = engine._drain.started
    engine._service_drain(start + 1)
    assert len(replies(engine)) == 1
    engine.input_queue.put([seq(1)])
    engine.pull_and_process_input_queue()
    engine._service_drain(start + 30)
    assert engine._admission_closed and engine.scheduled == []
    engine._service_drain(start + 1 + 30)
    assert engine._admission_closed is False and [s.id for s in engine.scheduled] == [1]


@pytest.mark.parametrize("kind", ["twice", "held", "prefill", "decode", "pp"])
def test_a_drain_is_refused_where_it_cannot_run(engine_core, kind):
    cls = {
        "prefill": engine_core.PrefillEngineCore,
        "decode": engine_core.DecodeEngineCore,
    }.get(kind)
    if kind == "pp":
        from atom.model_engine import pp_engine_core

        cls = pp_engine_core.PPEngineCoreProc
    engine = make_engine(engine_core, held=kind == "held", cls=cls)
    if kind == "twice":
        assert engine.begin_drain("a", 5.0, 5.0) is None
    reason = engine.begin_drain("b", 5.0, 5.0)
    assert reason, kind
    if kind == "twice":
        assert engine._drain.request_id == "a"  # the first caller's is untouched
    else:
        assert engine._admission_closed is False and engine._drain is None


def test_a_held_request_can_be_aborted_and_the_scheduler_finishes_it(engine_core):
    from atom.model_engine.sequence import SequenceStatus

    engine = make_engine(engine_core)
    engine.begin_drain("rid", 5.0, 5.0)
    engine.input_queue.put([seq(1), seq(2)])
    engine.pull_and_process_input_queue()
    assert engine.abort_held(2) is True and engine.abort_held(9) is False
    assert [s.status for s in engine._held_reqs] == [
        SequenceStatus.WAITING,
        SequenceStatus.ABORTED,
    ]
    engine.end_drain()
    assert [s.id for s in engine.scheduled] == [1, 2]


def test_every_busy_loop_services_the_drain_through_the_input_pull():
    # `pull_and_process_input_queue` ends with `_service_drain`; the busy loops
    # (the plain one and the DP one) call it every round.
    root = pathlib.Path(ad.__file__).resolve().parents[1]
    tree = ast.parse((root / "model_engine/engine_core.py").read_text(encoding="utf-8"))
    by_class = {
        cls.name: {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
    }

    def calls(func):
        return [ast.unparse(n.func) for n in ast.walk(func) if isinstance(n, ast.Call)]

    pull = by_class["EngineCore"]["pull_and_process_input_queue"]
    assert "self._service_drain" in calls(pull)
    for name in ("EngineCore", "DPEngineCoreProc"):
        assert "self.pull_and_process_input_queue" in calls(by_class[name]["busy_loop"])


# -- the utility commands ---------------------------------------------------------


@pytest.fixture
def handler():
    from atom.model_engine import engine_utility

    class Engine:
        def __init__(self):
            self.refusal = None
            self.calls = []

        def begin_drain(self, request_id, wait_s, hold_s):
            self.calls.append((request_id, wait_s, hold_s))
            return self.refusal

        def end_drain(self):
            return 3

    out = queue.Queue()
    obj = engine_utility.EngineUtilityHandler.__new__(
        engine_utility.EngineUtilityHandler
    )
    obj.label = "test"
    obj.output_queue = out
    obj.engine = Engine()
    return engine_utility, obj, out


def test_the_utility_commands_are_registered(handler):
    module, _, _ = handler
    handlers = module.EngineUtilityHandler._UTILITY_HANDLERS
    assert handlers[ad.DRAIN_CMD] == "_handle_drain"
    assert handlers[ad.RESUME_ADMISSION_CMD] == "_handle_resume_admission"
    assert ad.DRAIN_CMD not in module.FIRE_AND_FORGET_UTILITY_CMDS


def test_the_drain_handler_answers_only_a_refusal_itself(handler):
    _, obj, out = handler
    assert obj._handle_drain({"request_id": "r", "timeout": 12.0, "hold_s": 7}) is None
    assert out.empty()
    assert obj.engine.calls[0][0] == "r" and obj.engine.calls[0][2] == 7.0
    obj.engine.refusal = "held"
    reply = obj._handle_drain({"request_id": "r"})
    assert reply == {"cmd": "drain", "error": "drain refused: held"}
    assert out.get() == ("UTILITY_RESPONSE", reply)
    assert obj._handle_drain({"hold_s": "soon"})["error"].startswith(
        "drain refused: ValueError"
    )


def test_the_resume_handler_reports_what_it_released(handler):
    _, obj, out = handler
    assert obj._handle_resume_admission({}) == {
        "cmd": "resume_admission",
        "released": 3,
    }
    assert out.get()[1]["released"] == 3


# -- the manager --------------------------------------------------------------------


@pytest.fixture
def manager(monkeypatch):
    from atom.model_engine import engine_core_mgr

    mgr = engine_core_mgr.CoreManager.__new__(engine_core_mgr.CoreManager)
    mgr.label = "mgr"
    mgr.sent = []
    mgr.fail = {}

    def sync(cmd, timeout=300.0, **kwargs):
        mgr.sent.append((cmd, timeout, kwargs))
        if cmd in mgr.fail:
            raise mgr.fail[cmd]
        return [{"cmd": cmd, "released": 2}, {"cmd": cmd, "released": 1}]

    mgr.broadcast_utility_command_sync = sync
    return mgr


def test_drain_sends_the_command_with_its_timeout_and_hold(manager):
    manager.drain(timeout=20.0, hold=90)
    assert manager.sent == [("drain", 20.0, {"hold_s": 90.0})]


def test_a_failed_drain_reopens_every_engine_and_raises(manager):
    manager.fail["drain"] = RuntimeError("engine 1: drain refused: held")
    with pytest.raises(ad.DrainRefused, match="drain refused: held"):
        manager.drain()
    assert [c for c, *_ in manager.sent] == ["drain", "resume_admission"]


def test_a_failed_reopen_is_logged_and_the_drain_error_still_raised(manager):
    manager.fail["drain"] = TimeoutError("no reply")
    manager.fail["resume_admission"] = TimeoutError("still none")
    with pytest.raises(ad.DrainRefused, match="no reply"):
        manager.drain()


def test_resume_admission_sums_what_the_engines_released(manager):
    assert manager.resume_admission() == 3


def test_drained_opens_the_admission_after_the_body_even_when_it_raises(manager):
    with manager.drained(timeout=5.0, hold=50):
        assert [c for c, *_ in manager.sent] == ["drain"]
    assert [c for c, *_ in manager.sent] == ["drain", "resume_admission"]
    manager.sent.clear()
    with pytest.raises(KeyError), manager.drained():
        raise KeyError("body failed")
    assert [c for c, *_ in manager.sent] == ["drain", "resume_admission"]
