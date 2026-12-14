# SPDX-License-Identifier: MIT
"""CPU-only exercise of PD holds and the actual Mooncake drain predicate."""

import ast
import importlib.util
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1] / "atom"
spec = importlib.util.spec_from_file_location(
    "pd", ROOT / "model_engine/pd_recapture.py"
)
pd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pd)


class Engine:
    _wedged_scope = None
    failure = False
    held = False

    def __init__(self):
        self.core_mgr = self
        self.events = []
        self._weight_session = object()

    @contextmanager
    def drained(self, timeout, *, pd):
        assert pd and timeout == 5 and not self.held
        self.held = True
        self.events.append("hold")
        try:
            yield
        finally:
            self.held = False
            self.events.append("release")

    def recapture(self, timeout, capture_timeout, *, _held):
        assert _held and self.held and capture_timeout == 10
        self.events.append("capture")
        return {"recaptured": not self.failure, "restart_required": False}

    def broadcast_utility_command_sync(self, cmd, **kwargs):
        assert self.held and cmd == "recapture" and kwargs["dp_sync"]
        self.events.append(kwargs["finalize"])


@pytest.mark.parametrize(
    "role,kv", [("decode", "kv_consumer"), ("prefill", "kv_producer")]
)
def test_transaction_preserves_session_and_holds_through_compensation(role, kv):
    engine = Engine()
    session = engine._weight_session
    hold = pd.PDHold(kv)

    def run(action, owner="tx"):
        return hold.run(engine, owner, role, action, 5, 10)

    with pytest.raises(RuntimeError):
        run("capture")
    assert run("hold") == run("hold")
    for action in ("hold", "capture", "commit", "release"):
        with pytest.raises(RuntimeError):
            run(action, "other")
    engine.failure = True
    assert not run("capture")["recaptured"]
    for action in ("release", "commit"):
        with pytest.raises(RuntimeError):
            run(action)
    engine.failure = False
    assert run("capture")["recaptured"]
    assert run("release") == run("release")
    assert engine.events == ["hold", "capture", "capture", "release"]
    assert engine._weight_session is session
    run("hold", "next")
    run("capture", "next")
    run("commit", "next")
    run("release", "next")
    assert engine.events[-4:] == ["hold", "capture", "next", "release"]


def test_hold_rejects_wrong_role_and_overlapping_or_wedged_capture():
    engine = Engine()
    hold = pd.PDHold("kv_consumer")
    with pytest.raises(RuntimeError):
        hold.run(engine, "x", "prefill", "hold", 5, 10)
    with hold.lock, pytest.raises(RuntimeError):
        hold.run(engine, "x", "decode", "hold", 5, 10)
    hold.run(engine, "x", "decode", "hold", 5, 10)
    engine._wedged_scope = object()
    with pytest.raises(RuntimeError):
        hold.run(engine, "x", "decode", "release", 5, 10)
    assert engine.held


@pytest.mark.parametrize("part", ["target", "draft"])
def test_mapped_parameters_are_borrowed_and_rebinding_is_fatal(part):
    class Tensor:
        ptr, shape, dtype = 100, (4,), "fp16"

        def data_ptr(self):
            return self.ptr

    tensors = {key: Tensor() for key in ("target", "draft")}

    def model(key):
        return NS(named_parameters=lambda: [("weight", tensors[key])])

    runner = NS(model=model("target"), drafter=NS(model=model("draft")))
    guard = pd.CachedWeights(runner)
    guard.check()
    tensors[part].ptr += 1
    with pytest.raises(RuntimeError, match="restart required"):
        guard.check()
    assert runner._cache_mapping_lost


def method(path, cls, name, **ns):
    # Import the dependency-free method without importing ROCm or Mooncake.
    tree = ast.parse((ROOT / path).read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(
        n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    return ns[name]


def test_mooncake_queues_and_deferred_pages_fence_both_roles():
    pending = method(
        "kv_transfer/disaggregation/mooncake/mooncake_connector.py",
        "MooncakeConnectorScheduler",
        "recapture_pending",
    )
    multi = method(
        "kv_transfer/disaggregation/multi/multi_connector.py",
        "MultiConnectorScheduler",
        "recapture_pending",
    )
    fields = (
        "_awaiting_send",
        "_reqs_need_recv",
        "_reqs_need_save",
        "_pending_chunked_admissions",
        "_chunked_waiting",
        "_pending_early_answers",
    )
    connector = NS(**{name: [] for name in fields})
    connector.recapture_pending = lambda: pending(connector)
    wrapper = NS(_connectors=[object(), connector])
    wrapper.recapture_pending = lambda: multi(wrapper)
    scheduler = NS(waiting=[], kv_connector=wrapper, is_finished=lambda: True)
    engine = NS(scheduler=scheduler, has_pending_kv_work=lambda: False)
    for field in fields:
        getattr(connector, field).append(1)
        assert not pd.pd_idle(engine), field
        getattr(connector, field).clear()
    assert pd.pd_idle(engine)
    scheduler.waiting.append(1)
    assert not pd.pd_idle(engine)
    scheduler.waiting.clear()
    engine.has_pending_kv_work = lambda: True
    assert not pd.pd_idle(engine)


def test_worker_checks_reads_receives_and_late_write_quarantine():
    pending = method(
        "kv_transfer/disaggregation/mooncake/mooncake_connector.py",
        "MooncakeConnector",
        "recapture_pending",
    )
    fields = (
        "_completed_prefills",
        "_chunked_prefills",
        "_pending_chunked_requests",
        "_transfer_refcount",
        "_pending_recv",
        "_pending_handoffs",
        "_held_failures",
    )
    worker = NS(
        _completion_lock=threading.Lock(),
        _transfer_refcount_lock=threading.Lock(),
        _completed_prefills_lock=threading.Lock(),
        **{key: [] for key in fields},
    )
    for key in fields:
        getattr(worker, key).append(1)
        assert pending(worker)
        getattr(worker, key).clear()
    assert not pending(worker)


@pytest.mark.parametrize("eager", [True, False])
def test_runner_reuses_cache_and_rejects_active_worker(monkeypatch, eager):
    import sys

    class Vote:
        failure = None

        def __init__(self, group):
            self.group = group

        def vote(self):
            pass

        @contextmanager
        def failure_told(self):
            yield

    events = []
    connector = NS(recapture_pending=lambda: True)
    model = NS(
        named_parameters=lambda: [], on_pd_recapture=lambda tx: events.append(tx)
    )
    runner = NS(
        _mapped_weights=True,
        model=model,
        enforce_eager=eager,
        _check_can_recapture=lambda: None,
        capture_cudagraph=lambda profile: events.append("capture"),
    )
    monkeypatch.setitem(
        sys.modules,
        "atom.rollout.memory_manager",
        NS(release_cudagraphs=lambda r: events.append("drop")),
    )
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", NS())

    def noop():
        pass

    recapture = method(
        "model_engine/model_runner.py",
        "ModelRunner",
        "recapture_graphs",
        get_world_group=lambda: NS(world_size=1),
        _CaptureVoter=Vote,
        group_max_each=lambda values, group: values,
        group_agree=lambda ok, group: ok,
        get_kvconnector=lambda: connector,
        CachedWeights=pd.CachedWeights,
        torch=NS(cuda=NS(synchronize=noop, empty_cache=noop)),
        time=__import__("time"),
    )
    assert recapture(runner, pd="switch")["status"] == "refused"
    assert events == []
    connector.recapture_pending = lambda: False
    for _ in range(2):
        assert recapture(runner, pd="switch")["status"] == "ok"
        assert model is runner.model
    assert events == (["switch"] if eager else ["drop", "switch", "capture"]) * 2


def test_real_manager_keeps_weight_stop_and_offload_excluded_across_hold():
    import time

    path = "model_engine/engine_core_mgr.py"
    drained = method(
        path,
        "CoreManager",
        "drained",
        contextmanager=contextmanager,
        time=time,
        PAUSE_GENERATION_CMD="pause",
        RESUME_GENERATION_CMD="resume",
    )
    polls = []

    def broadcast(cmd, timeout, **kwargs):
        polls.append((cmd, kwargs))
        return [{"drained": True}, {"drained": len(polls) >= 2}]

    mgr = NS(
        supports_drain=True,
        _pd=True,
        pp_size=1,
        label="PD",
        _drain_lock=threading.Lock(),
        _broadcast_and_wait=broadcast,
    )
    with pytest.raises(RuntimeError), drained(mgr):
        pass
    with drained(mgr, pd=True):
        assert mgr._drain_lock.locked()
        with pytest.raises(RuntimeError), drained(mgr, pd=True):
            pass
        assert polls == [("pause", {"mode": "drain", "pd": True})] * 2
    assert polls[-1] == ("resume", {"mode": "drain", "_ranks": None})
    assert not mgr._drain_lock.locked()


def test_real_pause_handler_waits_before_closing_admission():
    import queue

    pause = method(
        "model_engine/engine_utility.py",
        "EngineUtilityHandler",
        "_handle_pause_generation",
        pd_idle=pd.pd_idle,
        PAUSE_GENERATION_CMD="pause",
    )
    sched = NS(
        admission_closed=False, waiting=[1], kv_connector=None, is_finished=lambda: True
    )
    engine = NS(
        scheduler=sched,
        _is_engine_held=lambda: False,
        has_pending_kv_work=lambda: False,
    )
    handler = NS(engine=engine, output_queue=queue.Queue())
    args = {"mode": "drain", "pd": True}
    assert not pause(handler, args)["drained"] and not sched.admission_closed
    sched.waiting.clear()
    engine._is_engine_held = lambda: True
    assert "refused" in pause(handler, args) and not sched.admission_closed
    engine._is_engine_held = lambda: False
    assert pause(handler, args)["drained"] and sched.admission_closed


def test_endpoint_contract_keeps_legacy_defaults_and_binds_hold():
    import asyncio
    from typing import Literal
    from pydantic import BaseModel, Field, ValidationError

    engine = Engine()
    engine.pd_hold = pd.PDHold("kv_consumer")
    ns = dict(
        BaseModel=BaseModel,
        Field=Field,
        Literal=Literal,
        DEFAULT_CAPTURE_TIMEOUT_S=10,
        asyncio=asyncio,
        engine=engine,
        _engine_route=lambda *a, **kw: lambda f: f,
    )
    path = ROOT / "entrypoints/openai/api_server.py"
    tree = ast.parse(path.read_text())
    nodes = [
        n
        for n in tree.body
        if getattr(n, "name", "") in ("PDOperation", "RecaptureRequest", "recapture")
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    request = ns["RecaptureRequest"]
    assert request().pd is None and request().timeout == 300
    with pytest.raises(ValidationError):
        request(pd={"transaction": "x", "role": "both", "action": "capture"})
    for action in ("hold", "capture", "commit", "release"):
        body = request(
            timeout=5, pd={"role": "decode", "transaction": "x", "action": action}
        )
        reply = asyncio.run(ns["recapture"](body))
        if action == "capture":
            assert reply["recaptured"]
        else:
            assert reply["held"] == (action != "release")
    assert engine.events == ["hold", "capture", "x", "release"]
