# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""The engine-core managers must agree on the state their output thread reads.

`CoreManager` spawns its engines one way and `DisaggCoreManager` another, so
the subclass cannot run the base `__init__`. It used to hand-copy the field
block instead, and the copy drifted: `_flush_stream_batch_fn` was added to the
copy and to the API server that assigns it, but not to the base class. Nothing
failed loudly -- the server path assigns the hook before the first request and
the disagg path had it from the copy, so only the offline entrypoint was left
without it. There, the output thread raised `AttributeError` on the first
streamed token and died, the engine kept producing tokens nobody collected,
and CI reported it a day later as a 60-minute timeout.

These tests pin the invariant rather than that one field: whatever the output
thread reads off `self`, both managers must provide.
"""

import ast
import asyncio
import pathlib
import pickle
import unittest
import uuid
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import test_collective_rpc_transport as rpc
import zmq

from atom.config import KVEventsConfig
from atom.entrypoints.openai import api_server
from atom.model_engine.engine_core_mgr import CoreManager, DisaggCoreManager
from atom.model_engine.engine_core_protocol import EngineCoreRequestType
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.request import EngineDeadError
from atom.rollout.async_engine import AsyncLLMEngine
from atom.structured_output.validation import WorkerGrammarPreflight

MODULE_PATH = pathlib.Path(CoreManager.__module__.replace(".", "/") + ".py")
SOURCE = pathlib.Path(__file__).resolve().parent.parent / MODULE_PATH
TREE = ast.parse(SOURCE.read_text())


def _self_attributes_read_by(func_name: str) -> set[str]:
    """Names read off `self` inside `func_name`, wherever it is nested.

    Derived from the source rather than hardcoded so that a newly added read
    is covered the day it lands -- which is the whole failure mode here.
    """
    for node in ast.walk(TREE):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return {
                n.attr
                for n in ast.walk(node)
                if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id == "self"
                and isinstance(n.ctx, ast.Load)
            }
    raise AssertionError(f"{func_name} not found in {SOURCE}")


def _calls_shared_initialiser(cls) -> bool:
    """Whether `cls.__init__` routes through `_init_shared_state`."""
    for node in ast.walk(TREE):
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__:
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "__init__":
                    return any(
                        isinstance(c, ast.Call)
                        and isinstance(c.func, ast.Attribute)
                        and c.func.attr == "_init_shared_state"
                        for c in ast.walk(fn)
                    )
    raise AssertionError(f"{cls.__name__}.__init__ not found")


def _bare_manager(cls, **kwargs):
    """A manager with its shared state set up and no engine processes spawned."""
    mgr = cls.__new__(cls)
    mgr._init_shared_state(
        SimpleNamespace(
            dp_load_balance="round_robin",
            tp_world_size=1,
            prefill_context_parallel_size=1,
            keep_finished_outputs=kwargs.get("keep_finished_outputs", False),
            asyncio_mode=kwargs.get("asyncio_mode", False),
            kv_events_config=KVEventsConfig(),
            enable_dwdp=kwargs.get("enable_dwdp", False),
        ),
        label=cls.__name__,
        local_engine_count=kwargs.get("local_engine_count", 2),
    )
    return mgr


class OutputThreadStateTest(unittest.TestCase):
    """Fields the output thread reads must exist before the thread starts."""

    def setUp(self):
        self.managers = [_bare_manager(CoreManager), _bare_manager(DisaggCoreManager)]
        self.addCleanup(self._terminate)

    def test_health_detects_nested_failure_even_when_all_cores_are_alive(self):
        for mgr in self.managers:
            mgr.engine_core_processes = [SimpleNamespace(is_alive=lambda: True)] * 2
            self.assertTrue(mgr.is_healthy())
            mgr._engine_failed.set()
            self.assertFalse(mgr.is_healthy())

    def test_health_requires_every_local_core_and_open_manager(self):
        for mgr in self.managers:
            mgr.engine_core_processes = []
            self.assertFalse(mgr.is_healthy())
            mgr.engine_core_processes = [
                SimpleNamespace(is_alive=lambda: True),
                SimpleNamespace(is_alive=lambda: False),
            ]
            self.assertFalse(mgr.is_healthy())
            mgr.engine_core_processes = [SimpleNamespace(is_alive=lambda: True)]
            mgr._closed = True
            self.assertFalse(mgr.is_healthy())

    def test_shutdown_frame_marks_unhealthy_before_cleanup(self):
        mgr = self.managers[0]
        mgr.engine_core_processes = [SimpleNamespace(is_alive=lambda: True)]
        url = f"inproc://failure-{uuid.uuid4().hex}"
        receiver = mgr.ctx.socket(zmq.PULL)
        receiver.bind(url)
        sender = mgr.ctx.socket(zmq.PUSH)
        sender.connect(url)
        observed = []
        mgr._shutdown_engine_core_rank = lambda rank: observed.append(mgr.is_healthy())
        thread = mgr._create_output_thread(0, receiver, url + "-shutdown")
        thread.start()
        try:
            sender.send(pickle.dumps((EngineCoreRequestType.SHUTDOWN, None)))
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
            self.assertEqual(observed, [False])
        finally:
            sender.close(linger=0)

    def test_finished_sequences_are_queued_only_if_the_config_keeps_them(self):
        # Off by default: online front ends take every output through the
        # callbacks, and a queued Sequence would stay for the process's life.
        # asyncio_mode reads the queue, so it keeps them too.
        for keep, asyncio_mode in ((True, False), (False, True), (False, False)):
            mgr = _bare_manager(
                CoreManager, keep_finished_outputs=keep, asyncio_mode=asyncio_mode
            )
            self.addCleanup(mgr.ctx.term)
            mgr._deliver_terminal_output = lambda seq: False
            mgr._release_seq = lambda seq_id: None
            mgr._shutdown_engine_core_rank = lambda rank: None
            url = f"inproc://outputs-{uuid.uuid4().hex}"
            receiver = mgr.ctx.socket(zmq.PULL)
            receiver.bind(url)
            sender = mgr.ctx.socket(zmq.PUSH)
            sender.connect(url)
            thread = mgr._create_output_thread(0, receiver, url + "-shutdown")
            thread.start()
            try:
                seqs = [SimpleNamespace(id=7)]
                sender.send(pickle.dumps((EngineCoreRequestType.ADD, seqs)))
                sender.send(pickle.dumps((EngineCoreRequestType.SHUTDOWN, None)))
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
                self.assertEqual(
                    mgr.outputs_queue.qsize(), 2 if keep or asyncio_mode else 0
                )
            finally:
                sender.close(linger=0)

    def _terminate(self):
        for mgr in self.managers:
            mgr.ctx.term()

    def test_every_attribute_the_output_thread_reads_is_initialised(self):
        reads = _self_attributes_read_by("process_outputs_socket")
        self.assertIn(
            "_flush_stream_batch_fn",
            reads,
            "the regression this guards is gone; retarget or drop this test",
        )
        for mgr in self.managers:
            for attr in sorted(reads):
                # Methods resolve on the class, so only instance state is at
                # risk of being missed by an initialiser.
                if callable(getattr(type(mgr), attr, None)):
                    continue
                self.assertTrue(
                    hasattr(mgr, attr),
                    f"{type(mgr).__name__} never initialises self.{attr}, which "
                    f"process_outputs_socket reads -- the output thread will "
                    f"die on the first output and take every response with it",
                )

    def test_stream_flush_hook_defaults_to_absent(self):
        """It stays None until the API server resolves it; offline never does."""
        for mgr in self.managers:
            self.assertIsNone(mgr._flush_stream_batch_fn)

    def test_kv_event_sources_are_built_with_the_shared_state(self):
        """`/kv_event_sources` serves what the manager built, under either
        manager; with events off there is no publisher to report."""
        for mgr in self.managers:
            self.assertEqual(mgr.kv_event_sources, {})

    def test_load_accounting_is_sized_for_the_engine_count(self):
        mgr = _bare_manager(CoreManager, local_engine_count=4)
        self.addCleanup(mgr.ctx.term)
        self.assertEqual(mgr._rank_reqs, [0] * 4)
        self.assertEqual(mgr._rank_tokens, [0] * 4)
        self.assertEqual(mgr.local_engine_count, 4)


class RankDeathTest(unittest.TestCase):
    """One engine's death stops only that engine -- except under DWDP, where
    every engine reads the others' experts and all of them must stop."""

    def _manager(self, enable_dwdp):
        mgr = _bare_manager(CoreManager, local_engine_count=4, enable_dwdp=enable_dwdp)
        self.addCleanup(mgr.ctx.term)
        mgr.input_sockets = [object()] * 4
        stopped = []
        mgr._shutdown_engine_core_rank = stopped.append
        return mgr, stopped

    def _send_shutdown_from_rank(self, mgr, rank):
        url = f"inproc://rank-death-{uuid.uuid4().hex}"
        receiver = mgr.ctx.socket(zmq.PULL)
        receiver.bind(url)
        sender = mgr.ctx.socket(zmq.PUSH)
        sender.connect(url)
        thread = mgr._create_output_thread(rank, receiver, url + "-shutdown")
        thread.start()
        try:
            sender.send(pickle.dumps((EngineCoreRequestType.SHUTDOWN, None)))
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
        finally:
            sender.close(linger=0)

    def test_a_rank_that_reports_its_death_stops_every_rank_only_under_dwdp(self):
        for enable_dwdp, expected in ((False, [2]), (True, [0, 1, 2, 3])):
            mgr, stopped = self._manager(enable_dwdp)
            self._send_shutdown_from_rank(mgr, 2)
            self.assertFalse(mgr.is_healthy())
            self.assertEqual(stopped, expected)

    def test_a_killed_engine_process_stops_every_rank_under_dwdp(self):
        # SIGKILL leaves no SHUTDOWN frame; only the process exit says so.
        import multiprocessing
        import time

        ctx = multiprocessing.get_context("spawn")
        procs = [ctx.Process(target=time.sleep, args=(60,)) for _ in range(4)]
        for proc in procs:
            proc.start()
        self.addCleanup(lambda: [p.kill() or p.join() for p in procs])
        mgr, stopped = self._manager(enable_dwdp=True)
        mgr.engine_core_processes = procs
        mgr._start_rank_death_watch()
        self.assertTrue(mgr.is_healthy())
        procs[2].kill()
        deadline = time.monotonic() + 10
        while len(stopped) < 4 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(mgr.is_healthy())
        self.assertEqual(stopped, [0, 1, 2, 3])

    def test_a_death_during_the_registration_loses_no_request(self):
        mgr, _ = self._manager(False)
        ended, death = [], Thread(target=self._send_shutdown_from_rank, args=(mgr, 1))

        def seqs():  # read between the check for a dead engine and the registration
            death.start()
            death.join(timeout=0.5)
            yield SimpleNamespace(id=7, stream_callback=ended.append)

        mgr._register_callbacks(seqs())
        death.join(timeout=10)
        self.assertEqual([output.request_id for output in ended], [7])

    def test_offline_generate_raises_instead_of_returning_a_part(self):
        for kind, *media in ([""], ["_multimodal", [None]], ["_hidden_states"]):
            mgr, _ = self._manager(False)
            mgr.keep_finished_outputs = True
            mgr.outputs_queue.put([])
            self._send_shutdown_from_rank(mgr, 1)
            mgr.outputs_queue.get = mgr.outputs_queue.queue.popleft
            engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
            engine.core_mgr, engine.add_request = mgr, Mock()
            engine.io_processor = Mock(postprocess=lambda seqs: {0: "done"})
            with self.subTest(kind), self.assertRaises(EngineDeadError):
                getattr(engine, f"generate{kind}")([[1], [2]], ["a", "b"], *media)

    def test_a_death_while_a_grammar_is_prepared_is_a_503(self):
        def worker_dead(rank, payload, copy=False):  # its engine still answers
            out = Mock(put_nowait=lambda r: mgr._route_utility_response(rank, r[1]))
            handler = EngineUtilityHandler(rpc._mgr(1, procs=[rpc._Dead()]), out)
            handler._handle_collective_rpc(pickle.loads(payload)[1])

        engine_dies = lambda *_, **kw: self._send_shutdown_from_rank(mgr, 0)
        prepare = lambda *_, **kw: preflight.prepare("{}", None)
        with patch.object(api_server, "configure_request", prepare):
            for send in (worker_dead, engine_dies):
                mgr, _ = self._manager(False)
                mgr.control_sockets, mgr._send_control = [None], send
                preflight = WorkerGrammarPreflight(Mock(core_mgr=mgr), None, None)
                preflight.fingerprint = "tokenizer"
                configured = api_server._configure_structured_output(None, {}, None)
                with self.subTest(send), self.assertRaises(api_server.ServerAborted):
                    asyncio.run(asyncio.wait_for(configured, 10))
        with self.assertRaises(EngineDeadError):
            mgr.collective_rpc("ping", timeout=1)

    def test_failing_callbacks_hold_nothing_back_and_a_death_counts_once(self):
        mgr, stopped = self._manager(False)
        mgr.keep_finished_outputs, ended, lock = True, [], mgr._callbacks_lock
        fail = mgr._flush_stream_batch_fn = Mock(side_effect=OSError)
        callbacks = {1: fail, 2: lambda output: ended.append(lock.locked())}
        seqs = [SimpleNamespace(id=i, stream_callback=callbacks[i]) for i in callbacks]
        mgr._register_callbacks(seqs)
        self._send_shutdown_from_rank(mgr, 1)
        self._send_shutdown_from_rank(mgr, 0)
        self.assertEqual((stopped, mgr.outputs_queue.qsize()), ([1, 0], 1))
        # Called once and without the lock; a later output finds no callback.
        self.assertEqual((ended, mgr._seq_id_to_callback), ([False], {}))
        with self.assertRaises(EngineDeadError):
            DisaggCoreManager.add_request(mgr, seqs)


class _FakeEngineProcess:
    def __init__(self, rank):
        self.sentinel = rank

    def start(self):
        pass

    def is_alive(self):
        return True


class _FakeSocket:
    def recv_multipart(self):
        return [b"identity", b""]

    def close(self, linger=None):
        pass


@pytest.mark.parametrize("manager", [CoreManager, DisaggCoreManager])
def test_launch_starts_the_rank_death_watch(monkeypatch, manager):
    import torch

    from atom.model_engine import engine_core_mgr as ecm

    started = []

    class FakeThread:
        def __init__(self, *args, name=None, **kwargs):
            self.name = name

        def start(self):
            started.append(self.name)

    def launch(config, dp_rank, local_dp_rank, addresses=None):
        url = f"inproc://launch-{dp_rank}"
        addresses = dict.fromkeys(
            ("input_address", "output_address", "control_address"), url
        )
        return _FakeEngineProcess(dp_rank), addresses, local_dp_rank

    monkeypatch.setattr(
        torch.multiprocessing, "get_start_method", lambda allow_none=False: "spawn"
    )
    monkeypatch.setattr(ecm, "disaggregated_kv_role", lambda config: None)
    monkeypatch.setattr(ecm, "layout_engines", lambda config: [(0, 0), (1, 1)])
    monkeypatch.setattr(ecm, "engine_config", lambda config, *ranks: config)
    monkeypatch.setattr(ecm, "launch_engine_core", launch)
    monkeypatch.setattr(ecm.multiprocessing, "Process", Mock())
    monkeypatch.setattr(DisaggCoreManager, "_wait_for_single_ready", Mock())
    monkeypatch.setattr(ecm, "make_zmq_socket", lambda *a, **kw: _FakeSocket())
    monkeypatch.setattr(ecm, "Thread", FakeThread)
    monkeypatch.setattr(
        CoreManager, "_start_distributed_store", lambda self, config, **kw: None
    )
    monkeypatch.setattr(CoreManager, "_wait_for_all_ready_signals", lambda self: None)
    monkeypatch.setattr(
        CoreManager,
        "_create_output_thread",
        lambda self, *a: SimpleNamespace(start=lambda: None),
    )
    config = SimpleNamespace(
        pipeline_parallel_size=1,
        parallel_config=SimpleNamespace(is_multinode_dp=False, data_parallel_size=2),
        enable_dp_attention=False,
        is_multinode_tp=False,
        dp_load_balance="round_robin",
        tp_world_size=1,
        prefill_context_parallel_size=1,
        keep_finished_outputs=False,
        asyncio_mode=False,
        kv_events_config=KVEventsConfig(),
        max_num_seqs=4,
        enable_dwdp=False,
    )
    config.disagg_constrained = config.disagg_prefill_max_num_seqs = None
    config.torch_profiler_dir = None
    with rpc.stubbed_aiter():
        mgr = manager(config)
    try:
        assert len(mgr.engine_core_processes) == 2
        assert f"{mgr.label}-rank-death" in started
    finally:
        mgr._finalizer.detach()
        mgr.ctx.term()


class SharedInitialiserIsTheOnlyPathTest(unittest.TestCase):
    """Neither manager may go back to hand-copying the field block."""

    def test_both_managers_call_the_shared_initialiser(self):
        for cls in (CoreManager, DisaggCoreManager):
            self.assertTrue(
                _calls_shared_initialiser(cls),
                f"{cls.__name__}.__init__ must call _init_shared_state rather "
                f"than assigning the shared fields itself; a second copy of "
                f"that block is what drifted last time",
            )

    def test_subclass_does_not_override_the_shared_initialiser(self):
        self.assertIs(
            DisaggCoreManager._init_shared_state,
            CoreManager._init_shared_state,
            "overriding _init_shared_state reintroduces the two-copies problem",
        )


if __name__ == "__main__":
    unittest.main()
