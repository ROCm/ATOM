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
import os
import pathlib
import pickle
import signal
import time
import unittest
import uuid
from types import SimpleNamespace
from unittest import mock

import pytest
import zmq

from atom.config import KVEventsConfig
from atom.model_engine.engine_core_mgr import CoreManager, DisaggCoreManager
from atom.model_engine.engine_core_protocol import EngineCoreRequestType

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


def _calls_shared_initialiser(cls, method="_init_shared_state") -> bool:
    """Whether `cls.__init__` calls `method` (by default `_init_shared_state`)."""
    for node in ast.walk(TREE):
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__:
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "__init__":
                    return any(
                        isinstance(c, ast.Call)
                        and isinstance(c.func, ast.Attribute)
                        and c.func.attr == method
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
            pipeline_parallel_size=kwargs.get("pp", 1),
            parallel_config=SimpleNamespace(data_parallel_size=kwargs.get("dp", 1)),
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
                    mgr.outputs_queue.qsize(), 1 if keep or asyncio_mode else 0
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
    every engine reads the others' memory, under pipeline parallelism, where
    no stage runs without the others, under lockstep data parallelism, where
    every rank enters a collective each step, and in the prefill/decode pair:
    there all of them must stop."""

    def _manager(self, enable_dwdp, pp=1, cls=CoreManager, engines=4, dp=1):
        mgr = _bare_manager(
            cls, local_engine_count=engines, enable_dwdp=enable_dwdp, pp=pp, dp=dp
        )
        self.addCleanup(mgr.ctx.term)
        mgr.input_sockets = [object()] * engines
        stopped = []
        mgr._shutdown_engine_core_rank = stopped.append
        return mgr, stopped

    def _sleepers(self, count, ignore_sigterm=False):
        """`count` spawned processes, each sleeping once it is up."""
        import multiprocessing

        ctx = multiprocessing.get_context("spawn")
        ready = [ctx.Event() for _ in range(count)]
        # `exec` keeps the child from importing this module (and atom, whose
        # SIGTERM handler would decide how the child dies).
        code = (
            "import signal, time\n"
            + (
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                if ignore_sigterm
                else ""
            )
            + "ready.set()\n"
            "time.sleep(60)\n"
        )
        procs = [ctx.Process(target=exec, args=(code, {"ready": r})) for r in ready]
        for proc in procs:
            proc.start()

        def reap():
            for proc in procs:
                try:
                    proc.kill()
                    proc.join()
                except ValueError:  # already released by close()
                    pass

        self.addCleanup(reap)
        self.assertTrue(all(r.wait(timeout=60) for r in ready))
        return procs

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

    def test_a_rank_that_reports_its_death_stops_every_rank_under_dwdp_or_dp(self):
        for enable_dwdp, dp, expected in (
            (False, 1, [2]),
            (True, 4, [0, 1, 2, 3]),
            # Lockstep DP: the survivors would wait in a collective forever.
            (False, 4, [0, 1, 2, 3]),
        ):
            mgr, stopped = self._manager(enable_dwdp, dp=dp)
            self._send_shutdown_from_rank(mgr, 2)
            self.assertFalse(mgr.is_healthy())
            self.assertEqual(stopped, expected)

    def test_a_pipeline_stage_that_reports_its_death_stops_every_stage(self):
        """The head would otherwise wait on batches no stage will finish."""
        mgr, stopped = self._manager(enable_dwdp=False, pp=4)
        self._send_shutdown_from_rank(mgr, 2)
        self.assertFalse(mgr.is_healthy())
        self.assertEqual(stopped, [0, 1, 2, 3])

    def test_a_dead_prefill_engine_stops_its_decode_engine_too(self):
        """Decode would otherwise hold its handed-over requests forever."""
        mgr, stopped = self._manager(
            enable_dwdp=False, cls=DisaggCoreManager, engines=2
        )
        self._send_shutdown_from_rank(mgr, 0)
        self.assertFalse(mgr.is_healthy())
        self.assertEqual(stopped, [0, 1])

    def test_the_prefill_decode_pair_arms_the_process_watch(self):
        self.assertTrue(
            _calls_shared_initialiser(DisaggCoreManager, "_start_rank_death_watch")
        )

    def test_a_death_reported_during_close_stops_nothing_more(self):
        mgr, stopped = self._manager(enable_dwdp=False, pp=4)
        mgr._closed = True
        mgr._on_engine_rank_dead(2)
        self.assertEqual(stopped, [])

    def test_a_death_reported_as_close_begins_starts_no_reaper(self):
        # close() takes the lock between the report's first check and its own.
        mgr, stopped = self._manager(enable_dwdp=False, pp=4)
        lock = mgr._reaper_lock

        class ClosingLock:
            def __enter__(self):
                mgr._closed = True
                return lock.__enter__()

            def __exit__(self, *exc):
                return lock.__exit__(*exc)

        mgr._reaper_lock = ClosingLock()
        with mock.patch("atom.model_engine.engine_core_mgr.Thread") as thread:
            mgr._on_engine_rank_dead(2)
        thread.assert_not_called()
        self.assertEqual(stopped, [])

    def test_a_worker_node_terminates_its_engines_after_the_first_exits(self):
        # Lockstep DP: survivors blocked on the dead one never read SHUTDOWN.
        procs = self._sleepers(3)
        mgr, _ = self._manager(enable_dwdp=False, dp=4, engines=3)
        mgr.engine_core_processes = procs
        procs[1].kill()
        with mock.patch.dict(os.environ, {"ATOM_SHUTDOWN_TIMEOUT_S": "0.2"}):
            mgr._stop_worker_node_engines_after_first_exit()
        self.assertEqual(
            [p.exitcode for p in procs],
            [-signal.SIGTERM, -signal.SIGKILL, -signal.SIGTERM],
        )

    def test_repeated_death_reports_start_one_reaper(self):
        # Each survivor's SHUTDOWN frame and the process watch report again.
        mgr, stopped = self._manager(enable_dwdp=False, pp=4)
        with mock.patch("atom.model_engine.engine_core_mgr.Thread") as thread:
            for rank in (2, 0, 1, 2):
                mgr._on_engine_rank_dead(rank)
        self.assertEqual(thread.call_count, 1)
        self.assertEqual(stopped, [0, 1, 2, 3])

    def test_a_killed_engine_process_stops_every_rank_under_dwdp(self):
        # SIGKILL leaves no SHUTDOWN frame; only the process exit says so.
        import multiprocessing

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

    def test_an_engine_that_ignores_shutdown_is_terminated_after_the_grace(self):
        # e.g. a stage blocked on a send to its dead peer never reads SHUTDOWN.
        procs = self._sleepers(4)
        mgr, stopped = self._manager(enable_dwdp=False, pp=4)
        mgr.engine_core_processes = procs
        with mock.patch.dict(os.environ, {"ATOM_SHUTDOWN_TIMEOUT_S": "0.2"}):
            mgr._on_engine_rank_dead(2)
            mgr._reaper.join(timeout=15)
        self.assertEqual(stopped, [0, 1, 2, 3])
        # SIGTERM, not the SIGKILL fallback, stopped these sleepers.
        self.assertEqual([p.exitcode for p in procs], [-signal.SIGTERM] * 4)

    def test_close_waits_for_the_reaper_before_releasing_the_processes(self):
        procs = [_StuckEngineProcess(), _StuckEngineProcess()]
        mgr, _ = self._manager(enable_dwdp=False, pp=2, engines=2)
        mgr.engine_core_processes = procs
        with mock.patch.dict(os.environ, {"ATOM_SHUTDOWN_TIMEOUT_S": "1"}):
            mgr._on_engine_rank_dead(1)  # the reaper now sits in a 1 s join
        mgr.input_sockets = []  # stand-ins: close() would close them
        with mock.patch.dict(os.environ, {"ATOM_SHUTDOWN_TIMEOUT_S": "0.1"}):
            mgr.close()
        self.assertFalse(mgr._reaper.is_alive())
        self.assertTrue(all(proc.closed for proc in procs))

    def test_an_engine_that_survives_sigterm_is_killed_after_the_grace(self):
        # An EngineCore traps SIGTERM (exit() and return); blocked on a dead
        # peer it would then live on until the server closes.
        procs = self._sleepers(2, ignore_sigterm=True)
        mgr, _ = self._manager(enable_dwdp=False, pp=2)
        mgr.engine_core_processes = procs
        with mock.patch.dict(os.environ, {"ATOM_SHUTDOWN_TIMEOUT_S": "1"}):
            mgr._on_engine_rank_dead(1)
            mgr._reaper.join(timeout=15)
        self.assertEqual([p.is_alive() for p in procs], [False] * 2)

    def test_the_reaper_stops_once_close_begins(self):
        """close() joins the processes itself: the reaper neither waits on the
        rest nor terminates any once `_closed` is set."""
        for closing_join in (0, 1):  # close() begins during this process's join
            mgr, _ = self._manager(enable_dwdp=False, pp=2, engines=2)
            procs = [_StuckEngineProcess(), _StuckEngineProcess()]
            joins = []

            def join(i, mgr=mgr, joins=joins, closing_join=closing_join):
                joins.append(i)
                mgr._closed = mgr._closed or i == closing_join

            for i, proc in enumerate(procs):
                proc.join = lambda timeout=None, i=i: join(i)
            mgr.engine_core_processes = procs
            mgr._on_engine_rank_dead(1)
            mgr._reaper.join(timeout=15)
            self.assertEqual(joins, list(range(closing_join + 1)))
            self.assertEqual([p.alive for p in procs], [True, True])

    def test_without_dwdp_pp_or_dp_no_process_watch_is_started(self):
        import threading

        mgr, _ = self._manager(enable_dwdp=False)
        mgr.engine_core_processes = [SimpleNamespace(sentinel=None)]
        mgr._start_rank_death_watch()
        self.assertFalse(
            [t for t in threading.enumerate() if t.name.endswith("-rank-death")]
        )


class _StuckEngineProcess:
    """Ignores SHUTDOWN until terminated; `join` blocks for its whole timeout
    while alive, and a closed handle raises as `multiprocessing` does."""

    pid = 0

    def __init__(self):
        self.alive, self.closed = True, False

    def _check(self):
        if self.closed:
            raise ValueError("process object is closed")

    def is_alive(self):
        self._check()
        return self.alive

    def join(self, timeout=None):
        self._check()
        if self.alive and timeout:
            time.sleep(timeout)

    def terminate(self):
        self._check()
        self.alive = False

    kill = terminate

    def close(self):
        self.closed = True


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


@pytest.mark.parametrize(
    "enable_dwdp,pp,dp", [(False, 1, 1), (True, 1, 2), (False, 2, 1), (False, 1, 2)]
)
def test_launch_starts_the_rank_death_watch_only_under_dwdp_pp_or_dp(
    monkeypatch, enable_dwdp, pp, dp
):
    """`CoreManager.__init__` arms the process watch once its engines are up;
    the watch starts a thread under DWDP, pipeline or data parallelism only."""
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
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(is_multinode_dp=False, data_parallel_size=dp),
        enable_dp_attention=False,
        is_multinode_tp=False,
        dp_load_balance="round_robin",
        tp_world_size=1,
        prefill_context_parallel_size=1,
        keep_finished_outputs=False,
        asyncio_mode=False,
        kv_events_config=KVEventsConfig(),
        max_num_seqs=4,
        enable_dwdp=enable_dwdp,
    )
    mgr = CoreManager(config)
    try:
        assert len(mgr.engine_core_processes) == 2 * pp
        assert [n for n in started if n.endswith("-rank-death")] == (
            ["Engine Core Mgr-rank-death"] if enable_dwdp or pp > 1 or dp > 1 else []
        )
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
