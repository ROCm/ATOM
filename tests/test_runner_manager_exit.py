# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An EngineCore must exit once its busy loop returns.

`AsyncIOProcManager` owns the broadcast `MessageQueue`, whose zmq context was
only ever torn down by the queue's `__del__`. When the manager is reclaimed by
the interpreter's final GC pass, GC clears the weakrefs pyzmq tracks the
context's sockets with before running `__del__`; `ctx.destroy()` then skips the
still-open socket and `zmq_ctx_term` waits for it forever. The EngineCore stays
alive until something SIGKILLs it.
"""

import inspect
import os
import selectors
import subprocess
import sys
import textwrap

import pytest
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.model_engine.async_proc import AsyncIOProcManager

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

# A manager in a reference cycle holding a queue shaped like aiter's
# `MessageQueue`: a context with an XPUB socket, destroyed in `close()`, which
# `__del__` calls.
_CHILD = textwrap.dedent("""
    import atexit, os, sys, tempfile
    import zmq
    sys.path.insert(0, {tests_dir!r})
    from aiter_stub import stubbed_aiter
    with stubbed_aiter():
        from atom.model_engine.async_proc import AsyncIOProcManager

    class Queue:
        def __init__(self):
            self.context = zmq.Context()
            self.local_socket = self.context.socket(zmq.XPUB)
            path = os.path.join(tempfile.mkdtemp(), "mq")
            self.local_socket.bind("ipc://" + path)

        def close(self):
            if self.context is not None:
                self.context.destroy(linger=0)
                self.context = None

        def __del__(self):
            self.close()

    mgr = object.__new__(AsyncIOProcManager)
    mgr.label = "test"
    mgr.rpc_broadcast_mq = Queue()
    mgr.cycle = mgr
    if sys.argv[1] == "registered":
        atexit.register(mgr._close_broadcast_queue)
    del mgr
    print("ready", flush=True)
    """)


def _exits(mode: str, timeout: float = 10, start_timeout: float = 300) -> bool:
    """Whether the child exits within `timeout` of finishing its script.

    Timed from the child's "ready" line, so a slow torch import is not
    mistaken for the hang; reaching that line is bounded by `start_timeout`."""
    child = _CHILD.format(tests_dir=TESTS_DIR)
    proc = subprocess.Popen(
        [sys.executable, "-c", child, mode], stdout=subprocess.PIPE, text=True
    )
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            started = sel.select(start_timeout)
        assert started, f"child did not start within {start_timeout}s"
        assert proc.stdout.readline().strip() == "ready", "child failed to start"
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    finally:
        proc.kill()
        proc.wait()
    assert proc.returncode == 0
    return True


def test_the_process_exits_when_the_queue_is_closed_at_exit():
    assert _exits("registered")


def test_without_the_exit_hook_the_process_hangs():
    """Control: the fixture reproduces the hang. If this starts passing, pyzmq
    no longer loses the socket in GC and the hook may be unnecessary."""
    assert not _exits("unregistered")


def test_the_manager_registers_the_hook():
    source = inspect.getsource(AsyncIOProcManager.__init__)
    assert "atexit.register(self._close_broadcast_queue)" in source


def test_a_queue_without_close_is_left_alone():
    """Older aiter's queue has no `close()`; the hook still frees the shm."""
    mgr = object.__new__(AsyncIOProcManager)
    mgr.label = "test"
    calls = []
    mgr._cleanup_shared_memory = lambda: calls.append("shm")
    mgr.rpc_broadcast_mq = object()
    mgr._close_broadcast_queue()
    assert calls == ["shm"]


@pytest.mark.parametrize("error", [RuntimeError("boom"), OSError("gone")])
def test_a_failing_close_does_not_raise(error):
    mgr = object.__new__(AsyncIOProcManager)
    mgr.label = "test"
    mgr._cleanup_shared_memory = lambda: None

    def close():
        raise error

    mgr.rpc_broadcast_mq = type("Q", (), {"close": staticmethod(close)})()
    mgr._close_broadcast_queue()
