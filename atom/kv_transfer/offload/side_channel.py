# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The side channel (`ATOM_OFFLOAD_MIDFORWARD_LOAD`): KV connector metadata the
engine sends its workers beside the RPC stream, for loads it starts while they
are inside a forward.

`AsyncIOProc` and `AsyncIOProcManager` each hold their end as `side_channel`; the
worker's is told of every RPC, the engine's of every reply a `call_func` waits for.
Where there is no channel, both hold a `NoSideChannel`.
"""

import pickle
import threading
import time
from contextlib import contextmanager, nullcontext

import zmq

from atom.model_engine.block_table_codec import FORWARD_RPC
from atom.utils import make_zmq_socket

# The RPCs a side load can run beside (not `prefill_forward`: its engine runs no step
# hooks).
FORWARD_RPCS = frozenset({FORWARD_RPC, "dummy_execution"})
_NOTHING = nullcontext()


class NoSideChannel:
    """Either end without the switch, or with TP ranks on another node."""

    sockets = ()

    def before_rpc(self, func_name: str) -> None:
        pass

    def around_rpc(self, func_name: str):
        return _NOTHING

    def after_reply(self, func_name: str) -> None:
        pass

    def close(self) -> None:
        pass


class WorkerSideChannel:
    """The end of `worker` (an `AsyncIOProc`): its own thread runs what arrives."""

    def __init__(self, worker, addr: str):
        self._worker = worker
        # Keeps its `process_kvconnector_output` apart from the RPC loop's.
        self._lock = threading.Lock()
        self._num_forwards = 0  # that the RPC loop has run
        self._error: BaseException | None = None  # that the RPC loop raises
        self._closed = False
        threading.Thread(target=self._receive, args=(addr,), daemon=True).start()

    def before_rpc(self, func_name: str) -> None:
        """Raise the failure of a load. Before "exit" closes the runners, let no
        further load start and wait for a running one."""
        if self._error is not None:
            raise RuntimeError(
                f"{self._worker.label}: KV connector metadata sent beside a "
                "forward failed"
            ) from self._error
        if func_name == "exit":
            # Closed before the wait: the lock is unfair, and the receiver
            # could take it again for a queued load before this thread does.
            self._closed = True
            with self._lock:  # waits for a load that is running
                pass

    @contextmanager
    def around_rpc(self, func_name: str):
        """Around the runner's call: locks out the other thread's loads during the RPC
        loop's own, and counts a forward before its reply leaves."""
        with self._lock if func_name == "process_kvconnector_output" else _NOTHING:
            yield
        self._num_forwards += func_name in FORWARD_RPCS

    def _stopped(self) -> bool:
        """Whether no more loads are taken: "exit" came, or the process or a runner
        is exiting. SIGTERM runs the runner's `exit` alone, as the runner installs
        its handler after the process's (`init_exit_handler`)."""
        return self._closed or not all(
            obj.still_running for obj in (self._worker, *self._worker.runners)
        )

    def _receive(self, addr: str) -> None:
        """Run the metadata on this thread. Submitting a load only queues copy
        jobs. A failure ends the channel.

        With rank 0's reply a forward is launched for the engine, and a load it
        sends then may go into what that forward uses. A TP rank still launching
        it finishes first, so that what orders the load behind it (the forward's
        stream, or a fence recorded as the load starts) covers all of it."""
        with (
            zmq.Context() as ctx,
            make_zmq_socket(ctx, addr, zmq.PULL, bind=False, linger=0) as socket,
        ):
            while self._worker.still_running:
                if not socket.poll(timeout=1000):
                    continue
                num_forwards, meta = pickle.loads(socket.recv())
                while self._num_forwards < num_forwards:
                    if self._stopped():
                        return
                    time.sleep(1e-4)
                try:
                    with self._lock:
                        # Under the lock: a stop may arrive while this waits for it.
                        if self._stopped():
                            return
                        for runner in self._worker.runners:
                            runner.process_kvconnector_output(meta)
                except BaseException as exc:  # noqa: BLE001 - raised by busy_loop
                    self._error = exc
                    return


class EngineSideChannel:
    """The engine's end: a PUSH socket to each worker."""

    def __init__(self, ctx: zmq.Context, addrs: list[str]):
        self.sockets = tuple(
            make_zmq_socket(ctx, addr, zmq.PUSH, bind=True, linger=0) for addr in addrs
        )
        for sock in self.sockets:
            # Every worker connects at startup: one that does not take a send
            # is broken, and `zmq.Again` then fails the engine instead of
            # hanging it.
            sock.setsockopt(zmq.SNDTIMEO, 2000)
        self._num_forwards = 0  # that the engine has a reply for

    def after_reply(self, func_name: str) -> None:
        self._num_forwards += func_name in FORWARD_RPCS

    def send(self, meta) -> None:
        """Hand KV connector metadata to every worker, which reads it while it
        runs a forward. It carries the number of forwards replied to, which a
        worker runs before it takes the metadata."""
        payload = pickle.dumps((self._num_forwards, meta))
        for sock in self.sockets:
            sock.send(payload)

    def close(self) -> None:
        for sock in self.sockets:
            sock.close(linger=0)
