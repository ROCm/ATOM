# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The last PP stage's completions, sent by its runner in forward order from one
thread (ATOM_PP_RUNNER_REPORTS): each waits for the event queued with it (a
step's sampled ids landing on the host), then goes out."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable

import zmq

from atom.distributed.pp_transport import PPKVStatusPush, completion_payload
from atom.model_engine.output_transfer import D2HQueue
from atom.utils import envs
from atom.utils.host_wait import wait_event

logger = logging.getLogger("atom")

# Reports queued at most; the head's in-flight cap keeps far fewer queued.
MAX_QUEUED = 64
_LINGER_MS = 1000


def _exit_worker() -> None:
    # Whatever the forward thread waits in; the engine core's runner monitor
    # then sees the worker die and shuts the engine down.
    os._exit(1)


class PPReporter:
    """Sends completions to the head off the forward's thread, oldest first,
    each once its event completed; a failure runs `on_error`."""

    def __init__(
        self,
        token_addr: str,
        copy_stream=None,
        *,
        on_error: Callable[[], None] = _exit_worker,
        max_queued: int = MAX_QUEUED,
    ) -> None:
        # The thread is its only user once started: a zmq socket is single-threaded.
        self._sock = zmq.Context.instance().socket(zmq.PUSH)
        self._sock.connect(token_addr)
        # Read here: a bad value fails the stage's start, not a report.
        self._poll_us = envs.ATOM_HOST_WAIT_POLL_US
        # Deferred sampled ids: sent by the forward thread, received by this
        # one; the lock keeps the two apart (`send_ids`, `complete_ids_after`).
        self._ids = D2HQueue(None, copy_stream)
        self._ids_lock = threading.Lock()
        self._on_error = on_error
        self._max_queued = max_queued
        self._cond = threading.Condition()
        self._queue: deque = deque()
        self._error: BaseException | None = None
        self._closing = False
        # Set by `drain` or `close`: a failure is then only logged.
        self._stopping = False
        self._deadline: float | None = None  # the last drain's
        self._thread = threading.Thread(
            target=self._run, name="pp-reporter", daemon=True
        )
        self._thread.start()

    def after(self, done, send: Callable[[], None]) -> None:
        """Run `send()` on the thread once `done` (an event, or None) completed;
        blocks while `max_queued` are queued."""
        with self._cond:
            while len(self._queue) >= self._max_queued and self._error is None:
                self._cond.wait()
            self._raise_error()
            self._queue.append((done, send))
            self._cond.notify_all()

    def complete(self, req_ids, out=None) -> None:
        """Send the head `req_ids`' completion (`out` None: no output) in turn."""
        # Pickled now: the next forward may rewrite buffers `out` refers to.
        payload = completion_payload(req_ids, out)
        self.after(None, lambda: self._sock.send(payload, copy=False))

    def complete_after(self, done, req_ids, build: Callable[[], object]) -> None:
        """Send `req_ids`' completion with `build()`'s output once `done` completed."""
        req_ids = tuple(req_ids)
        self.after(
            done,
            lambda: self._sock.send(completion_payload(req_ids, build()), copy=False),
        )

    def send_ids(self, sampled, ready):
        """Forward thread: queue `sampled`'s copy to the host after `ready`;
        -> the copy's event (None for a host-mirrored output)."""
        with self._ids_lock:
            return self._ids.send(sampled, ready=ready)

    def complete_ids_after(self, done, req_ids, build: Callable[[object], object]):
        """Send `req_ids`' completion with `build(ids)`'s output once `done`
        completed, `ids` the oldest sampled ids `send_ids` queued."""

        def output():
            with self._ids_lock:
                ids = self._ids.receive()
            return build(ids)

        self.complete_after(done, req_ids, output)

    def check(self) -> None:
        """Raise if a report failed."""
        with self._cond:
            self._raise_error()

    def drain(self, timeout: float) -> bool:
        """Shutdown: wait up to `timeout` s for every queued report to go out;
        False, logged, if some are left or one failed."""
        with self._cond:
            self._stopping = True
            self._deadline = time.monotonic() + timeout
            while self._queue and self._error is None:
                left = self._deadline - time.monotonic()
                if left <= 0:
                    logger.warning(
                        "PP reporter: %d report(s) unsent after %.0fs",
                        len(self._queue),
                        timeout,
                    )
                    return False
                self._cond.wait(left)
            if self._error is not None:
                logger.error(
                    "PP reporter: %d report(s) unsent at shutdown: %r",
                    len(self._queue),
                    self._error,
                )
                return False
        return True

    def close(self, timeout: float) -> None:
        """Send what is queued, then stop the thread: `timeout` s at most, and no
        later than the drain's deadline while reports are left."""
        with self._cond:
            self._stopping = self._closing = True
            self._cond.notify_all()
            if self._queue and self._deadline is not None:
                timeout = min(timeout, max(0.0, self._deadline - time.monotonic()))
        self._thread.join(timeout)
        if self._thread.is_alive():
            logger.warning(
                "PP reporter: %d report(s) unsent at close", len(self._queue)
            )

    def _raise_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("the last PP stage's reporter failed") from self._error

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._queue and not self._closing:
                        self._cond.wait()
                    if not self._queue:
                        return
                    done, send = self._queue[0]
                if done is not None:
                    wait_event(done, self._poll_us)
                send()
                with self._cond:
                    self._queue.popleft()
                    self._cond.notify_all()
        except BaseException as exc:
            logger.exception("PP reporter: a report failed; the stage stops")
            with self._cond:
                self._error = exc
                self._cond.notify_all()
                stopping = self._stopping
            if not stopping:
                self._on_error()
        finally:
            self._sock.close(linger=_LINGER_MS)


class PPRunnerReports:
    """What one PP stage's runner reports to the head itself
    (ATOM_PP_RUNNER_REPORTS): the last stage's completions (`reporter`) and a
    later stage's KV status (`kv_push`); either is None where the stage does not."""

    def __init__(self) -> None:
        self.reporter: PPReporter | None = None
        self.kv_push: PPKVStatusPush | None = None

    def check(self) -> None:
        """Raise if a completion report failed."""
        if self.reporter is not None:
            self.reporter.check()

    def drain(self, timeout: float) -> bool:
        """Wait up to `timeout` s for the queued completions; False if some are left."""
        return self.reporter is None or self.reporter.drain(timeout)

    def close(self, timeout: float) -> None:
        """Send what is queued (completions within `timeout` s), then close both."""
        if self.reporter is not None:
            self.reporter.close(timeout)
        if self.kv_push is not None:
            self.kv_push.close()
