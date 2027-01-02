# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The console log on a thread of its own (ATOM_LOG_THREAD)."""

import logging
import logging.handlers
import multiprocessing.util
import os
import queue
import threading


class ThreadedConsoleHandler(logging.handlers.QueueHandler):
    """`console` writes the lines on a thread of this handler's own, in the order
    they were logged.

    A warning or an error is still written before its call returns, because
    `os._exit()` may follow. Where the thread is gone, in a forked child and in
    the last exit hooks, the caller writes, as without the switch.
    """

    # How long a warning or an error waits to be written: a disk may hang.
    WAIT_S = 5
    # Waiting lines, about 0.9 KB each. A line below a warning past them is dropped.
    MAX_LINES = 10_000

    def __init__(self, console: logging.Handler) -> None:
        super().__init__(queue.SimpleQueue())
        self._console = console
        self._stopped = False  # the thread is gone: callers write
        self._dropped = 0  # since the last line that was queued
        self._writing = threading.Lock()
        self._writer = threading.Thread(
            target=self._write, name="atom-log", daemon=True
        )
        self._writer.start()
        # Not `atexit`: a forked multiprocessing child ends without it.
        self._at_exit = multiprocessing.util.Finalize(None, self._stop, exitpriority=-1)
        # A child forked during a write would wait for the stream's lock forever.
        os.register_at_fork(
            before=self._writing.acquire,
            after_in_parent=self._writing.release,
            after_in_child=self._forked,
        )

    def _write(self) -> None:
        while (item := self.queue.get()) is not None:
            if isinstance(item, threading.Event):
                item.set()
            else:
                with self._writing:
                    self._console.handle(item)

    def _forked(self) -> None:
        self._stopped = True
        self._writing.release()

    def _stop(self) -> None:
        self.queue.put(None)
        self._writer.join()
        with self.lock:  # what was logged meanwhile goes ahead of any further line
            self._writer = threading.current_thread()
            self._report_dropped()
            self._drain()
            self._stopped = True
            self._drain()  # a `__del__` may have logged in between

    def _drain(self) -> None:
        while not self.queue.empty():  # a `__del__` may log while it is written
            self.queue.put(None)
            self._write()

    def _report_dropped(self) -> None:
        if self._dropped:
            text = "%d log lines were dropped here: the log's disk or pipe is too slow"
            args = (logging.WARNING, __file__, 0, text, (self._dropped,), None)
            self.queue.put(logging.LogRecord("atom", *args))
            self._dropped = 0

    def emit(self, record: logging.LogRecord) -> None:
        if self._stopped:
            self._console.handle(record)
        elif record.levelno < logging.WARNING and self.queue.qsize() >= self.MAX_LINES:
            self._dropped += 1
        else:
            self._report_dropped()
            super().emit(record)

    def handle(self, record: logging.LogRecord) -> bool:
        handled = super().handle(record)
        if handled and record.levelno >= logging.WARNING:
            self.flush()  # not in `emit`: other threads' lines need its lock
        return handled

    def flush(self) -> None:
        """Wait until what was logged so far is written, `WAIT_S` at most."""
        # Not on the writer: a garbage collection there can run a `__del__` that logs.
        if threading.current_thread() is self._writer:
            return
        with self.lock:
            if self._stopped:
                return
            written = threading.Event()
            self.queue.put(written)
        written.wait(self.WAIT_S)
