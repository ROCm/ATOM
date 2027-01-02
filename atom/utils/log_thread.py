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

    def __init__(self, console: logging.Handler) -> None:
        super().__init__(queue.SimpleQueue())
        self._console = console
        self._writing = threading.Lock()
        self._writer = threading.Thread(
            target=self._write, name="atom-log", daemon=True
        )
        self._writer.start()
        # Not `atexit`: a multiprocessing child ends without it.
        multiprocessing.util.Finalize(None, self._stop, exitpriority=-1)
        # A child forked during a write would wait for the stream's lock forever.
        os.register_at_fork(
            before=self._writing.acquire,
            after_in_parent=self._writing.release,
            after_in_child=self._writing.release,
        )

    def _write(self) -> None:
        while (item := self.queue.get()) is not None:
            if isinstance(item, threading.Event):
                item.set()
            else:
                with self._writing:
                    self._console.handle(item)

    def _stop(self) -> None:
        self.queue.put(None)
        self._writer.join()
        self.queue.put(None)
        self._write()  # what other threads logged meanwhile

    def emit(self, record: logging.LogRecord) -> None:
        if self._writer.is_alive():
            super().emit(record)
        else:
            self._console.handle(record)

    def handle(self, record: logging.LogRecord) -> bool:
        handled = super().handle(record)
        if handled and record.levelno >= logging.WARNING:
            self.flush()  # not in `emit`: other threads' lines need its lock
        return handled

    def flush(self) -> None:
        """Wait until what was logged so far is written, 5 s at most: a disk may hang."""
        # Not on the writer: a garbage collection there can run a `__del__` that logs.
        if self._writer.is_alive() and threading.current_thread() is not self._writer:
            written = threading.Event()
            self.queue.put(written)
            written.wait(5)
