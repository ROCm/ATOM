# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A compute stream with a forward still running on it, for the offload load
fence tests: `torch.cuda` events behave as on a device, on CPU."""

from __future__ import annotations

import threading

import torch
from wait_helpers import WAIT_S


class _Event:
    def __init__(self, gpu: PendingForward) -> None:
        self._gpu = gpu
        self._stream = None
        gpu.events.append(self)

    def record(self, stream) -> None:
        if threading.get_ident() != self._gpu.runner:
            self._gpu.misuse.append("recorded off the runner thread")
        if self._gpu.fail_records:
            self._gpu.fail_records -= 1
            raise RuntimeError("sticky HIP error")
        self._stream = stream
        self._gpu.log.append("record")

    def synchronize(self) -> None:
        self._gpu.wait_for(self._stream)


class PendingForward:
    """`log` holds, in order, "record", "submit", "wait" and "write"."""

    def __init__(self, monkeypatch) -> None:
        self.runner = threading.get_ident()
        self.compute = object()
        self.events: list[_Event] = []
        self.log: list[str] = []
        self.writes: list = []
        # What broke the contract; every test asserts it stays empty.
        self.misuse: list[str] = []
        self.fail_records = 0
        self.fail_waits = False
        self._done = threading.Event()
        monkeypatch.setattr(torch.cuda, "Event", lambda *_, **__: _Event(self))
        monkeypatch.setattr(torch.cuda, "Stream", lambda *_, **__: object())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: self.compute)

    def finish(self) -> None:
        self._done.set()

    def wait_for(self, stream) -> None:
        self.log.append("wait")
        if self.fail_waits:
            raise RuntimeError("HIP error: an illegal memory access")
        if threading.get_ident() == self.runner:
            self.misuse.append("the runner thread waited")
        elif stream is not self.compute:
            # As on a device: an event nobody recorded, or recorded on another
            # stream, waits for no forward.
            self.misuse.append("waited on an event not behind the forward")
        elif not self._done.wait(WAIT_S):
            self.misuse.append("the forward never finished")

    def write(self, what) -> None:
        """A load writes `what`: KV blocks or a state slot."""
        self.log.append("write")
        self.writes.append(what)
        if not self._done.is_set():
            self.misuse.append(f"wrote {what} under the running forward")

    def watch(self, executor) -> None:
        """Log each job handed to a load executor."""
        submit = executor.submit

        def logged(*args, **kwargs):
            self.log.append("submit")
            return submit(*args, **kwargs)

        executor.submit = logged
