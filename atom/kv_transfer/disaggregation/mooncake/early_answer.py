# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P/D early handoff: P's scheduler tells P's front end when to answer.

With early handoff (ATOM_PD_EARLY_HANDOFF) P answers the router (NDJSON line
1) when its scheduler first schedules the request's prefill, not when the
request is dispatched to a DP rank. The decision is the Mooncake scheduler
connector's (`MooncakeConnectorScheduler`, in the engine-core process); the
answer is the API server's. This module carries one message between them, the
request's `transfer_id`, over a local ZMQ PUSH/PULL pair, so neither the
engine loops nor the request output path carry anything for it.

Every engine core of a P (each DP rank, or the PP head) runs on the API
server's host (early handoff is offered only without multi-node DP), so the
channel is an IPC socket named after the producer's handshake port, which is
unique per server on a host.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from collections.abc import Callable

import zmq

logger = logging.getLogger("atom")


def early_answer_address(handshake_port: int) -> str:
    """The channel of the P whose Mooncake producer uses `handshake_port`."""
    return f"ipc://{tempfile.gettempdir()}/atom-pd-early-answer-{int(handshake_port)}"


class EarlyAnswerSender:
    """Engine-core side: `send(transfer_id)` lets the front end answer now.
    The socket is opened on first use, so a P that never answers early opens
    none; PUSH queues what it sends until the front end's listener binds."""

    def __init__(self, address: str):
        self.address = address
        self._socket: zmq.Socket | None = None

    def send(self, transfer_id: str) -> None:
        if self._socket is None:
            sock = zmq.Context.instance().socket(zmq.PUSH)
            sock.setsockopt(zmq.SNDHWM, 0)  # never drop or block an answer
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(self.address)
            self._socket = sock
        self._socket.send_string(transfer_id)


class EarlyAnswerListener:
    """API-server side: runs `expect`ed callbacks as their answers arrive.

    A callback runs on the listener thread, at most once; one registered
    after its answer arrived never runs (callers register before they
    submit the request)."""

    def __init__(self, address: str):
        self.address = address
        self._waiting: dict[str, Callable[[], None]] = {}
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._socket = zmq.Context.instance().socket(zmq.PULL)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.bind(address)
        self._thread = threading.Thread(
            target=self._run, name="pd-early-answer", daemon=True
        )
        self._thread.start()

    def expect(self, transfer_id: str, callback: Callable[[], None]) -> None:
        with self._lock:
            self._waiting[transfer_id] = callback

    def forget(self, transfer_id: str) -> None:
        with self._lock:
            self._waiting.pop(transfer_id, None)

    def close(self) -> None:
        self._closing.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        try:
            while not self._closing.is_set():
                try:
                    if not self._socket.poll(50):
                        continue
                    transfer_id = self._socket.recv_string()
                except zmq.ContextTerminated:
                    return
                with self._lock:
                    callback = self._waiting.pop(transfer_id, None)
                if callback is None:
                    continue  # the request already ended or its router left
                try:
                    callback()
                except Exception:
                    logger.exception("P/D early answer for %s failed", transfer_id)
        finally:
            self._socket.close(linger=0)
