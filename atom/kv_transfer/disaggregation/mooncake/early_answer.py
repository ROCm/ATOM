# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P/D early handoff: P's scheduler tells P's front end when to answer.

With early handoff (ATOM_PD_EARLY_HANDOFF) P answers the router (NDJSON line
1) when its scheduler first schedules the request's prefill, not when the
request is dispatched to a DP rank. The decision is the Mooncake scheduler
connector's (`MooncakeConnectorScheduler`, in the engine-core process); the
answer is the API server's. This module carries one message between them,
`(transfer_id, dp_rank)`, over a local ZMQ PUSH/PULL pair, so neither the
engine loops nor the request output path carry anything for it.

Every engine core of a P (each DP rank, or the PP head) runs on the API
server's host (early handoff is offered only without multi-node DP), so the
channel is an IPC socket named after the producer's handshake port (and the
front-end worker index under `--api-server-count > 1`), which is unique per
front-end process on a host.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from collections.abc import Callable

import zmq

logger = logging.getLogger("atom")


def early_answer_address(handshake_port: int, worker_index: int | None = None) -> str:
    """The channel of the P whose Mooncake producer uses `handshake_port`
    (per front-end worker when `worker_index` is given)."""
    suffix = "" if worker_index is None else f"-w{int(worker_index)}"
    return (
        f"ipc://{tempfile.gettempdir()}/atom-pd-early-answer-"
        f"{int(handshake_port)}{suffix}"
    )


class EarlyAnswerSender:
    """Engine-core side: `send(transfer_id, dp_rank, address)` lets the owning
    front end answer now. One PUSH socket per destination address is opened on
    first use, so a P that never answers early opens none; PUSH queues what it
    sends until the front end's listener binds."""

    def __init__(self, address: str):
        self.address = address
        self._sockets: dict[str, zmq.Socket] = {}

    def _socket_for(self, address: str) -> zmq.Socket:
        sock = self._sockets.get(address)
        if sock is None:
            prefix = f"{self.address}-w"
            if address != self.address and not (
                address.startswith(prefix)
                and address[len(prefix) :].isascii()
                and address[len(prefix) :].isdigit()
            ):
                raise ValueError(
                    f"Unexpected early-answer address {address!r} for {self.address!r}"
                )
            sock = zmq.Context.instance().socket(zmq.PUSH)
            sock.setsockopt(zmq.SNDHWM, 0)  # never drop or block an answer
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(address)
            self._sockets[address] = sock
        return sock

    def send(self, transfer_id: str, dp_rank: int, address: str) -> None:
        self._socket_for(address).send_multipart(
            [transfer_id.encode("utf-8"), str(int(dp_rank)).encode("ascii")]
        )


class EarlyAnswerListener:
    """API-server side: runs `expect`ed callbacks as their answers arrive.

    A callback receives the scheduling DP rank and runs on the listener thread,
    at most once; one registered after its answer arrived never runs (callers
    register before they submit the request)."""

    def __init__(self, address: str):
        self.address = address
        self._waiting: dict[str, Callable[[int], None]] = {}
        self._lock = threading.Lock()
        self._socket = zmq.Context.instance().socket(zmq.PULL)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.bind(address)
        threading.Thread(target=self._run, name="pd-early-answer", daemon=True).start()

    def expect(self, transfer_id: str, callback: Callable[[int], None]) -> None:
        with self._lock:
            self._waiting[transfer_id] = callback

    def forget(self, transfer_id: str) -> None:
        with self._lock:
            self._waiting.pop(transfer_id, None)

    def _run(self) -> None:
        while True:
            try:
                parts = self._socket.recv_multipart()
            except zmq.ContextTerminated:
                return
            transfer_id = parts[0].decode("utf-8")
            dp_rank = int(parts[1])
            with self._lock:
                callback = self._waiting.pop(transfer_id, None)
            if callback is None:
                continue  # the request already ended or its router left
            try:
                callback(dp_rank)
            except Exception:
                logger.exception("P/D early answer for %s failed", transfer_id)
