# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A send to another process that never waits."""

import pickle

import zmq

from atom.utils import make_zmq_socket


class PushSender:
    """The connecting end of a PUSH whose sends return at once.

    The socket has no send high-water mark (`make_zmq_socket`), so ZMQ's own
    I/O thread queues every message, without the GIL, whether or not the
    receiver reads yet; `zmq.NOBLOCK` makes that a guarantee rather than an
    assumption: a refusal would be a broken socket, and it raises rather than
    waits. Nothing lingers: what is still queued when the socket closes, or
    when the process ends, has no reader left.

    A ZMQ socket is not thread-safe: one thread at a time sends on an instance,
    which its owner arranges.
    """

    def __init__(self, addr: str, *, protocol: int = pickle.DEFAULT_PROTOCOL):
        self._ctx = zmq.Context(io_threads=1)
        self._socket = make_zmq_socket(self._ctx, addr, zmq.PUSH, linger=0)
        self._protocol = protocol

    def send(self, obj) -> None:
        self.send_bytes(pickle.dumps(obj, protocol=self._protocol))

    def send_bytes(self, data: bytes) -> None:
        self._socket.send(data, flags=zmq.NOBLOCK)

    def send_multipart(self, frames: list[bytes]) -> None:
        self._socket.send_multipart(frames, flags=zmq.NOBLOCK)

    def close(self) -> None:
        self._socket.close()
        self._ctx.term()
