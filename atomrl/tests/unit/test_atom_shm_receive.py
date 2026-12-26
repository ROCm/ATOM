# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOMRayServer's SHM receive: the bucket size it passes ATOM and the final ACK."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from atomrl.engine.inference import atom_ray_server
from atomrl.engine.inference.atom_ray_server import ATOMRayServer

VERSION = 3


class Socket:
    """The sender's end. A bucket's bytes are in its one buffer when the metadata arrives."""

    def __init__(self, sender: torch.Tensor, messages: list) -> None:
        self.sender = sender
        self.messages = list(messages)
        self.acks = 0

    def setsockopt(self, *args) -> None:
        pass

    def connect(self, address: str) -> None:
        pass

    def recv_pyobj(self):
        message, payload = self.messages.pop(0)
        if payload is not None:
            self.sender[: payload.numel()] = payload
        return message

    def send(self, data: bytes) -> None:
        self.acks += 1

    def close(self) -> None:
        pass


class Engine:
    def __init__(self) -> None:
        self.received: dict[str, torch.Tensor] = {}
        self.kwargs: dict = {}

    def load_weights(self, weights, **kwargs) -> None:
        self.kwargs = kwargs
        for name, tensor in weights:
            self.received[name] = tensor.clone()


def _bucket(weights: dict[str, torch.Tensor], is_last: bool):
    meta, raw, offset = {}, [], 0
    for name, values in weights.items():
        meta[name] = {"shape": values.shape, "dtype": values.dtype, "offset": offset}
        raw.append(values.view(torch.uint8))
        offset += raw[-1].numel()
    message = {"bucket_meta": meta, "is_last": is_last, "version": VERSION}
    return message, torch.cat(raw)


@pytest.mark.parametrize(
    ("size_bytes", "expected_mb"),
    [(2 << 20, 2), (2560 << 20, 2560), ((2048 << 20) + 1, 2049)],
)
def test_shm_acknowledges_the_last_bucket_after_loading(
    monkeypatch, size_bytes, expected_mb
) -> None:
    sender = torch.zeros(128, dtype=torch.uint8)
    values = torch.arange(4, dtype=torch.float32)
    socket = Socket(
        sender,
        [
            ({"name": "test", "size": size_bytes}, None),
            _bucket({"a": values}, False),
            _bucket({"b": values + 1}, True),
        ],
    )
    monkeypatch.setattr(
        atom_ray_server.zmq,
        "Context",
        lambda: SimpleNamespace(socket=lambda kind: socket, term=lambda: None),
    )
    monkeypatch.setattr(
        atom_ray_server.shared_memory,
        "SharedMemory",
        lambda name: SimpleNamespace(buf=sender.numpy(), close=lambda: None),
    )
    server = object.__new__(ATOMRayServer)
    server._get_zmq_handle = lambda: "ipc://test"
    server.engine = Engine()
    server._update_weights_from_shm_sync(VERSION)
    assert torch.equal(server.engine.received["a"], values)
    assert torch.equal(server.engine.received["b"], values + 1)
    assert socket.acks == 3
    assert server.engine.kwargs == {"mode": "shm", "bucket_size_mb": expected_mb}
