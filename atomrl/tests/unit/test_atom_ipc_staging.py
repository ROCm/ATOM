# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOMRayServer's CUDA IPC receive stages each bucket on GPU 0 only."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
from atomrl.engine.inference import atom_ray_server
from atomrl.engine.inference.atom_ray_server import ATOMRayServer

TP = 8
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


@pytest.fixture
def allocations(monkeypatch):
    devices: list[str] = []
    real_empty = torch.empty

    def empty(*size, dtype=None, device=None):
        devices.append(str(device))
        return real_empty(*size, dtype=dtype)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return devices


def test_each_bucket_is_staged_on_gpu_0_only(monkeypatch, allocations) -> None:
    """ATOM's load_weights copies the bucket to the other GPUs itself."""
    weights = {
        f"w{i}": torch.arange(2048, dtype=torch.float32) + 100 * i for i in range(3)
    }
    buckets = [
        _bucket({n: weights[n] for n in ("w0", "w1")}, is_last=False),
        _bucket({"w2": weights["w2"]}, is_last=True),
    ]
    sender = torch.zeros(1 << 16, dtype=torch.uint8)
    socket = Socket(sender, [("handle", None), *buckets])
    monkeypatch.setattr(
        atom_ray_server.zmq,
        "Context",
        lambda: SimpleNamespace(socket=lambda kind: socket, term=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "atom.rollout.weight_sync",
        SimpleNamespace(rebuild_ipc_handle=lambda handle, device_id=None: sender),
    )
    server = object.__new__(ATOMRayServer)
    server.engine_kwargs = {"tensor_parallel_size": TP}
    server.engine = Engine()
    server._get_zmq_handle = lambda: "ipc://test"

    server._update_weights_from_ipc_sync(VERSION)

    assert allocations == ["cuda:0"]
    assert server.engine.kwargs["num_gpus"] == TP
    assert server.engine.kwargs["mode"] == "ipc"
    assert set(server.engine.received) == set(weights)
    for name, values in weights.items():
        assert torch.equal(server.engine.received[name], values)
    assert socket.acks == 1 + len(buckets)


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
