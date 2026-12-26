# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Exercise the Actor -> ATOMRayServer -> native IPC packer boundary."""

import asyncio
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import zmq
from atomrl.engine.inference.bucketed_weight_transfer import BucketedWeightSender


def test_actor_views_and_ack_order(monkeypatch):
    from atomrl.engine.inference.atom_ray_server import ATOMRayServer

    source = torch.arange(8, dtype=torch.uint8)
    meta = {"shape": (4,), "dtype": torch.uint8, "offset": 4}
    events = []
    socket = Mock()
    socket.recv_pyobj.side_effect = [
        "handle",
        {"bucket_meta": {"a": meta}, "is_last": False, "version": 7},
        {"bucket_meta": {"b": meta}, "is_last": True, "version": 7},
    ]
    socket.send.side_effect = lambda _: events.append("ack")
    ctx = Mock()
    ctx.socket.return_value = socket
    monkeypatch.setattr(zmq, "Context", lambda: ctx)
    monkeypatch.setitem(
        sys.modules,
        "atom.rollout.weight_sync",
        SimpleNamespace(rebuild_ipc_handle=lambda handle, device_id: source),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def load(weights, **kwargs):
        for name, tensor in weights:
            assert tensor.data_ptr() == source[4:].data_ptr()
            events.append(name)
        events.append("flushed")

    server = object.__new__(ATOMRayServer)
    server.engine_kwargs = {"tensor_parallel_size": 2}
    server.engine = SimpleNamespace(load_weights=load)
    server._update_weights_from_ipc_sync(version=7)
    assert events == ["ack", "a", "sync", "ack", "b", "flushed", "ack"]


@pytest.mark.parametrize("cotraining", [True, False])
def test_server_passes_the_joint_flag_to_the_engine_over_ipc(monkeypatch, cotraining):
    from atomrl.engine.inference.atom_ray_server import ATOMRayServer

    source = torch.arange(8, dtype=torch.uint8)
    meta = {"shape": (4,), "dtype": torch.uint8, "offset": 4}
    socket = Mock()
    socket.recv_pyobj.side_effect = [
        "handle",
        {"bucket_meta": {"a": meta}, "is_last": True, "version": 7},
    ]
    ctx = Mock()
    ctx.socket.return_value = socket
    monkeypatch.setattr(zmq, "Context", lambda: ctx)
    monkeypatch.setitem(
        sys.modules,
        "atom.rollout.weight_sync",
        SimpleNamespace(rebuild_ipc_handle=lambda handle, device_id: source),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    seen = {}

    def load(weights, **kwargs):
        seen.update(kwargs)
        list(weights)

    server = object.__new__(ATOMRayServer)
    server.engine_kwargs = {"tensor_parallel_size": 1}
    server.draft_cotraining_enabled = cotraining
    server.engine = SimpleNamespace(load_weights=load)

    server._update_weights_from_ipc_sync(version=7)

    assert seen.get("joint_draft_pending", False) is cotraining


@pytest.mark.parametrize("cotraining", [True, False])
def test_server_passes_the_joint_flag_to_the_engine_over_shm(monkeypatch, cotraining):
    from atomrl.engine.inference import atom_ray_server
    from atomrl.engine.inference.atom_ray_server import ATOMRayServer

    socket = Mock()
    socket.recv_pyobj.side_effect = [
        {"name": "segment", "size": 1 << 20},
        {"bucket_meta": {}, "is_last": True, "version": 7},
    ]
    ctx = Mock()
    ctx.socket.return_value = socket
    monkeypatch.setattr(zmq, "Context", lambda: ctx)
    monkeypatch.setattr(
        atom_ray_server.shared_memory,
        "SharedMemory",
        lambda name: SimpleNamespace(buf=None, close=lambda: None),
    )
    seen = {}

    def load(weights, **kwargs):
        seen.update(kwargs)

    server = object.__new__(ATOMRayServer)
    server.draft_cotraining_enabled = cotraining
    server.engine = SimpleNamespace(load_weights=load)
    server._get_zmq_handle = lambda: "ipc://unused"

    server._update_weights_from_shm_sync(version=7)

    assert seen.get("joint_draft_pending", False) is cotraining
    assert seen["mode"] == "shm"


def _inputs():
    # Two direct sends followed by repeated reuse of a single actor slot.
    for i, size in enumerate([400000, 400000, 170000, 180000, 190000, 16]):
        yield str(i), torch.full((size,), i + 1, dtype=torch.float32)


def _receive(handle, world_size):
    from atomrl.engine.inference.atom_ray_server import ATOMRayServer

    from atom.rollout.weight_sync import load_weights_via_ipc

    torch.cuda.set_device(0)
    expected = dict(_inputs())
    seen = []

    def check(cmd, **kwargs):
        assert cmd == "update_weights_ipc"
        buffers = kwargs.get("ipc_handles") or {0: kwargs["ipc_handle"]}
        assert len(buffers) == world_size
        for rank, buf in buffers.items():
            assert buf.device.index == rank
            for name, meta in kwargs["bucket_meta"].items():
                start = meta["offset"]
                actual = buf[start : start + meta["nbytes"]].view(torch.float32)
                assert torch.equal(actual.cpu(), expected[name])
        seen.extend(kwargs["bucket_meta"])
        assert kwargs["is_last"] == (seen == list(expected))

    core = SimpleNamespace(
        weight_sync_session=nullcontext, broadcast_utility_command_sync=check
    )

    def load(weights, bucket_size_mb, num_gpus, mode):
        assert mode == "ipc"
        # Inspect the native buffers in place instead of starting model runners.
        with patch("torch.multiprocessing.reductions.reduce_tensor", lambda buf: buf):
            load_weights_via_ipc(core, weights, bucket_size_mb, num_gpus=num_gpus)

    server = object.__new__(ATOMRayServer)
    server.engine_kwargs = {"tensor_parallel_size": world_size}
    server.engine = SimpleNamespace(load_weights=load)
    server._get_zmq_handle = lambda: handle
    server._update_weights_from_ipc_sync(version=7)
    assert seen == list(expected)


@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(1, marks=pytest.mark.gpu),
        pytest.param(2, marks=pytest.mark.multigpu),
    ],
)
def test_atom_ipc_reuses_actor_buffer(tmp_path, monkeypatch, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    monkeypatch.setenv("LUMEN_WEIGHT_TRANSFER_ZMQ_TIMEOUT_MS", "60000")
    handle = f"ipc://{tmp_path / 'atom.sock'}"
    ctx = torch.multiprocessing.get_context("spawn")
    proc = ctx.Process(target=_receive, args=(handle, world_size), daemon=True)
    proc.start()
    try:
        with torch.cuda.device(0):
            sender = BucketedWeightSender(
                handle, bucket_size_mb=1, double_buffer=False, version=7
            )
            asyncio.run(sender.async_send_weights((k, v.cuda()) for k, v in _inputs()))
            assert sender.stats["direct"] == 2
        proc.join(timeout=30)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
