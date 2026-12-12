# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""load_weights_via_ipc passes each bucket along the engine's GPUs."""

import contextlib

import pytest
import torch
import torch.multiprocessing.reductions

from atom.rollout import weight_sync

NUM_GPUS = 8


class _Stream:
    def __init__(self, device=None):
        self.device = torch.device(device)
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)

    def synchronize(self):
        pass


class _Event:
    def __init__(self):
        self.recorded_on = None

    def record(self, stream):
        self.recorded_on = stream


class _Cuda:
    """The torch.cuda calls load_weights_via_ipc makes, tracking the current stream."""

    def __init__(self):
        self.default = {}
        self.current = None

    def current_stream(self, device=None):
        device = torch.device(device)
        return self.default.setdefault(device, _Stream(device))

    @contextlib.contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class _Buffer:
    """A GPU byte buffer: CPU bytes, plus the stream each copy into it was issued on."""

    def __init__(self, cuda, nbytes, device):
        self.cuda = cuda
        self.data = torch.zeros(nbytes, dtype=torch.uint8)
        self.device = torch.device(device)
        self.copy_streams = []

    def __getitem__(self, index):
        return _Slice(self, self.data[index])


class _Slice:
    def __init__(self, buffer, data):
        self.buffer = buffer
        self.data = data
        self.device = buffer.device

    def __getitem__(self, index):
        return _Slice(self.buffer, self.data[index])

    def numel(self):
        return self.data.numel()

    def copy_(self, src, non_blocking=False):
        if isinstance(src, _Slice):
            src = src.data
        self.buffer.copy_streams.append(self.buffer.cuda.current)
        self.data.copy_(src)
        return self


class _Weight:
    """A CUDA weight: CPU values reporting a CUDA device."""

    is_cuda = True

    def __init__(self, values, device="cuda:0"):
        self.device = torch.device(device)
        self.values = values
        self.shape = values.shape
        self.dtype = values.dtype
        self.nbytes = values.nbytes

    def contiguous(self):
        return self

    def view(self, *shape):
        return self.values.view(*shape)


class _CoreManager:
    def __init__(self, buffers, num_gpus=NUM_GPUS):
        self.buffers = buffers
        self.num_gpus = num_gpus
        self.buckets = []

    @contextlib.contextmanager
    def weight_sync_session(self):
        yield

    def broadcast_utility_command_sync(self, command, **kwargs):
        # The packing buffer is allocated first, then one buffer per GPU.
        per_gpu = {b.device.index: b for b in self.buffers[-self.num_gpus :]}
        used = sum(m["nbytes"] for m in kwargs["bucket_meta"].values())
        self.buckets.append(
            {
                "command": command,
                "kwargs": kwargs,
                "bytes": {i: b.data[:used].clone() for i, b in per_gpu.items()},
            }
        )

    def claim_weight_sync_abort(self):
        return True


@pytest.fixture
def cuda(monkeypatch):
    cuda = _Cuda()
    buffers = []

    def empty(nbytes, dtype=None, device=None):
        assert dtype == torch.uint8
        buffer = _Buffer(cuda, nbytes, device)
        buffers.append(buffer)
        return buffer

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", cuda.current_stream)
    monkeypatch.setattr(torch.cuda, "stream", cuda.stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.multiprocessing.reductions,
        "reduce_tensor",
        lambda buffer: ("handle", buffer.device.index),
    )
    cuda.buffers = buffers
    return cuda


def _weights():
    # 384 KiB each: two fit a 1 MiB bucket, the third starts a second one.
    return [
        (f"w{i}", _Weight(torch.arange(98304, dtype=torch.float32) + 1000 * i))
        for i in range(3)
    ]


def test_every_gpu_gets_the_packed_bucket(cuda):
    weights = _weights()
    core_mgr = _CoreManager(cuda.buffers)

    weight_sync.load_weights_via_ipc(
        core_mgr, iter(weights), bucket_size_mb=1, num_gpus=NUM_GPUS
    )

    assert [b["kwargs"]["is_last"] for b in core_mgr.buckets] == [False, True]
    expected = [
        torch.cat([w.values.view(torch.uint8) for _, w in weights[:2]]),
        weights[2][1].values.view(torch.uint8),
    ]
    for bucket, want in zip(core_mgr.buckets, expected):
        assert bucket["command"] == "update_weights_ipc"
        assert set(bucket["kwargs"]["ipc_handles"]) == set(range(NUM_GPUS))
        assert sorted(bucket["bytes"]) == list(range(NUM_GPUS))
        for got in bucket["bytes"].values():
            assert torch.equal(got, want)


def test_a_bucket_packed_off_the_engines_gpus_reaches_each_of_them(cuda):
    """The bucket is packed on the first weight's GPU, which need not be one of
    the engine's: GPU 2 here, for an engine on GPUs 0 and 1."""
    weights = [(name, _Weight(w.values, device="cuda:2")) for name, w in _weights()]
    core_mgr = _CoreManager(cuda.buffers, num_gpus=2)

    weight_sync.load_weights_via_ipc(
        core_mgr, iter(weights), bucket_size_mb=1, num_gpus=2
    )

    assert cuda.buffers[0].device == torch.device("cuda:2")
    expected = [
        torch.cat([w.values.view(torch.uint8) for _, w in weights[:2]]),
        weights[2][1].values.view(torch.uint8),
    ]
    assert len(core_mgr.buckets) == len(expected)
    for bucket, want in zip(core_mgr.buckets, expected):
        assert sorted(bucket["bytes"]) == [0, 1]
        for got in bucket["bytes"].values():
            assert torch.equal(got, want)


def test_each_gpu_takes_the_bucket_from_the_one_before(cuda):
    """Copies all leaving GPU 0 share its few copy engines and run nearly serially."""
    core_mgr = _CoreManager(cuda.buffers)

    weight_sync.load_weights_via_ipc(
        core_mgr, iter(_weights()), bucket_size_mb=1, num_gpus=NUM_GPUS
    )

    packing = cuda.current_stream(torch.device("cuda:0"))
    gpu_buffers = cuda.buffers[-NUM_GPUS:]
    assert [b.device.index for b in gpu_buffers] == list(range(NUM_GPUS))
    assert all(len(b.copy_streams) == 2 for b in gpu_buffers), "a chunk a bucket"
    for bucket in range(2):
        streams = [b.copy_streams[bucket] for b in gpu_buffers]
        assert all(s is not None for s in streams)
        assert streams[0].device == torch.device("cuda:0")
        assert any(e.recorded_on is packing for e in streams[0].waited)
        for k in range(1, NUM_GPUS):
            assert streams[k].device == torch.device(f"cuda:{k - 1}")
        for k in range(2, NUM_GPUS):
            assert any(e.recorded_on is streams[k - 1] for e in streams[k].waited)


def test_a_bucket_goes_along_in_chunks(cuda):
    src = _Buffer(cuda, 3000, "cuda:0")
    src.data.copy_(torch.randint(0, 255, (3000,), dtype=torch.uint8))
    dsts = {i: _Buffer(cuda, 4096, f"cuda:{i}") for i in range(NUM_GPUS)}
    streams = {i: _Stream(f"cuda:{i}") for i in range(NUM_GPUS)}

    weight_sync._relay_to_every_gpu(src[:3000], dsts, streams, chunk_bytes=1024)

    for dst in dsts.values():
        assert torch.equal(dst.data[:3000], src.data)
        assert len(dst.copy_streams) == 3
