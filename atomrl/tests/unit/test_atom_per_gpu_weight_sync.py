# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM weight sync with one actor per TP rank, each on the rank's own GPU.

`ATOMRayServer._update_weights_per_gpu_ipc_sync` pairs actor ``k`` of a
replica with ATOM's TP rank ``k``: it takes each actor's buffer handle as that
rank's, and applies a bucket once every actor has filled it. The actors here
speak the sender's protocol over real ZMQ sockets; ATOM is a recorder.
"""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import zmq
from atomrl.engine.inference.atom_ray_server import ATOMRayServer
from atomrl.trainer.rl_trainer import RLTrainer

VERSION = 7


class _CoreMgr:
    """ATOM's CoreManager as far as a sync goes: a non-final bucket outside
    ``weight_sync_session()`` is refused."""

    def __init__(self, short_by: int = 0):
        self.calls: list[tuple[str, dict]] = []
        self.short_by = short_by
        self.in_session = False

    @contextmanager
    def weight_sync_session(self):
        outer, self.in_session = self.in_session, True
        try:
            yield
        finally:
            self.in_session = outer

    def broadcast_utility_command_sync(self, cmd, **kwargs):
        if not kwargs.get("is_last") and not self.in_session:
            raise ValueError(f"non-final {cmd!r} needs `with weight_sync_session()`")
        self.calls.append((cmd, kwargs))
        applied = len(kwargs["bucket_meta"]) - self.short_by
        return [{"cmd": cmd, "result": [applied] * len(kwargs["ipc_handles"])}]


def _control(tensors, is_last, version=VERSION, direct=()):
    """A bucket as `BucketedWeightSender._control` builds it."""
    meta, offset = {}, 0
    for name, shape, dtype in tensors:
        meta[name] = {
            "name": name,
            "shape": torch.Size(shape),
            "dtype": dtype,
            "offset": offset,
            "handle": ("direct", name) if name in direct else None,
        }
        offset += dtype.itemsize * torch.Size(shape).numel()
        offset = -(-offset // 16) * 16
    return {"bucket_meta": meta, "is_last": is_last, "version": version}


BUCKETS = [
    _control(
        [
            ("layers.0.attn.wq_a.weight", (128, 64), torch.float8_e4m3fn),
            ("layers.0.attn.wq_a.scale", (1, 1), torch.float32),
        ],
        is_last=False,
    ),
    _control([("layers.0.ffn.gate.tid2eid", (9, 2), torch.int64)], is_last=True),
]


class _Actor(threading.Thread):
    """One actor's side of the protocol: its buffer handle, then each bucket."""

    def __init__(self, address: str, buffer_handle, controls):
        super().__init__(daemon=True)
        self.address = address
        self.buffer_handle = buffer_handle
        self.controls = controls
        self.acked = 0
        self.error: BaseException | None = None

    def run(self) -> None:
        sock = zmq.Context.instance().socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 1000)
        try:
            sock.bind(self.address)
            sock.send_pyobj(self.buffer_handle)
            sock.recv()
            for control in self.controls:
                sock.send_pyobj(control)
                sock.recv()
                self.acked += 1
        except zmq.Again:
            pass  # the server stopped answering: what a failed sync looks like
        except BaseException as exc:  # noqa: BLE001 - surfaced by the test
            self.error = exc
        finally:
            sock.close()
            path = self.address[len("ipc://") :]
            if os.path.exists(path):
                os.remove(path)


@pytest.fixture
def replica(monkeypatch):
    monkeypatch.setenv("LUMEN_RAY_JOB_ID", f"test-{uuid.uuid4().hex[:12]}")
    monkeypatch.setenv("LUMEN_REPLICA_RANK", "3")
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def make(tp, core_mgr=None):
        server = ATOMRayServer("model", {"tensor_parallel_size": tp}, replica_rank=3)
        core_mgr = core_mgr or _CoreMgr()
        server.engine = SimpleNamespace(
            core_mgr=core_mgr, weight_sync_session=core_mgr.weight_sync_session
        )
        return server

    return make


def _sync(server, per_actor_controls, **kwargs):
    actors = [
        _Actor(server._get_zmq_handle(k), ("handle-of-gpu", k), controls)
        for k, controls in enumerate(per_actor_controls)
    ]
    for actor in actors:
        actor.start()
    try:
        asyncio.run(server.update_weights_from_ipc(False, VERSION, **kwargs))
    finally:
        for actor in actors:
            actor.join(timeout=5)
    for actor in actors:
        assert not actor.is_alive()
        assert actor.error is None, actor.error
    return actors


def test_each_rank_reads_its_own_actors_buffer_and_each_bucket_once(replica):
    server = replica(tp=2)
    actors = _sync(server, [BUCKETS, BUCKETS], prequantized_fp8=True)

    calls = server.engine.core_mgr.calls
    assert [cmd for cmd, _ in calls] == ["update_weights_ipc"] * 2
    for (_, kwargs), sent in zip(calls, BUCKETS):
        assert kwargs["ipc_handle"] is None
        assert kwargs["ipc_handles"] == {
            0: ("handle-of-gpu", 0),
            1: ("handle-of-gpu", 1),
        }
        assert kwargs["checkpoint_format"] is True
        assert kwargs["is_last"] is sent["is_last"]
        assert list(kwargs["bucket_meta"]) == list(sent["bucket_meta"])
    meta = calls[0][1]["bucket_meta"]["layers.0.attn.wq_a.weight"]
    assert meta == {
        "shape": (128, 64),
        "dtype": "torch.float8_e4m3fn",
        "offset": 0,
        "nbytes": 128 * 64,
    }
    assert [a.acked for a in actors] == [2, 2]


def test_the_sockets_are_the_ones_the_actors_bind(replica):
    """`AtomActorWorker.update_weights_ipc_send` binds replica rank//TP, rank%TP."""
    server = replica(tp=8)
    job = os.environ["LUMEN_RAY_JOB_ID"]
    assert server._get_zmq_handle(5) == (
        f"ipc:///tmp/lumen-colocate-zmq-{job}-replica-3-rank-5.sock"
    )
    assert server._get_zmq_handle() == server._get_zmq_handle(0)


def test_a_bf16_sync_into_tp2_takes_the_same_path(replica):
    server = replica(tp=2)
    _sync(server, [BUCKETS, BUCKETS])
    assert all(
        kw["checkpoint_format"] is False for _, kw in server.engine.core_mgr.calls
    )


def test_fp8_into_tp1_takes_it_too(replica):
    server = replica(tp=1)
    _sync(server, [BUCKETS], prequantized_fp8=True)
    (_, first), _ = server.engine.core_mgr.calls
    assert first["ipc_handles"] == {0: ("handle-of-gpu", 0)}


def test_actors_that_sent_different_buckets_are_an_error(replica):
    server = replica(tp=2)
    other = [
        _control([("layers.0.attn.wq_a.weight", (64, 64), torch.float8_e4m3fn)], False),
        BUCKETS[1],
    ]
    with pytest.raises(RuntimeError, match="different bucket"):
        _sync(server, [BUCKETS, other], prequantized_fp8=True)
    assert server.engine.core_mgr.calls == []


def test_a_direct_send_is_refused(replica):
    server = replica(tp=2)
    direct = [
        _control(
            [("layers.0.attn.wq_a.weight", (128, 64), torch.float8_e4m3fn)],
            is_last=True,
            direct=("layers.0.attn.wq_a.weight",),
        )
    ]
    with pytest.raises(RuntimeError, match="direct send"):
        _sync(server, [direct, direct], prequantized_fp8=True)


def test_a_bucket_of_another_sync_is_refused(replica):
    server = replica(tp=2)
    stale = [
        _control([("layers.0.attn.wq_a.scale", (1, 1), torch.float32)], True, version=6)
    ]
    with pytest.raises(RuntimeError):
        _sync(server, [stale, stale], prequantized_fp8=True)
    assert server.engine.core_mgr.calls == []


def test_a_rank_that_applied_fewer_tensors_is_an_error(replica):
    server = replica(tp=2, core_mgr=_CoreMgr(short_by=1))
    with pytest.raises(RuntimeError, match="applied 1/2"):
        _sync(server, [BUCKETS, BUCKETS], prequantized_fp8=True)


@pytest.mark.parametrize("tp, fp8", [(1, True), (2, False)])
def test_shared_memory_takes_bf16_into_tp1_only(replica, tp, fp8):
    server = replica(tp=tp)
    with pytest.raises(ValueError, match="use_shm=false"):
        asyncio.run(server.update_weights_from_ipc(True, VERSION, prequantized_fp8=fp8))


@pytest.mark.parametrize(
    "replicas, tp, workers, expected",
    [(4, 8, 32, True), (32, 1, 32, True), (4, 8, 16, False), (1, 8, 32, False)],
)
def test_the_trainer_pairs_actors_with_atom_tp_ranks(replicas, tp, workers, expected):
    trainer = SimpleNamespace(
        _actor_wg=SimpleNamespace(num_workers=workers), _ray_use_vllm=False
    )
    mgr = SimpleNamespace(num_replicas=replicas, tensor_parallel_size=tp)
    assert RLTrainer._ipc_endpoints_match_actors(trainer, mgr) is expected


def _rpc_reply(tp_rank, value=None, error=None):
    return SimpleNamespace(tp_rank=tp_rank, value=value, error=error, ok=error is None)


def test_weight_digests_come_back_one_per_rank(replica):
    server = replica(tp=2)
    calls = []

    def collective_rpc(method, timeout=None):
        calls.append(method)
        return [_rpc_reply(0, {"w": "a"}), _rpc_reply(1, {"w": "b"})]

    server.engine.collective_rpc = collective_rpc
    assert asyncio.run(server.weight_digests()) == [{"w": "a"}, {"w": "b"}]
    assert calls == ["weight_digests"]


def test_a_rank_that_cannot_digest_its_weights_is_an_error(replica):
    server = replica(tp=2)
    server.engine.collective_rpc = lambda method, timeout=None: [
        _rpc_reply(0, {"w": "a"}),
        _rpc_reply(1, error="not in COLLECTIVE_RPC_METHODS"),
    ]
    with pytest.raises(RuntimeError, match="tp1: not in COLLECTIVE_RPC_METHODS"):
        asyncio.run(server.weight_digests())
