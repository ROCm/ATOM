# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM's checkpoint-format weight sync, one actor per TP rank on the rank's GPU.

`ATOMRayServer._update_weights_per_gpu_ipc_sync` pairs actor ``k`` of a
replica with ATOM's TP rank ``k``: it hands each actor's buffer handle to that
rank, and applies a bucket once every actor has filled it. The actors here
speak the sender's protocol over real ZMQ sockets and fill real CPU buffers;
ATOM is a fake that decodes each rank's bucket with ATOM's own
``bucket_entries`` and ``decode_bucket``, as its runners do.
"""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from contextlib import contextmanager

import pytest
import torch
import zmq
from atomrl.engine.inference import atom_ray_server
from atomrl.engine.inference.atom_ray_server import (
    ATOMRayServer,
    checkpoint_format_sync_refusal,
)

from atom.rollout.weight_bucket import bucket_entries, decode_bucket

VERSION = 7
BUFFER_BYTES = 1 << 14
# Each actor's buffer, by the handle it sends: what a rank maps.
BUFFERS: dict[tuple, torch.Tensor] = {}


class _CoreMgr:
    """ATOM's CoreManager as far as a sync goes: a non-final bucket outside
    ``weight_sync_session()`` is refused, and every rank decodes the bucket out
    of the buffer of its own handle. ``fail_at``: the bucket whose broadcast
    raises, as when a rank refuses it."""

    def __init__(self, fail_at: int | None = None):
        self.calls: list[dict] = []
        self.decoded: list[dict[int, dict[str, torch.Tensor]]] = []
        self.fail_at = fail_at
        self.in_session = False

    @contextmanager
    def weight_sync_session(self):
        outer, self.in_session = self.in_session, True
        try:
            yield
        finally:
            self.in_session = outer

    def broadcast_utility_command_sync(self, cmd, **kwargs):
        assert cmd == "update_weights_ipc"
        if not kwargs["is_last"] and not self.in_session:
            raise ValueError(f"non-final {cmd!r} needs `with weight_sync_session()`")
        if len(self.calls) == self.fail_at:
            raise RuntimeError("a rank refused the bucket")
        self.calls.append(kwargs)
        self.decoded.append(
            {
                rank: {
                    name: view.clone()
                    for name, view in decode_bucket(
                        bucket_entries(kwargs["bucket_meta"]), BUFFERS[handle]
                    )
                }
                for rank, handle in kwargs["ipc_handles"].items()
            }
        )
        return [len(kwargs["bucket_meta"])] * len(kwargs["ipc_handles"])


class _Engine:
    """AsyncLLMEngine's session: aborts the sync on any exception."""

    def __init__(self, core_mgr: _CoreMgr):
        self.core_mgr = core_mgr
        self.aborted: list[str] = []

    @contextmanager
    def weight_sync_session(self):
        with self.core_mgr.weight_sync_session():
            try:
                yield
            except (zmq.Again, ValueError, RuntimeError) as exc:
                self.aborted.append(type(exc).__name__)
                raise


def _bucket(tensors, is_last, version=VERSION, direct=(), scope=None):
    """A bucket as `BucketedWeightSender` builds it: its control message, and
    the tensors to write at the control's offsets."""
    meta, offset = {}, 0
    for name, tensor in tensors.items():
        meta[name] = {
            "name": name,
            "shape": tensor.shape,
            "dtype": tensor.dtype,
            "offset": offset,
            "handle": ("direct", name) if name in direct else None,
        }
        offset += tensor.nbytes
        offset = -(-offset // 16) * 16
    control = {"bucket_meta": meta, "is_last": is_last, "version": version}
    if scope is not None:
        control["scope"] = scope
    return control, tensors


def _weights(seed):
    generator = torch.Generator().manual_seed(seed)
    return {
        "layers.0.attn.wq_a.weight": torch.randn(128, 64, generator=generator).to(
            torch.float8_e4m3fn
        ),
        "layers.0.attn.wq_a.scale": torch.rand(1, 1, generator=generator),
        "layers.0.ffn.gate.tid2eid": torch.randint(0, 8, (9, 2), generator=generator),
    }


def _buckets(seed=0, version=VERSION):
    weights = _weights(seed)
    names = list(weights)
    return [
        _bucket({n: weights[n] for n in names[:2]}, is_last=False, version=version),
        _bucket({names[2]: weights[names[2]]}, is_last=True, version=version),
    ]


class _Actor(threading.Thread):
    """One actor's side of the protocol: its buffer handle, then for each
    bucket the tensors written into its buffer and the control sent."""

    def __init__(self, address: str, handle, buckets):
        super().__init__(daemon=True)
        self.address = address
        self.handle = handle
        self.buckets = buckets
        self.acked = 0
        self.error: zmq.ZMQError | None = None
        BUFFERS[handle] = torch.zeros(BUFFER_BYTES, dtype=torch.uint8)

    def run(self) -> None:
        sock = zmq.Context.instance().socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 1000)
        buffer = BUFFERS[self.handle]
        try:
            sock.bind(self.address)
            sock.send_pyobj(self.handle)
            sock.recv()
            for control, tensors in self.buckets:
                for name, meta in control["bucket_meta"].items():
                    data = tensors[name].contiguous().view(-1).view(torch.uint8)
                    buffer[meta["offset"] : meta["offset"] + data.numel()] = data
                sock.send_pyobj(control)
                sock.recv()
                self.acked += 1
        except zmq.Again:
            pass  # the server stopped answering: what a failed sync looks like
        except zmq.ZMQError as exc:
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

    def make(tp, core_mgr=None, **engine_kwargs):
        server = ATOMRayServer(
            "model",
            {"model": "model", "tensor_parallel_size": tp, **engine_kwargs},
            replica_rank=3,
        )
        server.engine = _Engine(core_mgr or _CoreMgr())
        return server

    return make


def _sync(server, per_actor_buckets, version=VERSION, **kwargs):
    actors = [
        _Actor(server._get_zmq_handle(k), ("handle-of-gpu", uuid.uuid4().hex, k), b)
        for k, b in enumerate(per_actor_buckets)
    ]
    for actor in actors:
        actor.start()
    try:
        asyncio.run(server.update_weights_from_ipc(False, version, **kwargs))
    finally:
        for actor in actors:
            actor.join(timeout=5)
    for actor in actors:
        assert not actor.is_alive()
        assert actor.error is None, actor.error
    return actors


def _assert_rank_got(decoded, rank, tensors):
    assert set(decoded[rank]) == set(tensors)
    for name, tensor in tensors.items():
        got = decoded[rank][name]
        assert got.dtype == tensor.dtype and got.shape == tensor.shape
        assert torch.equal(got.view(torch.uint8), tensor.view(torch.uint8))


def test_each_rank_reads_its_own_actors_buffer_and_each_bucket_once(replica):
    server = replica(tp=2)
    buckets = _buckets()
    actors = _sync(server, [buckets, buckets], prequantized_fp8=True)

    core_mgr = server.engine.core_mgr
    assert len(core_mgr.calls) == 2
    for kwargs, decoded, (control, tensors) in zip(
        core_mgr.calls, core_mgr.decoded, buckets
    ):
        assert kwargs["ipc_handle"] is None
        assert kwargs["ipc_handles"] == {
            rank: actor.handle for rank, actor in enumerate(actors)
        }
        assert kwargs["is_checkpoint_format"] is True
        assert kwargs["is_last"] is control["is_last"]
        for rank in (0, 1):
            _assert_rank_got(decoded, rank, tensors)
    assert core_mgr.calls[0]["bucket_meta"]["layers.0.attn.wq_a.weight"] == {
        "shape": (128, 64),
        "dtype": "torch.float8_e4m3fn",
        "offset": 0,
        "nbytes": 128 * 64,
    }
    assert [a.acked for a in actors] == [2, 2]
    assert server.engine.aborted == []


def test_a_second_sync_opens_the_actors_new_buffers(replica):
    server = replica(tp=2)
    first, second = _buckets(seed=0), _buckets(seed=1, version=VERSION + 1)
    _sync(server, [first, first], prequantized_fp8=True)
    actors = _sync(server, [second, second], version=VERSION + 1, prequantized_fp8=True)

    core_mgr = server.engine.core_mgr
    assert len(core_mgr.calls) == 4
    assert core_mgr.calls[2]["ipc_handles"] == {
        rank: actor.handle for rank, actor in enumerate(actors)
    }
    _assert_rank_got(core_mgr.decoded[3], 1, second[1][1])


def test_the_sockets_are_the_ones_the_actors_bind(replica):
    """`AtomActorWorker.update_weights_ipc_send` binds replica rank//TP, rank%TP."""
    server = replica(tp=8)
    job = os.environ["LUMEN_RAY_JOB_ID"]
    assert server._get_zmq_handle(5) == (
        f"ipc:///tmp/lumen-colocate-zmq-{job}-replica-3-rank-5.sock"
    )
    assert server._get_zmq_handle() == server._get_zmq_handle(0)


def test_fp8_into_tp1_takes_it_too(replica):
    server = replica(tp=1)
    buckets = _buckets()
    (actor,) = _sync(server, [buckets], prequantized_fp8=True)
    first = server.engine.core_mgr.calls[0]
    assert first["ipc_handles"] == {0: actor.handle}
    assert first["is_checkpoint_format"] is True


@pytest.mark.parametrize(("tp", "use_shm"), [(2, False), (1, False), (1, True)])
def test_a_bf16_sync_keeps_the_one_socket_paths(replica, monkeypatch, tp, use_shm):
    """Whatever the TP size: the per-GPU path is for checkpoint-format syncs."""
    server = replica(tp=tp)
    taken = []
    for path in ("ipc", "shm", "per_gpu_ipc"):
        monkeypatch.setattr(
            server,
            {
                "ipc": "_update_weights_from_ipc_sync",
                "shm": "_update_weights_from_shm_sync",
                "per_gpu_ipc": "_update_weights_per_gpu_ipc_sync",
            }[path],
            lambda version, path=path, **_kw: taken.append((path, version)),
        )
    asyncio.run(server.update_weights_from_ipc(use_shm, VERSION))
    assert taken == [("shm" if use_shm else "ipc", VERSION)]


def test_actors_that_sent_different_buckets_are_an_error(replica):
    server = replica(tp=2)
    buckets = _buckets()
    other = [
        _bucket(
            {"layers.0.attn.wq_a.weight": torch.zeros(64, 64, dtype=torch.uint8)},
            is_last=False,
        ),
        buckets[1],
    ]
    with pytest.raises(RuntimeError, match="different bucket"):
        _sync(server, [buckets, other], prequantized_fp8=True)
    assert server.engine.core_mgr.calls == []
    assert server.engine.aborted == ["RuntimeError"]


def test_a_direct_send_from_any_actor_is_refused(replica):
    """Only the second actor's bucket holds a direct send; the layouts the
    actors sent otherwise match."""
    server = replica(tp=2)
    tensors = {"layers.0.attn.wq_a.scale": torch.ones(1, 1)}
    plain = [_bucket(tensors, is_last=True)]
    direct = [_bucket(tensors, is_last=True, direct=tuple(tensors))]
    with pytest.raises(RuntimeError, match="TP rank 1 as a direct send"):
        _sync(server, [plain, direct], prequantized_fp8=True)
    assert server.engine.core_mgr.calls == []


def test_a_bucket_of_another_sync_is_refused(replica):
    """Every actor's bucket is checked, not only the first's."""
    server = replica(tp=2)
    scale = {"layers.0.attn.wq_a.scale": torch.ones(1, 1)}
    current, stale = [_bucket(scale, True)], [_bucket(scale, True, 6)]
    with pytest.raises(RuntimeError):
        _sync(server, [current, stale], prequantized_fp8=True)
    assert server.engine.core_mgr.calls == []
    assert server.engine.aborted == ["RuntimeError"]


def test_a_bucket_atom_refuses_aborts_the_sync_unacknowledged(replica):
    server = replica(tp=2, core_mgr=_CoreMgr(fail_at=1))
    buckets = _buckets()
    with pytest.raises(RuntimeError, match="refused the bucket"):
        _sync(server, [buckets, buckets], prequantized_fp8=True)
    assert len(server.engine.core_mgr.calls) == 1
    assert server.engine.aborted == ["RuntimeError"]
    # The version a failed sync took is not the active one.
    assert server.active_version == 0


def test_a_checkpoint_format_sync_takes_the_weight_version(replica):
    server = replica(tp=2)
    buckets = _buckets()
    _sync(server, [buckets, buckets], prequantized_fp8=True)
    assert server.active_version == VERSION
    assert server._proposed_version is None


def test_a_stale_version_is_refused_before_any_socket(replica):
    server = replica(tp=2)
    server.active_version = VERSION
    server._update_weights_per_gpu_ipc_sync = lambda version: pytest.fail("synced")
    with pytest.raises(RuntimeError, match="stale policy weight version"):
        asyncio.run(
            server.update_weights_from_ipc(False, VERSION, prequantized_fp8=True)
        )
    # Refused before the session opens.
    assert server.engine.aborted == []


def _sync_in_thread(server, timeout_s=10):
    """Run one checkpoint-format sync where a hang fails the test instead of
    holding the test run: what the sync raised, or None."""
    outcome = {}

    def run():
        try:
            asyncio.run(
                server.update_weights_from_ipc(False, VERSION, prequantized_fp8=True)
            )
            outcome["error"] = None
        except (zmq.Again, ValueError, RuntimeError) as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    assert not thread.is_alive(), "the sync hung"
    return outcome["error"]


def test_an_actor_that_sends_nothing_times_the_sync_out(replica, monkeypatch):
    """The one-socket receivers' timeout: with LUMEN_WEIGHT_TRANSFER_ZMQ_TIMEOUT_MS
    positive, a silent actor fails the sync instead of holding its session."""
    monkeypatch.setenv("LUMEN_WEIGHT_TRANSFER_ZMQ_TIMEOUT_MS", "300")
    server = replica(tp=2)
    buckets = _buckets()
    # Only TP rank 0's actor is there; rank 1's socket never hears a word.
    actor = _Actor(
        server._get_zmq_handle(0), ("handle-of-gpu", uuid.uuid4().hex, 0), buckets
    )
    actor.start()
    try:
        assert isinstance(_sync_in_thread(server), zmq.Again)
    finally:
        actor.join(timeout=5)
    assert server.engine.aborted == ["Again"]
    assert server.active_version == 0


def test_a_socket_that_fails_to_set_up_is_closed(replica, monkeypatch):
    """Listed before it can raise, so the context terminates and the error
    surfaces instead of ``ctx.term()`` waiting on an unclosed socket."""
    from atomrl.engine.inference import bucketed_weight_transfer

    configured = []

    def configure(sock, role, handle):
        configured.append(handle)
        if len(configured) == 2:
            raise ValueError("bad socket option")

    monkeypatch.setattr(bucketed_weight_transfer, "_configure_socket", configure)
    server = replica(tp=2)
    error = _sync_in_thread(server)
    assert isinstance(error, ValueError) and "bad socket option" in str(error)
    assert server.active_version == 0


def test_a_draft_scoped_bucket_is_refused(replica):
    """A checkpoint-format sync carries the policy's weights alone; every
    actor's bucket is checked, not only the first's."""
    server = replica(tp=2)
    weights = _weights(0)
    policy = [_bucket(weights, is_last=True)]
    draft = [_bucket(weights, is_last=True, scope="draft")]
    with pytest.raises(RuntimeError, match="IPC weight scope mismatch"):
        _sync(server, [policy, draft], prequantized_fp8=True)
    assert server.engine.core_mgr.calls == []


def test_the_actors_see_only_the_buckets_atom_took(replica):
    """The failed bucket is never acknowledged: the actor stops on it."""
    server = replica(tp=1, core_mgr=_CoreMgr(fail_at=1))
    buckets = _buckets()
    actor = _Actor(server._get_zmq_handle(0), ("handle-of-gpu", "solo", 0), buckets)
    actor.start()
    with pytest.raises(RuntimeError, match="refused the bucket"):
        asyncio.run(
            server.update_weights_from_ipc(False, VERSION, prequantized_fp8=True)
        )
    actor.join(timeout=5)
    assert actor.acked == 1


@pytest.mark.parametrize(
    ("engine_kwargs", "checkpoint_refusal", "match"),
    [
        (
            {"online_quant_config": {"global_quant_config": "per_block_fp8"}},
            None,
            "quantizes online",
        ),
        ({}, "the checkpoint's own reason", "the checkpoint's own reason"),
    ],
    ids=["online_quant", "checkpoint"],
)
def test_checkpoint_format_refusals(
    monkeypatch, engine_kwargs, checkpoint_refusal, match
):
    monkeypatch.setattr(
        atom_ray_server, "fp8_checkpoint_refusal", lambda m: checkpoint_refusal
    )
    kwargs = {"model": "model", **engine_kwargs}
    assert match in checkpoint_format_sync_refusal(kwargs)


def test_a_fp8_checkpoint_served_as_is_is_accepted(monkeypatch):
    seen = []
    monkeypatch.setattr(
        atom_ray_server, "fp8_checkpoint_refusal", lambda m: seen.append(m)
    )
    assert checkpoint_format_sync_refusal({"model": "ckpt"}) is None
    assert seen == ["ckpt"]
