# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for symmetric-memory / RDMA MoRI EPLB communicators & AsyncEplbWorker."""

from __future__ import annotations

import ctypes
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch

from atom.model_ops import eplb_comm
from tests.aiter_stub import atom_without_aiter

# ---------------------------------------------------------------------------
# In-process multi-rank fake distributed & fake MoRIIO / MoRI CCO harnesses
# ---------------------------------------------------------------------------


class _FakeCpuGroup:
    """Thread-safe in-process simulation of a Gloo CPU process group."""

    def __init__(self, world_size: int, *, timeout: float | None = None) -> None:
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size, timeout=timeout)
        self._lock = threading.Lock()
        self._gather_buf: list[Any] = [None] * world_size
        self._reduce_buf: list[torch.Tensor] = []
        self.barrier_count = 0

    def all_gather_object(self, out_list: list[Any], obj: Any, rank: int) -> None:
        with self._lock:
            self._gather_buf[rank] = obj
        self._barrier.wait()
        for i in range(self.world_size):
            out_list[i] = self._gather_buf[i]
        self._barrier.wait()

    def all_reduce(self, tensor: torch.Tensor, op: Any = None) -> None:
        with self._lock:
            self._reduce_buf.append(tensor.clone())
        self._barrier.wait()
        stacked = torch.stack(self._reduce_buf, dim=0)
        if op == torch.distributed.ReduceOp.MAX:
            reduced = stacked.max(dim=0).values
        else:
            reduced = stacked.sum(dim=0)
        tensor.copy_(reduced)
        self._barrier.wait()
        with self._lock:
            if self._reduce_buf:
                self._reduce_buf.clear()
                self.barrier_count += 1
        self._barrier.wait()


def _install_fake_dist(monkeypatch, group: _FakeCpuGroup, rank_tls: threading.local):
    def _all_gather_object(out_list, obj, group=None):
        group.all_gather_object(out_list, obj, rank_tls.rank)

    def _all_reduce(tensor, op=None, group=None):
        group.all_reduce(tensor, op=op)

    monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_object)
    monkeypatch.setattr(torch.distributed, "all_reduce", _all_reduce)


def _run_ranks(
    world_size: int,
    fn,
    *,
    timeout: float | None = None,
    timeout_msg: str = "rank workers deadlocked!",
) -> None:
    pool = ThreadPoolExecutor(max_workers=world_size)
    futures = [pool.submit(fn, r) for r in range(world_size)]
    try:
        for fut in futures:
            try:
                fut.result(timeout=timeout)
            except TimeoutError as exc:
                raise AssertionError(timeout_msg) from exc
    finally:
        pool.shutdown(wait=timeout is None)


class _FakeStatus:
    def __init__(self, ok: bool = True, msg: str = "") -> None:
        self._ok = ok
        self._msg = msg
        self.waited = False

    def Wait(self) -> None:
        self.waited = True

    def Succeeded(self) -> bool:
        return self._ok

    def Code(self) -> int:
        return 0 if self._ok else -1

    def Message(self) -> str:
        return self._msg


@dataclass
class _FakeDesc:
    key: str
    ptr: int
    size: int
    has_fabric: bool = True
    vpod: int = 7

    def pack(self) -> bytes:
        # Matches mori/io/common.hpp MemoryDesc MSGPACK_DEFINE field layout:
        # index 10 = fabric handle bytes, index 11 = vpod id.
        fields: list[Any] = [0] * 12
        fields[0] = self.key.encode()
        fields[1] = int(self.ptr)
        fields[2] = int(self.size)
        fields[eplb_comm._DESC_FABRIC_HANDLE] = (
            b"\x01" * 64 if self.has_fabric else b"\x00" * 64
        )
        fields[eplb_comm._DESC_VPOD_ID] = int(self.vpod)
        return msgspec.msgpack.encode(fields)

    @classmethod
    def unpack(cls, raw: bytes) -> _FakeDesc:
        fields = msgspec.msgpack.decode(raw, type=list[msgspec.Raw])
        key_bytes = eplb_comm._raw_msgpack_bytes(fields[0])
        handle = eplb_comm._raw_msgpack_bytes(fields[eplb_comm._DESC_FABRIC_HANDLE])
        return cls(
            key=key_bytes.decode(),
            ptr=int(msgspec.msgpack.decode(fields[1], type=int)),
            size=int(msgspec.msgpack.decode(fields[2], type=int)),
            has_fabric=bool(handle) and any(handle),
            vpod=int(msgspec.msgpack.decode(fields[eplb_comm._DESC_VPOD_ID], type=int)),
        )


@dataclass
class _FakeEngineDesc:
    key: str

    def pack(self) -> bytes:
        return self.key.encode()

    @classmethod
    def unpack(cls, raw: bytes) -> _FakeEngineDesc:
        return cls(raw.decode())


class _FakeMoriIoWorld:
    """In-process fake ``mori.io`` module implementing the real public API."""

    class BackendType:
        FABRIC = "FABRIC"
        RDMA = "RDMA"

    class MemoryLocationType:
        GPU = "GPU"

    class PollCqMode:
        POLLING = "POLLING"
        EVENT = "EVENT"

    class IOEngineConfig:
        def __init__(self, host: str, port: int) -> None:
            self.host = host
            self.port = port

    class FabricBackendConfig:
        def __init__(self, num_streams: int, num_events: int) -> None:
            self.num_streams = num_streams
            self.num_events = num_events

    class RdmaBackendConfig:
        def __init__(
            self,
            qp_per_transfer: int,
            post_batch_size: int,
            num_worker_threads: int,
            poll_mode: Any,
            enable_notification: bool,
        ) -> None:
            self.qp_per_transfer = qp_per_transfer
            self.post_batch_size = post_batch_size
            self.num_worker_threads = num_worker_threads
            self.poll_mode = poll_mode
            self.enable_notification = enable_notification

    EngineDesc = _FakeEngineDesc
    MemoryDesc = _FakeDesc

    def __init__(self, *, has_fabric: bool = True, fail_transfer: bool = False) -> None:
        self._lock = threading.Lock()
        self._buffers: dict[int, torch.Tensor] = {}
        self._has_fabric = has_fabric
        self._fail_transfer = fail_transfer
        self.write_calls: int = 0
        self.freed_ptrs: list[int] = []

    def fabric_alloc(self, nbytes: int, dev_id: int) -> int:
        buf = torch.zeros(nbytes, dtype=torch.uint8)
        ptr = int(buf.data_ptr())
        with self._lock:
            self._buffers[ptr] = buf
        return ptr

    def fabric_free(self, ptr: int) -> None:
        with self._lock:
            self._buffers.pop(int(ptr), None)
            self.freed_ptrs.append(int(ptr))

    def IOEngine(self, key: str, cfg: Any):
        world = self

        class _Session:
            def __init__(self, local_desc: _FakeDesc, remote_desc: _FakeDesc) -> None:
                self._local = local_desc
                self._remote = remote_desc

            def batch_write(
                self,
                local_offsets: list[int],
                remote_offsets: list[int],
                sizes: list[int],
                uid: int,
            ) -> _FakeStatus:
                if world._fail_transfer:
                    return _FakeStatus(ok=False, msg="injected write failure")
                for lo, ro, sz in zip(local_offsets, remote_offsets, sizes):
                    ctypes.memmove(self._remote.ptr + ro, self._local.ptr + lo, sz)
                with world._lock:
                    world.write_calls += 1
                return _FakeStatus(ok=True)

        class _Engine:
            def __init__(self) -> None:
                self._key = key
                self._backend = None
                self._uid = 0
                self._remote_keys: set[str] = set()

            def create_backend(self, btype: Any, bcfg: Any = None) -> None:
                self._backend = btype

            def get_engine_desc(self) -> _FakeEngineDesc:
                return _FakeEngineDesc(self._key)

            def register_remote_engine(self, desc: _FakeEngineDesc) -> None:
                self._remote_keys.add(desc.key)

            def register_memory(
                self, ptr: int, size: int, dev_id: int, loc: Any
            ) -> _FakeDesc:
                return _FakeDesc(
                    key=self._key,
                    ptr=ptr,
                    size=size,
                    has_fabric=(
                        world._has_fabric
                        if self._backend == world.BackendType.FABRIC
                        else False
                    ),
                )

            def create_session(
                self, local_desc: _FakeDesc, remote_desc: _FakeDesc
            ) -> _Session:
                return _Session(local_desc, remote_desc)

            def allocate_transfer_uid(self) -> int:
                self._uid += 1
                return self._uid

        return _Engine()


class _FakeCcoWorld:
    """In-process fake ``mori.cco`` world implementing the real flat LSA VA API."""

    def __init__(
        self,
        world_size: int,
        *,
        lsa_size: int | None = None,
        lsa_rank_map: list[int] | None = None,
    ) -> None:
        self.world_size = world_size
        self.lsa_size = world_size if lsa_size is None else int(lsa_size)
        self.lsa_rank_map = (
            list(range(world_size)) if lsa_rank_map is None else list(lsa_rank_map)
        )
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(world_size)
        self._slab: torch.Tensor | None = None
        self._per_rank_size: int = 0
        self.dev_comm_closed: int = 0

    def _ensure_slab(self, nbytes: int) -> tuple[int, int]:
        with self._lock:
            if self._slab is None:
                self._per_rank_size = eplb_comm._round_up(nbytes, 4096)
                self._slab = torch.zeros(
                    self.world_size * self._per_rank_size, dtype=torch.uint8
                )
            return int(self._slab.data_ptr()), self._per_rank_size

    def make_comm(self, rank: int):
        world = self
        lsa_rank = world.lsa_rank_map[rank]

        class _DevComm:
            def __init__(self, flat_base: int, per_rank_size: int) -> None:
                self.flat_base = flat_base
                self.per_rank_size = per_rank_size
                self.lsa_rank = lsa_rank
                self.lsa_size = world.lsa_size

            def close(self) -> None:
                with world._lock:
                    world.dev_comm_closed += 1

        class _Comm:
            def alloc_mem(self, nbytes: int):
                flat_base, per_rank = world._ensure_slab(nbytes)
                return SimpleNamespace(
                    ptr=flat_base + lsa_rank * per_rank,
                    size=nbytes,
                )

            def register_window(self, ptr: int, size: int):
                assert ptr > 0 and size > 0
                world._barrier.wait()
                return object()

            def create_dev_comm(self):
                assert world._slab is not None
                return _DevComm(int(world._slab.data_ptr()), world._per_rank_size)

            def barrier(self) -> None:
                world._barrier.wait()

        return _Comm()


# ---------------------------------------------------------------------------
# Shared lightweight test doubles for AsyncEplbWorker & EPLBManager tests
# ---------------------------------------------------------------------------


class _RingComm(eplb_comm.EplbCommunicator):
    def __init__(self, num_buffers: int = 2, cpu_group: Any = None) -> None:
        self._n = num_buffers
        self._cpu_group = cpu_group
        self._active_slot = 0
        self.used_slots: list[int] = []
        self.closed = False

    @property
    def num_recv_buffers(self) -> int:
        return self._n

    def set_buffer_slot(self, slot: int) -> None:
        super().set_buffer_slot(slot)
        self.used_slots.append(slot)

    def add_send(self, tensors, dst_rank, logical_expert_id, src_slot):
        pass

    def add_recv(self, tensors, src_rank, logical_expert_id, dst_slot):
        pass

    def execute(self):
        pass

    def close(self) -> None:
        self.closed = True


def _make_async_manager(eplb, *, communicator: _RingComm, num_layers: int = 2):
    """Build a minimal 1-rank async EPLBManager wired to ``communicator``."""
    num_experts = 2
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        communicator="mori_cco",
        use_async=True,
    )
    p2l = torch.tensor(
        [[0, 1] for _ in range(num_layers)], dtype=torch.int32, device="cpu"
    )
    initial_kw = {
        "num_layers": num_layers,
        "num_logical_experts": num_experts,
        "num_physical_experts": num_experts,
        "ep_size": 1,
        "ep_rank": 0,
        "device": torch.device("cpu"),
    }
    meta = eplb.ExpertLocationMetadata.from_trivial(**initial_kw)
    meta.physical_to_logical_map.copy_(p2l)
    mgr.target.meta = meta
    mgr.target.initial = initial_kw
    mgr.target.layers = {i: SimpleNamespace(layer_id=i) for i in range(num_layers)}
    mgr.target.weights = {
        i: [torch.zeros((num_experts, 4), dtype=torch.float32)]
        for i in range(num_layers)
    }
    mgr.target.communicator = communicator
    mgr.target.temp_slots = [
        [torch.zeros((num_experts, 4), dtype=torch.float32)]
        for _ in range(communicator.num_recv_buffers)
    ]
    mgr.target.temp = mgr.target.temp_slots[0]
    mgr._eplb_main_cpu_group = None
    mgr._eplb_worker_cpu_group = None
    mgr._ep_rank = 0
    mgr._nnodes = 1
    mgr._async_worker = eplb_comm.AsyncEplbWorker(
        device=torch.device("cpu"),
        communicator=communicator,
        worker_cpu_group=None,
    )
    return mgr, meta


# ---------------------------------------------------------------------------
# 1. Real-path multi-rank migration across all 3 MoRI backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["mori_io_fabric", "mori_io_rdma", "mori_cco"])
def test_multirank_migration_real_eplb_path(monkeypatch, backend):
    """4-rank migration through REAL ``eplb._migrate_single_layer`` +
    ``eplb.move_from_buffer`` for all 3 backends (including ``lsa_rank != ep_rank``
    permutation on ``mori_cco``)."""
    world_size, num_local, num_logical = 4, 3, 12
    old_p2l = torch.arange(world_size * num_local, dtype=torch.int32)
    new_p2l = torch.tensor(
        [
            3,
            1,
            9,  # rank 0: keep 1, recv 3 from r1, recv 9 from r3
            6,
            4,
            0,  # rank 1: keep 4, recv 6 from r2, recv 0 from r0
            9,
            7,
            3,  # rank 2: keep 7, recv 9 from r3, recv 3 from r1
            0,
            10,
            6,  # rank 3: keep 10, recv 0 from r0, recv 6 from r2
        ],
        dtype=torch.int32,
    )

    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    mori_io = _FakeMoriIoWorld(has_fabric=True)
    # Permute lsa_rank vs ep_rank to verify flat LSA pointer gather math.
    cco_world = _FakeCcoWorld(world_size, lsa_rank_map=[2, 0, 3, 1])

    with atom_without_aiter():
        from atom.model_ops import eplb

    def _ground_truth(logical: int) -> tuple[torch.Tensor, torch.Tensor]:
        w13 = torch.full((4, 8), float(logical * 100 + 1), dtype=torch.float32)
        w2 = torch.full((3,), (logical * 17 + 5) % 251, dtype=torch.uint8)
        return w13, w2

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w13 = torch.empty((num_local, 4, 8), dtype=torch.float32)
        w2 = torch.empty((num_local, 3), dtype=torch.uint8)
        for slot in range(num_local):
            le = int(old_p2l[rank * num_local + slot].item())
            w13[slot], w2[slot] = _ground_truth(le)
        weights = [w13, w2]

        comm = eplb_comm.create_eplb_communicator(
            backend=backend,
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer={0: weights},
            mori_io_module=mori_io if backend != "mori_cco" else None,
            cco_comm=cco_world.make_comm(rank) if backend == "mori_cco" else None,
        )
        assert comm is not None
        try:
            temp = comm.owned_expert_buffers[0]
            plan = eplb._migrate_single_layer(
                routed_experts_weights=weights,
                temp_buffers=temp,
                old_p2l_layer=old_p2l,
                new_p2l_layer=new_p2l,
                num_local_physical_experts=num_local,
                num_gpu_per_node=world_size,
                rank=rank,
                world_size=world_size,
                ep_group=None,
                num_logical_experts=num_logical,
                communicator=comm,
            )
            eplb.move_from_buffer(plan, temp, weights)
            for slot in range(num_local):
                le = int(new_p2l[rank * num_local + slot].item())
                exp_w13, exp_w2 = _ground_truth(le)
                assert torch.equal(weights[0][slot], exp_w13)
                assert torch.equal(weights[1][slot], exp_w2)
        finally:
            comm.close()

    _run_ranks(world_size, _worker, timeout=10.0)
    if backend in ("mori_io_fabric", "mori_io_rdma"):
        assert mori_io.write_calls > 0
        if backend == "mori_io_fabric":
            assert len(mori_io.freed_ptrs) == world_size
    else:
        assert cco_world.dev_comm_closed == world_size
    assert group.barrier_count >= 2


def test_mori_io_fabric_rejects_missing_fabric_handle(monkeypatch):
    group = _FakeCpuGroup(1)
    rank_tls = threading.local()
    rank_tls.rank = 0
    _install_fake_dist(monkeypatch, group, rank_tls)
    world = _FakeMoriIoWorld(has_fabric=False)
    tmpl = [torch.zeros((2, 4), dtype=torch.float32)]

    with pytest.raises(RuntimeError, match="has no fabric handle"):
        eplb_comm.MoriIoFabricEplbCommunicator(
            cpu_group=group,
            rank=0,
            world_size=1,
            template_layer=tmpl,
            mori_io_module=world,
        )
    # Slab freed cleanly on init failure.
    assert len(world.freed_ptrs) == 1


@pytest.mark.parametrize("backend", ["mori_io_fabric", "mori_io_rdma"])
def test_mori_io_surfaces_transfer_failure(monkeypatch, backend):
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    world = _FakeMoriIoWorld(has_fabric=True, fail_transfer=True)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w = [torch.zeros((2, 4), dtype=torch.float32)]
        comm = eplb_comm.create_eplb_communicator(
            backend=backend,
            cpu_group=group,
            rank=rank,
            world_size=2,
            expert_weights_of_layer={0: w},
            mori_io_module=world,
        )
        assert comm is not None
        try:
            comm.set_transfer_context(recv_rows_by_rank=[{2: 0}, {0: 0}])
            comm.add_send([w[0][0]], 1 - rank, 0 if rank == 0 else 2, 0)
            with pytest.raises(RuntimeError, match="injected write failure"):
                comm.execute()
        finally:
            comm.close()

    _run_ranks(2, _worker, timeout=5.0)


def test_mori_cco_standalone_init_and_fallback(monkeypatch):
    """Verify standalone ``Communicator.get_unique_id`` / ``init(per_rank_vmm)``
    / ``destroy()``, plus ``init`` failure converting to ``_ProbeFallbackError``
    under ``probe_consensus=True``."""
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    cco_world = _FakeCcoWorld(2)
    seen_init: list[dict[str, Any]] = []
    destroyed: list[int] = []
    lock = threading.Lock()

    class _StandaloneComm:
        @staticmethod
        def get_unique_id() -> bytes:
            return b"fake-cco-uid-123"

        @staticmethod
        def init(world_size: int, rank: int, uid: bytes, per_rank_vmm: int = 0):
            inner = cco_world.make_comm(rank)
            with lock:
                seen_init.append(
                    {
                        "world_size": world_size,
                        "rank": rank,
                        "uid": uid,
                        "per_rank_vmm": per_rank_vmm,
                    }
                )
            inner.destroy = lambda: destroyed.append(rank)
            return inner

    fake_mod = SimpleNamespace(Communicator=_StandaloneComm)

    def _ok_worker(rank: int) -> None:
        rank_tls.rank = rank
        w = [torch.zeros((2, 4), dtype=torch.float32)]
        comm = eplb_comm.MoriCcoSymmMemEplbCommunicator(
            cpu_group=group,
            rank=rank,
            world_size=2,
            template_layer=w,
            mori_cco_module=fake_mod,
        )
        comm.close()

    _run_ranks(2, _ok_worker, timeout=5.0)
    assert len(seen_init) == 2
    assert all(rec["uid"] == b"fake-cco-uid-123" for rec in seen_init)
    assert all(rec["per_rank_vmm"] >= eplb_comm._CCO_VMM_HEADROOM for rec in seen_init)
    assert sorted(destroyed) == [0, 1]

    # Single-rank Communicator.init failure under probe_consensus=True raises
    # _ProbeFallbackError on all ranks without deadlocking on cco_comm.barrier().
    # A real 2-rank threading.Barrier catches any AB-BA deadlock if barrier()
    # were invoked before group_agree(init_exc is None).
    cco_init_barrier = threading.Barrier(2)

    class _FailingInitComm:
        @staticmethod
        def get_unique_id() -> bytes:
            return b"uid"

        @staticmethod
        def init(world_size: int, rank: int, uid: bytes, per_rank_vmm: int = 0):
            if rank == 1:
                raise RuntimeError("injected CCO init failure")
            return SimpleNamespace(
                barrier=lambda: cco_init_barrier.wait(timeout=3.0),
                destroy=lambda: None,
            )

    def _fail_worker(rank: int) -> None:
        rank_tls.rank = rank
        with pytest.raises(eplb_comm._ProbeFallbackError):
            eplb_comm.MoriCcoSymmMemEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=2,
                template_layer=[torch.zeros((2, 4), dtype=torch.float32)],
                mori_cco_module=SimpleNamespace(Communicator=_FailingInitComm),
                probe_consensus=True,
            )

    _run_ranks(2, _fail_worker, timeout=5.0)

    # Single-rank Communicator.barrier() failure after init under
    # probe_consensus=True closes cco_comm and raises _ProbeFallbackError on all ranks.
    barrier_destroyed: list[int] = []

    class _FailingBarrierComm:
        @staticmethod
        def get_unique_id() -> bytes:
            return b"uid"

        @staticmethod
        def init(world_size: int, rank: int, uid: bytes, per_rank_vmm: int = 0):
            def _bar() -> None:
                if rank == 1:
                    raise RuntimeError("injected CCO barrier failure")

            return SimpleNamespace(
                barrier=_bar,
                destroy=lambda: barrier_destroyed.append(rank),
            )

    def _fail_barrier_worker(rank: int) -> None:
        rank_tls.rank = rank
        with pytest.raises(eplb_comm._ProbeFallbackError):
            eplb_comm.MoriCcoSymmMemEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=2,
                template_layer=[torch.zeros((2, 4), dtype=torch.float32)],
                mori_cco_module=SimpleNamespace(Communicator=_FailingBarrierComm),
                probe_consensus=True,
            )

    _run_ranks(2, _fail_barrier_worker, timeout=5.0)
    assert sorted(barrier_destroyed) == [0, 1]

    # Verify _desc_fabric_info handles non-UTF-8 msgpack str8 (64-byte C char[64]),
    # str16, signed int8 array, and rejects truncated descriptors cleanly.
    raw_str8_64 = bytes([0xD9, 64]) + bytes([0xFF]) + bytes(63)
    raw_str8_zero = bytes([0xD9, 64]) + bytes(64)
    raw_non_utf8 = b"\xda\x00\x04\xff\xfe\xfd\x00"
    raw_zero = b"\xda\x00\x04\x00\x00\x00\x00"
    payload_str8 = (
        bytes([0x9C, 0, 1, 2, 3, 4, 5, 6, 7])
        + raw_str8_64
        + bytes([0])
        + raw_str8_64
        + bytes([5])
    )
    assert eplb_comm._desc_fabric_info(payload_str8) == (True, 5)
    payload_str8_zero = (
        bytes([0x9C, 0, 1, 2, 3, 4, 5, 6, 7])
        + raw_str8_64
        + bytes([0])
        + raw_str8_zero
        + bytes([5])
    )
    assert eplb_comm._desc_fabric_info(payload_str8_zero) == (False, 5)
    payload_str = (
        bytes([0x9C, 0, 1, 2, 3, 4, 5, 6, 7])
        + raw_non_utf8
        + bytes([0])
        + raw_non_utf8
        + bytes([9])
    )
    assert eplb_comm._desc_fabric_info(payload_str) == (True, 9)
    payload_str_zero = (
        bytes([0x9C, 0, 1, 2, 3, 4, 5, 6, 7])
        + raw_non_utf8
        + bytes([0])
        + raw_zero
        + bytes([4])
    )
    assert eplb_comm._desc_fabric_info(payload_str_zero) == (False, 4)
    payload_arr = msgspec.msgpack.encode([0] * 10 + [[-1, 0, 1], 11])
    assert eplb_comm._desc_fabric_info(payload_arr) == (True, 11)
    with pytest.raises(RuntimeError, match="Unexpected MoRIIO MemoryDesc field count"):
        eplb_comm._desc_fabric_info(msgspec.msgpack.encode([0, 1, 2]))


@pytest.mark.parametrize("probe_consensus", [False, True])
def test_mori_cco_rejects_split_lsa_domain_and_bad_offset(monkeypatch, probe_consensus):
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    cco_world = _FakeCcoWorld(2, lsa_size=1)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        expected = eplb_comm._ProbeFallbackError if probe_consensus else RuntimeError
        with pytest.raises(expected, match="lsa_size=1 < world_size=2"):
            eplb_comm.MoriCcoSymmMemEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=2,
                template_layer=[torch.zeros((2, 4), dtype=torch.float32)],
                cco_comm=cco_world.make_comm(rank),
                probe_consensus=probe_consensus,
            )

    _run_ranks(2, _worker, timeout=5.0)
    assert cco_world.dev_comm_closed == 2

    # Out-of-bounds local_off rejected loudly.
    bad_comm = SimpleNamespace(
        create_dev_comm=lambda: SimpleNamespace(
            flat_base=0x1000,
            per_rank_size=256,
            lsa_rank=0,
            lsa_size=1,
            close=lambda: None,
        ),
        barrier=lambda: None,
    )
    with pytest.raises(RuntimeError, match="out of LSA slot bounds"):
        eplb_comm._resolve_cco_lsa_ptrs(
            bad_comm, local_ptr=0x1000 + 200, world_size=1, total_bytes=128
        )


# ---------------------------------------------------------------------------
# 2. Config validation & symm_mem auto-selection / fallback consensus
# ---------------------------------------------------------------------------


def test_eplb_config_communicator_and_async_validation():
    from atom.config import EPLB_COMMUNICATORS, EPLBConfig

    default = EPLBConfig()
    assert default.communicator == "rccl"
    assert default.use_async is False

    for backend in EPLB_COMMUNICATORS:
        cfg = EPLBConfig.from_dict(
            {"communicator": backend, "use_async": backend != "rccl"}
        )
        assert cfg.communicator == backend
        assert cfg.use_async is (backend != "rccl")

    with pytest.raises(AssertionError, match="use_async=True cannot run"):
        EPLBConfig.from_dict({"communicator": "rccl", "use_async": True})

    with pytest.raises(AssertionError, match="eplb.communicator must be one of"):
        EPLBConfig.from_dict({"communicator": "bogus_backend"})

    with pytest.raises(TypeError, match="eplb.use_async must be true or false"):
        EPLBConfig.from_dict({"communicator": "symm_mem", "use_async": "false"})

    with atom_without_aiter():
        from atom.model_ops import eplb

    mon = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    bad_use_async: Any = "false"
    with pytest.raises(TypeError, match="use_async must be bool"):
        eplb.EPLBManager(
            enabled=True,
            monitor=mon,
            rebalance_interval=1,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            communicator="symm_mem",
            use_async=bad_use_async,
        )


def test_symm_mem_auto_selection_and_hip_error_cleanup(monkeypatch):
    """``symm_mem`` tries ``mori_cco -> mori_io_fabric -> mori_io_rdma``
    unconditionally, clears sticky HIP errors on failed probes, and raises
    ``RuntimeError`` if every candidate fails."""
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    tmpl = [torch.zeros((2, 4), dtype=torch.float32)]

    # 1. Unified LSA available -> MoriCcoSymmMemEplbCommunicator
    cco_world = _FakeCcoWorld(2)
    chosen_cco: list[Any] = [None, None]

    def _w1(rank: int) -> None:
        rank_tls.rank = rank
        c = eplb_comm.create_eplb_communicator(
            backend="symm_mem",
            cpu_group=group,
            rank=rank,
            world_size=2,
            expert_weights_of_layer={0: tmpl},
            num_buffers=2,
            cco_comm=cco_world.make_comm(rank),
            mori_io_module=_FakeMoriIoWorld(has_fabric=True),
        )
        chosen_cco[rank] = c
        assert c is not None
        c.close()

    _run_ranks(2, _w1, timeout=5.0)
    assert all(
        isinstance(c, eplb_comm.MoriCcoSymmMemEplbCommunicator) for c in chosen_cco
    )

    # 2. Split LSA CCO -> falls back to mori_io_fabric
    split_cco = _FakeCcoWorld(2, lsa_size=1)
    chosen_fab: list[Any] = [None, None]

    def _w2(rank: int) -> None:
        rank_tls.rank = rank
        c = eplb_comm.create_eplb_communicator(
            backend="symm_mem",
            cpu_group=group,
            rank=rank,
            world_size=2,
            expert_weights_of_layer={0: tmpl},
            cco_comm=split_cco.make_comm(rank),
            mori_io_module=_FakeMoriIoWorld(has_fabric=True),
        )
        chosen_fab[rank] = c
        assert c is not None
        c.close()

    _run_ranks(2, _w2, timeout=5.0)
    assert all(
        isinstance(c, eplb_comm.MoriIoFabricEplbCommunicator) for c in chosen_fab
    )

    # 3. CCO fails + fabric_alloc returns NULL -> drains HIP error -> mori_io_rdma
    hip_clears: list[int] = []
    monkeypatch.setattr(
        eplb_comm, "_clear_hip_last_error", lambda: hip_clears.append(1)
    )
    rdma_world = _FakeMoriIoWorld(has_fabric=False)
    monkeypatch.setattr(rdma_world, "fabric_alloc", lambda nbytes, dev_id: 0)
    split_cco3 = _FakeCcoWorld(2, lsa_size=1)
    chosen_rdma: list[Any] = [None, None]

    def _w3(rank: int) -> None:
        rank_tls.rank = rank
        c = eplb_comm.create_eplb_communicator(
            backend="symm_mem",
            cpu_group=group,
            rank=rank,
            world_size=2,
            expert_weights_of_layer={0: tmpl},
            cco_comm=split_cco3.make_comm(rank),
            mori_io_module=rdma_world,
        )
        chosen_rdma[rank] = c
        assert c is not None
        c.close()

    _run_ranks(2, _w3, timeout=5.0)
    assert all(isinstance(c, eplb_comm.MoriIoRdmaEplbCommunicator) for c in chosen_rdma)
    assert len(hip_clears) >= 2

    # 4. All 3 candidates fail -> RuntimeError naming all three
    broken_io = _FakeMoriIoWorld(has_fabric=False)
    monkeypatch.setattr(
        broken_io,
        "IOEngine",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no io")),
    )
    split_cco4 = _FakeCcoWorld(2, lsa_size=1)

    def _w4(rank: int) -> None:
        rank_tls.rank = rank
        with pytest.raises(RuntimeError, match="found no usable MoRI backend"):
            eplb_comm.create_eplb_communicator(
                backend="symm_mem",
                cpu_group=group,
                rank=rank,
                world_size=2,
                expert_weights_of_layer={0: tmpl},
                cco_comm=split_cco4.make_comm(rank),
                mori_io_module=broken_io,
            )

    _run_ranks(2, _w4, timeout=5.0)


def test_auto_select_single_rank_local_failure_no_deadlock(monkeypatch):
    """Single-rank local failures during ``symm_mem`` probing (CCO ``alloc_mem``
    or Fabric ``fabric_alloc``) agree via ``group_agree`` and fall back cleanly."""
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    tmpl = [torch.zeros((2, 4), dtype=torch.float32)]

    # Rank 1 fails CCO alloc_mem -> both fall back to mori_io_fabric
    cco_world = _FakeCcoWorld(2)
    fab_world = _FakeMoriIoWorld(has_fabric=True)
    chosen1: list[Any] = [None, None]

    def _w1(rank: int) -> None:
        rank_tls.rank = rank
        raw_cco = cco_world.make_comm(rank)
        if rank == 1:
            raw_cco.alloc_mem = lambda _n: (_ for _ in ()).throw(RuntimeError("oom"))
        c = eplb_comm.create_eplb_communicator(
            backend="symm_mem",
            cpu_group=group,
            rank=rank,
            world_size=2,
            expert_weights_of_layer={0: tmpl},
            cco_comm=raw_cco,
            mori_io_module=fab_world,
        )
        chosen1[rank] = c
        assert c is not None
        c.close()

    _run_ranks(2, _w1, timeout=5.0)
    assert all(isinstance(c, eplb_comm.MoriIoFabricEplbCommunicator) for c in chosen1)

    # Rank 1 fails Fabric fabric_alloc -> both fall back to mori_io_rdma
    rdma_world = _FakeMoriIoWorld(has_fabric=True)
    orig_alloc = rdma_world.fabric_alloc

    def _flaky_fabric_alloc(nbytes: int, dev_id: int) -> int:
        if rank_tls.rank == 1:
            raise RuntimeError("rank 1 fabric_alloc OOM")
        return orig_alloc(nbytes, dev_id)

    monkeypatch.setattr(rdma_world, "fabric_alloc", _flaky_fabric_alloc)
    split_cco_fab = _FakeCcoWorld(2, lsa_size=1)
    chosen2: list[Any] = [None, None]

    def _w2(rank: int) -> None:
        rank_tls.rank = rank
        c = eplb_comm.create_eplb_communicator(
            backend="symm_mem",
            cpu_group=group,
            rank=rank,
            world_size=2,
            expert_weights_of_layer={0: tmpl},
            cco_comm=split_cco_fab.make_comm(rank),
            mori_io_module=rdma_world,
        )
        chosen2[rank] = c
        assert c is not None
        c.close()

    _run_ranks(2, _w2, timeout=5.0)
    assert all(isinstance(c, eplb_comm.MoriIoRdmaEplbCommunicator) for c in chosen2)


@pytest.mark.parametrize("fail_stage", ["desc_alloc", "triton_warmup"])
def test_auto_select_cco_phase1_desc_and_warmup_failure_falls_back(
    monkeypatch, fail_stage
):
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    tmpl = [torch.zeros((2, 4), dtype=torch.float32)]

    monkeypatch.setattr(eplb_comm, "_use_cco_p2p_kernel", lambda _dev: True)
    monkeypatch.setattr(eplb_comm, "_get_cco_p2p_copy_kernel", lambda: object())

    def _fake_alloc_desc(self, capacity: int) -> None:
        if fail_stage == "desc_alloc" and rank_tls.rank == 1:
            raise RuntimeError("rank 1 pinned alloc failed")
        self._desc_src_d = torch.empty((capacity,), dtype=torch.int64)

    def _fake_warmup(self, local_ptr: int) -> None:
        if fail_stage == "triton_warmup" and rank_tls.rank == 1:
            raise RuntimeError("rank 1 Triton JIT failed")

    monkeypatch.setattr(
        eplb_comm.MoriCcoSymmMemEplbCommunicator,
        "_alloc_desc_buffers",
        _fake_alloc_desc,
    )
    monkeypatch.setattr(
        eplb_comm.MoriCcoSymmMemEplbCommunicator, "_warmup_p2p_kernel", _fake_warmup
    )

    cco_init_calls = [0, 0]

    class _SentinelCco:
        @staticmethod
        def get_unique_id():
            cco_init_calls[rank_tls.rank] += 1
            raise AssertionError("Phase 2 must not be entered after Phase 1 failure")

    fab_world = _FakeMoriIoWorld(has_fabric=True)
    chosen: list[Any] = [None, None]

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        c = eplb_comm.create_eplb_communicator(
            backend="symm_mem",
            cpu_group=group,
            rank=rank,
            world_size=2,
            expert_weights_of_layer={0: tmpl},
            mori_cco_module=SimpleNamespace(Communicator=_SentinelCco),
            mori_io_module=fab_world,
        )
        chosen[rank] = c
        assert c is not None
        c.close()

    _run_ranks(2, _worker, timeout=5.0)
    assert cco_init_calls == [0, 0]
    assert all(isinstance(c, eplb_comm.MoriIoFabricEplbCommunicator) for c in chosen)


# ---------------------------------------------------------------------------
# 3. Ring-buffer isolation, coalescing, and metadata update (CPU lane)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["mori_io_fabric", "mori_io_rdma", "mori_cco"])
def test_mori_backends_double_buffer_slot_isolation(monkeypatch, backend):
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    mori_io = _FakeMoriIoWorld(has_fabric=True)
    cco_world = _FakeCcoWorld(2)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w0 = [torch.full((2, 4), float(rank * 10 + 1), dtype=torch.float32)]
        w1 = [torch.full((2, 4), float(rank * 10 + 2), dtype=torch.float32)]
        comm = eplb_comm.create_eplb_communicator(
            backend=backend,
            cpu_group=group,
            rank=rank,
            world_size=2,
            expert_weights_of_layer={0: w0, 1: w1},
            num_buffers=2,
            mori_io_module=mori_io if backend != "mori_cco" else None,
            cco_comm=cco_world.make_comm(rank) if backend == "mori_cco" else None,
        )
        assert comm is not None
        try:
            assert comm.num_recv_buffers == 2
            with pytest.raises(ValueError, match="out of range"):
                comm.set_buffer_slot(2)
            with pytest.raises(ValueError, match="out of range"):
                comm.set_buffer_slot(-1)

            slots = comm.owned_expert_buffers
            assert len(slots) == 2
            peer = 1 - rank
            comm.set_buffer_slot(0)
            comm.set_transfer_context(recv_rows_by_rank=[{2: 0}, {0: 0}])
            comm.add_send([w0[0][0]], peer, rank * 2, 0)
            comm.execute()

            comm.set_buffer_slot(1)
            comm.set_transfer_context(recv_rows_by_rank=[{2: 1}, {0: 1}])
            comm.add_send([w1[0][1]], peer, rank * 2, 1)
            comm.execute()

            assert torch.all(slots[0][0][0] == float(peer * 10 + 1))
            assert torch.all(slots[1][0][1] == float(peer * 10 + 2))
        finally:
            comm.close()

    _run_ranks(2, _worker, timeout=5.0)


def test_coalesce_ptr_copies_and_move_from_buffer_cpu():
    # Pointer coalescing helper
    assert eplb_comm._coalesce_ptr_copies([]) == []
    assert eplb_comm._coalesce_ptr_copies([(100, 200, 0)]) == []
    ops = [
        (1000, 5000, 64),
        (1064, 5064, 128),
        (2000, 5192, 32),  # dst contiguous, src NOT contiguous -> do not merge
        (3000, 4000, 16),
        (3016, 4016, 16),
    ]
    assert eplb_comm._coalesce_ptr_copies(ops) == [
        (3000, 4000, 32),
        (1000, 5000, 192),
        (2000, 5192, 32),
    ]

    # CPU-lane test of eplb.move_from_buffer contiguous-run coalescing &
    # ExpertLocationMetadata.update(check_expert_map=...)
    with atom_without_aiter():
        from atom.model_ops import eplb

    temp = [torch.arange(16, dtype=torch.float32).reshape(8, 2)]
    weight_raw = torch.full((8, 2), -1.0, dtype=torch.float32)
    copied_slices: list[slice] = []

    class _CountingWeight:
        shape = weight_raw.shape

        def __getitem__(self, key):
            copied_slices.append(key)
            return weight_raw[key]

    # Include consecutive src_slot with non-consecutive dst_slot ((2, 3) -> (3, 5))
    # to pin dst-contiguity splitting in move_from_buffer.
    plan = [(0, 0), (1, 1), (2, 3), (3, 5), (4, 6), (5, 7)]
    eplb.move_from_buffer(plan, temp, [_CountingWeight()])
    assert copied_slices == [slice(0, 2), slice(3, 4), slice(5, 8)]
    assert torch.equal(weight_raw[0:2], temp[0][0:2])
    assert torch.equal(weight_raw[3], temp[0][2])
    assert torch.equal(weight_raw[5:8], temp[0][3:6])

    meta_a = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=2,
        num_logical_experts=4,
        num_physical_experts=4,
        ep_size=2,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    meta_b = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=2,
        num_logical_experts=4,
        num_physical_experts=4,
        ep_size=2,
        ep_rank=0,
        device=torch.device("cpu"),
    )
    meta_b.physical_to_logical_map[0] = torch.tensor([1, 0, 3, 2], dtype=torch.int32)
    # Tamper expert_map: check_expert_map=True must reject, False must skip.
    meta_b.expert_map[0, 0] = 99
    with pytest.raises(AssertionError, match="expert_map changed across rebalance"):
        meta_a.update(meta_b, [0], check_expert_map=True)
    meta_a.update(meta_b, [0], check_expert_map=False)
    assert torch.equal(
        meta_a.physical_to_logical_map[0], torch.tensor([1, 0, 3, 2], dtype=torch.int32)
    )


# ---------------------------------------------------------------------------
# 4. AsyncEplbWorker pipelining, backpressure, error latching & cancel/close
# ---------------------------------------------------------------------------


def test_async_eplb_worker_double_buffer_slow_consumer(monkeypatch):
    """Slow consumer: bg thread prefetches layers 0 & 1 into slots 0 & 1, then
    blocks before layer 2 until main thread commits layer 0 (slot 0)."""
    world_size = 2
    main_group = _FakeCpuGroup(world_size)
    worker_group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, main_group, rank_tls)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm(num_buffers=2, cpu_group=worker_group)
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            communicator=comm,
            worker_cpu_group=worker_group,
        )
        started: list[int] = []
        two_started = threading.Event()
        layer2_started = threading.Event()
        slot_contents: dict[int, int] = {}

        def _transfer(layer_id, old_m, new_m, bg_stream):
            rank_tls.rank = rank
            slot = comm.active_buffer_slot
            started.append(layer_id)
            if layer_id == 2:
                layer2_started.set()
            slot_contents[slot] = layer_id
            eplb_comm._cpu_barrier(worker_group)
            if len(started) == 2:
                two_started.set()
            return [(0, layer_id)]

        committed: list[tuple[int, int, int]] = []
        try:
            worker.submit(
                layer_ids=[0, 1, 2, 3],
                old_meta=None,
                new_meta=None,
                transfer_fn=_transfer,
            )
            assert two_started.wait(timeout=5.0)
            time.sleep(0.05)
            assert not layer2_started.is_set()
            assert started == [0, 1]

            def _commit(pending: eplb_comm.PendingLayerCommit) -> None:
                committed.append(
                    (
                        pending.layer_id,
                        pending.buffer_slot,
                        slot_contents[pending.buffer_slot],
                    )
                )

            deadline = time.monotonic() + 5.0
            while worker.in_progress and time.monotonic() < deadline:
                if not worker.try_consume_ready(main_group, _commit):
                    time.sleep(0.005)
            assert not worker.in_progress
            assert committed == [(0, 0, 0), (1, 1, 1), (2, 0, 2), (3, 1, 3)]
            assert comm.used_slots == [0, 1, 0, 1]
        finally:
            worker.close(timeout=5.0)

    _run_ranks(world_size, _worker, timeout=10.0)


def test_async_eplb_worker_double_buffer_fast_consumer_and_back_to_back(monkeypatch):
    """Fast consumer with skewed ranks & odd/even back-to-back rebalances."""
    world_size = 2
    main_group = _FakeCpuGroup(world_size)
    worker_group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, main_group, rank_tls)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm(num_buffers=2, cpu_group=worker_group)
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            communicator=comm,
            worker_cpu_group=worker_group,
        )

        def _transfer(layer_id, old_m, new_m, bg_stream):
            rank_tls.rank = rank
            time.sleep(0.015 if rank == 1 else 0.002)
            eplb_comm._cpu_barrier(worker_group)
            return [(0, layer_id)]

        try:
            for job_layers in ([0, 1, 2], [10, 11, 12, 13]):
                committed: list[tuple[int, int]] = []
                empty_polls = 0
                worker.submit(
                    layer_ids=job_layers,
                    old_meta=None,
                    new_meta=None,
                    transfer_fn=_transfer,
                )
                deadline = time.monotonic() + 5.0
                while worker.in_progress and time.monotonic() < deadline:
                    if not worker.try_consume_ready(
                        main_group,
                        lambda p, c=committed: c.append((p.layer_id, p.buffer_slot)),
                    ):
                        empty_polls += 1
                        time.sleep(0.001)
                assert not worker.in_progress
                assert [lid for lid, _ in committed] == job_layers
                assert [s for _, s in committed] == [
                    i % 2 for i in range(len(job_layers))
                ]
                assert empty_polls >= 1
        finally:
            worker.close(timeout=5.0)

    _run_ranks(world_size, _worker, timeout=10.0)


def test_async_worker_error_propagation_and_submit_validation(monkeypatch):
    """Single-rank and multi-rank background errors latch in lockstep, plus
    ``submit()`` rejects duplicate ``layer_ids``, active jobs, and latched errors."""
    # Single-rank error + submit validation
    comm0 = _RingComm(num_buffers=2)
    worker0 = eplb_comm.AsyncEplbWorker(device=torch.device("cpu"), communicator=comm0)
    try:
        with pytest.raises(ValueError, match="distinct layer_ids"):
            worker0.submit(
                layer_ids=[0, 0],
                old_meta=None,
                new_meta=None,
                transfer_fn=lambda *_: [],
            )

        gate = threading.Event()
        worker0.submit(
            layer_ids=[0],
            old_meta=None,
            new_meta=None,
            transfer_fn=lambda *_: (gate.wait(2.0), [])[1],
        )
        with pytest.raises(RuntimeError, match="already active"):
            worker0.submit(
                layer_ids=[1], old_meta=None, new_meta=None, transfer_fn=lambda *_: []
            )
        gate.set()
        worker0.drain(None)

        worker0.submit(
            layer_ids=[0],
            old_meta=None,
            new_meta=None,
            transfer_fn=lambda *_: (_ for _ in ()).throw(RuntimeError("injected boom")),
        )
        with pytest.raises(RuntimeError, match="failed on at least one EP rank"):
            worker0.drain(None)
        with pytest.raises(RuntimeError, match="previously failed"):
            worker0.submit(
                layer_ids=[1], old_meta=None, new_meta=None, transfer_fn=lambda *_: []
            )
    finally:
        worker0.close(timeout=5.0)

    # 2-rank lockstep error latching (rank 1 fails -> rank 0 also raises)
    main_group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, main_group, rank_tls)
    saw_error = [False, False]

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            communicator=_RingComm(num_buffers=2),
            worker_cpu_group=None,
        )
        try:

            def _transfer(layer_id, old_m, new_m, bg_stream):
                if rank == 1:
                    raise RuntimeError("rank 1 injected transfer failure")
                return [(0, layer_id)]

            w.submit(layer_ids=[0], old_meta=None, new_meta=None, transfer_fn=_transfer)
            if rank == 1:
                deadline = time.monotonic() + 2.0
                while w.error is None and time.monotonic() < deadline:
                    time.sleep(0.002)
                assert w.in_progress is True
            with pytest.raises(RuntimeError, match="failed on at least one EP rank"):
                w.drain(main_group, commit_fn=lambda _p: None)
            saw_error[rank] = True
            assert w.in_progress is False
        finally:
            w.close(timeout=5.0)

    _run_ranks(2, _worker, timeout=5.0)
    assert saw_error == [True, True]


def test_async_worker_lockstep_cancel_and_close_startup_race(monkeypatch):
    """``drain(cancel=True)`` aborts remaining layers in lockstep, and
    immediate ``submit()`` -> ``close()`` across ranks exits cleanly without
    hanging on ``worker_cpu_group``."""
    world_size = 2
    main_group = _FakeCpuGroup(world_size)
    worker_group = _FakeCpuGroup(world_size, timeout=2.0)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, main_group, rank_tls)
    transferred: list[list[int]] = [[], []]

    def _cancel_worker(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm(num_buffers=2, cpu_group=worker_group)
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            communicator=comm,
            worker_cpu_group=worker_group,
        )
        first_done = threading.Event()

        def _transfer(layer_id, old_m, new_m, bg_stream):
            rank_tls.rank = rank
            transferred[rank].append(layer_id)
            eplb_comm._cpu_barrier(worker_group)
            if layer_id == 0:
                first_done.set()
                time.sleep(0.05)
            return [(0, layer_id)]

        try:
            worker.submit(
                layer_ids=[0, 1, 2, 3, 4],
                old_meta=None,
                new_meta=None,
                transfer_fn=_transfer,
            )
            assert first_done.wait(timeout=5.0)
            worker.drain(main_group, commit_fn=None, cancel=True)
            assert not worker.in_progress
            assert worker.error is None
        finally:
            worker.close(timeout=5.0)

    _run_ranks(world_size, _cancel_worker, timeout=5.0)
    assert transferred[0] == transferred[1]
    assert len(transferred[0]) < 5

    # Startup race: submit() followed immediately by close() on all ranks
    # (rank 1 starts earlier than rank 0 -> both still participate in idx=0 cancel).
    race_group = _FakeCpuGroup(world_size, timeout=2.0)

    def _race_worker(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm(num_buffers=2, cpu_group=race_group)
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            communicator=comm,
            worker_cpu_group=race_group,
        )
        worker.submit(
            layer_ids=[0, 1],
            old_meta=None,
            new_meta=None,
            transfer_fn=lambda lid, *_a: [(0, lid)],
        )
        if rank == 1:
            time.sleep(0.02)
        worker.close(timeout=2.0)
        assert not worker.is_alive

    _run_ranks(world_size, _race_worker, timeout=5.0)


# ---------------------------------------------------------------------------
# 5. EPLBManager async lifecycle, draft placement, teardown, init & singleton
# ---------------------------------------------------------------------------


def test_eplb_manager_async_lifecycle_draft_and_teardown(monkeypatch):
    """Covers real ``EPLBManager._migrate()`` async commit (verifying
    ``check_expert_map=False``), discard/reset/restore/offline-rebalance,
    draft placement with its own communicator, worker error symmetry, and
    ``close(timeout=...)`` preserving comm & not emitting ``after()`` if alive."""
    with atom_without_aiter():
        from atom.model_ops import eplb

    # --- Case 1: normal completion + check_expert_map=False + draft placement ---
    target_comm = _RingComm(num_buffers=2)
    draft_comm = _RingComm(num_buffers=2)
    mgr, meta = _make_async_manager(eplb, communicator=target_comm, num_layers=2)

    # Add a second (draft) ExpertPlacement with its own communicator.
    draft_mon = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    draft = eplb.ExpertPlacement(
        draft_mon, eplb.make_placement_policy("naive"), "draft "
    )
    draft_initial = {
        "num_layers": 1,
        "num_logical_experts": 2,
        "num_physical_experts": 2,
        "ep_size": 1,
        "ep_rank": 0,
        "device": torch.device("cpu"),
    }
    draft.meta = eplb.ExpertLocationMetadata.from_trivial(**draft_initial)
    draft.initial = draft_initial
    draft.layers = {0: SimpleNamespace(layer_id=0)}
    draft.weights = {0: [torch.zeros((2, 4), dtype=torch.float32)]}
    draft.communicator = draft_comm
    draft.temp_slots = [[torch.zeros((2, 4), dtype=torch.float32)] for _ in range(2)]
    draft.temp = draft.temp_slots[0]
    mgr.placements.append(draft)

    events: list[tuple[str, Any]] = []
    mgr.add_move_listener(
        lambda layers: events.append(("before", sorted(layers))),
        lambda layers, rows, initial: events.append(("after", sorted(layers), initial)),
    )

    seen_check_flags: list[bool] = []
    orig_commit_layer = eplb.commit_layer

    def _spy_commit_layer(*args, **kwargs):
        seen_check_flags.append(bool(kwargs.get("check_expert_map", True)))
        return orig_commit_layer(*args, **kwargs)

    monkeypatch.setattr(eplb, "commit_layer", _spy_commit_layer)
    monkeypatch.setattr(
        eplb,
        "migrate_experts_chunk",
        lambda *, layer_ids, communicator=None, **kw: {lid: [] for lid in layer_ids},
    )

    # Target async rebalance
    gen = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen)
    mgr._async_worker.drain(None, mgr._commit_async_layer)
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]
    assert seen_check_flags == [False, False]
    assert target_comm.used_slots == [0, 1]

    # Draft async rebalance uses draft's own communicator
    events.clear()
    gen_d = mgr._migrate(draft.meta, [0], rearrange_ms=0.1, placement=draft)
    next(gen_d)
    mgr._async_worker.drain(None, mgr._commit_async_layer)
    assert events == [("before", [0]), ("after", [0], False)]
    assert draft_comm.used_slots == [0]

    # --- Case 2: discard via reset_placement / restore_placement / trigger_offline ---
    events.clear()
    monkeypatch.setattr(mgr, "fill_redundant", lambda *a, **kw: None)
    gen2 = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen2)
    mgr.reset_placement()
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]

    events.clear()
    gen3 = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen3)
    mgr.restore_placement()
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]

    events.clear()
    monkeypatch.setattr(mgr, "_execute_rebalance", lambda placement=None: iter(()))
    gen4 = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen4)
    mgr.trigger_offline_rebalance(reason="test")
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]

    # --- Case 3: close(timeout=...) when worker is wedged ---
    events.clear()
    release_transfer = threading.Event()
    entered_transfer = threading.Event()

    def _blocking_migrate(*, layer_ids, **kw):
        entered_transfer.set()
        release_transfer.wait(timeout=5.0)
        return {lid: [] for lid in layer_ids}

    monkeypatch.setattr(eplb, "migrate_experts_chunk", _blocking_migrate)
    gen5 = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen5)
    assert entered_transfer.wait(timeout=2.0)

    with pytest.raises(TimeoutError, match="still alive"):
        mgr.close(timeout=0.05)
    # Must NOT have closed communicators or emitted premature after() while alive.
    assert target_comm.closed is False
    assert draft_comm.closed is False
    assert events == [("before", [0, 1])]
    assert mgr.target.communicator is target_comm

    # Unblock -> second close() cleanly finishes worker, emits after(), closes comms.
    release_transfer.set()
    mgr.close(timeout=5.0)
    assert target_comm.closed is True
    assert draft_comm.closed is True
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]
    assert mgr._async_worker is None
    assert mgr.target.communicator is None
    assert mgr.target.temp_slots == []


def test_eplb_runtime_init_gloo_groups_monitor_and_singleton(monkeypatch):
    """Covers:
    1. ``use_async=True`` creates 2 Gloo groups (standard main + 30s worker) and
       passes all kwargs cleanly to ``create_eplb_communicator``; ``use_async=False``
       creates only 1 Gloo group.
    2. Init failure after communicator creation calls ``close()`` (no leak).
    3. ``ExpertLoadMonitor.all_reduce_counts`` on Gloo CPU group,
       ``should_record_current_pass()`` + ``on_forward_start()`` +
       ``TokenGraph`` ``tr_graph == "record"`` / ``TR_HYBRID`` warmup protection.
    4. Non-RCCL Gloo ``has_prefill`` reduction in ``on_forward_pass_end``.
    5. ``close_eplb_manager()``, ``get_eplb_manager()`` cache-key replacement,
       and ``_get_configured_eplb_manager()`` forwarding ``communicator``/``use_async``.
    """
    with atom_without_aiter():
        from atom.model_ops import eplb

    new_group_calls: list[dict[str, Any]] = []
    create_comm_kwargs: list[dict[str, Any]] = []
    fake_main_pg = object()
    fake_worker_pg = object()

    def _fake_new_group(ranks=None, backend=None, timeout=None, **kwargs):
        new_group_calls.append({"ranks": ranks, "backend": backend, "timeout": timeout})
        return fake_worker_pg if timeout is not None else fake_main_pg

    monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group)
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda _pg: [0, 1]
    )

    fake_ep = SimpleNamespace(
        device_group=object(), world_size=2, rank_in_group=0, all_reduce=lambda x: x
    )
    import sys
    import types

    ps_mod = types.ModuleType("aiter.dist.parallel_state")
    ps_mod.get_ep_group = lambda: fake_ep
    ps_mod.get_dp_group = lambda: SimpleNamespace(
        device_group=object(), world_size=2, rank_in_group=0
    )
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", ps_mod)

    class _FakeLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_id = 0
            self.use_ep = True
            self.ep_size = 2
            self.ep_rank = 0
            self.global_num_experts = 4
            self.num_local_experts = 2
            self.num_redundant_experts = 0
            self.quant_method = SimpleNamespace(places_experts=True)
            self.expert_layout = SimpleNamespace(
                num_logical=4, num_physical=4, shared_is_routed=False
            )
            self.w13_weight = torch.zeros((2, 4), dtype=torch.float32)
            self.w2_weight = torch.zeros((2, 4), dtype=torch.float32)

        def bind_eplb_expert_map(self, _m) -> None:
            pass

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = _FakeLayer()

    cfg_stub = SimpleNamespace(
        eplb_enable=True,
        enforce_eager=False,
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        eplb_config=SimpleNamespace(
            load_window_size=1,
            rebalance_interval=1,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            placement_policy="naive",
            include_draft_layers=False,
            rebalance_layers_per_chunk=64,
            p2p_batch_chunk_size=32,
            communicator="symm_mem",
            use_async=True,
        ),
    )
    monkeypatch.setattr(eplb, "get_current_atom_config", lambda: cfg_stub)

    created_comms: list[_RingComm] = []

    def _spy_create_comm(**kw):
        create_comm_kwargs.append(kw)
        c = _RingComm(num_buffers=kw["num_buffers"], cpu_group=kw["runtime_cpu_group"])
        created_comms.append(c)
        return c

    monkeypatch.setattr(eplb, "create_eplb_communicator", _spy_create_comm)

    # 1a. use_async=True: 2 Gloo groups (startup on main, runtime on 30s worker)
    mon = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=mon,
        rebalance_interval=1,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        communicator="symm_mem",
        use_async=True,
    )
    try:
        mgr._maybe_initialize_runtime(SimpleNamespace(model=_FakeModel()))
        assert len(new_group_calls) == 2
        assert new_group_calls[0]["backend"] == "gloo"
        assert new_group_calls[0]["timeout"] is None
        assert new_group_calls[1]["backend"] == "gloo"
        assert new_group_calls[1]["timeout"] == timedelta(seconds=30)
        assert len(create_comm_kwargs) == 1
        kw = create_comm_kwargs[0]
        assert kw["backend"] == "symm_mem"
        assert kw["cpu_group"] is fake_main_pg
        assert kw["runtime_cpu_group"] is fake_worker_pg
        assert kw["rank"] == 0
        assert kw["world_size"] == 2
        assert kw["num_buffers"] == 2
        assert mgr.monitor._load_cpu_group is fake_main_pg
    finally:
        mgr.close(timeout=5.0)

    # 1b. use_async=False: only 1 Gloo group created
    new_group_calls.clear()
    create_comm_kwargs.clear()
    mon_sync = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    mgr_sync = eplb.EPLBManager(
        enabled=True,
        monitor=mon_sync,
        rebalance_interval=1,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        communicator="mori_cco",
        use_async=False,
    )
    try:
        mgr_sync._maybe_initialize_runtime(SimpleNamespace(model=_FakeModel()))
        assert len(new_group_calls) == 1
        assert create_comm_kwargs[0]["num_buffers"] == 1
        assert mgr_sync._eplb_worker_cpu_group is mgr_sync._eplb_main_cpu_group
    finally:
        mgr_sync.close(timeout=5.0)

    # 2. Init failure after communicator creation calls close() (no leak)
    mon_fail = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    mgr_fail = eplb.EPLBManager(
        enabled=True,
        monitor=mon_fail,
        rebalance_interval=1,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        communicator="mori_cco",
        use_async=False,
    )
    monkeypatch.setattr(
        mgr_fail,
        "fill_redundant",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        mgr_fail._maybe_initialize_runtime(SimpleNamespace(model=_FakeModel()))
    assert created_comms[-1].closed is True

    # 3. Gloo all_reduce_counts + should_record_current_pass + TokenGraph + on_forward_start
    reduced_on: list[Any] = []
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda t, op=None, group=None: reduced_on.append((t.device.type, op, group)),
    )
    mon.all_reduce_counts(torch.ones((1, 4), dtype=torch.int64))
    assert reduced_on == [("cpu", torch.distributed.ReduceOp.SUM, fake_main_pg)]

    fake_fwd = SimpleNamespace(
        context=SimpleNamespace(is_prefill=False, is_dummy_run=False),
        tr_graph=None,
        in_hipgraph=False,
    )
    monkeypatch.setattr(eplb, "get_forward_context", lambda: fake_fwd)
    assert mon.should_record_current_pass() is False
    assert eplb._route_tables(mgr.target, 0, torch.device("cpu")).load is None
    # FULL cudagraph capture keeps RECORD=False on both warmup and capture
    # (note: native build_for_cudagraph_capture sets is_dummy_run=False)
    fake_fwd.in_hipgraph = True
    assert mon.should_record_current_pass() is False
    assert eplb._route_tables(mgr.target, 0, torch.device("cpu")).load is None
    # TR_HYBRID warmup (in_hipgraph=True, is_dummy_run=False, tr_graph=None)
    # and tr_graph=="record" capture BOTH keep RECORD=True
    mon.tr_hybrid_capture = True
    assert mon.should_record_current_pass() is True
    assert eplb._route_tables(mgr.target, 0, torch.device("cpu")).load is not None
    fake_fwd.tr_graph = "record"
    assert mon.should_record_current_pass() is True
    assert eplb._route_tables(mgr.target, 0, torch.device("cpu")).load is not None
    # Eager decode under TR_HYBRID still skips RECORD
    fake_fwd.tr_graph = None
    fake_fwd.in_hipgraph = False
    assert mon.should_record_current_pass() is False
    assert eplb._route_tables(mgr.target, 0, torch.device("cpu")).load is None
    mon.tr_hybrid_capture = False
    # count_all_steps (ATOM_EPLB_DECODE_STATS) forces RECORD=True on decode
    mon.count_all_steps = True
    assert mon.should_record_current_pass() is True
    mon.count_all_steps = False
    # Explicit tr_graph=="record" keeps RECORD=True even if tr_hybrid_capture is False
    fake_fwd.tr_graph = "record"
    assert mon.should_record_current_pass() is True
    fake_fwd.tr_graph = None
    fake_fwd.context.is_prefill = True
    assert mon.should_record_current_pass() is True
    assert eplb._route_tables(mgr.target, 0, torch.device("cpu")).load is not None
    fake_fwd.context.is_prefill = False
    mon._pass_observer = lambda *_a: None
    assert mon.should_record_current_pass() is True
    mon._pass_observer = None

    mon._cur_pass_count.fill_(7)
    mon.on_forward_start()
    assert int(mon._cur_pass_count.sum().item()) == 0

    # 3b. _maybe_initialize_runtime with include_draft_layers=True + non-RCCL + Gloo barrier
    # Also verify owned_expert_buffers adoption and draft always_record_passes=True
    # (DSpark & Eagle MTP i>=1 run with is_prefill=False even during prefill steps).
    new_group_calls.clear()
    create_comm_kwargs.clear()
    cfg_stub.eplb_config.include_draft_layers = True
    draft_layer = _FakeLayer()
    draft_layer.layer_id = 1

    class _FakeDraftModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = draft_layer

    owned_slots = [
        [
            torch.zeros((2, 4), dtype=torch.float32),
            torch.zeros((2, 4), dtype=torch.float32),
        ],
        [
            torch.zeros((2, 4), dtype=torch.float32),
            torch.zeros((2, 4), dtype=torch.float32),
        ],
    ]

    class _OwnedRingComm(_RingComm):
        @property
        def owned_expert_buffers(self):
            return owned_slots

    def _spy_create_owned_comm(**kw):
        create_comm_kwargs.append(kw)
        c = _OwnedRingComm(
            num_buffers=kw["num_buffers"], cpu_group=kw["runtime_cpu_group"]
        )
        created_comms.append(c)
        return c

    monkeypatch.setattr(eplb, "create_eplb_communicator", _spy_create_owned_comm)

    mon_draft = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    mon_draft.tr_hybrid_capture = True
    mgr_draft = eplb.EPLBManager(
        enabled=True,
        monitor=mon_draft,
        rebalance_interval=1,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        communicator="symm_mem",
        use_async=True,
    )
    reduced_on.clear()
    try:
        mgr_draft._maybe_initialize_runtime(
            SimpleNamespace(
                model=_FakeModel(), drafter=SimpleNamespace(model=_FakeDraftModel())
            )
        )
        assert len(mgr_draft.placements) == 2
        assert mgr_draft.target.temp_slots is owned_slots
        assert mgr_draft.target.temp is owned_slots[0]
        draft_p = mgr_draft.placements[1]
        assert draft_p.monitor.tr_hybrid_capture is True
        assert draft_p.monitor.always_record_passes is True
        assert draft_p.monitor.should_record_current_pass() is True
        assert eplb._route_tables(draft_p, 1, torch.device("cpu")).load is not None
        assert draft_p.communicator is not None
        assert len(create_comm_kwargs) == 2
        mgr_draft._migration_barrier()
        assert any(dev == "cpu" and grp is fake_main_pg for dev, _op, grp in reduced_on)
        # _move() resets communicator active slot back to 0 even if left at 1
        mgr_draft.target.communicator.set_buffer_slot(1)
        assert mgr_draft.target.communicator.active_buffer_slot == 1
        mgr_draft._move(
            [0],
            mgr_draft.target.meta,
            mgr_draft.target.meta,
            placement=mgr_draft.target,
        )
        assert mgr_draft.target.communicator.active_buffer_slot == 0
    finally:
        cfg_stub.eplb_config.include_draft_layers = False
        mgr_draft.close(timeout=5.0)

    # 4. Non-RCCL Gloo has_prefill in on_forward_pass_end
    reduced_on.clear()
    mgr_gloo = eplb.EPLBManager(
        enabled=True,
        monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=1),
        rebalance_interval=10,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        communicator="mori_cco",
        use_async=False,
    )
    mgr_gloo._dp_is_migration_group = False
    mgr_gloo._eplb_main_cpu_group = fake_main_pg
    mgr_gloo.on_forward_pass_end(local_has_prefill=False)
    assert any(
        dev == "cpu" and op == torch.distributed.ReduceOp.MAX and grp is fake_main_pg
        for dev, op, grp in reduced_on
    )

    # 5. Singleton get_eplb_manager cache-key, _get_configured_eplb_manager, close_eplb_manager
    from atom.config import CUDAGraphMode

    cfg_stub.enforce_eager = False
    cfg_stub.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.TR_HYBRID
    )
    eplb.close_eplb_manager()
    m1 = eplb._get_configured_eplb_manager()
    assert m1 is not None
    assert m1.communicator_name == "symm_mem"
    assert m1.use_async is True
    assert m1.monitor.tr_hybrid_capture is True
    cfg_stub.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    assert eplb._get_configured_eplb_manager().monitor.tr_hybrid_capture is False
    cfg_stub.compilation_config.cudagraph_mode = CUDAGraphMode.TR_HYBRID
    cfg_stub.enforce_eager = True
    assert eplb._get_configured_eplb_manager().monitor.tr_hybrid_capture is False
    closed_ids: list[int] = []
    monkeypatch.setattr(m1, "close", lambda: closed_ids.append(1))
    m2 = eplb.get_eplb_manager(
        enabled=True,
        monitor=m1.monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy="naive",
        communicator="symm_mem",
        use_async=False,
    )
    assert m2 is not m1
    assert closed_ids == [1]
    monkeypatch.setattr(m2, "close", lambda: closed_ids.append(2))
    eplb.close_eplb_manager()
    assert closed_ids == [1, 2]
    assert eplb._MANAGER is None


def test_execute_single_rank_failure_lockstep_and_uniform_layout(monkeypatch):
    """Single-rank transfer failure in MoRIIO or MoRI CCO ``execute()`` fails
    every peer rank in lockstep instead of stranding peers in the post-barrier,
    and ``_validate_uniform_layers`` rejects non-uniform layer shapes/dtypes."""
    t_a = torch.zeros((2, 4), dtype=torch.float32)
    t_b = torch.zeros((2, 4), dtype=torch.float16)
    t_c = torch.zeros((2, 8), dtype=torch.float32)
    eplb_comm._validate_uniform_layers([t_a], {0: [t_a], 1: [t_a.clone()]})
    with pytest.raises(ValueError, match="uniform per-layer tensor layouts"):
        eplb_comm._validate_uniform_layers([t_a], {0: [t_a], 1: [t_a, t_a]})
    with pytest.raises(ValueError, match="uniform per-layer tensor layouts"):
        eplb_comm._validate_uniform_layers([t_a], {0: [t_a], 1: [t_b]})
    with pytest.raises(ValueError, match="uniform per-layer tensor layouts"):
        eplb_comm._validate_uniform_layers([t_a], {0: [t_a], 1: [t_c]})

    # MoRIIO: rank 0's batch_write fails while rank 1 has sends == []
    world = _FakeMoriIoWorld()
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    monkeypatch.setattr(eplb_comm, "get_ip", lambda: "127.0.0.1")

    errors: dict[int, BaseException | None] = {}

    def _moriio_worker(r: int) -> None:
        rank_tls.rank = r
        w = {0: [torch.full((2, 4), float(r), dtype=torch.float32)]}
        comm = eplb_comm.MoriIoRdmaEplbCommunicator(
            expert_weights_of_layer=w,
            cpu_group=group,
            rank=r,
            world_size=2,
            num_buffers=1,
            mori_io_module=world,
        )
        try:
            comm.set_transfer_context(recv_rows_by_rank=[{}, {0: 0}])
            if r == 0:
                sess = comm._sessions[(1, 0, 0)]
                sess.batch_write = lambda *_a: _FakeStatus(ok=False, msg="nic-err")
                comm.add_send(
                    [w[0][0][0]],
                    dst_rank=1,
                    logical_expert_id=0,
                    src_slot=0,
                )
            try:
                comm.execute()
                errors[r] = None
            except RuntimeError as exc:
                errors[r] = exc
        finally:
            comm.close()

    _run_ranks(2, _moriio_worker, timeout=5.0, timeout_msg="MoRIIO post-barrier hung!")
    assert isinstance(errors[0], RuntimeError) and "nic-err" in str(errors[0])
    assert isinstance(errors[1], RuntimeError) and "peer rank" in str(errors[1])

    # MoRI CCO: rank 0 raises inside P2P copy while rank 1 has sends == []
    cco_world = _FakeCcoWorld(2)
    cco_group = _FakeCpuGroup(2)
    _install_fake_dist(monkeypatch, cco_group, rank_tls)
    cco_errors: dict[int, BaseException | None] = {}

    def _cco_worker(r: int) -> None:
        rank_tls.rank = r
        w = {0: [torch.full((2, 4), float(r), dtype=torch.float32)]}
        comm = eplb_comm.MoriCcoSymmMemEplbCommunicator(
            template_layer=w[0],
            expert_weights_of_layer=w,
            cpu_group=cco_group,
            rank=r,
            world_size=2,
            num_buffers=1,
            cco_comm=cco_world.make_comm(r),
        )
        try:
            comm.set_transfer_context(recv_rows_by_rank=[{}, {0: 0}])
            if r == 0:
                comm._peer_buffers_by_slot[0][1] = [
                    torch.zeros((2, 1), dtype=torch.float32)
                ]
                comm.add_send(
                    [w[0][0][0]],
                    dst_rank=1,
                    logical_expert_id=0,
                    src_slot=0,
                )
            try:
                comm.execute()
                cco_errors[r] = None
            except RuntimeError as exc:
                cco_errors[r] = exc
        finally:
            comm.close()

    _run_ranks(2, _cco_worker, timeout=5.0, timeout_msg="MoRI CCO post-barrier hung!")
    assert cco_errors[0] is not None
    assert isinstance(cco_errors[1], RuntimeError) and "peer rank" in str(cco_errors[1])


def test_on_forward_pass_end_async_polling_and_error_cleanup(monkeypatch):
    """``EPLBManager.on_forward_pass_end()`` polls ``_async_worker``, returns
    early while in progress, commits layers across steps, and calls
    ``_emit_async_after()`` on worker error."""
    with atom_without_aiter():
        from atom.model_ops import eplb

    mon = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=mon,
        rebalance_interval=1,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        communicator="mori_cco",
        use_async=True,
    )
    mgr._eplb_main_cpu_group = object()

    after_events: list[tuple[dict, dict, bool]] = []
    mgr.add_move_listener(
        lambda _b: None, lambda b, a, c: after_events.append((b, a, c))
    )

    commits: list[int] = []
    monkeypatch.setattr(mgr, "_commit_async_layer", lambda item: commits.append(item))

    class _StubWorker:
        def __init__(self) -> None:
            self.in_progress = True
            self.error: BaseException | None = None
            self.step = 0

        def try_consume_ready(self, cpu_group, commit_fn) -> bool:
            assert cpu_group is mgr._eplb_main_cpu_group
            if self.error is not None:
                err = self.error
                self.error = None
                self.in_progress = False
                raise err
            self.step += 1
            commit_fn(self.step)
            if self.step >= 2:
                self.in_progress = False
            return True

    worker = _StubWorker()
    mgr._async_worker = worker
    gmax_calls: list[int] = []
    monkeypatch.setattr(eplb, "group_max", lambda v, _g: (gmax_calls.append(v) or v))

    # Step 1: still in_progress -> returns early without running has_prefill reduction
    mgr.on_forward_pass_end(local_has_prefill=True)
    assert commits == [1]
    assert gmax_calls == []

    # Step 2: finishes commit (in_progress becomes False) -> proceeds to has_prefill
    mgr.on_forward_pass_end(local_has_prefill=False)
    assert commits == [1, 2]
    assert gmax_calls == [0]

    # Step 3: worker raises -> cleans stats and emits async after-listener
    mgr.target.meta = SimpleNamespace(
        physical_to_logical_map=torch.tensor([[0, 1]], dtype=torch.int32)
    )
    mgr.target.layers = {0: "layer0"}
    mgr._async_active_placement = mgr.target
    mgr._async_announced_layers = [0]
    mgr._async_rebalance_stats = {"t0": 0.0}
    worker.in_progress = False
    worker.error = RuntimeError("worker-boom")
    with pytest.raises(RuntimeError, match="worker-boom"):
        mgr.on_forward_pass_end(local_has_prefill=False)
    assert mgr._async_rebalance_stats is None
    assert mgr._async_active_placement is None
    assert after_events == [({0: "layer0"}, {0: [0, 1]}, False)]


def test_model_runner_exit_closes_eplb_before_destroy_dist_env(monkeypatch):
    """``ModelRunner.exit()`` invokes ``close_eplb_manager()`` before
    ``destroy_dist_env()``, including when an earlier transport close raises."""
    with atom_without_aiter():
        from atom.model_engine import model_runner as mr_mod

    order: list[str] = []
    monkeypatch.setattr(mr_mod, "get_kvconnector", lambda: None)
    monkeypatch.setattr(
        mr_mod, "close_eplb_manager", lambda: order.append("close_eplb")
    )
    monkeypatch.setattr(
        mr_mod, "destroy_dist_env", lambda: order.append("destroy_dist")
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty_cache"))
    monkeypatch.setattr(mr_mod.envs, "ATOM_MORI_V2", False)

    # Normal teardown order
    runner = object.__new__(mr_mod.ModelRunner)
    runner.still_running = True
    runner.vision_embeddings = {}
    runner.structured_compile_executor = None
    assert runner.exit() is True
    assert order == ["close_eplb", "destroy_dist", "empty_cache"]

    # Error in sp_mega_moe.close() still runs close_eplb_manager() before destroy_dist_env()
    order.clear()
    runner2 = object.__new__(mr_mod.ModelRunner)
    runner2.still_running = True
    runner2.vision_embeddings = {}
    runner2.structured_compile_executor = None
    runner2.sp_mega_moe = SimpleNamespace(
        close=lambda: (_ for _ in ()).throw(RuntimeError("sp-close-fail"))
    )
    with pytest.raises(RuntimeError, match="sp-close-fail"):
        runner2.exit()
    assert order == ["close_eplb", "destroy_dist", "empty_cache"]


def test_mori_io_rdma_chunked_mr_and_shared_engine(monkeypatch):
    """Verify two production RDMA requirements:
    1. Slabs larger than ``max_mr_bytes`` are automatically chunked into
       ``<= max_mr_bytes`` memory regions and transfers straddling MR
       boundaries copy bit-for-bit across all ranks.
    2. Target + draft ``MoriIoRdmaEplbCommunicator`` instances on the same rank
       share one refcounted ``IOEngine`` (1 polling thread per rank, not 2)
       and clean up the shared entry when both close.
    """
    world_size = 4
    num_local = 2
    row_width = 8  # 32 bytes/row; max_mr_bytes=24 forces multi-MR + boundary straddling
    world = _FakeMoriIoWorld(has_fabric=False)
    engine_creates: list[str] = []
    reg_sizes: list[int] = []
    orig_io_engine = world.IOEngine

    def _spy_io_engine(key: str, cfg: Any):
        engine_creates.append(key)
        eng = orig_io_engine(key, cfg)
        orig_reg = eng.register_memory

        def _spy_reg(ptr: int, size: int, dev_id: int, loc: Any):
            reg_sizes.append(size)
            return orig_reg(ptr, size, dev_id, loc)

        eng.register_memory = _spy_reg
        return eng

    monkeypatch.setattr(world, "IOEngine", _spy_io_engine)

    with atom_without_aiter():
        from atom.model_ops import eplb

    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    monkeypatch.setattr(eplb_comm, "get_ip", lambda: "127.0.0.1")

    old_p2l = torch.arange(world_size * num_local, dtype=torch.int32)
    new_p2l = torch.roll(old_p2l, shifts=3, dims=0)

    def _make_weights(rank: int, base: float) -> list[torch.Tensor]:
        w0 = torch.stack(
            [
                torch.arange(row_width, dtype=torch.float32)
                + base
                + (rank * 10 + s) * 100
                for s in range(num_local)
            ]
        )
        w1 = (w0 * 2.0).to(torch.float16)
        return [w0, w1]

    expected_by_le = {}
    for r in range(world_size):
        ws = _make_weights(r, 1.0)
        for s in range(num_local):
            le = int(old_p2l[r * num_local + s].item())
            expected_by_le[le] = [ws[0][s].clone(), ws[1][s].clone()]

    same_engine_flags: dict[int, bool] = {}

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w_target = _make_weights(rank, 1.0)
        w_draft = _make_weights(rank, 5000.0)
        c_target = eplb_comm.MoriIoRdmaEplbCommunicator(
            expert_weights_of_layer={0: w_target},
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            num_buffers=2,
            mori_io_module=world,
            max_mr_bytes=48,
        )
        c_draft = eplb_comm.MoriIoRdmaEplbCommunicator(
            expert_weights_of_layer={0: w_draft},
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            num_buffers=1,
            mori_io_module=world,
            max_mr_bytes=48,
        )
        try:
            same_engine_flags[rank] = c_target._engine is c_draft._engine
            assert not c_target._unified_mr
            assert len(c_target._send_descs) > 1
            assert len(c_target._recv_descs) > 2
            # Exercise slot 1 on chunked multi-MR communicator through real eplb path
            c_target.set_buffer_slot(1)
            plan = eplb._migrate_single_layer(
                routed_experts_weights=w_target,
                temp_buffers=c_target.owned_expert_buffers[1],
                old_p2l_layer=old_p2l,
                new_p2l_layer=new_p2l,
                num_local_physical_experts=num_local,
                num_gpu_per_node=world_size,
                rank=rank,
                world_size=world_size,
                ep_group=None,
                num_logical_experts=world_size * num_local,
                communicator=c_target,
            )
            eplb.move_from_buffer(plan, c_target.owned_expert_buffers[1], w_target)
            for s in range(num_local):
                le = int(new_p2l[rank * num_local + s].item())
                assert torch.equal(w_target[0][s], expected_by_le[le][0])
                assert torch.equal(w_target[1][s], expected_by_le[le][1])
        finally:
            c_draft.close()
            c_target.close()

    _run_ranks(world_size, _worker, timeout=10.0)
    # Exactly 1 IOEngine created per rank (shared across target + draft)
    assert len(engine_creates) == world_size
    assert all(same_engine_flags.values())
    # Every single registered MR respected max_mr_bytes=48
    assert reg_sizes and all(sz <= 48 for sz in reg_sizes)
    # Shared engine pool cleaned up once all communicators closed
    assert not eplb_comm._SHARED_RDMA_ENGINES
