# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for the EPLB migration communicators (RCCL, MoRI) and the
background `AsyncEplbWorker`, and for the `EPLBManager` paths they drive."""

from __future__ import annotations

import ctypes
import logging
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from atom.model_ops import eplb_comm
from tests.aiter_stub import atom_without_aiter

# ---------------------------------------------------------------------------
# In-process multi-rank fake distributed & fake MoRIIO / MoRI CCO harnesses
# ---------------------------------------------------------------------------


class _FakeCpuGroup:
    """Thread-safe in-process simulation of a Gloo CPU process group."""

    def __init__(self, world_size: int, *, timeout: float | None = 10.0) -> None:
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


def _install_fake_dist(monkeypatch, rank_tls: threading.local) -> None:
    """Route ``all_gather_object`` / ``all_reduce`` to the `_FakeCpuGroup`
    the product passes as ``group``."""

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


def _groups(main: Any, runtime: Any = None) -> eplb_comm.EplbGroups:
    return eplb_comm.EplbGroups(main=main, runtime=main if runtime is None else runtime)


def _mori_comm(
    backend: str,
    group: Any,
    rank: int,
    world_size: int,
    weights: dict[int, list[torch.Tensor]],
    *,
    num_buffers: int = 1,
    runtime_group: Any = None,
    **dependency: Any,
) -> eplb_comm.EplbCommunicator:
    return eplb_comm.create_eplb_communicator(
        backend=backend,
        groups=_groups(group, runtime_group),
        rank=rank,
        world_size=world_size,
        expert_weights_of_layer=weights,
        num_buffers=num_buffers,
        p2p_batch_chunk_size=32,
        **dependency,
    )


@pytest.fixture(autouse=True)
def _fresh_shared_rdma_engines(monkeypatch):
    """A test's RDMA engines are never another test's (the table is global),
    and every communicator a test built has released its engine."""
    engines: dict = {}
    monkeypatch.setattr(eplb_comm, "_SHARED_RDMA_ENGINES", engines)
    yield
    assert not engines, "an RDMA engine is still referenced"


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

    def pack(self) -> bytes:
        return pickle.dumps((self.key, self.ptr, self.size, self.has_fabric))

    @classmethod
    def unpack(cls, raw: bytes) -> _FakeDesc:
        return cls(*pickle.loads(raw))


@dataclass
class _FakeEngineDesc:
    key: str

    def pack(self) -> bytes:
        return self.key.encode()

    @classmethod
    def unpack(cls, raw: bytes) -> _FakeEngineDesc:
        return cls(raw.decode())


class _FakeMoriIoWorld:
    """In-process fake ``mori.io`` module implementing the public API EPLB
    uses. Like mori, a FABRIC engine refuses (``create_session`` returns
    None) a session whose memory lacks a fabric handle on either side;
    ``refuse_session`` overrides that rule."""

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
            self.fields = (
                qp_per_transfer,
                post_batch_size,
                num_worker_threads,
                poll_mode,
                enable_notification,
            )

    EngineDesc = _FakeEngineDesc
    MemoryDesc = _FakeDesc

    def __init__(self, *, has_fabric: bool = True, fail_transfer: bool = False) -> None:
        self._lock = threading.Lock()
        self._buffers: dict[int, torch.Tensor] = {}
        self._has_fabric = has_fabric
        self._fail_transfer = fail_transfer
        self.write_calls: int = 0
        self.freed_ptrs: list[int] = []
        self.engines: list[Any] = []
        self.registered: list[_FakeDesc] = []
        self.deregistered: list[_FakeDesc] = []
        self.backend_configs: list[tuple[Any, Any]] = []
        # Refuse the registration after this many (None: never).
        self.fail_register_after: int | None = None
        self.refuse_session = lambda local, remote, backend: (
            backend == self.BackendType.FABRIC
            and not (local.has_fabric and remote.has_fabric)
        )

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
                with world._lock:
                    world.backend_configs.append((btype, bcfg))

            def get_engine_desc(self) -> _FakeEngineDesc:
                return _FakeEngineDesc(self._key)

            def register_remote_engine(self, desc: _FakeEngineDesc) -> None:
                if desc.key in self._remote_keys:
                    raise RuntimeError(f"engine {desc.key} already registered")
                self._remote_keys.add(desc.key)

            def register_memory(
                self, ptr: int, size: int, dev_id: int, loc: Any
            ) -> _FakeDesc:
                if world.fail_register_after == len(world.registered):
                    raise RuntimeError("register_memory refused")
                desc = _FakeDesc(
                    key=self._key,
                    ptr=ptr,
                    size=size,
                    has_fabric=(
                        world._has_fabric and self._backend == world.BackendType.FABRIC
                    ),
                )
                with world._lock:
                    world.registered.append(desc)
                return desc

            def deregister_memory(self, desc: _FakeDesc) -> None:
                with world._lock:
                    world.deregistered.append(desc)

            def create_session(self, local_desc: _FakeDesc, remote_desc: _FakeDesc):
                if world.refuse_session(local_desc, remote_desc, self._backend):
                    return None
                return _Session(local_desc, remote_desc)

            def allocate_transfer_uid(self) -> int:
                self._uid += 1
                return self._uid

        engine = _Engine()
        with self._lock:
            self.engines.append(engine)
        return engine


# Where a fake CCO allocation starts in its rank's slot.
_CCO_LOCAL_OFFSET = 4096


class _FakeCcoWorld:
    """In-process fake ``mori.cco`` world implementing the real flat LSA VA API."""

    def __init__(
        self,
        world_size: int,
        *,
        lsa_size: int | None = None,
        lsa_rank_map: list[int] | None = None,
        barrier_timeout: float = 10.0,
    ) -> None:
        self.world_size = world_size
        self.lsa_size = world_size if lsa_size is None else int(lsa_size)
        self.lsa_rank_map = (
            list(range(world_size)) if lsa_rank_map is None else list(lsa_rank_map)
        )
        self._lock = threading.Lock()
        # register_window, create_dev_comm's barrier and barrier() are MoRI
        # collectives: a rank that never arrives breaks it for the others.
        self._barrier = threading.Barrier(world_size, timeout=barrier_timeout)
        self._slab: torch.Tensor | None = None
        self._per_rank_size: int = 0
        self.dev_comm_created: int = 0
        self.dev_comm_closed: int = 0
        self.closed: list[str] = []

    def _ensure_slab(self, nbytes: int) -> tuple[int, int]:
        with self._lock:
            if self._slab is None:
                self._per_rank_size = eplb_comm._round_up(
                    nbytes + _CCO_LOCAL_OFFSET, 4096
                )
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
            lsa_size = world.lsa_size

            def alloc_mem(self, nbytes: int):
                flat_base, per_rank = world._ensure_slab(nbytes)
                return SimpleNamespace(
                    ptr=flat_base + lsa_rank * per_rank + _CCO_LOCAL_OFFSET,
                    size=nbytes,
                    close=lambda: world.closed.append("memory"),
                )

            def register_window(self, ptr: int, size: int):
                assert ptr > 0 and size > 0
                world._barrier.wait()
                return SimpleNamespace(close=lambda: world.closed.append("window"))

            def create_dev_comm(self):
                assert world._slab is not None
                with world._lock:
                    world.dev_comm_created += 1
                return _DevComm(int(world._slab.data_ptr()), world._per_rank_size)

            def barrier(self) -> None:
                world._barrier.wait()

        return _Comm()


# ---------------------------------------------------------------------------
# Shared lightweight test doubles for AsyncEplbWorker & EPLBManager tests
# ---------------------------------------------------------------------------


class _RingComm(eplb_comm.EplbCommunicator):
    def __init__(self, num_buffers: int = 2, load_cpu_group: Any = None) -> None:
        self._n = num_buffers
        self._load_cpu_group = load_cpu_group
        self._active_slot = 0
        self.used_slots: list[int] = []
        self.closed = False
        self.barriers = 0
        self.votes: list[bool] = []

    @property
    def num_recv_buffers(self) -> int:
        return self._n

    @property
    def load_cpu_group(self) -> Any:
        return self._load_cpu_group

    def set_buffer_slot(self, slot: int) -> None:
        super().set_buffer_slot(slot)
        self.used_slots.append(slot)

    def add_send(self, tensors, dst_rank, logical_expert_id, src_slot):
        pass

    def add_recv(self, tensors, src_rank, logical_expert_id, dst_slot):
        pass

    def execute(self):
        pass

    def barrier(self) -> None:
        self.barriers += 1

    def any_rank(self, flag: bool) -> bool:
        self.votes.append(flag)
        return flag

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
        i: eplb.ExpertSlots([torch.zeros((num_experts, 4), dtype=torch.float32)])
        for i in range(num_layers)
    }
    mgr.target.communicator = communicator
    mgr.target.temp_slots = [
        [torch.zeros((num_experts, 4), dtype=torch.float32)]
        for _ in range(communicator.num_recv_buffers)
    ]
    mgr.target.temp = mgr.target.temp_slots[0]
    mgr._ep_rank = 0
    mgr._nnodes = 1
    worker = eplb_comm.AsyncEplbWorker(
        device=torch.device("cpu"),
        num_buffers=communicator.num_recv_buffers,
        worker_cpu_group=None,
    )
    mgr._async = eplb._AsyncMigration(mgr, worker, None)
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
    _install_fake_dist(monkeypatch, rank_tls)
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

        comm = _mori_comm(
            backend,
            group,
            rank,
            world_size,
            {0: weights},
            mori_io_module=mori_io,
            cco_comm=cco_world.make_comm(rank),
        )
        try:
            temp = comm.owned_expert_buffers[0]
            if backend == "mori_cco":
                # The receive window is the memory alloc_mem returned (each
                # rank's sits past its slot's start).
                assert temp[0].data_ptr() == comm._local_raw.ptr
            plan = eplb._migrate_single_layer(
                routed_experts_weights=weights,
                temp_buffers=temp,
                old_p2l_layer=old_p2l,
                new_p2l_layer=new_p2l,
                num_local_physical_experts=num_local,
                num_gpu_per_node=world_size,
                rank=rank,
                world_size=world_size,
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
        # close() deregisters every registered region (a unified slab's one).
        assert sorted(id(d) for d in mori_io.deregistered) == sorted(
            id(d) for d in mori_io.registered
        )
        if backend == "mori_io_fabric":
            assert len(mori_io.freed_ptrs) == world_size
    else:
        assert cco_world.dev_comm_closed == world_size
        assert (
            sorted(cco_world.closed)
            == ["memory"] * world_size + ["window"] * world_size
        )
    assert group.barrier_count >= 2


def test_mori_io_fabric_refused_session_fails_or_falls_back(monkeypatch):
    """mori refuses a FABRIC session it cannot serve (``create_session``
    returns None): an explicit ``mori_io_fabric`` fails on every rank and
    frees its slab; under ``symm_mem`` a refusal on one rank alone is voted
    and every rank falls back to ``mori_io_rdma``."""
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
    tmpl = [torch.zeros((2, 4), dtype=torch.float32)]

    no_handle = _FakeMoriIoWorld(has_fabric=False)

    def _explicit(rank: int) -> None:
        rank_tls.rank = rank
        with pytest.raises(RuntimeError, match="refused a session"):
            _mori_comm(
                "mori_io_fabric", group, rank, 2, {0: tmpl}, mori_io_module=no_handle
            )

    _run_ranks(2, _explicit, timeout=5.0)
    assert len(no_handle.freed_ptrs) == 2

    one_rank_refused = _FakeMoriIoWorld(has_fabric=True)
    one_rank_refused.refuse_session = lambda local, remote, backend: (
        backend == "FABRIC" and rank_tls.rank == 1
    )
    split_cco = _FakeCcoWorld(2, lsa_size=1)
    chosen: list[Any] = [None, None]

    def _symm_mem(rank: int) -> None:
        rank_tls.rank = rank
        c = _mori_comm(
            "symm_mem",
            group,
            rank,
            2,
            {0: tmpl},
            cco_comm=split_cco.make_comm(rank),
            mori_io_module=one_rank_refused,
        )
        chosen[rank] = c
        c.close()

    _run_ranks(2, _symm_mem, timeout=5.0)
    assert all(isinstance(c, eplb_comm.MoriIoRdmaEplbCommunicator) for c in chosen)


def test_mori_cco_standalone_init_and_collective_failures(monkeypatch):
    """Verify standalone ``Communicator.get_unique_id`` / ``init(per_rank_vmm)``
    / ``destroy()``, and that a rank failing inside ``init`` or ``barrier()``
    (MoRI collectives) raises its own error under ``probe_consensus=True``
    instead of voting, while its peer fails in the collective it is left in."""
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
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

    def _cco(rank: int, module: Any, *, probe_consensus: bool = False):
        w = [torch.zeros((2, 4), dtype=torch.float32)]
        return eplb_comm.MoriCcoSymmMemEplbCommunicator(
            groups=_groups(group),
            rank=rank,
            world_size=2,
            template_layer=w,
            expert_weights_of_layer={0: w},
            num_buffers=1,
            mori_cco_module=module,
            probe_consensus=probe_consensus,
        )

    def _ok_worker(rank: int) -> None:
        rank_tls.rank = rank
        _cco(rank, SimpleNamespace(Communicator=_StandaloneComm)).close()

    _run_ranks(2, _ok_worker, timeout=5.0)
    assert len(seen_init) == 2
    assert all(rec["uid"] == b"fake-cco-uid-123" for rec in seen_init)
    # One 2 MiB granule holds the 256 B window; the DevComm takes one more.
    assert all(rec["per_rank_vmm"] == 4 << 20 for rec in seen_init)
    assert sorted(destroyed) == [0, 1]

    def _probe_raises(module: Any) -> list[BaseException | None]:
        raised: list[BaseException | None] = [None, None]

        def _worker(rank: int) -> None:
            rank_tls.rank = rank
            with pytest.raises(Exception) as info:
                _cco(rank, module, probe_consensus=True)
            raised[rank] = info.value

        _run_ranks(2, _worker, timeout=5.0)
        return raised

    # Rank 1 fails inside init: it raises that error at once, not a fallback
    # (a vote there would wait for rank 0, which waits in the collective for
    # rank 1); rank 0 fails in the collective rank 1 never joins.
    init_collective = threading.Barrier(2, timeout=1.0)
    init_destroyed: list[int] = []

    class _FailingInitComm:
        @staticmethod
        def get_unique_id() -> bytes:
            return b"uid"

        @staticmethod
        def init(world_size: int, rank: int, uid: bytes, per_rank_vmm: int = 0):
            if rank == 1:
                raise RuntimeError("injected CCO init failure")
            return SimpleNamespace(
                lsa_size=2,
                barrier=init_collective.wait,
                destroy=lambda: init_destroyed.append(rank),
            )

    raised = _probe_raises(SimpleNamespace(Communicator=_FailingInitComm))
    assert not isinstance(raised[1], eplb_comm._ProbeFallbackError)
    assert "injected CCO init failure" in str(raised[1])
    assert isinstance(raised[0], threading.BrokenBarrierError)
    assert init_destroyed == [0]

    # The same for a rank failing inside barrier() after init; both close.
    barrier_collective = threading.Barrier(2, timeout=1.0)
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
                barrier_collective.wait()

            return SimpleNamespace(
                lsa_size=2,
                barrier=_bar,
                destroy=lambda: barrier_destroyed.append(rank),
            )

    raised = _probe_raises(SimpleNamespace(Communicator=_FailingBarrierComm))
    assert not isinstance(raised[1], eplb_comm._ProbeFallbackError)
    assert "injected CCO barrier failure" in str(raised[1])
    assert isinstance(raised[0], threading.BrokenBarrierError)
    assert sorted(barrier_destroyed) == [0, 1]


@pytest.mark.parametrize("probe_consensus", [False, True])
def test_mori_cco_rejects_split_lsa_domain_and_bad_offset(monkeypatch, probe_consensus):
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
    cco_world = _FakeCcoWorld(2, lsa_size=1)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        expected = eplb_comm._ProbeFallbackError if probe_consensus else RuntimeError
        w = [torch.zeros((2, 4), dtype=torch.float32)]
        with pytest.raises(expected, match="lsa_size=1 < world_size=2"):
            eplb_comm.MoriCcoSymmMemEplbCommunicator(
                groups=_groups(group),
                rank=rank,
                world_size=2,
                template_layer=w,
                expert_weights_of_layer={0: w},
                num_buffers=1,
                cco_comm=cco_world.make_comm(rank),
                probe_consensus=probe_consensus,
            )

    _run_ranks(2, _worker, timeout=5.0)
    # Refused on the LSA domain before any collective: no DevComm was made.
    assert cco_world.dev_comm_created == 0

    if probe_consensus:
        # Only rank 1 sees a split domain: rank 0 falls back with it.
        mixed_world = _FakeCcoWorld(2)

        def _mixed(rank: int) -> None:
            rank_tls.rank = rank
            comm = mixed_world.make_comm(rank)
            comm.lsa_size = 1 if rank == 1 else 2
            w = [torch.zeros((2, 4), dtype=torch.float32)]
            with pytest.raises(eplb_comm._ProbeFallbackError):
                eplb_comm.MoriCcoSymmMemEplbCommunicator(
                    groups=_groups(group),
                    rank=rank,
                    world_size=2,
                    template_layer=w,
                    expert_weights_of_layer={0: w},
                    num_buffers=1,
                    cco_comm=comm,
                    probe_consensus=True,
                )

        _run_ranks(2, _mixed, timeout=5.0)
        assert mixed_world.dev_comm_created == 0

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
# 2. Config, factory wiring, symm_mem auto-selection / fallback consensus
# ---------------------------------------------------------------------------


def test_eplb_config_communicator_and_async_validation():
    from atom.config import EPLB_COMMUNICATORS, EPLBConfig

    # The names EPLBConfig admits are the ones the factory builds.
    assert set(EPLB_COMMUNICATORS) == {
        "rccl",
        "symm_mem",
        *eplb_comm._MORI_COMMUNICATORS,
    }

    default = EPLBConfig()
    assert default.communicator == "rccl"
    assert default.use_async is False

    for backend in EPLB_COMMUNICATORS:
        cfg = EPLBConfig.from_dict(
            {"communicator": backend, "use_async": backend != "rccl"}
        )
        assert cfg.communicator == backend
        assert cfg.use_async is (backend != "rccl")
    cfg = EPLBConfig.from_dict({"communicator": " Mori_CCO "})
    assert cfg.communicator == "mori_cco"

    with pytest.raises(AssertionError, match="use_async=True cannot run"):
        EPLBConfig.from_dict({"communicator": "rccl", "use_async": True})

    with pytest.raises(AssertionError, match="eplb.communicator must be one of"):
        EPLBConfig.from_dict({"communicator": "bogus_backend"})

    with pytest.raises(TypeError, match="eplb.use_async must be true or false"):
        EPLBConfig.from_dict({"communicator": "symm_mem", "use_async": "false"})


@pytest.mark.parametrize(
    "backend, cls",
    [
        ("mori_cco", eplb_comm.MoriCcoSymmMemEplbCommunicator),
        ("mori_io_fabric", eplb_comm.MoriIoFabricEplbCommunicator),
        ("mori_io_rdma", eplb_comm.MoriIoRdmaEplbCommunicator),
        ("symm_mem", eplb_comm.MoriCcoSymmMemEplbCommunicator),
    ],
)
def test_create_eplb_communicator_wiring(monkeypatch, backend, cls):
    """Each name builds its class over the groups it is given: async-sized
    receive slots, the load reduction, ``barrier()`` and the ``any_rank()``
    vote on the main group and ``execute()``'s fences on the runtime group
    only."""
    main = _FakeCpuGroup(2)
    runtime = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
    mori_io = _FakeMoriIoWorld(has_fabric=True)
    cco_world = _FakeCcoWorld(2)
    seen: dict[int, dict[str, Any]] = {}

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w = [torch.zeros((2, 4), dtype=torch.float32)]
        comm = _mori_comm(
            backend,
            main,
            rank,
            2,
            {0: w, 1: [torch.zeros((2, 4), dtype=torch.float32)]},
            num_buffers=2,
            runtime_group=runtime,
            mori_io_module=mori_io,
            cco_comm=cco_world.make_comm(rank),
        )
        try:
            seen[rank] = {
                "type": type(comm),
                "num_recv_buffers": comm.num_recv_buffers,
                "owned": len(comm.owned_expert_buffers),
                "load_cpu_group": comm.load_cpu_group,
            }
            main_before, runtime_before = main.barrier_count, runtime.barrier_count
            comm.set_transfer_context(num_logical_experts=4, recv_rows_by_rank=[{}, {}])
            comm.execute()
            seen[rank]["main_votes"] = main.barrier_count - main_before
            seen[rank]["runtime_votes"] = runtime.barrier_count - runtime_before
            comm.barrier()
            seen[rank]["any_rank"] = comm.any_rank(rank == 0)
            seen[rank]["main_calls"] = main.barrier_count - main_before
            seen[rank]["runtime_calls"] = runtime.barrier_count - runtime_before
        finally:
            comm.close()

    _run_ranks(2, _worker, timeout=5.0)
    for rec in seen.values():
        assert rec["type"] is cls
        assert rec["num_recv_buffers"] == 2 and rec["owned"] == 2
        assert rec["load_cpu_group"] is main
        assert rec["runtime_votes"] >= 2 and rec["main_votes"] == 0
        assert rec["any_rank"] is True
        assert rec["main_calls"] == 2
        assert rec["runtime_calls"] == rec["runtime_votes"]
    if cls is eplb_comm.MoriIoRdmaEplbCommunicator:
        # POLLING, 1 worker thread, 4 QPs a transfer, no notification.
        assert mori_io.backend_configs[0][0] == "RDMA"
        assert mori_io.backend_configs[0][1].fields == (4, -1, 1, "POLLING", False)
    if cls is eplb_comm.MoriIoFabricEplbCommunicator:
        assert mori_io.backend_configs[0][0] == "FABRIC"

    # A layer whose tensors differ from the first is refused at construction.
    rank_tls.rank = 0
    with pytest.raises(ValueError, match="uniform per-layer tensor layouts"):
        _mori_comm(
            backend,
            _FakeCpuGroup(1),
            0,
            1,
            {
                0: [torch.zeros((2, 4), dtype=torch.float32)],
                1: [torch.zeros((2, 4), dtype=torch.float16)],
            },
            mori_io_module=mori_io,
            cco_comm=_FakeCcoWorld(1).make_comm(0),
        )


def test_create_eplb_groups_and_rccl_communicator(monkeypatch):
    """``rccl`` runs on one RCCL migration group (barriered at creation); MoRI
    on a Gloo main group plus, under use_async, a Gloo runtime group with the
    worker's bounded timeout. The RCCL communicator batches its P2P ops by
    logical expert in ``p2p_batch_chunk_size`` chunks on that group."""
    made: list[dict[str, Any]] = []
    barriers: list[Any] = []

    def _new_group(ranks=None, backend=None, timeout=None):
        made.append({"ranks": ranks, "backend": backend, "timeout": timeout})
        return object()

    monkeypatch.setattr(torch.distributed, "new_group", _new_group)
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda group=None: barriers.append(group)
    )

    rccl = eplb_comm.create_eplb_groups("rccl", [0, 1], use_async=False)
    assert made == [{"ranks": [0, 1], "backend": None, "timeout": None}]
    assert rccl.main is rccl.runtime and barriers == [rccl.main]

    made.clear()
    sync = eplb_comm.create_eplb_groups("mori_cco", [0, 1], use_async=False)
    assert made == [{"ranks": [0, 1], "backend": "gloo", "timeout": None}]
    assert sync.runtime is sync.main

    made.clear()
    async_groups = eplb_comm.create_eplb_groups("symm_mem", [0, 1], use_async=True)
    assert [m["backend"] for m in made] == ["gloo", "gloo"]
    assert made[0]["timeout"] is None
    assert made[1]["timeout"] == timedelta(seconds=30)
    assert async_groups.runtime is not async_groups.main

    comm = eplb_comm.create_eplb_communicator(
        backend="rccl",
        groups=rccl,
        rank=0,
        world_size=2,
        expert_weights_of_layer={0: [torch.zeros((2, 4))]},
        num_buffers=1,
        p2p_batch_chunk_size=2,
    )
    assert isinstance(comm, eplb_comm.RcclEplbCommunicator)
    assert comm.owned_expert_buffers is None and comm.load_cpu_group is None
    assert comm.num_recv_buffers == 1 and not comm.needs_recv_rows

    batches: list[list[Any]] = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "P2POp", lambda op, t, peer, group: (op, t, peer, group)
    )
    monkeypatch.setattr(
        torch.distributed,
        "batch_isend_irecv",
        lambda batch: batches.append(batch) or [],
    )
    w = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    comm.set_transfer_context(num_logical_experts=5, recv_rows_by_rank=None)
    comm.add_send([w[0]], 1, 3, 0)
    comm.add_recv([w[1]], 1, 0, 1)
    comm.add_send([w[2]], 1, 4, 2)
    comm.execute()
    isend, irecv = torch.distributed.isend, torch.distributed.irecv
    # Logical experts [0, 1], [2, 3], [4]: one batch each that has ops.
    assert [[(op, peer, g) for op, _t, peer, g in b] for b in batches] == [
        [(irecv, 1, rccl.main)],
        [(isend, 1, rccl.main)],
        [(isend, 1, rccl.main)],
    ]
    assert all(t.dtype == torch.uint8 for b in batches for _op, t, _p, _g in b)
    # Logical experts 2 and 3 share a batch: ops by logical id, each tensor in
    # order.
    batches.clear()
    w0, w1 = torch.zeros((4, 2)), torch.zeros((4, 3))
    comm.set_transfer_context(num_logical_experts=5, recv_rows_by_rank=None)
    comm.add_send([w0[0], w1[0]], 1, 2, 0)
    comm.add_recv([w0[1], w1[1]], 1, 3, 1)
    comm.execute()
    assert [(op, t.data_ptr()) for op, t, _p, _g in batches[0]] == [
        (isend, w0[0].data_ptr()),
        (isend, w1[0].data_ptr()),
        (irecv, w0[1].data_ptr()),
        (irecv, w1[1].data_ptr()),
    ]
    barriers.clear()
    comm.barrier()
    assert barriers == [rccl.main]
    # A chunk size past num_logical_experts - 1 is clamped (ROCm one-shot P2P).
    assert eplb_comm._effective_p2p_chunk_size(requested=99, num_logical_experts=5) == 4


def test_symm_mem_auto_selection_and_hip_error_cleanup(monkeypatch):
    """``symm_mem`` tries ``mori_cco -> mori_io_fabric -> mori_io_rdma``
    unconditionally, resets HIP's last error on failed probes, and raises
    ``RuntimeError`` if every candidate fails."""
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
    tmpl = [torch.zeros((2, 4), dtype=torch.float32)]

    def _pick(cco_world, mori_io) -> list[Any]:
        chosen: list[Any] = [None, None]

        def _w(rank: int) -> None:
            rank_tls.rank = rank
            c = _mori_comm(
                "symm_mem",
                group,
                rank,
                2,
                {0: tmpl},
                num_buffers=2,
                cco_comm=cco_world.make_comm(rank),
                mori_io_module=mori_io,
            )
            chosen[rank] = c
            c.close()

        _run_ranks(2, _w, timeout=5.0)
        return chosen

    # 1. Unified LSA available -> MoriCcoSymmMemEplbCommunicator
    chosen = _pick(_FakeCcoWorld(2), _FakeMoriIoWorld(has_fabric=True))
    assert all(isinstance(c, eplb_comm.MoriCcoSymmMemEplbCommunicator) for c in chosen)

    # 2. Split LSA CCO -> falls back to mori_io_fabric
    chosen = _pick(_FakeCcoWorld(2, lsa_size=1), _FakeMoriIoWorld(has_fabric=True))
    assert all(isinstance(c, eplb_comm.MoriIoFabricEplbCommunicator) for c in chosen)

    # 3. Split LSA CCO (multi-node) + fabric_alloc returns NULL -> HIP's last
    #    error reset after the failed fabric_alloc -> mori_io_rdma
    hip_clears: list[int] = []
    monkeypatch.setattr(
        eplb_comm, "clear_hip_last_error", lambda: hip_clears.append(1) or 7
    )
    rdma_world = _FakeMoriIoWorld(has_fabric=False)
    monkeypatch.setattr(rdma_world, "fabric_alloc", lambda nbytes, dev_id: 0)
    chosen = _pick(_FakeCcoWorld(2, lsa_size=1), rdma_world)
    assert all(isinstance(c, eplb_comm.MoriIoRdmaEplbCommunicator) for c in chosen)
    assert len(hip_clears) == 2  # a fabric_alloc a rank

    # 4. All 3 candidates fail -> RuntimeError naming all three
    broken_io = _FakeMoriIoWorld(has_fabric=False)
    monkeypatch.setattr(
        broken_io,
        "IOEngine",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no io")),
    )
    split_cco = _FakeCcoWorld(2, lsa_size=1)

    def _w4(rank: int) -> None:
        rank_tls.rank = rank
        with pytest.raises(RuntimeError, match="found no usable MoRI backend"):
            _mori_comm(
                "symm_mem",
                group,
                rank,
                2,
                {0: tmpl},
                cco_comm=split_cco.make_comm(rank),
                mori_io_module=broken_io,
            )

    _run_ranks(2, _w4, timeout=5.0)


def test_auto_select_single_rank_local_failure_no_deadlock(monkeypatch):
    """Single-rank local failures during ``symm_mem`` probing (CCO ``alloc_mem``
    or Fabric ``fabric_alloc``) agree via ``group_agree`` and fall back cleanly;
    one inside a MoRI collective (CCO ``create_dev_comm``) fails the rank."""
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
    tmpl = [torch.zeros((2, 4), dtype=torch.float32)]
    hip_clears: list[int] = []
    monkeypatch.setattr(
        eplb_comm, "clear_hip_last_error", lambda: hip_clears.append(1) or 7
    )

    # Rank 1 fails CCO alloc_mem -> both fall back to mori_io_fabric
    cco_world = _FakeCcoWorld(2)
    fab_world = _FakeMoriIoWorld(has_fabric=True)
    chosen1: list[Any] = [None, None]

    def _w1(rank: int) -> None:
        rank_tls.rank = rank
        raw_cco = cco_world.make_comm(rank)
        if rank == 1:
            raw_cco.alloc_mem = lambda _n: (_ for _ in ()).throw(MemoryError("oom"))
        c = _mori_comm(
            "symm_mem",
            group,
            rank,
            2,
            {0: tmpl},
            cco_comm=raw_cco,
            mori_io_module=fab_world,
        )
        chosen1[rank] = c
        c.close()

    _run_ranks(2, _w1, timeout=5.0)
    assert all(isinstance(c, eplb_comm.MoriIoFabricEplbCommunicator) for c in chosen1)
    assert len(hip_clears) == 1

    # Rank 1 fails Fabric fabric_alloc -> both fall back to mori_io_rdma
    rdma_world = _FakeMoriIoWorld(has_fabric=True)
    orig_alloc = rdma_world.fabric_alloc

    def _flaky_fabric_alloc(nbytes: int, dev_id: int) -> int:
        if rank_tls.rank == 1:
            raise MemoryError("rank 1 fabric_alloc OOM")
        return orig_alloc(nbytes, dev_id)

    monkeypatch.setattr(rdma_world, "fabric_alloc", _flaky_fabric_alloc)
    split_cco_fab = _FakeCcoWorld(2, lsa_size=1)
    chosen2: list[Any] = [None, None]

    def _w2(rank: int) -> None:
        rank_tls.rank = rank
        c = _mori_comm(
            "symm_mem",
            group,
            rank,
            2,
            {0: tmpl},
            cco_comm=split_cco_fab.make_comm(rank),
            mori_io_module=rdma_world,
        )
        chosen2[rank] = c
        c.close()

    _run_ranks(2, _w2, timeout=5.0)
    assert all(isinstance(c, eplb_comm.MoriIoRdmaEplbCommunicator) for c in chosen2)
    assert len(hip_clears) == 2

    # Rank 1 fails inside CCO create_dev_comm (a MoRI collective): it raises
    # that error, not a fallback, and rank 0 fails in the collective step rank
    # 1 never joins instead of waiting for a vote.
    cco_world3 = _FakeCcoWorld(2, barrier_timeout=1.0)
    raised3: list[BaseException | None] = [None, None]

    def _w3(rank: int) -> None:
        rank_tls.rank = rank
        raw_cco = cco_world3.make_comm(rank)
        if rank == 1:
            raw_cco.create_dev_comm = lambda: (_ for _ in ()).throw(
                MemoryError("ccoDevCommCreate")
            )
        with pytest.raises(Exception) as info:
            _mori_comm(
                "symm_mem",
                group,
                rank,
                2,
                {0: tmpl},
                cco_comm=raw_cco,
                mori_io_module=_FakeMoriIoWorld(has_fabric=True),
            )
        raised3[rank] = info.value

    _run_ranks(2, _w3, timeout=5.0)
    assert isinstance(raised3[1], MemoryError)
    assert isinstance(raised3[0], threading.BrokenBarrierError)
    assert len(hip_clears) == 2
    assert cco_world3.dev_comm_closed == 1  # rank 0's, on its way out


@pytest.mark.parametrize("fail_stage", ["desc_alloc", "triton_warmup"])
def test_auto_select_cco_phase1_desc_and_warmup_failure_falls_back(
    monkeypatch, fail_stage
):
    group = _FakeCpuGroup(2)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
    tmpl = [torch.zeros((2, 4), dtype=torch.float32)]

    monkeypatch.setattr(eplb_comm, "_use_cco_p2p_kernel", lambda _dev: True)
    monkeypatch.setattr(eplb_comm, "_get_cco_p2p_copy_kernel", lambda: object())

    def _fake_alloc_desc(self, capacity: int) -> None:
        if fail_stage == "desc_alloc" and rank_tls.rank == 1:
            raise RuntimeError("rank 1 pinned alloc failed")
        self._desc_h = torch.empty((3, capacity), dtype=torch.int64)
        self._desc_d = torch.empty((3, capacity), dtype=torch.int64)

    def _fake_warmup(self) -> None:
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
        c = _mori_comm(
            "symm_mem",
            group,
            rank,
            2,
            {0: tmpl},
            mori_cco_module=SimpleNamespace(Communicator=_SentinelCco),
            mori_io_module=fab_world,
        )
        chosen[rank] = c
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
    _install_fake_dist(monkeypatch, rank_tls)
    mori_io = _FakeMoriIoWorld(has_fabric=True)
    cco_world = _FakeCcoWorld(2)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w0 = [torch.full((2, 4), float(rank * 10 + 1), dtype=torch.float32)]
        w1 = [torch.full((2, 4), float(rank * 10 + 2), dtype=torch.float32)]
        comm = _mori_comm(
            backend,
            group,
            rank,
            2,
            {0: w0, 1: w1},
            num_buffers=2,
            mori_io_module=mori_io,
            cco_comm=cco_world.make_comm(rank),
        )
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
            comm.set_transfer_context(
                num_logical_experts=4, recv_rows_by_rank=[{2: 0}, {0: 0}]
            )
            comm.add_send([w0[0][0]], peer, rank * 2, 0)
            comm.execute()

            comm.set_buffer_slot(1)
            comm.set_transfer_context(
                num_logical_experts=4, recv_rows_by_rank=[{2: 1}, {0: 1}]
            )
            comm.add_send([w1[0][1]], peer, rank * 2, 1)
            comm.execute()

            assert torch.all(slots[0][0][0] == float(peer * 10 + 1))
            assert torch.all(slots[1][0][1] == float(peer * 10 + 2))
        finally:
            comm.close()

    _run_ranks(2, _worker, timeout=5.0)


def test_coalesce_ptr_copies():
    assert eplb_comm._coalesce_ptr_copies([]) == []
    assert eplb_comm._coalesce_ptr_copies([(100, 200, 0)]) == []
    ops = [
        (1000, 5000, 64),
        (1064, 5064, 128),
        (2000, 5192, 32),  # dst contiguous, src NOT contiguous -> do not merge
        (3000, 4000, 16),
        (3016, 4016, 16),
        (4000, 9000, 16),
        (4016, 9032, 16),  # src contiguous, dst NOT contiguous -> do not merge
    ]
    assert eplb_comm._coalesce_ptr_copies(ops) == [
        (3000, 4000, 32),
        (1000, 5000, 192),
        (2000, 5192, 32),
        (4000, 9000, 16),
        (4016, 9032, 16),
    ]


def test_wait_all_waits_every_write_then_raises_the_first():
    class _Status:
        def __init__(self, error: BaseException | None = None) -> None:
            self.error = error
            self.waited = False

        def Wait(self) -> None:
            self.waited = True
            if self.error is not None:
                raise self.error

    statuses = [_Status(RuntimeError("first")), _Status(MemoryError()), _Status()]
    with pytest.raises(RuntimeError, match="first"):
        eplb_comm._wait_all([(1, s) for s in statuses])
    assert all(s.waited for s in statuses)


def test_mori_io_partial_registration_is_released(monkeypatch):
    """A slab refused part-way through its memory regions deregisters the
    ones already registered."""
    group = _FakeCpuGroup(1)
    rank_tls = threading.local()
    rank_tls.rank = 0
    _install_fake_dist(monkeypatch, rank_tls)
    world = _FakeMoriIoWorld(has_fabric=False)
    world.fail_register_after = 2
    w = [torch.zeros((2, 8), dtype=torch.float32)]
    with pytest.raises(RuntimeError, match="register_memory refused"):
        eplb_comm.MoriIoRdmaEplbCommunicator(
            groups=_groups(group),
            rank=0,
            world_size=1,
            template_layer=w,
            expert_weights_of_layer={0: w},
            num_buffers=2,
            mori_io_module=world,
            max_mr_bytes=128,
        )
    assert len(world.registered) == 2
    assert [id(d) for d in world.deregistered] == [id(d) for d in world.registered]


@pytest.mark.parametrize("backend", ["mori_io_fabric", "mori_cco"])
def test_mori_close_syncs_the_device_before_it_frees(monkeypatch, backend):
    """mori frees a fabric slab and the CCO window and memory outside stream
    order: ``close()`` syncs the device first (a commit queued from those
    slots finishes)."""
    rank_tls = threading.local()
    rank_tls.rank = 0
    _install_fake_dist(monkeypatch, rank_tls)
    mori_io = _FakeMoriIoWorld()
    cco_world = _FakeCcoWorld(1)
    comm = _mori_comm(
        backend,
        _FakeCpuGroup(1),
        0,
        1,
        {0: [torch.zeros((2, 4), dtype=torch.float32)]},
        mori_io_module=mori_io,
        cco_comm=cco_world.make_comm(0),
    )
    # The fakes record each free (a pointer, "window", "memory") here.
    order: list[Any] = []
    mori_io.freed_ptrs = cco_world.closed = order
    monkeypatch.setattr(eplb_comm, "_sync_stream", lambda _s: order.append("sync"))
    comm.close()
    assert order[0] == "sync" and len(order) > 1


def test_move_from_buffer_coalesces_contiguous_runs():
    with atom_without_aiter():
        from atom.model_ops import eplb

    temp = [torch.arange(16, dtype=torch.float32).reshape(8, 2)]
    weight_raw = torch.full((8, 2), -1.0, dtype=torch.float32)
    ptr_before = weight_raw.data_ptr()
    copied_slices: list[slice] = []

    class _CountingWeight:
        shape = weight_raw.shape

        def __getitem__(self, key):
            copied_slices.append(key)
            return weight_raw[key]

    # Two contiguous runs (0..2 -> 0..2 and 4..6 -> 4..6) plus a free-rider
    # (4 -> 7), and a src-contiguous pair whose dst is not ((2, 3)).
    plan = [(0, 0), (1, 1), (2, 3), (4, 4), (5, 5), (6, 6), (4, 7)]
    eplb.move_from_buffer(plan, temp, [_CountingWeight()])
    assert copied_slices == [slice(0, 2), slice(3, 4), slice(4, 7), slice(7, 8)]
    assert weight_raw.data_ptr() == ptr_before
    assert torch.equal(weight_raw[0:2], temp[0][0:2])
    assert torch.equal(weight_raw[2], torch.tensor([-1.0, -1.0]))
    assert torch.equal(weight_raw[3], temp[0][2])
    assert torch.equal(weight_raw[4:7], temp[0][4:7])
    assert torch.equal(weight_raw[7], temp[0][4])


def test_recv_rows_are_the_plans_receive_slots():
    """A sender writes into the slot `_plan_single_layer_migration` receives
    into: an expert new on a rank in two slots arrives in the first."""
    with atom_without_aiter():
        from atom.model_ops import eplb

    old, new = [0, 1, 2, 3], [3, 1, 0, 0]
    rows = eplb._compute_recv_rows_by_rank(old, new, 2, 2)
    assert rows == [{3: 0}, {0: 0}]
    for rank in range(2):
        *_, recv_actions = eplb._plan_single_layer_migration(
            old_p2l_layer=torch.tensor(old),
            new_p2l_layer=torch.tensor(new),
            num_local_physical_experts=2,
            num_gpu_per_node=2,
            rank=rank,
            world_size=2,
        )
        assert rows[rank] == {a.logical_expert_id: a.local_slot for a in recv_actions}


def test_expert_map_check_once_per_rebalance(monkeypatch):
    """`assert_expert_map_unchanged` checks the layers it is given;
    ``commit_layer(check_expert_map=False)`` skips the per-layer
    ``torch.equal`` in ``update()`` (a D2H sync on device maps)."""
    with atom_without_aiter():
        from atom.model_ops import eplb

    def _meta():
        return eplb.ExpertLocationMetadata.from_trivial(
            num_layers=2,
            num_logical_experts=4,
            num_physical_experts=4,
            ep_size=2,
            ep_rank=0,
            device=torch.device("cpu"),
        )

    live, new = _meta(), _meta()
    live.assert_expert_map_unchanged(new, [0, 1])
    live.assert_expert_map_unchanged(new, [])

    drifted = _meta()
    drifted.expert_map[1, 0] = 99
    live.assert_expert_map_unchanged(drifted, [0])
    for layer_ids in ([1], [0, 1], None):
        with pytest.raises(AssertionError, match="expert_map changed"):
            live.assert_expert_map_unchanged(drifted, layer_ids)

    drifted.physical_to_logical_map[1] = torch.tensor([1, 0, 3, 2], dtype=torch.int32)
    with pytest.raises(AssertionError, match="expert_map changed across rebalance"):
        live.update(drifted, [1], check_expert_map=True)

    def _no_equal(*args, **kwargs):
        raise AssertionError("torch.equal on the per-layer commit")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "equal", _no_equal)
        eplb.commit_layer(
            plan=[],
            temp_buffers=[],
            expert_weights=[],
            live_meta=live,
            new_meta=drifted,
            layer_id=1,
            check_expert_map=False,
        )
    assert torch.equal(
        live.physical_to_logical_map[1], torch.tensor([1, 0, 3, 2], dtype=torch.int32)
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
    _install_fake_dist(monkeypatch, rank_tls)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm(num_buffers=2)
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            num_buffers=2,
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
                communicator=comm,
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
    _install_fake_dist(monkeypatch, rank_tls)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm(num_buffers=2)
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            num_buffers=2,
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
                    communicator=comm,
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
    worker0 = eplb_comm.AsyncEplbWorker(
        device=torch.device("cpu"), num_buffers=2, worker_cpu_group=None
    )
    try:
        with pytest.raises(ValueError, match="distinct layer_ids"):
            worker0.submit(
                layer_ids=[0, 0],
                old_meta=None,
                new_meta=None,
                transfer_fn=lambda *_: [],
                communicator=comm0,
            )

        gate = threading.Event()
        worker0.submit(
            layer_ids=[0],
            old_meta=None,
            new_meta=None,
            transfer_fn=lambda *_: (gate.wait(2.0), [])[1],
            communicator=comm0,
        )
        with pytest.raises(RuntimeError, match="already active"):
            worker0.submit(
                layer_ids=[1],
                old_meta=None,
                new_meta=None,
                transfer_fn=lambda *_: [],
                communicator=comm0,
            )
        gate.set()
        worker0.drain(None)

        worker0.submit(
            layer_ids=[0],
            old_meta=None,
            new_meta=None,
            transfer_fn=lambda *_: (_ for _ in ()).throw(RuntimeError("injected boom")),
            communicator=comm0,
        )
        with pytest.raises(RuntimeError, match="failed on at least one EP rank"):
            worker0.drain(None)
        with pytest.raises(RuntimeError, match="previously failed"):
            worker0.submit(
                layer_ids=[1],
                old_meta=None,
                new_meta=None,
                transfer_fn=lambda *_: [],
                communicator=comm0,
            )
    finally:
        worker0.close(timeout=5.0)

    # 2-rank lockstep error latching (rank 1 fails -> rank 0 also raises), on
    # any exception type
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            num_buffers=2,
            worker_cpu_group=None,
        )
        comm = _RingComm(num_buffers=2)
        try:

            def _transfer(layer_id, old_m, new_m, bg_stream):
                if rank == 1:
                    raise error_type("rank 1 injected transfer failure")
                return [(0, layer_id)]

            w.submit(
                layer_ids=[0],
                old_meta=None,
                new_meta=None,
                transfer_fn=_transfer,
                communicator=comm,
            )
            if rank == 1:
                deadline = time.monotonic() + 2.0
                while w.error is None and time.monotonic() < deadline:
                    time.sleep(0.002)
                assert isinstance(w.error, error_type)
                assert w.in_progress is True
            with pytest.raises(RuntimeError, match="failed on at least one EP rank"):
                w.drain(main_group, commit_fn=lambda _p: None)
            saw_error[rank] = True
            assert w.in_progress is False
        finally:
            w.close(timeout=5.0)

    for error_type in (RuntimeError, KeyboardInterrupt):
        main_group = _FakeCpuGroup(2)
        saw_error = [False, False]
        _run_ranks(2, _worker, timeout=5.0)
        assert saw_error == [True, True]


def test_async_worker_builds_its_stream_on_the_caller(monkeypatch):
    """The worker's stream is made in the constructor, on the main thread: a
    failure there raises to the caller (no thread left to die silently)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _no_stream(*_a, **_kw):
        raise RuntimeError("no stream")

    monkeypatch.setattr(torch.cuda, "Stream", _no_stream)

    def _workers() -> int:
        return sum(
            t.name == "atom-eplb-async-worker" and t.is_alive()
            for t in threading.enumerate()
        )

    workers_before = _workers()
    with pytest.raises(RuntimeError, match="no stream"):
        eplb_comm.AsyncEplbWorker(
            device=torch.device("cuda", 0),
            num_buffers=2,
            worker_cpu_group=None,
        )
    assert _workers() == workers_before


def test_async_worker_lockstep_cancel_and_close_startup_race(monkeypatch):
    """``drain(cancel=True)`` on one rank aborts the remaining layers on every
    rank in lockstep, a stop right after a "go on" vote stops at the next
    vote, and immediate ``submit()`` -> ``close()`` across ranks exits cleanly
    without hanging on ``worker_cpu_group``."""
    world_size = 2
    main_group = _FakeCpuGroup(world_size)
    worker_group = _FakeCpuGroup(world_size, timeout=2.0)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
    transferred: list[list[int]] = [[], []]

    def _cancel_worker(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm(num_buffers=2)
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            num_buffers=2,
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
                communicator=comm,
            )
            assert first_done.wait(timeout=5.0)
            worker.drain(main_group, commit_fn=None, cancel=rank == 0)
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
        comm = _RingComm(num_buffers=2)
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            num_buffers=2,
            worker_cpu_group=race_group,
        )
        worker.submit(
            layer_ids=[0, 1],
            old_meta=None,
            new_meta=None,
            transfer_fn=lambda lid, *_a: [(0, lid)],
            communicator=comm,
        )
        if rank == 1:
            time.sleep(0.02)
        worker.close(timeout=2.0)
        assert not worker.is_alive

    _run_ranks(world_size, _race_worker, timeout=5.0)

    # A stop (close()) on rank 0 right after a "go on" vote: rank 0 still
    # transfers that layer with its peer and stops at the next vote.
    stop_group = _FakeCpuGroup(world_size, timeout=2.0)
    moved: list[list[int]] = [[], []]
    workers = [
        eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"), num_buffers=2, worker_cpu_group=stop_group
        )
        for _ in range(world_size)
    ]
    vote = eplb_comm.group_max

    def _stop_after_go_on(value, group):
        cancelled = vote(value, group)
        if not cancelled and threading.current_thread() is workers[0]._thread:
            workers[0]._cancel_requested = workers[0]._stop_requested = True
        return cancelled

    def _moving(rank: int):
        def _transfer(layer_id, *_a):
            moved[rank].append(layer_id)
            eplb_comm._cpu_barrier(stop_group)
            return [(0, layer_id)]

        return _transfer

    monkeypatch.setattr(eplb_comm, "group_max", _stop_after_go_on)
    try:
        for rank, worker in enumerate(workers):
            worker.submit(
                layer_ids=[0, 1, 2],
                old_meta=None,
                new_meta=None,
                transfer_fn=_moving(rank),
                communicator=_RingComm(num_buffers=2),
            )
        workers[0]._thread.join(timeout=5.0)
        assert moved == [[0], [0]]
        assert workers[1].error is None
    finally:
        for worker in workers:
            worker.close(timeout=5.0)


# ---------------------------------------------------------------------------
# 5. EPLBManager async lifecycle, draft placement, teardown, init & singleton
# ---------------------------------------------------------------------------


def test_eplb_manager_async_lifecycle_draft_and_teardown(monkeypatch):
    """Covers real ``EPLBManager._migrate()`` async commit (verifying
    ``check_expert_map=False``), the once-a-rebalance expert-map check, a
    refused submit, discard/reset/restore/offline-rebalance (the offline one
    through `_execute_rebalance`, its commits heard by the policy and the
    commit listeners), draft placement with its own communicator, and
    ``close(timeout=...)`` preserving comm & not emitting ``after()`` while
    the worker is alive."""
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
    draft.weights = {0: eplb.ExpertSlots([torch.zeros((2, 4), dtype=torch.float32)])}
    draft.communicator = draft_comm
    draft.temp_slots = [[torch.zeros((2, 4), dtype=torch.float32)] for _ in range(2)]
    draft.temp = draft.temp_slots[0]
    mgr.placements.append(draft)

    events: list[tuple[str, Any]] = []
    mgr.add_move_listener(
        lambda layers: events.append(("before", sorted(layers))),
        lambda layers, rows, initial: events.append(("after", sorted(layers), initial)),
    )

    # A placement whose slot ownership moved is refused before anything starts.
    drifted = eplb.ExpertLocationMetadata.from_trivial(**mgr.target.initial)
    drifted.expert_map[1, 0] = 99
    with pytest.raises(AssertionError, match="expert_map changed"):
        next(mgr._migrate(drifted, [0, 1], rearrange_ms=0.1))
    assert events == [] and not mgr._async.in_flight
    # A submit the worker refuses tells the move listeners ``after()`` too.
    with monkeypatch.context() as patch:
        patch.setattr(
            mgr._async.worker,
            "submit",
            lambda **kw: (_ for _ in ()).throw(RuntimeError("refused")),
        )
        with pytest.raises(RuntimeError, match="refused"):
            next(mgr._migrate(meta, [0, 1], rearrange_ms=0.1))
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]
    events.clear()

    seen_check_flags: list[bool] = []
    orig_commit_layer = eplb.commit_layer

    commit_buffers: list[tuple[int, Any]] = []

    def _spy_commit_layer(*args, **kwargs):
        seen_check_flags.append(kwargs.get("check_expert_map"))
        commit_buffers.append((kwargs["layer_id"], kwargs["temp_buffers"]))
        return orig_commit_layer(*args, **kwargs)

    monkeypatch.setattr(eplb, "commit_layer", _spy_commit_layer)
    transfers: list[tuple[int, Any]] = []
    transfer_buffers: list[tuple[int, Any]] = []

    def _fake_migrate(*, layer_ids, communicator, temp_buffers, **kw):
        transfers.append((layer_ids[0], communicator))
        transfer_buffers.append((layer_ids[0], temp_buffers))
        return {lid: [] for lid in layer_ids}

    monkeypatch.setattr(eplb, "migrate_experts_chunk", _fake_migrate)

    # Target async rebalance
    gen = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen)
    mgr._async.finish()
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]
    assert seen_check_flags == [False, False]
    assert target_comm.used_slots == [0, 1]
    assert transfers == [(0, target_comm), (1, target_comm)]
    # Layer i is transferred into and committed from ring slot i % 2.
    slots = mgr.target.temp_slots
    for seen in (transfer_buffers, commit_buffers):
        assert [(layer, buf is slots[layer]) for layer, buf in seen] == [
            (0, True),
            (1, True),
        ]

    # Draft async rebalance uses draft's own communicator
    events.clear()
    transfers.clear()
    gen_d = mgr._migrate(draft.meta, [0], rearrange_ms=0.1, placement=draft)
    next(gen_d)
    mgr._async.finish()
    assert events == [("before", [0]), ("after", [0], False)]
    assert draft_comm.used_slots == [0]
    assert transfers == [(0, draft_comm)]

    # --- Case 2: discard via reset_placement / restore_placement / trigger_offline ---
    events.clear()
    monkeypatch.setattr(mgr, "fill_redundant", lambda *a, **kw: None)
    gen2 = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen2)
    barriers = target_comm.barriers
    mgr.reset_placement()
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]
    # The ranks line up on the main group before reset migrates on the
    # worker's group.
    assert target_comm.barriers == barriers + 1

    events.clear()
    gen3 = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen3)
    mgr.restore_placement()
    assert events == [("before", [0, 1]), ("after", [0, 1], False)]

    # An offline rebalance discards the one in flight, then runs each
    # placement's plan through `_execute_rebalance` and returns with every
    # planned layer committed: the policy's hook and the commit listeners on
    # each.
    events.clear()
    mgr._ep_group = object()
    hooked: list[tuple[str, list[int]]] = []
    heard: list[int] = []
    planned = {}
    for p in mgr.placements:
        p2l = p.meta.physical_to_logical_map.flip(-1).contiguous()
        planned[p.label] = p2l
        plan = eplb.PlacementPlan(
            physical_to_logical=p2l,
            logical_to_physical=p2l.argsort(-1).to(torch.int32).unsqueeze(-1),
            replica_count=torch.ones_like(p2l),
            layer_ids=sorted(p.layers),
        )
        monkeypatch.setattr(p.policy, "plan", lambda _m, _ctx, plan=plan: plan)
        monkeypatch.setattr(
            p.policy,
            "before_layers_commit",
            lambda ids, label=p.label: hooked.append((label, ids)),
        )
    mgr.add_commit_listener(heard.append)
    gen4 = mgr._migrate(meta, [0, 1], rearrange_ms=0.1)
    next(gen4)
    mgr.trigger_offline_rebalance(reason="test")
    # The discarded one, then the target's and the draft's.
    moves = [("before", [0, 1]), ("after", [0, 1], False)] * 2
    assert events == moves + [("before", [0]), ("after", [0], False)]
    assert hooked == [("", [0]), ("", [1]), ("draft ", [0])]
    assert heard == [0, 1, 0]
    assert not mgr._async.in_flight
    for p in mgr.placements:
        assert torch.equal(p.meta.physical_to_logical_map, planned[p.label])

    # A restore that moves experts lines the ranks up after its moves too (the
    # discard's barrier and that one).
    barriers = target_comm.barriers
    mgr.restore_placement()
    assert target_comm.barriers == barriers + 2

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
    assert mgr._async is None
    assert mgr.target.communicator is None
    assert mgr.target.temp_slots == []


def test_eplb_manager_close_logs_and_keeps_closing(caplog):
    """Teardown logs what fails and goes on: a communicator whose release
    fails, a move listener failing on the closing ``after()``, a buffer whose
    free fails (released once)."""
    with atom_without_aiter():
        from atom.model_ops import eplb

    atom_logger = logging.getLogger("atom")
    atom_logger.addHandler(caplog.handler)
    try:
        mgr, _meta = _make_async_manager(eplb, communicator=_RingComm(num_buffers=2))
        failing = mgr.target.communicator
        failing.close = lambda: (_ for _ in ()).throw(RuntimeError("release failed"))
        draft_comm = _RingComm(num_buffers=2)
        mgr.placements.append(
            SimpleNamespace(
                label="draft ",
                communicator=draft_comm,
                temp=None,
                temp_slots=[],
                weights={},
            )
        )

        def _after(layers, rows, initial):
            raise RuntimeError("listener failed")

        mgr.add_move_listener(lambda layers: None, _after)
        mgr._async.placement = mgr.target
        mgr._async.announced = [0]
        mgr.close(timeout=5.0)
        assert draft_comm.closed is True
        assert mgr.target.communicator is None and mgr._async is None
        messages = [r.getMessage() for r in caplog.records]
        assert any("move listener failed at close" in m for m in messages)
        assert any("closing the migration communicator failed" in m for m in messages)

        frees: list[int] = []

        def _free(ptr: int) -> None:
            frees.append(ptr)
            raise RuntimeError("free")

        owner = eplb_comm._ExternalPtrOwner(0x1000, 16, free_fn=_free)
        owner.release()
        owner.release()
        assert frees == [0x1000]
        assert any(
            "freeing buffer 0x1000 failed" in r.getMessage() for r in caplog.records
        )
    finally:
        atom_logger.removeHandler(caplog.handler)


def test_eplb_runtime_init_groups_monitor_and_singleton(monkeypatch):
    """`_maybe_initialize_runtime` makes the groups once and hands every
    placement's communicator the configured name, groups, rank, world size,
    async-sized buffers and chunk size; each placement's load window reduces
    over its communicator's ``load_cpu_group``; the async worker fences on
    ``groups.runtime`` and votes on ``groups.main``. Also: init failure closes
    the communicators, the has-prefill vote goes through the communicator, and
    the manager singleton is keyed on ``communicator`` and ``use_async``."""
    with atom_without_aiter():
        from atom.model_ops import eplb

    monkeypatch.setattr(eplb, "_MONITOR", None)
    monkeypatch.setattr(eplb, "_MANAGER", None)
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
        device_group=object(), world_size=2, rank_in_group=1, all_reduce=lambda x: x
    )
    import sys
    import types

    ps_mod = types.ModuleType("aiter.dist.parallel_state")
    ps_mod.get_ep_group = lambda: fake_ep
    ps_mod.get_dp_group = lambda: SimpleNamespace(
        device_group=object(), world_size=2, rank_in_group=0
    )
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", ps_mod)

    class _StagedSlots(eplb.ExpertSlots):
        is_staged = True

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
            self.quant_method = SimpleNamespace(
                places_experts=True,
                get_eplb_weight_views=lambda layer: _StagedSlots(
                    [layer.w13_weight, layer.w2_weight]
                ),
            )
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
        eplb_config=SimpleNamespace(
            load_window_size=1,
            rebalance_interval=1,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            placement_policy="naive",
            slot_order="none",
            include_draft_layers=False,
            rebalance_layers_per_chunk=64,
            p2p_batch_chunk_size=17,
            communicator="symm_mem",
            use_async=True,
        ),
    )
    monkeypatch.setattr(eplb, "get_current_atom_config", lambda: cfg_stub)

    created_comms: list[_RingComm] = []
    owned_slots: list[list[torch.Tensor]] | None = None

    class _OwnedRingComm(_RingComm):
        @property
        def owned_expert_buffers(self):
            return owned_slots

    def _spy_create_comm(**kw):
        create_comm_kwargs.append(kw)
        c = _OwnedRingComm(
            num_buffers=kw["num_buffers"], load_cpu_group=kw["groups"].main
        )
        created_comms.append(c)
        return c

    monkeypatch.setattr(eplb, "create_eplb_communicator", _spy_create_comm)

    def _manager(communicator: str, use_async: bool, window: int = 1):
        return eplb.EPLBManager(
            enabled=True,
            monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=window),
            rebalance_interval=1,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            communicator=communicator,
            use_async=use_async,
        )

    # 1a. use_async=True: Gloo main + bounded worker group, one communicator.
    mgr = _manager("symm_mem", True)
    try:
        mgr._maybe_initialize_runtime(SimpleNamespace(model=_FakeModel()))
        assert [(c["backend"], c["timeout"]) for c in new_group_calls] == [
            ("gloo", None),
            ("gloo", timedelta(seconds=30)),
        ]
        assert len(create_comm_kwargs) == 1
        kw = create_comm_kwargs[0]
        assert kw["backend"] == "symm_mem"
        assert kw["groups"].main is fake_main_pg
        assert kw["groups"].runtime is fake_worker_pg
        assert kw["rank"] == 1
        assert kw["world_size"] == 2
        assert kw["num_buffers"] == 2
        assert kw["p2p_batch_chunk_size"] == 17
        assert kw["expert_weights_of_layer"] is mgr.target.weights
        assert mgr.monitor._load_cpu_group is fake_main_pg
        assert len(mgr.target.temp_slots) == 2
        assert mgr._async.worker._worker_cpu_group is fake_worker_pg
        assert mgr._async.worker._num_buffers == 2
        assert mgr._async.main_cpu_group is fake_main_pg
        # Staged layers send from one layer of send buffers bound at init.
        staging = mgr.target.weights[0].staging
        assert [t.shape for t in staging] == [(2, 4), (2, 4)]
        assert all(w.staging is staging for w in mgr.target.weights.values())
    finally:
        mgr.close(timeout=5.0)
    assert all(w.staging is None for w in mgr.target.weights.values())

    # 1b. use_async=False: one Gloo group, one receive slot, no worker.
    new_group_calls.clear()
    create_comm_kwargs.clear()
    mgr_sync = _manager("mori_cco", False)
    try:
        mgr_sync._maybe_initialize_runtime(SimpleNamespace(model=_FakeModel()))
        assert len(new_group_calls) == 1
        kw = create_comm_kwargs[0]
        assert kw["num_buffers"] == 1
        assert kw["groups"].runtime is kw["groups"].main
        assert mgr_sync._async is None
    finally:
        mgr_sync.close(timeout=5.0)

    # 2. Init failure after communicator creation calls close() (no leak),
    # while setting the communicators up or in the first fill.
    for failing in ("set_load_group", "fill_redundant"):
        mgr_fail = _manager("mori_cco", False)
        monkeypatch.setattr(
            mgr_fail.monitor if failing == "set_load_group" else mgr_fail,
            failing,
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        num_created = len(created_comms)
        with pytest.raises(RuntimeError, match="boom"):
            mgr_fail._maybe_initialize_runtime(SimpleNamespace(model=_FakeModel()))
        assert len(created_comms) == num_created + 1
        assert created_comms[-1].closed is True

    # 3. The load window reduces over the communicator's Gloo group.
    reduced_on: list[Any] = []
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda t, op=None, group=None: reduced_on.append((t.device.type, op, group)),
    )
    mgr.monitor.all_reduce_counts(torch.ones((1, 4), dtype=torch.int64))
    assert reduced_on == [("cpu", torch.distributed.ReduceOp.SUM, fake_main_pg)]

    # 3b. Draft placement: its own communicator, its load window on its
    # communicator's group, the owned receive slots adopted.
    new_group_calls.clear()
    create_comm_kwargs.clear()
    cfg_stub.eplb_config.include_draft_layers = True
    owned_slots = [
        [torch.zeros((2, 4), dtype=torch.float32) for _ in range(2)] for _ in range(2)
    ]
    draft_layer = _FakeLayer()
    draft_layer.layer_id = 1

    class _FakeDraftModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = draft_layer

    mgr_draft = _manager("symm_mem", True)
    try:
        mgr_draft._maybe_initialize_runtime(
            SimpleNamespace(
                model=_FakeModel(), drafter=SimpleNamespace(model=_FakeDraftModel())
            )
        )
        assert len(mgr_draft.placements) == 2
        assert len(new_group_calls) == 2  # groups made once for both placements
        assert len(create_comm_kwargs) == 2
        assert all(
            kw["groups"] is create_comm_kwargs[0]["groups"] for kw in create_comm_kwargs
        )
        draft_p = mgr_draft.placements[1]
        assert draft_p.communicator is created_comms[-1]
        assert draft_p.monitor._load_cpu_group is fake_main_pg
        assert mgr_draft.target.temp_slots is owned_slots
        assert mgr_draft.target.temp is owned_slots[0]
        # _move() resets communicator active slot back to 0 even if left at 1,
        # and migrates over the placement's communicator into its buffers.
        mgr_draft.target.communicator.set_buffer_slot(1)
        moves: list[dict[str, Any]] = []
        monkeypatch.setattr(
            eplb, "migrate_and_commit_chunk", lambda **kw: moves.append(kw)
        )
        mgr_draft._move(
            [0],
            mgr_draft.target.meta,
            mgr_draft.target.meta,
            placement=mgr_draft.target,
        )
        assert mgr_draft.target.communicator.active_buffer_slot == 0
        assert moves[0]["communicator"] is mgr_draft.target.communicator
        assert moves[0]["temp_buffers"] is mgr_draft.target.temp
    finally:
        cfg_stub.eplb_config.include_draft_layers = False
        owned_slots = None
        mgr_draft.close(timeout=5.0)

    # 4. The has-prefill flag is ORed through the target's communicator.
    mgr_vote = _manager("mori_cco", False, window=1)
    mgr_vote.target.communicator = _RingComm(num_buffers=1)
    mgr_vote._dp_is_migration_group = False
    mgr_vote.on_forward_pass_end(local_has_prefill=False)
    assert mgr_vote.target.communicator.votes == [False]

    # 4b. fill_redundant lines the ranks up after its copies.
    comm = mgr_vote.target.communicator
    mgr_vote._ep_group = object()
    mgr_vote.target.layers = {0: None}
    mgr_vote.target.meta = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1,
        num_logical_experts=2,
        num_physical_experts=3,
        ep_size=1,
        ep_rank=0,
    )
    copied: list[int] = []
    monkeypatch.setattr(
        mgr_vote, "_move", lambda *a, **kw: copied.append(comm.barriers)
    )
    mgr_vote.fill_redundant()
    assert copied == [0] and comm.barriers == 1

    # 5. Singleton: keyed on communicator and use_async; replacing closes.
    eplb.close_eplb_manager()
    m1 = eplb._get_configured_eplb_manager()
    assert m1.communicator_name == "symm_mem"
    assert m1.use_async is True
    closed: list[str] = []

    def _key(communicator: str, use_async: bool):
        return eplb.get_eplb_manager(
            enabled=True,
            monitor=m1.monitor,
            rebalance_interval=1,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            placement_policy="naive",
            communicator=communicator,
            use_async=use_async,
        )

    assert _key("symm_mem", True) is m1
    monkeypatch.setattr(m1, "close", lambda: closed.append("m1"))
    m2 = _key("mori_cco", True)
    assert m2 is not m1 and closed == ["m1"]
    monkeypatch.setattr(m2, "close", lambda: closed.append("m2"))
    m3 = _key("mori_cco", False)
    assert m3 is not m2 and closed == ["m1", "m2"]
    monkeypatch.setattr(m3, "close", lambda: closed.append("m3"))
    eplb.close_eplb_manager()
    assert closed == ["m1", "m2", "m3"]
    assert eplb._MANAGER is None


def test_execute_single_rank_failure_fails_every_rank_in_lockstep(monkeypatch):
    """A one-rank failure in ``execute()`` -- a transfer error, or any other
    exception (a ``MemoryError`` from a native allocation, a
    ``KeyboardInterrupt``) -- fails every peer at once with "peer rank"
    instead of stranding it in the next fence."""
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
    monkeypatch.setattr(eplb_comm, "get_ip", lambda: "127.0.0.1")
    orig_sync = eplb_comm._sync_stream

    def _run(backend: str, fail, world_size: int = 2) -> dict[int, Any]:
        """Rank 0 sends logical expert 0 to every other rank."""
        group = _FakeCpuGroup(world_size)
        world = _FakeMoriIoWorld()
        cco_world = _FakeCcoWorld(world_size)
        errors: dict[int, BaseException | None] = {}

        def _worker(r: int) -> None:
            rank_tls.rank = r
            w = {0: [torch.full((2, 4), float(r), dtype=torch.float32)]}
            comm = _mori_comm(
                backend,
                group,
                r,
                world_size,
                w,
                mori_io_module=world,
                cco_comm=cco_world.make_comm(r),
            )
            try:
                comm.set_transfer_context(
                    num_logical_experts=2,
                    recv_rows_by_rank=[{}] + [{0: 0}] * (world_size - 1),
                )
                if r == 0:
                    fail(comm)
                    for dst_rank in range(1, world_size):
                        comm.add_send([w[0][0][0]], dst_rank, 0, 0)
                try:
                    comm.execute()
                    errors[r] = None
                except (RuntimeError, MemoryError, KeyboardInterrupt) as exc:
                    errors[r] = exc
            finally:
                comm.close()

        _run_ranks(
            world_size, _worker, timeout=5.0, timeout_msg=f"{backend} fence hung!"
        )
        return errors

    # MoRIIO: rank 0's batch_write fails while rank 1 has nothing to send.
    def _nic_error(comm):
        comm._sessions[(1, 0, 0)].batch_write = lambda *_a: _FakeStatus(
            ok=False, msg="nic-err"
        )

    for backend in ("mori_io_rdma", "mori_io_fabric"):
        errors = _run(backend, _nic_error)
        assert isinstance(errors[0], RuntimeError) and "nic-err" in str(errors[0])
        assert isinstance(errors[1], RuntimeError) and "peer rank" in str(errors[1])

    # Three ranks: rank 0's second batch_write raises; the write it issued
    # first is still waited on (it could land in a slot reused next).
    issued: list[_FakeStatus] = []

    def _second_write_raises(comm):
        session = comm._sessions[(1, 0, 0)]
        write = session.batch_write
        session.batch_write = lambda *a: issued.append(write(*a)) or issued[-1]
        comm._sessions[(2, 0, 0)].batch_write = lambda *_a: (_ for _ in ()).throw(
            RuntimeError("post failed")
        )

    errors = _run("mori_io_rdma", _second_write_raises, world_size=3)
    assert "post failed" in str(errors[0])
    assert all("peer rank" in str(errors[r]) for r in (1, 2))
    assert [status.waited for status in issued] == [True]

    # MoRI CCO: rank 0 raises inside its P2P copy.
    def _bad_peer_buffer(comm):
        comm._peer_buffers_by_slot[0][1] = [torch.zeros((2, 1), dtype=torch.float32)]

    errors = _run("mori_cco", _bad_peer_buffer)
    assert errors[0] is not None
    assert isinstance(errors[1], RuntimeError) and "peer rank" in str(errors[1])

    # Any exception type votes: rank 0 raises in each backend's first fence.
    raised: list[str] = []

    def _fail_first_sync(stream):
        # Rank 0's first sync, in execute()'s first fence; close() syncs too.
        if rank_tls.rank == 0 and not raised:
            raised.append("raised")
            raise error_type("std::bad_alloc")
        orig_sync(stream)

    for error_type in (MemoryError, KeyboardInterrupt):
        for backend in ("mori_io_rdma", "mori_io_fabric", "mori_cco"):
            raised.clear()
            with monkeypatch.context() as patch:
                patch.setattr(eplb_comm, "_sync_stream", _fail_first_sync)
                errors = _run(backend, lambda comm: None)
            assert isinstance(errors[0], error_type), backend
            assert isinstance(errors[1], RuntimeError), backend
            assert "peer rank" in str(errors[1]), backend


def test_on_forward_pass_end_async_polling_and_error_cleanup(monkeypatch):
    """``on_forward_pass_end()`` commits through the async driver, returns
    early while the rebalance is in flight, votes has-prefill once it is
    done, and on a worker error tells the move listeners ``after()``."""
    with atom_without_aiter():
        from atom.model_ops import eplb

    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=1),
        rebalance_interval=1,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        communicator="mori_cco",
        use_async=True,
    )
    mgr.target.communicator = _RingComm(num_buffers=2)
    main_pg = object()

    after_events: list[tuple[dict, dict, bool]] = []
    mgr.add_move_listener(
        lambda _b: None, lambda b, a, c: after_events.append((b, a, c))
    )

    class _StubWorker:
        def __init__(self) -> None:
            self.in_progress = True
            self.error: BaseException | None = None
            self.step = 0

        def try_consume_ready(self, cpu_group, commit_fn) -> bool:
            assert cpu_group is main_pg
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
    mgr._async = eplb._AsyncMigration(mgr, worker, main_pg)
    commits: list[int] = []
    monkeypatch.setattr(mgr._async, "_commit", commits.append)

    # Step 1: still in flight -> returns early without the has-prefill vote
    mgr.on_forward_pass_end(local_has_prefill=True)
    assert commits == [1]
    assert mgr.target.communicator.votes == []

    # Step 2: finishes the commit -> proceeds to the has-prefill vote
    mgr.on_forward_pass_end(local_has_prefill=False)
    assert commits == [1, 2]
    assert mgr.target.communicator.votes == [False]

    # Step 3: worker raises -> the announcement is closed with after()
    mgr.target.meta = SimpleNamespace(
        physical_to_logical_map=torch.tensor([[0, 1]], dtype=torch.int32)
    )
    mgr.target.layers = {0: "layer0"}
    mgr._async.placement = mgr.target
    mgr._async.announced = [0]
    mgr._async.stats = {"t_start": 0.0}
    worker.in_progress = False
    worker.error = RuntimeError("worker-boom")
    with pytest.raises(RuntimeError, match="worker-boom"):
        mgr.on_forward_pass_end(local_has_prefill=False)
    assert mgr._async.stats is None
    assert mgr._async.placement is None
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
       share one refcounted ``IOEngine`` (1 polling thread per rank, not 2),
       the entry lives while either is open and goes when both closed.
    """
    world_size = 4
    num_local = 2
    row_width = 8  # 32 bytes/row; max_mr_bytes=48 forces multi-MR + boundary straddling
    world = _FakeMoriIoWorld(has_fabric=False)

    with atom_without_aiter():
        from atom.model_ops import eplb

    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)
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

    shared: dict[int, tuple[bool, int, int]] = {}

    def _rdma(rank: int, weights: list[torch.Tensor], num_buffers: int):
        return eplb_comm.MoriIoRdmaEplbCommunicator(
            groups=_groups(group),
            rank=rank,
            world_size=world_size,
            template_layer=weights,
            expert_weights_of_layer={0: weights},
            num_buffers=num_buffers,
            mori_io_module=world,
            max_mr_bytes=48,
        )

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w_target = _make_weights(rank, 1.0)
        w_draft = _make_weights(rank, 5000.0)
        c_target = _rdma(rank, w_target, 2)
        c_draft = _rdma(rank, w_draft, 1)
        key = c_target._shared_engine_key
        try:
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
                num_logical_experts=world_size * num_local,
                communicator=c_target,
            )
            eplb.move_from_buffer(plan, c_target.owned_expert_buffers[1], w_target)
            for s in range(num_local):
                le = int(new_p2l[rank * num_local + s].item())
                assert torch.equal(w_target[0][s], expected_by_le[le][0])
                assert torch.equal(w_target[1][s], expected_by_le[le][1])
            both_open = eplb_comm._SHARED_RDMA_ENGINES[key].refcount
        finally:
            c_draft.close()
            after_draft = eplb_comm._SHARED_RDMA_ENGINES[key].refcount
            c_target.close()
        shared[rank] = (c_target._engine is None, both_open, after_draft)

    _run_ranks(world_size, _worker, timeout=10.0)
    # Exactly 1 IOEngine created per rank (shared across target + draft)
    assert len(world.engines) == world_size
    assert all(rec[1:] == (2, 1) for rec in shared.values())
    # Every registered MR respected max_mr_bytes=48 and was deregistered.
    assert world.registered and all(d.size <= 48 for d in world.registered)
    assert sorted(id(d) for d in world.deregistered) == sorted(
        id(d) for d in world.registered
    )
    # Shared engine pool cleaned up once all communicators closed
    assert not eplb_comm._SHARED_RDMA_ENGINES
