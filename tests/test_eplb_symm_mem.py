# SPDX-License-Identifier: MIT
# Unit tests for symmetric-memory / RDMA MoRI EPLB communicators & AsyncEplbWorker.

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from atom.model_ops import eplb_comm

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

    def all_reduce(self, tensor: torch.Tensor) -> None:
        with self._lock:
            self._reduce_buf.append(tensor.clone())
        self._barrier.wait()
        total = torch.stack(self._reduce_buf, dim=0).sum(dim=0)
        tensor.copy_(total)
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
        group.all_reduce(tensor)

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
        return (
            f"{self.key}|{self.ptr}|{self.size}|{int(self.has_fabric)}|{self.vpod}"
        ).encode()

    @classmethod
    def unpack(cls, raw: bytes) -> _FakeDesc:
        k, p, s, hf, vp = raw.decode().split("|")
        return cls(k, int(p), int(s), bool(int(hf)), int(vp))


@dataclass
class _FakeEngineDesc:
    key: str

    def pack(self) -> bytes:
        return self.key.encode()

    @classmethod
    def unpack(cls, raw: bytes) -> _FakeEngineDesc:
        return cls(raw.decode())


class _FakeMoriIoWorld:
    """In-process fake ``mori.io`` module supporting both FABRIC and RDMA."""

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
        self.read_calls: int = 0

    def fabric_alloc_tensor(self, nbytes: int, device: torch.device) -> torch.Tensor:
        buf = torch.zeros(nbytes, dtype=torch.uint8, device=device)
        with self._lock:
            self._buffers[buf.data_ptr()] = buf
        return buf

    def rdma_alloc_tensor(self, nbytes: int, device: torch.device) -> torch.Tensor:
        return self.fabric_alloc_tensor(nbytes, device)

    def register_external_tensor(self, tensor: torch.Tensor) -> None:
        with self._lock:
            self._buffers[tensor.data_ptr()] = tensor.view(torch.uint8).reshape(-1)

    @staticmethod
    def desc_fabric_info(packed: bytes) -> tuple[bool, int]:
        d = _FakeDesc.unpack(packed)
        return d.has_fabric, d.vpod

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
                    return _FakeStatus(ok=False, msg="injected fabric write failure")
                lbuf = world._buffers[self._local.ptr]
                rbuf = world._buffers[self._remote.ptr]
                for lo, ro, sz in zip(local_offsets, remote_offsets, sizes):
                    rbuf[ro : ro + sz].copy_(lbuf[lo : lo + sz])
                with world._lock:
                    world.write_calls += 1
                return _FakeStatus(ok=True)

            def batch_read(
                self,
                local_offsets: list[int],
                remote_offsets: list[int],
                sizes: list[int],
                uid: int,
            ) -> _FakeStatus:
                if world._fail_transfer:
                    return _FakeStatus(ok=False, msg="injected rdma read failure")
                lbuf = world._buffers[self._local.ptr]
                rbuf = world._buffers[self._remote.ptr]
                for lo, ro, sz in zip(local_offsets, remote_offsets, sizes):
                    lbuf[lo : lo + sz].copy_(rbuf[ro : ro + sz])
                with world._lock:
                    world.read_calls += 1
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
    """In-process fake ``mori.cco`` world exposing shared peer uint8 buffers."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(world_size)
        self._peer_tensors: list[torch.Tensor | None] = [None] * world_size

    def make_comm(self, rank: int):
        world = self

        class _Window:
            def get_peer_tensor(self, r: int) -> torch.Tensor:
                t = world._peer_tensors[r]
                assert t is not None
                return t

        class _AllocMem:
            def __init__(self, buf: torch.Tensor) -> None:
                self._buf = buf
                self.ptr = int(buf.data_ptr())
                self.size = int(buf.nbytes)

        class _Comm:
            def alloc_mem(self, nbytes: int) -> _AllocMem:
                buf = torch.zeros(nbytes, dtype=torch.uint8)
                with world._lock:
                    world._peer_tensors[rank] = buf
                return _AllocMem(buf)

            def register_window(self, ptr: int, size: int) -> _Window:
                assert ptr > 0 and size > 0
                world._barrier.wait()
                return _Window()

        return _Comm()


# ---------------------------------------------------------------------------
# Helper: run a 4-rank expert migration over any EplbCommunicator
# ---------------------------------------------------------------------------


def _run_multirank_migration(
    *,
    world_size: int,
    num_local: int,
    old_p2l: list[int],
    new_p2l: list[int],
    make_comm_fn,
    dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.uint8, torch.bfloat16),
) -> None:
    """Verify exact byte-for-byte expert weight movement across ``world_size``
    concurrent ranks, including local copies, remote transfers, free-riders,
    and unchanged slots."""
    num_logical = max(old_p2l) + 1
    # Unique ground-truth pattern per (logical_expert_id, tensor_idx).
    truth: dict[tuple[int, int], torch.Tensor] = {}
    shapes = [(16,), (32,), (8, 4)][: len(dtypes)]
    for eid in range(num_logical):
        for t_idx, (dt, sh) in enumerate(zip(dtypes, shapes)):
            base = (eid + 1) * 17 + t_idx * 3
            vals = (torch.arange(int(torch.tensor(sh).prod())) + base) % 127
            truth[(eid, t_idx)] = vals.to(dt).reshape(sh)

    # Initialize each rank's live layer-0 weights according to old_p2l.
    rank_weights: list[list[torch.Tensor]] = []
    for r in range(world_size):
        tensors = []
        for t_idx, (dt, sh) in enumerate(zip(dtypes, shapes)):
            w = torch.zeros((num_local, *sh), dtype=dt)
            for slot in range(num_local):
                eid = old_p2l[r * num_local + slot]
                w[slot].copy_(truth[(eid, t_idx)])
            tensors.append(w)
        rank_weights.append(tensors)

    # Compute global recv_rows_by_rank (identical on every rank).
    recv_rows_by_rank: list[dict[int, int]] = []
    for r in range(world_size):
        old_r = old_p2l[r * num_local : (r + 1) * num_local]
        new_r = new_p2l[r * num_local : (r + 1) * num_local]
        old_set = set(old_r)
        slots: dict[int, int] = {}
        for dst, eid in enumerate(new_r):
            if eid not in old_set and eid not in slots:
                slots[eid] = dst
        recv_rows_by_rank.append(slots)

    # Compute global senders & receivers per logical expert.
    holders: dict[int, list[tuple[int, int]]] = {}
    for gslot, eid in enumerate(old_p2l):
        r, s = divmod(gslot, num_local)
        if all(hr != r for hr, _ in holders.get(eid, [])):
            holders.setdefault(eid, []).append((r, s))

    rank_tls = threading.local()
    # Install fake distributed hooks once on main thread before spawning ranks.
    if hasattr(make_comm_fn, "install_dist"):
        make_comm_fn.install_dist(rank_tls)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        weights = rank_weights[rank]
        comm, recv_buf = make_comm_fn(rank, weights, rank_tls)
        old_r = old_p2l[rank * num_local : (rank + 1) * num_local]
        new_r = new_p2l[rank * num_local : (rank + 1) * num_local]

        # Local copies + plan.
        copy_plan: list[tuple[int, int]] = []
        primary_dst: dict[int, int] = {}
        recvs: list[tuple[int, int, int]] = []
        for dst, new_eid in enumerate(new_r):
            if old_r[dst] == new_eid:
                continue
            if new_eid in primary_dst:
                copy_plan.append((primary_dst[new_eid], dst))
                continue
            if new_eid in old_r:
                src = old_r.index(new_eid)
                for w, b in zip(weights, recv_buf):
                    b[dst].copy_(w[src])
                copy_plan.append((dst, dst))
                primary_dst[new_eid] = dst
                continue
            src_rank, _ = holders[new_eid][0]
            recvs.append((src_rank, new_eid, dst))
            copy_plan.append((dst, dst))
            primary_dst[new_eid] = dst

        sends: list[tuple[int, int, int]] = []
        for dst_r in range(world_size):
            for eid in recv_rows_by_rank[dst_r]:
                src_rank, src_slot = holders[eid][0]
                if src_rank == rank:
                    sends.append((dst_r, eid, src_slot))

        comm.set_transfer_context(
            layer_id=0,
            old_p2l_layer=old_p2l,
            recv_rows_by_rank=recv_rows_by_rank if comm.needs_recv_rows else None,
        )
        for dst_r, eid, src_slot in sends:
            comm.add_send([w[src_slot] for w in weights], dst_r, eid, src_slot)
        for src_r, eid, dst_slot in recvs:
            comm.add_recv([b[dst_slot] for b in recv_buf], src_r, eid, dst_slot)
        comm.execute()

        # Commit in-place (preserving live tensor addresses).
        orig_ptrs = [w.data_ptr() for w in weights]
        for src_slot, dst_slot in copy_plan:
            for b, w in zip(recv_buf, weights):
                w[dst_slot].copy_(b[src_slot])
        assert [w.data_ptr() for w in weights] == orig_ptrs

        # Verify every slot matches ground truth bit-for-bit.
        for slot, expected_eid in enumerate(new_r):
            for t_idx, w in enumerate(weights):
                assert torch.equal(
                    w[slot], truth[(expected_eid, t_idx)]
                ), f"rank={rank} slot={slot} t={t_idx} eid={expected_eid} mismatch"
        comm.close()

    _run_ranks(world_size, _worker)


# ---------------------------------------------------------------------------
# Tests: MoRIIO FABRIC (symm_mem), MoRIIO RDMA, MoRI CCO
# ---------------------------------------------------------------------------


def test_mori_io_fabric_symm_mem_multirank_end_to_end(monkeypatch):
    """4 ranks, 3 local slots/rank, mixed remote push + local swap + free-rider
    + unchanged slot across float32 / uint8 (packed FP4 proxy) / bfloat16."""
    world_size, num_local = 4, 3
    group = _FakeCpuGroup(world_size)
    mori_world = _FakeMoriIoWorld(has_fabric=True)
    # old: r0=[0,1,2], r1=[3,4,5], r2=[6,7,8], r3=[9,10,11]
    # new: r0=[9,9,0] (remote 9 + free-rider 9 + local swap 0),
    #      r1=[3,1,6] (unchanged 3 + remote 1 + remote 6),
    #      r2=[11,7,2] (remote 11 + unchanged 7 + remote 2),
    #      r3=[4,5,10] (remote 4,5 + local swap 10)
    old_p2l = list(range(12))
    new_p2l = [9, 9, 0, 3, 1, 6, 11, 7, 2, 4, 5, 10]

    def _make_comm(rank, weights, rank_tls):
        comm = eplb_comm.create_eplb_communicator(
            backend="mori_io_fabric",
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer={0: weights},
            mori_io_module=mori_world,
        )
        assert isinstance(comm, eplb_comm.MoriIoFabricEplbCommunicator)
        assert comm.owned_expert_buffer is not None
        return comm, comm.owned_expert_buffer

    _make_comm.install_dist = lambda tls: _install_fake_dist(monkeypatch, group, tls)

    _run_multirank_migration(
        world_size=world_size,
        num_local=num_local,
        old_p2l=old_p2l,
        new_p2l=new_p2l,
        make_comm_fn=_make_comm,
    )
    assert mori_world.write_calls > 0
    # Pre-write + post-write CPU barriers ran cleanly.
    assert group.barrier_count == 2


def test_mori_io_fabric_rejects_missing_fabric_handle(monkeypatch):
    group = _FakeCpuGroup(2)
    mori_world = _FakeMoriIoWorld(has_fabric=False)
    rank_tls = threading.local()
    rank_tls.rank = 0
    _install_fake_dist(monkeypatch, group, rank_tls)
    with pytest.raises(RuntimeError, match="no fabric handle"):
        eplb_comm.MoriIoFabricEplbCommunicator(
            cpu_group=group,
            rank=0,
            world_size=2,
            template_layer=[torch.zeros((2, 8), dtype=torch.float32)],
            mori_io_module=mori_world,
        )


def test_mori_io_rdma_multirank_staging_slab_write(monkeypatch):
    """4-rank RDMA sender-push over a single pre-registered staging slab
    (eager peer sessions created in __init__, pre+post CPU barriers)."""
    world_size, num_local = 4, 3
    group = _FakeCpuGroup(world_size)
    mori_world = _FakeMoriIoWorld(has_fabric=False)
    old_p2l = list(range(12))
    new_p2l = [9, 9, 0, 3, 1, 6, 11, 7, 2, 4, 5, 10]

    def _make_comm(rank, weights, rank_tls):
        comm = eplb_comm.create_eplb_communicator(
            backend="mori_io_rdma",
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer={0: weights},
            mori_io_module=mori_world,
        )
        assert isinstance(comm, eplb_comm.MoriIoRdmaEplbCommunicator)
        assert comm.owned_expert_buffer is not None
        assert len(comm._sessions) == world_size - 1
        return comm, comm.owned_expert_buffer

    _make_comm.install_dist = lambda tls: _install_fake_dist(monkeypatch, group, tls)

    _run_multirank_migration(
        world_size=world_size,
        num_local=num_local,
        old_p2l=old_p2l,
        new_p2l=new_p2l,
        make_comm_fn=_make_comm,
    )
    assert mori_world.write_calls > 0
    assert group.barrier_count == 2  # pre-write + post-write CPU barriers


def test_mori_cco_symm_mem_multirank_direct_peer_copy(monkeypatch):
    """4-rank intra-node MoRI CCO direct peer-buffer P2P copy."""
    world_size, num_local = 4, 3
    group = _FakeCpuGroup(world_size)
    cco_world = _FakeCcoWorld(world_size)
    old_p2l = list(range(12))
    new_p2l = [9, 9, 0, 3, 1, 6, 11, 7, 2, 4, 5, 10]

    def _make_comm(rank, weights, rank_tls):
        comm = eplb_comm.create_eplb_communicator(
            backend="mori_cco",
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer={0: weights},
            cco_comm=cco_world.make_comm(rank),
        )
        assert isinstance(comm, eplb_comm.MoriCcoSymmMemEplbCommunicator)
        assert comm.owned_expert_buffer is not None
        return comm, comm.owned_expert_buffer

    _make_comm.install_dist = lambda tls: _install_fake_dist(monkeypatch, group, tls)

    _run_multirank_migration(
        world_size=world_size,
        num_local=num_local,
        old_p2l=old_p2l,
        new_p2l=new_p2l,
        make_comm_fn=_make_comm,
    )
    assert group.barrier_count == 2  # pre-copy + post-copy CPU barriers


def test_mori_cco_standalone_init_and_destroy(monkeypatch):
    """Verify the default standalone ``mori.cco`` path (no borrowed comm):
    calls ``Communicator.get_unique_id()``, broadcasts over CPU group,
    initializes via ``Communicator.init(world, rank, uid, per_rank_vmm=...)``,
    runs ``barrier()``, and calls ``destroy()`` on ``close()``."""
    world_size = 2
    group = _FakeCpuGroup(world_size)
    cco_world = _FakeCcoWorld(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)

    seen: dict[int, dict[str, Any]] = {}

    class _FakeCcoModule:
        class Communicator:
            @staticmethod
            def get_unique_id() -> bytes:
                return b"fake-cco-uid-001"

            @staticmethod
            def init(ws: int, rank: int, uid: bytes, *, per_rank_vmm: int):
                inner = cco_world.make_comm(rank)
                rec = {
                    "ws": ws,
                    "uid": uid,
                    "per_rank_vmm": per_rank_vmm,
                    "barrier": 0,
                    "destroyed": 0,
                }
                seen[rank] = rec

                class _TrackedComm:
                    def alloc_mem(self, nbytes: int):
                        return inner.alloc_mem(nbytes)

                    def register_window(self, ptr: int, size: int):
                        return inner.register_window(ptr, size)

                    def barrier(self):
                        rec["barrier"] += 1

                    def destroy(self):
                        rec["destroyed"] += 1

                return _TrackedComm()

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        comm = eplb_comm.MoriCcoSymmMemEplbCommunicator(
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            template_layer=[torch.zeros((2, 8), dtype=torch.float32)],
            mori_cco_module=_FakeCcoModule,
        )
        comm.close()

    _run_ranks(world_size, _worker)
    for r in range(world_size):
        assert seen[r]["ws"] == world_size
        assert seen[r]["uid"] == b"fake-cco-uid-001"
        assert (
            seen[r]["per_rank_vmm"]
            == eplb_comm._CCO_ALLOC_GRANULARITY + eplb_comm._CCO_VMM_HEADROOM
        )
        assert seen[r]["barrier"] == 1
        assert seen[r]["destroyed"] == 1


@pytest.mark.parametrize(
    ("probe_consensus", "exc_cls"),
    [
        (False, RuntimeError),
        (True, eplb_comm._ProbeFallbackError),
    ],
)
def test_mori_cco_rejects_split_lsa_domain(monkeypatch, probe_consensus, exc_cls):
    """When ranks span multiple LSA domains (lsa_size < world_size, e.g.
    multi-node MI355X or cross-vPOD Helios), explicit mori_cco raises
    RuntimeError while probe_consensus=True raises _ProbeFallbackError."""
    world_size = 2
    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    monkeypatch.setattr(
        eplb_comm.socket, "gethostname", lambda: f"node-{rank_tls.rank}"
    )

    class _SplitLsaDevComm:
        flat_base = 0x10000000
        per_rank_size = 0x01000000
        lsa_rank = 0
        lsa_size = 1

        def __init__(self, closed_log: list[int]) -> None:
            self._closed_log = closed_log

        def close(self) -> None:
            self._closed_log.append(1)

    class _SplitLsaComm:
        def __init__(self, closed_log: list[int]) -> None:
            self._closed_log = closed_log

        def alloc_mem(self, nbytes: int):
            return SimpleNamespace(ptr=0x10000000, size=nbytes, close=lambda: None)

        def register_window(self, ptr: int, size: int):
            return SimpleNamespace(handle=1, close=lambda: None)

        def create_dev_comm(self):
            return _SplitLsaDevComm(self._closed_log)

        def barrier(self) -> None:
            pass

    errors: list[BaseException] = []
    closed_log: list[int] = []

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        try:
            eplb_comm.MoriCcoSymmMemEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=world_size,
                template_layer=[torch.zeros((2, 8))],
                cco_comm=_SplitLsaComm(closed_log),
                probe_consensus=probe_consensus,
            )
        except exc_cls as exc:
            errors.append(exc)

    _run_ranks(world_size, _worker)
    assert len(errors) == world_size
    assert all("lsa_size=1 < world_size=2" in str(e) for e in errors)
    assert len(closed_log) == world_size


# ---------------------------------------------------------------------------
# Tests: AsyncEplbWorker lockstep pipeline & error propagation
# ---------------------------------------------------------------------------


def test_async_eplb_worker_lockstep_multilayer_pipeline(monkeypatch):
    """2 ranks run a 3-layer async rebalance with isolated worker/main CPU
    groups, verifying lockstep layer-by-layer commit and clean drain."""
    world_size = 2
    worker_group = _FakeCpuGroup(world_size)
    main_group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    committed_by_rank: list[list[int]] = [[], []]
    _install_fake_dist(monkeypatch, main_group, rank_tls)

    class _DummyComm(eplb_comm.EplbCommunicator):
        def add_send(self, tensors, dst_rank, logical_expert_id, src_slot):
            pass

        def add_recv(self, tensors, src_rank, logical_expert_id, dst_slot):
            pass

        def execute(self):
            eplb_comm._cpu_barrier(worker_group)

    def _run_rank(rank: int) -> None:
        rank_tls.rank = rank
        comm = _DummyComm()
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"), communicator=comm
        )
        try:
            # Make rank 1 slower on layer 1 to exercise cross-rank consensus.
            def _transfer(layer_id, old_m, new_m, stream):
                if rank == 1 and layer_id == 1:
                    import time

                    time.sleep(0.02)
                comm.execute()
                return [(0, 0)]

            worker.submit(
                layer_ids=[0, 1, 2],
                old_meta="old",
                new_meta="new",
                transfer_fn=_transfer,
            )

            def _commit(pending: eplb_comm.PendingLayerCommit) -> None:
                committed_by_rank[rank].append(pending.layer_id)

            count = worker.drain(main_group, _commit, poll_interval_s=0.001)
            assert count == 3
            assert not worker.in_progress
        finally:
            worker.close()

    _run_ranks(world_size, _run_rank)
    assert committed_by_rank == [[0, 1, 2], [0, 1, 2]]


def test_async_eplb_worker_propagates_background_exception():
    class _BoomComm(eplb_comm.EplbCommunicator):
        def add_send(self, *args):
            pass

        def add_recv(self, *args):
            pass

        def execute(self):
            pass

    worker = eplb_comm.AsyncEplbWorker(
        device=torch.device("cpu"), communicator=_BoomComm()
    )
    try:

        def _fail(layer_id, old_m, new_m, stream):
            raise RuntimeError("injected transfer error")

        worker.submit(
            layer_ids=[0],
            old_meta="old",
            new_meta="new",
            transfer_fn=_fail,
        )
        with pytest.raises(RuntimeError, match="AsyncEplbWorker failed"):
            worker.drain(None)
    finally:
        worker.close()


# ---------------------------------------------------------------------------
# Tests: EPLBConfig validation
# ---------------------------------------------------------------------------


def test_mori_io_fabric_surfaces_transfer_failure(monkeypatch):
    """Non-succeeded MoRIIO TransferStatus raises RuntimeError instead of
    silently leaving stale bytes in recv_buffer."""
    world_size = 2
    group = _FakeCpuGroup(world_size)
    mori_world = _FakeMoriIoWorld(has_fabric=True, fail_transfer=True)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w = [torch.ones((2, 4), dtype=torch.float32)]
        comm = eplb_comm.MoriIoFabricEplbCommunicator(
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            template_layer=w,
            mori_io_module=mori_world,
        )
        comm.set_transfer_context(
            layer_id=0,
            old_p2l_layer=[0, 1, 2, 3],
            recv_rows_by_rank=[{2: 0}, {0: 0}],
        )
        if rank == 0:
            comm.add_send([w[0][0]], dst_rank=1, logical_expert_id=0, src_slot=0)
        else:
            comm.add_send([w[0][0]], dst_rank=0, logical_expert_id=2, src_slot=0)
        try:
            comm.execute()
        except RuntimeError as exc:
            errors.append(exc)
        finally:
            comm.close()

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(errors) == 2
    assert all("batch_write" in str(e) for e in errors)


def test_eplb_config_communicator_and_async_validation():
    from atom.config import EPLBConfig

    # Default stays backwards-compatible.
    default_cfg = EPLBConfig()
    assert default_cfg.communicator == "rccl"
    assert default_cfg.use_async is False

    # All MoRI communicators accept both sync and async.
    for comm in ("mori_io_fabric", "symm_mem", "mori_io_rdma", "mori_cco"):
        cfg = EPLBConfig.from_dict({"communicator": comm, "use_async": True})
        assert cfg.communicator == comm
        assert cfg.use_async is True

    # Async with RCCL is rejected.
    with pytest.raises(AssertionError, match="use_async=True"):
        EPLBConfig(communicator="rccl", use_async=True)

    # Unknown communicator is rejected.
    with pytest.raises(AssertionError, match="eplb.communicator"):
        EPLBConfig(communicator="bogus_backend")


def test_symm_mem_auto_selection_single_and_multinode(monkeypatch):
    """Verify ``communicator='symm_mem'`` auto-selection:
    - Single node: prefers ``mori_cco`` when available.
    - Multi-node with fabric handles: skips ``mori_cco``, picks ``mori_io_fabric``.
    - Multi-node without fabric handles: falls back to ``mori_io_rdma``.
    """
    world_size = 2

    def _run_case(
        *,
        host_fn,
        has_fabric: bool,
        with_cco: bool,
        expected_cls: type,
        cco_lsa_size: int | None = None,
        cco_dev_comm_fails: bool = False,
        fabric_alloc_returns_null: bool = False,
    ) -> int:
        group = _FakeCpuGroup(world_size)
        mori_world = _FakeMoriIoWorld(has_fabric=has_fabric)
        if fabric_alloc_returns_null:
            # Wrap mori_world without ``fabric_alloc_tensor`` so
            # ``_alloc_fabric_buffer`` exercises the real ``fabric_alloc()``
            # NULL path and clears sticky HIP errors.
            class _NullFabricWorld:
                def __getattr__(self, name: str) -> Any:
                    if name == "fabric_alloc_tensor":
                        raise AttributeError(name)
                    if name == "fabric_alloc":
                        return lambda _nbytes, _dev: 0
                    return getattr(mori_world, name)

            mori_io_arg: Any = _NullFabricWorld()
        else:
            mori_io_arg = mori_world
        cco_world = _FakeCcoWorld(world_size) if with_cco else None
        rank_tls = threading.local()
        _install_fake_dist(monkeypatch, group, rank_tls)
        monkeypatch.setattr(
            eplb_comm.socket,
            "gethostname",
            lambda: host_fn(rank_tls.rank),
        )
        monkeypatch.setattr(eplb_comm, "_get_local_ip", lambda: "127.0.0.1")
        hip_clears: list[int] = []
        monkeypatch.setattr(
            eplb_comm, "_clear_hip_last_error", lambda: hip_clears.append(1)
        )

        class _FakeCcoMod:
            class Communicator:
                @staticmethod
                def get_unique_id() -> bytes:
                    return b"uid-auto"

                @staticmethod
                def init(ws: int, rank: int, uid: bytes, *, per_rank_vmm: int):
                    assert cco_world is not None
                    inner = cco_world.make_comm(rank)

                    class _W:
                        def alloc_mem(self, nbytes: int):
                            if cco_lsa_size is not None or cco_dev_comm_fails:
                                return SimpleNamespace(
                                    ptr=0x10000000, size=nbytes, close=lambda: None
                                )
                            return inner.alloc_mem(nbytes)

                        def register_window(self, ptr: int, size: int):
                            if cco_lsa_size is not None or cco_dev_comm_fails:
                                return SimpleNamespace(handle=1, close=lambda: None)
                            return inner.register_window(ptr, size)

                        def create_dev_comm(self):
                            if cco_dev_comm_fails:
                                raise RuntimeError("ccoDevCommCreate failed: -1")
                            return SimpleNamespace(
                                flat_base=0x10000000,
                                per_rank_size=0x01000000,
                                lsa_rank=0,
                                lsa_size=cco_lsa_size
                                if cco_lsa_size is not None
                                else ws,
                                close=lambda: None,
                            )

                        def barrier(self):
                            pass

                        def destroy(self):
                            pass

                    return _W()

        chosen: list[Any] = [None] * world_size

        def _worker(rank: int) -> None:
            rank_tls.rank = rank
            w = [torch.zeros((2, 8), dtype=torch.float32)]
            comm = eplb_comm.create_eplb_communicator(
                backend="symm_mem",
                cpu_group=group,
                rank=rank,
                world_size=world_size,
                expert_weights_of_layer={0: w},
                mori_io_module=mori_io_arg,
                mori_cco_module=_FakeCcoMod if with_cco else None,
            )
            chosen[rank] = comm
            assert comm is not None
            comm.close()

        _run_ranks(world_size, _worker)
        for r in range(world_size):
            assert isinstance(chosen[r], expected_cls)
        return len(hip_clears)

    # 1. Single node + CCO available -> MoriCcoSymmMemEplbCommunicator
    _run_case(
        host_fn=lambda _r: "node-0",
        has_fabric=True,
        with_cco=True,
        expected_cls=eplb_comm.MoriCcoSymmMemEplbCommunicator,
    )
    # 2. Multi-node + unified LSA CCO (Helios same-vPOD) -> MoriCcoSymmMemEplbCommunicator
    _run_case(
        host_fn=lambda r: f"node-{r}",
        has_fabric=True,
        with_cco=True,
        expected_cls=eplb_comm.MoriCcoSymmMemEplbCommunicator,
    )
    # 3. Multi-node + split LSA CCO (lsa_size < world_size) + fabric -> MoriIoFabric
    _run_case(
        host_fn=lambda r: f"node-{r}",
        has_fabric=True,
        with_cco=True,
        cco_lsa_size=1,
        expected_cls=eplb_comm.MoriIoFabricEplbCommunicator,
    )
    # 4. Multi-node + CCO create_dev_comm fails + fabric_alloc returns NULL ->
    #    clears sticky HIP errors and falls back cleanly to MoriIoRdma
    clears = _run_case(
        host_fn=lambda r: f"node-{r}",
        has_fabric=False,
        with_cco=True,
        cco_dev_comm_fails=True,
        fabric_alloc_returns_null=True,
        expected_cls=eplb_comm.MoriIoRdmaEplbCommunicator,
    )
    assert clears >= world_size * 2


def test_async_eplb_worker_double_buffer_slow_consumer(monkeypatch):
    """Slow main-thread consumer with 2-slot ping-pong ring buffer:
    - Background pipelines layer 1 into slot 1 before layer 0 is committed.
    - Background blocks before overwriting slot 0 for layer 2 until layer 0
      has been committed (zero data corruption under slow consumer).
    """
    world_size = 2
    worker_group = _FakeCpuGroup(world_size)
    main_group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()

    def _all_reduce(tensor: torch.Tensor, op: Any = None, group: Any = None) -> None:
        assert group is not None
        group.all_reduce(tensor)

    def _barrier(group: Any = None) -> None:
        assert group is not None
        group.barrier()

    monkeypatch.setattr(torch.distributed, "all_reduce", _all_reduce)
    monkeypatch.setattr(torch.distributed, "barrier", _barrier)

    num_layers = 6
    events_by_rank: list[list[tuple[str, int, int]]] = [[] for _ in range(world_size)]
    committed_slots_by_rank: list[list[int]] = [[] for _ in range(world_size)]

    class _RingComm(eplb_comm.EplbCommunicator):
        def __init__(self) -> None:
            self._active_slot = 0
            self._slots = [
                [torch.full((2, 4), -1, dtype=torch.int32)] for _ in range(2)
            ]

        @property
        def num_recv_buffers(self) -> int:
            return 2

        @property
        def owned_expert_buffer(self) -> list[torch.Tensor]:
            return self._slots[0]

        @property
        def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
            return self._slots

        def add_send(self, *args):
            pass

        def add_recv(self, *args):
            pass

        def execute(self):
            pass

    def _run_rank(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm()
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"), communicator=comm
        )
        ev_lock = threading.Lock()
        try:

            def _transfer(layer_id, old_m, new_m, stream):
                rank_tls.rank = rank
                slot = comm.active_buffer_slot
                # Cross-rank pre-barrier mirrors real communicator fences.
                eplb_comm._cpu_barrier(worker_group)
                comm.owned_expert_buffers[slot][0].fill_(rank * 100 + layer_id)
                eplb_comm._cpu_barrier(worker_group)
                with ev_lock:
                    events_by_rank[rank].append(("prod", layer_id, slot))
                return [(0, 0), (1, 1)]

            worker.submit(
                layer_ids=list(range(num_layers)),
                old_meta="old",
                new_meta="new",
                transfer_fn=_transfer,
            )

            # Deliberately stall consumer so background fills both slots (0 & 1)
            # and must block before touching slot 0 for layer 2.
            time.sleep(0.05)

            def _commit(pending: eplb_comm.PendingLayerCommit) -> None:
                # Slow commit: verify slot contents remain untouched throughout.
                expected = rank * 100 + pending.layer_id
                buf = comm.owned_expert_buffers[pending.buffer_slot][0]
                assert torch.all(buf == expected), (
                    f"rank={rank} layer={pending.layer_id} slot={pending.buffer_slot} "
                    f"corrupted before commit: got {buf[0, 0].item()} != {expected}"
                )
                time.sleep(0.015)
                assert torch.all(buf == expected), (
                    f"rank={rank} layer={pending.layer_id} slot={pending.buffer_slot} "
                    f"overwritten DURING commit!"
                )
                with ev_lock:
                    events_by_rank[rank].append(
                        ("cons", pending.layer_id, pending.buffer_slot)
                    )
                committed_slots_by_rank[rank].append(pending.buffer_slot)

            count = worker.drain(main_group, _commit, poll_interval_s=0.001)
            assert count == num_layers
            assert not worker.in_progress
        finally:
            worker.close()

    _run_ranks(world_size, _run_rank)

    for r in range(world_size):
        assert committed_slots_by_rank[r] == [0, 1, 0, 1, 0, 1]
        evs = events_by_rank[r]
        # Layer 1 (slot 1) was produced BEFORE layer 0 (slot 0) was consumed!
        assert evs.index(("prod", 1, 1)) < evs.index(("cons", 0, 0))
        # Layer 2 (slot 0) was NOT produced until AFTER layer 0 (slot 0) was consumed!
        assert evs.index(("cons", 0, 0)) < evs.index(("prod", 2, 0))
        # Same backpressure invariant for every slot reuse.
        assert evs.index(("cons", 1, 1)) < evs.index(("prod", 3, 1))
        assert evs.index(("cons", 2, 0)) < evs.index(("prod", 4, 0))
        assert evs.index(("cons", 3, 1)) < evs.index(("prod", 5, 1))


def test_async_eplb_worker_double_buffer_fast_consumer_and_back_to_back(monkeypatch):
    """Fast main-thread consumer with asymmetric rank transfer speeds and
    back-to-back rebalances (odd then even layer counts)."""
    world_size = 2
    worker_group = _FakeCpuGroup(world_size)
    main_group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()

    def _all_reduce(tensor: torch.Tensor, op: Any = None, group: Any = None) -> None:
        assert group is not None
        group.all_reduce(tensor)

    def _barrier(group: Any = None) -> None:
        assert group is not None
        group.barrier()

    monkeypatch.setattr(torch.distributed, "all_reduce", _all_reduce)
    monkeypatch.setattr(torch.distributed, "barrier", _barrier)

    committed_by_rank: list[list[tuple[int, int, int]]] = [
        [] for _ in range(world_size)
    ]
    empty_polls_by_rank: list[int] = [0] * world_size

    class _RingComm(eplb_comm.EplbCommunicator):
        def __init__(self) -> None:
            self._active_slot = 0
            self._slots = [
                [torch.full((2, 4), -1, dtype=torch.int32)] for _ in range(2)
            ]

        @property
        def num_recv_buffers(self) -> int:
            return 2

        @property
        def owned_expert_buffer(self) -> list[torch.Tensor]:
            return self._slots[0]

        @property
        def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
            return self._slots

        def add_send(self, *args):
            pass

        def add_recv(self, *args):
            pass

        def execute(self):
            pass

    def _run_rank(rank: int) -> None:
        rank_tls.rank = rank
        comm = _RingComm()
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"), communicator=comm
        )
        try:
            for reb_idx, layer_ids in enumerate(([0, 1, 2, 3, 4], [0, 1, 2, 3])):

                def _transfer(layer_id, old_m, new_m, stream, _reb=reb_idx):
                    rank_tls.rank = rank
                    slot = comm.active_buffer_slot
                    # Skewed rank speeds: rank 1 is 5x slower than rank 0.
                    time.sleep(0.002 if rank == 0 else 0.010)
                    eplb_comm._cpu_barrier(worker_group)
                    comm.owned_expert_buffers[slot][0].fill_(
                        _reb * 1000 + rank * 100 + layer_id
                    )
                    eplb_comm._cpu_barrier(worker_group)
                    return [(0, 0), (1, 1)]

                worker.submit(
                    layer_ids=list(layer_ids),
                    old_meta="old",
                    new_meta="new",
                    transfer_fn=_transfer,
                )

                # Aggressive fast polling (many empty polls expected).
                def _commit(pending: eplb_comm.PendingLayerCommit, _reb=reb_idx):
                    expected = _reb * 1000 + rank * 100 + pending.layer_id
                    buf = comm.owned_expert_buffers[pending.buffer_slot][0]
                    assert torch.all(buf == expected)
                    committed_by_rank[rank].append(
                        (_reb, pending.layer_id, pending.buffer_slot)
                    )

                committed = 0
                while worker.in_progress or worker.error is not None:
                    if worker.try_consume_ready(main_group, _commit):
                        committed += 1
                    else:
                        empty_polls_by_rank[rank] += 1
                        time.sleep(0.0005)
                assert committed == len(layer_ids)
                assert not worker.in_progress
                # Extra idle poll after completion must be a safe no-op.
                assert not worker.try_consume_ready(main_group, _commit)
        finally:
            worker.close()

    _run_ranks(world_size, _run_rank)

    expected_seq = [
        (0, 0, 0),
        (0, 1, 1),
        (0, 2, 0),
        (0, 3, 1),
        (0, 4, 0),
        (1, 0, 0),
        (1, 1, 1),
        (1, 2, 0),
        (1, 3, 1),
    ]
    assert committed_by_rank == [expected_seq, expected_seq]
    assert all(p > 0 for p in empty_polls_by_rank)


@pytest.mark.parametrize("backend", ("mori_cco", "mori_io_fabric", "mori_io_rdma"))
def test_mori_backends_double_buffer_slot_isolation(monkeypatch, backend):
    """Verify all three MoRI communicators isolate ring-buffer slots 0 and 1 so
    writing layer B into slot 1 never disturbs uncommitted layer A in slot 0."""
    world_size = 2
    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    mori_world = _FakeMoriIoWorld(has_fabric=True)
    cco_world = _FakeCcoWorld(world_size)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        # Two layers with distinct values per (layer, rank, slot).
        w0 = [
            torch.tensor(
                [[rank * 10 + 1, rank * 10 + 2], [rank * 10 + 3, rank * 10 + 4]],
                dtype=torch.float32,
            )
        ]
        w1 = [
            torch.tensor(
                [
                    [rank * 10 + 51, rank * 10 + 52],
                    [rank * 10 + 53, rank * 10 + 54],
                ],
                dtype=torch.float32,
            )
        ]
        weights_by_layer = {0: w0, 1: w1}
        for w in (w0[0], w1[0]):
            mori_world.register_external_tensor(w)

        if backend == "mori_cco":
            comm = eplb_comm.MoriCcoSymmMemEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=world_size,
                template_layer=w0,
                num_buffers=2,
                cco_comm=cco_world.make_comm(rank),
            )
            slots = comm.owned_expert_buffers
        elif backend == "mori_io_fabric":
            comm = eplb_comm.MoriIoFabricEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=world_size,
                template_layer=w0,
                num_buffers=2,
                mori_io_module=mori_world,
            )
            slots = comm.owned_expert_buffers
        else:
            comm = eplb_comm.MoriIoRdmaEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=world_size,
                template_layer=w0,
                expert_weights_of_layer=weights_by_layer,
                num_buffers=2,
                mori_io_module=mori_world,
            )
            slots = comm.owned_expert_buffers

        assert comm.num_recv_buffers == 2
        peer = 1 - rank

        # Transfer layer 0 into slot 0 (rank 0 <-> rank 1 swap slot 0).
        comm.set_buffer_slot(0)
        comm.set_transfer_context(
            layer_id=0,
            old_p2l_layer=[0, 1, 2, 3],
            recv_rows_by_rank=[{2: 0}, {0: 0}],
        )
        comm.add_send([w0[0][0]], peer, rank * 2, 0)
        comm.add_recv([slots[0][0][0]], peer, peer * 2, 0)
        comm.execute()

        # Immediately transfer layer 1 into slot 1 BEFORE reading slot 0!
        comm.set_buffer_slot(1)
        comm.set_transfer_context(
            layer_id=1,
            old_p2l_layer=[0, 1, 2, 3],
            recv_rows_by_rank=[{2: 0}, {0: 0}],
        )
        comm.add_send([w1[0][0]], peer, rank * 2, 0)
        comm.add_recv([slots[1][0][0]], peer, peer * 2, 0)
        comm.execute()

        # Both slots must hold exact isolated data for their respective layers.
        exp0 = torch.tensor([peer * 10 + 1, peer * 10 + 2], dtype=torch.float32)
        exp1 = torch.tensor([peer * 10 + 51, peer * 10 + 52], dtype=torch.float32)
        assert torch.equal(slots[0][0][0], exp0), f"{backend} slot0 mismatch"
        assert torch.equal(slots[1][0][0], exp1), f"{backend} slot1 mismatch"
        comm.close()

    _run_ranks(world_size, _worker)


def test_coalesce_ptr_copies():
    ops = [
        (1064, 2064, 64),
        (1000, 2000, 64),  # contiguous before (1064, 2064)
        (1128, 2128, 0),  # zero-byte drop
        (1128, 2128, 32),  # contiguous after
        (5000, 2160, 16),  # dst contiguous, src NOT contiguous -> separate
        (5016, 2200, 16),  # src contiguous, dst NOT contiguous -> separate
    ]
    assert eplb_comm._coalesce_ptr_copies(ops) == [
        (1000, 2000, 160),
        (5000, 2160, 16),
        (5016, 2200, 16),
    ]
    assert eplb_comm._coalesce_ptr_copies([]) == []


def test_auto_select_single_rank_local_failure_no_deadlock(monkeypatch):
    """Single-rank local failures during ``symm_mem`` probing never deadlock:
    - Rank 1 fails ``mori_cco`` ``alloc_mem`` (rank 0 succeeds) -> both ranks
      agree BEFORE ``register_window``, destroy their CCO comms, and fall back.
    - Rank 0 fails ``mori_io_fabric`` locally (rank 1 succeeds) -> both ranks
      agree BEFORE ``all_gather_object`` and fall back to ``mori_io_rdma``.
    """
    world_size = 2
    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    monkeypatch.setattr(eplb_comm.socket, "gethostname", lambda: "node-0")
    monkeypatch.setattr(eplb_comm, "_get_local_ip", lambda: "127.0.0.1")

    cco_world = _FakeCcoWorld(world_size)
    cco_destroyed = [0, 0]
    cco_register_calls = [0, 0]

    class _PartialFailCcoMod:
        class Communicator:
            @staticmethod
            def get_unique_id() -> bytes:
                return b"uid-partial"

            @staticmethod
            def init(ws: int, rank: int, uid: bytes, *, per_rank_vmm: int):
                inner = cco_world.make_comm(rank)

                class _W:
                    def alloc_mem(self, nbytes: int):
                        if rank == 1:
                            raise RuntimeError("rank 1 OOM in alloc_mem")
                        return inner.alloc_mem(nbytes)

                    def register_window(self, ptr: int, size: int):
                        cco_register_calls[rank] += 1
                        return inner.register_window(ptr, size)

                    def barrier(self):
                        pass

                    def destroy(self):
                        cco_destroyed[rank] += 1

                return _W()

    class _PartialFailMoriIo(_FakeMoriIoWorld):
        def fabric_alloc_tensor(self, nbytes: int, device: torch.device):
            if rank_tls.rank == 0:
                raise RuntimeError("rank 0 fabric_alloc failed")
            return super().fabric_alloc_tensor(nbytes, device)

        def rdma_alloc_tensor(self, nbytes: int, device: torch.device):
            return _FakeMoriIoWorld.fabric_alloc_tensor(self, nbytes, device)

    mori_world = _PartialFailMoriIo(has_fabric=True)
    chosen: list[Any] = [None, None]

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w = [torch.zeros((2, 8), dtype=torch.float32)]
        comm = eplb_comm.create_eplb_communicator(
            backend="symm_mem",
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer={0: w},
            mori_io_module=mori_world,
            mori_cco_module=_PartialFailCcoMod,
        )
        chosen[rank] = comm
        assert comm is not None
        comm.close()

    _run_ranks(world_size, _worker, timeout=5.0, timeout_msg="auto-select deadlocked!")
    assert cco_register_calls == [0, 0]  # stopped before collective register_window
    assert cco_destroyed == [1, 1]  # both ranks destroyed their CCO comm cleanly
    assert all(isinstance(c, eplb_comm.MoriIoRdmaEplbCommunicator) for c in chosen)


def test_async_worker_single_rank_error_keeps_lockstep(monkeypatch):
    """If one rank's background transfer raises, ``_in_progress`` stays True on
    that rank until every rank observes the error in lockstep via
    ``_all_ranks_ready`` and clears ``_in_progress`` together."""
    world_size = 2
    # Bounded timeout mirrors production _eplb_worker_cpu_group so rank 0's
    # worker unparks from the next layer's cancel all_reduce once rank 1 fails.
    worker_group = _FakeCpuGroup(world_size, timeout=0.2)
    main_group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, main_group, rank_tls)

    class _DummyComm(eplb_comm.EplbCommunicator):
        def add_send(self, *args):
            pass

        def add_recv(self, *args):
            pass

        def execute(self):
            pass

    seen_errors: list[BaseException | None] = [None, None]
    in_progress_after: list[bool] = [True, True]
    worker_error_after: list[BaseException | None] = [None, None]
    alive_after_close: list[bool] = [True, True]

    def _run_rank(rank: int) -> None:
        rank_tls.rank = rank
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            communicator=_DummyComm(),
            worker_cpu_group=worker_group,
        )
        try:

            def _transfer(layer_id, old_m, new_m, stream):
                if rank == 1:
                    raise RuntimeError("rank 1 injected transfer failure")
                time.sleep(0.02)
                return [(0, 0)]

            worker.submit(
                layer_ids=[0, 1],
                old_meta="old",
                new_meta="new",
                transfer_fn=_transfer,
            )
            # Wait briefly so rank 1's worker fails before rank 0 polls.
            time.sleep(0.01)
            if rank == 1:
                assert worker.error is not None
                assert worker.in_progress is True
            try:
                worker.drain(main_group, lambda _p: None, poll_interval_s=0.001)
            except RuntimeError as exc:
                seen_errors[rank] = exc
            in_progress_after[rank] = worker.in_progress
            worker_error_after[rank] = worker.error
        finally:
            worker.close()
            alive_after_close[rank] = worker.is_alive

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert all(not t.is_alive() for t in threads)
    assert all(e is not None and "at least one EP rank" in str(e) for e in seen_errors)
    assert in_progress_after == [False, False]
    # Every rank (including healthy peer rank 0) must latch a terminal error so
    # subsequent polls stay in lockstep instead of hanging on main_cpu_group.
    assert all(e is not None for e in worker_error_after)
    assert alive_after_close == [False, False]


def test_async_worker_lockstep_cancel_skips_remaining_layers(monkeypatch):
    """``drain(main_group, commit_fn=None)`` cancels in lockstep on
    ``worker_cpu_group`` so reset/restore does not transfer all remaining
    layers."""
    world_size = 2
    worker_group = _FakeCpuGroup(world_size)
    main_group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, main_group, rank_tls)

    class _RingComm(eplb_comm.EplbCommunicator):
        @property
        def num_recv_buffers(self) -> int:
            return 2

        def add_send(self, *args):
            pass

        def add_recv(self, *args):
            pass

        def execute(self):
            pass

    transferred: list[list[int]] = [[], []]

    def _run_rank(rank: int) -> None:
        rank_tls.rank = rank
        worker = eplb_comm.AsyncEplbWorker(
            device=torch.device("cpu"),
            communicator=_RingComm(),
            worker_cpu_group=worker_group,
        )
        try:

            def _transfer(layer_id, old_m, new_m, stream):
                eplb_comm._cpu_barrier(worker_group)
                transferred[rank].append(layer_id)
                time.sleep(0.01)
                eplb_comm._cpu_barrier(worker_group)
                return [(0, 0)]

            worker.submit(
                layer_ids=list(range(10)),
                old_meta="old",
                new_meta="new",
                transfer_fn=_transfer,
            )
            # Commit layer 0, then cancel remaining layers in lockstep.
            while not worker.try_consume_ready(main_group, lambda _p: None):
                time.sleep(0.001)
            worker.drain(main_group, commit_fn=None, cancel=True, poll_interval_s=0.001)
            assert not worker.in_progress
        finally:
            worker.close()

    _run_ranks(world_size, _run_rank, timeout=5.0, timeout_msg="cancel deadlocked!")
    # Both ranks cancelled at the exact same layer and skipped most of the 10 layers.
    assert transferred[0] == transferred[1]
    assert len(transferred[0]) <= 3


def test_eplb_manager_async_move_listener_symmetry_and_close(monkeypatch):
    """Drive the real ``EPLBManager._migrate()`` async path on CPU (using
    ``atom_without_aiter``) and verify move-listener before/after symmetry
    across normal completion, discard/cancel, worker error, and ``close()``."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        eplb_mod = load("atom.model_ops.eplb")
        eplb_comm_mod = load("atom.model_ops.eplb_comm")

        events: list[tuple[str, list[int]]] = []
        comm_closed = [0]
        fail_next = [False]

        class _FakeComm(eplb_comm_mod.EplbCommunicator):
            def __init__(self, weights_template: list[torch.Tensor]) -> None:
                self._slots = [
                    [torch.zeros_like(w) for w in weights_template] for _ in range(2)
                ]

            @property
            def num_recv_buffers(self) -> int:
                return 2

            @property
            def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
                return self._slots

            def add_send(self, *args):
                pass

            def add_recv(self, *args):
                pass

            def execute(self):
                if fail_next[0]:
                    raise RuntimeError("injected communicator execute error")

            def close(self):
                comm_closed[0] += 1

        def _make_manager():
            monitor = eplb_mod.ExpertLoadMonitor(enabled=True, window_size=4)
            mgr = eplb_mod.EPLBManager(
                enabled=True,
                monitor=monitor,
                rebalance_interval=4,
                rebalance_min_balancedness=0.5,
                rebalance_balancedness_agg="min",
                communicator="mori_cco",
                use_async=True,
            )
            mgr.live_metadata = eplb_mod.ExpertLocationMetadata.from_trivial(
                num_layers=2,
                num_logical_experts=4,
                num_physical_experts=4,
                ep_size=1,
                ep_rank=0,
                device=torch.device("cpu"),
            )
            mgr._moe_layers = {0: object(), 1: object()}
            w0 = [torch.arange(16, dtype=torch.float32).reshape(4, 4)]
            w1 = [torch.arange(16, 32, dtype=torch.float32).reshape(4, 4)]
            mgr._expert_weights_of_layer = {0: w0, 1: w1}
            comm = _FakeComm(w0)
            mgr._communicator = comm
            mgr._temp_buffer_slots = comm.owned_expert_buffers
            mgr._reusable_temp_buffers = comm.owned_expert_buffers[0]
            mgr._async_worker = eplb_comm_mod.AsyncEplbWorker(
                device=torch.device("cpu"),
                communicator=comm,
                worker_cpu_group=None,
            )
            mgr._dp_is_migration_group = True
            mgr.add_move_listener(
                lambda layers: events.append(("before", sorted(layers))),
                lambda layers, rows, init: events.append(("after", sorted(layers))),
            )
            return mgr

        def _meta_with(mgr, row: list[int]):
            p2l = torch.tensor([row, row], dtype=torch.int32)
            inv = [row.index(e) for e in range(len(row))]
            l2p = torch.tensor(
                [[[i] for i in inv], [[i] for i in inv]], dtype=torch.int32
            )
            logcnt = torch.ones((2, len(row)), dtype=torch.int32)
            return mgr._new_metadata(p2l, l2p, logcnt)

        # Case 1: real _migrate() -> normal async completion via on_forward_pass_end().
        mgr = _make_manager()
        try:
            for _ in mgr._migrate(
                _meta_with(mgr, [3, 2, 1, 0]), [0, 1], rearrange_ms=0.0
            ):
                pass
            assert events == [("before", [0, 1])]
            while mgr._async_worker.in_progress:
                mgr.on_forward_pass_end(
                    local_has_prefill=False, dp_any_has_prefill=False
                )
                time.sleep(0.001)
            assert events == [("before", [0, 1]), ("after", [0, 1])]
            assert mgr.live_metadata.physical_to_logical_map[0].tolist() == [3, 2, 1, 0]

            # Case 2: real _migrate() -> discard via _drain_async_discard() emits after().
            events.clear()
            for _ in mgr._migrate(
                _meta_with(mgr, [0, 1, 2, 3]), [0, 1], rearrange_ms=0.0
            ):
                pass
            assert events == [("before", [0, 1])]
            mgr._drain_async_discard()
            assert events == [("before", [0, 1]), ("after", [0, 1])]

            # Case 3: real _migrate() -> background error via on_forward_pass_end()
            # emits after() and propagates RuntimeError.
            events.clear()
            fail_next[0] = True
            for _ in mgr._migrate(
                _meta_with(mgr, [1, 0, 3, 2]), [0, 1], rearrange_ms=0.0
            ):
                pass
            assert events == [("before", [0, 1])]
            with pytest.raises(RuntimeError, match="AsyncEplbWorker failed"):
                while (
                    mgr._async_worker.in_progress or mgr._async_worker.error is not None
                ):
                    mgr.on_forward_pass_end(
                        local_has_prefill=False, dp_any_has_prefill=False
                    )
                    time.sleep(0.001)
            assert events == [("before", [0, 1]), ("after", [0, 1])]
        finally:
            fail_next[0] = False
            mgr.close()
        assert comm_closed[0] == 1
        assert mgr._async_worker is None
        assert mgr._communicator is None

        # Case 4: close() during an open announcement stops worker and emits after().
        events.clear()
        mgr2 = _make_manager()
        for _ in mgr2._migrate(
            _meta_with(mgr2, [3, 2, 1, 0]), [0, 1], rearrange_ms=0.0
        ):
            pass
        assert events == [("before", [0, 1])]
        mgr2.close()
        assert events == [("before", [0, 1]), ("after", [0, 1])]
        assert comm_closed[0] == 2


def test_async_worker_close_waits_and_guards_comm_teardown():
    """``AsyncEplbWorker.close()`` waits for the background thread and raises
    ``TimeoutError`` if still alive; ``EPLBManager.close()`` refuses to close
    the communicator while the worker thread is still running."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        eplb_mod = load("atom.model_ops.eplb")
        eplb_comm_mod = load("atom.model_ops.eplb_comm")

        entered = threading.Event()
        release = threading.Event()
        comm_closed = [0]

        class _BlockingComm(eplb_comm_mod.EplbCommunicator):
            def __init__(self, template: list[torch.Tensor]) -> None:
                self._slots = [
                    [torch.zeros_like(w) for w in template] for _ in range(2)
                ]

            @property
            def num_recv_buffers(self) -> int:
                return 2

            @property
            def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
                return self._slots

            def add_send(self, *args):
                pass

            def add_recv(self, *args):
                pass

            def execute(self):
                entered.set()
                release.wait(timeout=5.0)

            def close(self):
                comm_closed[0] += 1

        monitor = eplb_mod.ExpertLoadMonitor(enabled=True, window_size=4)
        mgr = eplb_mod.EPLBManager(
            enabled=True,
            monitor=monitor,
            rebalance_interval=4,
            rebalance_min_balancedness=0.5,
            rebalance_balancedness_agg="min",
            communicator="mori_cco",
            use_async=True,
        )
        mgr.live_metadata = eplb_mod.ExpertLocationMetadata.from_trivial(
            num_layers=1,
            num_logical_experts=4,
            num_physical_experts=4,
            ep_size=1,
            ep_rank=0,
            device=torch.device("cpu"),
        )
        mgr._moe_layers = {0: object()}
        w0 = [torch.arange(16, dtype=torch.float32).reshape(4, 4)]
        mgr._expert_weights_of_layer = {0: w0}
        comm = _BlockingComm(w0)
        mgr._communicator = comm
        mgr._temp_buffer_slots = comm.owned_expert_buffers
        mgr._reusable_temp_buffers = comm.owned_expert_buffers[0]
        worker = eplb_comm_mod.AsyncEplbWorker(
            device=torch.device("cpu"),
            communicator=comm,
            worker_cpu_group=None,
        )
        mgr._async_worker = worker

        def _blocked_transfer(layer_id, old_m, new_m, stream):
            comm.execute()
            return [(0, 0)]

        worker.submit(
            layer_ids=[0],
            old_meta="old",
            new_meta="new",
            transfer_fn=_blocked_transfer,
        )
        assert entered.wait(timeout=2.0)

        # Finite timeout while worker is still parked must raise and NOT tear
        # down the communicator underneath the live thread.
        with pytest.raises(TimeoutError, match="still alive"):
            mgr.close(timeout=0.05)
        assert worker.is_alive
        assert comm_closed[0] == 0
        assert mgr._communicator is comm
        assert mgr._async_worker is worker

        # Once the worker unblocks (e.g. peer barrier finishes or times out),
        # close() waits for thread exit and tears down comm safely.
        release.set()
        mgr.close()
        assert not worker.is_alive
        assert comm_closed[0] == 1
        assert mgr._communicator is None
        assert mgr._async_worker is None


def test_eplb_worker_cpu_group_created_with_timeout(monkeypatch):
    """``EPLBManager._maybe_initialize_runtime`` creates
    ``_eplb_worker_cpu_group`` with a bounded Gloo timeout so a failed peer
    cannot park healthy workers indefinitely."""
    import importlib
    from datetime import timedelta
    from types import SimpleNamespace

    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        eplb_mod = load("atom.model_ops.eplb")
        eplb_comm_mod = load("atom.model_ops.eplb_comm")
        ps = importlib.import_module("aiter.dist.parallel_state")

        new_group_calls: list[dict[str, Any]] = []

        def _fake_new_group(ranks=None, timeout=None, backend=None, **kwargs):
            tok = SimpleNamespace(ranks=ranks, timeout=timeout, backend=backend)
            new_group_calls.append(
                {"ranks": ranks, "timeout": timeout, "backend": backend, "group": tok}
            )
            return tok

        class _FakeLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer_id = 0
                self.use_ep = True
                self.global_num_experts = 4
                self.num_redundant_experts = 0
                self.ep_size = 2
                self.ep_rank = 0
                self.gathers_dp_rows = False
                self.quant_method = SimpleNamespace(places_experts=True)
                self.w13_weight = torch.zeros((2, 4), dtype=torch.float32)
                self.w2_weight = torch.zeros((2, 4), dtype=torch.float32)

        class _FakeModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer0 = _FakeLayer()

        class _DummyComm(eplb_comm_mod.EplbCommunicator):
            def add_send(self, *args):
                pass

            def add_recv(self, *args):
                pass

            def execute(self):
                pass

        fake_ep = SimpleNamespace(device_group="ep_pg", rank_in_group=0, world_size=2)
        monkeypatch.setattr(ps, "get_ep_group", lambda: fake_ep, raising=False)
        monkeypatch.setattr(ps, "get_dp_group", lambda: fake_ep, raising=False)
        monkeypatch.setattr(
            torch.distributed,
            "get_process_group_ranks",
            lambda _pg: [0, 1],
        )
        monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group)
        monkeypatch.setattr(
            eplb_mod,
            "create_eplb_communicator",
            lambda **_kw: _DummyComm(),
        )

        monitor = eplb_mod.ExpertLoadMonitor(enabled=True, window_size=4)
        mgr = eplb_mod.EPLBManager(
            enabled=True,
            monitor=monitor,
            rebalance_interval=4,
            rebalance_min_balancedness=0.5,
            rebalance_balancedness_agg="min",
            communicator="mori_cco",
            use_async=True,
        )
        try:
            mgr._maybe_initialize_runtime(SimpleNamespace(model=_FakeModel()))
            assert len(new_group_calls) == 2
            worker_call = new_group_calls[0]
            assert worker_call["backend"] == "gloo"
            assert isinstance(worker_call["timeout"], timedelta)
            assert timedelta(0) < worker_call["timeout"] <= timedelta(seconds=60)
            assert mgr._eplb_worker_cpu_group is worker_call["group"]
            assert mgr.monitor._load_cpu_group is mgr._eplb_main_cpu_group

            # Verify ExpertLoadMonitor.all_reduce_counts reduces on the Gloo
            # CPU group (never touching ep.device_group RCCL).
            reduced_groups: list[Any] = []

            def _fake_all_reduce(tensor, op=None, group=None):
                assert tensor.device.type == "cpu"
                assert tensor.dtype == torch.int64
                reduced_groups.append(group)
                tensor.mul_(2)

            monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
            out = mgr.monitor.all_reduce_counts(
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
            )
            assert reduced_groups == [mgr._eplb_main_cpu_group]
            assert out.dtype == torch.int64
            assert out.tolist() == [[2, 4, 6, 8]]

            # Decode steps skip RECORD when neither decode_stats nor a pass
            # observer (e.g. SwapPolicy) is active, while prefill, decode_stats,
            # and pass_observer all keep recording enabled.
            import atom.utils.forward_context as fc_mod

            mgr.monitor.initialize(
                num_layers=1, num_physical=4, device=torch.device("cpu")
            )
            fake_ctx = SimpleNamespace(context=SimpleNamespace(is_prefill=False))
            monkeypatch.setattr(fc_mod, "get_forward_context", lambda: fake_ctx)
            assert mgr.monitor.should_record_current_pass() is False
            fake_ctx.context.is_prefill = True
            assert mgr.monitor.should_record_current_pass() is True
            fake_ctx.context.is_prefill = False
            mgr.monitor.set_pass_observer(lambda *_a, **_kw: None)
            assert mgr.monitor.should_record_current_pass() is True
            mgr.monitor.set_pass_observer(None)
            mgr.monitor.count_all_steps = True
            assert mgr.monitor.should_record_current_pass() is True
        finally:
            mgr.close()


@pytest.mark.parametrize("fail_stage", ("desc_alloc", "triton_warmup"))
def test_auto_select_cco_phase1_desc_and_warmup_failure_falls_back(
    monkeypatch, fail_stage
):
    """A single-rank failure in CCO descriptor allocation or Triton P2P kernel
    warmup runs in Phase 1 (before any MoRI collective), agrees via consensus,
    clears desc buffers, and cleanly falls back to ``mori_io_fabric``."""
    world_size = 2
    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    monkeypatch.setattr(eplb_comm.socket, "gethostname", lambda: "node-0")
    monkeypatch.setattr(eplb_comm, "_get_local_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(eplb_comm, "_use_cco_p2p_kernel", lambda _dev: True)
    monkeypatch.setattr(eplb_comm, "_get_cco_p2p_copy_kernel", lambda: object())

    cco_init_calls = [0, 0]

    class _NeverReachedCcoMod:
        class Communicator:
            @staticmethod
            def get_unique_id() -> bytes:
                cco_init_calls[rank_tls.rank] += 1
                return b"should-not-run"

            @staticmethod
            def init(ws: int, rank: int, uid: bytes, *, per_rank_vmm: int):
                cco_init_calls[rank] += 1
                raise AssertionError(
                    "CCO collective init must not run after Phase 1 fail"
                )

    def _fake_alloc_desc(self, capacity: int) -> None:
        if fail_stage == "desc_alloc" and self._rank == 1:
            raise RuntimeError("rank 1 pinned desc alloc OOM")
        cap = max(64, int(capacity))
        self._desc_src_h = torch.empty((cap,), dtype=torch.int64)
        self._desc_dst_h = torch.empty((cap,), dtype=torch.int64)
        self._desc_sz_h = torch.empty((cap,), dtype=torch.int64)
        self._desc_src_d = torch.empty((cap,), dtype=torch.int64)
        self._desc_dst_d = torch.empty((cap,), dtype=torch.int64)
        self._desc_sz_d = torch.empty((cap,), dtype=torch.int64)

    def _fake_warmup(self, local_ptr: int) -> None:
        assert local_ptr > 0
        if fail_stage == "triton_warmup" and self._rank == 0:
            raise RuntimeError("rank 0 Triton JIT compile failure")

    monkeypatch.setattr(
        eplb_comm.MoriCcoSymmMemEplbCommunicator,
        "_alloc_desc_buffers",
        _fake_alloc_desc,
    )
    monkeypatch.setattr(
        eplb_comm.MoriCcoSymmMemEplbCommunicator,
        "_warmup_p2p_kernel",
        _fake_warmup,
    )

    mori_world = _FakeMoriIoWorld(has_fabric=True)
    chosen: list[Any] = [None, None]

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        w = [torch.zeros((2, 8), dtype=torch.float32)]
        comm = eplb_comm.create_eplb_communicator(
            backend="symm_mem",
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer={0: w},
            mori_io_module=mori_world,
            mori_cco_module=_NeverReachedCcoMod,
        )
        chosen[rank] = comm
        assert comm is not None
        comm.close()

    _run_ranks(
        world_size,
        _worker,
        timeout=5.0,
        timeout_msg=f"symm_mem deadlocked on Phase 1 {fail_stage} failure!",
    )
    assert cco_init_calls == [0, 0]
    assert all(isinstance(c, eplb_comm.MoriIoFabricEplbCommunicator) for c in chosen)


@pytest.mark.skipif(
    not torch.cuda.is_available() or eplb_comm._get_cco_p2p_copy_kernel() is None,
    reason="requires CUDA/ROCm GPU and Triton",
)
def test_cco_p2p_copy_kernel_gpu_launch(monkeypatch):
    """Actually compile and launch the batched Triton P2P copy kernel on GPU:
    1. Direct kernel launch covering multi-CTA aligned copies, aligned copies
       with 1..7 trailing bytes, tiny tail-only copies, unaligned byte copies,
       and 0-byte no-op copies with canary guard bytes.
    2. End-to-end ``MoriCcoSymmMemEplbCommunicator`` GPU path using a flat LSA
       ``DevCommHandle`` mock (Phase-1 warmup + ``_launch_p2p_kernel_copies``
       with contiguous & non-contiguous slices across 2 ring-buffer slots).
    """
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = eplb_comm._get_cco_p2p_copy_kernel()
    assert kernel is not None

    # --- Part 1: Direct kernel launch across all branches ---
    canary = 0xA5
    guard = 64
    cases = [
        # (src_misalign, dst_misalign, nbytes)
        (0, 0, 200_000),  # large aligned (> 16 CTAs * 1024 * 8 B)
        (0, 0, 8192 + 5),  # aligned with 5 trailing bytes
        (0, 0, 3),  # aligned tail-only (< 8 B)
        (1, 3, 4099),  # unaligned multi-chunk byte copy
        (0, 0, 0),  # zero-byte no-op (warmup shape)
    ]
    src_bufs: list[torch.Tensor] = []
    dst_bufs: list[torch.Tensor] = []
    expected_slices: list[tuple[int, int, torch.Tensor]] = []
    src_ptrs: list[int] = []
    dst_ptrs: list[int] = []
    sizes: list[int] = []

    for idx, (s_off, d_off, nbytes) in enumerate(cases):
        src = (
            (torch.arange(guard + s_off + nbytes + guard, device=device) + idx * 31 + 7)
            % 251
        ).to(torch.uint8)
        dst = torch.full(
            (guard + d_off + nbytes + guard,), canary, dtype=torch.uint8, device=device
        )
        s_start = guard + s_off
        d_start = guard + d_off
        src_bufs.append(src)
        dst_bufs.append(dst)
        expected_slices.append(
            (d_start, d_start + nbytes, src[s_start : s_start + nbytes])
        )
        src_ptrs.append(int(src.data_ptr()) + s_start)
        dst_ptrs.append(int(dst.data_ptr()) + d_start)
        sizes.append(nbytes)

    src_d = torch.tensor(src_ptrs, dtype=torch.int64, device=device)
    dst_d = torch.tensor(dst_ptrs, dtype=torch.int64, device=device)
    sz_d = torch.tensor(sizes, dtype=torch.int64, device=device)
    kernel[(eplb_comm._CCO_P2P_NUM_PROGRAMS,)](
        src_d,
        dst_d,
        sz_d,
        len(cases),
        BLOCK_ELEMS=eplb_comm._CCO_P2P_BLOCK_ELEMS,
    )
    torch.cuda.synchronize(device)

    for idx, (dst, (d_start, d_end, exp)) in enumerate(zip(dst_bufs, expected_slices)):
        assert torch.equal(dst[d_start:d_end], exp), f"case {idx} payload mismatch"
        assert torch.all(
            dst[:d_start] == canary
        ), f"case {idx} leading canary clobbered"
        assert torch.all(dst[d_end:] == canary), f"case {idx} trailing canary clobbered"

    # --- Part 2: MoriCcoSymmMemEplbCommunicator GPU execute() via Triton P2P ---
    world_size = 2
    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)

    w_template = [
        torch.zeros((2, 16), dtype=torch.float32, device=device),
        torch.zeros((2, 7), dtype=torch.uint8, device=device),
    ]
    _, layer_bytes = eplb_comm._compute_layer_slab_layout(w_template)
    total_bytes = 2 * layer_bytes
    per_rank_size = eplb_comm._round_up(total_bytes, 4096)
    flat_slab = torch.zeros(
        (world_size * per_rank_size,), dtype=torch.uint8, device=device
    )
    flat_base = int(flat_slab.data_ptr())
    barrier = threading.Barrier(world_size)

    from types import SimpleNamespace

    def _make_gpu_lsa_comm(rank: int):
        class _Comm:
            def alloc_mem(self, nbytes: int):
                assert nbytes >= total_bytes
                return SimpleNamespace(
                    ptr=flat_base + rank * per_rank_size,
                    size=total_bytes,
                )

            def register_window(self, ptr: int, size: int):
                barrier.wait()
                return object()

            def create_dev_comm(self):
                return SimpleNamespace(
                    flat_base=flat_base,
                    per_rank_size=per_rank_size,
                    lsa_rank=rank,
                    lsa_size=world_size,
                )

            def barrier(self):
                barrier.wait()

        return _Comm()

    def _gpu_rank(rank: int) -> None:
        rank_tls.rank = rank
        torch.cuda.set_device(device)
        peer = 1 - rank
        # Slot 0: contiguous; slot 1: non-contiguous transposed source view.
        w0 = [
            torch.full(
                (2, 16), float(rank * 10 + 1), dtype=torch.float32, device=device
            ),
            torch.full((2, 7), rank * 10 + 3, dtype=torch.uint8, device=device),
        ]
        w1_t = (
            torch.arange(32, dtype=torch.float32, device=device)
            .add(rank * 100)
            .reshape(16, 2)
            .transpose(0, 1)
        )
        assert not w1_t.is_contiguous()
        w1 = [
            w1_t,
            torch.full((2, 7), rank * 10 + 9, dtype=torch.uint8, device=device),
        ]

        comm = eplb_comm.MoriCcoSymmMemEplbCommunicator(
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            template_layer=w_template,
            num_buffers=2,
            cco_comm=_make_gpu_lsa_comm(rank),
        )
        try:
            assert comm._p2p_kernel is not None
            slots = comm.owned_expert_buffers

            # Layer 0 -> ring slot 0
            comm.set_buffer_slot(0)
            comm.set_transfer_context(
                layer_id=0,
                old_p2l_layer=[0, 1, 2, 3],
                recv_rows_by_rank=[{2: 0}, {0: 0}],
            )
            comm.add_send([w0[0][0], w0[1][0]], peer, rank * 2, 0)
            comm.execute()

            # Layer 1 (non-contiguous source) -> ring slot 1
            comm.set_buffer_slot(1)
            comm.set_transfer_context(
                layer_id=1,
                old_p2l_layer=[0, 1, 2, 3],
                recv_rows_by_rank=[{2: 1}, {0: 1}],
            )
            comm.add_send([w1[0][1], w1[1][1]], peer, rank * 2, 1)
            comm.execute()

            exp0_f = torch.full(
                (16,), float(peer * 10 + 1), dtype=torch.float32, device=device
            )
            exp0_u = torch.full((7,), peer * 10 + 3, dtype=torch.uint8, device=device)
            exp1_f = (
                torch.arange(32, dtype=torch.float32, device=device)
                .add(peer * 100)
                .reshape(16, 2)
                .transpose(0, 1)[1]
                .contiguous()
            )
            exp1_u = torch.full((7,), peer * 10 + 9, dtype=torch.uint8, device=device)
            assert torch.equal(slots[0][0][0], exp0_f)
            assert torch.equal(slots[0][1][0], exp0_u)
            assert torch.equal(slots[1][0][1], exp1_f)
            assert torch.equal(slots[1][1][1], exp1_u)
        finally:
            comm.close()

    _run_ranks(
        world_size, _gpu_rank, timeout=15.0, timeout_msg="GPU CCO P2P test deadlocked!"
    )
