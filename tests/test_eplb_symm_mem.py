# SPDX-License-Identifier: MIT
# Unit tests for symmetric-memory / RDMA MoRI EPLB communicators & AsyncEplbWorker.

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from atom.model_ops import eplb_comm

# ---------------------------------------------------------------------------
# In-process multi-rank fake distributed & fake MoRIIO / MoRI CCO harnesses
# ---------------------------------------------------------------------------


class _FakeCpuGroup:
    """Thread-safe in-process simulation of a Gloo CPU process group."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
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

    errors: list[BaseException] = []
    rank_tls = threading.local()
    # Install fake distributed hooks once on main thread before spawning ranks.
    if hasattr(make_comm_fn, "install_dist"):
        make_comm_fn.install_dist(rank_tls)

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        try:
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
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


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


def test_mori_io_rdma_multirank_zero_copy_read(monkeypatch):
    """4-rank zero-copy receiver-initiated RDMA READ + post-read CPU barrier."""
    world_size, num_local = 4, 3
    group = _FakeCpuGroup(world_size)
    mori_world = _FakeMoriIoWorld(has_fabric=False)
    old_p2l = list(range(12))
    new_p2l = [9, 9, 0, 3, 1, 6, 11, 7, 2, 4, 5, 10]

    def _make_comm(rank, weights, rank_tls):
        recv_buf = [torch.zeros_like(w) for w in weights]
        for t in weights + recv_buf:
            mori_world.register_external_tensor(t)
        comm = eplb_comm.create_eplb_communicator(
            backend="mori_io_rdma",
            cpu_group=group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer={0: weights},
            recv_buffer=recv_buf,
            mori_io_module=mori_world,
        )
        assert isinstance(comm, eplb_comm.MoriIoRdmaEplbCommunicator)
        assert comm.owned_expert_buffer is None
        return comm, recv_buf

    _make_comm.install_dist = lambda tls: _install_fake_dist(monkeypatch, group, tls)

    _run_multirank_migration(
        world_size=world_size,
        num_local=num_local,
        old_p2l=old_p2l,
        new_p2l=new_p2l,
        make_comm_fn=_make_comm,
    )
    assert mori_world.read_calls > 0
    assert group.barrier_count == 1  # post-read CPU barrier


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
    errors: list[BaseException] = []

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
        try:
            comm = eplb_comm.MoriCcoSymmMemEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=world_size,
                template_layer=[torch.zeros((2, 8), dtype=torch.float32)],
                mori_cco_module=_FakeCcoModule,
            )
            comm.close()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    for r in range(world_size):
        assert seen[r]["ws"] == world_size
        assert seen[r]["uid"] == b"fake-cco-uid-001"
        assert seen[r]["per_rank_vmm"] == eplb_comm._CCO_ALLOC_GRANULARITY
        assert seen[r]["barrier"] == 1
        assert seen[r]["destroyed"] == 1


def test_mori_cco_rejects_multinode(monkeypatch):
    world_size = 2
    group = _FakeCpuGroup(world_size)
    cco_world = _FakeCcoWorld(world_size)
    errors: list[BaseException] = []
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, group, rank_tls)
    monkeypatch.setattr(
        eplb_comm.socket, "gethostname", lambda: f"node-{rank_tls.rank}"
    )

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        try:
            eplb_comm.MoriCcoSymmMemEplbCommunicator(
                cpu_group=group,
                rank=rank,
                world_size=world_size,
                template_layer=[torch.zeros((2, 8))],
                cco_comm=cco_world.make_comm(rank),
            )
        except ValueError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(errors) == 2
    assert all("one node" in str(e) for e in errors)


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
    errors: list[BaseException] = []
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
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            worker.close()

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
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
    try:
        from atom.config import EPLBConfig
    except ImportError as exc:
        # On Windows host (no multiprocessing.context.ForkContext), load the
        # EPLBConfig class source directly from atom/config.py so validation
        # logic is still exercised.
        import ast
        from dataclasses import dataclass, fields
        from pathlib import Path

        src = (Path(__file__).resolve().parents[1] / "atom" / "config.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(src)
        ns: dict[str, Any] = {"dataclass": dataclass, "fields": fields}
        for node in tree.body:
            is_comm_const = isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "EPLB_COMMUNICATORS"
                for t in node.targets
            )
            is_eplb_cls = isinstance(node, ast.ClassDef) and node.name == "EPLBConfig"
            if is_comm_const or is_eplb_cls:
                exec(  # noqa: S102
                    compile(
                        ast.Module(body=[node], type_ignores=[]),
                        "config.py",
                        "exec",
                    ),
                    ns,
                )
        if "EPLBConfig" not in ns:
            pytest.skip(f"Could not import atom.config: {exc}")
        EPLBConfig = ns["EPLBConfig"]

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
    """Verify ``communicator='symm_mem'`` auto-selection (Option A):
    - Single node: prefers ``mori_cco`` when available.
    - Multi-node with fabric handles: skips ``mori_cco``, picks ``mori_io_fabric``.
    - Multi-node without fabric handles: falls back to ``mori_io_rdma`` via lazy
      ``recv_buffer_factory``.
    """
    world_size = 2

    def _run_case(
        *,
        host_fn,
        has_fabric: bool,
        with_cco: bool,
        expected_cls: type,
    ) -> None:
        group = _FakeCpuGroup(world_size)
        mori_world = _FakeMoriIoWorld(has_fabric=has_fabric)
        cco_world = _FakeCcoWorld(world_size) if with_cco else None
        rank_tls = threading.local()
        _install_fake_dist(monkeypatch, group, rank_tls)
        monkeypatch.setattr(
            eplb_comm.socket,
            "gethostname",
            lambda: host_fn(rank_tls.rank),
        )
        monkeypatch.setattr(eplb_comm, "_get_local_ip", lambda: "127.0.0.1")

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
                            return inner.alloc_mem(nbytes)

                        def register_window(self, ptr: int, size: int):
                            return inner.register_window(ptr, size)

                        def barrier(self):
                            pass

                        def destroy(self):
                            pass

                    return _W()

        chosen: list[Any] = [None] * world_size
        errors: list[BaseException] = []

        def _worker(rank: int) -> None:
            rank_tls.rank = rank
            try:
                w = [torch.zeros((2, 8), dtype=torch.float32)]
                mori_world.register_external_tensor(w[0])

                def _make_rb() -> list[torch.Tensor]:
                    rb = [torch.zeros_like(w[0])]
                    mori_world.register_external_tensor(rb[0])
                    return rb

                comm = eplb_comm.create_eplb_communicator(
                    backend="symm_mem",
                    cpu_group=group,
                    rank=rank,
                    world_size=world_size,
                    expert_weights_of_layer={0: w},
                    recv_buffer_factory=_make_rb,
                    mori_io_module=mori_world,
                    mori_cco_module=_FakeCcoMod if with_cco else None,
                )
                chosen[rank] = comm
                assert comm is not None
                comm.close()
            except Exception as exc:  # noqa: BLE001 - collect worker failures
                errors.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(r,)) for r in range(world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        for r in range(world_size):
            assert isinstance(chosen[r], expected_cls)

    # 1. Single node + CCO available -> MoriCcoSymmMemEplbCommunicator
    _run_case(
        host_fn=lambda _r: "node-0",
        has_fabric=True,
        with_cco=True,
        expected_cls=eplb_comm.MoriCcoSymmMemEplbCommunicator,
    )
    # 2. Multi-node + fabric handle -> MoriIoFabricEplbCommunicator
    _run_case(
        host_fn=lambda r: f"node-{r}",
        has_fabric=True,
        with_cco=True,
        expected_cls=eplb_comm.MoriIoFabricEplbCommunicator,
    )
    # 3. Multi-node + no fabric handle -> MoriIoRdmaEplbCommunicator
    _run_case(
        host_fn=lambda r: f"node-{r}",
        has_fabric=False,
        with_cco=False,
        expected_cls=eplb_comm.MoriIoRdmaEplbCommunicator,
    )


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
    errors: list[BaseException] = []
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
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            worker.close()

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors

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

    errors: list[BaseException] = []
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
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            worker.close()

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors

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
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        rank_tls.rank = rank
        try:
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
                slots = [
                    [torch.zeros_like(w0[0])],
                    [torch.zeros_like(w0[0])],
                ]
                for s in slots:
                    mori_world.register_external_tensor(s[0])
                comm = eplb_comm.MoriIoRdmaEplbCommunicator(
                    cpu_group=group,
                    rank=rank,
                    world_size=world_size,
                    expert_weights_of_layer=weights_by_layer,
                    recv_buffers=slots,
                    mori_io_module=mori_world,
                )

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
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, (backend, errors)
