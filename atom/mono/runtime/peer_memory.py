# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Symmetric peer memory for in-kernel TP reductions."""

from __future__ import annotations

import torch
from typing_extensions import Self

from atom.distributed.group_agreement import group_agree
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.hip_fabric import FabricRuntime
from atom.mono.runtime.hip_ipc import (
    close_ipc_handle,
    get_allocation_base,
    get_ipc_handle,
    open_ipc_handle,
)
from atom.mono.runtime.uncached import (
    DeviceBytes,
    alloc_uncached,
    fine_grained_bytes,
    ipc_heap,
    uncached_bytes,
)


class PeerBuffer:
    """One uncached buffer per rank, every rank holding every peer's address
    (``addresses``, int64, indexed by TP rank). What lives where, and why no rank
    overwrites a peer's unread data, is the model's layout's to say.

    ``bytes`` is the data region, the part zeroed between steps; the step
    fence's slots sit past it (``step_begin``), and past them ``plain``, never
    zeroed: words a step overwrites whole before any read.

    The constructor is collective over ``group`` (an agreement that every rank
    allocated and exported its buffer, the handle exchange, then an agreement
    that every rank mapped every peer): every rank must reach it, so a runner
    reaches it only after ``group_agree``. A failed allocation, export or
    mapping on any rank raises ``MonoUnsupported`` on all of them.
    """

    def __init__(
        self,
        nbytes: int,
        group,
        rank: int,
        npes: int,
        device: torch.device,
        plain_bytes: int = 0,
    ):
        # imported here, not at module scope: `step_begin` compiles FlyDSL on
        # the way in, and `SymmetricPeerBuffer` below needs neither.
        from atom.mono.runtime.step_begin import FENCE_BYTES

        self.rank = rank
        self._opened: list[int] = []
        self.local, handle, failure = 0, None, None
        try:
            # kept until the process exits (``uncached``): close() only drops
            # the views
            self.local = alloc_uncached(nbytes + FENCE_BYTES + plain_bytes)
            self.bytes = torch.as_tensor(DeviceBytes(self.local, nbytes), device=device)
            self.plain = torch.as_tensor(
                DeviceBytes(self.local + nbytes + FENCE_BYTES, plain_bytes),
                device=device,
            )
            if npes > 1:
                handle = ipc_heap().get_mem_handle_bytes(self.local)
        except Exception as err:  # noqa: BLE001 - agreed by every rank below
            failure = err
        # a rank's failed allocation or export, agreed before any rank enters
        # the handle exchange
        allocated = failure is None
        if npes > 1:
            allocated = group_agree(allocated, group)
        if not allocated:
            raise MonoUnsupported(
                f"peer memory allocation failed on {'this' if failure else 'another'}"
                " TP rank"
            ) from failure
        addresses = [self.local]
        if npes > 1:
            handles = ipc_heap().gather_object_list_via_broadcast(group, handle)
            addresses, failure = [], None
            try:
                for peer, handle in enumerate(handles):
                    if peer == rank:
                        addresses.append(self.local)
                    else:
                        base = ipc_heap().open_mem_handle(handle)
                        self._opened.append(base)
                        addresses.append(base)
            except Exception as err:  # noqa: BLE001 - agreed by every rank below
                failure = err
            if not group_agree(failure is None, group):
                self.close()
                raise MonoUnsupported(
                    f"peer memory handshake failed on {'this' if failure else 'another'}"
                    " TP rank"
                ) from failure
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)

    def check_ranks(self, ranks: int, what: str) -> None:
        """Refuse a build whose kernels read ``ranks`` peer bases from this
        buffer's table (``addresses``: one a rank of its group) unless the
        table holds exactly ``ranks``: with fewer entries the kernels would
        take the bytes past the table for peer addresses, with more they would
        leave ranks out. Once a build, not a launch."""
        held = self.addresses.numel()
        if ranks != held:
            raise ValueError(
                f"{what}: its kernels read {ranks} ranks' peer buffers, "
                f"the peer group holds {held}"
            )

    def kernel_args(self) -> dict:
        """A kernel's view of the group, by ABI name: this rank's buffer
        (``sym``), the table of every rank's (``peers``) and the TP ``rank``."""
        return {
            "sym": self.local,
            "peers": self.addresses.data_ptr(),
            "rank": self.rank,
        }

    def close(self) -> None:
        """Close the peer mappings and drop the local buffer's views; idempotent.
        Only once no kernel of any rank can still touch it (the runner is being
        dropped). The memory itself stays (``uncached``)."""
        opened, self._opened = self._opened, []
        for base in opened:
            ipc_heap().close_mem_handle(base)
        if self.local:
            self.bytes = self.plain = None
            self.local = 0


# ---------------------------------------------------------------------------
# A SECOND implementation of the same idea, used by GLM-5.2's kernel.
#
# Both take their memory from `uncached.alloc_uncached`; `PeerBuffer` above
# exchanges IPC handles through aiter (`UncachedIpcHeap`), `SymmetricPeerBuffer`
# below through `hip_ipc` and torch.distributed. They are not two copies of one
# routine -- they differ in how they exchange and close IPC handles -- so
# merging them is a behaviour change on a GPU, not a
# move, and a wrong merge is silent wrong numerics rather than a failing
# import. They sit together so the duplication is visible and the next person
# to touch peer memory has to decide, instead of finding the second one later.
# ---------------------------------------------------------------------------


class PeerView:
    """Every rank's address of a device allocation each rank holds, exchanged
    over HIP IPC (``addresses``, int64, indexed by rank): ``make_local()``
    gives this rank's address (anywhere inside its allocation), its failure
    reported to every rank. ``what`` names the memory in a refusal.

    Remote HIP IPC mappings are closed by :meth:`close`; the local memory is
    whoever made it's.
    """

    def __init__(
        self,
        make_local,
        rank: int = 0,
        npes: int = 1,
        group=None,
        what: str = "peer memory",
        transport: str = "ipc",
        fabric_nbytes: int | None = None,
    ):
        if not 0 <= rank < npes:
            raise ValueError(f"rank must be in [0, {npes}), got {rank}")
        self.rank = rank
        self.npes = npes
        self.group = group
        self.device = torch.device("cuda", torch.cuda.current_device())
        device = self.device
        self._remote_bases: list[int] = []
        self._remote_maps: list = []
        self._safety_barrier_complete = False
        # "ipc": HIP IPC, the ranks on one host. "fabric": fabric handles (``hip_fabric``), the group over several
        # hosts. The caller decides from its deployment (``Config.is_multinode_tp``)
        if transport not in ("ipc", "fabric"):
            raise ValueError(
                f"peer transport must be 'ipc' or 'fabric', got {transport!r}"
            )
        self.transport = transport
        if self.transport == "fabric" and fabric_nbytes is None:
            raise ValueError(
                "a fabric peer group needs fabric_nbytes (the size of the allocation each rank exports)"
            )
        self._fabric = FabricRuntime() if self.transport == "fabric" else None

        if npes == 1:
            self.local_address = make_local()
            addresses = [self.local_address]
        elif self.transport == "fabric":
            addresses = self._exchange_fabric(rank, npes, group, what, fabric_nbytes)
        else:
            import torch.distributed as dist

            local_error = None
            mine = None
            try:
                self.local_address = make_local()
                base = get_allocation_base(self.local_address)
                mine = (get_ipc_handle(base), self.local_address - base)
            except Exception as error:  # noqa: BLE001 - reported to every rank below
                local_error = f"{type(error).__name__}: {error}"

            readiness = [None] * npes
            dist.all_gather_object(readiness, (local_error, mine), group=group)
            failed = [
                (peer, status[0])
                for peer, status in enumerate(readiness)
                if status[0] is not None
            ]
            if failed:
                detail = "; ".join(f"rank {peer}: {error}" for peer, error in failed)
                # MonoUnsupported, not RuntimeError: the GLM runner's _build
                # and LazyRunner both route on MonoUnsupported, so an OOM or a
                # failed IPC export here must disable mono, not take the server
                # down with it. The old PeerBuffer raised MonoUnsupported for
                # the same reason.
                raise MonoUnsupported(f"{what} allocation/export failed: {detail}")

            addresses = []
            open_error = None
            for peer_rank, (_, peer) in enumerate(readiness):
                handle, offset = peer
                if peer_rank == rank:
                    addresses.append(self.local_address)
                    continue
                try:
                    remote_base = open_ipc_handle(handle)
                    self._remote_bases.append(remote_base)
                    addresses.append(remote_base + offset)
                # reported to every rank below
                except Exception as error:  # noqa: BLE001
                    open_error = f"{type(error).__name__}: {error}"
                    break

            open_status = [None] * npes
            dist.all_gather_object(open_status, open_error, group=group)
            failed = [
                (peer, error)
                for peer, error in enumerate(open_status)
                if error is not None
            ]
            if failed:
                for remote_base in self._remote_bases:
                    try:
                        close_ipc_handle(remote_base)
                    except Exception:  # noqa: BLE001,S110 - best-effort unwind
                        pass
                self._remote_bases.clear()
                detail = "; ".join(f"rank {peer}: {error}" for peer, error in failed)
                raise MonoUnsupported(f"{what} open failed: {detail}")

            dist.barrier(group=group)
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)

    def _exchange_fabric(self, rank, npes, group, what, nbytes):
        """Fabric version of the exchange: allocate and export, gather (handle, size) over ``group``, map every peer's.
        A failure on any rank is reported to all as ``MonoUnsupported``.
        """
        import torch.distributed as dist

        fabric = self._fabric
        local_error, mine = None, None
        try:
            self._local_map = fabric.allocate(nbytes)
            self.local_address = self._local_map.va
            mine = (fabric.export_handle(self._local_map), self._local_map.size)
        except (RuntimeError, ValueError, OSError) as error:
            local_error = f"{type(error).__name__}: {error}"
        readiness = [None] * npes
        dist.all_gather_object(readiness, (local_error, mine), group=group)
        failed = [
            (peer, status[0])
            for peer, status in enumerate(readiness)
            if status[0] is not None
        ]
        if failed:
            detail = "; ".join(f"rank {peer}: {error}" for peer, error in failed)
            raise MonoUnsupported(f"{what} fabric allocation/export failed: {detail}")
        addresses, open_error = [], None
        for peer_rank, (_, peer) in enumerate(readiness):
            if peer_rank == rank:
                addresses.append(self.local_address)
                continue
            try:
                mapping = fabric.open_handle(peer[0], peer[1])
                self._remote_maps.append(mapping)
                addresses.append(mapping.va)
            except (RuntimeError, ValueError, OSError) as error:
                open_error = f"{type(error).__name__}: {error}"
                break
        open_status = [None] * npes
        dist.all_gather_object(open_status, open_error, group=group)
        failed = [
            (peer, error) for peer, error in enumerate(open_status) if error is not None
        ]
        if failed:
            for mapping in self._remote_maps:
                try:
                    fabric.close_mapping(mapping)
                except (RuntimeError, ValueError, OSError):
                    pass
            self._remote_maps.clear()
            detail = "; ".join(f"rank {peer}: {error}" for peer, error in failed)
            raise MonoUnsupported(f"{what} fabric open failed: {detail}")
        dist.barrier(group=group)
        return addresses

    def close(self) -> None:
        """Synchronize every rank, then close remote mappings.

        Every rank in the peer group must call this method in the same order.
        Repeated calls are safe. Failed closes remain tracked for a retry.
        """

        if not self._safety_barrier_complete:
            torch.cuda.synchronize(self.device)
            if self.npes > 1:
                import torch.distributed as dist

                if not dist.is_initialized():
                    raise RuntimeError(
                        "the distributed process group must remain initialized until peer buffers close"
                    )
                dist.barrier(group=self.group)
            self._safety_barrier_complete = True
        failed = []
        first_error = None
        for base in self._remote_bases:
            try:
                close_ipc_handle(base)
            # every handle is freed, then the first error raised
            except Exception as exc:  # noqa: BLE001
                failed.append(base)
                if first_error is None:
                    first_error = exc
        self._remote_bases = failed
        failed_maps = []
        for mapping in self._remote_maps:
            try:
                self._fabric.close_mapping(mapping)
            # every mapping is closed, then the first error raised
            except (RuntimeError, ValueError, OSError) as exc:
                failed_maps.append(mapping)
                if first_error is None:
                    first_error = exc
        self._remote_maps = failed_maps
        if first_error is not None:
            raise first_error

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class SymmetricPeerBuffer(PeerView):
    """Allocate one symmetric buffer and exchange its address with every rank.

    Remote mappings are closed by :meth:`close`; the local allocation is viewed by
    ``storage`` and kept until the process exits.

    ``transport="ipc"``: the allocation is uncached memory, or fine-grained with
    ``fine_grained`` (``uncached``).

    ``transport="fabric"``: the allocation is pinned HIP fabric memory with no
    allocation flags (``FabricRuntime.allocate``), neither the uncached nor the
    fine-grained allocation whatever ``fine_grained`` says. Measured with that
    allocation between two MI455X hosts, a 16 B non-temporal store carrying its
    tag and polled volatile by the peer: one way across trays p50 2.07 us, p99
    2.15 us; an all-to-all round of 8 GPUs p50 about 3.95 us, p99 about 4.4 us;
    20000 rounds a group without a tag / data mismatch or a timeout. That covers
    a hand-off whose tag and data are in one 16 B store: not an order between
    separate stores, nor many waves polling at once. The gfx1250 single-launch
    step's data hand-offs over this buffer are of that form, each a store of at
    most 16 B carrying its tag (its STOP words are single flags without one).
    """

    def __init__(
        self,
        nbytes: int,
        rank: int = 0,
        npes: int = 1,
        group=None,
        fine_grained: bool = False,
        transport: str = "ipc",
    ):
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")

        def allocate() -> int:
            device = torch.device("cuda", torch.cuda.current_device())
            self.storage = (fine_grained_bytes if fine_grained else uncached_bytes)(
                nbytes, device
            )
            return self.storage.data_ptr()

        super().__init__(
            allocate,
            rank,
            npes,
            group,
            "symmetric peer",
            transport=transport,
            fabric_nbytes=nbytes,
        )
        if self.transport == "fabric":
            # the group spans hosts: this rank's fabric allocation
            device = torch.device("cuda", torch.cuda.current_device())
            self.storage = torch.as_tensor(
                DeviceBytes(self.local_address, nbytes), device=device
            )
