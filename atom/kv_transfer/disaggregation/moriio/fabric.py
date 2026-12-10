# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MoRIIO over the GPU scale-up fabric (AMD Helios UALoE): ``moriio_backend`` ``fabric``.

- Both ranks back their paged KV pool with fabric-exportable VMM memory from
  mori's allocator (``mori.io.fabric_alloc``), so registering it publishes a
  fabric handle that the peer imports and maps.
- The connector registers the pool once, as one MoRIIO buffer: mori imports and
  maps a peer's whole allocation per registered descriptor, so registering each
  of the model's PAGE regions on its own would map the pool once per region.
- Every PAGE region is then addressed by its offset in the pool, and a request
  moves as one batch on the single (local pool, remote pool) session; mori
  copies up to 512 merged segments per launch of its fabric copy kernel.
  Blocks of one batch run concurrently, so a batch's destinations must not
  overlap: no block may appear twice on the side being written.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any

import msgpack
import numpy as np
import torch

from atom.kv_transfer.disaggregation.sharded_transfer import coalesce_contiguous
from atom.model_engine.kv_block_pool import KVPoolMemory

logger = logging.getLogger("atom")

# MemoryDesc's msgpack array (mori include/mori/io/common.hpp MSGPACK_DEFINE).
_DESC_FABRIC_HANDLE = 10
_DESC_VPOD_ID = 11


def is_fabric_backend(kv_transfer_config: dict) -> bool:
    return str(kv_transfer_config.get("moriio_backend", "rdma")).lower() == "fabric"


class _FabricBuffer:
    """Owns one allocation; torch keeps it alive for as long as the tensor."""

    def __init__(self, ptr: int, nbytes: int):
        self._ptr = ptr
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }

    def __del__(self) -> None:
        # May run at interpreter exit, where mori and logging may be gone too.
        with contextlib.suppress(Exception):
            from mori.io import fabric_free

            fabric_free(self._ptr)


# The pool this process allocated, as (base, nbytes).
_pool_range: tuple[int, int] | None = None


def allocate_fabric_pool(nbytes: int, device: Any) -> torch.Tensor:
    """A zeroed uint8 tensor of ``nbytes`` in fabric-exportable memory."""
    global _pool_range
    from mori.io import fabric_alloc

    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    started = time.perf_counter()
    with torch.cuda.device(index):
        ptr = fabric_alloc(nbytes, index)
        if not ptr:
            raise RuntimeError(
                f"mori fabric_alloc failed for {nbytes} B on device {index}: the "
                "device cannot create fabric-exportable memory"
            )
        tensor = torch.as_tensor(_FabricBuffer(ptr, nbytes), device=device)
        tensor.zero_()
    _pool_range = (ptr, nbytes)
    logger.info(
        "MoRIIO fabric: KV pool %.2f GiB at %#x on device %d (%.1f ms)",
        nbytes / (1 << 30),
        ptr,
        index,
        (time.perf_counter() - started) * 1e3,
    )
    return tensor


class FabricPoolMemory(KVPoolMemory):
    """The paged KV pool in fabric-exportable memory, outside torch's allocator
    statistics: one allocation, so the connector registers it once.

    `transport_only`: under `multi`, a pool another sub provides is used
    instead, and the connector refuses it at registration unless it carries a
    fabric handle."""

    counted_by_torch = False
    transport_only = True

    def allocate(self, nbytes: int, device: Any) -> torch.Tensor:
        return allocate_fabric_pool(nbytes, device)


def pool_span(regions: list[tuple[int, int]]) -> tuple[int, int]:
    """``(base, nbytes)`` to register for ``regions`` ((base, nbytes) each).

    The allocated pool when it holds every region, else the regions' hull,
    which must still lie in one fabric allocation for the export to cover it.
    """
    base = min(b for b, _ in regions)
    end = max(b + n for b, n in regions)
    if _pool_range is not None:
        pool_base, pool_size = _pool_range
        if pool_base <= base and end <= pool_base + pool_size:
            return pool_base, pool_size
        logger.warning(
            "MoRIIO fabric: PAGE regions [%#x, %#x) are not all inside the "
            "fabric KV pool [%#x, %#x)",
            base,
            end,
            pool_base,
            pool_base + pool_size,
        )
    return base, end - base


def desc_fabric_info(packed_desc: bytes) -> tuple[bool, int]:
    """``(has a fabric handle, vPOD id)`` of a packed MemoryDesc."""
    fields = msgpack.unpackb(packed_desc, raw=True)
    handle = fields[_DESC_FABRIC_HANDLE]
    return bool(handle) and any(handle), int(fields[_DESC_VPOD_ID])


def repeated_blocks(block_ids: list[int]) -> list[int]:
    """The block ids that appear more than once, sorted."""
    seen: set[int] = set()
    return sorted({b for b in block_ids if b in seen or seen.add(b)})


def build_page_batch(
    local_regions: list[Any],
    remote_regions: list[Any],
    local_offsets: list[int],
    remote_offsets: list[int],
    local_block_ids: list[int],
    remote_block_ids: list[int],
    *,
    into_remote: bool,
    local_slot: int = -1,
    remote_slot: int = -1,
) -> tuple[list[int], list[int], list[int]]:
    """Pool-relative ``(local_offsets, remote_offsets, sizes)`` for one fabric
    request, read into local blocks or written into remote ones, with adjacent
    segments contiguous on both ends merged.

    A ``slot`` region moves its one unit from ``local_slot`` to ``remote_slot``
    (or back for a read); ``_Region.offset`` refuses ``-1``.
    """
    written = remote_block_ids if into_remote else local_block_ids
    repeated = repeated_blocks(written)
    if repeated:
        raise ValueError(
            f"{'remote' if into_remote else 'local'} blocks {repeated[:8]} "
            f"appear more than once among the {len(written)} a fabric batch "
            "writes; its copies run concurrently, so they must not overlap"
        )
    local_offs: list[int] = []
    remote_offs: list[int] = []
    sizes: list[int] = []
    for local, peer, l_base, r_base in zip(
        local_regions, remote_regions, local_offsets, remote_offsets, strict=True
    ):
        pairs = (
            [(local_slot, remote_slot)]
            if local.kind == "slot"
            else zip(local_block_ids, remote_block_ids)
        )
        for lb, rb in pairs:
            local_offs.append(l_base + local.offset(lb))
            remote_offs.append(r_base + peer.offset(rb))
            sizes.append(local.unit)
    merged = coalesce_contiguous(
        np.asarray(local_offs, dtype=np.int64),
        np.asarray(remote_offs, dtype=np.int64),
        np.asarray(sizes, dtype=np.int64),
    )
    return tuple(a.tolist() for a in merged)
