# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MoRIIO over the GPU scale-up fabric (AMD Helios UALoE): ``moriio_backend`` ``fabric``.

- Both ranks back their paged KV pool with fabric-exportable VMM memory from
  mori's allocator (``mori.io.fabric_alloc``), so registering it publishes a
  fabric handle that the peer imports and maps.
- The connector registers the pool once, as one MoRIIO buffer: mori imports and
  maps a peer's whole allocation per registered descriptor, so registering each
  of the model's PAGE regions on its own would map the pool once per region.
- Every PAGE region is then addressed as (offset in the pool, bytes per block),
  and a request moves as one batch on the single (local pool, remote pool)
  session; mori merges segments that are contiguous on both sides and copies
  up to 512 of them per launch of its fabric copy kernel. Blocks of one batch
  run concurrently, so a batch's destinations must not overlap: no block may
  appear twice on the side being written.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import time
from typing import Any

import msgpack
import torch

from atom.kv_transfer.disaggregation.types import KVTransferRegion

logger = logging.getLogger("atom")

# MemoryDesc's msgpack array (mori include/mori/io/common.hpp MSGPACK_DEFINE).
_DESC_FABRIC_HANDLE = 10
_DESC_VPOD_ID = 11


def is_fabric_backend(kv_transfer_config: dict) -> bool:
    from atom.kv_transfer.disaggregation.factory import moriio_backend_is_fabric

    return moriio_backend_is_fabric(kv_transfer_config)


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


# The MemPool per-request state comes from, kept for the process's lifetime.
_state_pool: Any = None


def fabric_state_pool() -> Any:
    """A context under which torch allocates from fabric-exportable memory.

    The attention backend allocates per-request state (a KDA layer's conv and
    SSM state) with plain torch calls, not from the paged pool, so it cannot use
    `allocate_fabric_pool`; its allocations are routed to a mori fabric MemPool
    instead, and the peer imports each state tensor by its own fabric handle.
    """
    global _state_pool
    if _state_pool is None:
        from mori.io import make_fabric_mem_pool

        _state_pool = make_fabric_mem_pool()
    return torch.cuda.use_mem_pool(_state_pool)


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
    repeated: set[int] = set()
    for b in block_ids:
        if b in seen:
            repeated.add(b)
        seen.add(b)
    return sorted(repeated)


def block_runs(src: list[int], dst: list[int]) -> list[tuple[int, int, int]]:
    """``(src_block, dst_block, blocks)`` runs that are contiguous on both sides."""
    runs: list[tuple[int, int, int]] = []
    for s, d in zip(src, dst):
        if runs and s == runs[-1][0] + runs[-1][2] and d == runs[-1][1] + runs[-1][2]:
            runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + 1)
        else:
            runs.append((s, d, 1))
    return runs


def page_offsets(
    local_regions: list[tuple[int, int]],
    remote_regions: list[tuple[int, int]],
    runs: list[tuple[int, int, int]],
) -> tuple[list[int], list[int], list[int]]:
    """Pool-relative ``(local offsets, remote offsets, sizes)`` of ``runs`` in
    every region, regions given as ``(offset in the pool, bytes per block)``
    and paired by position; each run is ``(local block, remote block, blocks)``."""
    local_offs: list[int] = []
    remote_offs: list[int] = []
    sizes: list[int] = []
    for (l_off, unit), (r_off, _) in zip(local_regions, remote_regions):
        for lb, rb, n in runs:
            local_offs.append(l_off + lb * unit)
            remote_offs.append(r_off + rb * unit)
            sizes.append(n * unit)
    return local_offs, remote_offs, sizes


# --------------------------------------------------------------------------
# PAGE + full SLOT layouts (DeepSeek-V4). Its PAGE regions are not one pool:
# the two KV planes hold PAGE blocks and, after them, the full per-request
# SLOTs, in one allocation (`allocate_per_req_cache`), and the CSA indexer
# pools are allocations of their own. Each allocation is registered once as a
# "buffer", and every region is addressed by (buffer, offset in it).
# --------------------------------------------------------------------------


def assign_buffers(
    page_storages: list[tuple[int, int]],
    page_regions: list[tuple[int, int]],
    slot_regions: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """``(buffers, page buffer index, slot buffer index)``.

    ``page_storages`` is ``(base, nbytes)`` of the allocation that owns each
    PAGE region (its view's storage), ``page_regions`` and ``slot_regions``
    the regions as ``(base, nbytes)``. Buffers are the distinct allocations
    in order of first appearance; a SLOT region is placed in the PAGE
    allocation that contains it. Raises when a region leaves its allocation,
    when a SLOT region lies in no PAGE allocation, or when a SLOT region
    overlaps a PAGE region (one fabric batch writes both, and its copies run
    concurrently).
    """
    if len(page_storages) != len(page_regions):
        raise ValueError(
            f"{len(page_storages)} allocations for {len(page_regions)} PAGE regions"
        )
    buffers: list[tuple[int, int]] = []
    index: dict[tuple[int, int], int] = {}
    page_buf: list[int] = []
    for i, (storage, (base, nbytes)) in enumerate(zip(page_storages, page_regions)):
        s_base, s_bytes = storage
        if not (s_base <= base and base + nbytes <= s_base + s_bytes):
            raise ValueError(
                f"PAGE region {i} [{base:#x}, {base + nbytes:#x}) is not inside "
                f"its allocation [{s_base:#x}, {s_base + s_bytes:#x})"
            )
        if storage not in index:
            index[storage] = len(buffers)
            buffers.append(storage)
        page_buf.append(index[storage])
    _refuse_overlaps("PAGE", page_regions)
    _refuse_overlaps("SLOT", slot_regions)
    slot_buf: list[int] = []
    for i, (base, nbytes) in enumerate(slot_regions):
        owner = [
            b
            for b, (s_base, s_bytes) in enumerate(buffers)
            if s_base <= base and base + nbytes <= s_base + s_bytes
        ]
        if not owner:
            raise ValueError(
                f"SLOT region {i} [{base:#x}, {base + nbytes:#x}) lies in no "
                "allocation that holds a PAGE region, so it is not registered"
            )
        slot_buf.append(owner[0])
        for j, (p_base, p_bytes) in enumerate(page_regions):
            if base < p_base + p_bytes and p_base < base + nbytes:
                raise ValueError(
                    f"SLOT region {i} [{base:#x}, {base + nbytes:#x}) overlaps "
                    f"PAGE region {j} [{p_base:#x}, {p_base + p_bytes:#x})"
                )
    return buffers, page_buf, slot_buf


_DESC_SIZE = 5  # MemoryDesc msgpack index of `size` (mori include/mori/io/common.hpp)


def desc_size(packed_desc: bytes) -> int:
    """Registered bytes of a packed MemoryDesc (what its offsets must stay under)."""
    return int(msgpack.unpackb(packed_desc, raw=True)[_DESC_SIZE])


def check_batch_bounds(
    batches: dict[int, tuple[list[int], list[int], list[int]]],
    local_sizes: list[int],
    remote_sizes: list[int],
    peer: str,
) -> None:
    """Raise unless every segment lies inside its registered buffer on both ends.

    mori's FABRIC BatchReadWrite checks no offset against the registered size,
    so this is the last check before a copy kernel writes into the peer.
    """
    for b, (l_offs, r_offs, sizes) in batches.items():
        for lo, ro, n in zip(l_offs, r_offs, sizes):
            if n <= 0 or lo < 0 or ro < 0:
                raise ValueError(f"buffer {b}: bad segment ({lo}, {ro}, {n})")
            if lo + n > local_sizes[b]:
                raise ValueError(
                    f"buffer {b}: local segment [{lo}, {lo + n}) is past its "
                    f"{local_sizes[b]} registered bytes"
                )
            if ro + n > remote_sizes[b]:
                raise ValueError(
                    f"buffer {b}: segment [{ro}, {ro + n}) is past the "
                    f"{remote_sizes[b]} bytes {peer} registered"
                )


def _refuse_overlaps(kind: str, regions: list[tuple[int, int]]) -> None:
    """Raise when two regions of one kind share a byte: one batch writes
    both, and its copies run concurrently."""
    order = sorted(range(len(regions)), key=lambda i: regions[i][0])
    for a, b in itertools.pairwise(order):
        a_base, a_bytes = regions[a]
        if regions[b][0] < a_base + a_bytes:
            raise ValueError(
                f"{kind} regions {a} and {b} overlap: [{a_base:#x}, "
                f"{a_base + a_bytes:#x}) and [{regions[b][0]:#x}, "
                f"{regions[b][0] + regions[b][1]:#x})"
            )


def check_peer_layout(
    pages: list[tuple[int, int, int]],
    slots: list[tuple[int, int, int, int, bool]],
    buffer_sizes: list[int],
    num_blocks: int,
    num_slots: int,
    peer: str,
) -> None:
    """Raise unless a peer's published layout is self-consistent: every PAGE
    region ``(buffer, offset, unit)`` holds ``num_blocks`` units and every SLOT
    region ``(buffer, offset, unit, total, reverse)`` exactly ``num_slots``
    whole units, all inside the buffers the peer registered, and no PAGE
    region's ``num_blocks`` blocks run into a SLOT region. A ragged slot total
    would place reverse-indexed slots off their unit boundaries."""
    for i, (b, off, unit) in enumerate(pages):
        if not 0 <= b < len(buffer_sizes) or unit <= 0 or off < 0:
            raise ValueError(
                f"{peer}: PAGE region {i} is malformed ({b}, {off}, {unit})"
            )
        if off + num_blocks * unit > buffer_sizes[b]:
            raise ValueError(
                f"{peer}: PAGE region {i} ({num_blocks} blocks of {unit} B at "
                f"{off}) is past its {buffer_sizes[b]}-byte buffer {b}"
            )
    for i, (b, off, unit, total, _) in enumerate(slots):
        if not 0 <= b < len(buffer_sizes) or unit <= 0 or off < 0:
            raise ValueError(
                f"{peer}: SLOT region {i} is malformed ({b}, {off}, {unit})"
            )
        if total % unit or total // unit != num_slots:
            raise ValueError(
                f"{peer}: SLOT region {i} holds {total} B in units of {unit} B, "
                f"not {num_slots} whole slots"
            )
        if off + total > buffer_sizes[b]:
            raise ValueError(
                f"{peer}: SLOT region {i} [{off}, {off + total}) is past its "
                f"{buffer_sizes[b]}-byte buffer {b}"
            )
        for j, (pb, poff, punit) in enumerate(pages):
            if pb == b and poff < off + total and off < poff + num_blocks * punit:
                raise ValueError(
                    f"{peer}: PAGE region {j} ({num_blocks} blocks of {punit} B "
                    f"at {poff}) overlaps SLOT region {i} [{off}, {off + total})"
                )


def check_slot_geometry(
    ours: list[tuple[int, str, bool]], theirs: list[tuple[int, str, bool]], peer: str
) -> None:
    """Raise unless both ends publish the same SLOT planes: count, and per
    plane its unit bytes, semantic role and direction. A slot is a raw state
    image; written into a slot of another size it overruns or misplaces
    fields, and no transfer status would say so."""
    if len(ours) != len(theirs):
        raise ValueError(
            f"{peer} published {len(theirs)} SLOT regions to our {len(ours)}; "
            "both ends must run the same model and KV dtypes"
        )
    for i, (a, b) in enumerate(zip(ours, theirs)):
        if a != b:
            raise ValueError(
                f"SLOT region {i} differs from {peer}: ours (unit {a[0]} B, "
                f"role {a[1]!r}, reverse {a[2]}), theirs (unit {b[0]} B, role "
                f"{b[1]!r}, reverse {b[2]}); a slot written across would land "
                "at the wrong offsets"
            )


def slot_segments(
    local: list[tuple[int, int, int, int, bool]],
    remote: list[tuple[int, int, int, int, bool]],
    src_slot: int,
    dst_slot: int,
) -> list[tuple[int, int, int, int]]:
    """``(buffer, local offset, remote offset, bytes)`` of one slot's move.

    Regions are ``(buffer, offset in it, unit bytes, total bytes, reverse)``
    and paired by position. Each end places a slot with its own total, as
    `KVTransferRegion.unit_offset` does: the two ends size their slot pools
    independently, so a reverse-indexed slot sits at a different offset on
    each even when the ids are equal.
    """
    segments = []
    for (lb, lo, lu, lt, lr), (rb, ro, ru, rt, rr) in zip(local, remote):
        if lb != rb or lu != ru or lr != rr:
            raise ValueError("SLOT regions differ between the two ends")
        if not (0 <= src_slot < lt // lu):
            raise ValueError(f"source slot {src_slot} outside 0..{lt // lu - 1}")
        if not (0 <= dst_slot < rt // ru):
            raise ValueError(f"destination slot {dst_slot} outside 0..{rt // ru - 1}")
        segments.append(
            (
                lb,
                lo + KVTransferRegion.unit_offset(src_slot, lt, lu, lr),
                ro + KVTransferRegion.unit_offset(dst_slot, rt, ru, rr),
                lu,
            )
        )
    return segments


def page_digest(views: list[torch.Tensor], block_ids: list[int]) -> int:
    """Position-weighted byte digest of ``block_ids`` in every PAGE view.

    Equal on both ends exactly when every region's blocks hold the same bytes
    in the same order, so producer and consumer digests compare directly.
    """
    return sum(page_region_digests(views, block_ids))


def page_region_digests(
    views: list[torch.Tensor],
    block_ids: list[int],
    region_ids: list[int] | None = None,
) -> list[int]:
    """Each PAGE view's term of `page_digest`, in view order.

    A term is weighted by its region's id, by default its position. A PP stage
    holds only its own layers' regions, so it passes ``region_ids``, the
    consumer's index of each (``block_region_consumer_indices``): its terms
    then equal the consumer's terms for the same regions.
    """
    device = views[0].device
    idx = torch.as_tensor(block_ids, dtype=torch.int64, device=device)
    terms = []
    for i, view in enumerate(views):
        rid = i if region_ids is None else int(region_ids[i])
        rows = view.index_select(0, idx).reshape(-1).to(torch.int64)
        weights = (
            torch.arange(rows.numel(), dtype=torch.int64, device=device) + 7919 * rid
        ) % 65521 + 1
        terms.append(torch.sum(rows * weights))
    return [int(t) for t in torch.stack(terms).tolist()]
