# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MoRIIO over the GPU scale-up fabric (AMD Helios UALoE): ``moriio_backend``
``fabric``.

- Both ranks back their paged KV pool with fabric-exportable VMM memory from
  mori's allocator (``mori.io.fabric_alloc``), so registering it publishes a
  fabric handle that the peer imports and maps.
- The connector registers the pool once, as one MoRIIO buffer: mori imports and
  maps a peer's whole allocation per registered descriptor, so registering each
  of the model's PAGE and SLOT regions on its own would map the pool once per
  region.
- Every PAGE and SLOT region is then addressed by its offset in the pool, and a
  request moves as one batch on the single (local pool, remote pool) session;
  mori copies up to 512 merged segments per launch of its fabric copy kernel.
  Blocks of one batch run concurrently, so a batch's destinations must not
  overlap: no block may appear twice on the side being written.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

import numpy as np
import torch

from atom.kv_transfer.disaggregation.moriio.moriio_common import _MORIIO_AVAILABLE
from atom.kv_transfer.disaggregation.sharded_transfer import coalesce_contiguous
from atom.model_engine.kv_block_pool import KVPoolMemory

if _MORIIO_AVAILABLE:
    from atom.utils.mori_fabric import allocate_fabric_buffer

logger = logging.getLogger("atom")


class FabricPoolMemory(KVPoolMemory):
    """The paged KV pool in fabric-exportable memory, outside torch's allocator
    statistics: one allocation, so the connector registers it once.

    `transport_only`: under `multi`, a pool another sub provides is used
    instead, and the connector refuses it at registration unless it carries a
    fabric handle."""

    counted_by_torch = False
    transport_only = True

    def __init__(self) -> None:
        self.pool_range: tuple[int, int] | None = None

    def allocate(self, nbytes: int, device: Any) -> torch.Tensor:
        if self.pool_range is not None:
            raise RuntimeError(
                "MoRIIO fabric: FabricPoolMemory supports only a single allocation"
            )
        started = time.perf_counter()
        owner, tensor = allocate_fabric_buffer(nbytes, device)
        self.pool_range = (owner.ptr, nbytes)
        logger.info(
            "MoRIIO fabric: KV pool %.2f GiB at %#x on %s (%.1f ms)",
            nbytes / (1 << 30),
            owner.ptr,
            device,
            (time.perf_counter() - started) * 1e3,
        )
        return tensor


def pool_span(
    regions: list[tuple[int, int]],
    pool_range: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """``(base, nbytes)`` to register for ``regions`` ((base, nbytes) each).

    The allocated pool when one exists (refusing regions outside it), else the
    regions' hull, which must lie in one fabric allocation for the export to
    cover it.
    """
    base = min(b for b, _ in regions)
    end = max(b + n for b, n in regions)
    if pool_range is not None:
        pool_base, pool_size = pool_range
        if pool_base <= base and end <= pool_base + pool_size:
            return pool_base, pool_size
        raise RuntimeError(
            f"MoRIIO fabric: transfer regions [{base:#x}, {end:#x}) are not all "
            f"inside the fabric KV pool [{pool_base:#x}, {pool_base + pool_size:#x})"
        )
    return base, end - base


def _flush_page_run(
    page_local_bases: list[int],
    page_remote_bases: list[int],
    page_units: list[int],
    run_local_blocks: np.ndarray,
    run_remote_blocks: np.ndarray,
    run_lengths: np.ndarray,
    local_parts: list[np.ndarray],
    remote_parts: list[np.ndarray],
    size_parts: list[np.ndarray],
) -> None:
    if not page_units:
        return
    if run_lengths.size:
        units = np.asarray(page_units, dtype=np.int64)[:, None]
        local_parts.append(
            (
                np.asarray(page_local_bases, dtype=np.int64)[:, None]
                + units * run_local_blocks
            ).reshape(-1)
        )
        remote_parts.append(
            (
                np.asarray(page_remote_bases, dtype=np.int64)[:, None]
                + units * run_remote_blocks
            ).reshape(-1)
        )
        size_parts.append((units * run_lengths).reshape(-1))
    page_local_bases.clear()
    page_remote_bases.clear()
    page_units.clear()


def _flush_slot_run(
    slot_local: list[int],
    slot_remote: list[int],
    slot_units: list[int],
    local_parts: list[np.ndarray],
    remote_parts: list[np.ndarray],
    size_parts: list[np.ndarray],
) -> None:
    if not slot_units:
        return
    local_parts.append(np.asarray(slot_local, dtype=np.int64))
    remote_parts.append(np.asarray(slot_remote, dtype=np.int64))
    size_parts.append(np.asarray(slot_units, dtype=np.int64))
    slot_local.clear()
    slot_remote.clear()
    slot_units.clear()


def build_page_batch(
    local_regions: list[Any],
    remote_regions: list[Any],
    local_offsets: list[int],
    remote_offsets: list[int],
    local_block_ids: list[int],
    remote_block_ids: list[int],
    *,
    local_slot: int = -1,
    remote_slot: int = -1,
) -> tuple[list[int], list[int], list[int]]:
    """Pool-relative ``(local_offsets, remote_offsets, sizes)`` for one fabric
    push from ``local_block_ids`` into ``remote_block_ids``, with adjacent
    segments contiguous on both ends merged.

    Block runs are coalesced once (O(blocks)) and broadcast across forward PAGE
    regions in NumPy so the Python loop stays O(regions) and segment expansion
    runs vectorized (O(regions * runs)) rather than in a Python
    O(regions * blocks) loop. A ``slot`` region moves its one unit from
    ``local_slot`` to ``remote_slot``; ``_Region.offset`` refuses ``-1``.
    """
    if len(local_block_ids) != len(remote_block_ids):
        raise ValueError(
            f"local_block_ids ({len(local_block_ids)}) and remote_block_ids "
            f"({len(remote_block_ids)}) must have equal length"
        )
    if len(set(remote_block_ids)) != len(remote_block_ids):
        repeated = sorted(
            block_id
            for block_id, count in Counter(remote_block_ids).items()
            if count > 1
        )
        raise ValueError(
            f"remote blocks {repeated[:8]} appear more than once among the "
            f"{len(remote_block_ids)} a fabric batch writes; its copies run "
            "concurrently, so they must not overlap"
        )
    num_blocks = len(local_block_ids)
    if num_blocks:
        local_blocks = np.asarray(local_block_ids, dtype=np.int64)
        remote_blocks = np.asarray(remote_block_ids, dtype=np.int64)
        local_min, local_max = int(local_blocks.min()), int(local_blocks.max())
        remote_min, remote_max = int(remote_blocks.min()), int(remote_blocks.max())
        run_local_blocks, run_remote_blocks, run_lengths = coalesce_contiguous(
            local_blocks, remote_blocks, np.ones(num_blocks, dtype=np.int64)
        )
    else:
        run_local_blocks = run_remote_blocks = run_lengths = np.empty(0, dtype=np.int64)

    local_parts: list[np.ndarray] = []
    remote_parts: list[np.ndarray] = []
    size_parts: list[np.ndarray] = []
    page_local_bases: list[int] = []
    page_remote_bases: list[int] = []
    page_units: list[int] = []
    slot_local: list[int] = []
    slot_remote: list[int] = []
    slot_units: list[int] = []

    for local, peer, local_base, remote_base in zip(
        local_regions, remote_regions, local_offsets, remote_offsets, strict=True
    ):
        if local.kind == "slot":
            _flush_page_run(
                page_local_bases,
                page_remote_bases,
                page_units,
                run_local_blocks,
                run_remote_blocks,
                run_lengths,
                local_parts,
                remote_parts,
                size_parts,
            )
            slot_local.append(local_base + local.offset(local_slot))
            slot_remote.append(remote_base + peer.offset(remote_slot))
            slot_units.append(local.unit)
            continue
        _flush_slot_run(
            slot_local,
            slot_remote,
            slot_units,
            local_parts,
            remote_parts,
            size_parts,
        )
        if local.reverse or peer.reverse:
            raise ValueError(
                f"region {local.name}: build_page_batch supports forward PAGE "
                "regions only"
            )
        if num_blocks:
            local_limit = local.total // local.unit
            if local_min < 0 or local_max >= local_limit:
                for b in local_block_ids:
                    if not 0 <= b < local_limit:
                        local.offset(b)
            peer_limit = peer.total // peer.unit
            if remote_min < 0 or remote_max >= peer_limit:
                for b in remote_block_ids:
                    if not 0 <= b < peer_limit:
                        peer.offset(b)
        page_local_bases.append(local_base)
        page_remote_bases.append(remote_base)
        page_units.append(local.unit)
    _flush_page_run(
        page_local_bases,
        page_remote_bases,
        page_units,
        run_local_blocks,
        run_remote_blocks,
        run_lengths,
        local_parts,
        remote_parts,
        size_parts,
    )
    _flush_slot_run(
        slot_local,
        slot_remote,
        slot_units,
        local_parts,
        remote_parts,
        size_parts,
    )

    if not local_parts:
        return [], [], []
    merged = coalesce_contiguous(
        local_parts[0] if len(local_parts) == 1 else np.concatenate(local_parts),
        remote_parts[0] if len(remote_parts) == 1 else np.concatenate(remote_parts),
        size_parts[0] if len(size_parts) == 1 else np.concatenate(size_parts),
    )
    return tuple(a.tolist() for a in merged)
