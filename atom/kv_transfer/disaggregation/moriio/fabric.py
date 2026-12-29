# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MoRIIO over the GPU scale-up fabric (UALink): ``protocol`` ``fabric``.

- Both ranks back their paged KV pool with fabric-exportable VMM memory from
  mori's allocator (``mori.io.fabric_alloc``), through
  ``KVConnectorBase.allocate_kv_pool``, so registering it publishes a fabric
  handle that the peer imports and maps.
- The connector registers the pool once, as one MoRIIO buffer: mori imports and
  maps a peer's whole allocation per registered descriptor, so registering each
  PAGE region on its own would map the pool once per region.
- Every PAGE region is addressed as (offset in the pool, bytes per block), and a
  request moves as ``batch_write``s on the single (local pool, remote pool)
  session. With ROCm/mori#1021 mori copies up to 512 segments per launch of its
  fabric copy kernel and runs them concurrently, so the destinations of one
  batch must not overlap: no block may be written twice.
- Per-request state kept in the same allocation, indexed by state slot (the
  DSpark draft window's ring, `draft_window_state`), is addressed the same way
  as (offset in the pool, bytes per slot) and moves whole in the same batch as
  the request's blocks (`slot_table`, `slot_batch`).

The pure helpers here (`page_table`, `page_batch`, `slot_table`, `slot_batch`)
take plain numbers, so the region checks and the batch plan run without mori or
a GPU.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import time
from collections.abc import Sequence
from typing import Any

import msgpack
import numpy as np
import torch

from atom.kv_transfer.disaggregation.sharded_transfer import coalesce_contiguous

logger = logging.getLogger("atom")

# MemoryDesc's msgpack array (mori include/mori/io/common.hpp MSGPACK_DEFINE),
# the same positions before and after ROCm/mori#1021 (which appends a field).
_DESC_SIZE = 5
_DESC_FABRIC_HANDLE = 10
_DESC_VPOD_ID = 11


def is_fabric_backend(kv_transfer_config: dict) -> bool:
    """Whether ``protocol`` is ``fabric``; raises on a value that is neither
    that nor ``rdma`` (the default), so a typo does not quietly run RDMA.

    ``moriio_backend``, this key's earlier name, is still read when
    ``protocol`` is unset; the two may not disagree.
    """
    values = {
        key: str(kv_transfer_config[key]).strip().lower()
        for key in ("protocol", "moriio_backend")
        if kv_transfer_config.get(key) is not None
    }
    for key, value in values.items():
        if value not in ("rdma", "fabric"):
            raise ValueError(
                f"moriio {key} must be 'rdma' or 'fabric', "
                f"got {kv_transfer_config[key]!r}"
            )
    if len(set(values.values())) > 1:
        raise ValueError(
            f"moriio protocol {values['protocol']!r} and moriio_backend "
            f"{values['moriio_backend']!r} disagree; set protocol only"
        )
    return next(iter(values.values()), "rdma") == "fabric"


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


def registered_pool(view: torch.Tensor | None) -> tuple[int, int] | None:
    """The fabric allocation to register for a PAGE view: this process's
    (`allocate_fabric_pool`), else the whole allocation ``view`` lies in -- the
    arena another provider made, a ``umbp_pool`` next to this connector
    (`KVConnectorFactory.allocate_kv_pool`)."""
    if _pool_range is not None or view is None:
        return _pool_range
    storage = view.untyped_storage()
    return storage.data_ptr(), storage.nbytes()


def page_table(
    regions: Sequence[Any],
    num_blocks: int,
    pool: tuple[int, int] | None = None,
) -> tuple[int, int, list[tuple[int, int, str]]]:
    """``(pool base, pool bytes, [(offset, bytes per block, role)])`` of ``regions``.

    ``regions`` are the published PAGE regions (``KVTransferRegion``), ``pool``
    the fabric allocation they must live in, by default the one this process
    made (`allocate_fabric_pool`). Raises unless every region is forward
    indexed, holds exactly ``num_blocks`` blocks, and lies inside the pool,
    and unless no two regions overlap: a region outside the pool has no fabric
    handle to reach it, and two overlapping ones would write the same bytes
    twice in one batch.
    """
    if pool is None:
        pool = _pool_range
    if pool is None:
        raise RuntimeError(
            "protocol fabric: this process allocated no fabric KV pool; "
            "the paged pool must come from MoRIIOConnector.allocate_kv_pool"
        )
    base, size = pool
    entries = []
    for region in regions:
        role = region.semantic_role or ""
        if region.reverse_indexed:
            raise NotImplementedError(
                f"protocol fabric addresses PAGE blocks forward only; "
                f"region {role!r} is reverse indexed"
            )
        entries.append((int(region.base_addr) - base, int(region.unit_bytes), role))
        if int(region.total_bytes) != num_blocks * int(region.unit_bytes):
            raise ValueError(
                f"PAGE region {role!r} holds {region.total_bytes} B, not "
                f"{num_blocks} blocks of {region.unit_bytes} B"
            )
    check_page_table(entries, num_blocks, size, "local")
    return base, size, entries


def check_page_table(
    entries: Sequence[tuple[int, int, str]],
    num_blocks: int,
    pool_bytes: int,
    side: str,
) -> None:
    """Raise unless every ``(offset, unit, role)`` region of ``num_blocks``
    blocks lies inside ``pool_bytes`` and no two of them overlap."""
    if not entries:
        raise ValueError(f"{side} PAGE table is empty")
    if num_blocks <= 0:
        raise ValueError(f"{side} PAGE table has {num_blocks} blocks")
    spans = []
    for offset, unit, role in entries:
        end = offset + num_blocks * unit
        if unit <= 0 or offset < 0 or end > pool_bytes:
            raise ValueError(
                f"{side} PAGE region {role!r} [{offset}, {end}) of {num_blocks} "
                f"blocks of {unit} B is not inside its {pool_bytes} B fabric pool"
            )
        spans.append((offset, end, role))
    spans.sort()
    for (_, end, role), (start, _, next_role) in itertools.pairwise(spans):
        if start < end:
            raise ValueError(f"{side} PAGE regions {role!r} and {next_role!r} overlap")


def slot_table(
    regions: Sequence[Any],
    num_slots: int,
    pool: tuple[int, int],
    pages: Sequence[tuple[int, int, str]],
    num_blocks: int,
) -> list[tuple[int, int, str]]:
    """``[(offset, bytes per slot, role)]`` of the slot regions ``regions``.

    ``regions`` are a per-request state's ``slot_regions`` (``KVTransferRegion``,
    unit ``i`` the state of slot ``i``), ``pool`` the fabric allocation
    `page_table` found for the PAGE table ``pages`` of ``num_blocks`` blocks.
    A slot moves on the pool's one descriptor in the batch of its request's
    blocks (`slot_batch`), so the provider carves the state from that
    allocation, past the PAGE regions. Raises unless every region is forward
    indexed, holds exactly ``num_slots`` slots and lies inside the pool, and
    unless none overlaps another slot region or a PAGE region
    (`check_slot_table`).
    """
    base, size = pool
    entries = []
    for region in regions:
        role = region.semantic_role or ""
        if region.reverse_indexed:
            raise NotImplementedError(
                f"protocol fabric addresses state slots forward only; slot "
                f"region {role!r} is reverse indexed"
            )
        if int(region.total_bytes) != num_slots * int(region.unit_bytes):
            raise ValueError(
                f"slot region {role!r} holds {region.total_bytes} B, not "
                f"{num_slots} slots of {region.unit_bytes} B"
            )
        entries.append((int(region.base_addr) - base, int(region.unit_bytes), role))
    check_slot_table(entries, num_slots, size, "local", pages, num_blocks)
    return entries


def check_slot_table(
    entries: Sequence[tuple[int, int, str]],
    num_slots: int,
    pool_bytes: int,
    side: str,
    pages: Sequence[tuple[int, int, str]] = (),
    num_blocks: int = 0,
) -> None:
    """Raise unless every ``(offset, unit, role)`` slot region of ``num_slots``
    slots lies inside ``pool_bytes`` and overlaps neither another slot region
    nor one of the PAGE regions ``pages`` of ``num_blocks`` blocks: a push
    writes both in one batch, whose copies run concurrently."""
    if num_slots <= 0:
        raise ValueError(f"{side} slot table has {num_slots} slots")
    spans = []
    for offset, unit, role in entries:
        end = offset + num_slots * unit
        if unit <= 0 or offset < 0 or end > pool_bytes:
            raise ValueError(
                f"{side} slot region {role!r} [{offset}, {end}) of {num_slots} "
                f"slots of {unit} B is not inside its {pool_bytes} B fabric pool: "
                "the state must be carved from the registered KV allocation"
            )
        spans.append((offset, end, role))
    spans += [
        (offset, offset + num_blocks * unit, role) for offset, unit, role in pages
    ]
    spans.sort()
    for (_, end, role), (start, _, next_role) in itertools.pairwise(spans):
        if start < end:
            raise ValueError(f"{side} regions {role!r} and {next_role!r} overlap")


def page_batch(
    local_regions: Sequence[tuple[int, int]],
    remote_regions: Sequence[tuple[int, int]],
    src_blocks: Sequence[int],
    dst_blocks: Sequence[int],
    local_num_blocks: int,
    remote_num_blocks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool-relative ``(local offsets, remote offsets, sizes)`` of one push, in
    destination order.

    Moves block ``src_blocks[i]`` of every local region, given as ``(offset in
    the pool, bytes per block)``, into block ``dst_blocks[i]`` of the remote
    region at the same position. Runs of blocks contiguous on both sides go as
    one segment per region. Raises when the tables do not pair, when a block
    id is outside its side's pool (an id past the end would address the next
    region), or when ``dst_blocks`` names a block twice (the copies of one
    fabric batch run concurrently).
    """
    if len(local_regions) != len(remote_regions):
        raise ValueError(
            f"{len(local_regions)} local PAGE regions against "
            f"{len(remote_regions)} remote ones"
        )
    src, dst = _checked_blocks(
        src_blocks, dst_blocks, local_num_blocks, remote_num_blocks
    )
    run_src, run_dst, run_len = coalesce_contiguous(src, dst, np.ones_like(src))
    order = sorted(range(len(remote_regions)), key=lambda i: remote_regions[i][0])
    for i in order:
        l_unit, r_unit = local_regions[i][1], remote_regions[i][1]
        if l_unit != r_unit:
            raise ValueError(
                f"PAGE region {i}: {l_unit} B per block here, {r_unit} B remote"
            )
    # One array operation over all regions, not three per region: numpy drops
    # the GIL for it, and a push has hundreds of regions.
    local = np.array([local_regions[i] for i in order], np.int64).reshape(-1, 2, 1)
    remote = np.array([remote_regions[i] for i in order], np.int64).reshape(-1, 2, 1)
    unit = local[:, 1]
    return (
        (local[:, 0] + run_src * unit).reshape(-1),
        (remote[:, 0] + run_dst * unit).reshape(-1),
        (run_len * unit).reshape(-1),
    )


def _concatenated(*columns: list[np.ndarray]) -> tuple[np.ndarray, ...]:
    """Each column's arrays as one (empty without any)."""
    return tuple(
        np.concatenate(c) if c else np.empty(0, dtype=np.int64) for c in columns
    )


def slot_batch(
    local_regions: Sequence[tuple[int, int]],
    remote_regions: Sequence[tuple[int, int]],
    src_slot: int,
    dst_slot: int,
    local_num_slots: int,
    remote_num_slots: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool-relative ``(local offsets, remote offsets, sizes)`` moving state slot
    ``src_slot`` of every local slot region, given as ``(offset in the pool,
    bytes per slot)``, whole into slot ``dst_slot`` of the remote region at the
    same position: one segment a region, in destination order.

    Whole, so only between equal TP sizes. Raises when the tables do not pair,
    when a region's slot differs in size, or when a slot is outside its side's
    pool (a slot past the end would address the next region).
    """
    if len(local_regions) != len(remote_regions):
        raise ValueError(
            f"{len(local_regions)} local slot regions against "
            f"{len(remote_regions)} remote ones"
        )
    for name, slot, limit in (
        ("source", src_slot, local_num_slots),
        ("destination", dst_slot, remote_num_slots),
    ):
        if not 0 <= slot < limit:
            raise ValueError(
                f"{name} state slot {slot} is outside its pool of {limit} slots"
            )
    local_offs, remote_offs, sizes = [], [], []
    for i, ((l_off, l_unit), (r_off, r_unit)) in enumerate(
        zip(local_regions, remote_regions)
    ):
        if l_unit != r_unit:
            raise ValueError(
                f"slot region {i}: {l_unit} B per slot here, {r_unit} B remote"
            )
        local_offs.append(l_off + src_slot * l_unit)
        remote_offs.append(r_off + dst_slot * l_unit)
        sizes.append(l_unit)
    order = np.argsort(remote_offs, kind="stable")
    return tuple(
        np.asarray(column, dtype=np.int64)[order]
        for column in (local_offs, remote_offs, sizes)
    )


def merged_batch(
    *batches: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``batches``' segments as one batch, in destination order."""
    l_offs, r_offs, sizes = _concatenated(*(list(column) for column in zip(*batches)))
    order = np.argsort(r_offs, kind="stable")
    return l_offs[order], r_offs[order], sizes[order]


def _checked_blocks(
    src_blocks: Sequence[int],
    dst_blocks: Sequence[int],
    local_num_blocks: int,
    remote_num_blocks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The block ids as arrays, the pairs in destination order; raises unless
    they pair one to one, lie inside their pools, and name no destination
    twice."""
    if len(src_blocks) != len(dst_blocks):
        raise ValueError(
            f"{len(src_blocks)} source blocks for {len(dst_blocks)} destinations"
        )
    src = np.asarray(src_blocks, dtype=np.int64).reshape(-1)
    dst = np.asarray(dst_blocks, dtype=np.int64).reshape(-1)
    for name, ids, limit in (
        ("source", src, local_num_blocks),
        ("destination", dst, remote_num_blocks),
    ):
        bad = ids[(ids < 0) | (ids >= limit)]
        if bad.size:
            raise ValueError(
                f"{name} blocks {bad[:8].tolist()} are outside its pool of "
                f"{limit} blocks"
            )
    if np.unique(dst).size != dst.size:
        values, counts = np.unique(dst, return_counts=True)
        raise ValueError(
            f"destination blocks {values[counts > 1][:8].tolist()} appear more "
            f"than once among the {dst.size} a fabric batch writes; its copies "
            "run concurrently, so they must not overlap"
        )
    order = np.argsort(dst, kind="stable")
    return src[order], dst[order]


def unit_batch(
    local_regions: Sequence[tuple[int, int]],
    remote_regions: Sequence[tuple[int, int]],
    targets: Sequence[int],
    cuts: Sequence[np.ndarray],
    src_blocks: Sequence[int],
    dst_blocks: Sequence[int],
    local_num_blocks: int,
    remote_num_blocks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool-relative ``(local offsets, remote offsets, sizes)`` of a push paired
    by unit rather than by position, in destination order.

    Local region ``i`` lands in remote region ``targets[i]``; ``cuts[i]`` is
    its ``[src offset, dst offset, bytes]`` rows within one block
    (`consumer_head_slices`), which must fill the remote block in order, so
    every byte of a destination block is written exactly once. A PP stage
    holds some of the consumer's regions and a TP1 stage cuts each consumer
    rank its KV heads. Segments contiguous on both sides are merged; the same
    block checks as `page_batch` apply.
    """
    if not (len(local_regions) == len(targets) == len(cuts)):
        raise ValueError(
            f"{len(local_regions)} local PAGE regions, {len(targets)} targets, "
            f"{len(cuts)} cuts"
        )
    if len(set(targets)) != len(targets):
        raise ValueError("two local PAGE regions land in one remote region")
    src, dst = _checked_blocks(
        src_blocks, dst_blocks, local_num_blocks, remote_num_blocks
    )
    for i, c in enumerate(targets):
        if not 0 <= c < len(remote_regions):
            raise ValueError(
                f"PAGE region {i} lands in remote region {c} of "
                f"{len(remote_regions)}"
            )
    local_offs, remote_offs, sizes = [], [], []
    for i in sorted(range(len(targets)), key=lambda i: remote_regions[targets[i]][0]):
        (l_off, l_unit), c = local_regions[i], targets[i]
        r_off, r_unit = remote_regions[c]
        rows = np.asarray(cuts[i], dtype=np.int64).reshape(-1, 3)
        ends = np.cumsum(rows[:, 2])
        if (
            rows[:, 0].min() < 0
            or (rows[:, 0] + rows[:, 2]).max() > l_unit
            or not np.array_equal(rows[:, 1], ends - rows[:, 2])
            or int(ends[-1]) != r_unit
        ):
            raise ValueError(
                f"PAGE region {i}: rows {rows.tolist()[:4]} do not fill remote "
                f"region {c}'s {r_unit}-byte block in order from a "
                f"{l_unit}-byte one"
            )
        seg_src = (l_off + src[:, None] * l_unit + rows[None, :, 0]).reshape(-1)
        seg_dst = (r_off + dst[:, None] * r_unit + rows[None, :, 1]).reshape(-1)
        seg_len = np.broadcast_to(rows[None, :, 2], (src.size, len(rows))).reshape(-1)
        seg_src, seg_dst, seg_len = coalesce_contiguous(seg_src, seg_dst, seg_len)
        local_offs.append(seg_src)
        remote_offs.append(seg_dst)
        sizes.append(seg_len)
    return _concatenated(local_offs, remote_offs, sizes)


def unit_batch_arrays(
    local_regions: Sequence[tuple[int, int]],
    remote_regions: Sequence[tuple[int, int]],
    targets: Sequence[int],
    cuts: Sequence[np.ndarray],
    src_blocks: Sequence[int],
    dst_blocks: Sequence[int],
    local_num_blocks: int,
    remote_num_blocks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`unit_batch`, the same segments in the same order, without its dozen
    array operations per region, which hold the GIL: a cut push has hundreds
    of regions (ATOM_MORIIO_PLAN_ARRAYS).

    A region moved whole merges its blocks run by run; a cut one gives each of
    its rows for each block, and none of them merge. Neighbouring regions with
    as many rows a block are filled together. Whatever is neither (a bad table
    included, which `unit_batch` refuses) goes through `unit_batch`.
    """
    args = (local_regions, remote_regions, targets, cuts)
    blocks = (src_blocks, dst_blocks, local_num_blocks, remote_num_blocks)
    if (
        not (len(local_regions) == len(targets) == len(cuts) > 0)
        or len(set(targets)) != len(targets)
        or not all(0 <= c < len(remote_regions) for c in targets)
        or not all(c.ndim == 2 and c.shape[1] == 3 and len(c) for c in cuts)
    ):
        return unit_batch(*args, *blocks)
    order = sorted(range(len(targets)), key=lambda i: remote_regions[targets[i]][0])
    l_off, l_unit = np.array([local_regions[i] for i in order], np.int64).T
    r_off, r_unit = np.array([remote_regions[targets[i]] for i in order], np.int64).T
    at, to, size = np.concatenate([cuts[i] for i in order]).astype(np.int64).T
    count = np.array([len(cuts[i]) for i in order])
    end = np.cumsum(count)
    first, last = end - count, end - 1
    inner = np.ones(at.size, dtype=bool)
    inner[first] = False
    inner = np.flatnonzero(inner)  # rows with a row before them in their region
    span = at[last] + size[last] - at[first]
    whole = (count == 1) & (size[first] == l_unit)
    if (
        (at < 0).any()
        or (size <= 0).any()
        or (at + size > np.repeat(l_unit, count)).any()
        or to[first].any()
        or (to[inner] != to[inner - 1] + size[inner - 1]).any()
        or (to[last] + size[last] != r_unit).any()
        # Cut rows that would merge, within a block or with the next one.
        or (at[inner] == at[inner - 1] + size[inner - 1]).any()
        or (~whole & ((span == 0) | (span == l_unit))).any()
    ):
        return unit_batch(*args, *blocks)
    src, dst = _checked_blocks(*blocks)
    run_src, run_dst, run_len = coalesce_contiguous(src, dst, np.ones_like(src))
    total = int(np.where(whole, run_src.size, src.size * count).sum())
    out = l_offs, r_offs, sizes = tuple(np.empty(total, np.int64) for _ in range(3))
    kind = np.where(whole, 0, count)
    edges = [0, *(np.flatnonzero(np.diff(kind)) + 1).tolist(), len(order)]
    done = 0
    for a, b in itertools.pairwise(edges):
        rows, n = slice(first[a], end[b - 1]), int(count[a])
        if whole[a]:
            s, d, length = run_src, run_dst, run_len
        else:
            s, d, length = src, dst, np.ones(1, np.int64)
        shape = (b - a, s.size, n)
        part = slice(done, done + (b - a) * s.size * n)
        done = part.stop
        lo, ro, sz = (column[part].reshape(shape) for column in out)

        def rowwise(values: np.ndarray, to_shape=(b - a, 1, n)) -> np.ndarray:
            return values.reshape(to_shape)

        unit = l_unit[a:b, None, None]
        np.add(s[:, None] * unit, rowwise(at[rows]) + l_off[a:b, None, None], out=lo)
        unit = r_unit[a:b, None, None]
        np.add(d[:, None] * unit, rowwise(to[rows]) + r_off[a:b, None, None], out=ro)
        sz[...] = length[:, None] * rowwise(size[rows])
    return l_offs, r_offs, sizes


def desc_fabric_info(packed_desc: bytes) -> tuple[bool, int]:
    """``(has a fabric handle, vPOD id)`` of a packed MemoryDesc."""
    fields = msgpack.unpackb(packed_desc, raw=True)
    handle = fields[_DESC_FABRIC_HANDLE]
    return bool(handle) and any(handle), int(fields[_DESC_VPOD_ID])


def desc_size(packed_desc: bytes) -> int:
    """Bytes a packed MemoryDesc registers."""
    return int(msgpack.unpackb(packed_desc, raw=True)[_DESC_SIZE])
