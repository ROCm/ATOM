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

import contextlib
import logging
import time
from typing import Any

import msgpack
import numpy as np
import torch

from atom.kv_transfer.disaggregation.sharded_transfer import coalesce_contiguous
from atom.model_engine.capabilities import pcp_group_size_of
from atom.model_engine.kv_block_pool import KVPoolMemory

logger = logging.getLogger("atom")

# MemoryDesc's msgpack array (mori include/mori/io/common.hpp MSGPACK_DEFINE).
_DESC_FABRIC_HANDLE = 10
_DESC_VPOD_ID = 11


def is_fabric_backend(kv_transfer_config: dict) -> bool:
    raw = kv_transfer_config.get("moriio_backend", "rdma")
    backend = str(raw).lower()
    if backend not in ("rdma", "fabric"):
        raise ValueError(f"moriio_backend must be 'rdma' or 'fabric', got {raw!r}")
    return backend == "fabric"


def validate_fabric_config(config: Any) -> None:
    """Refuse parallel and transfer modes ``moriio_backend`` ``fabric`` does not
    serve."""
    if (
        config.pipeline_parallel_size != 1
        or config.decode_context_parallel_size != 1
        or pcp_group_size_of(config) != 1
    ):
        raise ValueError(
            "moriio_backend fabric requires pipeline_parallel_size=1, "
            "decode_context_parallel_size=1, prefill_context_parallel_size=1, "
            "and sequence_parallel_size=1"
        )
    kv_cfg = config.kv_transfer_config
    if kv_cfg.get("kv_role", "kv_producer") != "kv_producer":
        from atom.utils import envs

        mode = envs.ATOM_MORIIO_MODE or kv_cfg.get("moriio_mode", "read")
        if str(mode).lower() != "write":
            raise ValueError(
                "moriio_backend fabric consumer requires moriio_mode='write' "
                "(or ATOM_MORIIO_MODE=write)"
            )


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

    The allocated pool when one exists (refusing regions outside it), else the
    regions' hull, which must lie in one fabric allocation for the export to
    cover it.
    """
    base = min(b for b, _ in regions)
    end = max(b + n for b, n in regions)
    if _pool_range is not None:
        pool_base, pool_size = _pool_range
        if pool_base <= base and end <= pool_base + pool_size:
            return pool_base, pool_size
        raise RuntimeError(
            f"MoRIIO fabric: transfer regions [{base:#x}, {end:#x}) are not all "
            f"inside the fabric KV pool [{pool_base:#x}, {pool_base + pool_size:#x})"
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
    local_slot: int = -1,
    remote_slot: int = -1,
) -> tuple[list[int], list[int], list[int]]:
    """Pool-relative ``(local_offsets, remote_offsets, sizes)`` for one fabric
    push from ``local_block_ids`` into ``remote_block_ids``, with adjacent
    segments contiguous on both ends merged.

    Block runs are coalesced once and broadcast across forward PAGE regions in
    NumPy so per-request host work stays O(regions + blocks) rather than a
    Python O(regions * blocks) loop. A ``slot`` region moves its one unit from
    ``local_slot`` to ``remote_slot``; ``_Region.offset`` refuses ``-1``.
    """
    repeated = repeated_blocks(remote_block_ids)
    if repeated:
        raise ValueError(
            f"remote blocks {repeated[:8]} appear more than once among the "
            f"{len(remote_block_ids)} a fabric batch writes; its copies run "
            "concurrently, so they must not overlap"
        )
    n = min(len(local_block_ids), len(remote_block_ids))
    if n:
        lb_arr = np.asarray(local_block_ids[:n], dtype=np.int64)
        rb_arr = np.asarray(remote_block_ids[:n], dtype=np.int64)
        lb_min, lb_max = int(lb_arr.min()), int(lb_arr.max())
        rb_min, rb_max = int(rb_arr.min()), int(rb_arr.max())
        run_lb, run_rb, run_len = coalesce_contiguous(
            lb_arr, rb_arr, np.ones(n, dtype=np.int64)
        )
    else:
        run_lb = run_rb = run_len = np.empty(0, dtype=np.int64)

    l_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    s_parts: list[np.ndarray] = []
    p_lbase: list[int] = []
    p_rbase: list[int] = []
    p_unit: list[int] = []
    s_l: list[int] = []
    s_r: list[int] = []
    s_u: list[int] = []

    def flush_pages() -> None:
        if not p_unit:
            return
        if run_len.size:
            units = np.asarray(p_unit, dtype=np.int64)[:, None]
            l_parts.append(
                (np.asarray(p_lbase, dtype=np.int64)[:, None] + units * run_lb).reshape(
                    -1
                )
            )
            r_parts.append(
                (np.asarray(p_rbase, dtype=np.int64)[:, None] + units * run_rb).reshape(
                    -1
                )
            )
            s_parts.append((units * run_len).reshape(-1))
        p_lbase.clear()
        p_rbase.clear()
        p_unit.clear()

    def flush_slots() -> None:
        if not s_u:
            return
        l_parts.append(np.asarray(s_l, dtype=np.int64))
        r_parts.append(np.asarray(s_r, dtype=np.int64))
        s_parts.append(np.asarray(s_u, dtype=np.int64))
        s_l.clear()
        s_r.clear()
        s_u.clear()

    for local, peer, l_base, r_base in zip(
        local_regions, remote_regions, local_offsets, remote_offsets, strict=True
    ):
        if local.kind == "slot":
            flush_pages()
            s_l.append(l_base + local.offset(local_slot))
            s_r.append(r_base + peer.offset(remote_slot))
            s_u.append(local.unit)
            continue
        flush_slots()
        if local.reverse or peer.reverse:
            raise ValueError(
                f"region {local.name}: moriio_backend fabric addresses regions "
                "forward only"
            )
        if n:
            local_limit = local.total // local.unit
            if lb_min < 0 or lb_max >= local_limit:
                bad = next(b for b in local_block_ids[:n] if not 0 <= b < local_limit)
                local.offset(bad)
            peer_limit = peer.total // peer.unit
            if rb_min < 0 or rb_max >= peer_limit:
                bad = next(b for b in remote_block_ids[:n] if not 0 <= b < peer_limit)
                peer.offset(bad)
        p_lbase.append(l_base)
        p_rbase.append(r_base)
        p_unit.append(local.unit)
    flush_pages()
    flush_slots()

    if not l_parts:
        return [], [], []
    merged = coalesce_contiguous(
        l_parts[0] if len(l_parts) == 1 else np.concatenate(l_parts),
        r_parts[0] if len(r_parts) == 1 else np.concatenate(r_parts),
        s_parts[0] if len(s_parts) == 1 else np.concatenate(s_parts),
    )
    return tuple(a.tolist() for a in merged)
