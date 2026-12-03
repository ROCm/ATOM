# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Preemption by swap: a preempted sequence's exact state, parked in host memory.

``--preemption-mode swap`` replaces the recompute a preemption otherwise costs
(free the blocks, prefill the whole context again later) with a byte copy: the
sequence's paged KV blocks, the partly filled last one included, and its
per-request state slots go to pinned host memory on the worker, and come back
into freshly allocated blocks and slots when the scheduler re-admits it. The
next decode step reads exactly what it would have read had the sequence never
left, so nothing is recomputed. On a P/D decode instance that matters beyond
the one request: a local re-prefill holds every expert-parallel rank in each
MoE layer's dispatch and combine.

What one request's state is, is the P/D handoff's answer, not a second list:
the block-indexed PAGE regions the runner publishes for a KV transfer
(`KVTransferTensors.pages`: the target's paged KV, an indexer cache, a draft's
KV whether it shares the target's pool or has its own) and the slot-indexed
planes the attention backend names in `swap_slot_planes` (for the GDN / KDA
family the planes `relocate_state_slots` moves: conv and recurrent state,
ReplaySSM's records and cursor). A backend with per-request state but no
`swap_slot_planes`, or a pool class neither describes, refuses the mode at
startup rather than swap a partial request.

Two halves, in two processes:

* `SwapSpace` (scheduler) -- host bytes as the scheduler accounts them, at the
  sizing plan's per-block and per-slot cost, so it can decide at schedule time,
  synchronously, whether a victim fits or falls back to recompute.
* `KVSwapEngine` (worker) -- the copies, into and out of a `PinnedHostPool`.

Ordering. The scheduler frees a victim's blocks and slots as it swaps it out,
in the same pass, because the decode loop that preempted it needs that room
now. Every write the forward makes is ordered after the copy that reads them
by the stream they share, but a P/D receive is not: the scheduler hands block
ids to the producer, whose writes land over the fabric on its own clock. So
the copies run synchronously at the end of the scheduling pass
(`Scheduler.schedule` -> the engine's swap executor -> `execute`): the call
returns once every TP rank's copy has completed, before any later pass can
hand a freed block to anybody. The copy waits behind the forward already in
flight, which it must anyway (that forward writes the victim's last tokens);
what it costs over an asynchronous copy is the CPU/GPU overlap of one step.
A swap-in's copy needs no such fence -- its blocks belong to a running
sequence, which only the forward reads -- and runs in the same call because
there is nothing to gain by splitting the two paths.
"""

from __future__ import annotations

import bisect
import logging
import math
import time
from array import array
from dataclasses import dataclass, field

logger = logging.getLogger("atom")

SWAP_OUT = "out"
SWAP_IN = "in"
SWAP_DROP = "drop"

GIB = 1 << 30
# Host pieces start on this boundary so any dtype view of one is aligned.
_PIECE_ALIGN = 256
# Upper bound on one device-side gather or scatter buffer. A swap runs with the
# KV pool full, so its staging must stay small next to the allocator's margin.
_STAGING_CHUNK_BYTES = 32 << 20
# Per slot, bytes a slot plane may hold beyond the plan's entry price: small
# per-slot tensors the sizing plan does not count (ReplaySSM's int32 cursor).
SLOT_SLACK_BYTES = 256
# Per swapped request, the alignment of up to 256 host pieces.
ENTRY_SLACK_BYTES = _PIECE_ALIGN * 256

PREEMPTION_MODES = ("recompute", "repull", "swap")


@dataclass(frozen=True)
class SwapOp:
    """One copy the worker runs, in the order the scheduler queued it.

    ``out`` copies ``block_ids`` and ``slot_ids`` to host under ``req_id``;
    ``in`` copies that entry back into (new) ``block_ids`` and ``slot_ids`` and
    frees it; ``drop`` frees it without copying (an abort while swapped).
    """

    kind: str
    req_id: int
    block_ids: tuple[int, ...] = ()
    slot_ids: tuple[int, ...] = ()


@dataclass
class SwapRecord:
    """What the scheduler keeps of a swapped-out sequence besides its tokens.

    ``hashed`` holds ``(hash, token_ids)`` of each leading block that was
    published in the prefix cache, so the blocks it comes back into are
    published under the same names and the hash chain decode extends
    (`BlockManager.hash_decode_blocks`) continues where it stopped.
    """

    num_blocks: int
    num_slots: int
    nbytes: int
    num_hashed_tokens: int = 0
    hashed: list[tuple[int, array]] = field(default_factory=list)


def swap_unsupported_reason(config) -> str | None:
    """Why ``--preemption-mode swap`` cannot run on this engine, or None.

    Read on the scheduler side, from the sizing plan the workers shipped
    (`pool_entries`), before any request: the two pool classes a swap can copy
    are the paged ``kv`` class and the ``state`` slot class.
    """
    from atom.model_engine.kv_block import STATE_CHECKPOINT_CLASS, STATE_SLOT_CLASS
    from atom.model_ops.attentions.pool_layout.sub_pool_spec import PAGED_CLASS

    if getattr(config, "pipeline_parallel_size", 1) > 1:
        return "pipeline parallelism (each stage holds its own layers' KV)"
    if float(getattr(config, "swap_space_gib", 0) or 0) <= 0:
        return "--swap-space-gib must be positive"
    entries = getattr(config, "pool_entries", None) or {}
    entry_bytes = getattr(config, "pool_entry_bytes", None) or {}
    if not entry_bytes.get(PAGED_CLASS):
        return "no paged KV pool"
    known = {PAGED_CLASS, STATE_SLOT_CLASS, STATE_CHECKPOINT_CLASS}
    other = sorted(name for name, n in entries.items() if n and name not in known)
    if other:
        return f"per-request pool class(es) {other} a swap does not copy"
    return None


class SwapSpace:
    """Scheduler-side ledger of the host bytes swapped-out sequences hold.

    Charged at the sizing plan's cost of a paged block and of a state slot,
    which the worker's actual copy never exceeds (`KVSwapEngine` copies the
    published regions of those same entries), so the worker's pool stays
    within what is accounted here.
    """

    def __init__(self, capacity_bytes: int, block_bytes: int, slot_bytes: int):
        if capacity_bytes <= 0:
            raise ValueError(f"swap capacity must be positive, got {capacity_bytes}")
        if block_bytes <= 0:
            raise ValueError(f"paged block bytes must be positive, got {block_bytes}")
        self.capacity_bytes = int(capacity_bytes)
        self.block_bytes = int(block_bytes)
        self.slot_bytes = int(slot_bytes)
        self.used_bytes = 0
        self.peak_bytes = 0
        self._records: dict[int, SwapRecord] = {}
        # Lifetime counters, reported with the engine status.
        self.swap_outs = 0
        self.swap_ins = 0
        self.drops = 0
        self.refused_full = 0
        self.bytes_out = 0

    @classmethod
    def from_config(cls, config) -> SwapSpace:
        from atom.model_engine.kv_block import STATE_SLOT_CLASS
        from atom.model_ops.attentions.pool_layout.sub_pool_spec import PAGED_CLASS

        entry_bytes = getattr(config, "pool_entry_bytes", None) or {}
        return cls(
            capacity_bytes=int(float(config.swap_space_gib) * GIB),
            block_bytes=int(entry_bytes.get(PAGED_CLASS, 0)),
            slot_bytes=int(entry_bytes.get(STATE_SLOT_CLASS, 0)),
        )

    def __contains__(self, req_id) -> bool:
        return req_id in self._records

    def __len__(self) -> int:
        return len(self._records)

    def bytes_for(self, num_blocks: int, num_slots: int) -> int:
        return (
            num_blocks * self.block_bytes
            + num_slots * (self.slot_bytes + SLOT_SLACK_BYTES)
            + ENTRY_SLACK_BYTES
        )

    def fits(self, num_blocks: int, num_slots: int) -> bool:
        need = self.bytes_for(num_blocks, num_slots)
        if self.used_bytes + need <= self.capacity_bytes:
            return True
        self.refused_full += 1
        return False

    def reserve(self, req_id, record: SwapRecord) -> None:
        if req_id in self._records:
            raise RuntimeError(f"request {req_id} is already swapped out")
        self._records[req_id] = record
        self.used_bytes += record.nbytes
        self.peak_bytes = max(self.peak_bytes, self.used_bytes)
        self.swap_outs += 1
        self.bytes_out += record.nbytes

    def record(self, req_id) -> SwapRecord:
        return self._records[req_id]

    def release(self, req_id, *, swapped_in: bool) -> SwapRecord:
        record = self._records.pop(req_id)
        self.used_bytes -= record.nbytes
        if swapped_in:
            self.swap_ins += 1
        else:
            self.drops += 1
        return record

    def stats(self) -> dict[str, int]:
        return {
            "swap_outs": self.swap_outs,
            "swap_ins": self.swap_ins,
            "swap_drops": self.drops,
            "swap_refused_full": self.refused_full,
            "swapped": len(self._records),
            "swap_used_bytes": self.used_bytes,
            "swap_peak_bytes": self.peak_bytes,
            "swap_bytes_out": self.bytes_out,
        }


class PinnedHostPool:
    """First-fit allocator over lazily allocated (pinned) host arenas.

    Arenas are ``arena_bytes`` each (a piece larger than that gets one of its
    own) and are never returned: the pool is sized by the scheduler's cap and
    pinning is slow, so a freed range is kept for the next swap. ``capacity``
    is soft: the scheduler's ledger already enforces the cap, so a request that
    fragmentation alone would refuse takes a new arena (with a warning) rather
    than fail a copy the scheduler has already committed to.
    """

    def __init__(self, capacity_bytes: int, arena_bytes: int = GIB, pin: bool = True):
        import torch

        self._torch = torch
        self.capacity_bytes = int(capacity_bytes)
        self.arena_bytes = max(_PIECE_ALIGN, int(arena_bytes))
        self.pin = pin
        self._arenas: list = []
        # Per arena, free ranges as two parallel sorted lists (offsets, sizes).
        self._free_off: list[list[int]] = []
        self._free_len: list[list[int]] = []
        self.allocated_bytes = 0
        self.in_use_bytes = 0

    def reserve_arena(self) -> None:
        """Allocate the first arena now, off the first swap's critical path."""
        if not self._arenas:
            self._new_arena(min(self.arena_bytes, max(self.capacity_bytes, 1)))

    def _new_arena(self, nbytes: int) -> int:
        nbytes = _align(nbytes)
        if self.allocated_bytes + nbytes > self.capacity_bytes and self._arenas:
            logger.warning(
                "swap host pool: %.2f GiB allocated, %.2f GiB more past the "
                "%.2f GiB cap (fragmentation)",
                self.allocated_bytes / GIB,
                nbytes / GIB,
                self.capacity_bytes / GIB,
            )
        t0 = time.perf_counter()
        arena = self._torch.empty(nbytes, dtype=self._torch.uint8, pin_memory=self.pin)
        logger.info(
            "swap host pool: arena %d of %.2f GiB in %.1f ms (pinned=%s)",
            len(self._arenas),
            nbytes / GIB,
            (time.perf_counter() - t0) * 1e3,
            self.pin,
        )
        self._arenas.append(arena)
        self._free_off.append([0])
        self._free_len.append([nbytes])
        self.allocated_bytes += nbytes
        return len(self._arenas) - 1

    def alloc(self, nbytes: int) -> tuple[int, int, int]:
        """A ``(arena, offset, size)`` handle for ``nbytes``, aligned."""
        size = _align(max(1, nbytes))
        for a in range(len(self._arenas)):
            lens = self._free_len[a]
            for i, length in enumerate(lens):
                if length >= size:
                    return self._take(a, i, size)
        a = self._new_arena(max(self.arena_bytes, size))
        return self._take(a, 0, size)

    def _take(self, a: int, i: int, size: int) -> tuple[int, int, int]:
        offs, lens = self._free_off[a], self._free_len[a]
        off = offs[i]
        if lens[i] == size:
            del offs[i], lens[i]
        else:
            offs[i] += size
            lens[i] -= size
        self.in_use_bytes += size
        return (a, off, size)

    def free(self, handle: tuple[int, int, int]) -> None:
        a, off, size = handle
        offs, lens = self._free_off[a], self._free_len[a]
        i = bisect.bisect_left(offs, off)
        if i < len(offs) and offs[i] == off:
            raise RuntimeError(f"swap host range {handle} freed twice")
        offs.insert(i, off)
        lens.insert(i, size)
        # Coalesce with the right, then the left neighbour.
        if i + 1 < len(offs) and offs[i] + lens[i] == offs[i + 1]:
            lens[i] += lens[i + 1]
            del offs[i + 1], lens[i + 1]
        if i > 0 and offs[i - 1] + lens[i - 1] == offs[i]:
            lens[i - 1] += lens[i]
            del offs[i], lens[i]
        self.in_use_bytes -= size

    def view(self, handle: tuple[int, int, int], nbytes: int):
        a, off, _ = handle
        return self._arenas[a][off : off + nbytes]

    def free_bytes(self) -> int:
        return sum(sum(lens) for lens in self._free_len)


def _align(n: int) -> int:
    return (n + _PIECE_ALIGN - 1) // _PIECE_ALIGN * _PIECE_ALIGN


@dataclass
class _HostEntry:
    handles: list[tuple[int, int, int]]
    num_blocks: int
    num_slots: int
    nbytes: int


class KVSwapEngine:
    """Worker-side swap copies over a fixed set of planes.

    ``page_planes``: tensors indexed by scheduler block id on dim 0, one row a
    block (a published PAGE view, ``[num_blocks, unit_bytes]``).
    ``slot_planes``: ``(tensor, dim)`` pairs indexed by state slot on ``dim``
    (0 or 1; layer-major caches are ``(layer, slot, ...)``).

    Each plane's share of a request is gathered on the device into a bounded
    staging buffer and copied to its own host piece, and scattered back the
    same way. All copies are on the current stream, which is the forward's;
    `execute` returns after synchronizing it.
    """

    def __init__(
        self,
        page_planes: list,
        slot_planes: list[tuple[object, int]],
        capacity_bytes: int,
        *,
        pin: bool = True,
        arena_bytes: int = GIB,
        staging_bytes: int = _STAGING_CHUNK_BYTES,
        verify: bool = False,
    ):
        for t in page_planes:
            if t.dim() != 2 or not t.is_contiguous():
                raise ValueError(
                    f"a page plane must be a contiguous [blocks, bytes] view, got "
                    f"shape {tuple(t.shape)}"
                )
        for t, dim in slot_planes:
            if dim not in (0, 1) or t.dim() <= dim:
                raise ValueError(
                    f"slot plane of shape {tuple(t.shape)} has no slot dim {dim}"
                )
        if len(page_planes) + len(slot_planes) > ENTRY_SLACK_BYTES // _PIECE_ALIGN:
            raise ValueError(
                f"{len(page_planes) + len(slot_planes)} planes exceed the "
                "alignment slack the scheduler charges a swapped request"
            )
        self.page_planes = list(page_planes)
        self.slot_planes = list(slot_planes)
        self.staging_bytes = max(1, int(staging_bytes))
        # ATOM_SWAP_VERIFY: per request, one digest per plane of what it left
        # with, compared with what it comes back to.
        self.verify = verify
        self._digests: dict[int, list[str]] = {}
        self.verified_ok = 0
        self.verify_mismatch = 0
        self.host = PinnedHostPool(capacity_bytes, arena_bytes=arena_bytes, pin=pin)
        self._entries: dict[int, _HostEntry] = {}
        self.bytes_per_block = sum(t.shape[1] * t.element_size() for t in page_planes)
        self.bytes_per_slot = sum(
            _per_slot_bytes(t, dim) for t, dim in self.slot_planes
        )
        self.device = (
            page_planes[0].device
            if page_planes
            else (slot_planes[0][0].device if slot_planes else None)
        )

    @classmethod
    def from_runner(cls, runner, transfer_tensors) -> KVSwapEngine:
        """The planes of this runner's pools, or a refusal naming what is missing."""
        from atom.model_engine.kv_block import STATE_SLOT_CLASS
        from atom.model_ops.attentions.pool_layout.sub_pool_spec import PAGED_CLASS

        config = runner.config
        plan = runner.pool_plan
        if transfer_tensors is None or not transfer_tensors.pages:
            raise NotImplementedError(
                "--preemption-mode swap needs the paged KV published as PAGE "
                "regions (get_kv_transfer_tensors); this backend publishes none. "
                "Use --preemption-mode recompute."
            )
        num_blocks = int(config.num_kvcache_blocks)
        page_planes = []
        for page in transfer_tensors.pages:
            view = page.view
            role = page.region.semantic_role
            if view is None:
                raise NotImplementedError(
                    f"PAGE region {role!r} has no tensor view to swap from; "
                    "use --preemption-mode recompute"
                )
            view = view.reshape(view.shape[0], -1)
            if view.shape[0] != num_blocks:
                raise RuntimeError(
                    f"PAGE region {role!r} holds {view.shape[0]} blocks, the "
                    f"scheduler addresses {num_blocks}"
                )
            page_planes.append(view)
        slot_planes: list = []
        num_slots = int(plan.entries.get(STATE_SLOT_CLASS, 0) or 0)
        if num_slots:
            planes_of = getattr(runner.attn_metadata_builder, "swap_slot_planes", None)
            if planes_of is None:
                raise NotImplementedError(
                    f"{type(runner.attn_metadata_builder).__name__} keeps "
                    "per-request state but names no swap_slot_planes; use "
                    "--preemption-mode recompute"
                )
            slot_planes = list(planes_of())
        from atom.utils import envs

        engine = cls(
            page_planes,
            slot_planes,
            int(float(config.swap_space_gib) * GIB),
            verify=envs.ATOM_SWAP_VERIFY,
        )
        block_cost = int(plan.entry_bytes.get(PAGED_CLASS, 0))
        slot_cost = int(plan.entry_bytes.get(STATE_SLOT_CLASS, 0))
        # The scheduler charges the plan's cost; a copy larger than that would
        # let the host pool outgrow the ledger.
        if engine.bytes_per_block > block_cost or (
            num_slots and engine.bytes_per_slot > slot_cost + SLOT_SLACK_BYTES
        ):
            raise RuntimeError(
                f"swap copies {engine.bytes_per_block} B a block and "
                f"{engine.bytes_per_slot} B a slot, above the plan's "
                f"{block_cost} / {slot_cost} B the scheduler accounts"
            )
        logger.info(
            "KV swap: %d page planes (%d of %d B a block), %d slot planes "
            "(%d of %d B a slot), host cap %.1f GiB",
            len(page_planes),
            engine.bytes_per_block,
            block_cost,
            len(slot_planes),
            engine.bytes_per_slot,
            slot_cost,
            float(config.swap_space_gib),
        )
        engine.host.reserve_arena()
        return engine

    def __contains__(self, req_id) -> bool:
        return req_id in self._entries

    def execute(self, ops) -> dict:
        """Run ``ops`` in order on the current stream; return once complete."""
        import torch

        on_gpu = self.device is not None and self.device.type == "cuda"
        start = end = None
        if on_gpu:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        t0 = time.perf_counter()
        nbytes = {SWAP_OUT: 0, SWAP_IN: 0}
        for op in ops:
            if op.kind == SWAP_OUT:
                nbytes[SWAP_OUT] += self._swap_out(op)
            elif op.kind == SWAP_IN:
                nbytes[SWAP_IN] += self._swap_in(op)
            elif op.kind == SWAP_DROP:
                self._drop(op.req_id)
            else:
                raise ValueError(f"unknown swap op {op.kind!r}")
        if on_gpu:
            end.record()
            end.synchronize()
            copy_ms = start.elapsed_time(end)
        else:
            copy_ms = (time.perf_counter() - t0) * 1e3
        return {
            "ops": len(ops),
            "bytes_out": nbytes[SWAP_OUT],
            "bytes_in": nbytes[SWAP_IN],
            # Device time from the first copy to the last; the wall time of the
            # call also waits out the forward still in flight.
            "copy_ms": float(copy_ms),
            "wall_ms": (time.perf_counter() - t0) * 1e3,
            "host_in_use_bytes": self.host.in_use_bytes,
            "host_allocated_bytes": self.host.allocated_bytes,
            "verified_ok": self.verified_ok,
            "verify_mismatch": self.verify_mismatch,
        }

    def _digest(self, op: SwapOp) -> list[str]:
        """One digest per plane of ``op``'s blocks / slots as the device holds
        them now: a read of its own, synchronous, independent of the copy."""
        import hashlib

        import torch

        out = []
        for plane, dim, idx, _ in self._pieces(op):
            if idx is None:
                out.append("")
                continue
            data = plane.index_select(dim, idx).contiguous().cpu().view(-1)
            raw = data.view(torch.uint8).numpy()
            out.append(hashlib.blake2b(raw.tobytes(), digest_size=16).hexdigest())
        return out

    def _check_digest(self, op: SwapOp) -> None:
        want = self._digests.pop(op.req_id, None)
        if want is None:
            return
        got = self._digest(op)
        if got == want:
            self.verified_ok += 1
            return
        self.verify_mismatch += 1
        bad = [i for i, (a, b) in enumerate(zip(want, got)) if a != b]
        logger.error(
            "[swap] VERIFY MISMATCH req=%s planes %s of %d (%d page planes first) "
            "blocks=%s slots=%s",
            op.req_id,
            bad,
            len(want),
            len(self.page_planes),
            list(op.block_ids)[:8],
            list(op.slot_ids),
        )

    # ---------------------------------------------------------------- copies

    def _pieces(self, op: SwapOp):
        """Per plane: (plane, dim, index tensor or None, host bytes), in the one
        fixed order both directions walk."""
        blocks = self._index(op.block_ids)
        slots = self._index(op.slot_ids) if self.slot_planes else None
        for t in self.page_planes:
            n = len(op.block_ids)
            yield t, 0, blocks, n * t.shape[1] * t.element_size()
        for t, dim in self.slot_planes:
            n = len(op.slot_ids)
            yield t, dim, slots, n * _per_slot_bytes(t, dim)

    def _index(self, ids):
        import torch

        if not ids:
            return None
        idx = torch.tensor(list(ids), dtype=torch.int64)
        if self.device is not None and self.device.type == "cuda":
            idx = idx.pin_memory().to(self.device, non_blocking=True)
        return idx

    def _swap_out(self, op: SwapOp) -> int:
        if op.req_id in self._entries:
            raise RuntimeError(f"request {op.req_id} is already swapped out")
        if self.verify:
            # Before anything later in this call can write the freed blocks.
            self._digests[op.req_id] = self._digest(op)
        handles = []
        total = 0
        for plane, dim, idx, nbytes in self._pieces(op):
            if idx is None:
                handles.append(None)
                continue
            handle = self.host.alloc(nbytes)
            handles.append(handle)
            self._gather_to_host(plane, dim, idx, self.host.view(handle, nbytes))
            total += nbytes
        self._entries[op.req_id] = _HostEntry(
            handles, len(op.block_ids), len(op.slot_ids), total
        )
        return total

    def _swap_in(self, op: SwapOp) -> int:
        entry = self._entries.pop(op.req_id, None)
        if entry is None:
            raise RuntimeError(f"request {op.req_id} has nothing swapped out")
        if len(op.block_ids) != entry.num_blocks or len(op.slot_ids) != (
            entry.num_slots
        ):
            raise RuntimeError(
                f"request {op.req_id} swapped out {entry.num_blocks} blocks and "
                f"{entry.num_slots} slots, swap-in names {len(op.block_ids)} and "
                f"{len(op.slot_ids)}"
            )
        for (plane, dim, idx, nbytes), handle in zip(
            self._pieces(op), entry.handles, strict=True
        ):
            if idx is None:
                continue
            self._scatter_from_host(plane, dim, idx, self.host.view(handle, nbytes))
        if self.verify:
            self._check_digest(op)
        # Stream-ordered: a later copy into these ranges runs after this one.
        for handle in entry.handles:
            if handle is not None:
                self.host.free(handle)
        return entry.nbytes

    def _drop(self, req_id) -> None:
        self._digests.pop(req_id, None)
        entry = self._entries.pop(req_id, None)
        if entry is None:
            return
        for handle in entry.handles:
            if handle is not None:
                self.host.free(handle)

    def _chunks(self, plane, dim: int, n: int):
        """Ranges along the gather that keep each staging buffer bounded:
        over the index for dim 0, over the leading (layer) axis for dim 1."""
        row = _per_slot_bytes(plane, dim)
        if dim == 0:
            step = max(1, self.staging_bytes // max(1, row))
            return [(i, min(n, i + step)) for i in range(0, n, step)]
        layers = plane.shape[0]
        per_layer = max(1, n * row // max(1, layers))
        step = max(1, self.staging_bytes // per_layer)
        return [(i, min(layers, i + step)) for i in range(0, layers, step)]

    def _host_shape(self, plane, dim: int, n: int):
        shape = list(plane.shape)
        shape[dim] = n
        return shape

    def _gather_to_host(self, plane, dim: int, idx, host) -> None:
        n = idx.numel()
        dst = host.view(plane.dtype).view(self._host_shape(plane, dim, n))
        for a, b in self._chunks(plane, dim, n):
            if dim == 0:
                dst[a:b].copy_(plane.index_select(0, idx[a:b]), non_blocking=True)
            else:
                dst[a:b].copy_(plane[a:b].index_select(1, idx), non_blocking=True)

    def _scatter_from_host(self, plane, dim: int, idx, host) -> None:
        n = idx.numel()
        src = host.view(plane.dtype).view(self._host_shape(plane, dim, n))
        for a, b in self._chunks(plane, dim, n):
            if dim == 0:
                staged = src[a:b].to(plane.device, non_blocking=True)
                plane.index_copy_(0, idx[a:b], staged)
            else:
                staged = src[a:b].to(plane.device, non_blocking=True)
                plane[a:b].index_copy_(1, idx, staged)


def _per_slot_bytes(t, dim: int) -> int:
    """Bytes one index along ``dim`` covers across the other axes."""
    return t.numel() // max(1, t.shape[dim]) * t.element_size()


def swap_in_reserve_blocks(num_blocks: int) -> int:
    """Free blocks a swap-in leaves for the running batch's own growth."""
    return max(1, math.ceil(0.01 * num_blocks))
