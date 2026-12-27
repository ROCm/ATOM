# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Windows of the sliding layers kept as PAGE units: the scheduler side of the SWA window checkpoint.

The window pool (`swa_window.py`) holds the sliding layers' KV of the requests that run, plus whatever slid out of them and is still
valid.  What a *finished* request leaves for the next turn of its conversation (the window behind its prompt's end and the one behind its
output's end) used to be pinned into that pool as retained tails, sized for a fixed number of them.  Here it is a checkpoint: the bytes of
the window's pages, scattered into `units_per_checkpoint` units of the paged pool ("kv": the units a full-attention block is made of),
filed under the content hash of the boundary's last block.  A unit that holds a checkpoint is one the prefix cache does not hold, and the
two compete in one LRU (`PageUnitCheckpointStore.ensure_free_units` against `BlockPool._take_free`): whichever was used last stays.

This is `PagedStateCheckpointCoordinator` minus the Active Slot.  A request has no slot here, the "slot" of a checkpoint is the list of
window pages it is copied out of and back into, so the ops carry that list (`WindowStoreOp.pages`, `WindowRestoreOp.pages`) where a state
op carries a slot id, and the index, the units, the LRU and the pins are the same `PageUnitCheckpointStore`.

    save(h, pages)       a finished request's window is to be kept under `h`; the units are taken at the next drain, the copy rides that batch
    restore(h, pages)    a request that claimed a hit at `h` found its window gone from the pool: copy the checkpoint into `pages`
    take_ops()           the batch being built drains the stores and restores queued since the last one
    complete_previous_batch()   the batch that carried them was issued: a store becomes findable, a restore gives its pin back

The runner issues a batch's stores before its restores, in separate launches: a restore may write a page that a store of the same drain
reads (the finished request's page, taken for the new request's window), and one launch has no order between its spans.

No torch here: the copy itself is `AiterAttentionMetadataBuilder.execute_swa_window_copies`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    PageUnitCheckpointStore,
)
from atom.model_engine.swa_window import ADMIT_MULTIPLE

#: boundaries remembered as ever filed (`SwaWindowCheckpoints.miss_reason`)
_FILED_MAX = 400_000


@dataclass(frozen=True)
class WindowStoreOp:
    """Scatter the window of `pages` (window order, `NULL_PAGE` where the boundary is nearer the start than a window) into `unit_ids`."""

    pages: tuple[int, ...]
    unit_ids: tuple[int, ...]
    total_bytes: int
    layout_id: str


@dataclass(frozen=True)
class WindowRestoreOp:
    """Gather the image in `unit_ids` back into `pages`; `NULL_PAGE` entries (the request holds that block's page already) are written to the
    scratch page, which nothing reads."""

    pages: tuple[int, ...]
    unit_ids: tuple[int, ...]
    total_bytes: int
    layout_id: str


class SwaWindowCheckpoints:
    def __init__(
        self,
        pool: BlockPool,
        spec: PagedStateCheckpointSpec,
        window_blocks: int,
        enabled: bool = True,
    ):
        if window_blocks < 1:
            raise ValueError("a window checkpoint covers at least one block")
        self.enabled = enabled
        self.pool = pool
        self.spec = spec
        self.window_blocks = window_blocks
        self.store = PageUnitCheckpointStore(pool, spec, owner_kind="window-checkpoint")
        # boundaries a window was ever filed at, oldest first: what tells a hit that lost its window because none was ever kept from one whose image was given up
        self._filed: OrderedDict[int, None] = OrderedDict()
        # hash -> the window pages to copy out, in the order the saves were asked; begun (units taken) when the batch is built
        self._pending: dict[int, tuple[int, ...]] = {}
        # the window pages of each restore `store.begin_restore` queued, in the same order
        self._restore_pages: list[tuple[int, ...]] = []
        self.saves_asked = 0
        self.saves_duplicate = 0
        self.saves_kept = 0
        self.saves_dropped = 0
        self.restores = 0
        self.orphaned = 0
        self.admitted = 0
        self.admit_refused = 0  # a window not worth the pool it would take (short prompt, or the images already take their share)
        self.tail_leased = 0  # images pinned for the offload tier to read out as Store tails (`lease_source`)
        self.peak_units = 0

    # ------------------------------------------------------------------ queries
    @property
    def units_per_checkpoint(self) -> int:
        return self.store.units_per_checkpoint

    def contains(self, h: int) -> bool:
        """A READY image is held under `h` (a checkpoint still being copied is not one: a restore from it would read units nobody wrote)."""
        return self.enabled and self.store.contains(h)

    def holds(self, h: int) -> bool:
        """An image under `h` is READY, being copied, or asked for (a save not yet begun): it is, or soon will be, there."""
        return self.enabled and (
            h in self._pending or self.store.contains_or_pending(h)
        )

    def fate(self, h: int) -> str:
        """`"ready"` (an image can be read now), `"pending"` (asked for or being copied) or `"none"` (never filed, evicted, or dropped for want of units)."""
        if not self.enabled:
            return "none"
        if self.store.contains(h):
            return "ready"
        if h in self._pending or h in self.store._pending_by_hash:
            return "pending"
        return "none"

    def rightmost(self, hashes, hi: int, lo: int = 0) -> int:
        """Largest boundary b in (`lo`, `hi`] (in blocks) whose last block's hash `hashes[b - 1]` has a READY image; `lo` if none."""
        if not self.enabled or not self.store.hash_to_checkpoint:
            return lo
        lookup = self.store.lookup
        for b in range(min(hi, len(hashes)), lo, -1):
            if lookup(hashes[b - 1]) >= 0:
                return b
        return lo

    def miss_reason(self, hashes, hi: int, lo: int) -> str:
        """Why no window serves a hit of `hi` blocks beyond `lo`: the rightmost boundary in (`lo`, `hi`] a window was ever filed at says -- `dropped` (its image was
        given up: ranked out, its block reused, or no unit to spare), `pending` (not READY yet), or `never` (no request kept a window there).
        """
        filed = self._filed
        for b in range(min(hi, len(hashes)), lo, -1):
            h = hashes[b - 1]
            if h in filed:
                return (
                    "pending"
                    if (h in self._pending or h in self.store._pending_by_hash)
                    else "dropped"
                )
        return "never"

    def units_held(self) -> int:
        """PAGE units the images take: READY ones and those begun (`begin_store`) but not yet READY, plus the saves asked and not yet begun."""
        return (
            sum(len(r.unit_ids) for r in self.store.records.values())
            + len(self._pending) * self.units_per_checkpoint
        )

    def occupancy(self) -> float:
        """Share of the paged pool the images take."""
        return self.units_held() / max(1, int(self.pool.num_usable_blocks))

    def admit(self, boundary_tokens: int, block_tokens: int) -> bool:
        """Whether a window at a boundary `boundary_tokens` deep is worth the units of a checkpoint: what the next turn skips (the prompt up to
        the boundary, which only a window there lets it resume over) against the KV capacity the image takes (`units x block_tokens`), by
        `ADMIT_MULTIPLE`.  Only a value test: how many images the pool holds is decided by the one LRU they share with the cached blocks
        (`PageUnitCheckpointStore.ensure_free_units`), never by a quota.
        """
        if boundary_tokens < ADMIT_MULTIPLE * self.units_per_checkpoint * block_tokens:
            self.admit_refused += 1
            return False
        self.admitted += 1
        return True

    def touch(self, h: int) -> None:
        self.store.touch(h)

    def demote(self, h: int) -> None:
        """Make the image under `h` the first to be evicted (False from the store, which keeps an image restored more than once, is ignored)."""
        self.store.demote(h)

    def has_available_units(
        self, count: int, protected_hash: int | None = None
    ) -> bool:
        return self.store.has_available_units(count, protected_hash)

    def ensure_free_units(self, count: int) -> bool:
        return self.store.ensure_free_units(count)

    # ------------------------------------------------------------------ keeping and restoring
    def save(self, h: int, pages) -> bool:
        """File the window held in `pages` under `h`; False when it is not worth a copy (already kept or on its way, or not a whole window)."""
        if not self.enabled or h == -1:
            return False
        self.saves_asked += 1
        if len(pages) != self.window_blocks:
            return False
        if h in self._pending or self.store.contains_or_pending(h):
            self.saves_duplicate += 1
            return False
        self._pending[h] = tuple(pages)
        self._filed[h] = None
        if len(self._filed) > _FILED_MAX:
            self._filed.popitem(last=False)
        return True

    def restore(self, h: int, pages) -> bool:
        """Queue the copy of the image under `h` into `pages`, pinning the image until the batch that carries it is issued; False if none is held."""
        if len(pages) != self.window_blocks:
            return False
        if self.store.begin_restore(h, -1) is None:
            return False
        self._restore_pages.append(tuple(pages))
        self.restores += 1
        return True

    def take_ops(self) -> tuple[tuple[WindowStoreOp, ...], tuple[WindowRestoreOp, ...]]:
        """Drain for the batch being built: begin the saves asked since the last drain, hand over the restores.

        A save is begun here and not when it is asked, as `PagedStateCheckpointCoordinator.take_checkpoint_ops` does for a slot: begun at the
        request's finish it would be READY (and restorable) at the next `complete_previous_batch`, one batch before its copy ran.
        """
        pending, self._pending = self._pending, {}
        stores = []
        for h, pages in pending.items():
            if self.store.contains_or_pending(h):
                self.saves_duplicate += 1
                continue
            op = self.store.begin_store(h, -1)
            if op is None:  # no unit to spare: the next turn recomputes its window
                self.saves_dropped += 1
                continue
            stores.append(
                WindowStoreOp(pages, op.unit_ids, op.total_bytes, op.layout_id)
            )
            self.saves_kept += 1
        ops = self.store.take_restore_ops()
        restore_pages, self._restore_pages = self._restore_pages, []
        restores = tuple(
            WindowRestoreOp(pages, op.unit_ids, op.total_bytes, op.layout_id)
            for pages, op in zip(restore_pages, ops, strict=True)
        )
        return tuple(stores), restores

    def complete_previous_batch(self) -> None:
        """The batch that carried the last drain's ops has been issued: stores are findable now, restore pins go back."""
        self.store.complete_inflight()

    # ------------------------------------------------------------------ leases for the offload tier
    def lease_source(self, h: int, max_inflight: int | None = None):
        """Pin the READY image under `h` for a reader that is not the runner (the offload worker, which packs it as a Store tail): its PAGE units
        cannot be evicted or overwritten until `release_source` (the reader stopped) and `settle_source` (it reported).  `(operation, unit_ids)`, or
        None when no image is READY, one is leased already, or `max_inflight` leases are out.  The lease is never reclaimed by time: a reader that
        did not report may still be reading."""
        if not self.enabled:
            return None
        got = self.store.acquire_checkpoint_source(h, max_inflight=max_inflight)
        if got is not None:
            self.tail_leased += 1
        return got

    def release_source(self, op) -> None:
        """The reader of the lease `op` has stopped reading its units (`PageUnitCheckpointStore.release_offload_store_source`)."""
        self.store.release_offload_store_source(op)

    def settle_source(self, op) -> None:
        """The reader of the lease `op` reported, either way: the lease ends, and the units go back if `release_source` has not already."""
        self.store.settle_offload_store(op)

    def leases_out(self) -> int:
        return len(self.store._offload_pins)

    # ------------------------------------------------------------------ index upkeep
    def unindex(self, h: int) -> None:
        """The block `h` names left the KV index: no hit reaches that boundary any more, so nothing needs its image."""
        stale = self._pending.pop(h, None) is not None
        removed = self.store.unindex(h)
        if stale or removed:
            self.orphaned += 1

    def clear_index(self) -> None:
        self._pending.clear()
        self.store.clear()

    def stats(self) -> dict[str, int]:
        units = self.units_held()
        self.peak_units = max(self.peak_units, units)
        return {
            "ckpt_ready": len(self.store.hash_to_checkpoint),
            "ckpt_units": units,
            "ckpt_peak_units": self.peak_units,
            "ckpt_pool_pct": round(
                100.0 * units / max(1, int(self.pool.num_usable_blocks)), 2
            ),
            "ckpt_admitted": self.admitted,
            "ckpt_admit_refused": self.admit_refused,
            "ckpt_asked": self.saves_asked,
            "ckpt_kept": self.saves_kept,
            "ckpt_duplicate": self.saves_duplicate,
            "ckpt_dropped": self.saves_dropped,
            "ckpt_evicted": self.store.evictions,
            "ckpt_orphaned": self.orphaned,
            "ckpt_restores": self.restores,
            "ckpt_tail_leased": self.tail_leased,
            "ckpt_leases_out": self.leases_out(),
        }
