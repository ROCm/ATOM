# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Hybrid KV for sliding-window models (Muse Spark): the scheduler-side manager of the SWA page pool.

A sliding-window layer reads only the last `window` positions, so the pages of positions that slid out are dead weight.  Muse's cache
used to keep them anyway (one physical page = the same 64 positions for every layer): 46 of 62 target layers are 2K-window layers, and
they account for most of every page.  With the hybrid layout the paged pool ("kv": 16 full-attention target layers + the draft) is indexed by
the scheduler's block ids exactly as before, and the 46 SWA layers live in a *second, small* pool of `num_pages` pages (a STATE class in
`pool_layout.sub_pool_spec`: its size does not scale with the history).

The two are tied together by an indirection the runner applies on the device:

    swa_map[block_id] -> SWA page          (int32 per scheduler block, persistent, rewritten from `ScheduledBatch.swa_assign` every step)
    slot_swa        = swa_map[slot // B] * B + slot % B
    page_table_swa  = swa_map[block_table] * ratio + (0..ratio-1)

A block owns a SWA page only while it is inside the window of a request that may still run (or is retained as the tail window of a
finished request, so a later prefix hit can resume from it).  Every other `swa_map` entry is stale on purpose: the attention kernels never
dereference a page outside the window (verified bit-exact with garbage in every stale entry).

This module owns only the bookkeeping, it imports no torch.  Contract with `BlockManager`:

    gate(ids, boundary)          prefix-hit gate: the rightmost boundary <= `boundary` whose trailing window of blocks all have pages
    attach_hit(seq_id, ids, k)   pin those pages for the request that claims the hit
    prepare_step(...)            before every forward: pages for the blocks the step's queries can read; slid-out pages released
    finish(seq_id, ids, n_pub)   request finished / preempted: keep the tail window of its published blocks as a reclaimable group
    invalidate(block_id)         the block id is about to hold new content: its page (if any) is stale
    reset_retained()             clear_cache(): forget every unpinned page

A page is in exactly one of: free, pinned (ref > 0: inside the window of a live request), retained (ref == 0 and in a group:
reclaimable, LRU by group), never both pinned-by-nobody and unretained (that is free).

With `checkpoints` (`swa_window_checkpoint.SwaWindowCheckpoints`, set by `BlockManager` when the engine runs the window checkpoint, the unified
pool) the pool keeps no retained tails and is not sized for them: it is the STATE slot of that unified pool, the running requests' windows.  What a finished
request leaves for the conversation's next turn is a checkpoint of its window, ceil(image / PAGE unit) units of the paged pool that compete with
the prefix cache's blocks in one LRU; a hit whose window is no longer in the pool restores it from there (`attach_hit`).  A fourth kind of page
exists then: cold (ref == 0, no group, still bound to its block: the window a request left behind as it slid on or finished, still the valid KV of
its block, so a hit can resume from it without a copy; LRU, the first pages given up).  Without `checkpoints` the class keeps retained tails and has no cold pages.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque

#: blocks below a window that stay protected/retained behind the prompt's end: the offload tier's save boundary is the prompt end floored to a 256-token chunk
#: (up to 3 blocks of 64 below the prompt's last full block), and its window must still be in the pool when the tail is saved or retained
TAIL_SLACK = 3

#: tail windows (32 pages each) that offload saves may have pinned at once; the pool is sized for them (`swa_pool_plan`), a save past the cap is skipped
HOLD_SLOTS = 64


#: Checkpoint boundaries remembered with the older one their request resumed from (`SwaWindowManager._supersede`)
_PREDECESSORS_MAX = 4096


class SwaPoolExhausted(RuntimeError):
    """No free page and nothing reclaimable: the pool is smaller than the pinned working set (a sizing bug)."""


class SwaWindowManager:
    NULL_PAGE = (
        0  # never handed out: dummy / padded rows of every captured graph write here
    )

    def __init__(
        self,
        num_pages: int,
        window: int,
        block_size: int,
        *,
        keep_extra_blocks: int = 2,
        lookahead_tokens: int = 16,
    ):
        if num_pages < 8:
            raise ValueError(f"SWA pool of {num_pages} pages cannot hold a window")
        if window < 1 or block_size < 1:
            raise ValueError("window and block_size must be positive")
        self.num_pages = num_pages
        self.window = window
        self.block_size = block_size
        # blocks behind a boundary B (a multiple of block_size) that a query at B can still read: positions B-window+1 .. B-1
        self.back_blocks = -(-(window - 1) // block_size)
        self.keep_extra = keep_extra_blocks
        self.lookahead = lookahead_tokens
        # `SwaWindowCheckpoints` or None: where a finished request's windows go, and where a hit whose window left the pool restores it from.
        # Set after construction by whoever owns the PAGE pool the checkpoints live in.
        self.checkpoints = None
        # seq id -> hash of the boundary its window was restored at; checkpoint hash -> that older one, demoted once a successor is restored
        self._resumed: dict[int, int] = {}
        self._predecessor: OrderedDict[int, int] = OrderedDict()
        # seq id -> pages a restore queued for it will fill, until the batch being built drains the copy (`restores_drained`): a request that
        # leaves before that keeps them pinned, or the next request to take one would have two restores writing it in one launch
        self._restoring: dict[int, list[int]] = {}
        self._orphan_restores: list[int] = []
        # pages of windows a finished request filed a checkpoint of that the batch being built has not drained yet: a connector's load, which
        # writes pages on its own stream, must not be given one before the copy out of it is queued (`reserve_for_load`)
        self._saving: set[int] = set()
        # pages nobody pins and no tail group holds, still bound to their block, least recently used first (only with `checkpoints`)
        self._cold: OrderedDict[int, None] = OrderedDict()
        self._free: deque[int] = deque(range(1, num_pages))
        self._page_of: dict[int, int] = {}
        self._block_of = [-1] * num_pages
        self._ref = [0] * num_pages
        self._group = [0] * num_pages  # 0: not retained
        self._groups: OrderedDict[int, set[int]] = (
            OrderedDict()
        )  # retained groups, least recently used first
        self._held: dict[int, dict[int, int]] = (
            {}
        )  # seq id -> {logical block index: page}
        self._adopted: dict[int, set[int]] = (
            {}
        )  # seq id -> retained groups whose pages the request pinned through a hit (superseded when it finishes)
        self._next_group = 1
        # offload tier: tail windows pinned for a save in flight (token -> (monotonic time, pages)), see `hold_window`
        self._holds: OrderedDict[object, tuple[float, list[int]]] = OrderedDict()
        # stats
        self.gate_calls = 0
        self.gate_cut = 0  # boundary lowered (but not to 0)
        self.gate_zero = (
            0  # a hit existed in the full-attention cache, none of it is usable
        )
        self.hit_blocks_in = 0
        self.hit_blocks_out = 0
        self.groups_evicted = 0
        self.groups_superseded = 0
        self.pages_evicted = 0
        self.peak_pinned = 0
        self._pinned = 0
        self.holds_taken = 0
        self.holds_expired = 0
        self.hold_misses = 0
        self.hold_cap_misses = 0
        self.hold_miss_by_depth = [
            0,
            0,
            0,
            0,
        ]  # first missing window block counted from the boundary: [0,8) [8,16) [16,24) [24,32)
        self.load_pages_reserved = 0
        self.cold_evicted = 0
        self.window_restores = 0
        self.restore_pages = 0
        self.restore_refused = 0
        self.ckpt_gate_hits = 0  # gate answers that rested on a checkpoint (the boundary lay above what the pool still had)
        self.miss_why: dict[str, int] = (
            {}
        )  # "<zero|cut>_<never|dropped|pending>" -> hits that lost their window, by why (`SwaWindowCheckpoints.miss_reason`)

    # ------------------------------------------------------------------ counts
    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_pinned(self) -> int:
        return self._pinned

    @property
    def num_cold(self) -> int:
        return len(self._cold)

    @property
    def num_retained(self) -> int:
        return sum(len(g) for g in self._groups.values())

    def stats(self) -> dict:
        retained = self.num_retained
        return {
            "pages": self.num_pages - 1,
            "free": len(self._free),
            "pinned": self._pinned,
            "retained": retained,
            "retained_groups": len(self._groups),
            "peak_pinned": self.peak_pinned,
            "gate_calls": self.gate_calls,
            "gate_cut": self.gate_cut,
            "gate_zero": self.gate_zero,
            "hit_blocks_in": self.hit_blocks_in,
            "hit_blocks_out": self.hit_blocks_out,
            "groups_evicted": self.groups_evicted,
            "groups_superseded": self.groups_superseded,
            "pages_evicted": self.pages_evicted,
            "holds": len(self._holds),
            "holds_taken": self.holds_taken,
            "holds_expired": self.holds_expired,
            "hold_misses": self.hold_misses,
            "hold_cap_misses": self.hold_cap_misses,
            "hold_miss_depth": "/".join(map(str, self.hold_miss_by_depth)),
            "load_pages": self.load_pages_reserved,
        } | self._checkpoint_stats()

    def _checkpoint_stats(self) -> dict:
        if self.checkpoints is None:
            return {}
        pool = self.checkpoints.pool
        return {
            "units_free": pool.num_free,
            "units_vacant": pool.num_free - pool.num_reusable_free,
            "units_cached": pool.num_reusable_free,
            "blocks_evicted": pool.blocks_evicted,
            "blocks_allocated": getattr(pool, "blocks_allocated", 0)
            - getattr(pool, "raw_units_taken", 0),
            "raw_units_taken": getattr(pool, "raw_units_taken", 0),
            "dedupe_replaced": getattr(pool, "dedupe_replaced", 0),
            "dups_dropped": getattr(pool, "dups_dropped", 0),
            "cold": len(self._cold),
            "cold_evicted": self.cold_evicted,
            "window_restores": self.window_restores,
            "restore_pages": self.restore_pages,
            "restore_refused": self.restore_refused,
            "ckpt_gate_hits": self.ckpt_gate_hits,
            **{f"miss_{key}": n for key, n in sorted(self.miss_why.items())},
            **self.checkpoints.stats(),
        }

    # ------------------------------------------------------------------ pages
    def _free_page(self, page: int) -> None:
        self._cold.pop(page, None)
        block = self._block_of[page]
        if block >= 0 and self._page_of.get(block) == page:
            del self._page_of[block]
        self._block_of[page] = -1
        g = self._group[page]
        if g:
            members = self._groups.get(g)
            if members is not None:
                members.discard(page)
                if not members:
                    del self._groups[g]
            self._group[page] = 0
        self._free.append(page)

    def _take_page(self, avoid=()) -> int:
        """A page nobody needs: a free one, else the oldest cold one, else the oldest reclaimable tail; never one of `avoid`."""
        if avoid:
            return self._take_page_avoiding(avoid)
        if not self._free and self._cold:
            # the oldest window a request left behind: cheaper than any tail the next turn of a conversation resumes from
            self._free_page(next(iter(self._cold)))
            self.cold_evicted += 1
        if not self._free:
            self._evict_group()
        if not self._free:
            raise SwaPoolExhausted(
                f"SWA pool exhausted: {self._pinned} pinned of {self.num_pages - 1} pages, nothing reclaimable"
            )
        return self._free.popleft()

    def _take_page_avoiding(self, avoid) -> int:
        # one of `avoid` that is free or cold is left where it is: the first of the others is taken instead
        if not any(p not in avoid for p in self._free):
            for p in self._cold:
                if p not in avoid:
                    self._free_page(p)
                    self.cold_evicted += 1
                    break
        if not any(p not in avoid for p in self._free):
            self._evict_group()
        for p in self._free:
            if p not in avoid:
                self._free.remove(p)
                return p
        raise SwaPoolExhausted(
            f"SWA pool exhausted: {self._pinned} pinned of {self.num_pages - 1} pages, {len(avoid)} waiting to be copied out, nothing else reclaimable"
        )

    def _evict_group(self) -> None:
        """Free every reclaimable page of the least recently used retained group: a group that lost one page cannot serve a hit."""
        for g in list(self._groups):
            members = self._groups[g]
            victims = [p for p in members if self._ref[p] == 0]
            if not victims:
                continue
            for p in victims:
                self._free_page(p)
            self.groups_evicted += 1
            self.pages_evicted += len(victims)
            return

    def _pin(self, page: int) -> None:
        if self._ref[page] == 0:
            self._pinned += 1
            self.peak_pinned = max(self.peak_pinned, self._pinned)
            self._cold.pop(page, None)
        self._ref[page] += 1

    def _bound(self, page: int) -> bool:
        """The page still holds the KV of the block it was given to (`invalidate` may have cut the binding)."""
        block = self._block_of[page]
        return block >= 0 and self._page_of.get(block) == page

    def _chill(self, page: int) -> None:
        """Nobody needs the page now: keep it, bound to its block, as the most recently used cold page."""
        if self._bound(page):
            self._cold[page] = None
            self._cold.move_to_end(page)
        else:
            self._free_page(page)

    def _unpin(self, page: int) -> None:
        self._ref[page] -= 1
        if self._ref[page] == 0:
            self._pinned -= 1
            g = self._group[page]
            if g:
                self._groups.move_to_end(g)  # a hit refreshed the group
            elif self.checkpoints is not None:
                self._chill(page)
            else:
                self._free_page(page)

    # ------------------------------------------------------------------ hit gate
    def window_complete(self, ids: list[int], k: int, hashes=None) -> bool:
        """Whether the blocks [k - back_blocks, k) of `ids` all have a SWA page: the window behind boundary `k` is resident.

        With `hashes` (the content hashes of `ids`' blocks) a checkpoint of the window counts as well: it is resident in the sense that a request
        claiming the hit gets it (`attach_hit` restores it).  A plain question: it counts nothing and refreshes nothing.
        """
        if k <= 0:
            return True
        nb = self.back_blocks
        po = self._page_of
        if all(ids[i] in po for i in range(k - nb if k > nb else 0, k)):
            return True
        return (
            hashes is not None
            and self.checkpoints is not None
            and k <= len(hashes)
            and self.checkpoints.contains(hashes[k - 1])
        )

    def gate(self, ids: list[int], boundary: int, block_hashes=None) -> int:
        """Rightmost boundary b <= `boundary` (in blocks) such that the blocks [b - back_blocks, b) all have a SWA page, or, given `block_hashes`
        (the content hashes of `ids`' blocks) and a checkpoint store, a checkpoint holds that window (0 is always valid).
        """
        self.gate_calls += 1
        k = boundary
        if k <= 0:
            return 0
        nb = self.back_blocks
        po = self._page_of
        lo = k - nb if k > nb else 0
        ckpt = self.checkpoints if block_hashes is not None else None
        for i in range(lo, k):
            if ids[i] not in po:
                break
        else:
            self.hit_blocks_in += k
            self.hit_blocks_out += k
            self._touch(ids, lo, k)
            return k
        best = 0
        run = 0
        for i in range(k):
            if ids[i] in po:
                run += 1
            else:
                run = 0
            if run >= (min(i + 1, nb)):
                best = i + 1
        if ckpt is not None:
            # a checkpoint's boundary may lie above the rightmost one the pool still has the pages of
            kept = ckpt.rightmost(block_hashes, k, best)
            if kept > best:
                best = kept
                self.ckpt_gate_hits += 1
                ckpt.touch(block_hashes[best - 1])
            elif best:
                self._touch(ids, best - nb if best > nb else 0, best)
        elif best:
            self._touch(ids, best - nb if best > nb else 0, best)
        self.hit_blocks_in += k
        self.hit_blocks_out += best
        if best < k:
            if ckpt is not None:
                key = ("zero_" if best == 0 else "cut_") + ckpt.miss_reason(
                    block_hashes, k, best
                )
                self.miss_why[key] = self.miss_why.get(key, 0) + 1
            if best == 0:
                self.gate_zero += 1
            else:
                self.gate_cut += 1
        return best

    def _touch(self, ids, lo: int, hi: int) -> None:
        """A probe that found a usable tail refreshes its groups' LRU position: a request queued for admission must not lose the window it will hit."""
        seen = set()
        for i in range(lo, hi):
            page = self._page_of[ids[i]]
            g = self._group[page]
            if g and g not in seen:
                seen.add(g)
                if g in self._groups:
                    self._groups.move_to_end(g)
            elif page in self._cold:
                self._cold.move_to_end(page)

    def attach_hit(
        self, seq_id: int, ids: list[int], k: int, hit_hash: int | None = None
    ) -> bool:
        """Pin the trailing-window pages of a claimed hit of `k` blocks. False (nothing pinned) if any of them is gone.

        With `hit_hash` (the content hash of block `k - 1`) a window that left the pool is restored from its checkpoint when one is held: the
        blocks that have a page keep it, the others get pages of the pool and the copy that fills them is queued for the batch being built.
        """
        nb = self.back_blocks
        lo = k - nb if k > nb else 0
        if (
            hit_hash == -1
        ):  # no block of the hit is hashed: nothing a checkpoint could be filed under
            hit_hash = None
        pages = []
        for i in range(lo, k):
            p = self._page_of.get(ids[i])
            if p is None:
                if self.checkpoints is None or hit_hash is None:
                    return False
                return self._restore_window(seq_id, ids, k, hit_hash)
            pages.append((i, p))
        held = self._held.setdefault(seq_id, {})
        adopted = self._adopted.setdefault(seq_id, set())
        for i, p in pages:
            if i not in held:
                self._pin(p)
                held[i] = p
            if self._group[p]:
                adopted.add(self._group[p])
        # Best effort: the TAIL_SLACK blocks below the window.  The offload tier saves the tail of the chunk boundary just below this request's prompt end,
        # whose window reaches up to TAIL_SLACK blocks lower than the claimed hit's; if this request does not hold them, its `finish` frees them
        # (the older group is superseded) and the chain of conversation turns loses its slack one turn after the other.
        for i in range(max(0, lo - TAIL_SLACK), lo):
            p = self._page_of.get(ids[i])
            if p is not None and self._block_of[p] == ids[i] and i not in held:
                self._pin(p)
                held[i] = p
                if self._group[p]:
                    adopted.add(self._group[p])
        if hit_hash is not None and self.checkpoints is not None:
            self._resumed[seq_id] = hit_hash
            self._supersede(hit_hash)
        return True

    def _restore_window(self, seq_id: int, ids, k: int, hit_hash: int) -> bool:
        """The window behind boundary `k` is not in the pool but a checkpoint of it is held: take pages for the blocks that have none, pin
        the whole window for `seq_id`, queue the copy of the checkpoint into the new pages. False, with nothing taken, if the pool has no
        pages to spare or the checkpoint is gone.

        The blocks that already have a page (cold ones the pool still has) keep it, pinned first so that taking pages for the others cannot
        reclaim them; their entry of the copy is `NULL_PAGE`, the scratch page, for the page may be in another request's window too and
        holds the same bytes anyway.
        """
        nb = self.back_blocks
        lo = k - nb if k > nb else 0
        if not self.checkpoints.contains(hit_hash):
            self.restore_refused += 1
            return False
        held = self._held.setdefault(seq_id, {})
        kept: list[int] = []
        taken: list[tuple[int, int, int]] = []
        dst = []
        try:
            for i in range(lo, k):
                p = self._page_of.get(ids[i])
                if p is not None and i not in held:
                    self._pin(p)
                    held[i] = p
                    kept.append(i)
            for i in range(lo, k):
                if i in held:
                    dst.append(self.NULL_PAGE)
                    continue
                block = ids[i]
                p = self._take_page()
                self._page_of[block] = p
                self._block_of[p] = block
                self._pin(p)
                held[i] = p
                taken.append((i, block, p))
                dst.append(p)
        except SwaPoolExhausted:
            self._undo_restore(held, kept, taken)
            self.restore_refused += 1
            return False
        # a boundary nearer the start than a window has fewer blocks: the image's leading entries stay on the scratch page
        dst = [self.NULL_PAGE] * (nb - len(dst)) + dst
        if not self.checkpoints.restore(hit_hash, dst):
            self._undo_restore(held, kept, taken)
            self.restore_refused += 1
            return False
        self.window_restores += 1
        self.restore_pages += len(taken)
        self._restoring[seq_id] = [p for _, _, p in taken]
        self._resumed[seq_id] = hit_hash
        self._supersede(hit_hash)
        return True

    def restores_drained(self) -> None:
        """The batch being built carries the restores queued so far: a page one of them fills is the next batch's to give away, as any page is."""
        self._restoring.clear()
        self._saving.clear()
        for p in self._orphan_restores:
            self._unpin(p)
        self._orphan_restores.clear()

    def _supersede(self, h: int) -> None:
        """A request resumed at `h`: the conversation moved past the boundary it filed `h` after, whose checkpoint is the first to go (a prompt
        that ends inside the newer one's last block still falls back to it, so it is demoted, not dropped).
        """
        older = self._predecessor.pop(h, -1)
        if older not in (-1, h):
            self.checkpoints.demote(older)

    def _undo_restore(self, held, kept, taken) -> None:
        for i, block, p in reversed(taken):
            del held[i]
            # the page never held this block's KV: unbind it before it is unpinned, so it goes back to the free list, not to the cold ones
            if self._page_of.get(block) == p:
                del self._page_of[block]
            self._block_of[p] = -1
            self._unpin(p)
        for i in kept:
            self._unpin(held.pop(i))

    # ------------------------------------------------------------------ per step
    def prepare_step(
        self, seq_id: int, ids, start: int, end: int, *, prompt_blocks: int = 0
    ) -> list[tuple[int, int]]:
        """Pages for the blocks the queries of positions [start, end) (+ lookahead) can read or write.

        `ids` is the request's block table (scheduler block ids).  Returns [(block id, page)] for the whole needed range,
        i.e. the runner's `swa_map` entries for this step.  Releases pages that slid out (keeping `keep_extra` blocks of margin so the
        tail window of the final published boundary survives).  Never fails for a pool sized by `plan_pools`; raises SwaPoolExhausted otherwise.

        `prompt_blocks` = full blocks of the request's prompt: the window behind the prompt's end is NOT released while the request decodes past it.
        That boundary is where the next turn of a conversation resumes (its prompt shares the previous *prompt*, not the model's generated text),
        so it must still be there when the request finishes (`finish`).
        """
        B = self.block_size
        held = self._held.setdefault(seq_id, {})
        hi_pos = end - 1 + self.lookahead
        hi = min(len(ids) - 1, hi_pos // B)
        lo = max(0, (start - self.window + 1) // B)
        out: list[tuple[int, int]] = []
        po = self._page_of
        # slid-out pages go back first: a chunk's new pages must be able to reuse the previous chunk's (the in-flight step that still reads
        # them is ahead of this one on the stream)
        floor = lo - self.keep_extra
        if floor > 0:
            plo = (
                prompt_blocks - self.back_blocks - max(self.keep_extra, TAIL_SLACK)
                if prompt_blocks
                else 0
            )
            for i in [i for i in held if i < floor and not (plo <= i < prompt_blocks)]:
                self._unpin(held.pop(i))
        for i in range(lo, hi + 1):
            p = held.get(i)
            if p is None:
                block = ids[i]
                p = po.get(block)
                if p is None:
                    p = self._take_page()
                    po[block] = p
                    self._block_of[p] = block
                self._pin(p)
                held[i] = p
            out.append((ids[i], p))
        return out

    def finish(
        self,
        seq_id: int,
        ids,
        n_pub: int,
        prompt_blocks: int = 0,
        hash_at=None,
        keep=None,
    ) -> list[tuple[int, int]]:
        """The request leaves (finished, preempted or aborted): retain the trailing window of its `n_pub` published blocks -- and the window
        behind its prompt's end, the boundary the conversation's next turn resumes from -- as one group; free the rest.

        With `checkpoints` and `hash_at` (block index -> content hash, -1 for an unpublished block) the windows are not retained in the pool but
        filed as checkpoints, and every page of the request goes cold: still a valid window for a hit while nobody needs the page.
        `keep(boundary blocks, hash)` says whether a window at that boundary is worth a checkpoint (None: every one is): where a state class
        resumes the hit too, a window nobody has a state for would never be taken, and a short prompt's window costs more pool than the
        recompute it saves.

        Returns the `(boundary blocks, hash)` of the windows a checkpoint now holds or is to hold (filed by this call, or already there), which is what
        an offload tier that reads its tails out of the images waits for (`BlockManager.swa_tail_hook`); empty without checkpoints.
        """
        held = self._held.pop(seq_id, None)
        resumed = self._resumed.pop(seq_id, -1)
        if not held:
            self._adopted.pop(seq_id, None)
            return []
        if self.checkpoints is not None and hash_at is not None:
            filed = self._checkpoint_windows(
                held, ids, n_pub, prompt_blocks, hash_at, resumed, keep
            )
            filling = self._restoring.pop(seq_id, ())
            for p in held.values():
                if p in filling:
                    self._orphan_restores.append(p)
                else:
                    self._unpin(p)
            self._adopted.pop(seq_id, None)
            return filed
        nb = self.back_blocks
        keep_lo = n_pub - nb if n_pub > nb else 0
        pb = min(prompt_blocks, n_pub)
        plo = pb - nb - TAIL_SLACK if pb > nb + TAIL_SLACK else 0
        g = 0
        for i, p in sorted(held.items()):
            if (keep_lo <= i < n_pub or (pb and plo <= i < pb)) and self._block_of[
                p
            ] == ids[i]:
                if g == 0:
                    g = self._next_group
                    self._next_group += 1
                    self._groups[g] = set()
                old = self._group[p]
                if old and old != g:
                    m = self._groups.get(old)
                    if m is not None:
                        m.discard(p)
                        if not m:
                            del self._groups[old]
                self._group[p] = g
                self._groups[g].add(p)
        for i, p in held.items():
            self._unpin(p)
        if g and g in self._groups:
            self._groups.move_to_end(g)
        old_groups = self._adopted.pop(seq_id, ())
        if g:
            # the request resumed from an older tail and has left a newer one: the older boundary is superseded (a conversation moves forward),
            # so free what nobody pins instead of letting it crowd out the tails other conversations still need
            for og in old_groups:
                members = self._groups.get(og)
                if members is None or og == g:
                    continue
                # Not freed outright: the offload tier saves a tail some time after its request finished (a save backlog of a minute or more under a
                # replay's prefill load), and a conversation's next turn finishing first used to take the window away before the save pinned it
                # (`hold_window` found it gone: no tail on the host, the later hit lost).  The older group becomes the next one the pool reclaims.
                if any(self._ref[p] == 0 for p in members):
                    self._groups.move_to_end(og, last=False)
                    self.groups_superseded += 1
        return []

    def _checkpoint_windows(
        self,
        held,
        ids,
        n_pub: int,
        prompt_blocks: int,
        hash_at,
        resumed: int,
        keep=None,
    ) -> list[tuple[int, int]]:
        """File the windows behind the request's output end and prompt end as checkpoints: each needs every block of the window to still have its
        page, which is why `prepare_step` keeps the window behind the prompt's end while the request decodes on.

        Returns `(boundary blocks, hash)` of each window now held, being copied, or asked for by this call; a window refused (`keep`) or incomplete is not.
        """
        nb = self.back_blocks
        ckpt = self.checkpoints
        pb = min(prompt_blocks, n_pub)
        boundaries = [n_pub] if n_pub > 0 else []
        if 0 < pb != n_pub:
            boundaries.append(pb)
        filed: list[tuple[int, int]] = []
        for k in boundaries:
            pages = []
            for i in range(k - nb if k > nb else 0, k):
                p = held.get(i)
                if p is None or self._block_of[p] != ids[i]:
                    break
                pages.append(p)
            else:
                h = hash_at(k - 1)
                if h == -1 or (keep is not None and not keep(k, h)):
                    continue
                # a boundary nearer the start than a window has fewer blocks: the image's leading entries stay on the scratch page
                if ckpt.save(h, [self.NULL_PAGE] * (nb - len(pages)) + pages):
                    self._saving.update(pages)
                    if resumed not in (-1, h):
                        self._predecessor[h] = resumed
                        while len(self._predecessor) > _PREDECESSORS_MAX:
                            self._predecessor.popitem(last=False)
                    filed.append((k, h))
                elif ckpt.holds(h):
                    ckpt.touch(h)
                    filed.append((k, h))
        return filed

    # ------------------------------------------------------------------ offload tier (host KV)
    def hold_window(self, token, ids, k: int, now: float) -> list[int] | None:
        """Pin the trailing window of blocks [k - back_blocks, k) of `ids` until `release_hold(token)`: the pages an offload save will read.

        Returns the pages (window order) or None when any of them is gone (the tail cannot be saved).  The hold is independent of any
        request: it survives the request's `finish`, so the save can run after the request has left.  `expire_holds` is the leak guard.
        """
        if len(self._holds) >= HOLD_SLOTS:
            self.hold_misses += 1
            self.hold_cap_misses += 1
            return None
        nb = self.back_blocks
        lo = k - nb if k > nb else 0
        pages = []
        po = self._page_of
        for i in range(lo, k):
            p = po.get(ids[i])
            if p is None or self._block_of[p] != ids[i]:
                self.hold_misses += 1
                self.hold_miss_by_depth[min(3, (k - 1 - i) * 4 // max(1, nb))] += 1
                return None
            pages.append(p)
        if token in self._holds:
            return None
        for p in pages:
            self._pin(p)
        self._holds[token] = (now, pages)
        self.holds_taken += 1
        return pages

    def rekey_hold(self, old, new) -> list[int] | None:
        """Hand the pages held under `old` to `new` (a hold taken ahead of the save that will read the pages); None when `old` is not held or `new` is."""
        if new in self._holds:
            return None
        rec = self._holds.pop(old, None)
        if rec is None:
            return None
        self._holds[new] = (time.monotonic(), rec[1])
        return rec[1]

    def release_hold(self, token) -> bool:
        rec = self._holds.pop(token, None)
        if rec is None:
            return False
        for p in rec[1]:
            self._unpin(p)
        return True

    def expire_holds(self, now: float, ttl: float) -> int:
        """Release holds older than `ttl` seconds (the save they protect was abandoned or lost its report)."""
        n = 0
        while self._holds:
            token, (t, _pages) = next(iter(self._holds.items()))
            if now - t < ttl:
                break
            self.release_hold(token)
            self.holds_expired += 1
            n += 1
        return n

    def reserve_for_load(self, seq_id: int, ids, k: int) -> list[int]:
        """Pages for the window of blocks [k - back_blocks, k) that an offload load fills: pinned for `seq_id`, bound to the blocks.

        Blocks the request already holds a page for (the HBM hit it claimed) are not touched: their entry is 0 (the scratch page), the loader
        unpacks that part of the object into the scratch page.  Raises SwaPoolExhausted if the pool cannot give the rest.
        """
        nb = self.back_blocks
        lo = k - nb if k > nb else 0
        held = self._held.setdefault(seq_id, {})
        out = []
        for i in range(lo, k):
            if i in held:
                out.append(self.NULL_PAGE)
                continue
            block = ids[i]
            p = self._take_page(self._saving)
            self._page_of[block] = p
            self._block_of[p] = block
            self._pin(p)
            held[i] = p
            out.append(p)
            self.load_pages_reserved += 1
        return out

    def invalidate(self, block_id: int) -> None:
        """`block_id` is about to hold new content: whatever SWA page it had describes the old content."""
        p = self._page_of.get(block_id)
        if p is None:
            return
        if self._ref[p] > 0:
            # cannot happen: a block is only reallocated when nobody holds it.  Keep the page (it still belongs to a live window) but forget the binding.
            del self._page_of[block_id]
            self._block_of[p] = -1
            return
        self._free_page(p)

    def reset_retained(self) -> None:
        for g in list(self._groups):
            for p in [p for p in self._groups[g] if self._ref[p] == 0]:
                self._free_page(p)
        for p in list(self._cold):
            self._free_page(p)

    def page_ref_count(self, block_id: int) -> int:
        """References pinned on `block_id`'s SWA page (0 when it holds no page)."""
        page = self._page_of.get(block_id)
        return 0 if page is None else self._ref[page]

    def held_pages(self, seq_id: int) -> dict[int, int]:
        return self._held.get(seq_id, {})


# ---------------------------------------------------------------------------------------------------------------------------------
# configuration helpers shared by the runner (sizing, binding) and the scheduler (BlockManager): both must reach the same answer
# ---------------------------------------------------------------------------------------------------------------------------------

#: name of the STATE sizing class (`pool_layout.sub_pool_spec`) that backs the SWA pool; its entry = one scheduler block of SWA layers
SWA_POOL_CLASS = "muse_swa"

#: tails (finished requests' last windows) the pool keeps for prefix hits, besides what live requests pin; none with the window checkpoint,
#: which keeps them as PAGE units (`swa_window_checkpoint.py`)
RETAINED_TAILS = 64

#: A request's windows kept as checkpoints, and the least number of requests' worth the paged pool has to be able to hold beside its prefix
#: cache: one per lane (`max_num_seqs`) and four more, for the lanes' next turns that arrive while the lanes' own windows are still there
WINDOW_CHECKPOINT_SPARE = 4


def window_checkpoint_floor(max_num_seqs: int) -> int:
    """Window images the paged pool must be able to hold for the checkpoint to be worth having: `max_num_seqs` + `WINDOW_CHECKPOINT_SPARE`."""
    return max(1, int(max_num_seqs)) + WINDOW_CHECKPOINT_SPARE


#: Admission of a window checkpoint: the prompt it lets the next turn skip must be this many times the KV capacity the image takes (units x block tokens:
#: 8.8k tokens for a Muse window at block 64).  A value test on one image, not a share of the pool: images and cached blocks compete in ONE LRU of the paged
#: pool (`PageUnitCheckpointStore.ensure_free_units`), nothing is reserved for either and no quota evicts an image for being many.
ADMIT_MULTIPLE = 1.5


#: blocks a retained group holds beyond one window (the generated part of the request)
RETAINED_SLACK = 16


def swa_hybrid_reason(config) -> str | None:
    """None when the hybrid layout is on for this engine, else why it is off (logged once at startup)."""
    if not getattr(config, "muse_swa_hybrid_kv", True):
        return "disabled by --no-muse-swa-hybrid-kv"
    hf = getattr(config, "hf_config", None)
    text = getattr(hf, "text_config", hf)
    if not (
        getattr(hf, "model_type", "") in ("muse_spark", "muse_spark_text")
        or "MuseSparkForConditionalGeneration"
        in (getattr(hf, "architectures", None) or ())
    ):
        return "not a Muse Spark model"
    layer_types = list(getattr(text, "layer_types", None) or ())
    if "sliding_attention" not in layer_types or not getattr(text, "sliding_window", 0):
        return "no sliding-window layers"
    if getattr(config, "kv_cache_dtype", None) != "fp8":
        return "needs --kv-cache-dtype fp8 (the Muse unified-attention read path)"
    kvc = getattr(config, "kv_transfer_config", None)
    if kvc:
        # the Mooncake Store offload moves the SWA pool through its own codec (atom/kv_transfer/offload/muse_swa.py); no other connector knows it
        name = (
            kvc.get("kv_connector")
            if isinstance(kvc, dict)
            else getattr(kvc, "kv_connector", None)
        )
        role = (
            kvc.get("kv_role")
            if isinstance(kvc, dict)
            else getattr(kvc, "kv_role", None)
        )
        if name != "mooncake_store" or role != "offload":
            return f"KV connector {name!r} (role {role!r}) does not move the SWA pool (only the mooncake_store offload does)"
    if getattr(config, "enable_mixed_prefill_decode", False):
        return "mixed prefill/decode batches"
    if (
        getattr(config, "pipeline_parallel_size", 1) != 1
        or getattr(config, "decode_context_parallel_size", 1) != 1
    ):
        return "pipeline / decode-context parallelism"
    if getattr(config, "enable_tbo", False) or getattr(
        config, "enable_tbo_decode", False
    ):
        return "two-batch overlap"
    return None


def swa_hybrid_enabled(config) -> bool:
    return swa_hybrid_reason(config) is None


def swa_window_of(config) -> int:
    hf = config.hf_config
    return int(getattr(hf, "text_config", hf).sliding_window)


def swa_pool_plan(
    max_num_seqs: int,
    max_num_batched_tokens: int,
    window: int,
    block_size: int,
    *,
    keep_extra: int = 2,
    lookahead: int = 16,
    checkpoint: bool = False,
    tail_from_image: bool = False,
):
    """(entries_per_req, extra_entries) of the SWA STATE class, in scheduler blocks.

    A running request pins its window (+ the step's rows + lookahead + the margin that keeps the final tail alive); the prefill batches pin
    at most two chunks' worth of extra blocks (slid-out pages are released at the request's next step); on top of that the pool keeps
    RETAINED_TAILS tails of finished requests so prefix hits can resume; with `checkpoint` the tails of finished requests are not kept in the pool
    (they are PAGE units, `swa_window_checkpoint.py`): the pool is the running requests' windows, the prefill chunks' and the saves' pins, and
    what is left of them as cold pages.  With `tail_from_image` as well (the offload tier's tails are read out of those PAGE units, `muse_swa.py`) no save
    pins a window of the pool at all, so nothing is reserved for holds: the pool is exactly what the lanes and the prefill chunks pin at their worst.
    """
    back = -(-(window - 1) // block_size)
    # a decoding request pins its window and, until it finishes, the window behind its prompt's end (`prepare_step(prompt_blocks=)`)
    per_req = 2 * back + max(keep_extra, TAIL_SLACK) + 3
    chunk_blocks = -(-max_num_batched_tokens // block_size)
    # two chunks: a request's pages of its last step are only handed back by its next `prepare_step`, so the previous prefill batch overlaps;
    # a retained group is a window plus the blocks the request generated (the output-end window overlaps the prompt-end one)
    retained = 0 if checkpoint else RETAINED_TAILS * (back + RETAINED_SLACK)
    holds = 0 if (checkpoint and tail_from_image) else HOLD_SLOTS * back
    extra = 2 * chunk_blocks + 4 * per_req + retained + holds
    return per_req, extra


def pack_assign(pairs):
    """[(block id, page)] -> (int32 ids, int32 pages) or None (the runner scatters them into swa_map)."""
    if not pairs:
        return None
    import numpy as np

    arr = np.asarray(pairs, dtype=np.int32)
    return arr[:, 0].copy(), arr[:, 1].copy()
