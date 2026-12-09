# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Window-only KV for the sliding-window layers of a dense MHA model: the scheduler-side manager of the SWA page pool.

A sliding-window layer reads only the last `window` positions, so the pages of positions that slid out are dead weight.  A model that
mixes sliding-window and full-attention layers (gpt-oss, MiMo-V2, ...) used to keep them anyway: one physical block holds the same
positions for every layer, so the sliding layers cost their share of every block however long the history gets.  With this layout the
paged pool ("kv": the full-attention layers) is indexed by the scheduler's block ids exactly as before, and the sliding-window layers
live in a *second, small* pool of `num_pages` pages (a STATE class in `pool_layout.sub_pool_spec`: its size does not scale with the
history).

The two are tied together by an indirection the runner applies on the device:

    swa_map[block_id] -> SWA page          (int32 per scheduler block, persistent, rewritten from `ScheduledBatch.swa_assign` every step)
    slot_mapping_swa  = swa_map[slot // B] * B + slot % B
    block_tables_swa  = swa_map[block_tables]

A block owns a SWA page while it is inside the window of a request that may still run.  Every other `swa_map` entry is stale on purpose:
it still names a page of the pool, and the attention kernels never read a page outside the window of their query
(`tests/test_swa_window_pool_kernel_equiv.py` runs the real layer with garbage in every stale entry and foreign data in recycled pages).

This module owns only the bookkeeping, it imports no torch.  Contract with `BlockManager`:

    gate(ids, boundary)          prefix-hit gate: the rightmost boundary <= `boundary` whose trailing window of blocks all have pages
    attach_hit(seq_id, ids, k)   pin those pages for the request that claims the hit
    begin_batch()                a batch is being built: what earlier batches' rows said is behind their windows is dead from here on
    prepare_step(...)            before every forward: pages for the blocks the step's queries can read; slid-out pages let go
    finish(seq_id, ids, n_pub)   request finished / preempted: keep the tail window of its published blocks as a reclaimable group
    invalidate(block_id)         the block id is about to hold new content: its page (if any) is stale
    reset_retained()             clear_cache(): forget every unpinned page
    hold_window(token, ids, k)   pin the window behind block k for a KV connector's save, whoever owns the blocks, until release_hold
    reserve_for_load(seq_id, ids, k)   pages for the window behind block k that a KV connector's load is about to fill

`gate` is not a `StateCache` of `BlockManager.state_caches`: those answer from checkpoints a request kept deliberately, this one from pages
that are simply still resident, and it needs the block ids of the hit, which the protocol does not carry. `BlockManager` applies it to the
answer of `_gated_hit` and, when a state class applies to the request too (none does for the dense layout this pool is on for, but the order
must not matter if one ever does), repeats the pair until neither lowers the boundary: `_gated_hit`'s reason for settling its classes to a
fixpoint holds for this one as well.

A page is in exactly one of: free; pinned (ref > 0: inside the window of a live request); retained (ref == 0, in a tail group:
reclaimable, LRU by group); cold (ref == 0, no group: the window a request left behind as it slid on, still the valid KV of its block, so
a prefix hit can resume from it; LRU, the first pages given up).  A page nobody pins, retains or keeps cold is free.
"""

from __future__ import annotations

from collections import OrderedDict, deque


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
        tail_slack: int = 0,
        hold_slots: int = 0,
    ):
        # `keep_extra_blocks`: blocks of margin behind the lowest block a query can read (`(start - window + 1) // block_size`). A decode row
        #   of a deferred step, or one that verifies drafts, starts up to a few tokens before the step's `start` (at most 8 here: the engine
        #   switch refuses 8 or more speculative tokens), which moves its lowest block down by one block of 8 or more tokens; the second
        #   block covers the rounding of that edge to a block boundary. The margin is also what keeps the tail window of a prompt's final
        #   published boundary alive (`prepare_step`).
        # `lookahead_tokens`: positions past `end` a step may write: the placeholder of a deferred step and the drafts of a verify. 16 is twice
        #   the 8-token bound above (and one block of the usual 16-token blocks, so it adds at most one block to a row's range).
        # A pool of fewer than 8 pages is a sizing mistake, not a smaller pool: page 0 is the scratch page, and one request's window, its
        # margin and its lookahead are what `swa_pool_plan` sizes the pool from. The floor only turns an obviously empty pool into an
        # error at construction; a pool that is too small for its requests still raises `SwaPoolExhausted` when they need a page.
        if num_pages < 8:
            raise ValueError(
                f"SWA pool of {num_pages} pages is below the floor of 8 (page 0 is the scratch page); size it with `swa_pool_plan`"
            )
        if window < 1 or block_size < 1:
            raise ValueError("window and block_size must be positive")
        if tail_slack < 0 or hold_slots < 0:
            # a negative slack would silently drop a block of the window a connector saves; negative slots would never hold
            raise ValueError(
                f"tail_slack ({tail_slack}) and hold_slots ({hold_slots}) must not be negative"
            )
        self.num_pages = num_pages
        self.window = window
        self.block_size = block_size
        # blocks behind a boundary B (a multiple of block_size) that a query at B can still read: positions B-window+1 .. B-1
        self.back_blocks = -(-(window - 1) // block_size)
        self.keep_extra = keep_extra_blocks
        self.lookahead = lookahead_tokens
        # A KV connector saves the window behind the prompt's end rounded down to its chunk, up to `tail_slack` blocks below the last full
        # block; the pool keeps that much more behind a prompt's end, and lets `hold_slots` saved windows be pinned at once. Both 0 without one.
        self.tail_slack = tail_slack
        self.hold_slots = hold_slots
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
        # window pinned for a connector's save in flight: token -> (monotonic time, pages)
        self._holds: OrderedDict[object, tuple[float, list[int]]] = OrderedDict()
        # seq id -> (blocks below this index are behind every window the request can still read, the request's prompt blocks): what the
        # batches before the current one left (`_dead_below`), and what the current batch's rows say (`_dead_next`, committed by `begin_batch`)
        self._dead_below: dict[int, tuple[int, int]] = {}
        self._dead_next: dict[int, tuple[int, int]] = {}
        # Pages nobody pins and no tail group holds, still bound to their block, least recently used first: the window a request
        # left behind as it slid on. Their bytes are valid KV of their block, so a prefix hit whose trailing window is all here (a
        # system prompt a later conversation shares) can resume; they are the first pages given up when a request needs one.
        self._cold: OrderedDict[int, None] = OrderedDict()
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
        self.cold_evicted = 0
        self.peak_pinned = 0
        self._pinned = 0
        self.holds_taken = 0
        self.holds_expired = 0
        self.hold_misses = 0
        self.hold_cap_misses = 0
        self.hold_repeat_misses = 0
        self.load_pages_reserved = 0

    # ------------------------------------------------------------------ counts
    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_pinned(self) -> int:
        return self._pinned

    @property
    def num_retained(self) -> int:
        return sum(len(g) for g in self._groups.values())

    @property
    def num_cold(self) -> int:
        return len(self._cold)

    def stats(self) -> dict:
        retained = self.num_retained
        return {
            "pages": self.num_pages - 1,
            "free": len(self._free),
            "pinned": self._pinned,
            "retained": retained,
            "retained_groups": len(self._groups),
            "cold": len(self._cold),
            "peak_pinned": self.peak_pinned,
            "gate_calls": self.gate_calls,
            "gate_cut": self.gate_cut,
            "gate_zero": self.gate_zero,
            "hit_blocks_in": self.hit_blocks_in,
            "hit_blocks_out": self.hit_blocks_out,
            "groups_evicted": self.groups_evicted,
            "groups_superseded": self.groups_superseded,
            "pages_evicted": self.pages_evicted,
            "cold_evicted": self.cold_evicted,
            "holds": len(self._holds),
            "holds_taken": self.holds_taken,
            "holds_expired": self.holds_expired,
            "hold_misses": self.hold_misses,
            "hold_cap_misses": self.hold_cap_misses,
            "hold_repeat_misses": self.hold_repeat_misses,
            "load_pages": self.load_pages_reserved,
        }

    def summary(self) -> str:
        """One line for the periodic engine log: where the pool's pages are, and what the hit gate did to the prefix cache's hits."""
        s = self.stats()
        offload = (
            f"; {s['holds']} windows held for saves ({s['holds_taken']} taken, "
            f"{s['hold_misses']} missed), {s['load_pages']} pages reserved for loads"
            if self.hold_slots
            else ""
        )
        return (
            f"SWA window pool: {s['pinned']}/{s['pages']} pages pinned, "
            f"{s['retained']} in {s['retained_groups']} tails, {s['cold']} cold, {s['free']} free; "
            f"prefix hits kept {s['hit_blocks_out']} of {s['hit_blocks_in']} blocks "
            f"({s['gate_cut']} cut, {s['gate_zero']} lost whole); "
            f"evicted {s['cold_evicted']} cold pages, {s['groups_evicted']} tails "
            f"({s['groups_superseded']} superseded)" + offload
        )

    # ------------------------------------------------------------------ pages
    def _free_page(self, page: int) -> None:
        block = self._block_of[page]
        if block >= 0 and self._page_of.get(block) == page:
            del self._page_of[block]
        self._block_of[page] = -1
        self._cold.pop(page, None)
        g = self._group[page]
        if g:
            members = self._groups.get(g)
            if members is not None:
                members.discard(page)
                if not members:
                    del self._groups[g]
            self._group[page] = 0
        self._free.append(page)

    def _prompt_floor(self, prompt_blocks: int) -> int:
        """Lowest block of the window behind a prompt's end that a decoding request keeps; blocks below it may be let go."""
        if not prompt_blocks:
            return 0
        return prompt_blocks - self.back_blocks - max(self.keep_extra, self.tail_slack)

    def _release_dead(self) -> None:
        """Unpin what live requests still hold behind every window they can read again.

        A request is only asked for its own slid-out pages at its own next step, and a long prompt prefills in chunks that other requests'
        chunks interleave with: each request sits on its whole last chunk while it waits. Those pages are dead weight, and the first
        request that finds the pool full takes them back (they go cold, and are the pages given up next). Safe against steps in flight: a
        page handed on is first written by a step enqueued after the one that last read it.
        """
        for seq_id, (below, prompt_blocks) in self._dead_below.items():
            held = self._held.get(seq_id)
            if not held or below <= 0:
                continue
            plo = self._prompt_floor(prompt_blocks)
            for i in [i for i in held if i < below and not (plo <= i < prompt_blocks)]:
                self._unpin(held.pop(i))

    def begin_batch(self) -> None:
        """A new batch is being built: what the previous batches' rows said is behind their windows is dead from here on."""
        self._dead_below.update(self._dead_next)
        self._dead_next.clear()

    def _take_page(self) -> int:
        if not self._free and not self._cold:
            self._release_dead()
        if not self._free and self._cold:
            # the oldest window a request left behind: cheaper than a tail the next turn of a conversation resumes from
            self._free_page(next(iter(self._cold)))
            self.cold_evicted += 1
        if not self._free:
            self._evict_group()
        if not self._free:
            raise SwaPoolExhausted(
                f"SWA pool exhausted: {self._pinned} pinned of {self.num_pages - 1} pages, nothing reclaimable"
            )
        return self._free.popleft()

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
            else:
                self._chill(page)

    # ------------------------------------------------------------------ hit gate
    def window_complete(self, ids: list[int], k: int) -> bool:
        """Whether the blocks [k - back_blocks, k) of `ids` all have a SWA page: the window behind boundary `k` is resident.

        A plain question: it counts nothing and refreshes nothing, so a caller that only re-checks a boundary (a connector's lowered hit) does
        not skew the gate's statistics or the pages' recency; `gate` is this plus the search for a lower boundary.
        """
        if k <= 0:
            return True
        nb = self.back_blocks
        po = self._page_of
        return all(ids[i] in po for i in range(k - nb if k > nb else 0, k))

    def gate(self, ids: list[int], boundary: int) -> int:
        """Rightmost boundary b <= `boundary` (in blocks) such that the blocks [b - back_blocks, b) all have a SWA page (0 is always valid)."""
        self.gate_calls += 1
        k = boundary
        if k <= 0:
            return 0
        nb = self.back_blocks
        po = self._page_of
        lo = k - nb if k > nb else 0
        if self.window_complete(ids, k):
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
        self.hit_blocks_in += k
        self.hit_blocks_out += best
        if best == 0:
            self.gate_zero += 1
        else:
            self.gate_cut += 1
            self._touch(ids, best - nb if best > nb else 0, best)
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

    def attach_hit(self, seq_id: int, ids: list[int], k: int) -> bool:
        """Pin the trailing-window pages of a claimed hit of `k` blocks. False (nothing pinned) if any of them is gone."""
        nb = self.back_blocks
        lo = k - nb if k > nb else 0
        pages = []
        for i in range(lo, k):
            p = self._page_of.get(ids[i])
            if p is None:
                return False
            pages.append((i, p))
        held = self._held.setdefault(seq_id, {})
        adopted = self._adopted.setdefault(seq_id, set())
        for i, p in pages:
            if i not in held:
                self._pin(p)
                held[i] = p
            if self._group[p]:
                adopted.add(self._group[p])
        # Best effort: the `tail_slack` blocks below the window. A connector saves the window of the chunk boundary just below this request's
        # prompt end, which can reach that far below the claimed hit's; a request that does not hold them leaves them to `finish`, which frees
        # the older group, and a conversation's turns lose their slack one after another.
        for i in range(max(0, lo - self.tail_slack), lo):
            p = self._page_of.get(ids[i])
            if p is not None and self._bound(p) and i not in held:
                self._pin(p)
                held[i] = p
                if self._group[p]:
                    adopted.add(self._group[p])
        return True

    # ------------------------------------------------------------------ per step
    def prepare_step(
        self,
        seq_id: int,
        ids,
        start: int,
        end: int,
        *,
        prompt_blocks: int = 0,
        resume_at: int | None = None,
    ) -> list[tuple[int, int]]:
        """Pages for the blocks the queries of positions [start, end) (+ lookahead) can read or write.

        `ids` is the request's block table (scheduler block ids).  Returns [(block id, page)] for the whole needed range,
        i.e. the runner's `swa_map` entries for this step.  Releases pages that slid out (keeping `keep_extra` blocks of margin so the
        tail window of the final published boundary survives).  Never fails for a pool sized by `plan_pools`; raises SwaPoolExhausted otherwise.

        `prompt_blocks` = full blocks of the request's prompt: the window behind the prompt's end is NOT released while the request decodes past it.
        That boundary is where the next turn of a conversation resumes (its prompt shares the previous *prompt*, not the model's generated text),
        so it must still be there when the request finishes (`finish`).

        `resume_at` = the lowest position the request's next step can start at (a prefill chunk's `end`; default `start`, which is right
        for a decode row): what lies behind its window is dead from then on and may be taken back by another request (`_release_dead`).
        """
        B = self.block_size
        held = self._held.setdefault(seq_id, {})
        resume = start if resume_at is None else max(start, resume_at)
        # in force from the next batch on: this batch's own rows still read and write what is behind their windows
        self._dead_next[seq_id] = (
            max(0, (resume - self.window + 1) // B - self.keep_extra),
            prompt_blocks,
        )
        hi_pos = end - 1 + self.lookahead
        hi = min(len(ids) - 1, hi_pos // B)
        lo = max(0, (start - self.window + 1) // B)
        out: list[tuple[int, int]] = []
        po = self._page_of
        # slid-out pages go back first: a chunk's new pages must be able to reuse the previous chunk's (the in-flight step that still reads
        # them is ahead of this one on the stream)
        floor = lo - self.keep_extra
        if floor > 0:
            plo = self._prompt_floor(prompt_blocks)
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

    def finish(self, seq_id: int, ids, n_pub: int, prompt_blocks: int = 0) -> None:
        """The request leaves (finished, preempted or aborted): retain the trailing window of its `n_pub` published blocks -- and the window
        behind its prompt's end, the boundary the conversation's next turn resumes from -- as one group; free the rest.
        """
        held = self._held.pop(seq_id, None)
        self._dead_below.pop(seq_id, None)
        self._dead_next.pop(seq_id, None)
        if not held:
            self._adopted.pop(seq_id, None)
            return
        nb = self.back_blocks
        keep_lo = n_pub - nb if n_pub > nb else 0
        pb = min(prompt_blocks, n_pub)
        slack = self.tail_slack
        plo = pb - nb - slack if pb > nb + slack else 0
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
                victims = [p for p in members if self._ref[p] == 0]
                for p in victims:
                    self._demote(p)
                if victims:
                    self.groups_superseded += 1

    def _demote(self, page: int) -> None:
        """A tail group's page the conversation has moved past: out of the group, cold (still a valid window for a hit)."""
        g = self._group[page]
        members = self._groups.get(g)
        if members is not None:
            members.discard(page)
            if not members:
                del self._groups[g]
        self._group[page] = 0
        self._chill(page)

    def invalidate(self, block_id: int) -> None:
        """`block_id` is about to hold new content: whatever SWA page it had describes the old content."""
        p = self._page_of.get(block_id)
        if p is None:
            return
        if self._ref[p] > 0:
            # A block is only reallocated when no request holds it, but a connector's hold (`hold_window`) outlives its request: the page stays
            # pinned for the save that is reading it and loses its binding, so it is freed when the hold is released.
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

    # ------------------------------------------------------------------ KV connector (host tier)
    def hold_window(self, token, ids, k: int, now: float) -> list[int] | None:
        """Pin the window of blocks [k - back_blocks, k) of `ids` until `release_hold(token)`: the pages a connector's save will read.

        Returns the pages in window order, or None when one of the window's blocks has no page (the window cannot be saved) or `hold_slots`
        windows are held already, or `token` holds a window already (the caller of a repeat reads the first one with `held_window(token)`, or lets
        it go with `release_hold(token)` first; a repeat is counted in `hold_misses` and `hold_repeat_misses`, not mistaken for a window that is
        gone). The hold belongs to no request: it outlives the request's `finish`, so the save can run after the request
        has left; `expire_holds` is the guard against a save that never reports.
        """
        if len(self._holds) >= self.hold_slots:
            self.hold_misses += 1
            self.hold_cap_misses += 1
            return None
        if token in self._holds:
            self.hold_misses += 1
            self.hold_repeat_misses += 1
            return None
        nb = self.back_blocks
        lo = k - nb if k > nb else 0
        pages = []
        for i in range(lo, k):
            p = self._page_of.get(ids[i])
            if p is None or not self._bound(p):
                self.hold_misses += 1
                return None
            pages.append(p)
        for p in pages:
            self._pin(p)
        self._holds[token] = (now, pages)
        self.holds_taken += 1
        return pages

    def held_window(self, token) -> list[int] | None:
        """The pages `hold_window(token, ...)` pinned, in window order; None if there is no such hold (released, or expired)."""
        rec = self._holds.get(token)
        return None if rec is None else list(rec[1])

    def release_hold(self, token) -> bool:
        """Let go of the window `hold_window(token, ...)` pinned; False if there is none (released, or expired)."""
        rec = self._holds.pop(token, None)
        if rec is None:
            return False
        for p in rec[1]:
            self._unpin(p)
        return True

    def expire_holds(self, now: float, ttl: float) -> int:
        """Release the holds older than `ttl` seconds; returns how many."""
        n = 0
        while self._holds:
            token, (taken, _pages) = next(iter(self._holds.items()))
            if now - taken < ttl:
                break
            self.release_hold(token)
            self.holds_expired += 1
            n += 1
        return n

    def reserve_for_load(self, seq_id: int, ids, k: int) -> list[int]:
        """Pages for the window of blocks [k - back_blocks, k) that a connector's load is about to fill: bound to the blocks, pinned for `seq_id`.

        Returns the pages in window order. A block the request already holds a page for (the hit it claimed) is left alone and its entry is
        `NULL_PAGE`: the page may be in another request's window too, so the loader writes that block's part into the scratch page instead.
        Raises `SwaPoolExhausted` if the pool cannot give the rest, and then gives back the pages this call took: a repeat call would
        otherwise find them held and answer `NULL_PAGE` for them, a window part the loader would skip into pages that never got its bytes.
        """
        nb = self.back_blocks
        lo = k - nb if k > nb else 0
        held = self._held.setdefault(seq_id, {})
        out = []
        taken: list[tuple[int, int, int]] = []
        try:
            for i in range(lo, k):
                if i in held:
                    out.append(self.NULL_PAGE)
                    continue
                block = ids[i]
                p = self._take_page()
                self._page_of[block] = p
                self._block_of[p] = block
                self._pin(p)
                held[i] = p
                taken.append((i, block, p))
                out.append(p)
        except SwaPoolExhausted:
            for i, block, p in reversed(taken):
                del held[i]
                # the page never held this block's KV: unbind it before it is unpinned, so it goes back to the free list, not to the cold ones
                if self._page_of.get(block) == p:
                    del self._page_of[block]
                self._block_of[p] = -1
                self._unpin(p)
            raise
        self.load_pages_reserved += len(taken)
        return out

    def held_pages(self, seq_id: int) -> dict[int, int]:
        return self._held.get(seq_id, {})


# ---------------------------------------------------------------------------------------------------------------------------------
# configuration helpers shared by the runner (sizing, binding) and the scheduler (BlockManager): both must reach the same answer
# ---------------------------------------------------------------------------------------------------------------------------------

#: name of the STATE sizing class (`pool_layout.sub_pool_spec`) that backs the SWA pool; its entry = one scheduler block of SWA layers
SWA_POOL_CLASS = "swa_window"

#: windows a KV connector's saves may have pinned at once (`SwaWindowManager.hold_slots`); the pool is sized for them
HOLD_SLOTS = 32


def swa_pool_pages(config) -> int:
    """Pages of the SWA window pool this engine runs with, 0 without one.

    Known once the runner has sized the pools (`Config.pool_entries`): the scheduler's `BlockManager` and a KV connector's two halves all
    read it, and the pool is on exactly where it says so.
    """
    return int((getattr(config, "pool_entries", None) or {}).get(SWA_POOL_CLASS, 0))


def connector_window_geometry(config, block_size: int) -> tuple[int, int]:
    """`(tail_slack, hold_slots)` of the pool's manager and plan: what a KV connector that moves the window needs, `(0, 0)` without one.

    The connector saves the window at a prompt's end rounded down to its chunk, which lies up to `chunk_blocks - 1` blocks below the
    last full block.
    """
    kvc = getattr(config, "kv_transfer_config", None)
    if not kvc:
        return 0, 0
    from atom.kv_transfer.offload.mooncake_store.config import store_chunk_tokens

    return max(0, store_chunk_tokens(kvc) // block_size - 1), HOLD_SLOTS


#: tokens past a decode row's context its step may touch (placeholders of a deferred step, speculative drafts); the scheduler widens the
#: row's range by this on both sides and the manager's `lookahead_tokens` covers the same span
DECODE_SLACK_TOKENS = 8


def pack_assign(pairs):
    """[(block id, page)] -> (int32 ids, int32 pages) or None (the runner scatters them into swa_map)."""
    if not pairs:
        return None
    import numpy as np

    arr = np.asarray(pairs, dtype=np.int32)
    return arr[:, 0].copy(), arr[:, 1].copy()


#: tails (finished requests' last windows) the pool keeps for prefix hits, besides what live requests pin
RETAINED_TAILS = 64

#: blocks a retained group holds beyond one window (the generated part of the request)
RETAINED_SLACK = 16

#: smallest pool `SwaWindowManager` accepts
MIN_SWA_PAGES = 8


def swa_pool_refusal(config) -> str | None:
    """Why this *engine configuration* cannot use the window-only layout, or None.

    Only what `Config` says; what the model's layers say (their window, their attention class) is the attention builder's to add
    (`AiterAttentionMetadataBuilder._plan_swa_pool`).  Each reason is a combination the layout has not been taught, and the
    layout is switched off for it rather than refused: the single pool is what every one of them already runs.
    """
    if not getattr(config, "swa_window_kv_pool", True):
        return "disabled by --no-swa-window-kv-pool"
    if getattr(config, "kv_cache_dtype", None) not in ("fp8", "bf16"):
        return f"--kv-cache-dtype {getattr(config, 'kv_cache_dtype', None)} (fp8 and bf16 only)"
    if getattr(config, "kv_transfer_config", None):
        from atom.kv_transfer.offload.mooncake_store.config import window_pool_refusal

        reason = window_pool_refusal(config)
        if reason:
            return reason
    if getattr(config, "enable_rapidserve", False):
        return "RapidServe prefill/decode disaggregation"
    if getattr(config, "enable_mixed_prefill_decode", False):
        return "mixed prefill/decode batches"
    if getattr(config, "pipeline_parallel_size", 1) != 1:
        return "pipeline parallelism"
    if getattr(config, "decode_context_parallel_size", 1) != 1:
        return "decode context parallelism"
    if (
        getattr(config, "prefill_context_parallel_size", 1) != 1
        or getattr(config, "sequence_parallel_size", 1) != 1
    ):
        return "prefill context / sequence parallelism"
    if getattr(config, "enable_tbo", False) or getattr(
        config, "enable_tbo_decode", False
    ):
        return "two-batch overlap"
    if getattr(config, "enable_dp_attention", False):
        # Each rank's scheduler would hand out its own pages and a rank with no work runs dummy steps through the same `swa_map`; that is
        # designed to be safe (dummy rows write the scratch page) but has not been run, so it keeps the single pool like the other topologies.
        return "data-parallel attention"
    spec = getattr(config, "speculative_config", None)
    if (
        spec is not None
        and (getattr(spec, "num_speculative_tokens", 0) or 0) >= DECODE_SLACK_TOKENS
    ):
        return f"{spec.num_speculative_tokens} speculative tokens (a decode row's window slack is {DECODE_SLACK_TOKENS})"
    return None


def swa_pool_plan(
    max_num_seqs: int,
    max_num_batched_tokens: int,
    window: int,
    block_size: int,
    *,
    keep_extra: int = 2,
    tail_slack: int = 0,
    hold_slots: int = 0,
):
    """(entries_per_req, extra_entries) of the SWA STATE class, in scheduler blocks.

    A running request pins its window (+ the step's rows + lookahead + the margin that keeps the final tail alive); the prefill batches pin
    at most two chunks' worth of extra blocks (slid-out pages are released at the request's next step); on top of that the pool keeps
    RETAINED_TAILS tails of finished requests so prefix hits can resume. With a KV connector that saves windows (`tail_slack`,
    `hold_slots` of `SwaWindowManager`) the window behind a prompt's end is `tail_slack` blocks longer, and `hold_slots` windows more
    may be pinned for saves in flight.
    """
    back = -(-(window - 1) // block_size)
    # a decoding request pins its window and, until it finishes, the window behind its prompt's end (`prepare_step(prompt_blocks=)`)
    per_req = 2 * back + max(keep_extra, tail_slack) + 3
    chunk_blocks = -(-max_num_batched_tokens // block_size)
    # two chunks: a request's pages of its last step are only handed back by its next `prepare_step`, so the previous prefill batch overlaps;
    # a retained group is a window plus the blocks the request generated (the output-end window overlaps the prompt-end one)
    extra = (
        2 * chunk_blocks
        + 4 * per_req
        + RETAINED_TAILS * (back + RETAINED_SLACK + tail_slack)
        + hold_slots * back
    )
    return per_req, extra
