# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Queue-aware eviction (`ATOM_SCHED_RETAIN_WAITING_PREFIX`).

Under FIFO admission plain LRU spends the queue head's prefix first: it was
released longest ago, and it is the one needed next. A `Scheduler` whose block
manager built a `RetainingBlockPool` (decided once, in `Scheduler.__init__`)
builds one `WaitingRetention` and hands it `waiting` once a tick (`refresh`);
it names, to that pool, the cached content the head of the queue will claim
(`RetainingBlockPool.set_retention`, `update_retention`), so content no waiting
request names goes first and the named content goes from the back of the queue
forward. Order only: no block is pinned, so no fit check changes. Any other
scheduler builds none.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections.abc import Callable, Iterable
from math import inf
from typing import TYPE_CHECKING

from atom.model_engine.sequence import Sequence, SequenceStatus

if TYPE_CHECKING:
    from atom.model_engine.block_manager import BlockManager

# How many requests from the head of `waiting` are named: past a C64 point's
# whole queue. Those set aside for a load lane are named too and not counted.
_RETAIN_WAITING_DEPTH = 64

# Claim keys: fresh ones this far apart, and an arrival this far past the last.
_RETAIN_KEY_STEP = 1024.0


def _longest_increasing(values: list[float]) -> list[int]:
    """Indices of a longest strictly increasing subsequence of `values`."""
    tails: list[float] = []
    tail_at: list[int] = []
    before = [-1] * len(values)
    for i, v in enumerate(values):
        j = bisect_left(tails, v)
        if j == len(tails):
            tails.append(v)
            tail_at.append(i)
        else:
            tails[j] = v
            tail_at[j] = i
        before[i] = tail_at[j - 1] if j else -1
    out: list[int] = []
    i = tail_at[-1] if tail_at else -1
    while i >= 0:
        out.append(i)
        i = before[i]
    return out[::-1]


class WaitingRetention:
    """The waiting window a block manager's pool orders its eviction by."""

    def __init__(self, bm: BlockManager) -> None:
        self.bm = bm
        self.kv = bm.kv
        # The waiting requests (ids, in order) the window was last built from.
        self._signature: tuple = ()
        # The window: seq id -> (claim key, full prompt chain), in queue order;
        # each named hash's claim (the pool gets a copy and the changes); and,
        # for each hash more than one of them names, every claimant's key,
        # sorted.
        self._window: dict[int, tuple[float, list[int]]] = {}
        self._claim: dict[int, float] = {}
        self._more: dict[int, list[float]] = {}

    def refresh(
        self,
        waiting: Iterable[Sequence],
        passed_over: Callable[[Sequence], bool] | None = None,
    ) -> None:
        """Point the pool's eviction order at the current waiting queue. A request
        set aside (`passed_over`) takes none of the `_RETAIN_WAITING_DEPTH` places
        and keeps its claims while it is ahead of the first request past them.

        Updated only when the head `_RETAIN_WAITING_DEPTH` requests in WAITING
        change (an arrival, an admission, a preemption, a reorder); an update
        costs the chains of the requests that entered, left or moved
        (`set_heads`).
        """
        num_left = _RETAIN_WAITING_DEPTH
        heads = []
        for seq in waiting:
            if passed_over is None or not passed_over(seq):
                if num_left == 0:
                    break
                num_left -= 1
            if seq.status == SequenceStatus.WAITING:
                heads.append(seq)
        signature = tuple(seq.id for seq in heads)
        if signature == self._signature:
            return
        self._signature = signature
        if heads:
            self.set_heads(heads)
        else:
            self.clear()

    def set_heads(self, waiting: Iterable[Sequence]) -> int:
        """Name the cached content the waiting queue will claim, in queue order
        (`RetainingBlockPool.set_retention`).

        Each request's full prompt-block chain is claimed under its key, a
        positive float growing along `waiting`; a hash two requests share
        keeps the earlier claim. The chain is the one admission walks
        (`BlockManager.full_prompt_chain`), completed here for a request that
        has not been walked yet, so it is hashed once either way.

        Keys are stable, so a call costs the requests that entered, left or
        moved, and the pool moves only the blocks under the claims that
        changed (`RetainingBlockPool.update_retention`): a longest run of the previous
        requests still in order keeps its keys, and every other request gets
        one between its kept neighbours. With none kept, or a gap a float
        cannot split, every key is drawn afresh (`_rebuild`); the pool
        ends the same either way. Returns how many hashes are named.
        """
        heads = list(waiting)
        changed = self._increment(heads)
        if changed is None:
            self._rebuild(heads)
        else:
            claim = self._claim
            for h, key in changed.items():
                if key is None:
                    claim.pop(h, None)
                else:
                    claim[h] = key
            self.kv.update_retention(changed)
        return len(self._claim)

    def _increment(self, heads: list[Sequence]) -> dict[int, float | None] | None:
        """Move the window to `heads`: the claims that changed (hash -> new
        key, None for unclaimed), or None, with nothing moved, when the keys
        have to be drawn afresh."""
        old = self._window
        stay = [i for i, seq in enumerate(heads) if seq.id in old]
        kept = [
            stay[j] for j in _longest_increasing([old[heads[i].id][0] for i in stay])
        ]
        if not kept:
            return None
        n = len(heads)
        keys: list[float] = [0.0] * n
        for i in kept:
            keys[i] = old[heads[i].id][0]
        lo, start = 0.0, 0
        for end in kept + [n]:
            if end > start:  # evenly inside the gap, a step apart past the tail
                hi = keys[end] if end < n else inf
                step = (hi - lo) / (end - start + 1) if end < n else _RETAIN_KEY_STEP
                for i in range(start, end):
                    key = lo + step * (i - start + 1)
                    if not (keys[i - 1] if i > start else lo) < key < hi:
                        return None
                    keys[i] = key
            if end < n:
                lo, start = keys[end], end + 1
        more = self._more
        claim = self._claim
        changed: dict[int, float | None] = {}
        kept_ids = {heads[i].id for i in kept}
        for seq_id, (key, chain) in old.items():
            if seq_id in kept_ids:
                continue
            for h in chain:  # drop the claims of those that left or moved
                claimants = more.get(h)
                if claimants is None:
                    changed[h] = None
                    continue
                del claimants[bisect_left(claimants, key)]
                if len(claimants) == 1:
                    del more[h]
                changed[h] = claimants[0]
        window: dict[int, tuple[float, list[int]]] = {}
        for seq, key in zip(heads, keys):
            entry = old.get(seq.id)
            if seq.id not in kept_ids:  # entered or moved: claim under `key`
                chain = self.bm.full_prompt_chain(seq) if entry is None else entry[1]
                entry = (key, chain)
                for h in chain:
                    cur = changed[h] if h in changed else claim.get(h)
                    if cur is None:
                        changed[h] = key
                        continue
                    claimants = more.get(h)
                    if claimants is None:
                        more[h] = [cur, key] if cur <= key else [key, cur]
                    else:
                        insort(claimants, key)
                    if key < cur:
                        changed[h] = key
            window[seq.id] = entry
        self._window = window
        return changed

    def _rebuild(self, heads: list[Sequence]) -> None:
        """Every claim from scratch, under fresh keys."""
        claim: dict[int, float] = {}
        more: dict[int, list[float]] = {}
        window: dict[int, tuple[float, list[int]]] = {}
        for i, seq in enumerate(heads):
            key = _RETAIN_KEY_STEP * (i + 1)
            chain = self.bm.full_prompt_chain(seq)
            window[seq.id] = (key, chain)
            for h in chain:
                cur = claim.get(h)
                if cur is None:
                    claim[h] = key
                elif h in more:
                    more[h].append(key)
                else:
                    more[h] = [cur, key]
        self._window, self._more = window, more
        self._claim = claim
        self.kv.set_retention(dict(claim))

    def clear(self) -> None:
        self._window, self._claim, self._more = {}, {}, {}
        self.kv.set_retention(None)
