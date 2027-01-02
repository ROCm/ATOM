# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import array
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import islice
from time import monotonic

from atom.model_engine.kv_block import Block
from atom.model_engine.kv_block_pool import KVBlockPool


class ReleaseOrder:
    """Block ids in release order, each with its release time.

    What an `OrderedDict[int, float]` gave the pool — append at the back,
    remove any id, pop the front, all O(1) — as a doubly linked list threaded
    through flat arrays indexed by block id. Block ids are dense in
    `[0, capacity)`, so the arrays are allocated once and never grow.

    A dict cannot be used here at scale: deleting leaves a dummy slot that
    later inserts do not reuse, so a steady free/claim churn exhausts the table
    and forces an O(n) rebuild in the middle of a scheduler step — ~100 ms at
    the ~650K entries a large decode pool holds, which every DP rank then waits
    for. The storage here is never resized or rebuilt.

    The links are lists rather than `array("i")`: reading an array item boxes
    a new int and writing one unboxes it, which made each link update cost
    more than the `OrderedDict` op it replaced; a list read hands back the
    int it holds. `BlockPool` stores its own `Block.block_id` objects, so the
    lists add no int objects of their own, and being built with the pool they
    fall under the startup `gc.freeze()` like `BlockPool.blocks`. The times
    stay an `array("d")`: they are written when an id is linked while
    stamping, and copied on SLRU demotion (`PinningBlockPool.free` also writes
    that of an id still held).

    Setting an id already present keeps its position and replaces its time,
    as assigning to an existing `OrderedDict` key does.

    The fields are public because `BlockPool` inlines `put`, `discard` and
    `popleft` on its per-block paths: there a method call costs as much as
    the link update itself, and is what an `OrderedDict` op did not pay.
    Anything that writes them keeps `size` equal to the number of members.
    """

    __slots__ = ("end", "next", "prev", "size", "times")

    def __init__(self, capacity: int):
        # Slot `capacity` is the sentinel: its `next` is the front, its
        # `prev` the back. `prev[i] == -1` is what makes `i` absent.
        self.end = end = capacity
        self.prev = [-1] * (capacity + 1)
        self.next = [-1] * (capacity + 1)
        self.prev[end] = self.next[end] = end
        self.times = array.array("d", [0.0]) * capacity
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def __contains__(self, block_id: int) -> bool:
        # The range check keeps the sentinel and negative ids out, as an
        # `OrderedDict` would; the pool's own paths read `prev` directly.
        return 0 <= block_id < self.end and self.prev[block_id] >= 0

    def __iter__(self) -> Iterator[int]:
        nxt, end = self.next, self.end
        block_id = nxt[end]
        while block_id != end:
            yield block_id
            block_id = nxt[block_id]

    def items(self) -> Iterator[tuple[int, float]]:
        times = self.times
        for block_id in self:
            yield block_id, times[block_id]

    def first(self) -> int:
        """The front id; the container must not be empty."""
        return self.next[self.end]

    def released(self, block_id: int) -> float:
        return self.times[block_id]

    def put(self, block_id: int, released: float) -> None:
        self.times[block_id] = released
        prev = self.prev
        if prev[block_id] < 0:
            end = self.end
            back = prev[end]
            prev[block_id] = back
            prev[end] = block_id
            nxt = self.next
            nxt[block_id] = end
            nxt[back] = block_id
            self.size += 1

    def discard(self, block_id: int) -> None:
        if block_id < 0 or block_id >= self.end:
            return
        prev = self.prev
        before = prev[block_id]
        if before >= 0:
            nxt = self.next
            after = nxt[block_id]
            nxt[before] = after
            prev[after] = before
            prev[block_id] = -1
            self.size -= 1

    def popleft(self) -> tuple[int, float]:
        """Remove and return the front id and its time; raises when empty."""
        nxt, end = self.next, self.end
        block_id = nxt[end]
        if block_id == end:
            raise KeyError("pop from an empty ReleaseOrder")
        after = nxt[block_id]
        nxt[end] = after
        prev = self.prev
        prev[after] = end
        prev[block_id] = -1
        self.size -= 1
        return block_id, self.times[block_id]

    def clear(self) -> None:
        # Walks only the members; `next` is left as is, so the walk is safe.
        prev = self.prev
        for block_id in self:
            prev[block_id] = -1
        end = self.end
        prev[end] = self.next[end] = end
        self.size = 0


@dataclass(frozen=True)
class BlockRetirement:
    """What taking the highest block out of the pool cost.

    `moved_to` is -1 when the block was free and could simply be dropped.
    Otherwise it is where the block's contents now live, and every holder's
    block table has to follow — which is why this is reported rather than
    handled here: the pool does not know who holds what.
    """

    retired: int
    moved_to: int


class BlockPool(KVBlockPool):
    """Paged blocks with ref counts and a content-addressed index.

    ATOM's own `KVBlockPool`: the bookkeeping lives in this process, over a
    tensor this process allocated.

    `BlockManager` owns the one instance, over the compressed KV blocks. This
    was split out when a second pool existed — the sliding window was its own
    content-addressed block pool, driven in lockstep with this one — and is
    kept separate because the class it serves is a whole mechanism (free list,
    hash index, lazy eviction) rather than a helper of the manager. The window
    is a per-request ring sharing a slot with the compressor state now; see
    `v4_pool_geometry.py`.

    Eviction is lazy: a freed block keeps its hash and contents until its slot
    is handed out for something else, so a later request can still claim a
    freed-but-not-overwritten block. `allocate` — not `free` — is therefore the
    eviction event, and `on_evict` fires there. `take_fresh` evicts too, but
    returns the hashes to its caller instead of calling `on_evict`.

    Free blocks sit in one of two containers, by whether they still hold
    reusable content:

      `_vacant`    no hash. Nothing is lost by taking one, so they go first,
                   lowest id first — which also drains the top of the pool,
                   where a shrinking boundary eats.
      `_cached`    still reachable by hash. Least-recently-freed first, so
                   handing one out evicts the coldest content.

    One queue for both would evict a cached block while a vacant one waited
    behind it, purely on release order.

    Both cached containers map a block to the `monotonic()` time it was
    released, so the PAGE checkpoint store can weigh the next cached block
    against its coldest image (`next_reusable_release`) instead of always
    spending the cached block first. Only that store and `PinningBlockPool` read
    the time, so it is taken only with one of them (`stamp_release`); otherwise
    it is 0.

    Same-hash copies: with `dedupe` the older copy of a block that a recompute
    (or a load) published again is freed at once if nobody holds it
    (`publish`), and a block released while the index names its content
    elsewhere, or no longer names it, goes to the vacant units, not to the
    LRU: no prefix hit can reach either, and each would otherwise wait its
    turn in the LRU holding a unit a cached block could use.

    `_cached` is a `ReleaseOrder` rather than a queue because `claim` takes a
    *named* block off the free list on every prefix hit: left in place, its
    entry would put the block back at its old position when it is freed again,
    which is the LRU order inverted for exactly the blocks being reused most.
    Removing it costs O(1) here and O(n) from a deque, on a path that runs once
    per hit block. It is not an `OrderedDict` because that churn makes a dict
    rebuild itself; see `ReleaseOrder`.

    Optional ``slru`` puts blocks claimed for reuse into a bounded protected
    queue on release. New content remains probationary until claimed, so a
    stream of one-off prefixes cannot evict the whole hot set. Vacant blocks
    still go first; referenced blocks are never candidates in either policy.
    """

    def __init__(
        self,
        num_blocks: int,
        on_evict: Callable[[int], None] | None = None,
        max_blocks: int | None = None,
        cache_policy: str = "lru",
        protected_ratio: float = 0.5,
        on_remap: Callable[[int], None] | None = None,
        reserve_null_block: bool = False,
    ):
        cache_policy = cache_policy.strip().lower()
        if cache_policy not in {"lru", "slru"}:
            raise ValueError(f"unknown prefix cache policy: {cache_policy!r}")
        if not 0 < protected_ratio < 1:
            raise ValueError("protected_ratio must be between 0 and 1")
        self.cache_policy = cache_policy
        self.protected_ratio = protected_ratio
        self._stamp_release = False
        self._reused: set[int] = set()
        # `max_blocks` is how far `extend` may go, and so how many Block
        # objects exist. It is the pool's share of a fixed plane rather than
        # its current size; a pool with a pinned boundary passes neither and
        # gets a maximum equal to its size.
        self.max_blocks: int = num_blocks if max_blocks is None else max_blocks
        # Only SLRU ever puts a block in `_protected` (an id gets there only
        # through `_reused`, which only SLRU fills), so plain LRU gets an
        # empty one and does not pay for links it would never use.
        self._protected = ReleaseOrder(self.max_blocks if cache_policy == "slru" else 0)
        # Zero-padded block tables must never read a raw checkpoint image.
        self._first_block = int(reserve_null_block)
        if not self._first_block <= num_blocks <= self.max_blocks:
            raise ValueError(
                f"{num_blocks} blocks outside {self._first_block}..{self.max_blocks}"
            )
        # Physical exclusive block-ID bound; capacity is num_usable_blocks.
        self.num_blocks: int = num_blocks
        self._on_evict = on_evict
        # Called with a hash whose index entry moved to another block id
        # (republished elsewhere, `_adopt`): ids resolved before then are stale.
        self._on_remap = on_remap
        self.blocks: list[Block] = [Block(i) for i in range(self.max_blocks)]
        self._hash_to_block_id: dict[int, int] = {}
        # Bumped when a hash leaves the index or moves to another id (not when
        # one is added): ids resolved at version v still hold while it is v.
        self.index_version: int = 0
        # `_vacant` may hold ids that were re-claimed straight off the free
        # list (`claim`) or retired, so membership in the set — not presence
        # in a container — is what makes an id free; `pop` skips the stale
        # entries. `_cached` and `_protected` hold only free ids with a hash,
        # so nothing that reads them checks: every path that takes a free id
        # unlinks it (`_take_named`, `claim_many`, `_take_free`, `take_fresh`),
        # and so does every one that drops a free block's hash (`_discard_free`,
        # `clear_index`).
        self._vacant: list[int] = list(range(self._first_block, num_blocks))
        self._cached = ReleaseOrder(self.max_blocks)
        self._free: set[int] = set(self._vacant)
        self._used: set[int] = set()
        # Raw PAGE units reserved by multi-unit objects such as state checkpoints.
        self._raw_unit_owner: dict[int, tuple[Hashable, int]] = {}
        # Same-hash copies: with `dedupe` the older copy of a block that a recompute (or a load) published again is freed at once if nobody holds it
        # (`publish`), and a block released while the index names its content elsewhere, or no longer names it, goes to the vacant units, not to the LRU:
        # no prefix hit can reach either, and each would otherwise wait its turn in the LRU holding a unit a cached block could use.
        self.dedupe = False
        self.dedupe_replaced = 0  # older free copies dropped by `publish`
        self.dups_dropped = 0  # blocks released as non-canonical copies
        self.blocks_allocated = 0  # fresh contents taken (`allocate`): the turnover of the cache (raw units included, see `raw_units_taken`)
        self.raw_units_taken = 0  # ... of which raw PAGE units (state / window images)
        # Reusable content this pool destroyed, split by what destroyed it.
        # Both are evictions in the sense that a later prefix hit is now
        # impossible, and they read the same in a hit rate, but they want
        # opposite fixes — the same reason `StateSlotPool` keeps `evicted`
        # and `orphaned` apart:
        #   `blocks_evicted`  the pool was out of vacant blocks and spent a
        #                     cached one. Says the paged pool is too small.
        #   `blocks_retired`  the boundary moved down over cached content.
        #                     Says the split is wrong, not the total.
        # Counted here rather than derived from `on_evict` because that hook
        # also fires for relocation (`_adopt`), which destroys nothing: the
        # hash moves to the block that adopted it.
        self.blocks_evicted: int = 0
        self.blocks_retired: int = 0

    @property
    def stamp_release(self) -> bool:
        """Whether a release records `monotonic()`; see the class doc."""
        return self._stamp_release

    @stamp_release.setter
    def stamp_release(self, on: bool) -> None:
        # One way: `free` writes a release time only while stamping, and
        # leaves an unstamped slot at the 0.0 it was made with. Turning
        # stamping off again would expose a block's older time instead.
        if self._stamp_release and not on:
            raise ValueError("release stamping cannot be turned off")
        self._stamp_release = bool(on)

    # ------------------------------- counts -------------------------------- #
    @property
    def num_usable_blocks(self) -> int:
        """Allocation capacity, excluding the reserved padding block."""
        return self.num_blocks - self._first_block

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return len(self._used)

    @property
    def num_indexed(self) -> int:
        """Blocks reachable by content hash, live or merely not-yet-overwritten."""
        return len(self._hash_to_block_id)

    def has_free(self, n: int) -> bool:
        return len(self._free) >= n

    def is_used(self, block_id: int) -> bool:
        return block_id in self._used

    def block(self, block_id: int) -> Block:
        return self.blocks[block_id]

    @property
    def num_reusable_free(self) -> int:
        """Free blocks still holding content a prefix hit could claim.

        The pool's headroom before the *next* allocation has to evict: while
        vacant blocks remain this is slack, and once they are gone every
        allocation spends one of these. `num_free - num_reusable_free` is the
        vacant count, which is the number that actually has to reach zero
        before `blocks_evicted` can start moving.
        """
        return len(self._cached) + len(self._protected)

    def next_reusable_release(self) -> float | None:
        """Release time of the cached block `_take_free` spends next, or None.

        Vacant blocks go before it, so this is what the first allocation past
        the vacant ones destroys.
        """
        for order in (self._cached, self._protected):
            if order:
                return order.released(order.first())
        return None

    def eviction_stats(self) -> dict[str, int]:
        """Content this pool destroyed, and the headroom it has left.

        Counters, not rates, for the same reason `EngineStats.cache_statistics`
        hands back counts: a rate cannot be summed across DP ranks that saw
        different traffic.
        """
        return {
            "blocks_evicted": self.blocks_evicted,
            "blocks_retired": self.blocks_retired,
            "blocks_total": self.num_usable_blocks,
            "blocks_used": self.num_used,
            "blocks_free": self.num_free,
            "blocks_free_reusable": self.num_reusable_free,
            "blocks_indexed": self.num_indexed,
        }

    # ------------------------------- index --------------------------------- #
    def lookup(self, h: int) -> int:
        """Block id indexed under content hash `h`, or -1."""
        return self._hash_to_block_id.get(h, -1)

    @property
    def index_get(self):
        """The index's own `dict.get`: block id or None, for C-speed lookups
        of a whole chain with `map`. Read it per walk, not once per pool."""
        return self._hash_to_block_id.get

    def count_used(self, block_ids: list[int], n: int) -> int:
        """How many of the first `n` of `block_ids` (distinct) some live
        sequence holds. No slice; the set it builds holds only the used ids,
        and a waiting head's hit blocks are mostly free."""
        return len(self._used.intersection(islice(block_ids, n)))

    def claim_many(self, block_ids) -> None:
        """`claim` each of `block_ids`, in order, with the lookups hoisted and
        `_take_named` inlined: a prefix hit runs this once per hit block."""
        blocks, used, reused = self.blocks, self._used, self._reused
        use, unfree = used.add, self._free.discard
        slru = self.cache_policy == "slru"
        # Only an id in `_reused` can be in `_protected` (see `_take_named`),
        # and only SLRU adds to it, so under LRU an empty set stays empty.
        protected = self._protected if slru else None
        cached = self._cached
        prev, nxt = cached.prev, cached.next
        unlinked = 0
        try:
            for block_id in block_ids:
                block = blocks[block_id]
                if slru and block.hash != -1:
                    reused.add(block_id)
                if block_id in used:
                    block.ref_count += 1
                    continue
                assert block.ref_count == 0
                block.ref_count = 1
                unfree(block_id)
                before = prev[block_id]  # `cached.discard(block_id)`
                if before >= 0:
                    after = nxt[block_id]
                    nxt[before] = after
                    prev[after] = before
                    prev[block_id] = -1
                    unlinked += 1
                if protected is not None and block_id in reused:
                    protected.discard(block_id)
                use(block_id)
        finally:
            cached.size -= unlinked

    def publish(self, block_id: int, h: int, token_ids: array.array | bytes) -> None:
        """Index `block_id` under the content hash of the tokens it now holds.
        A different hash it was indexed under goes, as on eviction: indexed
        content never changes."""
        block = self.blocks[block_id]
        index = self._hash_to_block_id
        old = block.hash
        if old not in (-1, h) and index.get(old) == block_id:
            del index[old]
            self.index_version += 1
            if self._on_evict is not None:
                self._on_evict(old)
        block.update(h, token_ids)
        prev = index.get(h)
        if prev == block_id:
            return
        index[h] = block_id
        if prev is not None:
            self.index_version += 1
            if self._on_remap is not None:
                self._on_remap(h)
            if self.dedupe and prev in self._free:
                self._discard_free(prev)
                self.dedupe_replaced += 1

    def clear_index(self) -> None:
        """Drop every content-hash entry, keeping blocks live sequences hold.

        Those stay valid through their block_table refs; they are simply no
        longer reachable by hash, so no future request can claim them.
        """
        self._hash_to_block_id.clear()
        self.index_version += 1
        for block in self.blocks:
            if block.ref_count == 0:
                block.hash = -1
                block.token_bytes = b""
        # Every free block is vacant now, and which container an id is in is
        # only ever decided from its hash — so the split has to be redrawn
        # here rather than left to drift.
        self._cached.clear()
        self._protected.clear()
        self._reused.clear()
        self._vacant = sorted(self._free)
        heapify(self._vacant)

    def _unindex(self, block_id: int) -> bool:
        """Drop `block_id`'s index entry and forget what it held.

        Returns whether an index entry actually went — i.e. whether reusable
        content was destroyed. A block with no hash, or one whose hash the
        index has since re-pointed elsewhere, costs nothing to drop, and the
        callers that count evictions must not count those.
        """
        block = self.blocks[block_id]
        if block_id in self._reused:  # see `_take_named`
            self._protected.discard(block_id)
            self._reused.discard(block_id)
        dropped = False
        if block.hash != -1 and self._hash_to_block_id.get(block.hash) == block_id:
            del self._hash_to_block_id[block.hash]
            self.index_version += 1
            dropped = True
            if self._on_evict is not None:
                self._on_evict(block.hash)
        block.hash = -1
        block.token_bytes = b""
        return dropped

    # ---------------------------- allocation ------------------------------- #
    def _take_free(self) -> int:
        """Next free block id, or -1. Vacant before cached; see the class doc.

        An entry of the vacant heap is stale when the block has since been
        taken, or has gained a hash and so belongs in the other container.
        """
        while self._vacant:
            block_id = heappop(self._vacant)
            if block_id in self._free and self.blocks[block_id].hash == -1:
                self._free.discard(block_id)
                return block_id
        # `self._cached.popleft()`, inlined: past the vacant blocks every block
        # taken by itself comes through here (`take_fresh` takes a run).
        cached = self._cached
        nxt, prev, end = cached.next, cached.prev, cached.end
        block_id = nxt[end]
        if block_id != end:
            after = nxt[block_id]
            nxt[end] = after
            prev[after] = end
            prev[block_id] = -1
            cached.size -= 1
        elif self._protected:
            block_id, _ = self._protected.popleft()
        else:
            return -1
        self._free.discard(block_id)
        return block_id

    def pop(self) -> int:
        block_id = self._take_free()
        if block_id < 0:
            raise AssertionError("No free blocks available")
        return block_id

    def _take_named(self, block_id: int) -> None:
        """Take one specific block off the free list, content and all.

        The cached half is ordered by when a block was released, so an id left
        in it after being taken would come back at its old position rather than
        the end — see the class doc. The vacant half is ordered by id, where a
        leftover entry is only a wasted pop.
        """
        self._free.discard(block_id)
        cached = self._cached
        prev = cached.prev
        before = prev[block_id]  # `cached.discard(block_id)`, inlined
        if before >= 0:
            nxt = cached.next
            after = nxt[block_id]
            nxt[before] = after
            prev[after] = before
            prev[block_id] = -1
            cached.size -= 1
        # Only `free` and `PinningBlockPool` put an id in `_protected`, and only
        # one in `_reused`; every path that drops it from `_reused` drops it from
        # there too. The set lookup skips a call on every hit and allocation, and
        # under plain LRU `_reused` is always empty.
        if block_id in self._reused:
            self._protected.discard(block_id)

    def allocate(self, block_id: int) -> Block:
        """Take `block_id` for fresh content, evicting whatever it held."""
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if self._unindex(block_id):
            self.blocks_evicted += 1
        block.reset()
        self._take_named(block_id)
        self._used.add(block_id)
        self.blocks_allocated += 1
        return block

    def take_fresh(self, count: int) -> tuple[list[int], list[int]] | None:
        """`pop` and `allocate` of `count` blocks in one pass over the free
        list. Plain LRU only: SLRU chooses each block it spends by more than
        its place in it."""
        if self.cache_policy != "lru":
            return None
        blocks, free = self.blocks, self._free
        taken: list[int] = []
        vacant = self._vacant
        while vacant and len(taken) < count:
            block_id = heappop(vacant)
            if block_id in free and blocks[block_id].hash == -1:
                free.discard(block_id)
                taken.append(block_id)
        evicted: list[int] = []
        index = self._hash_to_block_id
        # Then the front of `_cached`, taken off as one piece: it links free
        # blocks with a hash only (see where `__init__` makes it).
        cached = self._cached
        nxt, prev, end = cached.next, cached.prev, cached.end
        num_vacant = len(taken)
        block_id = nxt[end]
        while block_id != end and len(taken) < count:
            prev[block_id] = -1
            taken.append(block_id)
            h = blocks[block_id].hash
            if index.get(h) == block_id:
                del index[h]
                evicted.append(h)
            block_id = nxt[block_id]
        nxt[end] = block_id
        prev[block_id] = end
        cached.size -= len(taken) - num_vacant
        free.difference_update(taken)
        for block_id in taken:
            block = blocks[block_id]
            assert block.ref_count == 0
            block.reset()
        self._used.update(taken)
        self.blocks_allocated += len(taken)
        self.blocks_evicted += len(evicted)
        self.index_version += len(evicted)
        return taken, evicted

    def claim(self, block_id: int) -> Block:
        """Take a share of `block_id` for the content it already holds.

        The cache-hit counterpart of `allocate`, and deliberately not built on
        it: `allocate`'s reset would drop the hash and destroy the entry for
        every other request that could still hit it.
        """
        if self.cache_policy == "slru" and self.blocks[block_id].hash != -1:
            self._reused.add(block_id)
        return self._take_share(block_id)

    def _take_share(self, block_id: int) -> Block:
        """`claim` without SLRU's mark of a cache hit."""
        block = self.blocks[block_id]
        if block_id in self._used:
            block.ref_count += 1
        else:
            assert block.ref_count == 0
            block.ref_count = 1
            self._take_named(block_id)
            self._used.add(block_id)
        return block

    def free(self, block_id: int) -> None:
        if block_id in self._raw_unit_owner:
            raise AssertionError(
                f"block {block_id} is a reserved raw unit; use release_units"
            )
        block = self.blocks[block_id]
        block.ref_count -= 1
        if block.ref_count:
            return
        self._used.remove(block_id)
        self._free.add(block_id)
        if block.hash != -1:
            if self.dedupe and self._hash_to_block_id.get(block.hash) != block_id:
                self._discard_free(block_id)
                self.dups_dropped += 1
                return
            block_id = block.block_id  # the pool's own int; see `ReleaseOrder`
            stamp = self._stamp_release
            released = monotonic() if stamp else 0.0
            protect = block_id in self._reused
            order = self._protected if protect else self._cached
            # `order.put(block_id, released)`, inlined: this runs once per
            # block of every finished request. Two steps of `put` are left out
            # because they cannot matter here. The time is written only when
            # stamped: an unstamped release finds the 0.0 the slot was made
            # with, since stamping never turns off (`stamp_release`). And the
            # id is linked without asking whether it already is: it was in use
            # until now, and both orders hold only free ids.
            if stamp:
                order.times[block_id] = released
            prev, end = order.prev, order.end
            back = prev[end]
            prev[block_id] = back
            prev[end] = block_id
            nxt = order.next
            nxt[block_id] = end
            nxt[back] = block_id
            order.size += 1
            if protect:
                self._trim_protected()
            return
        self._push_vacant(block_id)

    def _push_vacant(self, block_id: int) -> None:
        """Put a unit that holds no content on the vacant heap."""
        heappush(self._vacant, block_id)
        # Stale entries are skipped, not removed, so the heap can outgrow the
        # pool under churn. Rebuilding costs one pass and buys at least
        # `num_blocks` pushes.
        if len(self._vacant) > 2 * self.num_blocks + 2:
            self._vacant = [b for b in self._free if self.blocks[b].hash == -1]
            heapify(self._vacant)

    def _discard_free(self, block_id: int) -> None:
        """Make a free block's unit vacant: its content is of no further use (a copy the index does not name)."""
        block = self.blocks[block_id]
        self._cached.discard(block_id)
        if self.cache_policy == "slru":
            self._protected.discard(block_id)
        self._reused.discard(block_id)
        block.hash = -1
        block.token_bytes = b""
        self._push_vacant(block_id)

    def free_many(self, block_ids: Iterable[int]) -> None:
        """`free` each of `block_ids`, in order, with the lookups hoisted.

        A finished request releases every block through here. The usual
        block — its last share, content indexed, not protected — is linked at
        the back of `_cached` inline, as `free` does; any other block goes
        through `free` itself.
        """
        blocks, reused, free = self.blocks, self._reused, self.free
        # Only SLRU fills `_reused` (see `claim_many`). A raw unit has no
        # hash (`reserve_units` takes it through `allocate`, and nothing
        # publishes a raw id), so `block.hash == -1` already sends it to
        # `free`, which refuses it.
        slru = self.cache_policy == "slru"
        dedupe = self.dedupe
        index = self._hash_to_block_id
        unuse, add_free = self._used.remove, self._free.add
        cached = self._cached
        prev, nxt, end, times = cached.prev, cached.next, cached.end, cached.times
        stamp = self._stamp_release
        linked = 0
        try:
            for block_id in block_ids:
                block = blocks[block_id]
                if (
                    block.ref_count != 1
                    or block.hash == -1
                    or (slru and block_id in reused)
                    or (dedupe and index.get(block.hash) != block_id)
                ):
                    free(block_id)
                    continue
                block.ref_count = 0
                unuse(block_id)
                add_free(block_id)
                block_id = block.block_id  # the pool's own int; see `free`
                if stamp:
                    times[block_id] = monotonic()
                back = prev[end]
                prev[block_id] = back
                prev[end] = block_id
                nxt[block_id] = end
                nxt[back] = block_id
                linked += 1
        finally:
            cached.size += linked

    def _trim_protected(self) -> None:
        # Bound protection so new prefixes can compete for cache space.
        protected = self._protected
        limit = int(self.num_usable_blocks * self.protected_ratio)
        if protected.size <= limit:
            return
        # Under SLRU a full protected queue demotes one block per release, so
        # `protected.popleft()` and `cached.put()` are inlined as in `free`.
        cached, reused = self._cached, self._reused
        p_prev, p_next, p_end = protected.prev, protected.next, protected.end
        c_prev, c_next, c_end = cached.prev, cached.next, cached.end
        p_times, c_times = protected.times, cached.times
        while protected.size > limit:
            block_id = p_next[p_end]
            after = p_next[block_id]
            p_next[p_end] = after
            p_prev[after] = p_end
            p_prev[block_id] = -1
            protected.size -= 1
            reused.discard(block_id)
            c_times[block_id] = p_times[block_id]
            if c_prev[block_id] < 0:
                back = c_prev[c_end]
                c_prev[block_id] = back
                c_prev[c_end] = block_id
                c_next[block_id] = c_end
                c_next[back] = block_id
                cached.size += 1

    def reserve_units(self, count: int, owner: Hashable) -> list[int] | None:
        """Reserve arbitrary PAGE-sized units for raw storage."""
        if count < 0:
            raise ValueError(f"unit count must be non-negative, got {count}")
        if owner is None:
            raise ValueError("a raw-unit reservation needs an owner")
        if not self.has_free(count):
            return None
        unit_ids: list[int] = []
        for piece_index in range(count):
            block_id = self.pop()
            self.allocate(block_id)
            self.raw_units_taken += 1
            self._raw_unit_owner[block_id] = (owner, piece_index)
            unit_ids.append(block_id)
        return unit_ids

    def release_units(self, unit_ids: Iterable[int], owner: Hashable) -> None:
        """Release a complete raw-unit reservation back to the PAGE pool."""
        ids = list(unit_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("a raw-unit release contains duplicate ids")
        # Validate ownership before releasing any unit.
        for piece_index, block_id in enumerate(ids):
            actual = self._raw_unit_owner.get(block_id)
            expected = (owner, piece_index)
            if actual != expected:
                raise AssertionError(
                    f"raw unit {block_id} belongs to {actual!r}, not {expected!r}"
                )
        for block_id in ids:
            del self._raw_unit_owner[block_id]
            self.free(block_id)

    def rekey_units(
        self,
        unit_ids: Iterable[int],
        old_owner: Hashable,
        new_owner: Hashable,
    ) -> None:
        """Atomically transfer a raw reservation between logical owners.

        The units remain allocated throughout the hand-off.  This is required
        when an external-transfer scratch image becomes a reusable checkpoint:
        releasing and re-reserving would briefly expose the units through the
        free list, allowing another allocation to overwrite bytes that the new
        checkpoint index already advertises.
        """
        ids = list(unit_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("a raw-unit ownership transfer contains duplicate ids")
        if old_owner is None or new_owner is None:
            raise ValueError("raw-unit ownership transfer needs both owners")
        for piece_index, block_id in enumerate(ids):
            actual = self._raw_unit_owner.get(block_id)
            expected = (old_owner, piece_index)
            if actual != expected:
                raise AssertionError(
                    f"raw unit {block_id} belongs to {actual!r}, not {expected!r}"
                )
        for piece_index, block_id in enumerate(ids):
            self._raw_unit_owner[block_id] = (new_owner, piece_index)

    # ------------------------------ resizing ------------------------------- #
    def extend(self, count: int) -> int:
        """Grow the pool by up to `count` blocks; returns how many it took.

        Capped at `max_blocks`, which is how many blocks the plane can address
        — beyond it there is nothing to hand out even if the caller has bytes.
        """
        taken = min(count, self.max_blocks - self.num_blocks)
        for block_id in range(self.num_blocks, self.num_blocks + taken):
            self._free.add(block_id)
            heappush(self._vacant, block_id)
        self.num_blocks += taken
        return taken

    def retire_top(self) -> BlockRetirement | None:
        """Take the highest block id out of the pool, or None if it cannot.

        The highest specifically, because the ids the pool gives up have to be
        the ones the boundary is about to cover — any free block will not do.
        A block that is merely cached costs nothing to retire; the index entry
        goes and the content with it. One that a sequence still holds has to
        move, and its new id is reported so its holders can follow.

        Only fails when the top block is in use and nothing is free to move it
        into, which is the same condition that would block admitting the
        request in the first place.
        """
        top = self.num_blocks - 1
        if top < self._first_block:
            return None
        # Raw units cannot move without updating their owning record.
        if top in self._raw_unit_owner:
            return None
        if top in self._free:
            self._take_named(top)
            if self._unindex(top):
                self.blocks_retired += 1
            destination = -1
        else:
            destination = self._take_free()
            if destination < 0:
                return None
            self._adopt(destination, top)
        self.num_blocks -= 1
        self._trim_protected()
        return BlockRetirement(top, destination)

    def _adopt(self, destination: int, source: int) -> None:
        """Give `source`'s identity to `destination`, leaving source empty.

        Ref count, hash and tokens all move: a relocation is invisible to the
        sequences holding the block except for the id itself, which the caller
        rewrites. The bytes are the caller's to move too — this is the
        bookkeeping half, and the two have to happen in the same pass.
        """
        # The destination may have come off the cached half of the free list,
        # in which case making room for the relocation destroyed its content.
        # `retire_top` is the only caller, so the boundary is what spent it.
        if self._unindex(destination):
            self.blocks_retired += 1
        src, dst = self.blocks[source], self.blocks[destination]
        if source in self._reused:
            self._reused.discard(source)
            self._reused.add(destination)
        dst.ref_count, dst.hash, dst.token_bytes = (
            src.ref_count,
            src.hash,
            src.token_bytes,
        )
        if src.hash != -1 and self._hash_to_block_id.get(src.hash) == source:
            self._hash_to_block_id[src.hash] = destination
            self.index_version += 1
            if self._on_remap is not None:
                self._on_remap(src.hash)
        self._used.discard(source)
        self._used.add(destination)
        src.ref_count, src.hash, src.token_bytes = 0, -1, b""


class PinningBlockPool(BlockPool):
    """`BlockPool` for saves of blocks no request holds (`ATOM_STORE_LAZY_SAVE`): the
    share such a save takes is no cache hit (`pin`), and goes back to where the
    block's release time puts it (`free_leased`). Allocations take the next blocks
    meanwhile."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stamp_release = True  # `free_leased` goes by the release times
        self._pinned_at = array.array("d", [0.0]) * self.max_blocks
        # Per half, `_cached` and `_protected`: where its last `_put_back` ended.
        self._resume = [self._cached.end, self._protected.end]

    def coldest(self) -> Iterator[int]:
        """Free blocks with content, in the order allocations evict them."""
        yield from self._cached
        yield from self._protected

    def free(self, block_id: int) -> None:
        super().free(block_id)
        if self.blocks[block_id].ref_count:
            # Where `free_leased` puts it, if a save's share is what is left.
            order = self._protected if block_id in self._reused else self._cached
            order.times[block_id] = monotonic()

    def pin(self, block_ids: Iterable[int]) -> None:
        """Take a share of blocks with content for a save to read them."""
        now = monotonic()
        for block_id in block_ids:
            self._take_share(block_id)
            self._pinned_at[block_id] = now

    def free_leased(self, block_ids: Iterable[int]) -> None:
        """A block whose last share this is goes where its release time belongs in
        its half (one SLRU demoted from the protected half: ahead of the newer ones
        it waited behind). Under SLRU it can land behind newer ones, when the block
        the last walk ended at was hit and demoted since: eviction order only. Not
        for a pool with `dedupe`."""
        back: tuple[list[int], list[int]] = ([], [])
        for block_id in block_ids:
            block = self.blocks[block_id]
            block.ref_count -= 1  # not through `free`: this is not a release
            if not block.ref_count:
                self._used.remove(block_id)
                self._free.add(block_id)
                # The pool's own int; see `BlockPool.free`.
                back[block_id in self._reused].append(block.block_id)
        for half in (0, 1):
            self._put_back(half, back[half])
        self._trim_protected()

    def _put_back(self, half: int, block_ids: list[int]) -> None:
        """Link absent ids where their times belong. Those released before they were
        pinned were near the front, the others are near the back; each part costs
        one walk, the first from where the last one ended if it can. A block of an
        older prompt that a newer one shares lies further back: a longer walk."""
        order = (self._cached, self._protected)[half]
        prev, nxt, times, end = order.prev, order.next, order.times, order.end
        before, used = self._resume[half], False
        for block_id in sorted(block_ids, key=times.__getitem__):
            at = times[block_id]
            if at >= self._pinned_at[block_id] and not used:
                before, used = prev[end], True
                while before != end and times[before] > at:
                    before = prev[before]
            elif before != end and (prev[before] < 0 or times[before] > at):
                before = end
            after = nxt[before]
            while after != end and times[after] <= at:
                after = nxt[after]
            before = prev[after]
            nxt[before] = prev[after] = block_id
            prev[block_id], nxt[block_id] = before, after
            before = block_id
            if not used:
                self._resume[half] = block_id
        order.size += len(block_ids)


class RetainingBlockPool(BlockPool):
    """`BlockPool` with queue-aware retention (`ATOM_SCHED_RETAIN_WAITING_PREFIX`).

    Built only when the scheduler turns retention on (`Scheduler.__init__`,
    `make_block_pool`), so a pool with it off runs `BlockPool`'s per-block
    paths as they are. Each path that takes a
    free block or frees one keeps the buckets below up to date around
    `BlockPool`'s own; `_take_free` and `free_many` repeat its inlined loops
    with the set-aside test added.

    `set_retention` (off while empty) maps content hash -> claim key of the
    waiting request expected to claim it, keys growing along the queue
    (`WaitingRetention.set_heads`). A free cached block under such a hash, if
    it is the copy the index points at, is set aside into `_retained[key]`
    when the cached half reaches it, and is spent only once `_cached` and
    `_protected` hold nothing else: highest key (the request served last)
    first; within a claim, set aside first, spent first. Nothing is pinned --
    a retained block is still free -- so fit checks and `num_free` do not
    change, only which content goes first. A bucket keeps each block's
    release time, as `_cached` does.

    A copy of a hash the index does not point at (`hash_blocks` publishes
    without dedup, a loaded prefix annotates its duplicate with `Block.update`)
    is dead: no hit can claim it, so it is never set aside. Freed, it takes the
    plain path; set aside when the index moves off it (`publish`), it goes to
    the front of `_cached`. So a bucket holds one block per hash.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._retain_rank: dict[int, float] = {}
        self._retained: dict[float, OrderedDict[int, float]] = {}
        self._retained_rank_of: dict[int, float] = {}
        # Each retained block's set-aside number (a bucket is in this order,
        # so where a block lands does not depend on the order claims changed
        # in), and the retained block under each hash, so a changed claim
        # moves its own blocks without a scan. A block's hash cannot change
        # while it is set aside: only a held block is published.
        self._aside_no: dict[int, int] = {}
        self._aside_next = 0
        self._aside_of_hash: dict[int, list[int]] = {}
        # Blocks `_put_front` linked, by the release time they kept: one still
        # carrying that time has not been freed since. At most one per block.
        self._moved_front: dict[int, float] = {}

    @property
    def num_reusable_free(self) -> int:
        return super().num_reusable_free + len(self._retained_rank_of)

    def next_reusable_release(self) -> float | None:
        """`BlockPool.next_reusable_release`, after setting aside the claimed
        blocks in front, as `_take_free` would set them aside; once only
        claimed blocks are left it is the retained block spent first.

        A block `_put_front` moved there (a lapsed claim, a dead copy) is
        spent before older content behind it, so it reports 0.0, the oldest
        time: only a demoted checkpoint (at -inf) is evicted before it."""
        if self._retain_rank:
            self._set_aside_front()
        cached = self._cached
        if cached:
            front = cached.first()
            if self._moved_front.get(front) == cached.times[front]:
                return 0.0
        released = super().next_reusable_release()
        if released is None and self._retained:
            # Buckets are never empty and hold only live blocks.
            return next(iter(self._retained[max(self._retained)].values()))
        return released

    def claim_many(self, block_ids) -> None:
        if not self._retained_rank_of:
            return super().claim_many(block_ids)
        block_ids = list(block_ids)
        super().claim_many(block_ids)
        for block_id in block_ids:  # a claimed block leaves its bucket
            self._drop_retained(block_id)

    def clear_index(self) -> None:
        super().clear_index()
        self._retained.clear()
        self._retained_rank_of.clear()
        self._aside_no.clear()
        self._aside_of_hash.clear()
        self._moved_front.clear()

    def _unindex(self, block_id: int) -> bool:
        if self._retained_rank_of:  # before the hash goes: `_unlist_aside` reads it
            self._drop_retained(block_id)
        return super()._unindex(block_id)

    def _take_named(self, block_id: int) -> None:
        super()._take_named(block_id)
        if self._retained_rank_of:
            self._drop_retained(block_id)

    def _discard_free(self, block_id: int) -> None:
        # `dedupe` frees a dead copy at once, a set-aside one among them: it
        # leaves its bucket before its hash goes (`_unlist_aside` reads it)
        if self._retained_rank_of:
            self._drop_retained(block_id)
        super()._discard_free(block_id)

    def publish(self, block_id: int, h: int, token_ids: array.array | bytes) -> None:
        """`BlockPool.publish`; a set-aside copy of `h` the index moves off is
        dead, and goes to the front of `_cached` (spent first)."""
        super().publish(block_id, h, token_ids)
        aside = self._aside_of_hash.get(h)
        if aside:  # the published block is held, so this is the old copy
            (dead,) = aside
            self._put_front(dead, self._drop_retained(dead))

    def _take_free(self) -> int:
        """`BlockPool._take_free`, repeated with the set-aside added: a claimed
        block the cached halves reach goes to its bucket, and the buckets are
        spent last (`_take_retained`)."""
        while self._vacant:
            block_id = heappop(self._vacant)
            if block_id in self._free and self.blocks[block_id].hash == -1:
                self._free.discard(block_id)
                return block_id
        cached = self._cached
        nxt, prev, end = cached.next, cached.prev, cached.end
        block_id = nxt[end]
        while block_id != end:
            after = nxt[block_id]
            nxt[end] = after
            prev[after] = end
            prev[block_id] = -1
            cached.size -= 1
            if self._retain_rank and self._set_aside(block_id, cached.times[block_id]):
                block_id = after
                continue
            self._free.discard(block_id)
            return block_id
        while self._protected:
            block_id, released = self._protected.popleft()
            if self._retain_rank and self._set_aside(block_id, released):
                continue
            self._free.discard(block_id)
            return block_id
        return self._take_retained()

    def take_fresh(self, count: int) -> tuple[list[int], list[int]] | None:
        """No runs: a claimed block is set aside as eviction reaches it."""
        return None

    def free(self, block_id: int) -> None:
        """`BlockPool.free`, except that the last share of a block a waiting
        request claims, the copy indexed under its hash, goes straight into
        its bucket."""
        block = self.blocks[block_id]
        retain = self._retain_rank
        if (
            retain
            and block.ref_count == 1
            and block.hash != -1
            and block.hash in retain
            and self._hash_to_block_id.get(block.hash) == block_id
            and block_id not in self._raw_unit_owner
        ):
            block.ref_count = 0
            self._used.remove(block_id)
            self._free.add(block_id)
            released = monotonic() if self._stamp_release else 0.0
            self._put_retained(block.block_id, retain[block.hash], released)
            return
        super().free(block_id)

    def free_many(self, block_ids: Iterable[int]) -> None:
        """`BlockPool.free_many`, repeated with one more test: a block a
        waiting request claims, the copy indexed, goes through `free`, into
        its bucket."""
        blocks, reused, free = self.blocks, self._reused, self.free
        indexed = self._hash_to_block_id.get
        slru = self.cache_policy == "slru"
        dedupe = self.dedupe
        unuse, add_free = self._used.remove, self._free.add
        cached = self._cached
        prev, nxt, end, times = cached.prev, cached.next, cached.end, cached.times
        stamp = self._stamp_release
        retain = self._retain_rank
        linked = 0
        try:
            for block_id in block_ids:
                block = blocks[block_id]
                if (
                    block.ref_count != 1
                    or block.hash == -1
                    or (slru and block_id in reused)
                    or (dedupe and indexed(block.hash) != block_id)
                    or (
                        retain
                        and block.hash in retain
                        and indexed(block.hash) == block_id
                    )
                ):
                    free(block_id)
                    continue
                block.ref_count = 0
                unuse(block_id)
                add_free(block_id)
                block_id = block.block_id  # the pool's own int; see `free`
                if stamp:
                    times[block_id] = monotonic()
                back = prev[end]
                prev[block_id] = back
                prev[end] = block_id
                nxt[block_id] = end
                nxt[back] = block_id
                linked += 1
        finally:
            cached.size += linked

    # ------------------------- queue-aware retention ----------------------- #
    @property
    def retention(self) -> dict[int, float]:
        """Content hash -> claim key; empty when no request claims any."""
        return self._retain_rank

    def set_retention(self, rank_of_hash: dict[int, float] | None) -> None:
        """Replace the waiting queue's claims on cached content: content hash
        -> claim key, smaller for a request served sooner. The map is kept,
        not copied, and `update_retention` changes it in place.

        Blocks already set aside follow their hash's new claim; one whose hash
        no claim names any more goes back to the *front* of the cached half,
        the next content spent (and so the oldest `next_reusable_release`
        reports), not to where its release time would put it (that needs a
        sorted insert per block). That fits a claimant that left
        the queue without taking it, but it is also what happens to a request
        still waiting and pushed out of the window (past place 64: a
        preemption re-queued at the head, a non-FIFO prefill order): its
        prefix is spent first, sooner than main's LRU would spend it. A free
        block newly named stays where it is and is set aside when eviction
        reaches it, so a call costs the set-aside blocks, not the pool.
        """
        self._retain_rank = rank_of_hash or {}
        self._rebucket(list(self._retained_rank_of))

    def update_retention(self, changed: dict[int, float | None]) -> None:
        """Change some claims: content hash -> new claim key, or None for a
        hash no claim names any more. Ends where `set_retention` with the
        whole new map would, at the cost of the blocks set aside under
        `changed` rather than of every set-aside block."""
        rank, aside = self._retain_rank, self._aside_of_hash
        moved: list[int] = []
        for h, key in changed.items():
            if key is None:
                rank.pop(h, None)
            else:
                rank[h] = key
            ids = aside.get(h)
            if ids:
                moved += ids
        self._rebucket(moved)

    def _rebucket(self, block_ids: list[int]) -> None:
        """Move set-aside `block_ids` (distinct) to their hash's current claim.

        A bucket stays in set-aside order: blocks a call moves are merged in
        by number. Blocks no claim names go back to the front of the cached
        half (spent next, whether their claimant left or was only pushed out
        of the window; see `set_retention`), the one set aside first in
        front. Either way the outcome does not depend on the order the blocks
        come in.
        """
        rank, blocks = self._retain_rank, self.blocks
        key_of, no_of, retained = self._retained_rank_of, self._aside_no, self._retained
        moved: dict[float, list[tuple[int, int, float]]] = {}
        back: list[tuple[int, int, float]] = []
        for block_id in block_ids:
            old = key_of[block_id]
            new = rank.get(blocks[block_id].hash)
            if new == old:
                continue
            bucket = retained[old]
            entry = (no_of[block_id], block_id, bucket.pop(block_id))
            if not bucket:
                del retained[old]
            if new is None:
                back.append(entry)
            else:
                key_of[block_id] = new
                moved.setdefault(new, []).append(entry)
        for key, entries in moved.items():
            entries.sort()
            bucket = retained.get(key)
            if bucket is None:
                bucket = retained[key] = OrderedDict()
            elif no_of[next(reversed(bucket))] > entries[0][0]:
                # Not all behind the bucket: merge (sorted runs, linear).
                entries = sorted(
                    [(no_of[b], b, r) for b, r in bucket.items()] + entries
                )
                bucket.clear()
            for _, block_id, released in entries:
                bucket[block_id] = released
        back.sort(reverse=True)
        for _, block_id, released in back:
            del key_of[block_id]
            self._unlist_aside(block_id)
            self._put_front(block_id, released)

    def next_reusable_rank(self) -> float | None:
        """Claim key of the block `next_reusable_release` describes: None
        when that block is unclaimed or there is none."""
        if not self._retain_rank:
            return None
        self._set_aside_front()
        if self._cached or self._protected or not self._retained:
            return None
        return max(self._retained)

    def _set_aside_front(self) -> None:
        """Set aside the claimed blocks at the front of both cached halves, up
        to the first unclaimed block."""
        for container in (self._cached, self._protected):
            while container:
                block_id = container.first()
                if not self._set_aside(block_id, container.released(block_id)):
                    break
                container.discard(block_id)

    def _set_aside(self, block_id: int, released: float) -> bool:
        """Move a free cached block the queue claims, the copy indexed, into
        its claim's bucket."""
        h = self.blocks[block_id].hash
        key = self._retain_rank.get(h)
        if key is None or self._hash_to_block_id.get(h) != block_id:
            return False
        self._put_retained(block_id, key, released)
        return True

    def _put_retained(self, block_id: int, key: float, released: float) -> None:
        """Set `block_id` aside under `key`, behind every block set aside
        before it."""
        bucket = self._retained.get(key)
        if bucket is None:
            bucket = self._retained[key] = OrderedDict()
        bucket[block_id] = released
        self._retained_rank_of[block_id] = key
        self._aside_no[block_id] = self._aside_next
        self._aside_next += 1
        self._aside_of_hash.setdefault(self.blocks[block_id].hash, []).append(block_id)

    def _drop_retained(self, block_id: int) -> float:
        """Take `block_id` out of its bucket; its release time (0.0 if none)."""
        key = self._retained_rank_of.pop(block_id, None)
        if key is None:
            return 0.0
        bucket = self._retained[key]
        released = bucket.pop(block_id)
        if not bucket:
            del self._retained[key]
        self._unlist_aside(block_id)
        return released

    def _unlist_aside(self, block_id: int) -> None:
        del self._aside_no[block_id]
        h = self.blocks[block_id].hash
        ids = self._aside_of_hash[h]
        ids.remove(block_id)  # exactly one: the copy indexed
        if not ids:
            del self._aside_of_hash[h]

    def _take_retained(self) -> int:
        """The last resort: the block of the request served last, set aside
        first within that claim."""
        if not self._retained:
            return -1
        block_id = next(iter(self._retained[max(self._retained)]))
        self._drop_retained(block_id)
        self._free.discard(block_id)
        return block_id

    def _put_front(self, block_id: int, released: float) -> None:
        """Link `block_id` at the front of `_cached`, moving it there if
        present: the next block spent. A block no claim names any more goes
        here (`set_retention`), and so does a dead copy (`publish`): the
        coldest content there is, which `next_reusable_release` reports as
        such. It keeps its own release time, for a claim that names it again."""
        cached = self._cached
        cached.discard(block_id)
        cached.times[block_id] = released
        self._moved_front[block_id] = released
        nxt, prev, end = cached.next, cached.prev, cached.end
        front = nxt[end]
        nxt[end] = block_id
        nxt[block_id] = front
        prev[block_id] = end
        prev[front] = block_id
        cached.size += 1
