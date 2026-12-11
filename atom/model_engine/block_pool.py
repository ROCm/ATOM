# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import array
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import islice
from time import monotonic

from atom.model_engine.kv_block import Block
from atom.model_engine.kv_block_pool import KVBlockPool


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
    eviction event, and `on_evict` fires there.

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
    spending the cached block first. Only that store reads the time, so it is
    taken only once a store is attached (`stamp_release`); otherwise it is 0.

    `_cached` is an insertion-ordered mapping rather than a queue because
    `claim` takes a *named* block off the free list on every prefix hit: left
    in place, its entry would put the block back at its old position when it is
    freed again, which is the LRU order inverted for exactly the blocks being
    reused most. Removing it costs O(1) here and O(n) from a deque, on a path
    that runs once per hit block.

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
        self.stamp_release = False
        self._protected: OrderedDict[int, float] = OrderedDict()
        self._reused: set[int] = set()
        # `max_blocks` is how far `extend` may go, and so how many Block
        # objects exist. It is the pool's share of a fixed plane rather than
        # its current size; a pool with a pinned boundary passes neither and
        # gets a maximum equal to its size.
        self.max_blocks: int = num_blocks if max_blocks is None else max_blocks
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
        # Both containers may hold ids that were re-claimed straight off the
        # free list (`claim`) or retired, so membership in the set — not
        # presence in a container — is what makes an id free. `pop` skips the
        # stale entries.
        self._vacant: list[int] = list(range(self._first_block, num_blocks))
        self._cached: OrderedDict[int, float] = OrderedDict()
        self._free: set[int] = set(self._vacant)
        self._used: set[int] = set()
        # Raw PAGE units reserved by multi-unit objects such as state checkpoints.
        self._raw_unit_owner: dict[int, tuple[Hashable, int]] = {}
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
        the vacant ones destroys. Stale entries are skipped, as `_take_free`
        skips them.
        """
        cached = self._cached
        if cached:  # the usual answer: the front entry is live
            block_id = next(iter(cached))
            if block_id in self._free and self.blocks[block_id].hash != -1:
                return cached[block_id]
        for container in (cached, self._protected):
            for block_id, released in container.items():
                if block_id in self._free and self.blocks[block_id].hash != -1:
                    return released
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
        """`claim` each of `block_ids`, in order, with the lookups hoisted."""
        blocks, used, take = self.blocks, self._used, self._take_named
        slru = self.cache_policy == "slru"
        for block_id in block_ids:
            block = blocks[block_id]
            if slru and block.hash != -1:
                self._reused.add(block_id)
            if block_id in used:
                block.ref_count += 1
            else:
                assert block.ref_count == 0
                block.ref_count = 1
                take(block_id)
                used.add(block_id)

    def publish(self, block_id: int, h: int, token_ids: array.array) -> None:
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
                block.token_ids = array.array("i")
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
        self._protected.pop(block_id, None)
        self._reused.discard(block_id)
        dropped = False
        if block.hash != -1 and self._hash_to_block_id.get(block.hash) == block_id:
            del self._hash_to_block_id[block.hash]
            self.index_version += 1
            dropped = True
            if self._on_evict is not None:
                self._on_evict(block.hash)
        block.hash = -1
        block.token_ids = array.array("i")
        return dropped

    # ---------------------------- allocation ------------------------------- #
    def _take_free(self) -> int:
        """Next free block id, or -1. Vacant before cached; see the class doc.

        An entry is stale when the block has since been taken, or when it has
        gained or lost a hash and so belongs in the other container — an id can
        sit in both at once, and testing only that it is free would hand a
        cached block out of the vacant half. Both conditions are the ones that
        decide which half it belongs to anyway, so the test is the definition
        rather than a guard bolted on top.
        """
        while self._vacant:
            block_id = heappop(self._vacant)
            if block_id in self._free and self.blocks[block_id].hash == -1:
                self._free.discard(block_id)
                return block_id
        while self._cached:
            block_id, _ = self._cached.popitem(last=False)
            if block_id in self._free and self.blocks[block_id].hash != -1:
                self._free.discard(block_id)
                return block_id
        while self._protected:
            block_id, _ = self._protected.popitem(last=False)
            if block_id in self._free and self.blocks[block_id].hash != -1:
                self._free.discard(block_id)
                return block_id
        return -1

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
        self._cached.pop(block_id, None)
        self._protected.pop(block_id, None)

    def allocate(self, block_id: int) -> Block:
        """Take `block_id` for fresh content, evicting whatever it held."""
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if self._unindex(block_id):
            self.blocks_evicted += 1
        block.reset()
        self._take_named(block_id)
        self._used.add(block_id)
        return block

    def claim(self, block_id: int) -> Block:
        """Take a share of `block_id` for the content it already holds.

        The cache-hit counterpart of `allocate`, and deliberately not built on
        it: `allocate`'s reset would drop the hash and destroy the entry for
        every other request that could still hit it.
        """
        block = self.blocks[block_id]
        if self.cache_policy == "slru" and block.hash != -1:
            self._reused.add(block_id)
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
            released = monotonic() if self.stamp_release else 0.0
            if block_id in self._reused:
                self._protected[block_id] = released
                self._trim_protected()
            else:
                self._cached[block_id] = released
            return
        heappush(self._vacant, block_id)
        # Stale entries are skipped, not removed, so the heap can outgrow the
        # pool under churn. Rebuilding costs one pass and buys at least
        # `num_blocks` pushes.
        if len(self._vacant) > 2 * self.num_blocks + 2:
            self._vacant = [b for b in self._free if self.blocks[b].hash == -1]
            heapify(self._vacant)

    def _trim_protected(self) -> None:
        # Bound protection so new prefixes can compete for cache space.
        limit = int(self.num_usable_blocks * self.protected_ratio)
        while len(self._protected) > limit:
            block_id, released = self._protected.popitem(last=False)
            self._reused.discard(block_id)
            self._cached[block_id] = released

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
            destination = self._take_relocation_target(top)
            if destination < 0:
                return None
            self._adopt(destination, top)
        self.num_blocks -= 1
        self._trim_protected()
        return BlockRetirement(top, destination)

    def _take_relocation_target(self, block_id: int) -> int:
        """A free block to move in-use `block_id` into (`retire_top`), or -1.
        Any block here; `ResidueClassBlockPool` keeps the block's class."""
        return self._take_free()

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
        dst.ref_count, dst.hash, dst.token_ids = src.ref_count, src.hash, src.token_ids
        if src.hash != -1 and self._hash_to_block_id.get(src.hash) == source:
            self._hash_to_block_id[src.hash] = destination
            self.index_version += 1
            if self._on_remap is not None:
                self._on_remap(src.hash)
        self._used.discard(source)
        self._used.add(destination)
        src.ref_count, src.hash, src.token_ids = 0, -1, array.array("i")


class _ResidueCountingSet(set):
    """The free-id set of a pool split into residue classes, counting each.

    ``counts[r]`` is how many ids ``i`` with ``i % modulus == r`` are in the
    set, kept exact by `add` / `discard` / `remove`, the only mutations the
    pool makes.
    """

    def __init__(self, ids: Iterable[int], modulus: int):
        super().__init__(ids)
        self.modulus = modulus
        self.counts = [0] * modulus
        for block_id in self:
            self.counts[block_id % modulus] += 1

    def add(self, block_id: int) -> None:
        if block_id not in self:
            super().add(block_id)
            self.counts[block_id % self.modulus] += 1

    def discard(self, block_id: int) -> None:
        if block_id in self:
            super().discard(block_id)
            self.counts[block_id % self.modulus] -= 1

    def remove(self, block_id: int) -> None:
        if block_id not in self:
            raise KeyError(block_id)
        self.discard(block_id)


class ResidueClassBlockPool(BlockPool):
    """A `BlockPool` whose blocks are placed by residue class.

    The block for table position `b` must have ``id % residue_classes ==
    b % residue_classes`` (a split index cache,
    `Config.kv_block_residue_classes`), so `pop(residue)` takes a block of one
    class. Every free container of `BlockPool` is kept per class, a block's
    class being ``id % residue_classes``: taking a block of one class reads only
    that class's containers, whatever the others hold. Within a class the order
    is `BlockPool`'s: vacant before cached before protected, lowest vacant id
    and least-recently-freed cached first.

    `make_block_pool` builds it only for more than one class, so the default
    pool keeps `BlockPool`'s per-block path. Its single containers (`_vacant`,
    `_cached`, `_protected`) are None here.
    """

    def __init__(self, num_blocks: int, *, residue_classes: int, **kwargs):
        if residue_classes < 2:
            raise ValueError(
                f"a residue-class pool needs at least 2 classes, got {residue_classes}"
            )
        self.residue_classes = residue_classes
        super().__init__(num_blocks, **kwargs)
        modulus = residue_classes
        # The base's ascending vacant ids, split per class (each still a heap),
        # and the free set built from those same int objects.
        self._vacant_by_class: list[list[int]] = [[] for _ in range(modulus)]
        for block_id in self._vacant:
            self._vacant_by_class[block_id % modulus].append(block_id)
        self._free = _ResidueCountingSet(self._vacant, modulus)
        self._cached_by_class: list[OrderedDict[int, float]] = [
            OrderedDict() for _ in range(modulus)
        ]
        self._protected_by_class: list[OrderedDict[int, float]] = [
            OrderedDict() for _ in range(modulus)
        ]
        self._vacant = self._cached = self._protected = None

    def num_free_in_class(self, residue: int) -> int:
        """Free ids ``i`` with ``i % residue_classes == residue``."""
        return self._free.counts[residue]

    @property
    def num_reusable_free(self) -> int:
        return sum(map(len, self._cached_by_class)) + sum(
            map(len, self._protected_by_class)
        )

    def _first_live_release(self, container: OrderedDict[int, float]) -> float | None:
        for block_id, released in container.items():
            if block_id in self._free and self.blocks[block_id].hash != -1:
                return released
        return None

    def next_reusable_release(self) -> float | None:
        """`BlockPool.next_reusable_release` over every class: the oldest of
        each class's next cached block, else of its next protected one. Which
        class the next allocation takes from is the caller's."""
        for containers in (self._cached_by_class, self._protected_by_class):
            times = [
                t for t in map(self._first_live_release, containers) if t is not None
            ]
            if times:
                return min(times)
        return None

    def clear_index(self) -> None:
        self._hash_to_block_id.clear()
        self.index_version += 1
        for block in self.blocks:
            if block.ref_count == 0:
                block.hash = -1
                block.token_ids = array.array("i")
        # Every free block is vacant now (see `BlockPool.clear_index`).
        for container in self._cached_by_class + self._protected_by_class:
            container.clear()
        self._reused.clear()
        modulus = self.residue_classes
        for vacant in self._vacant_by_class:
            vacant.clear()
        for block_id in sorted(self._free):  # ascending: each is a heap
            self._vacant_by_class[block_id % modulus].append(block_id)

    def _unindex(self, block_id: int) -> bool:
        """`BlockPool._unindex`, off this block's class's protected queue."""
        block = self.blocks[block_id]
        self._protected_by_class[block_id % self.residue_classes].pop(block_id, None)
        self._reused.discard(block_id)
        dropped = False
        if block.hash != -1 and self._hash_to_block_id.get(block.hash) == block_id:
            del self._hash_to_block_id[block.hash]
            self.index_version += 1
            dropped = True
            if self._on_evict is not None:
                self._on_evict(block.hash)
        block.hash = -1
        block.token_ids = array.array("i")
        return dropped

    def _take_free(self) -> int:
        """A free block of the class with the most free: a block taken without
        a position (a raw unit) keeps every class's share of the pool."""
        return self._take_free_in_class(
            max(range(self.residue_classes), key=self.num_free_in_class)
        )

    def _take_free_in_class(self, residue: int) -> int:
        """Next free id with ``id % residue_classes == residue``, or -1.

        `BlockPool._take_free` over that class's containers alone, with the
        same staleness test; an empty class answers at once.
        """
        free, blocks = self._free, self.blocks
        if not free.counts[residue]:
            return -1
        vacant = self._vacant_by_class[residue]
        while vacant:
            block_id = heappop(vacant)
            if block_id in free and blocks[block_id].hash == -1:
                free.discard(block_id)
                return block_id
        for container in (
            self._cached_by_class[residue],
            self._protected_by_class[residue],
        ):
            while container:
                block_id, _ = container.popitem(last=False)
                if block_id in free and blocks[block_id].hash != -1:
                    free.discard(block_id)
                    return block_id
        return -1

    def pop(self, residue: int | None = None) -> int:
        """Take a free block; given ``residue``, one whose id is ``residue`` mod
        ``residue_classes`` (a split index cache keeps a block on rank
        ``id % P``, and the block for position ``b`` must live on rank
        ``b % P``). Without it, any class: a raw unit has no position."""
        if residue is None:
            block_id = self._take_free()
        else:
            block_id = self._take_free_in_class(residue % self.residue_classes)
        if block_id < 0:
            raise AssertionError("No free blocks available")
        return block_id

    def _take_named(self, block_id: int) -> None:
        self._free.discard(block_id)
        residue = block_id % self.residue_classes
        self._cached_by_class[residue].pop(block_id, None)
        self._protected_by_class[residue].pop(block_id, None)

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
        modulus = self.residue_classes
        residue = block_id % modulus
        if block.hash != -1:
            released = monotonic() if self.stamp_release else 0.0
            if block_id in self._reused:
                self._protected_by_class[residue][block_id] = released
                self._trim_protected()
            else:
                self._cached_by_class[residue][block_id] = released
            return
        vacant = self._vacant_by_class[residue]
        heappush(vacant, block_id)
        # Stale entries are skipped, not removed, so a heap can outgrow its
        # class under churn. Rebuilding costs one pass over the free set and
        # buys at least the class's share of `num_blocks` pushes.
        if len(vacant) > 2 * (self.num_blocks // modulus) + 2:
            blocks = self.blocks
            vacant[:] = [
                b for b in self._free if b % modulus == residue and blocks[b].hash == -1
            ]
            heapify(vacant)

    def _trim_protected(self) -> None:
        # `BlockPool._trim_protected`'s bound is the pool's; past it, the class
        # protecting the most demotes its least recently released block.
        limit = int(self.num_usable_blocks * self.protected_ratio)
        protected = self._protected_by_class
        total = sum(map(len, protected))
        while total > limit:
            residue = max(range(self.residue_classes), key=lambda r: len(protected[r]))
            block_id, released = protected[residue].popitem(last=False)
            self._reused.discard(block_id)
            self._cached_by_class[residue][block_id] = released
            total -= 1

    def extend(self, count: int) -> int:
        taken = min(count, self.max_blocks - self.num_blocks)
        for block_id in range(self.num_blocks, self.num_blocks + taken):
            self._free.add(block_id)
            heappush(self._vacant_by_class[block_id % self.residue_classes], block_id)
        self.num_blocks += taken
        return taken

    def _take_relocation_target(self, block_id: int) -> int:
        # A table holds the block at a position of its own class.
        return self._take_free_in_class(block_id % self.residue_classes)
