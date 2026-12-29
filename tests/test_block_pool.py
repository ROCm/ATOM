# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Free-list order and resizing for the paged block pool.

Two properties are worth a test here and neither is visible from
`BlockManager`: which free block gets handed out — the pool has to spend a
block that holds nothing before one that still holds reusable content — and
what it costs to take the highest block id away, which is what a moving
compress/state boundary does.
"""

import array
import random
from collections import OrderedDict

import pytest

from atom.model_engine import block_pool
from atom.model_engine.block_pool import BlockPool, PinningBlockPool, ReleaseOrder


def toks(*ids: int) -> array.array:
    """What the block manager publishes: a slice of `Sequence.token_ids`.

    A list here is what `Block.update` refuses, so the tests have to hold the
    production type or they stop covering the comparison the pool relies on.
    """
    return array.array("i", ids)


def published(pool: BlockPool, block_id: int, h: int) -> int:
    """Allocate, publish under `h`, and release — a cached, free block."""
    pool.allocate(block_id)
    pool.publish(block_id, h, toks(h))
    pool.free(block_id)
    return block_id


class TestHandOutOrder:
    @pytest.mark.parametrize("policy", ["SLRU", " slru ", " SlRu ", " LRU "])
    def test_policy_names_are_normalized(self, policy):
        pool = BlockPool(num_blocks=4, cache_policy=policy)
        assert pool.cache_policy == policy.strip().lower()

    @pytest.mark.parametrize("policy,retained", [("lru", False), ("slru", True)])
    def test_reused_prefix_survives_a_stream_of_one_off_suffixes(
        self, policy, retained
    ):
        pool = BlockPool(num_blocks=8, cache_policy=policy)
        for h in range(100, 108):
            published(pool, pool.pop(), h)
        # Claims correspond to a later request actually reusing the full prefix.
        prefix = [pool.lookup(h) for h in range(100, 104)]
        for block_id in prefix:
            pool.claim(block_id)
        for block_id in reversed(prefix):
            pool.free(block_id)
        for h in range(200, 216):
            published(pool, pool.pop(), h)
        assert all(pool.lookup(h) >= 0 for h in range(100, 104)) is retained
        assert pool.num_free == 8

    def test_slru_demotion_allows_the_hot_set_to_change(self):
        pool = BlockPool(num_blocks=4, cache_policy="slru")
        for h in range(4):
            published(pool, pool.pop(), h)
        for h in range(4):
            block_id = pool.lookup(h)
            pool.claim(block_id)
            pool.free(block_id)
        published(pool, pool.pop(), 10)
        published(pool, pool.pop(), 11)
        assert pool.lookup(0) == pool.lookup(1) == -1
        assert pool.lookup(2) >= 0 and pool.lookup(3) >= 0

    def test_slru_never_evicts_referenced_blocks_and_clears_protection(self):
        pool = BlockPool(num_blocks=4, cache_policy="slru")
        for h in range(4):
            published(pool, pool.pop(), h)
        held = pool.lookup(0)
        pool.claim(held)
        for h in range(10, 20):
            published(pool, pool.pop(), h)
        assert pool.lookup(0) == held
        assert pool.block(held).ref_count == 1
        pool.free(held)
        pool.clear_index()
        for h in range(30, 34):
            published(pool, pool.pop(), h)
        assert pool.num_indexed == pool.num_free == 4

    def test_slru_relocation_and_shrink_preserve_live_content(self):
        pool = BlockPool(num_blocks=4, cache_policy="slru")
        for h in range(4):
            published(pool, pool.pop(), h)
        pool.claim(3)
        retirement = pool.retire_top()
        assert retirement is not None
        assert pool.lookup(3) == retirement.moved_to
        assert pool.block(retirement.moved_to).ref_count == 1
        pool.free(retirement.moved_to)
        assert pool.num_blocks == pool.num_free == 3
        for h in range(10, 15):
            published(pool, pool.pop(), h)
        assert pool.lookup(3) == retirement.moved_to

    @pytest.mark.parametrize("policy", ["lru", "slru"])
    def test_claim_free_allocate_churn_keeps_ownership_consistent(self, policy):
        import random

        rng = random.Random(42)
        pool = BlockPool(num_blocks=16, cache_policy=policy)
        holders = {}
        for h in range(500):
            action = rng.randrange(3)
            if action == 0 and holders:
                block_id = rng.choice(list(holders))
                pool.free(block_id)
                holders[block_id] -= 1
                if not holders[block_id]:
                    del holders[block_id]
            elif action == 1 and pool.num_indexed:
                candidates = [i for i in range(h) if pool.lookup(i) >= 0]
                if candidates:
                    block_id = pool.lookup(rng.choice(candidates))
                    pool.claim(block_id)
                    holders[block_id] = holders.get(block_id, 0) + 1
            elif pool.num_free:
                block_id = pool.pop()
                assert block_id not in holders
                pool.allocate(block_id)
                pool.publish(block_id, h, toks(h))
                holders[block_id] = 1
            assert pool.num_used == len(holders)
            assert pool.num_free + pool.num_used == 16
            for block_id, count in holders.items():
                assert pool.block(block_id).ref_count == count

    @pytest.mark.parametrize(
        "policy,ratio", [("unknown", 0.5), ("slru", 0), ("slru", 1)]
    )
    def test_invalid_policy_configuration_is_rejected(self, policy, ratio):
        with pytest.raises(ValueError):
            BlockPool(4, cache_policy=policy, protected_ratio=ratio)

    def test_a_block_holding_nothing_goes_before_a_cached_one(self):
        pool = BlockPool(num_blocks=4)
        # 0 and 1 become cached, in that order; 2 and 3 were never used.
        published(pool, pool.pop(), h=100)
        published(pool, pool.pop(), h=200)
        # Release order alone would hand out the cached blocks first.
        assert [pool.pop(), pool.pop()] == [2, 3]
        assert pool.lookup(100) == 0 and pool.lookup(200) == 1

    def test_cached_blocks_go_least_recently_freed_first(self):
        pool = BlockPool(num_blocks=3)
        for h in (100, 200, 300):
            published(pool, pool.pop(), h=h)
        assert [pool.pop(), pool.pop(), pool.pop()] == [0, 1, 2]

    def test_reuse_refreshes_nothing_but_release_does(self):
        # Claiming a cached block and releasing it puts it back at the end of
        # the queue, so reuse is what keeps content alive.
        pool = BlockPool(num_blocks=3)
        for h in (100, 200, 300):
            published(pool, pool.pop(), h=h)
        pool.claim(pool.lookup(100))
        pool.free(0)
        assert [pool.pop(), pool.pop(), pool.pop()] == [1, 2, 0]

    def test_vacant_blocks_go_lowest_id_first(self):
        # Order within the vacant half is free to choose, and low-first is
        # what drains the top of the pool for a shrinking boundary.
        pool = BlockPool(num_blocks=4)
        for block_id in (3, 1, 2, 0):
            pool.allocate(block_id)
        for block_id in (3, 1, 2, 0):
            pool.free(block_id)
        assert [pool.pop() for _ in range(4)] == [0, 1, 2, 3]


class TestRetiringTheTopBlock:
    def test_a_vacant_top_costs_nothing(self):
        pool = BlockPool(num_blocks=3)
        retirement = pool.retire_top()
        assert (retirement.retired, retirement.moved_to) == (2, -1)
        assert pool.num_blocks == 2
        assert pool.num_free == 2
        assert 2 not in {pool.pop(), pool.pop()}

    def test_a_cached_top_loses_its_content_and_says_so(self):
        evicted = []
        pool = BlockPool(num_blocks=3, on_evict=evicted.append)
        published(pool, 2, h=100)
        retirement = pool.retire_top()
        assert (retirement.retired, retirement.moved_to) == (2, -1)
        assert evicted == [100]
        assert pool.lookup(100) == -1

    def test_a_held_top_moves_and_keeps_its_identity(self):
        pool = BlockPool(num_blocks=3)
        pool.allocate(2)
        pool.publish(2, 100, toks(7, 8))
        pool.claim(2)  # a second holder, so the ref count has to travel too

        retirement = pool.retire_top()
        assert retirement.retired == 2
        assert 0 <= retirement.moved_to < 2

        moved = pool.block(retirement.moved_to)
        assert (moved.hash, moved.token_ids, moved.ref_count) == (100, toks(7, 8), 2)
        assert pool.lookup(100) == retirement.moved_to
        assert pool.is_used(retirement.moved_to)
        assert not pool.is_used(2)
        assert pool.num_blocks == 2

    def test_moving_evicts_whatever_the_destination_held(self):
        evicted = []
        pool = BlockPool(num_blocks=3, on_evict=evicted.append)
        published(pool, 0, h=100)
        published(pool, 1, h=200)
        pool.allocate(2)
        pool.publish(2, 300, toks(3))

        retirement = pool.retire_top()
        # The destination is a cached block, so its content is the price.
        assert retirement.moved_to in (0, 1)
        assert evicted == [100 if retirement.moved_to == 0 else 200]
        assert pool.lookup(300) == retirement.moved_to

    def test_a_held_top_with_nothing_free_refuses(self):
        pool = BlockPool(num_blocks=2)
        pool.allocate(0)
        pool.allocate(1)
        assert pool.retire_top() is None
        assert pool.num_blocks == 2

    def test_an_empty_pool_has_nothing_to_retire(self):
        assert BlockPool(num_blocks=0).retire_top() is None


class TestGrowing:
    def test_extend_stops_at_the_maximum(self):
        pool = BlockPool(num_blocks=2, max_blocks=4)
        assert pool.extend(1) == 1
        assert pool.num_blocks == 3
        assert pool.extend(5) == 1
        assert pool.num_blocks == 4
        assert pool.extend(1) == 0

    def test_a_pinned_pool_cannot_grow(self):
        assert BlockPool(num_blocks=2).extend(1) == 0

    def test_a_regrown_block_is_empty_again(self):
        # Every block cached, so the one that comes back is the only vacant
        # one and hand-out order says which half it is in.
        pool = BlockPool(num_blocks=3, max_blocks=3)
        for block_id, h in ((0, 200), (1, 300), (2, 100)):
            published(pool, block_id, h)
        pool.retire_top()
        pool.extend(1)
        assert pool.num_blocks == 3
        assert pool.block(2).hash == -1
        assert pool.block(2).ref_count == 0
        assert pool.pop() == 2

    def test_growing_beyond_the_allocation_is_refused(self):
        with pytest.raises(ValueError, match="outside"):
            BlockPool(num_blocks=5, max_blocks=4)


class TestRawPageUnits:
    def test_reservation_uses_arbitrary_non_contiguous_free_ids(self):
        pool = BlockPool(num_blocks=8)
        for _ in range(8):
            pool.allocate(pool.pop())
        for block_id in (0, 2, 5, 7):
            pool.free(block_id)

        units = pool.reserve_units(4, owner=("checkpoint", 1))

        assert units == [0, 2, 5, 7]
        assert all(pool.is_used(i) for i in units)
        assert pool.num_free == 0
        with pytest.raises(AssertionError, match="belongs"):
            pool.release_units(reversed(units), owner=("checkpoint", 1))
        pool.release_units(units, owner=("checkpoint", 1))
        assert pool.num_free == 4

    def test_failed_reservation_is_atomic(self):
        pool = BlockPool(num_blocks=2)
        pool.allocate(pool.pop())
        assert pool.reserve_units(2, owner=("checkpoint", 1)) is None
        assert pool.num_free == 1

    def test_only_the_whole_owner_can_release_units(self):
        pool = BlockPool(num_blocks=3)
        units = pool.reserve_units(2, owner=("checkpoint", 1))
        with pytest.raises(AssertionError, match="belongs"):
            pool.release_units(units, owner=("checkpoint", 2))
        assert pool.num_free == 1
        pool.release_units(units, owner=("checkpoint", 1))
        assert pool.num_free == 3

    def test_a_raw_unit_is_refused_by_the_batch_release_too(self):
        pool = BlockPool(num_blocks=3)
        units = pool.reserve_units(1, owner=("checkpoint", 1))
        with pytest.raises(AssertionError, match="raw unit"):
            pool.free_many(units)

    def test_retirement_refuses_a_fragment_without_relocation_protocol(self):
        pool = BlockPool(num_blocks=3)
        # Reserve the highest id specifically by occupying the lower two.
        pool.allocate(0)
        pool.allocate(1)
        units = pool.reserve_units(1, owner=("checkpoint", 1))
        assert units == [2]
        assert pool.retire_top() is None
        assert pool.num_blocks == 3


class TestEvictionAccounting:
    """The counters a benchmark reads to tell lost reuse from absent reuse.

    A hit rate cannot distinguish them, so these have to be exact in both
    directions: every destroyed cache entry counted once, and nothing counted
    that did not destroy one.
    """

    def test_spending_a_cached_block_counts_an_eviction(self):
        pool = BlockPool(num_blocks=2)
        published(pool, pool.pop(), h=100)
        published(pool, pool.pop(), h=200)
        assert pool.blocks_evicted == 0  # freeing destroys nothing
        pool.allocate(pool.pop())
        assert pool.blocks_evicted == 1
        assert pool.lookup(100) == -1

    def test_reusing_a_vacant_block_is_not_an_eviction(self):
        pool = BlockPool(num_blocks=2)
        pool.allocate(pool.pop())
        assert pool.blocks_evicted == 0

    def test_reclaiming_a_block_by_hash_is_not_an_eviction(self):
        # A prefix hit takes a named cached block off the free list. Its
        # content is being *used*, so counting it would report the cache
        # working as the cache failing.
        pool = BlockPool(num_blocks=2)
        published(pool, pool.pop(), h=100)
        pool.claim(pool.lookup(100))
        assert pool.blocks_evicted == 0

    def test_the_boundary_is_counted_apart_from_ordinary_eviction(self):
        # Same lost content, opposite fixes: `evicted` says the pool is too
        # small, `retired` says the split is wrong.
        pool = BlockPool(num_blocks=2, max_blocks=2)
        published(pool, 0, h=100)
        published(pool, 1, h=200)
        pool.retire_top()
        assert (pool.blocks_retired, pool.blocks_evicted) == (1, 0)

    def test_retiring_a_vacant_block_costs_nothing(self):
        pool = BlockPool(num_blocks=2, max_blocks=2)
        pool.retire_top()
        assert pool.blocks_retired == 0

    def test_relocating_a_live_block_is_not_an_eviction_of_itself(self):
        # `_adopt` unindexes the destination, then re-points the source's hash
        # at it. The surviving hash must not be counted as destroyed.
        pool = BlockPool(num_blocks=2, max_blocks=2)
        pool.allocate(0)  # vacant destination
        pool.free(0)
        pool.allocate(1)
        pool.publish(1, 300, toks(300))  # live, holds a hash
        out = pool.retire_top()
        assert out is not None and out.moved_to == 0
        assert pool.lookup(300) == 0  # content survived the move
        assert (pool.blocks_retired, pool.blocks_evicted) == (0, 0)

    def test_vacant_is_the_headroom_before_eviction_starts(self):
        pool = BlockPool(num_blocks=3)
        published(pool, pool.pop(), h=100)
        stats = pool.eviction_stats()
        assert stats["blocks_free_reusable"] == 1
        assert stats["blocks_free"] - stats["blocks_free_reusable"] == 2
        assert stats["blocks_indexed"] == 1


class TestReleaseOrder:
    """The links replace an `OrderedDict` whose deletes made it rehash every
    few hundred thousand releases; order, times and membership must not
    change with it."""

    @pytest.mark.parametrize("seed", range(8))
    def test_matches_an_ordered_dict_under_random_churn(self, seed):
        rng = random.Random(seed)
        capacity = rng.choice([1, 2, 7, 64, 300])
        order, ref = ReleaseOrder(capacity), OrderedDict()
        for step in range(4000):
            op = rng.random()
            block_id = rng.randrange(capacity)
            if op < 0.45:
                order.put(block_id, float(step))
                ref[block_id] = float(step)
            elif op < 0.75:
                order.discard(block_id)
                ref.pop(block_id, None)
            elif op < 0.95:
                if ref:
                    assert order.popleft() == ref.popitem(last=False)
                else:
                    with pytest.raises(KeyError):
                        order.popleft()
            elif op < 0.97:
                order.clear()
                ref.clear()
            assert len(order) == len(ref)
            assert bool(order) is bool(ref)
            assert (block_id in order) is (block_id in ref)
            if ref:
                front = next(iter(ref))
                assert order.first() == front
                assert order.released(front) == ref[front]
            if step % 97 == 0:
                assert list(order.items()) == list(ref.items())
        assert list(order.items()) == list(ref.items())

    def test_setting_a_present_id_keeps_its_place_and_takes_the_new_time(self):
        order = ReleaseOrder(4)
        for block_id in (2, 0, 3):
            order.put(block_id, 1.0)
        order.put(0, 9.0)
        assert list(order.items()) == [(2, 1.0), (0, 9.0), (3, 1.0)]
        assert len(order) == 3

    def test_both_ends_of_the_id_range_and_reuse_after_clear(self):
        order = ReleaseOrder(5)
        order.put(4, 4.0)
        order.put(0, 0.0)
        assert list(order) == [4, 0]
        order.discard(4)
        order.discard(4)  # absent: a no-op, as `pop(id, None)` was
        assert list(order) == [0]
        order.clear()
        assert len(order) == 0 and list(order) == [] and 0 not in order
        order.put(0, 1.0)
        order.put(4, 2.0)
        assert order.popleft() == (0, 1.0)
        assert order.popleft() == (4, 2.0)
        with pytest.raises(KeyError):
            order.popleft()

    def test_the_sentinel_and_negative_ids_are_not_members(self):
        order = ReleaseOrder(3)
        order.put(0, 1.0)
        assert 0 in order
        assert 3 not in order  # the sentinel slot
        assert -1 not in order  # would index the sentinel from the back
        assert 4 not in order

    def test_a_pool_of_capacity_zero_is_empty(self):
        order = ReleaseOrder(0)
        assert 0 not in order
        assert len(order) == 0 and list(order) == []
        with pytest.raises(KeyError):
            order.popleft()


class OrderedDictPool(BlockPool):
    """The pool as it was before `ReleaseOrder`: both free-list halves an
    `OrderedDict[int, float]`, with the methods that touch them copied from
    that version. The reference the inlined links must reproduce exactly."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cached = OrderedDict()
        self._protected = OrderedDict()

    def next_reusable_release(self):
        cached = self._cached
        if cached:
            block_id = next(iter(cached))
            if block_id in self._free and self.blocks[block_id].hash != -1:
                return cached[block_id]
        for container in (cached, self._protected):
            for block_id, released in container.items():
                if block_id in self._free and self.blocks[block_id].hash != -1:
                    return released
        return None

    def claim_many(self, block_ids):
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

    def _unindex(self, block_id):
        self._protected.pop(block_id, None)
        self._reused.discard(block_id)
        block = self.blocks[block_id]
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

    def _take_free(self):
        while self._vacant:
            block_id = block_pool.heappop(self._vacant)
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

    def _take_named(self, block_id):
        self._free.discard(block_id)
        self._cached.pop(block_id, None)
        self._protected.pop(block_id, None)

    def free(self, block_id):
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
            released = block_pool.monotonic() if self.stamp_release else 0.0
            if block_id in self._reused:
                self._protected[block_id] = released
                self._trim_protected()
            else:
                self._cached[block_id] = released
            return
        block_pool.heappush(self._vacant, block_id)
        if len(self._vacant) > 2 * self.num_blocks + 2:
            self._vacant = [b for b in self._free if self.blocks[b].hash == -1]
            block_pool.heapify(self._vacant)

    def free_many(self, block_ids):
        # That version had no batch release: callers looped over `free`.
        for block_id in block_ids:
            self.free(block_id)

    def _trim_protected(self):
        limit = int(self.num_usable_blocks * self.protected_ratio)
        while len(self._protected) > limit:
            block_id, released = self._protected.popitem(last=False)
            self._reused.discard(block_id)
            self._cached[block_id] = released


class PinnedOrderedDictPool(OrderedDictPool):
    """The reference for `PinningBlockPool`: giving a block back sorts its half."""

    pin, stamp_release = PinningBlockPool.pin, True

    def free(self, block_id):
        self.blocks[block_id].given_back = block_pool.monotonic()
        super().free(block_id)

    def unpin(self, block_ids, pinned_at):
        for block_id in block_ids:
            block = self.blocks[block_id]
            block.ref_count -= 1
            if not block.ref_count:
                self._used.remove(block_id)
                self._free.add(block_id)
                half = self._protected if block_id in self._reused else self._cached
                half[block_id] = block.given_back
                for b in sorted(half, key=half.get):
                    half.move_to_end(b)
        kept = len(self._cached)
        self._trim_protected()
        self.demoted = list(self._cached)[kept:]


def assert_put_back_in_time(was, order, demoted):
    """`order`, (id, release time) of a cached half that was `was`: what came back
    sits between an older and a newer block, the others as they did, and what SLRU
    `demoted` since is last. Its earlier ones sit out of time order, so a sorted
    half is no reference."""
    end = len(order) - len(demoted)
    assert [b for b, _ in order[end:]] == demoted
    back = {b for b, _ in order[:end]} - set(was)
    assert [b for b, _ in order[:end] if b not in back] == was
    for i, (b, released) in enumerate(order[:end]):
        if b in back:
            assert i == 0 or order[i - 1][1] <= released
            assert i + 1 == end or released <= order[i + 1][1]


def snapshot(pool: BlockPool):
    return (
        list(pool._cached.items()),
        list(pool._protected.items()),
        sorted(pool._reused),
        sorted(pool._free),
        sorted(pool._used),
        [(b.ref_count, b.hash) for b in pool.blocks],
        pool.next_reusable_release(),
        pool.eviction_stats(),
        pool.index_version,
        pool.num_blocks,
    )


class TestPoolMatchesTheOrderedDictPool:
    """The whole pool, driven identically with the inlined links and with the
    `OrderedDict` pool it had before: every hand-out, eviction and release
    time has to come out the same."""

    @pytest.mark.parametrize("stamp_from", [0, 1500, None, "pins"])
    @pytest.mark.parametrize("policy", ["lru", "slru"])
    @pytest.mark.parametrize("seed", range(6))
    def test_random_interleaved_churn(self, monkeypatch, policy, seed, stamp_from):
        # Stamping is switched on part-way through as a checkpoint store
        # attaching would, from the start, or never; "pins": from the start, with
        # blocks pinned and given back all along.
        clock = [0.0]
        monkeypatch.setattr(block_pool, "monotonic", lambda: clock[0])
        num_blocks = 24
        pools = [
            cls(
                num_blocks=num_blocks - 4,
                max_blocks=num_blocks,
                cache_policy=policy,
                protected_ratio=0.25,
            )
            for cls in (
                (PinningBlockPool, PinnedOrderedDictPool)
                if stamp_from == "pins"
                else (BlockPool, OrderedDictPool)
            )
        ]
        rng = random.Random(seed)
        held: list[int] = []
        pins: list[tuple[list[int], float]] = []
        next_hash = 1
        for step in range(3000):
            clock[0] = float(step + 1)
            if step == stamp_from:
                for p in pools:
                    p.stamp_release = True
            op = rng.random()
            new, ref = pools
            if op < 0.30 and new.num_free:
                outs = [p.pop() for p in pools]
                assert outs[0] == outs[1]
                block_id = outs[0]
                for p in pools:
                    p.allocate(block_id)
                if rng.random() < 0.85:
                    for p in pools:
                        p.publish(block_id, next_hash, toks(next_hash))
                    next_hash += 1
                held.append(block_id)
            elif op < 0.60 and held:
                if rng.random() < 0.5:
                    block_id = held.pop(rng.randrange(len(held)))
                    for p in pools:
                        p.free(block_id)
                else:
                    # A batch, as a finished request releases its table; it
                    # can name one block twice when the request held two shares.
                    batch = [
                        held.pop(rng.randrange(len(held)))
                        for _ in range(min(len(held), rng.randrange(1, 6)))
                    ]
                    for p in pools:
                        p.free_many(batch)
            elif op < 0.80 and next_hash > 1:
                hashes = [rng.randrange(1, next_hash) for _ in range(3)]
                hits = [new.lookup(h) for h in hashes if new.lookup(h) >= 0]
                assert hits == [ref.lookup(h) for h in hashes if ref.lookup(h) >= 0]
                hits = list(dict.fromkeys(hits))
                if rng.random() < 0.5:
                    for p in pools:
                        p.claim_many(hits)
                else:
                    for p in pools:
                        for block_id in hits:
                            p.claim(block_id)
                held.extend(hits)
            elif op < 0.86 and not pins:  # a pinned block cannot be renamed
                outs = [p.retire_top() for p in pools]
                assert outs[0] == outs[1]
                if outs[0] is not None and outs[0].moved_to >= 0:
                    retired, moved_to = outs[0].retired, outs[0].moved_to
                    held = [moved_to if b == retired else b for b in held]
            elif op < 0.92:
                k = rng.randrange(1, 4)
                assert new.extend(k) == ref.extend(k)
            elif op < 0.93:
                for p in pools:
                    p.clear_index()
            elif op < 0.97 and stamp_from == "pins" and len(pins) < 3:
                full = [b.block_id for b in new.blocks if b.hash != -1]
                ids = rng.sample(full, min(len(full), 4))
                pins.append((ids, clock[0]))
                for p in pools:
                    p.pin(ids)
            elif pins:
                ids, pinned_at = pins.pop(rng.randrange(len(pins)))
                was = list(new._cached)
                for p in pools:
                    p.unpin(ids, pinned_at)
                if policy == "slru":
                    order = list(new._cached.items())
                    assert_put_back_in_time(was, order, ref.demoted)
                    assert {b for b, _ in order} == set(ref._cached)
                    # `clear_index` moves a pinned block to the cached half with the
                    # time that half has of it: no hit can reach it any more.
                    assert all(
                        ref._cached[b] == released
                        for b, released in order
                        if new.lookup(new.blocks[b].hash) == b
                    )
                    ref._cached = OrderedDict(order)
            assert snapshot(new) == snapshot(ref), f"step {step}"
            # `_take_named` and `_unindex` look in `_protected` only for these.
            assert set(new._protected) <= new._reused
            # `free` links an id without checking: `_cached` is free ids only.
            assert set(new._cached) <= new._free
        for p in pools:
            p.free_many(reversed(held))
        assert snapshot(new) == snapshot(ref)
        assert [new.pop() for _ in range(new.num_free)] == [
            ref.pop() for _ in range(ref.num_free)
        ]

    def test_churn_never_grows_the_container(self):
        # The point of the links: ids are dense, so a release after any
        # number of claims and frees writes into storage that already exists.
        pool = BlockPool(num_blocks=8)
        for h in range(8):
            published(pool, pool.pop(), h + 1)
        cached = pool._cached
        storage = (cached.prev, cached.next, cached.times)
        sizes = [len(s) for s in storage]
        for _ in range(1000):
            hits = [pool.lookup(h) for h in range(1, 9)]
            pool.claim_many(hits[:4])
            for block_id in hits[4:]:
                pool.claim(block_id)
            pool.free_many(reversed(hits[4:]))
            for block_id in reversed(hits[:4]):
                pool.free(block_id)
        # The live pool still holds the same order and the same storage
        # objects (a rebuild into equal copies would pass a value check), and
        # none of them has grown.
        assert pool._cached is cached
        live = (cached.prev, cached.next, cached.times)
        assert all(now is then for now, then in zip(live, storage))
        assert [len(s) for s in live] == sizes
        assert len(cached) == 8

    @pytest.mark.parametrize("batched", (False, True))
    def test_links_hold_the_pools_own_ints(self, batched):
        # A freed id is linked as `Block.block_id`, not the caller's int, so
        # the lists keep alive nothing the pool does not already hold. Both
        # `free` and `free_many` (what `deallocate` calls, with `block_table`
        # ints that are separate objects) are covered.
        pool = BlockPool(num_blocks=400)
        caller_ints = []
        for block_id in (300, 350, 399):  # past CPython's shared small ints
            pool.allocate(block_id)
            pool.publish(block_id, block_id, toks(block_id))
            caller_int = int(str(block_id))  # equal, but a separate object
            assert caller_int is not pool.blocks[block_id].block_id
            caller_ints.append(caller_int)
        if batched:
            pool.free_many(caller_ints)
        else:
            for caller_int in caller_ints:
                pool.free(caller_int)
        assert list(pool._cached) == [300, 350, 399]
        own = {id(block.block_id) for block in pool.blocks}
        cached = pool._cached
        linked = [cached.next[cached.end]] + [cached.next[b] for b in cached]
        linked += [cached.prev[b] for b in cached]
        assert all(id(b) in own for b in linked if b != cached.end)

    def test_release_stamping_only_turns_on(self, monkeypatch):
        monkeypatch.setattr(block_pool, "monotonic", lambda: 7.0)
        pool = BlockPool(num_blocks=4)
        published(pool, pool.pop(), 1)
        assert pool.next_reusable_release() == 0.0
        pool.stamp_release = False  # off -> off is fine
        pool.stamp_release = True
        pool.stamp_release = True
        published(pool, pool.pop(), 2)
        assert list(pool._cached.items())[-1] == (pool.lookup(2), 7.0)
        with pytest.raises(ValueError):
            pool.stamp_release = False
        assert pool.stamp_release is True

    def test_plain_lru_allocates_no_protected_links(self):
        assert len(BlockPool(num_blocks=64)._protected.prev) == 1
        assert len(BlockPool(num_blocks=64, cache_policy="slru")._protected.prev) == 65
