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

import pytest

from atom.model_engine.block_pool import BlockPool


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


class TestDemotionPins:
    """`claim_unreused` and `free(coldest=True)`: a lazy offload demotion
    pins a block off the cold end of the free list while it stores it, and
    puts it back there afterwards. An ordinary claim's invariants hold."""

    def test_a_pin_does_not_promote_and_returns_to_the_head(self):
        pool = BlockPool(num_blocks=3, cache_policy="slru")
        for h in (100, 200, 300):
            published(pool, pool.pop(), h)
        pool.claim_unreused(1)
        pool.free(1, coldest=True)
        # Still probationary, and coldest: evicted first.
        assert [pool.pop(), pool.pop(), pool.pop()] == [1, 0, 2]

    def test_a_plain_free_after_a_pin_goes_to_the_tail(self):
        pool = BlockPool(num_blocks=3)
        for h in (100, 200, 300):
            published(pool, pool.pop(), h)
        pool.claim_unreused(0)
        pool.free(0)
        assert [pool.pop(), pool.pop(), pool.pop()] == [1, 2, 0]

    @pytest.mark.parametrize(
        "coldest,order", [(True, [3, 0, 1, 2]), (False, [3, 1, 2, 0])]
    )
    def test_a_protected_pin_returns_ahead_of_the_trim(self, coldest, order):
        pool = BlockPool(num_blocks=4, cache_policy="slru", protected_ratio=0.5)
        for h in range(4):
            published(pool, pool.pop(), h)
        for block_id in (0, 1):  # reused: protected [0, 1], at its limit of 2
            pool.claim(block_id)
            pool.free(block_id)
        pool.claim_unreused(0)  # pinned off the protected head
        pool.claim(2)
        pool.free(2)  # protected [1, 2]
        pool.free(0, coldest=coldest)
        # Back at the head first, so the full queue demotes 0 rather than the
        # hotter 1; freed to the tail, 1 would have gone instead. Either way
        # the queue is trimmed back to its limit.
        assert len(pool._protected[0]) == 2 and len(pool._reused) == 2
        assert [pool.pop() for _ in range(4)] == order

    def test_a_pinned_block_is_held_like_a_claimed_one(self):
        pool = BlockPool(num_blocks=3)
        for h in (100, 200, 300):
            published(pool, pool.pop(), h)
        pool.claim_unreused(0)
        assert pool.is_used(0) and pool.num_used + pool.num_free == 3
        assert pool.has_free(2) and not pool.has_free(3)
        assert pool.lookup(100) == 0  # its content stays reachable
        assert sorted([pool.pop(), pool.pop()]) == [1, 2]
        with pytest.raises(AssertionError):
            pool.pop()

    def test_a_held_block_is_only_unshared(self):
        pool = BlockPool(num_blocks=2)
        published(pool, pool.pop(), 100)
        pool.claim(0)  # a request's prefix hit
        pool.claim_unreused(0)
        pool.free(0, coldest=True)
        assert pool.is_used(0) and pool.block(0).ref_count == 1


class TestNextEvicted:
    def test_cached_then_protected_after_the_vacant_blocks(self):
        pool = BlockPool(num_blocks=6, cache_policy="slru")
        for h in range(4):
            published(pool, pool.pop(), h)
        pool.claim(0)
        pool.free(0)  # protected
        # Vacant 4 and 5 go first, so 4 allocations evict two cached blocks.
        assert list(pool.next_evicted(4)) == [1, 2]
        assert list(pool.next_evicted(10)) == [1, 2, 3, 0]
        assert list(pool.next_evicted(2)) == []
        # The order is the one allocation follows.
        assert [pool.pop() for _ in range(6)] == [4, 5, 1, 2, 3, 0]


class TestWriteBack:
    """`set_write_back`: an allocation evicts every clean block with content
    before a dirty one, holding the dirty ones it passes over; a held block is
    evicted, and counted, only when nothing clean is left."""

    def _pool(self, dirty, n=4, **kwargs):
        pool = BlockPool(num_blocks=n, **kwargs)
        for h in range(n):
            published(pool, pool.pop(), 100 + h)
        pool.set_write_back(lambda block_id: block_id in dirty)
        return pool

    def test_clean_blocks_go_first_and_dirty_ones_coldest_first_last(self):
        dirty = {0, 2}
        pool = self._pool(dirty)
        assert [pool.pop(), pool.pop()] == [1, 3]
        assert list(pool.held_blocks()) == [0, 2] and pool.num_held == 2
        assert pool.blocks_evicted_dirty == 0
        assert [pool.pop(), pool.pop()] == [0, 2]
        assert pool.blocks_evicted_dirty == 2 and pool.num_held == 0

    def test_a_held_block_stays_free_reusable_and_claimable(self):
        pool = self._pool({0})
        pool.allocate(pool.pop())  # 1: passes over 0
        assert list(pool.held_blocks()) == [0]
        assert pool.num_free == pool.num_reusable_free == 3
        assert pool.lookup(100) == 0
        pool.claim(0)  # a prefix hit takes it off the held list
        assert pool.num_held == 0 and pool.num_free == 2
        pool.free(0)
        assert list(pool.next_evicted(4)) == [2, 3, 0]

    def test_a_held_block_stored_meanwhile_is_evicted_as_clean(self):
        dirty = {0}
        pool = self._pool(dirty)
        pool.allocate(pool.pop())  # 1, past held 0
        pool.claim_unreused(0)  # a demotion pins it
        dirty.clear()  # and stores it
        pool.free(0, coldest=True)
        assert pool.pop() == 0 and pool.blocks_evicted_dirty == 0

    def test_vacant_blocks_still_go_first(self):
        pool = BlockPool(num_blocks=3)
        published(pool, pool.pop(), 100)
        pool.free(0)
        pool.set_write_back(lambda _block_id: True)
        assert [pool.pop(), pool.pop()] == [1, 2]
        assert pool.num_held == 0
        assert pool.pop() == 0 and pool.blocks_evicted_dirty == 1

    def test_protected_clean_blocks_go_before_held_dirty_ones(self):
        pool = self._pool({0}, cache_policy="slru", protected_ratio=0.5)
        pool.claim(3)
        pool.free(3)  # reused: protected
        assert [pool.pop() for _ in range(4)] == [1, 2, 3, 0]

    def test_without_write_back_the_order_is_unchanged(self):
        pool = self._pool({0})
        pool.set_write_back(None)
        assert [pool.pop() for _ in range(4)] == [0, 1, 2, 3]

    def test_a_full_hold_evicts_its_oldest_dirty_block_before_a_hot_clean_one(self):
        # 3 is protected (hot); 0 and 1 are dirty (cold, not yet stored).
        def pool_with(held_max):
            pool = self._pool({0, 1}, cache_policy="slru", protected_ratio=0.5)
            pool.set_write_back(lambda block_id: block_id in {0, 1}, held_max=held_max)
            pool.claim(3)
            pool.free(3)
            return pool

        # Unbounded: every clean block goes first, the protected one included.
        assert [pool_with(None).pop() for _ in range(1)] == [2]
        unbounded = pool_with(None)
        assert [unbounded.pop() for _ in range(4)] == [2, 3, 0, 1]
        # A hold of one: the dirty block passed over goes next, oldest first,
        # and the hot clean block is the last to go.
        bounded = pool_with(1)
        assert [bounded.pop() for _ in range(4)] == [0, 1, 2, 3]
        assert bounded.blocks_evicted_dirty == 2

    def test_a_hold_of_two_keeps_one_dirty_block_back(self):
        pool = self._pool({0, 1})
        pool.set_write_back(lambda block_id: block_id in {0, 1}, held_max=2)
        assert [pool.pop() for _ in range(4)] == [0, 2, 3, 1]

    def test_clearing_the_index_drops_held_blocks_as_vacant(self):
        pool = self._pool({0, 1})
        pool.allocate(pool.pop())  # 2, past held 0 and 1
        pool.clear_index()
        assert pool.num_held == 0 and pool.num_reusable_free == 0
        assert pool.eviction_stats()["blocks_evicted_dirty"] == 0
