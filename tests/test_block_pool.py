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
from atom.model_engine.block_pool import BlockPool, ReleaseOrder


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


class DictReleaseOrder:
    """`ReleaseOrder`'s interface over the `OrderedDict` the pool used before
    it, one dict operation per method — the reference the arrays must match."""

    def __init__(self, capacity: int):
        self.d: OrderedDict[int, float] = OrderedDict()

    def __len__(self):
        return len(self.d)

    def __contains__(self, block_id):
        return block_id in self.d

    def __iter__(self):
        return iter(self.d)

    def items(self):
        return self.d.items()

    def first(self):
        return next(iter(self.d))

    def released(self, block_id):
        return self.d[block_id]

    def put(self, block_id, released):
        self.d[block_id] = released

    def discard(self, block_id):
        self.d.pop(block_id, None)

    def popleft(self):
        return self.d.popitem(last=False)

    def clear(self):
        self.d.clear()


class TestReleaseOrder:
    """The arrays replace an `OrderedDict` whose deletes made it rehash every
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

    def test_a_pool_of_capacity_zero_is_empty(self):
        order = ReleaseOrder(0)
        assert len(order) == 0 and list(order) == []
        with pytest.raises(KeyError):
            order.popleft()


def snapshot(pool: BlockPool):
    return (
        list(pool._cached.items()),
        list(pool._protected.items()),
        sorted(pool._reused),
        pool.next_reusable_release(),
        pool.eviction_stats(),
        pool.index_version,
        pool.num_blocks,
    )


class TestPoolMatchesTheOrderedDictPool:
    """The whole pool, driven identically with the arrays and with the
    `OrderedDict` it had before: every hand-out, eviction and release time
    has to come out the same."""

    @pytest.mark.parametrize("policy", ["lru", "slru"])
    @pytest.mark.parametrize("seed", range(6))
    def test_random_interleaved_churn(self, monkeypatch, policy, seed):
        clock = [0.0]
        monkeypatch.setattr(block_pool, "monotonic", lambda: clock[0])
        num_blocks = 24
        pools = []
        for reference in (False, True):
            pool = BlockPool(
                num_blocks=num_blocks - 4,
                max_blocks=num_blocks,
                cache_policy=policy,
                protected_ratio=0.25,
            )
            pool.stamp_release = True
            if reference:
                pool._cached = DictReleaseOrder(num_blocks)
                pool._protected = DictReleaseOrder(num_blocks)
            pools.append(pool)
        rng = random.Random(seed)
        held: list[int] = []
        next_hash = 1
        for step in range(3000):
            clock[0] = float(step)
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
                block_id = held.pop(rng.randrange(len(held)))
                for p in pools:
                    p.free(block_id)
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
            elif op < 0.86:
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
            assert snapshot(new) == snapshot(ref), f"step {step}"
            # `_take_named` and `_unindex` look in `_protected` only for these.
            assert set(new._protected) <= new._reused
        while held:
            block_id = held.pop()
            for p in pools:
                p.free(block_id)
        assert snapshot(new) == snapshot(ref)
        assert [new.pop() for _ in range(new.num_free)] == [
            ref.pop() for _ in range(ref.num_free)
        ]

    def test_churn_never_grows_the_container(self):
        # The point of the arrays: ids are dense, so a release after any
        # number of claims and frees writes into storage that already exists.
        pool = BlockPool(num_blocks=8)
        for h in range(8):
            published(pool, pool.pop(), h + 1)
        sizes = (len(pool._cached._prev), len(pool._cached._released))
        for _ in range(1000):
            for h in range(1, 9):
                block_id = pool.lookup(h)
                pool.claim(block_id)
                pool.free(block_id)
        assert (len(pool._cached._prev), len(pool._cached._released)) == sizes
        assert len(pool._cached) == 8
