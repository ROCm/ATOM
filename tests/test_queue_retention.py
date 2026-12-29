# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Queue-aware eviction (`ATOM_SCHED_RETAIN_WAITING_PREFIX`).

Under FIFO admission, plain LRU spends the waiting head's prefix first: it was
released longest ago. Retention reorders eviction so content no waiting request
names goes first, then the named content from the back of the queue forward.
These tests pin the order, that nothing is pinned (fit and free counts are
unchanged), and that the free-list bookkeeping stays exact.
"""

import array
import random
from collections import Counter

import pytest
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool, RetainingBlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    PageUnitCheckpointStore,
)
from atom.model_engine.queue_retention import WaitingRetention
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus


def toks(*ids: int) -> array.array:
    return array.array("i", ids)


def cached_block(pool: BlockPool, h: int) -> int:
    """Allocate, publish under `h`, release: a free block still holding `h`."""
    block_id = pool.pop()
    pool.allocate(block_id)
    pool.publish(block_id, h, toks(h))
    pool.free(block_id)
    return block_id


def drain(pool: BlockPool) -> list[int]:
    """Hashes in the order the pool spends them."""
    order = []
    while pool.num_free:
        block_id = pool.pop()
        order.append(pool.block(block_id).hash)
        pool.allocate(block_id)
    return order


def spend(pool: BlockPool) -> list[int]:
    """Block ids in the order the pool spends them."""
    order = []
    while pool.num_free:
        order.append(pool.pop())
        pool.allocate(order[-1])
    return order


class TestPoolOrder:
    def test_off_is_plain_lru(self):
        pool = RetainingBlockPool(num_blocks=4)
        for h in (11, 12, 13, 14):
            cached_block(pool, h)
        pool.set_retention({})
        assert drain(pool) == [11, 12, 13, 14]

    def test_unnamed_content_goes_before_named(self):
        pool = RetainingBlockPool(num_blocks=4)
        for h in (11, 12, 13, 14):
            cached_block(pool, h)
        # 11 and 12 are the oldest, and the queue head needs them.
        pool.set_retention({11: 0, 12: 0})
        assert drain(pool) == [13, 14, 11, 12]

    def test_back_of_the_queue_loses_first_lru_within_a_rank(self):
        pool = RetainingBlockPool(num_blocks=6)
        for h in (11, 12, 21, 22, 31, 32):
            cached_block(pool, h)
        pool.set_retention({11: 0, 12: 0, 21: 2, 22: 2, 31: 1, 32: 1})
        assert drain(pool) == [21, 22, 31, 32, 11, 12]

    @pytest.mark.parametrize("many", [False, True])
    def test_a_block_freed_under_a_named_hash_is_set_aside_at_once(self, many):
        pool = RetainingBlockPool(num_blocks=3)
        cached_block(pool, 50)
        pool.set_retention({7: 0})
        block_id = pool.pop()  # a vacant block
        pool.allocate(block_id)
        pool.publish(block_id, 7, toks(7))
        # `free_many` is the block manager's path; it must not link it.
        pool.free_many([block_id]) if many else pool.free(block_id)
        assert block_id in pool._retained_rank_of
        assert block_id not in pool._cached
        cached_block(pool, 51)
        assert pool.num_free == 3
        assert pool.num_reusable_free == 3
        assert drain(pool) == [50, 51, 7]

    @pytest.mark.parametrize("route", ["free", "free_many", "set_aside"])
    def test_a_dead_copy_is_spent_before_unclaimed_content(self, route):
        """`hash_blocks` publishes without dedup, so the index ends on the
        second copy and the first is dead: claimed or not, no hit can reach
        it. It is never set aside: it goes in LRU order, as on main, and
        the checkpoint store weighs it as unclaimed (`next_reusable_rank`)."""
        pool = RetainingBlockPool(num_blocks=3)
        copies = []
        for _ in range(2):
            copies.append(pool.pop())
            pool.allocate(copies[-1])
            pool.publish(copies[-1], 7, toks(7))
        dead, indexed = copies
        assert pool.lookup(7) == indexed
        if route != "set_aside":
            pool.set_retention({7: 0})
        if route == "free_many":
            pool.free_many(copies)
        else:
            for block_id in copies:
                pool.free(block_id)
        if route == "set_aside":  # both reached the cached half unclaimed
            pool.set_retention({7: 0})
        assert pool.next_reusable_rank() is None
        other = cached_block(pool, 50)  # unclaimed, released after both
        assert spend(pool) == [dead, other, indexed]

    def test_a_set_aside_copy_the_index_moves_off_is_spent_first(self):
        """A recompute whose walk stopped short republishes a hash whose
        copy is set aside: that copy is dead now, and leaves its bucket."""
        pool = RetainingBlockPool(num_blocks=3)
        pool.set_retention({7: 0})
        old = cached_block(pool, 7)  # straight into the bucket
        new = pool.pop()
        pool.allocate(new)
        pool.publish(new, 7, toks(7))
        other = cached_block(pool, 50)
        pool.free(new)  # the indexed copy: into the bucket
        assert spend(pool) == [old, other, new]

    def test_rerank_and_release(self):
        pool = RetainingBlockPool(num_blocks=4)
        for h in (11, 12, 13, 14):
            cached_block(pool, h)
        pool.set_retention({11: 0, 12: 1})
        # Eviction walks past 11 and 12 (set aside) and spends 13.
        first = pool.pop()
        assert pool.block(first).hash == 13
        pool.allocate(first)
        # 12 now heads the queue and 11 is no longer named: 11 goes back to
        # the front of the cached half, spent next.
        pool.set_retention({12: 0})
        assert drain(pool) == [11, 14, 12]

    def test_a_claimed_block_leaves_its_bucket(self):
        pool = RetainingBlockPool(num_blocks=2)
        pool.set_retention({7: 0})
        block_id = cached_block(pool, 7)  # freed straight into the bucket
        pool.claim(block_id)  # the queue head is admitted and hits it
        assert pool.num_reusable_free == 0
        assert pool.next_reusable_release() is None

    @pytest.mark.parametrize("many", [False, True])
    def test_claim_takes_a_set_aside_block_off_the_free_list(self, many):
        pool = RetainingBlockPool(num_blocks=3)
        ids = {h: cached_block(pool, h) for h in (11, 12, 13)}
        pool.set_retention({11: 0, 12: 0})
        # Force 11 and 12 into the bucket: spend 13, the only unnamed one.
        spent = pool.pop()
        assert spent == ids[13]
        pool.allocate(spent)
        # `claim_many` is the block manager's path.
        pool.claim_many([ids[11]]) if many else pool.claim(ids[11])
        assert pool.num_free == 1
        assert pool.num_reusable_free == 1
        last = pool.pop()
        assert last == ids[12]
        pool.allocate(last)
        assert pool.num_free == 0
        assert pool._take_free() == -1

    def test_next_release_is_the_block_spent_next(self, monkeypatch):
        """`next_reusable_release`, what `_colder_victim` weighs a checkpoint
        against, follows the retention order, and a set-aside block keeps its
        release time."""
        from atom.model_engine import block_pool

        clock = iter(range(1, 100))
        monkeypatch.setattr(block_pool, "monotonic", lambda: float(next(clock)))
        pool = RetainingBlockPool(num_blocks=3)
        pool.stamp_release = True
        for h in (11, 12, 13):
            cached_block(pool, h)  # released at 1, 2, 3
        pool.set_retention({11: 0, 12: 1})
        assert pool.next_reusable_release() == 3.0  # 11 and 12 set aside
        assert pool.num_reusable_free == 3
        pool.allocate(pool.pop())  # spends 13
        assert pool.next_reusable_release() == 2.0  # the back of the queue
        pool.set_retention({11: 0})  # 12's claimant left: front of the cached half
        assert pool.next_reusable_release() == 0.0  # moved there: the coldest
        assert drain(pool) == [12, 11]
        assert pool.next_reusable_release() is None

    def test_set_aside_and_handed_back_blocks_keep_their_release_time(
        self, monkeypatch
    ):
        """Handed back to the front, a block keeps its release time but is
        reported as the coldest content (`next_reusable_release` 0.0)."""
        from atom.model_engine import block_pool

        clock = iter(range(1, 100))
        monkeypatch.setattr(block_pool, "monotonic", lambda: float(next(clock)))
        pool = RetainingBlockPool(num_blocks=3)
        pool.stamp_release = True
        cached_block(pool, 11)  # released at 1 into the cached half
        pool.set_retention({11: 0, 12: 0})
        cached_block(pool, 12)  # released at 2 straight into the bucket
        cached_block(pool, 13)  # released at 3, behind 11
        pool.allocate(pool.pop())  # sets 11's block aside, spends 13's
        pool.set_retention(None)  # both back to the front of the cached half
        kept, reported = [], []
        while pool.num_free:
            reported.append(pool.next_reusable_release())
            kept.append(pool._cached.released(pool._cached.first()))
            pool.allocate(pool.pop())
        assert kept == [2.0, 1.0]  # set aside first (12's), in front
        assert reported == [0.0, 0.0]

    @pytest.mark.parametrize("path", ["lapsed-claim", "dead-copy"])
    def test_a_block_moved_to_the_front_reports_as_the_coldest(self, monkeypatch, path):
        """A lapsed claim or a dead copy jumped to the front is spent before
        older content, and `next_reusable_release` says so: 0.0, not its own
        newer time (which made a checkpoint store evict an older image)."""
        from atom.model_engine import block_pool

        clock = iter(range(1, 100))
        monkeypatch.setattr(block_pool, "monotonic", lambda: float(next(clock)))
        pool = RetainingBlockPool(num_blocks=2 if path == "lapsed-claim" else 3)
        pool.stamp_release = True
        cached_block(pool, 50)  # unclaimed, released at 1
        pool.set_retention({7: 0})
        moved = cached_block(pool, 7)  # released at 2 straight into the bucket
        if path == "lapsed-claim":
            pool.set_retention(None)
        else:
            new = pool.pop()
            pool.allocate(new)
            pool.publish(new, 7, toks(7))  # the index moves off `moved`
        assert pool.next_reusable_release() == 0.0
        assert pool.pop() == moved

    def test_a_lapsed_block_named_again_keeps_its_own_time(self, monkeypatch):
        from atom.model_engine import block_pool

        clock = iter(range(1, 100))
        monkeypatch.setattr(block_pool, "monotonic", lambda: float(next(clock)))
        pool = RetainingBlockPool(num_blocks=2)
        pool.stamp_release = True
        cached_block(pool, 50)  # released at 1
        pool.set_retention({7: 0})
        cached_block(pool, 7)  # released at 2 straight into the bucket
        pool.set_retention({999: 0})  # lapses: front of the cached half
        pool.set_retention({7: 0})  # named again
        assert pool.next_reusable_release() == 1.0  # 7's set aside again
        pool.allocate(pool.pop())  # spends 50
        assert pool.next_reusable_release() == 2.0  # 7's own time, in its bucket

    def test_clear_index_empties_the_buckets(self):
        pool = RetainingBlockPool(num_blocks=2)
        cached_block(pool, 11)
        pool.set_retention({11: 0})
        cached_block(pool, 12)
        pool.set_retention({11: 0, 12: 0})
        pool.clear_index()
        assert pool.num_reusable_free == 0
        assert pool.num_free == 2
        assert sorted(drain(pool)) == [-1, -1]

    @pytest.mark.parametrize("policy", ["lru", "slru"])
    def test_random_churn_keeps_the_free_list_exact(self, policy):
        """Every free block is handed out exactly once, whatever the churn."""
        rng = random.Random(7)
        pool = RetainingBlockPool(num_blocks=40, cache_policy=policy)
        live: list[int] = []
        next_hash = 1000
        for step in range(3000):
            r = rng.random()
            if r < 0.45 and pool.num_free:
                block_id = pool.pop()
                assert block_id not in live
                pool.allocate(block_id)
                next_hash += 1
                pool.publish(
                    block_id,
                    rng.choice([next_hash, rng.randrange(1000, next_hash + 1)]),
                    toks(1),
                )
                live.append(block_id)
            elif r < 0.75 and live:
                pool.free(live.pop(rng.randrange(len(live))))
            elif r < 0.85:
                hashes = rng.sample(
                    range(1000, next_hash + 1), k=min(30, next_hash - 999)
                )
                pool.set_retention({h: rng.randrange(5) for h in hashes})
                pool.next_reusable_release()  # sets the claimed front aside
            elif r < 0.95:
                h = rng.randrange(1000, next_hash + 1)
                block_id = pool.lookup(h)
                if block_id >= 0:
                    pool.claim(block_id)
                    if block_id not in live:
                        live.append(block_id)
                    else:
                        pool.free(block_id)  # drop the extra share again
            else:
                pool.set_retention(None)
            assert pool.num_free + pool.num_used == pool.num_usable_blocks
        handed = []
        while pool.num_free:
            block_id = pool.pop()
            pool.allocate(block_id)
            handed.append(block_id)
        assert len(handed) == len(set(handed))
        assert not set(handed) & set(live)
        assert pool._take_free() == -1


def make_store(num_units=12, unit_bytes=10, slot_bytes=25, pool_cls=RetainingBlockPool):
    pool = pool_cls(num_units)
    return pool, PageUnitCheckpointStore(
        pool,
        PagedStateCheckpointSpec(
            page_unit_bytes=unit_bytes,
            slot_bytes=slot_bytes,
            layout_id="layout-v1",
            image_bytes=slot_bytes,
        ),
    )


def ready(store, prefix_hash):
    assert store.begin_store(prefix_hash, src_slot=0) is not None
    store.complete_inflight()
    return store.lookup(prefix_hash)


class TestCheckpointVictim:
    def test_named_checkpoints_are_spent_last_back_of_queue_first(self):
        pool, store = make_store()
        ids = {h: ready(store, h) for h in (1, 2, 3, 4)}
        assert pool.num_free == 0
        pool.set_retention({1: 0, 2: 3, 4: 1})
        assert store._next_victim() == ids[3]
        store._evict(ids[3])
        assert store._next_victim() == ids[2]
        store._evict(ids[2])
        assert store._next_victim() == ids[4]

    def test_off_is_plain_lru(self):
        _pool, store = make_store()
        ids = {h: ready(store, h) for h in (1, 2, 3, 4)}
        assert store._next_victim() == ids[1]

    def test_ensure_free_units_still_reaches_its_count(self):
        pool, store = make_store()
        for h in (1, 2, 3, 4):
            ready(store, h)
        pool.set_retention({h: 0 for h in (1, 2, 3, 4)})
        assert store.ensure_free_units(6)
        assert pool.num_free >= 6

    @pytest.fixture
    def clocked(self, monkeypatch):
        """A store over 4 units (3 a checkpoint) on a hand-set clock."""
        from atom.model_engine import block_pool, page_unit_checkpoint

        clock = [1.0]
        monkeypatch.setattr(block_pool, "monotonic", lambda: clock[0])
        monkeypatch.setattr(page_unit_checkpoint, "monotonic", lambda: clock[0])
        pool, store = make_store(num_units=4)
        return clock, pool, store

    def test_a_claimed_checkpoint_outlives_an_unclaimed_newer_block(self, clocked):
        """Across kinds (#3700's single LRU) the claim comes before the time."""
        clock, pool, store = clocked
        ready(store, 777)  # last used at t=1
        clock[0] = 2.0
        cached_block(pool, 50)  # unclaimed, released at t=2
        pool.set_retention({777: 0})
        assert store.ensure_free_units(1)
        assert store.contains(777)
        assert pool.block(pool.pop()).hash == 50

    def test_a_claimed_block_outlives_an_unclaimed_newer_checkpoint(self, clocked):
        clock, pool, store = clocked
        block = cached_block(pool, 50)  # released at t=1
        clock[0] = 2.0
        ready(store, 888)  # unclaimed, last used at t=2
        pool.set_retention({50: 0})
        assert store.ensure_free_units(1)
        assert not store.contains(888)
        assert pool.pop() != block

    def test_between_claims_the_later_request_loses_first(self, clocked):
        clock, pool, store = clocked
        ready(store, 777)  # t=1, claimed by the head
        clock[0] = 2.0
        block = cached_block(pool, 50)  # t=2, claimed by the request behind it
        pool.set_retention({777: 0, 50: 1})
        assert store.ensure_free_units(1)
        assert store.contains(777)
        assert pool.pop() == block

    def test_between_claims_a_later_requests_newer_image_goes_first(self, clocked):
        clock, pool, store = clocked
        block = cached_block(pool, 50)  # t=1, claimed by the head
        clock[0] = 2.0
        ready(store, 777)  # t=2, claimed by the request behind it
        pool.set_retention({777: 1, 50: 0})
        assert store.ensure_free_units(1)
        assert not store.contains(777)
        assert pool.pop() != block

    @pytest.mark.parametrize("path", ["lapsed-claim", "dead-copy"])
    def test_a_block_moved_to_the_front_does_not_cost_a_newer_image(
        self, monkeypatch, path
    ):
        """As on main, an unclaimed image newer than the oldest free block
        survives, though a newer block jumped to the front of the cached half
        (a lapsed claim, a dead copy)."""
        from atom.model_engine import block_pool, page_unit_checkpoint

        clock = [1.0]
        monkeypatch.setattr(block_pool, "monotonic", lambda: clock[0])
        monkeypatch.setattr(page_unit_checkpoint, "monotonic", lambda: clock[0])
        pool, store = make_store(num_units=5 if path == "lapsed-claim" else 6)
        cached_block(pool, 50)  # unclaimed, t=1
        clock[0] = 2.0
        ready(store, 888)  # unclaimed image, t=2
        clock[0] = 3.0
        pool.set_retention({7: 0})
        cached_block(pool, 7)  # claimed, t=3: into its bucket
        if path == "lapsed-claim":
            pool.set_retention({999: 0})  # still on, naming neither
        else:
            new = pool.pop()
            pool.allocate(new)
            pool.publish(new, 7, toks(7))  # the index moves off the old copy
        assert store.ensure_free_units(1)
        assert store.contains(888)

    @pytest.mark.parametrize(
        "claims", [{777: 0, 50: 0}, {999: 0}], ids=["same-claim", "both-unclaimed"]
    )
    @pytest.mark.parametrize("image_older", [True, False])
    def test_between_equal_claims_the_older_goes(self, clocked, claims, image_older):
        clock, pool, store = clocked
        if image_older:
            ready(store, 777)  # t=1
            clock[0] = 2.0
            block = cached_block(pool, 50)  # t=2
        else:
            block = cached_block(pool, 50)  # t=1
            clock[0] = 2.0
            ready(store, 777)  # t=2
        pool.set_retention(claims)  # {999: 0}: on, naming neither
        assert store.ensure_free_units(1)
        assert store.contains(777) != image_older
        assert (pool.pop() == block) != image_older


def prefix_bm(num_blocks=8, retain=True):
    return BlockManager(
        MockConfig(
            enable_prefix_caching=True,
            kv_cache_block_size=4,
            num_kvcache_blocks=num_blocks,
        ),
        retain_waiting_prefix=retain,
    )


def finish(bm, seq):
    bm.allocate(seq)
    bm.hash_blocks(seq, seq.num_tokens - seq.num_cached_tokens)
    bm.deallocate(seq)


class TestBlockManager:
    def test_queue_head_prefix_survives_a_cold_allocation(self, seq_factory):
        """LRU would spend the head's prefix: it was released first."""

        def run(retain: bool) -> int:
            bm = prefix_bm(num_blocks=10)
            a = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9])
            b = seq_factory([21, 22, 23, 24, 25, 26, 27, 28, 29])
            finish(bm, a)  # a's 2 full blocks cached first: LRU-oldest
            finish(bm, b)
            a_next = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
            b_next = seq_factory([21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33])
            if retain:
                assert WaitingRetention(bm).set_heads([a_next, b_next]) > 0
            # 4 cached blocks (a, b) and 6 vacant: a cold 8-block request
            # has to spend 2 cached ones.
            cold = seq_factory(list(range(100, 132)))
            assert bm.can_allocate(cold) >= 0
            bm.allocate(cold)
            bm.deallocate(cold)
            return bm.can_allocate(a_next, record=False)

        assert run(retain=False) == 0
        assert run(retain=True) == 2

    def test_shared_hash_keeps_the_earlier_rank(self, seq_factory):
        bm = prefix_bm()
        head = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9])
        tail = seq_factory([1, 2, 3, 4, 50, 51, 52, 53, 54])
        ret = WaitingRetention(bm)
        ret.set_heads([head, tail])
        rank = bm.kv.retention
        chain_head = bm._prompt_hashes(head)
        chain_tail = bm._prompt_hashes(tail)
        assert len(chain_head) == 2 and len(chain_tail) == 2
        assert chain_head[0] == chain_tail[0]
        # Claim keys grow along the queue and stay positive (a checkpoint's
        # -1 means unclaimed); the shared hash carries the head's.
        assert 0 < rank[chain_head[1]] < rank[chain_tail[1]]
        assert rank[chain_head[0]] == rank[chain_head[1]]
        ret.clear()
        assert bm.kv.retention == {}

    def test_clear_resets_the_window(self, seq_factory):
        """After the queue empties, a request that comes back (a preempted
        one) is claimed afresh: clearing only the pool would leave it counted
        as kept, with no claim in the pool."""
        bm = prefix_bm()
        a = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9])
        b = seq_factory([21, 22, 23, 24, 25, 26, 27, 28, 29])
        ret = WaitingRetention(bm)
        ret.set_heads([a, b])
        ret.clear()
        ret.set_heads([a])
        assert set(bm.full_prompt_chain(a)) <= set(bm.kv.retention)

    def test_fit_does_not_change(self, seq_factory):
        bm = prefix_bm()
        a = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9])
        finish(bm, a)
        free_before = bm.kv.num_free
        WaitingRetention(bm).set_heads([seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])])
        assert bm.kv.num_free == free_before
        big = seq_factory(list(range(100, 132)))  # exactly the whole pool
        assert bm.can_allocate(big) >= 0

    def test_a_loaded_duplicate_is_not_set_aside(self, seq_factory):
        """A tier load whose blocks are already indexed annotates its copies
        with `Block.update` alone (`publish_loaded_prefix`, the LMCache MP
        path): freed under a claim, they go in LRU order, not into a bucket
        behind live content."""
        bm = prefix_bm(num_blocks=8)
        prompt = list(range(1, 10))  # 2 full blocks of 4
        canonical = seq_factory(prompt)
        bm.allocate(canonical)
        bm.hash_blocks(canonical, canonical.num_tokens)
        loaded = seq_factory(prompt)
        bm.allocate(loaded)  # fresh blocks, as a load past the HBM hit gets
        assert bm.publish_loaded_prefix(loaded, start_token=0, end_token=8) == 8
        dups, canon = list(loaded.block_table[:2]), list(canonical.block_table[:2])
        assert [bm.kv.lookup(bm.kv.block(b).hash) for b in dups] == canon
        WaitingRetention(bm).set_heads([seq_factory(prompt)])
        bm.deallocate(loaded)
        bm.deallocate(canonical)
        other = seq_factory([50, 51, 52, 53, 54])
        bm.allocate(other)
        bm.hash_blocks(other, other.num_tokens)
        unclaimed = other.block_table[0]
        bm.deallocate(other)  # released last
        pos = {b: i for i, b in enumerate(spend(bm.kv))}
        assert max(pos[b] for b in dups) < pos[unclaimed] < min(pos[b] for b in canon)


class TestScheduler:
    def _sched(self, monkeypatch, on: bool):
        monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", "1" if on else "0")
        return Scheduler(
            MockConfig(
                enable_prefix_caching=True,
                kv_cache_block_size=4,
                num_kvcache_blocks=20,
                max_num_seqs=1,
                max_num_batched_tokens=256,
            )
        )

    def test_retention_follows_the_waiting_queue(self, monkeypatch, seq_factory):
        sched = self._sched(monkeypatch, on=True)
        first = seq_factory(list(range(1, 10)))
        second = seq_factory(list(range(30, 39)))
        sched.add(first)
        sched.add(second)
        batch, _ = sched.schedule()
        # Built at the top of the tick, before admission: both were waiting.
        ret = sched.waiting_retention
        assert ret._signature == (first.id, second.id)
        # mns 1: `first` runs, `second` waits; the next tick names only it.
        assert set(batch.req_ids) == {first.id}
        assert second.status == SequenceStatus.WAITING
        ret.refresh(sched.waiting)
        assert ret._signature == (second.id,)
        bm = sched.block_manager
        rank = bm.kv.retention
        assert set(rank) == set(bm._prompt_hashes(second))
        assert set(rank.values()) == {ret._window[second.id][0]}

    def test_only_waiting_requests_are_named(self, monkeypatch, seq_factory):
        """A request parked for a remote or tier load is not named: Phase 2
        passes over it, so its content is not the next to be claimed."""
        sched = self._sched(monkeypatch, on=True)
        first = seq_factory(list(range(1, 10)))
        parked = seq_factory(list(range(30, 39)))
        sched.add(first)
        sched.add(parked)
        parked.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting_retention.refresh(sched.waiting)
        assert sched.waiting_retention._signature == (first.id,)
        named = set(sched.block_manager.kv.retention)
        assert named == set(sched.block_manager.full_prompt_chain(first))

    def test_an_emptied_queue_resets_the_window(self, monkeypatch, seq_factory):
        """The scheduler's only path to `clear`: once the queue empties, a
        request that comes back is claimed afresh, its whole chain."""
        sched = self._sched(monkeypatch, on=True)
        ret = sched.waiting_retention
        a = seq_factory(list(range(1, 10)))
        b = seq_factory(list(range(30, 39)))
        ret.refresh([a, b])
        ret.refresh([])
        ret.refresh([a])
        bm = sched.block_manager
        assert set(bm.full_prompt_chain(a)) <= set(bm.kv.retention)

    def test_off_names_nothing(self, monkeypatch, seq_factory):
        sched = self._sched(monkeypatch, on=False)
        sched.add(seq_factory(list(range(1, 10))))
        sched.add(seq_factory(list(range(30, 39))))
        sched.schedule()
        assert not isinstance(sched.block_manager.kv, RetainingBlockPool)
        assert sched.waiting_retention is None

    def test_no_prefix_caching_runs_no_retention(self, monkeypatch):
        """The switch needs prefix caching: without it nothing is hashed, so
        there is nothing to claim."""
        monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", "1")
        sched = Scheduler(
            MockConfig(enable_prefix_caching=False, kv_cache_block_size=4)
        )
        assert type(sched.block_manager.kv) is BlockPool
        assert sched.waiting_retention is None

    def test_the_window_names_the_first_64_waiting(self, monkeypatch, seq_factory):
        """Only the head `_RETAIN_WAITING_DEPTH` (64) waiting requests are
        named; the 65th's prefix is not claimed."""
        sched = self._sched(monkeypatch, on=True)
        seqs = [seq_factory([1000 + 8 * i + t for t in range(5)]) for i in range(65)]
        sched.waiting_retention.refresh(seqs)
        assert sched.waiting_retention._signature == tuple(s.id for s in seqs[:64])
        named = set(sched.block_manager.kv.retention)
        bm = sched.block_manager
        assert set(bm.full_prompt_chain(seqs[63])) <= named
        assert not set(bm.full_prompt_chain(seqs[64])) & named


def test_off_runs_the_plain_pool_and_store(monkeypatch):
    """#4372 K6: with retention off the pool is `BlockPool` itself and the
    checkpoint store never reads claims, so neither pays for retention. The
    block manager does not read the switch: the scheduler decides (#4372
    review)."""
    monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", "1")
    assert type(prefix_bm(retain=False).kv) is BlockPool
    _, store = make_store(pool_cls=BlockPool)
    assert store.retaining is False
    assert type(prefix_bm().kv) is RetainingBlockPool
    assert make_store()[1].retaining is True


def claimants(ret) -> dict[float, int]:
    """Claim key -> waiting request id. Two windows draw different keys; the
    requests behind them must agree."""
    return {key: seq_id for seq_id, (key, _) in ret._window.items()}


def peek_release(pool: BlockPool) -> float | None:
    """`next_reusable_release` without setting anything aside: the first live
    unclaimed block (or dead copy) of the cached halves (0.0 if `_put_front`
    moved it there), else the first block of the highest claim once the
    claimed ones in front were set aside."""
    claim, first = pool.retention, {}
    for order in (pool._cached, pool._protected):
        for block_id, released in order.items():
            h = pool.block(block_id).hash
            if block_id in pool._free and h != -1:
                if h not in claim or pool.lookup(h) != block_id:
                    moved = order is pool._cached and (
                        pool._moved_front.get(block_id) == released
                    )
                    return 0.0 if moved else released
                first.setdefault(claim[h], released)
    for key, bucket in pool._retained.items():
        first[key] = next(iter(bucket.values()))
    return first[max(first)] if first else None


def pool_state(ret) -> tuple:
    """What a pool spends and in what order, with claims as requests."""
    pool, who = ret.kv, claimants(ret)
    return (
        {h: who[key] for h, key in pool.retention.items()},
        [
            (who[key], list(pool._retained[key].items()))
            for key in sorted(pool._retained)
        ],
        list(pool._cached.items()),
        list(pool._protected.items()),
        sorted(pool._free),
        pool.num_reusable_free,
        peek_release(pool),
    )


def check_aside(pool: BlockPool) -> None:
    """Set-aside bookkeeping: every bucket in set-aside order under its hash's
    claim, each block the copy indexed, and the number and hash maps naming
    exactly the set-aside blocks."""
    key_of, no_of = pool._retained_rank_of, pool._aside_no
    for key, bucket in pool._retained.items():
        assert bucket
        numbers = [no_of[b] for b in bucket]
        assert numbers == sorted(numbers)
        for b in bucket:
            assert key_of[b] == key == pool.retention[pool.block(b).hash]
            assert pool.lookup(pool.block(b).hash) == b
            assert (
                b in pool._free and b not in pool._cached and b not in pool._protected
            )
    listed = [b for ids in pool._aside_of_hash.values() for b in ids]
    assert sorted(listed) == sorted(key_of) == sorted(no_of)
    for h, ids in pool._aside_of_hash.items():
        assert [pool.block(b).hash for b in ids] == [h]


class TestIncrementalRetention:
    """`WaitingRetention.set_heads` moves only the claims of the requests that
    entered, left or moved (#4372 review), and must leave the pool exactly
    where a rebuild from scratch would."""

    def test_a_slide_sends_only_the_leaver_and_the_arrival(self, seq_factory):
        bm = prefix_bm()
        ret = WaitingRetention(bm)
        seqs = [seq_factory([10 * i + t for t in range(9)]) for i in range(1, 5)]
        ret.set_heads(seqs[:3])
        sent = []
        bm.kv.update_retention = lambda changed: sent.append(dict(changed))
        ret.set_heads(seqs[1:])
        (changed,) = sent
        key = ret._window[seqs[3].id][0]
        assert key > ret._window[seqs[2].id][0]
        leaver, arrival = bm.full_prompt_chain(seqs[0]), bm.full_prompt_chain(seqs[3])
        assert changed == {**dict.fromkeys(leaver), **dict.fromkeys(arrival, key)}

    # A subnormal key step runs gaps out within a few splits: the fallback.
    @pytest.mark.parametrize(
        "policy,seed,step",
        [
            ("lru", 0, 1024.0),
            ("slru", 1, 1024.0),
            ("lru", 2, 2.0**-1066),
            ("slru", 3, 2.0**-1066),
        ],
    )
    def test_incremental_matches_full_rebuild(
        self, policy, seed, step, monkeypatch, seq_factory
    ):
        """Two managers in lockstep, one rebuilt from scratch on every call:
        queue churn (arrivals, admissions, preemption to the front, aborts,
        reorders, windows past and short of 64, shared and repeated prompts)
        interleaved with pool ops; after every op the same blocks are handed
        out, set aside under the same requests in the same order, and the
        cached halves are in the same order."""
        from atom.model_engine import block_pool, queue_retention

        clock = [0.0]
        monkeypatch.setattr(block_pool, "monotonic", lambda: clock[0])
        monkeypatch.setattr(queue_retention, "_RETAIN_KEY_STEP", step)
        monkeypatch.setenv("ATOM_PREFIX_CACHE_POLICY", policy)
        rng = random.Random(seed)
        inc, full = (WaitingRetention(prefix_bm(num_blocks=48)) for _ in range(2))
        pools = (inc.kv, full.kv)
        for pool in pools:
            pool.stamp_release = True
        seen: Counter = Counter()
        rebuild = inc._rebuild

        def counted_rebuild(heads):
            seen["rebuilds"] += 1
            rebuild(heads)

        inc._rebuild = counted_rebuild

        families = [[rng.randrange(3, 999) for _ in range(24)] for _ in range(4)]
        prompts: list[list[int]] = []
        made: list = []
        queue: list = []
        running: list = []
        live: list[int] = []  # one entry per share both pools hand out
        window = 16

        def arrive():
            if prompts and rng.random() < 0.15:
                tokens = rng.choice(prompts)  # the same prompt again
            else:
                tokens = rng.choice(families)[: 4 * rng.randrange(7)]
                tokens = tokens + [
                    rng.randrange(1000, 10**6) for _ in range(rng.randrange(1, 14))
                ]
            prompts.append(tokens)
            seq = seq_factory(tokens)
            made.append(seq)
            queue.append(seq)

        def sync():
            heads = queue[:window]
            if not heads:
                inc.clear()
                full.clear()
                return
            pool, who = inc.kv, claimants(inc)
            aside = dict(pool._retained_rank_of)
            named = {h: who[k] for h, k in pool.retention.items()}
            had = bool(inc._window)
            stay = any(seq.id in inc._window for seq in heads)
            rebuilds = seen["rebuilds"]
            inc.set_heads(heads)
            full._rebuild(heads)
            if seen["rebuilds"] > rebuilds and had:
                seen["fallback_gap" if stay else "fallback_none_kept"] += 1
            after = pool._retained_rank_of
            seen["rebucketed"] += sum(
                b in after and after[b] != k for b, k in aside.items()
            )
            seen["handed_back"] += sum(b not in after for b in aside)
            who = claimants(inc)
            seen["shared"] += len(inc._more)
            seen["handoff"] += sum(
                h in pool.retention and who[pool.retention[h]] != r
                for h, r in named.items()
            )

        def chain_of_any():
            return inc.bm.full_prompt_chain(rng.choice(made)) if made else []

        def same(name, *args):
            """Run one pool op on both; they must answer alike."""
            a, b = (getattr(pool, name)(*args) for pool in pools)
            a, b = (getattr(x, "block_id", x) for x in (a, b))  # a Block: its id
            assert a == b, (name, args)
            return a

        for _ in range(4):
            arrive()
        sync()
        for op in range(2500):
            clock[0] += 1.0
            r = rng.random()
            if r < 0.12:
                for _ in range(rng.randrange(1, 5)):
                    arrive()
                sync()
            elif r < 0.20:
                for _ in range(min(len(queue), rng.randrange(1, 3))):
                    running.append(queue.pop(0))
                sync()
            elif r < 0.24 and running:  # preempted: back to the front
                queue.insert(0, running.pop(rng.randrange(len(running))))
                sync()
            elif r < 0.28 and queue:  # aborted from anywhere
                queue.pop(rng.randrange(len(queue)))
                sync()
            elif r < 0.34 and queue:
                cut = rng.randrange(1, len(queue) + 1)
                part = queue[:cut]
                how = rng.randrange(3)
                if how == 0:
                    rng.shuffle(part)
                elif how == 1:  # shortest first (#4335)
                    part.sort(key=lambda seq: seq.num_prompt_tokens)
                else:  # one request jumps to just behind the head
                    part.insert(min(1, len(part) - 1), part.pop())
                queue[:cut] = part
                sync()
            elif r < 0.36:
                window = rng.choice([1, 2, 5, 16, 64, 80])
                sync()
            elif r < 0.37:
                same("clear_index")
            elif r < 0.55:
                if live and rng.random() < 0.2:  # a held block takes new content
                    block_id = rng.choice(live)
                elif inc.kv.num_free:
                    block_id = same("pop")
                    same("allocate", block_id)
                    live.append(block_id)
                else:
                    continue
                chain = chain_of_any()
                h = rng.choice(chain) if chain else rng.randrange(1, 10**9)
                same("publish", block_id, h, toks(h % 1000))
            elif r < 0.70 and live:
                block_id = live.pop(rng.randrange(len(live)))
                same("free", block_id)
            elif r < 0.76 and live:
                ids = list(dict.fromkeys(rng.sample(live, min(len(live), 4))))
                for block_id in ids:
                    live.remove(block_id)
                same("free_many", ids)
            elif r < 0.84:
                chain = chain_of_any()
                hits = []
                for h in chain:
                    block_id = same("lookup", h)
                    if block_id < 0:
                        break
                    hits.append(block_id)
                if not hits:
                    continue
                if rng.random() < 0.5:
                    same("claim_many", hits)
                else:
                    for block_id in hits:
                        same("claim", block_id)
                live.extend(hits)
            elif r < 0.92:
                peeked = peek_release(inc.kv)
                assert same("next_reusable_release") == peeked
            else:
                keys = [pool.next_reusable_rank() for pool in pools]
                a, b = (
                    k if k is None else claimants(ret)[k]
                    for ret, k in zip((inc, full), keys)
                )
                assert a == b
            for pool in pools:
                check_aside(pool)
            assert pool_state(inc) == pool_state(full), (op, seed)
        # Every free block is still handed out exactly once.
        while inc.kv.num_free:
            block_id = same("pop")
            same("allocate", block_id)
            assert block_id not in live
        paths = ["rebucketed", "handed_back", "fallback_none_kept", "shared", "handoff"]
        if step < 1:  # a real step's gaps outlast any test
            paths.append("fallback_gap")
        assert all(seen[path] for path in paths), dict(seen)


def test_a_connectors_pool_runs_no_retention(monkeypatch, caplog):
    """A connector that supplies its own pool (UMBP) gets no retention: the
    pool orders no claims, so the scheduler builds no window and says so."""
    import types

    import atom.utils.forward_context as fc

    pools = []

    def make_block_pool(config, num_blocks, **kw):
        pools.append(BlockPool(num_blocks, **kw))
        return pools[-1]

    stub = types.SimpleNamespace(
        is_offload=False,
        make_block_pool=make_block_pool,
        blocked_head_walk=None,
        supports_pd_admission=False,
    )
    monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: stub)
    monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", "1")
    sched = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
    assert sched.block_manager.kv is pools[0]
    assert sched.waiting_retention is None
    assert "orders no claims" in caplog.text


def test_a_rapidserve_decode_engine_runs_no_retention(monkeypatch, caplog):
    """It admits through `allocate_waiting`, which never refreshes the window:
    a plain pool (so the PAGE store keeps main's victims), no window, and a
    warning."""
    from atom.model_engine.scheduler import DecodeScheduler

    monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", "1")
    sched = DecodeScheduler(
        MockConfig(enable_prefix_caching=True, enable_rapidserve=True),
        disagg_cu_shm_name="",
    )
    assert type(sched.block_manager.kv) is BlockPool
    assert sched.waiting_retention is None
    assert "DecodeScheduler admits outside the scheduling pass" in caplog.text


def test_slru_sets_a_claimed_protected_block_aside():
    """Under SLRU a reused block is freed into the protected half; claimed,
    it is set aside there too, and unclaimed content of both halves goes
    first."""
    pool = RetainingBlockPool(num_blocks=3, cache_policy="slru")
    reused = cached_block(pool, 11)
    pool.claim(reused)  # a hit: freed again into the protected half
    pool.free(reused)
    assert reused in pool._protected
    cached_block(pool, 12)
    cached_block(pool, 14)
    pool.set_retention({11: 0, 14: 1})
    # 12 goes first; 14 and 11 are set aside, and the later claim (14) goes
    # before the earlier one, wherever each was set aside.
    assert drain(pool) == [12, 14, 11]
