# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Queue-aware eviction (`ATOM_SCHED_RETAIN_WAITING_PREFIX`).

Under FIFO admission, plain LRU spends the waiting head's prefix first: it was
released longest ago. Retention reorders eviction so content no waiting request
names goes first, then the named content from the back of the queue forward.
These tests pin the order, that nothing is pinned (fit and free counts are
unchanged), and that the free-list bookkeeping stays exact.
"""

import array
import random

import pytest
from conftest import MockConfig
from test_state_checkpoint import TestPromptEndAnchorTemplateMargin as _GridBase

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    PageUnitCheckpointStore,
)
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


class TestPoolOrder:
    def test_off_is_plain_lru(self):
        pool = BlockPool(num_blocks=4)
        for h in (11, 12, 13, 14):
            cached_block(pool, h)
        pool.set_retention({})
        assert drain(pool) == [11, 12, 13, 14]

    def test_unnamed_content_goes_before_named(self):
        pool = BlockPool(num_blocks=4)
        for h in (11, 12, 13, 14):
            cached_block(pool, h)
        # 11 and 12 are the oldest, and the queue head needs them.
        pool.set_retention({11: 0, 12: 0})
        assert drain(pool) == [13, 14, 11, 12]

    def test_back_of_the_queue_loses_first_lru_within_a_rank(self):
        pool = BlockPool(num_blocks=6)
        for h in (11, 12, 21, 22, 31, 32):
            cached_block(pool, h)
        pool.set_retention({11: 0, 12: 0, 21: 2, 22: 2, 31: 1, 32: 1})
        assert drain(pool) == [21, 22, 31, 32, 11, 12]

    @pytest.mark.parametrize("many", [False, True])
    def test_a_block_freed_under_a_named_hash_is_set_aside_at_once(self, many):
        pool = BlockPool(num_blocks=3)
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

    def test_rerank_and_release(self):
        pool = BlockPool(num_blocks=4)
        for h in (11, 12, 13, 14):
            cached_block(pool, h)
        pool.set_retention({11: 0, 12: 1})
        # Eviction walks past 11 and 12 (set aside) and spends 13.
        first = pool.pop()
        assert pool.block(first).hash == 13
        pool.allocate(first)
        # 12 now heads the queue and 11 left it without claiming: 11 goes back
        # to the front of the cached half, the coldest content there is.
        pool.set_retention({12: 0})
        assert drain(pool) == [11, 14, 12]

    @pytest.mark.parametrize("many", [False, True])
    def test_claim_takes_a_set_aside_block_off_the_free_list(self, many):
        pool = BlockPool(num_blocks=3)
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
        pool = BlockPool(num_blocks=3)
        pool.stamp_release = True
        for h in (11, 12, 13):
            cached_block(pool, h)  # released at 1, 2, 3
        pool.set_retention({11: 0, 12: 1})
        assert pool.next_reusable_release() == 3.0  # 11 and 12 set aside
        assert pool.num_reusable_free == 3
        pool.allocate(pool.pop())  # spends 13
        assert pool.next_reusable_release() == 2.0  # the back of the queue
        pool.set_retention({11: 0})  # 12's claimant left: front of the cached half
        assert pool.next_reusable_release() == 2.0
        assert drain(pool) == [12, 11]
        assert pool.next_reusable_release() is None

    def test_set_aside_and_handed_back_blocks_keep_their_release_time(
        self, monkeypatch
    ):
        from atom.model_engine import block_pool

        clock = iter(range(1, 100))
        monkeypatch.setattr(block_pool, "monotonic", lambda: float(next(clock)))
        pool = BlockPool(num_blocks=3)
        pool.stamp_release = True
        cached_block(pool, 11)  # released at 1 into the cached half
        pool.set_retention({11: 0, 12: 0})
        cached_block(pool, 12)  # released at 2 straight into the bucket
        cached_block(pool, 13)  # released at 3, behind 11
        pool.allocate(pool.pop())  # sets 11's block aside, spends 13's
        pool.set_retention(None)  # both back to the front of the cached half
        times = []
        while pool.num_free:
            times.append(pool.next_reusable_release())
            pool.allocate(pool.pop())
        assert sorted(times) == [1.0, 2.0]

    def test_clear_index_empties_the_buckets(self):
        pool = BlockPool(num_blocks=2)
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
        pool = BlockPool(num_blocks=40, cache_policy=policy)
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


def make_store(num_units=12, unit_bytes=10, slot_bytes=25):
    pool = BlockPool(num_units)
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


def prefix_bm(num_blocks=8):
    return BlockManager(
        MockConfig(
            enable_prefix_caching=True,
            kv_cache_block_size=4,
            num_kvcache_blocks=num_blocks,
        )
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
                assert bm.set_waiting_retention([a_next, b_next]) > 0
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
        bm.set_waiting_retention([head, tail])
        rank = bm.kv.retention
        chain_head = bm._prompt_hashes(head)
        chain_tail = bm._prompt_hashes(tail)
        assert len(chain_head) == 2 and len(chain_tail) == 2
        assert chain_head[0] == chain_tail[0]
        assert rank[chain_head[0]] == 0
        assert rank[chain_head[1]] == 0
        assert rank[chain_tail[1]] == 1
        bm.clear_waiting_retention()
        assert bm.kv.retention == {}

    def test_fit_does_not_change(self, seq_factory):
        bm = prefix_bm()
        a = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9])
        finish(bm, a)
        free_before = bm.kv.num_free
        bm.set_waiting_retention([seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])])
        assert bm.kv.num_free == free_before
        big = seq_factory(list(range(100, 132)))  # exactly the whole pool
        assert bm.can_allocate(big) >= 0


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
        assert sched._retain_signature == (first.id, second.id)
        # mns 1: `first` runs, `second` waits; the next tick names only it.
        assert set(batch.req_ids) == {first.id}
        assert second.status == SequenceStatus.WAITING
        sched._refresh_waiting_retention()
        assert sched._retain_signature == (second.id,)
        rank = sched.block_manager.kv.retention
        assert set(rank) == set(sched.block_manager._prompt_hashes(second))
        assert set(rank.values()) == {0}

    def test_off_names_nothing(self, monkeypatch, seq_factory):
        sched = self._sched(monkeypatch, on=False)
        sched.add(seq_factory(list(range(1, 10))))
        sched.add(seq_factory(list(range(30, 39))))
        sched.schedule()
        assert sched.block_manager.kv.retention == {}
        assert sched._retain_signature == ()


class TestAnchorOnTierChunk:
    """`ATOM_SCHED_ANCHOR_TIER_CHUNK`: the prompt-end anchor on the tier's grid.

    The LMCache MP native-state tier stores a boundary only on its chunk grid,
    so an anchor between grid points never reaches the CPU tier.
    """

    def test_the_anchor_floors_to_the_tier_chunk(self):
        from test_state_checkpoint import (
            PROMPT,
            demand_config,
            make_block_manager,
            run_prompt_on_the_ladder,
        )
        from test_state_checkpoint import stateful_seq as sseq

        plain = make_block_manager(demand_config())
        first = sseq(PROMPT)
        run_prompt_on_the_ladder(plain, first)
        assert first.checkpoint_end_pos == 36  # 9 hash blocks of 4

        aligned = make_block_manager(demand_config())
        assert aligned.align_anchor_to_tier_chunk(8)
        second = sseq(PROMPT)
        run_prompt_on_the_ladder(aligned, second)
        assert second.checkpoint_end_pos == 32
        # and the next turn resumes from it
        third = sseq(PROMPT)
        assert aligned.can_allocate(third) == 8

    def test_only_a_coarser_multiple_of_the_hash_block_counts(self):
        from test_state_checkpoint import demand_config, make_block_manager

        bm = make_block_manager(demand_config())
        for chunk in (0, 4, 6, 2):
            assert not bm.align_anchor_to_tier_chunk(chunk)
        assert bm._anchor_chunk_tokens == 0

    def test_the_scheduler_takes_the_offload_connectors_chunk(self, monkeypatch):
        import types

        import atom.utils.forward_context as fc

        stub = types.SimpleNamespace(
            is_offload=True, chunk_size=8, make_block_pool=lambda *a, **k: None
        )
        monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: stub)
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        on = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert on.block_manager._anchor_chunk_tokens == 8
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "0")
        off = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert off.block_manager._anchor_chunk_tokens == 0


def test_the_scheduler_reads_the_chunk_behind_the_offload_shell(monkeypatch):
    """The offload shells report the base's `chunk_size = 0`; the tier's chunk
    is on the implementation behind `_impl` (an 11-26 run had the switch on
    and no anchor floored because of it)."""
    import types

    import atom.utils.forward_context as fc
    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
    from atom.kv_transfer.offload.mp.connector import LMCacheMPConnectorScheduler

    for cls in (LMCacheOffloadConnectorScheduler, LMCacheMPConnectorScheduler):

        def shell(config, cls=cls):  # the real shell, its implementation stubbed
            obj = cls.__new__(cls)
            obj._impl = types.SimpleNamespace(
                chunk_size=8, make_block_pool=lambda *a, **k: None
            )
            obj.bind_block_manager = lambda bm: None  # `_impl` is already set
            return obj

        assert shell(None).chunk_size == 0
        monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: shell(config))
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        on = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert on.block_manager._anchor_chunk_tokens == 8, cls.__name__


class TestTierChunkFloorsTheDemandToo(_GridBase):
    """Main's grid contract (two forwards a turn, no demand cut above a
    floored anchor) with the floor from `ATOM_SCHED_ANCHOR_TIER_CHUNK`
    instead of the joint load."""

    def _grid_bm(self, interval=-1):
        self._monkeypatch.setenv("ATOM_STATE_CHECKPOINT_DEMAND", "1")
        bm = self._bm(interval=interval)
        assert bm._joint_chunk_tokens == 0
        assert bm.align_anchor_to_tier_chunk(self.CHUNK)
        return bm


for _name in [n for n in vars(_GridBase) if n.startswith("test_")]:
    if _name not in (
        "test_the_next_turn_cuts_no_demand_above_the_floored_anchor",
        "test_a_conversation_takes_two_forwards_a_turn",
        "test_the_next_turn_resumes_under_one_chunk_below_the_prompt_end",
    ):
        setattr(TestTierChunkFloorsTheDemandToo, _name, None)
