# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""`UmbpBlockPool`: private blocks first, cold content demoted into the part
UMBP manages (atom/kv_transfer/pool/umbp/pool.py)."""

import test_umbp_l1_pool as umbp_tests
from test_umbp_l1_pool import make_pool, settle, toks

from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.pool import (
    UmbpBlockPool,
    make_umbp_block_pool,
    split_point,
)
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    PageUnitCheckpointStore,
)

# The L1 service fixture, the Python model and then the real one.
l1 = umbp_tests.l1


def make_split(
    client,
    name,
    private_blocks,
    shared_blocks,
    evicted=None,
    placement="private",
    reserve_null_block=False,
):
    """A pool built the way `make_umbp_block_pool` builds one."""
    original = umbp_pool.make_umbp_l1_pool

    def l1_pool(config, settings, num_blocks, **kwargs):
        return make_pool(client, name, num_blocks, **kwargs)

    umbp_pool.make_umbp_l1_pool = l1_pool
    settings = UmbpPoolSettings(
        address="unix:///unused",
        share_ratio=shared_blocks / (private_blocks + shared_blocks),
        placement=placement,
    )
    try:
        return make_umbp_block_pool(
            None,
            settings,
            private_blocks + shared_blocks,
            on_evict=None if evicted is None else evicted.append,
            reserve_null_block=reserve_null_block,
        )
    finally:
        umbp_pool.make_umbp_l1_pool = original


def fill(pool, h):
    """Compute content `h` into a fresh block and release it, still indexed."""
    block_id = pool.pop()
    pool.allocate(block_id)
    pool.publish(block_id, h, toks(h))
    pool.free(block_id)
    return block_id


def test_split_point_rounds_the_shared_part():
    assert split_point(100, 0.3) == 70
    assert split_point(100, 1.0) == 0
    assert split_point(7, 0.5) == 3  # round(3.5) = 4 shared


def test_private_blocks_come_first(l1):
    pool = make_split(l1, "a", 3, 2)
    assert isinstance(pool, UmbpBlockPool)
    taken = []
    for _ in range(3):
        taken.append(pool.pop())
        pool.allocate(taken[-1])
    assert taken == [0, 1, 2]
    # Every private block held: fresh content goes to the shared part.
    block_id = pool.pop()
    assert block_id >= 3
    pool.allocate(block_id)
    assert pool.is_used(block_id) and pool.num_used == 4


def test_cold_private_content_is_demoted_not_dropped(l1):
    evicted = []
    pool = make_split(l1, "a", 2, 2, evicted)
    fill(pool, 11)
    fill(pool, 12)
    # Both private blocks hold cached content: the next one evicts 11 (LRU).
    block_id = pool.pop()
    pool.allocate(block_id)
    copies = pool.take_block_copies()
    assert len(copies) == 1
    src, dst = copies[0]
    assert src == block_id and dst >= 2
    # Not yet visible: the copy has not run. The hash did not leave the pool.
    assert pool.lookup(11) == -1
    assert evicted == []
    pool.settle()
    assert pool.lookup(11) == dst
    assert pool.blocks_demoted == 1


def test_nothing_is_published_before_its_batch_was_taken(l1):
    pool = make_split(l1, "a", 1, 2)
    fill(pool, 11)
    pool.allocate(pool.pop())  # demotes 11
    pool.settle()  # no batch took the copy yet
    assert pool.lookup(11) == -1
    pool.take_block_copies()
    pool.settle()
    assert pool.lookup(11) >= 1


def test_content_already_shared_is_not_copied_again(l1):
    pool = make_split(l1, "a", 1, 2)
    fill(pool, 11)
    newer = pool.pop()
    pool.allocate(newer)  # demotes 11
    pool.take_block_copies()
    pool.settle()
    shared_id = pool.lookup(11)
    pool.free(newer)
    # Computed privately again, then evicted again: the shared copy stays.
    block_id = pool.pop()
    assert block_id == 0
    pool.allocate(block_id)
    pool.publish(block_id, 11, toks(11))
    pool.free(block_id)
    assert pool.lookup(11) == 0  # the private copy wins a lookup
    pool.allocate(pool.pop())
    assert pool.take_block_copies() == ()
    assert pool.lookup(11) == shared_id


def test_a_full_shared_part_drops_the_demotion(l1):
    evicted = []
    pool = make_split(l1, "a", 1, 1, evicted)
    held = pool.pop()
    assert held == 0
    pool.allocate(held)
    shared_held = pool.pop()
    pool.allocate(shared_held)  # the only shared block, held
    pool.publish(held, 11, toks(11))
    pool.free(held)
    pool.allocate(pool.pop())  # evicts 11 with nowhere to keep it
    assert pool.take_block_copies() == ()
    assert pool.demotions_dropped == 1
    assert evicted == [11]


def test_another_rank_fetches_demoted_content(l1):
    a = make_split(l1, "a", 1, 2)
    b = make_pool(l1, "b", 4)
    fill(a, 11)
    a.allocate(a.pop())
    a.take_block_copies()
    a.settle()
    settle(a.umbp)  # the device ran the batch that carried the copy
    assert b.fetch([11], lambda i: toks(11)) == 1
    assert b.lookup(11) != -1


def test_private_content_is_not_visible_to_other_ranks(l1):
    a = make_split(l1, "a", 2, 2)
    b = make_pool(l1, "b", 4)
    fill(a, 11)  # private, never demoted
    settle(a.umbp)
    assert b.fetch([11], lambda i: toks(11)) == 0


def test_stats_carry_the_whole_pools_figures_under_the_usual_names(l1):
    pool = make_split(l1, "a", 3, 2)
    fill(pool, 11)
    stats = pool.eviction_stats()
    for key in ("blocks_total", "blocks_used", "blocks_free", "blocks_indexed"):
        assert key in stats
    assert stats["blocks_total"] == 5
    assert stats["blocks_indexed"] == 1
    assert stats["private_blocks_total"] == 3 and stats["umbp_blocks_total"] == 2


def test_count_used_counts_held_blocks_of_both_parts(l1):
    pool = make_split(l1, "a", 3, 3)
    held = []
    for _ in range(5):  # three private blocks, then two of the shared part
        held.append(pool.pop())
        pool.allocate(held[-1])
    assert [b >= pool.offset for b in held] == [False] * 3 + [True] * 2
    pool.free(held[1])
    pool.free(held[4])
    ids = held + [5]  # block 5 was never taken
    assert pool.count_used(ids, len(ids)) == 3
    # Only the first `n` are looked at.
    assert pool.count_used(ids, 2) == 1
    assert pool.count_used(ids, 0) == 0
    for n in range(len(ids) + 1):
        assert pool.count_used(ids, n) == sum(pool.is_used(b) for b in ids[:n])


def test_count_used_at_a_share_ratio_of_one(l1):
    pool = make_split(l1, "a", 0, 4)
    held = [pool.pop() for _ in range(3)]
    for block_id in held:
        pool.allocate(block_id)
    pool.free(held[0])
    assert pool.count_used(held, 3) == 2
    assert pool.count_used(held, 1) == 0


def test_a_share_ratio_of_one_sends_every_call_to_umbp(l1):
    pool = make_split(l1, "a", 0, 4)
    assert pool.offset == 0 and pool.private.num_blocks == 0
    block_id = fill(pool, 11)
    assert pool.lookup(11) == block_id
    assert pool.umbp.lookup(11) == block_id  # no private part to route around
    # Nothing to demote from: allocating never records a copy.
    pool.allocate(pool.pop())
    assert pool.take_block_copies() == ()


def test_shared_first_puts_fresh_content_where_other_ranks_see_it(l1):
    a = make_split(l1, "a", 2, 2, placement="shared")
    b = make_pool(l1, "b", 4)
    block_id = fill(a, 11)
    assert block_id >= 2  # the UMBP part
    settle(a.umbp)
    assert b.fetch([11], lambda i: toks(11)) == 1


def test_shared_first_keeps_reclaimed_content_privately(l1):
    evicted = []
    pool = make_split(l1, "a", 2, 2, evicted, placement="shared")
    fill(pool, 11)
    fill(pool, 12)
    # The UMBP part is full of cached content: the next grant reclaims 11.
    block_id = pool.pop()
    assert block_id >= 2
    pool.allocate(block_id)
    copies = pool.take_block_copies()
    assert len(copies) == 1
    src, dst = copies[0]
    assert src >= 2 and dst < 2
    assert evicted == []  # moved, not lost
    pool.settle()
    assert pool.lookup(11) == dst
    assert pool.blocks_kept == 1
    # Private content never moves back: allocating private blocks demotes nothing.
    assert pool.blocks_demoted == 0


def test_write_through_copies_each_published_private_block_into_umbp(l1):
    evicted = []
    a = make_split(l1, "a", 2, 4, evicted, placement="write_through")
    b = make_pool(l1, "b", 4)
    block_id = fill(a, 11)
    assert block_id < 2  # the private part first
    copies = a.take_block_copies()
    assert len(copies) == 1 and copies[0][0] == block_id and copies[0][1] >= 2
    a.settle()
    assert a.lookup(11) == block_id  # the private copy serves this rank
    assert a.umbp.lookup(11) == copies[0][1] - 2
    settle(a.umbp)
    assert b.fetch([11], lambda i: toks(11)) == 1  # and other ranks load it
    # Losing the private block moves nothing and reports no eviction.
    fill(a, 12)
    a.take_block_copies()
    a.settle()
    a.allocate(a.pop())  # private part full: evicts 11 (LRU) without a copy
    assert a.take_block_copies() == ()
    assert evicted == [] and a.lookup(11) >= 2


def test_a_move_issued_before_a_clear_publishes_nothing(l1):
    pool = make_split(l1, "a", 1, 2)
    fill(pool, 11)
    pool.allocate(pool.pop())  # demotes 11
    assert len(pool.take_block_copies()) == 1
    pool.clear_index()  # a weight update while the batch runs
    pool.settle()
    assert pool.lookup(11) == -1 and pool.umbp.lookup(11) == -1


def test_at_a_share_ratio_of_one_umbp_holds_the_null_block(l1):
    """Paged state checkpoints reserve block 0 as the null page. With no
    private part UMBP's part holds its slot 0 for good, and the raw units of
    the checkpoint images come from that part."""
    pool = make_split(l1, "null", 0, 8, reserve_null_block=True)
    assert pool.offset == 0 and pool.private.num_blocks == 0
    assert pool.umbp._null_slot and pool.umbp._raw_units
    assert pool.num_usable_blocks == pool.num_free == 7
    units = pool.reserve_units(5, ("state-checkpoint", 0))
    assert sorted(units) == [1, 2, 3, 4, 5]
    pool.release_units(units, ("state-checkpoint", 0))
    taken = []
    for _ in range(7):
        taken.append(pool.pop())
        pool.allocate(taken[-1])
    assert 0 not in taken


def test_with_a_private_part_the_private_block_0_is_the_null_page(l1):
    pool = make_split(l1, "null-private", 2, 6, reserve_null_block=True)
    assert not pool.umbp._null_slot and pool.umbp._raw_units
    assert pool.num_usable_blocks == 7
    # Private first, then the UMBP part once the private one has no room.
    assert pool.reserve_units(1, "first") == [1]
    units = pool.reserve_units(3, "second")
    assert all(u >= 2 for u in units)
    pool.release_units(units, "second")
    pool.release_units([1], "first")
    assert pool.num_used == 0


class _ShortGrant:
    """A client whose `allocate` grants nothing, as MORI's does when every free
    slot stays pinned past its wait: it answers OK with fewer slots than
    `min_count`."""

    def __init__(self, client):
        self._client = client

    def __getattr__(self, name):
        return getattr(self._client, name)

    def allocate(self, pool_id, count, min_count):
        return [], []


def test_a_short_umbp_grant_drops_the_demotion(l1):
    evicted = []
    pool = make_split(l1, "a", 1, 2, evicted)
    fill(pool, 11)
    pool.umbp._client = _ShortGrant(pool.umbp._client)
    pool.allocate(pool.pop())  # evicts 11; UMBP grants no block to keep it in
    assert pool.take_block_copies() == ()
    assert pool.demotions_dropped == 1 and pool.blocks_demoted == 0
    assert evicted == [11]


def test_a_short_umbp_grant_drops_the_write_through_copy(l1):
    pool = make_split(l1, "a", 2, 2, placement="write_through")
    pool.umbp._client = _ShortGrant(pool.umbp._client)
    block_id = fill(pool, 11)
    assert pool.take_block_copies() == ()
    assert pool.demotions_dropped == 1 and pool.blocks_written_through == 0
    assert pool.lookup(11) == block_id  # still served from the private part


def test_page_checkpoints_compete_with_the_cached_blocks_of_both_parts(l1):
    """Both parts keep release times once the checkpoint store asks: an image
    stored after the cached block was released is the warmer of the two, so
    past the vacant blocks the cached block goes first."""
    pool = make_split(l1, "a", 8, 2)
    store = PageUnitCheckpointStore(
        pool, PagedStateCheckpointSpec(10, 25, "layout-v1", image_bytes=25)
    )
    fill(pool, 11)
    assert pool.private.stamp_release and pool.umbp.stamp_release
    assert pool.next_reusable_release() is not None
    assert store.begin_store(101, src_slot=0) is not None
    store.complete_inflight()
    for _ in range(4):  # the private vacant blocks; the 2 UMBP-managed ones stay
        pool.allocate(pool.pop())
    assert pool.num_free - pool.num_reusable_free == 2

    assert store.ensure_free_units(3)  # 2 vacant < 3 <= 3 free: the LRU check runs
    assert store.evictions == 0 and store.contains(101)
