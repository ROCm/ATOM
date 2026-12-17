# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Where a lazy demotion's blocks go back on HBM's free list
(`BlockPool.free(coldest=True)`, `BlockPool.set_fifo_return`).

A demotion takes the coldest keyed blocks off the head of the free list,
stores them and frees them back `coldest`. Each finished demotion used to go
to the head, ahead of every demotion that finished before it: the first
demoted -- the coldest content -- was evicted last of them (M3.1 C128 DCP4
tier check: two of eight probes outlived a 1.2x-HBM flood in HBM). With FIFO
return they queue in the order they came back.
"""

import array

import pytest

from atom.model_engine.block_pool import BlockPool


def _cached_pool(n: int, policy: str = "lru") -> BlockPool:
    """`n` blocks, all free with content (hash 100 + id), released in id order."""
    pool = BlockPool(num_blocks=n, cache_policy=policy)
    for block_id in range(n):
        pool.allocate(block_id)
        pool.publish(block_id, 100 + block_id, array.array("i", [block_id]))
    for block_id in range(n):
        pool.free(block_id)
    return pool


def _demote(pool: BlockPool, block_ids: list[int], fifo: bool) -> None:
    """What a demotion does to its blocks: claim, then free them `coldest` in
    the order `LazyOffloadScheduler._end_demotion` uses."""
    for block_id in block_ids:
        pool.claim_unreused(block_id)
    for block_id in block_ids if fifo else reversed(block_ids):
        pool.free(block_id, coldest=True)


def _evict_order(pool: BlockPool, n: int) -> list[int]:
    return [pool.pop() for _ in range(n)]


@pytest.mark.parametrize("fifo", [False, True])
def test_demotions_come_back_in_finish_order_only_with_fifo(fifo):
    pool = _cached_pool(8)
    pool.set_fifo_return(fifo)
    first, second = [0, 1], [2, 3]  # the coldest four, demoted in two batches
    _demote(pool, first, fifo)
    _demote(pool, second, fifo)
    assert list(pool.next_evicted(8))[:4] == _evict_order(pool, 4)
    expected = first + second if fifo else second + first
    pool2 = _cached_pool(8)
    pool2.set_fifo_return(fifo)
    _demote(pool2, first, fifo)
    _demote(pool2, second, fifo)
    assert _evict_order(pool2, 6) == expected + [4, 5]


def test_fifo_return_counts_and_index_follow_the_returned_queue():
    pool = _cached_pool(6)
    pool.set_fifo_return(True)
    _demote(pool, [0, 1, 2], fifo=True)
    assert pool.num_free == 6 and pool.num_reusable_free == 6
    assert pool.next_reusable_release() == 0.0
    # A prefix hit on a returned block takes it off the queue.
    pool.claim(1)
    assert list(pool.next_evicted(6)) == [0, 2, 3, 4, 5]
    pool.free(1)  # an ordinary release: the tail of `_cached`
    assert _evict_order(pool, 6) == [0, 2, 3, 4, 5, 1]
    assert pool.num_free == 0 and pool.num_reusable_free == 0


def test_clear_index_and_turning_fifo_off_keep_the_pool_consistent():
    pool = _cached_pool(6)
    pool.set_fifo_return(True)
    _demote(pool, [0, 1], fifo=True)
    pool.set_fifo_return(False)  # the returned queue, in order, at the head
    assert not pool.fifo_return
    assert _evict_order(pool, 3) == [0, 1, 2]
    pool = _cached_pool(4)
    pool.set_fifo_return(True)
    _demote(pool, [0, 1], fifo=True)
    pool.clear_index()
    assert pool.num_reusable_free == 0 and pool.num_free == 4
    assert sorted(_evict_order(pool, 4)) == [0, 1, 2, 3]


def test_slru_protected_blocks_keep_the_head_of_their_queue():
    pool = _cached_pool(6, policy="slru")
    pool.set_fifo_return(True)
    pool.claim(4)  # reused: protected on release
    pool.free(4)
    pool.claim_unreused(4)
    pool.free(4, coldest=True)
    _demote(pool, [0, 1], fifo=True)
    # Probationary returns first, then the rest of probation, then protection.
    assert _evict_order(pool, 6) == [0, 1, 2, 3, 5, 4]


def test_without_fifo_return_coldest_frees_are_unchanged():
    pool = _cached_pool(5)
    assert not pool.fifo_return
    _demote(pool, [0, 1], fifo=False)
    _demote(pool, [2], fifo=False)
    assert _evict_order(pool, 5) == [2, 0, 1, 3, 4]
