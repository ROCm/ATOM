# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`BlockPool.dedupe` on the queue-aware pool (`RetainingBlockPool`).

`dedupe` (a hybrid pool with checkpoint images, `BlockManager`) frees the older
copy of a hash at once when a recompute publishes it again, and a copy the index
does not name when its last share goes. The retaining pool keeps a copy a
waiting request claims in a bucket and repeats `BlockPool`'s publish / free_many
paths; a copy it set aside must leave its bucket before `dedupe` blanks its
hash, and `free_many` must route a dead copy as `BlockPool.free_many` does.
"""

import array
import random

import pytest

from atom.model_engine.block_pool import RetainingBlockPool


def toks(*ids: int) -> array.array:
    return array.array("i", ids)


def cached_block(pool: RetainingBlockPool, h: int) -> int:
    """Allocate, publish under `h`, release: a free block still holding `h`."""
    block_id = pool.pop()
    pool.allocate(block_id)
    pool.publish(block_id, h, toks(h))
    pool.free(block_id)
    return block_id


def drain(pool: RetainingBlockPool) -> list[int]:
    """Hashes in the order the pool spends them (-1: a vacant unit)."""
    order = []
    while pool.num_free:
        block_id = pool.pop()
        order.append(pool.block(block_id).hash)
        pool.allocate(block_id)
    return order


def make_pool(num_blocks: int, **kwargs) -> RetainingBlockPool:
    pool = RetainingBlockPool(num_blocks=num_blocks, **kwargs)
    pool.dedupe = True
    return pool


def assert_buckets_exact(pool: RetainingBlockPool) -> None:
    """Every set-aside block is a free block holding its hash, listed once."""
    listed = [b for ids in pool._aside_of_hash.values() for b in ids]
    assert sorted(listed) == sorted(pool._retained_rank_of)
    assert sorted(pool._aside_no) == sorted(pool._retained_rank_of)
    for block_id in pool._retained_rank_of:
        assert block_id in pool._free
        assert pool.blocks[block_id].hash != -1
        assert pool._hash_to_block_id.get(pool.blocks[block_id].hash) == block_id


def test_republishing_a_set_aside_copy_frees_it():
    """A recompute whose walk stopped short republishes a hash whose copy is
    set aside: the copy is dead, so `dedupe` frees it, out of its bucket."""
    pool = make_pool(3)
    pool.set_retention({7: 0})
    old = cached_block(pool, 7)  # straight into the bucket
    assert pool._retained_rank_of == {old: 0}
    new = pool.pop()
    pool.allocate(new)
    pool.publish(new, 7, toks(7))
    assert pool.dedupe_replaced == 1
    assert pool.blocks[old].hash == -1
    assert pool.lookup(7) == new
    assert_buckets_exact(pool)
    assert not pool._retained_rank_of
    cached_block(pool, 50)  # unclaimed, released after the dead copy went
    pool.free(new)  # the indexed copy: into the bucket
    assert drain(pool) == [-1, 50, 7]


@pytest.mark.parametrize("route", ["free", "free_many"])
def test_a_copy_the_index_does_not_name_is_freed_at_once(route):
    """A second copy published while the first is held leaves the first dead;
    released, it goes vacant, and the indexed copy is set aside."""
    pool = make_pool(3)
    copies = []
    for _ in range(2):
        copies.append(pool.pop())
        pool.allocate(copies[-1])
        pool.publish(copies[-1], 7, toks(7))
    dead, indexed = copies
    assert pool.lookup(7) == indexed
    pool.set_retention({7: 0})
    if route == "free_many":
        pool.free_many(copies)
    else:
        for block_id in copies:
            pool.free(block_id)
    assert pool.dups_dropped == 1
    assert pool.blocks[dead].hash == -1
    assert pool._retained_rank_of == {indexed: 0}
    assert_buckets_exact(pool)
    cached_block(pool, 50)
    assert drain(pool) == [-1, 50, 7]


@pytest.mark.parametrize("policy", ["lru", "slru"])
def test_random_churn_with_dedupe_keeps_the_free_list_exact(policy):
    """Every free block is handed out exactly once, whatever the churn, with
    `dedupe` on and claims coming and going."""
    rng = random.Random(11)
    pool = make_pool(40, cache_policy=policy)
    live: list[int] = []
    next_hash = 1000
    for _ in range(3000):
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
        elif r < 0.65 and live:
            pool.free(live.pop(rng.randrange(len(live))))
        elif r < 0.75 and live:
            take = [
                live.pop(rng.randrange(len(live))) for _ in range(min(3, len(live)))
            ]
            pool.free_many(take)
        elif r < 0.85:
            hashes = rng.sample(range(1000, next_hash + 1), k=min(30, next_hash - 999))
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
        assert_buckets_exact(pool)
        for block_id in [*pool._cached, *pool._protected]:  # `_take_free` trusts it
            assert block_id in pool._free and pool.blocks[block_id].hash != -1
    handed = []
    while pool.num_free:
        block_id = pool.pop()
        pool.allocate(block_id)
        handed.append(block_id)
    assert len(handed) == len(set(handed))
    assert not set(handed) & set(live)
    assert pool._take_free() == -1
