# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`claim_many` / `free_many` of a UMBP pool leave it exactly as one `claim` /
`free` after the other."""

import random

import pytest
from test_umbp_ask_async import consistent
from test_umbp_l1_pool import FakeL1, cache, make_pool


def _state(p):
    return (
        [b.ref_count for b in p.blocks],
        sorted(p._used),
        p._cached_free,
        list(p._released),
        list(p._op_kinds),
        list(p._op_slots),
        list(p._stash),
        p.num_free,
    )


@pytest.mark.parametrize("stamp", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_same_as_one_by_one(seed, stamp):
    pools = []
    for _ in range(2):
        p = make_pool(FakeL1(), "a", 64)
        p.stamp_release = stamp
        ids = cache(p, range(1, 41))
        p.prepare(8)
        p.flush()
        pools.append(p)
    one, many = pools
    rng, held = random.Random(seed), []
    for _ in range(30):
        if held and rng.random() < 0.5:
            take = held.pop(rng.randrange(len(held)))
            for i in take:
                one.free(i)
            many.free_many(take)
        else:
            take = rng.sample(ids, rng.randint(1, 20))
            held.append(take)
            for i in take:
                one.claim(i)
            many.claim_many(take)
        assert _state(one) == _state(many)
    consistent(many)


def test_a_granted_or_stashed_block_is_still_refused():
    p = make_pool(FakeL1(), "a", 8)
    p.prepare(2)
    with pytest.raises(AssertionError):
        p.claim_many([p._stash[0]])
    with pytest.raises(AssertionError):
        p.claim_many([p.pop()])


def test_what_free_refuses_free_many_refuses():
    p = make_pool(FakeL1(), "a", 8, raw_units=True)
    unit = p.reserve_units(1, "store")[0]
    with pytest.raises(AssertionError):
        p.free_many([unit])
    p._fetch_destinations = {3: None}
    with pytest.raises(RuntimeError):
        p.free_many([3])
