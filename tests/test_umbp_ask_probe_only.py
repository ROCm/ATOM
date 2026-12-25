# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_POOL_ASK_PROBE_ONLY: the ask threads probe, the scheduler's thread gets
the blocks, so no grant runs beside the claims and releases made here."""

import pytest
from test_umbp_ask_async import _Calls, _Jobs, consistent
from test_umbp_l1_pool import FakeL1, cache, make_pool, toks


@pytest.fixture(params=["1", "0"], ids=["probe-only", "both-off-thread"])
def pair(request, monkeypatch):
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    monkeypatch.setenv("ATOM_POOL_ASK_PROBE_ONLY", request.param)
    l1 = FakeL1()
    cache(make_pool(l1, "a", 8), [1, 2])
    b = make_pool(l1, "b", 4)
    b._ask_executor, b._executor = _Jobs(), _Jobs()
    return request.param == "1", l1, b


def ask(b, owner="s", hashes=(1, 2)):
    return b.fetch_async(owner, list(hashes), lambda i: toks(hashes[i]))


def test_a_prefix_claimed_while_asking_stays_indexed(pair):
    fixed, _, b = pair
    first, *_ = cache(b, [11, 12, 13, 14])
    assert ask(b)
    b.claim(first)  # another request's hit on the coldest block
    b._ask_executor.run()
    b.poll_fetches(new_pass=False)
    assert (b.lookup(11) == first) is fixed
    b._executor.run()
    b.poll_fetches(new_pass=False)
    b.free(first)
    assert (b.lookup(11) == first) is fixed  # the next turn's hit
    consistent(b)


def test_a_refreshed_prefix_is_not_what_the_grant_evicts(pair):
    fixed, _, b = pair
    ids = cache(b, [11, 12, 13, 14])
    # What `_refresh_cached_blocks` does for a waiting request, then its ask.
    b.claim_many(ids[:2])
    for i in ids[:2]:
        b.free(i)
    assert ask(b)
    b._ask_executor.run()
    b.poll_fetches(new_pass=False)
    if b._executor.jobs:  # none: the grant took the refreshed blocks alone
        b._executor.run()
        b.poll_fetches(new_pass=False)
    assert (b.lookup(11) != -1 and b.lookup(12) != -1) is fixed
    assert (b.lookup(1) != -1 and b.lookup(2) != -1) is fixed
    consistent(b)


def test_the_probe_alone_runs_off_the_thread(pair):
    fixed, _, b = pair
    calls = b._client = _Calls(b._client)
    assert ask(b)
    assert calls.calls == [] and b.fetch_pending("s") and b.fetch_size("s") == 2
    assert b.num_free == (4 if fixed else 2)
    b._ask_executor.run()
    names = [n for n, _ in calls.calls]
    assert names == (["fetch"] if fixed else ["fetch", "allocate"])
    b.poll_fetches(new_pass=False)
    assert b.fetch_pending("s") and b.fetch_size("s") == 2
    b._executor.run()
    b.poll_fetches(new_pass=False)
    assert not b.fetch_pending("s") and b.fetch_size("s") == 2
    assert b.lookup(1) != -1 and b.lookup(2) != -1
    consistent(b)


def test_given_up_cleared_or_failed_asks_take_nothing(monkeypatch):
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    monkeypatch.setenv("ATOM_POOL_ASK_PROBE_ONLY", "1")
    for how in ("cancel", "clear", "probe"):
        l1 = FakeL1()
        cache(make_pool(l1, "a", 8), [1, 2])
        b = make_pool(l1, "b", 4)
        b._ask_executor, b._executor = _Jobs(), _Jobs()
        cache(b, [11, 12, 13, 14])
        l1.fail_probe = how == "probe"
        assert ask(b)
        if how == "cancel":
            b.cancel_fetch("s")
        elif how == "clear":
            b.clear_index()
        b._ask_executor.run()
        b.poll_fetches(new_pass=False)
        assert not b.fetch_pending("s") and not b._executor.jobs
        assert b.num_free == 4
        assert (b.lookup(11) == -1) is (how == "clear")
        consistent(b)


def test_two_asks_and_a_release_between_never_hand_out_a_block_twice(monkeypatch):
    """With both grants off the thread, a block one ask gave back could be the
    destination of another."""
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    monkeypatch.setenv("ATOM_POOL_ASK_PROBE_ONLY", "1")
    l1 = FakeL1()
    cache(make_pool(l1, "a", 8), [1, 2, 3, 4])
    b = make_pool(l1, "b", 4)
    b._ask_executor, b._executor = _Jobs(), _Jobs()
    ids = cache(b, [11, 12, 13, 14])
    assert ask(b, "s", (1, 2))
    b.claim(ids[0])
    b.free(ids[0])
    b.flush()
    assert ask(b, "t", (3, 4))
    b._ask_executor.run()
    b._ask_executor.run()
    b.poll_fetches(new_pass=False)
    taken = [s for *_, kw in b._executor.jobs for s in kw["dst_slots"]]
    assert len(taken) == len(set(taken)) == 4
    b.flush()
    while b._executor.jobs:
        b._executor.run()
    b.poll_fetches(new_pass=False)
    consistent(b)
