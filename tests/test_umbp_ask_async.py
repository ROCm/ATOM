# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`UmbpL1Pool.ask_async`: the probe of what other pools hold runs off the
scheduler's thread, and `poll_fetches` takes in its answer there."""

from concurrent.futures import Future

import pytest
from test_umbp_l1_pool import FakeL1, cache, make_pool, toks


class Job(Future):
    """Runs when the test says, or when it is waited for."""

    def __init__(self, call):
        super().__init__()
        self.call = call

    def run(self):
        if not self.done():
            try:
                self.set_result(self.call())
            except RuntimeError as exc:
                self.set_exception(exc)

    def result(self, timeout=None):
        self.run()
        return super().result(timeout)


class Jobs(list):
    """An executor of such jobs, those not run yet."""

    def submit(self, fn, *args, **kwargs):
        self.append(Job(lambda: fn(*args, **kwargs)))
        return self[-1]

    def run(self):
        while self:
            self.pop(0).run()


@pytest.fixture
def pool():
    """Four blocks caching 11 to 14, coldest first; another pool holds 1 and 2."""
    l1 = FakeL1()
    cache(make_pool(l1, "a", 8), [1, 2])
    pool = make_pool(l1, "b", 4, grant_batch=1)
    pool._ask_executor, pool._executor = Jobs(), Jobs()
    cache(pool, [11, 12, 13, 14])
    return pool


def ask(pool, hashes=(1, 2), **kwargs):
    return pool.ask_async("s", list(hashes), lambda i: toks(hashes[i]), **kwargs)


@pytest.mark.parametrize("waits", [False, True])
def test_the_answer_starts_the_copy(pool, waits):
    assert ask(pool) and ask(pool)
    assert len(pool._ask_executor) == 1 and pool.fetch_pending("s")
    if not waits:
        pool.poll_fetches()
        assert not pool._executor  # not answered yet
        pool._ask_executor.run()
    assert pool.poll_fetches(wait_asks=waits) == []
    assert len(pool._executor) == 1 and pool.fetch_pending("s")
    pool._executor.run()
    assert pool.poll_fetches() == [("s", [0, 1])]
    assert not pool.fetch_pending("s") and pool.lookup(2) != -1


def test_a_prefix_claimed_while_asking_is_not_evicted_for_the_copy(pool):
    coldest = pool.lookup(11)
    ask(pool)
    pool.claim(coldest)
    pool.poll_fetches(wait_asks=True)
    pool._executor.run()
    pool.poll_fetches()
    assert pool.lookup(11) == coldest
    assert pool.lookup(12) == pool.lookup(13) == -1  # what the copy took


@pytest.mark.parametrize("how", ["not held", "untold", "dropped", "cleared", "failed"])
def test_an_ask_without_a_copy_takes_nothing(pool, how, caplog):
    pool.reports_misses = True
    if how == "failed":
        pool._client.fail_probe = True
    held = how not in ("not held", "untold")
    ask(pool, (1, 2) if held else (7, 8), reports_miss=how != "untold")
    if how == "dropped":
        pool.drop_ask("s")
    elif how == "cleared":
        pool.clear_index()
    over = pool.poll_fetches(wait_asks=True)
    assert over == ([] if how == "dropped" else [("s", [])])
    assert not pool.fetch_pending("s") and not pool._executor
    assert pool.num_free == 4 and (pool.lookup(11) == -1) == (how == "cleared")
    assert pool.probe_failures == ("failed" in caplog.text) == (how == "failed")
    # Only a probe that answered says what nobody holds, if it may.
    told = [h for _, hashes in pool.take_removals() for h in hashes]
    assert told == ([7] if how == "not held" else [])


def test_a_failed_probe_on_the_callers_thread_is_a_miss_too(pool):
    pool.reports_misses = True
    pool._client.fail_probe = True
    assert not pool.fetch_async("s", [1, 2], lambda i: toks(i))
    assert pool.probe_failures == 1 and pool.take_removals() == []
