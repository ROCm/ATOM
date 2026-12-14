# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_POOL_ASK_ASYNC: asking other pools runs off the scheduler's thread.

The ask is two RPCs, the probe of what other pools hold and the grant of the
blocks to copy into (UMBP evicts for it). Both run on the pool's ask threads;
a later poll commits the answer on the scheduler's thread and starts the copy.
Meanwhile this pool keeps claiming, releasing and publishing blocks, and UMBP
may apply those before or after the grant. These tests put each change on
either side of the grant (`_Jobs` runs a job when the test says) and check the
local view against the model of the service (`consistent`).
"""

import threading
from concurrent.futures import Future

import pytest
from conftest import MockConfig
from test_umbp_l1_pool import FakeL1, cache, land, make_pool, settle, toks

from atom.kv_transfer.pool.umbp.pool import UmbpL1Pool
from atom.model_engine import block_manager as bm_module
from atom.model_engine.block_manager import BlockManager


class _Jobs:
    """An executor whose jobs run when the test says."""

    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args, **kwargs):
        future = Future()
        self.jobs.append((future, fn, args, kwargs))
        return future

    def run(self):
        future, fn, args, kwargs = self.jobs.pop(0)
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - handed to the future
            future.set_exception(exc)

    def shutdown(self, **_):
        pass


class _Calls:
    """A client that records which calls reach the service, and from where."""

    def __init__(self, client):
        self._client, self.calls = client, []

    def __getattr__(self, name):
        method = getattr(self._client, name)
        if not callable(method):
            return method

        def call(*args, **kwargs):
            self.calls.append((name, threading.current_thread().name))
            return method(*args, **kwargs)

        return call


def consistent(pool: UmbpL1Pool) -> None:
    """The local view and the model agree on every block, once sent."""
    pool.flush()
    state = pool._client.pools[pool.pool_id]
    for slot in range(pool.num_blocks):
        held = slot in pool._used or slot in pool._stash or slot in pool._granted
        assert (state["state"][slot] == "H") == held, slot
        key = state["key"][slot]
        if pool._indexed(slot):
            assert key == pool.blocks[slot].hash.to_bytes(8, "little"), slot
        else:
            assert key is None, slot


@pytest.fixture
def l1(monkeypatch):
    """The model of the service, with pool `a` holding 1 and 2."""
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    l1 = FakeL1()
    cache(make_pool(l1, "a", 8), [1, 2])
    return l1


def asker(l1, num_blocks, cached=()):
    """Pool `b`, which asks; its blocks cached with `cached`, coldest first."""
    b = make_pool(l1, "b", num_blocks)
    b._ask_executor, b._executor = _Jobs(), _Jobs()
    return b, cache(b, list(cached))


def commit(b):
    b._ask_executor.run()
    b.poll_fetches(new_pass=False)


def land_copy(b):
    b._executor.run()
    b.poll_fetches(new_pass=False)


def ask(b):
    return b.fetch_async("s", [1, 2], lambda i: toks(i))


def test_asking_sends_nothing_and_the_copy_starts_once_the_answer_is_in(l1):
    b, _ = asker(l1, 4)
    calls = _Calls(b._client)
    b._client = calls

    assert ask(b)
    assert calls.calls == [] and b.fetch_pending("s")
    # The blocks the grant may take are not free until its answer is in.
    assert b.num_free == 2 and not b.has_free(3)

    commit(b)
    assert [name for name, _ in calls.calls] == ["fetch", "allocate"]
    assert b.num_used == 2 and b.num_free == 2 and b.fetch_pending("s")
    land_copy(b)
    assert not b.fetch_pending("s")
    assert b.lookup(1) != -1 and b.lookup(2) != -1 and b.num_used == 0
    consistent(b)


def test_nothing_held_elsewhere_is_answered_and_takes_nothing(l1):
    b, _ = asker(l1, 4)
    assert b.fetch_async("s", [7, 8], lambda i: toks(i))
    commit(b)
    assert not b.fetch_pending("s") and b.num_free == 4
    assert b._executor.jobs == []
    consistent(b)


def test_a_failed_probe_is_a_miss(l1):
    b, _ = asker(l1, 4)
    l1.fail_probe = True
    assert ask(b)
    commit(b)
    assert not b.fetch_pending("s") and b.probe_failures == 1
    assert b.num_free == 4 and b._executor.jobs == []


def test_a_block_a_request_took_while_the_grant_was_out_is_no_destination(l1):
    b, (first, second, *_) = asker(l1, 4, [11, 12, 13, 14])
    assert ask(b)
    # A request's hit claims the coldest block before the grant reaches UMBP,
    # which has not been told and evicts it for the copy.
    b.claim(first)
    commit(b)

    # Held by the request with its bytes as they were, no longer indexed (UMBP
    # dropped it); only the other block is copied into.
    assert b.is_used(first) and b.lookup(11) == -1
    ((_, _, (_, keys), kwargs),) = b._executor.jobs
    assert kwargs["dst_slots"] == [second] and len(keys) == 1
    land_copy(b)
    assert b.lookup(1) == second and b.lookup(2) == -1
    consistent(b)
    b.free(first)  # the request is done with it
    consistent(b)


@pytest.mark.parametrize("before_the_grant", [True, False])
def test_a_block_taken_and_let_go_meanwhile_goes_back(l1, before_the_grant):
    # Two blocks, both granted whatever their order.
    b, (first, _) = asker(l1, 2, [11, 12])
    assert ask(b)
    if before_the_grant:
        b.claim(first)
        b.free(first)
        b.flush()  # UMBP has the hold and the release before the grant
        b._ask_executor.run()
    else:
        b._ask_executor.run()
        b.claim(first)
        b.free(first)
        b.flush()  # after it: a hold and a release of a granted block
    b.poll_fetches(new_pass=False)

    # Either way it is no destination, and vacant here and at UMBP.
    assert b.lookup(11) == -1 and not b.is_used(first)
    assert all(first not in kw["dst_slots"] for *_, kw in b._executor.jobs)
    consistent(b)


def test_a_release_not_yet_sent_when_asking_counts_as_a_change(l1):
    b, (first, *_) = asker(l1, 2, [11, 12])
    b.claim(first)
    b.flush()
    b.free(first)  # deferred: UMBP may see it on either side of the grant
    assert ask(b)
    assert first in b._asks["s"].touched
    b.flush()
    commit(b)
    assert all(first not in kw["dst_slots"] for *_, kw in b._executor.jobs)
    consistent(b)


@pytest.mark.parametrize("publish_first", [True, False])
def test_content_computed_again_meanwhile_moves_the_index_and_the_grant_copes(
    l1, publish_first
):
    # Two cached blocks and a vacant one; the ask may take two of the three.
    b, _ = asker(l1, 3, [11, 12])
    assert ask(b)
    if not publish_first:
        b._ask_executor.run()
    # A prefill computes 11 again into a fresh block, which takes the index
    # from the cached copy: UMBP unindexes that copy before the grant, or the
    # grant evicts it first.
    fresh = b.pop()
    b.allocate(fresh)
    b.publish(fresh, 11, toks(11))
    b.flush()
    if publish_first:
        b._ask_executor.run()
    b.poll_fetches(new_pass=False)

    assert b.lookup(11) == fresh
    assert all(fresh not in kw["dst_slots"] for *_, kw in b._executor.jobs)
    consistent(b)
    b.free(fresh)
    consistent(b)


@pytest.mark.parametrize("granted", [True, False])
def test_a_clear_while_asking_copies_nothing_and_gives_the_blocks_back(l1, granted):
    b, _ = asker(l1, 4, [11, 12, 13, 14])
    assert ask(b)
    if granted:
        b._ask_executor.run()
    b.clear_index()
    if not granted:
        b._ask_executor.run()
    b.poll_fetches(new_pass=False)
    assert not b.fetch_pending("s") and b._executor.jobs == []
    assert b.num_used == 0 and b.num_indexed == 0
    consistent(b)


def test_an_ask_its_request_gave_up_copies_nothing(l1):
    b, _ = asker(l1, 4, [11, 12, 13, 14])
    assert ask(b)
    b.cancel_fetch("s")
    commit(b)
    assert not b.fetch_pending("s") and b._executor.jobs == []
    assert b.asks_abandoned == 1 and b.num_used == 0
    # What the grant evicted is gone here too, and the blocks are back.
    assert b.lookup(11) == -1 and b.lookup(12) == -1 and b.num_free == 4
    consistent(b)


def test_a_failed_grant_stops_serving(l1):
    b, _ = asker(l1, 4)

    def fail(*args):
        raise RuntimeError("Deadline Exceeded")

    l1.allocate = fail
    assert ask(b)
    b._ask_executor.run()
    with pytest.raises(RuntimeError, match="the grant for request s failed"):
        b.poll_fetches(new_pass=False)


def test_an_owner_is_asked_once_while_its_ask_is_out(l1):
    b, _ = asker(l1, 4)
    assert ask(b) and ask(b)
    assert len(b._ask_executor.jobs) == 1


def test_the_wait_of_a_pass_covers_the_ask(l1):
    b, _ = asker(l1, 4)
    assert b.fetch_async("s", [7], lambda i: toks(i))
    assert not b.wait_fetch("s", 0)
    b._ask_executor.run()
    assert b.wait_fetch("s", 0)
    b.poll_fetches(new_pass=False)
    assert not b.fetch_pending("s")


def test_switched_off_the_ask_is_answered_on_the_callers_thread(monkeypatch):
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "0")
    l1 = FakeL1()
    cache(make_pool(l1, "a", 8), [1, 2])
    b = make_pool(l1, "b", 4)
    calls = _Calls(l1)
    b._client = calls
    assert b.fetch_async("s", [7, 8], lambda i: toks(i)) is False
    assert calls.calls == [("fetch", threading.current_thread().name)]


class TestThroughBlockManager:
    @pytest.fixture
    def ranks(self, l1, monkeypatch, seq_factory):
        cfg = MockConfig(
            num_kvcache_blocks=32, kv_cache_block_size=4, enable_prefix_caching=True
        )
        made = iter(range(8))

        def make(config, num_blocks, *, on_evict=None, on_remap=None, **_):
            return make_pool(
                l1,
                f"ask{next(made)}",
                num_blocks,
                on_evict=on_evict,
                on_remap=on_remap,
            )

        monkeypatch.setattr(bm_module, "make_block_pool", make)
        rank0, rank1 = BlockManager(cfg), BlockManager(cfg)
        tokens = list(range(20))
        first = seq_factory(tokens)
        rank0.allocate(first, 0)
        rank0.hash_blocks(first, len(tokens))
        settle(rank0.kv)
        return rank0, rank1

    def test_the_walk_hits_the_copy_as_when_asked_in_the_foreground(
        self, ranks, seq_factory
    ):
        _, rank1 = ranks
        second = seq_factory(list(range(20)) + [100, 101])
        assert rank1.shared_prefix_pending(second)
        land(rank1, second)
        hit = rank1.can_allocate(second)
        assert hit == 5 and rank1.kv.blocks_fetched == 5
        rank1.allocate(second, hit)
        assert second.num_cached_tokens == 20

    def test_a_request_deallocated_while_asking_gets_no_copy(self, ranks, seq_factory):
        _, rank1 = ranks
        rank1.kv._ask_executor = jobs = _Jobs()
        second = seq_factory(list(range(20)) + [100, 101])
        assert rank1.shared_prefix_pending(second)
        rank1.deallocate(second)  # aborted while waiting
        jobs.run()
        rank1.kv.poll_fetches(new_pass=False)
        assert not rank1.kv.fetch_pending(second.id)
        assert rank1.kv.blocks_fetched == 0 and rank1.kv.num_used == 0

    @pytest.mark.parametrize("held_elsewhere", [True, False])
    def test_the_copy_budget_counts_an_ask_at_its_bound_until_the_answer(
        self, ranks, seq_factory, held_elsewhere
    ):
        """ATOM_POOL_COPY_BUDGET: an ask still out counts at the most its grant
        may take; once answered, at what its copy was given, landed or not."""
        _, rank1 = ranks
        rank1.kv._ask_executor = jobs = _Jobs()
        tokens = list(range(20)) if held_elsewhere else list(range(500, 520))
        second = seq_factory(tokens + [100, 101])
        assert rank1.shared_prefix_pending(second)
        assert rank1.shared_copy_blocks(second) == 5  # every hashed block
        assert rank1.shared_copy_backlog([second]) == 5

        jobs.run()
        rank1.kv.poll_fetches(new_pass=False)
        given = 5 if held_elsewhere else 0
        assert rank1.shared_copy_blocks(second) == given
        if held_elsewhere:
            land(rank1, second)
        assert rank1.shared_copy_backlog([second]) == given


def test_the_stats_put_the_ask_threads_apart_from_the_caller_s(l1):
    b, _ = asker(l1, 4)
    assert ask(b)
    assert b.fetch_async("t", [7, 8], lambda i: toks(i))
    b._ask_executor.run()
    b._ask_executor.run()
    b.poll_fetches(new_pass=False)

    stats = b.copy_ask_stats()
    assert stats["asks"] == 2 and stats["asks_empty"] == 1
    # The caller's thread: the submits and the commits. The RPCs: apart.
    assert stats["offthread_probe_seconds"] >= 0
    assert stats["offthread_grant_seconds"] >= 0
    assert set(stats) >= {"probe_seconds", "grant_seconds", "empty_seconds"}
