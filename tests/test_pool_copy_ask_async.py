# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# ruff: noqa: F811 - the `l1` fixture is imported
"""ATOM_POOL_COPY_ASK_ASYNC and ATOM_POOL_COPY_MIN_BLOCKS.

A copy ask is two calls to the pool's service before the copy itself: what do
other pools hold of the chain (the probe), and blocks to copy into (the
grant). With ATOM_POOL_COPY_ASK_ASYNC the probe runs on the pool's fetch
threads and the caller gets its answer at once; the grant, which changes the
pool, stays on the caller's thread and is made by `poll_fetches` or
`wait_fetch` once the probe is back. ATOM_POOL_COPY_MIN_BLOCKS starts no copy
smaller than it.
"""

import threading
import time

import pytest
from conftest import MockConfig
from test_umbp_l1_pool import (
    cache,
    l1,  # noqa: F401 - the fixture
    make_pool,
    settle,
    toks,
)

from atom.kv_transfer.pool.umbp.pool import _key
from atom.model_engine import block_manager as bm_module
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus


class Gated:
    """A client whose probes wait for the test, and that records its calls
    with the thread they came on."""

    def __init__(self, client):
        self._client = client
        self.gates: dict[bytes, threading.Event] = {}  # by an ask's first key
        self.calls: list[tuple[str, str]] = []
        self.fail_probe = False

    def hold(self, first_hash: int) -> threading.Event:
        gate = self.gates[_key(first_hash)] = threading.Event()
        return gate

    def __getattr__(self, name):
        method = getattr(self._client, name)

        def call(*args, **kwargs):
            self.calls.append((name, threading.current_thread().name))
            return method(*args, **kwargs)

        return call

    def fetch(self, pool_id, keys, dst_slots=(), probe_only=False):
        kind = "probe" if probe_only else "copy"
        self.calls.append((kind, threading.current_thread().name))
        if probe_only:
            gate = self.gates.get(keys[0])
            if gate is not None:
                assert gate.wait(10)
            if self.fail_probe:
                raise RuntimeError("probe failed")
            return self._client.fetch(pool_id, keys, probe_only=True)
        return self._client.fetch(pool_id, keys, dst_slots=dst_slots)

    def names(self, on: str | None = None) -> list[str]:
        return [name for name, thread in self.calls if on is None or thread == on]


ME = threading.current_thread().name


def until(pool, done, what="the ask"):
    deadline = time.monotonic() + 10
    while not done():
        assert time.monotonic() < deadline, f"{what} never settled"
        time.sleep(0.001)
        pool.poll_fetches()


def land(pool, owner):
    until(pool, lambda: not pool.fetch_pending(owner), "the copy")


@pytest.fixture
def pools(l1, monkeypatch, request):
    """Pool `a` holds content; pool `b` asks for it through a gated client."""
    env = {"ATOM_POOL_COPY_ASK_ASYNC": "1"}
    env.update(getattr(request, "param", {}))
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    a = make_pool(l1, "a", 16)
    client = Gated(l1)
    b = make_pool(client, "b", 8)
    client.calls.clear()
    yield a, b, client
    for gate in client.gates.values():
        gate.set()
    b.close()


def env(**kwargs):
    return pytest.mark.parametrize("pools", [kwargs], indirect=True, ids=["env"])


class TestAsyncAsk:
    def test_the_ask_returns_before_the_probe_and_the_copy_lands_later(self, pools):
        a, b, client = pools
        cache(a, [1, 2, 3])
        gate = client.hold(1)
        settled = []

        assert b.fetch_async(
            "s", [1, 2, 3], lambda i: toks(i), on_settled=settled.append
        )

        # Nothing reached the service on this thread, and nothing was taken.
        assert client.names(on=ME) == []
        assert b.fetch_pending("s") and b.fetch_asking("s")
        assert b.fetch_size("s") == 3  # all it asked for, until the answer
        b.poll_fetches()
        assert settled == [] and b.num_used == 0 and b.fetch_asking("s")

        gate.set()
        until(b, lambda: settled)
        # The probe ran on a fetch thread; the grant on this one.
        assert [t for n, t in client.calls if n == "probe"] != [ME]
        assert "allocate" in client.names(on=ME)
        assert "probe" not in client.names(on=ME)
        assert settled == [3]
        land(b, "s")
        assert [b.lookup(h) != -1 for h in (1, 2, 3)] == [True] * 3
        assert b.num_used == 0 and b.num_reusable_free == 3
        assert b.blocks_fetched == 3
        assert b.copy_ask_stats()["asks"] == 1

    def test_only_the_leading_run_is_copied_and_reported(self, pools):
        a, b, _ = pools
        cache(a, [1, 2])
        settled = []
        assert b.fetch_async(
            "s", [1, 2, 9, 3], lambda i: toks(i), on_settled=settled.append
        )
        assert b.fetch_size("s") == 4
        until(b, lambda: settled)
        assert settled == [2] and b.fetch_size("s") in (2, 0)
        land(b, "s")
        assert b.lookup(1) != -1 and b.lookup(2) != -1 and b.lookup(9) == -1
        assert b.num_used == 0 and b.num_indexed == 2

    def test_nothing_held_elsewhere_settles_with_nothing(self, pools):
        _, b, client = pools
        settled = []
        assert b.fetch_async("s", [7, 8], lambda i: toks(i), on_settled=settled.append)
        assert b.fetch_pending("s")
        until(b, lambda: settled)
        assert settled == [0]
        assert not b.fetch_pending("s") and not b.fetch_asking("s")
        assert b.num_used == 0 and not b._granted
        assert "allocate" not in client.names()
        stats = b.copy_ask_stats()
        assert (stats["asks"], stats["asks_empty"]) == (1, 1)

    def test_an_ask_for_nothing_is_no_ask(self, pools):
        _, b, client = pools
        assert not b.fetch_async("s", [], lambda i: toks(i))
        assert not b.fetch_pending("s") and client.calls == []

    def test_a_second_ask_of_one_owner_is_the_first(self, pools):
        a, b, client = pools
        cache(a, [1, 2])
        client.hold(1)
        assert b.fetch_async("s", [1, 2], lambda i: toks(i))
        assert b.fetch_async("s", [1, 2], lambda i: toks(i))
        assert len(b._asks) == 1

    def test_a_request_gone_while_asking_takes_no_block(self, pools):
        a, b, client = pools
        cache(a, [1, 2, 3])
        gate = client.hold(1)
        wanted, settled = [True], []
        assert b.fetch_async(
            "s",
            [1, 2, 3],
            lambda i: toks(i),
            still_wanted=lambda: wanted[0],
            on_settled=settled.append,
        )
        wanted[0] = False  # aborted with its ask in flight
        gate.set()
        until(b, lambda: settled)

        assert settled == [0]
        assert not b.fetch_pending("s")
        # No block was got for it, so there is none to give back.
        assert "allocate" not in client.names() and "copy" not in client.names()
        assert b.num_used == 0 and not b._granted and not b._fetches
        assert b.num_free == 8 and b.num_indexed == 0

    def test_a_request_gone_after_the_grant_has_its_blocks_freed_on_landing(
        self, pools
    ):
        a, b, _ = pools
        cache(a, [1, 2, 3])
        wanted, settled = [True], []
        b.fetch_async(
            "s",
            [1, 2, 3],
            lambda i: toks(i),
            still_wanted=lambda: wanted[0],
            on_settled=settled.append,
        )
        until(b, lambda: settled)
        wanted[0] = False
        land(b, "s")
        # As without the switch: the copy lands as free, cached blocks.
        assert b.num_used == 0 and not b._granted and b.num_free == 8

    def test_asks_get_their_blocks_in_the_order_asked(self, pools):
        a, b, client = pools
        cache(a, [1, 2, 3, 4, 5, 11, 12, 13, 14, 15])
        first, second = client.hold(1), client.hold(11)
        settled = []
        # Room for 8: not enough for both.
        b.fetch_async(
            "x",
            [1, 2, 3, 4, 5],
            lambda i: toks(i),
            on_settled=lambda n: settled.append(("x", n)),
        )
        b.fetch_async(
            "y",
            [11, 12, 13, 14, 15],
            lambda i: toks(i),
            on_settled=lambda n: settled.append(("y", n)),
        )

        second.set()  # the later ask's answer is back first
        deadline = time.monotonic() + 10
        while not b._asks["y"][0].done():
            assert time.monotonic() < deadline
            time.sleep(0.001)
        b.poll_fetches()
        # It waits its turn: nothing granted ahead of the earlier ask.
        assert settled == [] and b.fetch_asking("y")
        assert not b.wait_fetch("y", 0.0) and settled == []

        first.set()
        until(b, lambda: len(settled) == 2)
        # The earlier ask got all it wanted; the later one what was left.
        assert settled[0] == ("x", 5) and settled[1][0] == "y"
        assert settled[1][1] < 5
        land(b, "x")
        land(b, "y")
        assert b.num_used == 0

    def test_wait_fetch_waits_for_the_answer_then_for_the_copy(self, pools):
        a, b, _ = pools
        cache(a, [1, 2])
        settled = []
        b.fetch_async("s", [1, 2], lambda i: toks(i), on_settled=settled.append)

        assert b.wait_fetch("s", 10.0)

        assert settled == [2] and not b.fetch_asking("s")
        b.poll_fetches(new_pass=False)
        assert not b.fetch_pending("s") and b.lookup(1) != -1 and b.lookup(2) != -1

    def test_wait_fetch_gives_up_on_an_answer_that_is_late(self, pools):
        a, b, client = pools
        cache(a, [1, 2])
        client.hold(1)
        b.fetch_async("s", [1, 2], lambda i: toks(i))
        started = time.monotonic()
        assert not b.wait_fetch("s", 0.01)
        assert time.monotonic() - started < 5
        assert b.fetch_asking("s") and b.num_used == 0
        assert not b.wait_fetch("s", 0.0)

    def test_an_ask_from_before_a_clear_copies_nothing(self, pools):
        a, b, client = pools
        cache(a, [1, 2])
        gate = client.hold(1)
        settled = []
        b.fetch_async("s", [1, 2], lambda i: toks(i), on_settled=settled.append)
        b.clear_index()
        gate.set()
        until(b, lambda: settled)
        assert settled == [0] and not b.fetch_pending("s")
        assert b.num_used == 0 and b.num_indexed == 0
        assert "copy" not in client.names()

    def test_a_failed_probe_is_nothing_to_copy(self, pools):
        a, b, client = pools
        cache(a, [1, 2])
        client.fail_probe = True
        settled = []
        b.fetch_async("s", [1, 2], lambda i: toks(i), on_settled=settled.append)
        until(b, lambda: settled)
        assert settled == [0] and not b.fetch_pending("s") and b.num_used == 0

    def test_the_pool_keeps_allocating_while_an_ask_is_out(self, pools):
        a, b, client = pools
        cache(a, [1, 2])
        gate = client.hold(1)
        b.fetch_async("s", [1, 2], lambda i: toks(i))
        others = [b.pop() for _ in range(3)]
        for block_id in others:
            b.allocate(block_id)
        gate.set()
        land(b, "s")
        assert b.lookup(1) not in others and b.lookup(2) not in others
        assert b.num_used == 3 and not b._fetches

    def test_closing_with_an_ask_out_leaves_nothing_held(self, pools):
        a, b, client = pools
        cache(a, [1, 2])
        gate = client.hold(1)
        b.fetch_async("s", [1, 2], lambda i: toks(i))
        b.close()
        gate.set()
        assert b.num_used == 0 and not b._granted and not b._fetches


class TestMinBlocks:
    @env(ATOM_POOL_COPY_ASK_ASYNC=0, ATOM_POOL_COPY_MIN_BLOCKS=3)
    def test_a_copy_below_the_minimum_is_not_started(self, pools):
        a, b, client = pools
        cache(a, [1, 2])
        assert not b.fetch_async("s", [1, 2, 9], lambda i: toks(i))
        assert not b.fetch_pending("s") and b.num_used == 0
        assert client.names() == ["probe"]  # no block was got for it
        assert b.copy_asks_small == 1
        stats = b.copy_ask_stats()
        assert (stats["asks"], stats["asks_empty"]) == (1, 1)

    @env(ATOM_POOL_COPY_ASK_ASYNC=0, ATOM_POOL_COPY_MIN_BLOCKS=3)
    def test_a_copy_at_the_minimum_is_started(self, pools):
        a, b, _ = pools
        cache(a, [1, 2, 3])
        assert b.fetch_async("s", [1, 2, 3], lambda i: toks(i))
        land(b, "s")
        assert b.num_indexed == 3 and b.copy_asks_small == 0

    @env(ATOM_POOL_COPY_ASK_ASYNC=0, ATOM_POOL_COPY_MIN_BLOCKS=3)
    def test_nothing_to_copy_is_not_counted_as_small(self, pools):
        _, b, _ = pools
        assert not b.fetch_async("s", [7, 8], lambda i: toks(i))
        assert b.copy_asks_small == 0

    @env(ATOM_POOL_COPY_MIN_BLOCKS=3)
    def test_with_the_async_ask_the_request_settles_with_nothing(self, pools):
        a, b, client = pools
        cache(a, [1, 2])
        settled = []
        assert b.fetch_async(
            "s", [1, 2, 9], lambda i: toks(i), on_settled=settled.append
        )
        until(b, lambda: settled)
        assert settled == [0] and not b.fetch_pending("s")
        assert "allocate" not in client.names() and b.copy_asks_small == 1

    @env(ATOM_POOL_COPY_MIN_BLOCKS=3)
    def test_with_the_async_ask_a_copy_at_the_minimum_is_started(self, pools):
        a, b, _ = pools
        cache(a, [1, 2, 3])
        settled = []
        b.fetch_async("s", [1, 2, 3], lambda i: toks(i), on_settled=settled.append)
        until(b, lambda: settled)
        assert settled == [3]


class TestSwitchedOff:
    """The defaults: the ask is made where it was, and every copy starts."""

    @env(ATOM_POOL_COPY_ASK_ASYNC=0)
    def test_the_probe_and_the_grant_are_on_the_callers_thread(self, pools):
        a, b, client = pools
        cache(a, [1, 2, 3])
        assert b._ask_async is False and b._copy_min_blocks == 0

        assert b.fetch_async("s", [1, 2, 3], lambda i: toks(i))

        # Before it returned: asked, granted, and the copy on its way.
        mine = client.names(on=ME)
        assert mine[0] == "probe" and "allocate" in mine
        assert not b._asks and not b.fetch_asking("s")
        assert b.fetch_pending("s") and b.fetch_size("s") == 3
        land(b, "s")
        assert b.num_indexed == 3

    @env(ATOM_POOL_COPY_ASK_ASYNC=0)
    def test_nothing_to_copy_is_known_at_once(self, pools):
        _, b, client = pools
        assert not b.fetch_async("s", [7, 8], lambda i: toks(i))
        assert not b.fetch_pending("s") and client.names() == ["probe"]

    @env(ATOM_POOL_COPY_ASK_ASYNC=0)
    def test_one_block_is_copied(self, pools):
        a, b, _ = pools
        cache(a, [1])
        assert b.fetch_async("s", [1], lambda i: toks(i))
        land(b, "s")
        assert b.lookup(1) != -1

    def test_the_defaults_are_off(self, monkeypatch):
        from atom.utils import envs

        monkeypatch.delenv("ATOM_POOL_COPY_ASK_ASYNC", raising=False)
        monkeypatch.delenv("ATOM_POOL_COPY_MIN_BLOCKS", raising=False)
        assert envs.ATOM_POOL_COPY_ASK_ASYNC is False
        assert envs.ATOM_POOL_COPY_MIN_BLOCKS == 0

    def test_the_block_manager_asks_with_the_three_arguments_it_did(
        self,
        l1,
        monkeypatch,
        seq_factory,
    ):
        monkeypatch.delenv("ATOM_POOL_COPY_ASK_ASYNC", raising=False)
        rank0, rank1 = _ranks(l1, monkeypatch)
        tokens = list(range(20))
        _compute(rank0, seq_factory(tokens))
        calls = []
        start = rank1.kv.fetch_async
        rank1.kv.fetch_async = lambda *args, **kwargs: (
            calls.append((len(args), kwargs)) or start(*args, **kwargs)
        )
        seq = seq_factory(tokens + [100, 101])
        assert rank1.shared_prefix_pending(seq)
        assert calls == [(3, {})]
        assert rank1.shared_copy_blocks(seq) == 5


# ----------------------------- BlockManager -------------------------------- #
def _ranks(l1, monkeypatch, num_blocks=32, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    cfg = MockConfig(
        num_kvcache_blocks=num_blocks,
        kv_cache_block_size=4,
        enable_prefix_caching=True,
    )
    made = iter(range(8))
    clients = []

    def make(config, num_blocks, *, on_evict=None, on_remap=None, **_):
        clients.append(Gated(l1))
        return make_pool(
            clients[-1],
            f"rank{next(made)}",
            num_blocks,
            on_evict=on_evict,
            on_remap=on_remap,
        )

    monkeypatch.setattr(bm_module, "make_block_pool", make)
    ranks = BlockManager(cfg), BlockManager(cfg)
    ranks[1].client = clients[1]
    return ranks


def _compute(bm, seq):
    bm.allocate(seq, 0)
    bm.hash_blocks(seq, seq.num_tokens)
    settle(bm.kv)


class TestBudgetAccounting:
    def test_the_ask_counts_in_full_then_as_what_the_copy_got(
        self,
        l1,
        monkeypatch,
        seq_factory,
    ):
        rank0, rank1 = _ranks(
            l1, monkeypatch, ATOM_POOL_COPY_ASK_ASYNC=1, ATOM_POOL_COPY_BUDGET=0.5
        )
        if not rank1.kv.async_fetch:
            pytest.skip("the pool copies in line")
        tokens = list(range(20))
        _compute(rank0, seq_factory(tokens))  # five blocks held elsewhere
        seq = seq_factory(tokens + list(range(100, 122)))  # asks for ten

        assert rank1.start_shared_prefix_copy(seq)
        assert rank1.shared_prefix_in_flight(seq)
        # Counted with everything asked for from the moment it is asked.
        assert rank1.shared_copy_blocks(seq) == 10
        assert rank1.shared_copy_backlog([seq]) == 10

        until(rank1.kv, lambda: not rank1.kv.fetch_asking(seq.id))
        # Then with what the copy was given.
        assert rank1.shared_copy_blocks(seq) == 5
        assert rank1.shared_copy_backlog([seq]) == 5
        land(rank1.kv, seq.id)
        # Landed and not admitted: still what the next copies would evict.
        assert rank1.shared_copy_backlog([seq]) == 5
        assert not rank1.shared_prefix_pending(seq)
        assert rank1.can_allocate(seq) == 5

    def test_an_ask_that_copies_nothing_counts_nothing(
        self,
        l1,
        monkeypatch,
        seq_factory,
    ):
        _, rank1 = _ranks(l1, monkeypatch, ATOM_POOL_COPY_ASK_ASYNC=1)
        if not rank1.kv.async_fetch:
            pytest.skip("the pool copies in line")
        seq = seq_factory(list(range(30)))
        assert rank1.shared_prefix_pending(seq)
        assert rank1.shared_copy_blocks(seq) == 7
        until(rank1.kv, lambda: not rank1.kv.fetch_pending(seq.id))
        assert rank1.shared_copy_blocks(seq) == 0
        # Eligible at once, and not asked again.
        assert not rank1.shared_prefix_pending(seq)
        assert not rank1.start_shared_prefix_copy(seq)

    def test_an_aborted_request_has_no_block_got_for_it(
        self,
        l1,
        monkeypatch,
        seq_factory,
    ):
        rank0, rank1 = _ranks(l1, monkeypatch, ATOM_POOL_COPY_ASK_ASYNC=1)
        if not rank1.kv.async_fetch:
            pytest.skip("the pool copies in line")
        tokens = list(range(20))
        _compute(rank0, seq_factory(tokens))
        seq = seq_factory(tokens + [100, 101])
        client = rank1.client
        gate = threading.Event()
        client.gates = _Always(gate)
        assert rank1.shared_prefix_pending(seq)
        client.calls.clear()

        seq.status = SequenceStatus.ABORTED
        gate.set()
        until(rank1.kv, lambda: not rank1.kv.fetch_pending(seq.id))

        assert "allocate" not in client.names() and "copy" not in client.names()
        assert rank1.kv.num_used == 0 and rank1.kv.blocks_fetched == 0
        assert rank1.shared_copy_blocks(seq) == 0

    def test_the_small_copy_is_skipped_and_the_request_recomputes(
        self,
        l1,
        monkeypatch,
        seq_factory,
    ):
        rank0, rank1 = _ranks(
            l1, monkeypatch, ATOM_POOL_COPY_ASK_ASYNC=1, ATOM_POOL_COPY_MIN_BLOCKS=6
        )
        if not rank1.kv.async_fetch:
            pytest.skip("the pool copies in line")
        tokens = list(range(20))
        _compute(rank0, seq_factory(tokens))
        seq = seq_factory(tokens + [100, 101])
        assert rank1.shared_prefix_pending(seq)
        until(rank1.kv, lambda: not rank1.kv.fetch_pending(seq.id))
        assert not rank1.shared_prefix_pending(seq)
        assert rank1.can_allocate(seq) == 0 and rank1.kv.blocks_fetched == 0
        assert rank1.shared_copy_blocks(seq) == 0


class _Always(dict):
    """Gates for a `Gated` client that hold every probe at one event."""

    def __init__(self, gate):
        super().__init__()
        self._gate = gate

    def get(self, key, default=None):
        return self._gate

    def values(self):
        return [self._gate]


# ------------------------------- Scheduler --------------------------------- #
class TestSchedulerWait:
    """`Scheduler._wait_in_pass`: an ask still out has not had the copy's wait."""

    def make(self, monkeypatch, seq_factory, asynchronous):
        monkeypatch.setenv("ATOM_POOL_COPY_INPASS_WAIT_MS", "20")
        monkeypatch.setenv("ATOM_POOL_COPY_ASK_ASYNC", "1" if asynchronous else "0")
        sched = Scheduler(
            MockConfig(
                max_num_seqs=8, max_num_batched_tokens=64, num_kvcache_blocks=100
            )
        )
        seq = seq_factory(list(range(16)))
        waits = []
        kv = sched.block_manager.kv
        monkeypatch.setattr(
            kv, "wait_fetch", lambda owner, t: waits.append((owner, t)) or False
        )
        monkeypatch.setattr(kv, "fetch_asking", lambda owner: self.asking)
        monkeypatch.setattr(kv, "poll_fetches", lambda new_pass=True: None)
        return sched, seq, waits

    def test_an_ask_still_out_leaves_the_copy_its_wait(self, monkeypatch, seq_factory):
        sched, seq, waits = self.make(monkeypatch, seq_factory, True)
        self.asking = True
        sched._inpass_deadline = None
        assert sched._wait_in_pass([seq]) == 0
        assert seq.id not in sched._inpass_waited

        # The next pass: the copy has started, and gets its one wait.
        self.asking = False
        sched._inpass_deadline = None
        sched._wait_in_pass([seq])
        assert waits[-1][1] > 0 and seq.id in sched._inpass_waited
        sched._inpass_deadline = None
        sched._wait_in_pass([seq])
        assert waits[-1][1] == 0.0

    def test_switched_off_a_copy_is_waited_for_once(self, monkeypatch, seq_factory):
        sched, seq, waits = self.make(monkeypatch, seq_factory, False)
        self.asking = True  # never looked at
        sched._inpass_deadline = None
        sched._wait_in_pass([seq])
        assert seq.id in sched._inpass_waited
        sched._inpass_deadline = None
        sched._wait_in_pass([seq])
        assert [t > 0 for _, t in waits] == [True, False]
