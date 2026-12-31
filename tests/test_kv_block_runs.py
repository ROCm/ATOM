# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An admission takes its fresh blocks in one call to the pool
(`KVBlockPool.take_fresh`), with the outcome of taking them one by one.

A block handed out twice, or an eviction the index, the event stream or a
memoised walk does not hear of, ends as one prompt reading another prompt's KV.
So two managers get the same random requests here, one of them over a pool that
hands blocks out one by one only, and what each hands out, keeps, evicts and
reports has to be equal after every one of them, for ATOM's own pool in each of
its eviction orders, with a PAGE checkpoint store beside it, and for UMBP's.
"""

import array
import itertools
import random
from collections import Counter
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_block_pool import published
from test_muse_swa_window import make_bm as make_window_manager
from test_umbp_l1_pool import FakeL1, _Spy, make_pool, toks

from atom.distributed.kv_events import BlockRemoved
from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine import block_pool as block_pool_module
from atom.model_engine import page_unit_checkpoint as checkpoint_module
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_runtime import StateRuntime, StateTransfer

BLOCK = 4
# Pools that hand a run out in one call, and pools that never do.
RUNS = ("own", "slot checkpoints", "page checkpoints", "umbp")
ONE_BY_ONE = ("slru", "retained", "umbp split")


class _UmbpConnector:
    """`UmbpPoolConnectorScheduler.make_block_pool` over a model of the service."""

    def __init__(self, client, share_ratio):
        self._client, self._share_ratio = client, share_ratio

    def make_block_pool(self, config, num_blocks, **kwargs):
        def l1_pool(config, settings, num_blocks, **kwargs):
            pool = make_pool(self._client, "rank", num_blocks, **kwargs)
            pool.shares_content = False
            return pool

        original = umbp_pool.make_umbp_l1_pool
        umbp_pool.make_umbp_l1_pool = l1_pool
        try:
            return umbp_pool.make_umbp_block_pool(
                config,
                UmbpPoolSettings("unix:///unused", share_ratio=self._share_ratio),
                num_blocks,
                **kwargs,
            )
        finally:
            umbp_pool.make_umbp_l1_pool = original

    def supplies_state(self, seq):
        return False


class _Consumer:
    """A P/D decode engine's connector: a request's state arrives with its KV."""

    def make_block_pool(self, config, num_blocks, **kwargs):
        return None  # ATOM's own

    def supplies_state(self, seq):
        return True


def _one_by_one(bm):
    """`bm` over the same pool, which hands no run out: the loop alone."""
    bm.kv.take_fresh = lambda count: None
    return bm


def _manager(monkeypatch, shape, num_blocks, *, client=None, events=True):
    monkeypatch.setenv("ATOM_PREFIX_CACHE_POLICY", "slru" if shape == "slru" else "lru")
    overrides, kwargs = {}, {}
    if shape.endswith("checkpoints"):
        overrides = {"pool_entries": {"state": 40}}
    if shape == "slot checkpoints":
        kwargs["state_runtime"] = StateRuntime(transfer=StateTransfer.fork(1))
    elif shape == "page checkpoints":
        layout = "ring-v1"
        kwargs["state_runtime"] = StateRuntime(
            transfer=StateTransfer.copy(layout),
            checkpoint_spec=PagedStateCheckpointSpec(10, 25, layout, image_bytes=25),
        )
        kwargs["kv_connector"] = _Consumer()
    elif shape.startswith("umbp"):
        ratio = 1.0 if shape == "umbp" else 0.5
        kwargs["kv_connector"] = _UmbpConnector(client, ratio)
    return BlockManager(
        MockConfig(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=num_blocks,
            enable_prefix_caching=True,
            max_num_seqs=32,
            state_checkpoint_interval_tokens=-1,
            kv_events_config=SimpleNamespace(enable=events),
            **overrides,
        ),
        retain_waiting_prefix=shape == "retained",
        **kwargs,
    )


class Twins:
    """A manager that takes its blocks one by one and one that takes runs,
    given the same work."""

    def __init__(self, monkeypatch, shape, num_blocks):
        # One clock that moves with every reading: which of two things is
        # older does not depend on how fast this host is.
        clock = itertools.count(1).__next__
        monkeypatch.setattr(block_pool_module, "monotonic", clock)
        monkeypatch.setattr(checkpoint_module, "monotonic", clock)
        self.calls = ([], [])
        self.managers = [
            _manager(monkeypatch, shape, num_blocks, client=_Spy(FakeL1(), calls))
            for calls in self.calls
        ]
        _one_by_one(self.managers[0])
        self.shape = shape
        self.blocks_in_runs = 0
        kv = self.managers[1].kv
        take_fresh = kv.take_fresh

        def counted(count):
            run = take_fresh(count)
            self.blocks_in_runs += len(run[0]) if run else 0
            return run

        kv.take_fresh = counted

    def new(self, tokens):
        return [
            Sequence(list(tokens), BLOCK, has_per_req_cache="checkpoints" in self.shape)
            for _ in self.managers
        ]

    def do(self, op, seqs=(None, None)):
        """`op(manager, seq)` on both: the same answer, or the same error, and
        the same pool after it."""
        outcomes = []
        for bm, seq, calls in zip(self.managers, seqs, self.calls):
            try:
                answer = op(bm, seq)
            except AssertionError as error:
                answer = str(error)
            kv = bm.kv
            for order in (getattr(kv, half, ()) for half in ("_cached", "_protected")):
                # what `_take_free` and `take_fresh` rely on
                assert all(b in kv._free and kv.blocks[b].hash != -1 for b in order)
            blocks = map(kv.block, range(kv.num_blocks))
            images = getattr(bm.paged_state_checkpoints, "store", None)
            outcomes.append(
                {
                    "answer": answer,
                    "table": None if seq is None else list(seq.block_table),
                    "blocks": [(b.ref_count, b.hash, b.token_bytes) for b in blocks],
                    "index version": kv.index_version,
                    "pool": kv.eviction_stats(),
                    "taken": getattr(kv, "blocks_allocated", None),
                    "evicted": bm.total_evicted_blocks,
                    "checkpoints": bm.state_checkpoint_fates(),
                    "last changes": images
                    and images.changed_since(images.generation - 5),
                    "events": list(map(repr, bm.take_events())),
                    "calls to the service": list(calls),
                }
            )
            calls.clear()
        loop, run = outcomes
        differs = {key: (loop[key], run[key]) for key in loop if loop[key] != run[key]}
        assert not differs
        return run["answer"]


def admit(bm, seq):
    hit = bm.can_allocate(seq)
    if hit >= 0:
        assert bm.allocate(seq, hit)
    return hit


def receive(bm, seq):
    """What a P/D decode does once the producer's KV and state are here."""
    _run_batch(bm)
    taken = bm.register_received_prefix(seq)
    seq.num_cached_tokens = seq.num_prompt_tokens
    return taken


def _run_batch(bm):
    """The next batch: what waits for one goes with it, and is settled."""
    bm.take_state_maintenance_ops()
    bm.kv.settle()
    bm.complete_previous_state_batch()


def prefill(bm, seq):
    """Forward the prompt, cut where the manager wants a checkpoint kept. That
    of the last chunk waits for the next batch."""
    while seq.num_cached_tokens < seq.num_tokens:
        _run_batch(bm)
        start = seq.num_cached_tokens
        end = bm.checkpoint_cut(seq, start, seq.num_tokens) or seq.num_tokens
        bm.hash_blocks(seq, end - start, start_tokens=start)
        seq.num_cached_tokens = end


def decode(bm, seq):
    """A token more, and the block it may need, which is taken alone."""
    if not bm._has_page_units(bm.append_blocks_needed(seq)):
        return False
    bm.may_append(seq)
    seq.append_token(7)
    return True


def finish(bm, seq):
    bm.deallocate(seq)
    bm.kv.settle()
    bm.kv.flush()


def probe(bm, seq):
    """What the scheduler asks of a waiting request each pass, off its memo,
    and the answer of a walk made now."""
    return bm.can_allocate_memoized(seq), bm.can_allocate(seq, record=False)


def _random_work(twins, rnd, steps, seen):
    prompts = [[rnd.randrange(50) for _ in range(30)] for _ in range(3)]
    running, waiting = [], []

    def prompt():
        # A part of an earlier prompt with a tail of its own: prefix hits, and
        # last blocks of any length.
        shared = rnd.choice(prompts)
        tail = [rnd.randrange(50) for _ in range(rnd.randrange(1, 60))]
        prompts.append((shared[: rnd.randrange(len(shared) + 1)] + tail)[:160])
        del prompts[:-12]
        return prompts[-1]

    for step in range(steps):
        r = rnd.random()
        if r < 0.4:
            seqs = waiting.pop(0) if len(waiting) > 4 else twins.new(prompt())
            hit = twins.do(admit, seqs)
            if isinstance(hit, str):
                # A split pool may run dry within an admission: what it demotes
                # holds a block of UMBP's until the batch is settled.
                assert twins.shape == "umbp split" and "No PAGE unit" in hit
                twins.do(finish, seqs)
                continue
            if hit < 0:
                seen["refused"] += 1
                continue
            seen["hit" if hit else "missed"] += 1
            # PAGE images only in the second half: before that no hash names one.
            if twins.shape == "page checkpoints" and (
                step < steps // 2 or rnd.random() < 0.5
            ):
                twins.do(receive, seqs)
            else:
                twins.do(prefill, seqs)
            running.append(seqs)
            for waiter in waiting:
                memoized, exact = twins.do(probe, waiter)
                # What a split pool demotes moves without the memo hearing.
                assert memoized == exact or twins.shape == "umbp split"
                seen["probed"] += 1
        elif r < 0.5 and len(waiting) < 8:
            waiting.append(twins.new(prompt()))
        elif r < 0.6 and running:
            seqs = rnd.choice(running)
            for _ in range(8):
                twins.do(decode, seqs)
        elif r < 0.98 and running:
            twins.do(finish, running.pop(rnd.randrange(len(running))))
        elif r >= 0.98:
            twins.do(lambda bm, _: bm.clear_cache())
            seen["cleared"] += 1
    seen["evicted"] += twins.managers[1].total_evicted_blocks
    seen["images"] += twins.managers[1].state_checkpoint_fates()["checkpoints_kept"]
    seen["in runs"] += twins.blocks_in_runs


@pytest.mark.parametrize("shape", RUNS + ONE_BY_ONE)
def test_the_same_requests_leave_the_same_pool(monkeypatch, shape):
    seen = Counter()
    for seed in range(6):
        with monkeypatch.context() as m:
            twins = Twins(m, shape, num_blocks=80)
            _random_work(twins, random.Random(seed), steps=250, seen=seen)
    # The work reached what a run could get wrong.
    assert min(seen[k] for k in ("hit", "missed", "refused", "probed", "cleared")) > 5
    assert seen["evicted"] > 500
    assert (seen["images"] > 20) is ("checkpoints" in shape)
    assert (seen["in runs"] > 500) is (shape in RUNS)


@pytest.mark.parametrize("shape", RUNS)
def test_a_pool_that_runs_dry_keeps_what_it_gave(monkeypatch, shape):
    """`allocate` past what the pool has raises with the blocks it got in the
    table, where `deallocate` finds them."""
    twins = Twins(monkeypatch, shape, num_blocks=20)
    seqs = twins.new(range(30 * BLOCK))
    message = twins.do(lambda bm, seq: bm.allocate(seq), seqs)
    assert "No PAGE unit" in message
    usable = twins.managers[1].kv.num_usable_blocks
    assert len(seqs[1].block_table) == usable == twins.blocks_in_runs
    twins.do(finish, seqs)
    assert twins.managers[1].kv.num_free == usable


def test_a_checkpoint_image_older_than_the_cached_blocks_goes_first(monkeypatch):
    """While a hash names an image no run is taken: the image was used last
    before the cached blocks were released, so it goes before them."""
    twins = Twins(monkeypatch, "page checkpoints", num_blocks=40)
    old = twins.new(range(8 * BLOCK + 1))
    twins.do(admit, old)
    twins.do(prefill, old)
    young = twins.new(range(1000, 1000 + 20 * BLOCK))
    twins.do(admit, young)
    twins.do(receive, young)
    twins.do(finish, young)
    fates = twins.managers[1].state_checkpoint_fates()
    assert fates["checkpoints_kept"] == 1 and fates["checkpoints_evicted"] == 0
    twins.blocks_in_runs = 0
    assert twins.do(admit, twins.new(range(2000, 2000 + 10 * BLOCK))) == 0
    fates = twins.managers[1].state_checkpoint_fates()
    assert fates["checkpoints_evicted"] == 1 and twins.blocks_in_runs == 0


@pytest.mark.parametrize("filed", ["pending", "staged", "copying"])
def test_an_image_that_is_not_ready_goes_with_its_hash(monkeypatch, filed):
    """The block of the boundary an image is filed under is evicted before the
    image is stored: it is given up, nothing could resume from it."""
    twins = Twins(monkeypatch, "page checkpoints", num_blocks=40)
    old = twins.new(range(8 * BLOCK))
    for op in (admit, receive, finish):
        twins.do(op, old)
    keeper = twins.new(range(500, 500 + 2 * BLOCK))
    twins.do(admit, keeper)
    twins.do(receive, keeper)

    def file(bm, seq):
        h = bm.prefix_hash_chain(old[0], [], 8)[5]
        assert bm.kv.lookup(h) != -1
        if filed == "staged":
            bm.paged_state_checkpoints.checkpoint_when_scheduled(seq, h)
        else:
            bm.paged_state_checkpoints.checkpoint(seq, 6, h)
        if filed == "copying":
            bm.take_state_maintenance_ops()

    twins.do(file, keeper)
    assert twins.do(admit, twins.new(range(1000, 1000 + 32 * BLOCK))) == 0
    fates = twins.managers[1].state_checkpoint_fates()
    assert fates["checkpoints_orphaned"] == 1


@pytest.mark.parametrize("image", ["waiting to be stored", "ready"])
def test_unindex_many_gives_up_the_images_of_its_hashes(monkeypatch, image):
    """As `unindex` of each does; without an image it only tells the change log."""
    bm = _manager(monkeypatch, "page checkpoints", 40)
    images = bm.paged_state_checkpoints
    changes = images.store.generation
    images.unindex_many((11, 12, 13))
    assert images.store.changed_since(changes) == {11, 12, 13}
    assert images.store.changed_since(changes + 1) == {12, 13}

    seq = Sequence(list(range(8 * BLOCK + 1)), BLOCK, has_per_req_cache=True)
    admit(bm, seq)
    prefill(bm, seq)
    if image == "ready":
        _run_batch(bm)
    assert images.store.hash_to_checkpoint or image != "ready"
    assert images.has_image
    changes = images.store.generation
    images.unindex_many((14, *bm.prefix_hash_chain(seq, [], 8)))
    assert not images.has_image and images.checkpoints_orphaned == 1
    assert 14 in images.store.changed_since(changes)


@pytest.mark.parametrize("shape", RUNS)
def test_a_run_evicts_without_an_event_stream(monkeypatch, shape):
    """KV events are off by default: a run then has nobody to report to."""
    client = _Spy(FakeL1(), [])
    bm = _manager(monkeypatch, shape, 40, client=client, events=False)
    size = bm.kv.num_usable_blocks
    stateful = "checkpoints" in shape
    for start in (0, 1000):
        tokens = list(range(start, start + size * BLOCK))
        seq = Sequence(tokens, BLOCK, has_per_req_cache=stateful)
        assert admit(bm, seq) == 0 and len(seq.block_table) == size
        receive(bm, seq)
        finish(bm, seq)
    assert bm.total_evicted_blocks == size and bm.take_events() == []


def _evictions_of_two_admissions(bm, stateful):
    """The one event of what two admissions in a row evict from a full pool."""
    size = bm.kv.num_usable_blocks
    old, first, second = (
        Sequence(
            list(range(start, start + blocks * BLOCK)),
            BLOCK,
            has_per_req_cache=stateful,
        )
        for start, blocks in ((0, size), (1000, 6), (2000, 7))
    )
    for op in (admit, receive, finish):
        op(bm, old)
    bm.take_events()
    assert admit(bm, first) == admit(bm, second) == 0
    (event,) = bm.take_events()
    assert type(event) is BlockRemoved
    return event.block_hashes


@pytest.mark.parametrize("shape", RUNS)
def test_the_evictions_of_two_admissions_are_one_event(monkeypatch, shape):
    """What a run evicts joins the event of the evictions right before it, as
    block by block."""
    managers = [
        _manager(monkeypatch, shape, 40, client=_Spy(FakeL1(), [])) for _ in range(2)
    ]
    _one_by_one(managers[0])
    stateful = "checkpoints" in shape
    loop, run = (_evictions_of_two_admissions(bm, stateful) for bm in managers)
    assert loop == run and len(set(run)) == 13


@pytest.mark.parametrize("shape", ["own", "page checkpoints", "umbp"])
def test_a_waiting_request_hears_that_its_prefix_went(monkeypatch, shape):
    """Its memoised walk reads the evictions a run made, as many as there were
    and not older ones."""
    twins = Twins(monkeypatch, shape, num_blocks=56)
    for first in (0, 1000, 2000):
        seqs = twins.new(range(first, first + 12 * BLOCK))
        for op in (admit, receive, finish):
            twins.do(op, seqs)
    # Evictions block by block, by a request that decodes: 9 of the first.
    running = twins.new(range(3000, 3000 + 19 * BLOCK))
    twins.do(admit, running)
    while twins.managers[1].total_evicted_blocks < 9:
        assert twins.do(decode, running)
    waiting = twins.new(range(1000, 1000 + 13 * BLOCK))
    assert twins.do(probe, waiting) == (12, 12)
    # The first's last 3 blocks, and 2 of the 12.
    twins.do(admit, twins.new(range(4000, 4000 + 5 * BLOCK)))
    assert twins.do(probe, waiting) == (10, 10)


def test_a_block_with_a_window_page_drops_it():
    """Hybrid sliding-window KV: the page that describes an evicted block's old
    content goes with it, so the forward of the prompt that takes the block
    gets a page of its own."""
    pages = []
    for bm in (_one_by_one(make_window_manager(20)), make_window_manager(20)):
        old = Sequence(list(range(20 * BLOCK)), BLOCK)
        assert admit(bm, old) == 0
        bm.swa_prepare([(old, 0, 20 * BLOCK)])
        bm.hash_blocks(old, 20 * BLOCK, start_tokens=0)
        bm.deallocate(old)
        new = Sequence(list(range(1000, 1000 + 20 * BLOCK)), BLOCK)
        assert admit(bm, new) == 0
        blocks, assigned = bm.swa_prepare([(new, 0, 20 * BLOCK)])
        assert set(map(int, blocks)) == set(new.block_table)
        pages.append(list(map(int, assigned)))
    assert pages[0] == pages[1]


class TestOwnPool:
    def test_vacant_blocks_go_before_cached_ones_and_the_coldest_first(self):
        pool = BlockPool(num_blocks=6)
        for block_id, h in ((4, 104), (1, 101), (3, 103)):
            published(pool, block_id, h)
        assert pool.take_fresh(5) == ([0, 2, 5, 4, 1], [104, 101])
        assert pool.lookup(103) == 3 and pool.num_free == 1
        assert pool.eviction_stats()["blocks_evicted"] == 2

    def test_a_block_listed_vacant_twice_is_handed_out_once(self):
        """A block claimed and released while it holds nothing keeps its old
        place in the vacant heap beside the new one."""
        pool = BlockPool(num_blocks=3)
        pool.claim(1)
        pool.free(1)
        assert pool.take_fresh(5) == ([0, 1, 2], [])
        assert pool.num_free == 0

    def test_a_block_filled_since_it_was_listed_vacant_waits_its_turn(self):
        pool = BlockPool(num_blocks=3)
        pool.claim(1)
        pool.publish(1, 7, toks(7))
        pool.free(1)
        assert pool.take_fresh(2) == ([0, 2], [])
        assert pool.lookup(7) == 1

    def test_a_copy_the_index_does_not_name_is_taken_and_not_reported(self):
        pool = BlockPool(num_blocks=2)
        for block_id in (0, 1):  # the same content computed twice
            pool.allocate(block_id)
            pool.publish(block_id, 7, toks(7))
        pool.free(0)
        assert pool.take_fresh(1) == ([0], [])
        assert pool.lookup(7) == 1 and pool.blocks_evicted == 0

    @pytest.mark.parametrize("policy, taken", [("lru", True), ("slru", False)])
    def test_only_plain_lru_hands_out_runs(self, policy, taken):
        pool = BlockPool(num_blocks=4, cache_policy=policy)
        assert (pool.take_fresh(2) is not None) is taken
        assert pool.num_free == (2 if taken else 4)


class TestUmbpPool:
    @pytest.fixture
    def pool(self):
        self.calls = []
        self.model = FakeL1()
        self.evicted = []
        pool = make_pool(
            _Spy(self.model, self.calls), "a", 40, on_evict=self.evicted.append
        )
        for h in range(100, 140):
            block_id = pool.pop()
            pool.allocate(block_id)
            pool.publish(block_id, h, array.array("i", [h] * BLOCK))
            pool.free(block_id)
        pool.flush()
        self.calls.clear()
        self.evicted.clear()
        return pool

    def test_a_run_is_one_grant(self, pool):
        blocks, evicted = pool.take_fresh(36)
        assert len(set(blocks)) == 36 and evicted == list(range(100, 136))
        assert self.calls == ["allocate"] and not self.evicted
        assert all(pool.is_used(block_id) for block_id in blocks)
        assert pool.num_reusable_free == 4 and pool.lookup(136) != -1

    def test_what_a_grant_left_over_is_taken_first(self, pool):
        pool.prepare(3)
        left = [pool.pop(), pool.pop()]
        for block_id in left:
            pool.allocate(block_id)
        blocks, evicted = pool.take_fresh(2)
        assert evicted == [103] and len({*left, *blocks}) == 4

    def test_a_granted_slot_still_held_here_is_an_error(self, pool):
        """It holds no content yet, so the check of what was evicted passes."""
        (held,), _ = pool.take_fresh(1)
        self.model.allocate = lambda *args: ([held], [])
        with pytest.raises(AssertionError):
            pool.take_fresh(1)

    def test_a_grant_that_evicted_other_content_is_an_error(self, pool):
        """The two views differ: serving on would hand out a block that still
        holds what the index names."""
        grant = self.model.allocate

        def allocate(*args):
            slots, evicted = grant(*args)
            return slots, [*evicted[:-1], b"\7" * 8]

        self.model.allocate = allocate
        with pytest.raises(RuntimeError, match="local view diverged"):
            pool.take_fresh(5)
