# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Checkpoint images a UMBP pool keeps once they leave HBM
(`pool_state_images.PoolStateImages`), the pool's counterpart of the Mooncake
Store's state tier for a DSpark draft window kept as per-request state.

An image goes into the pool when it leaves HBM (evicted, or orphaned with its
boundary block), its raw units published under keys of their own and
released; it comes back before admission, claimed whole while its units are
still cached here, or copied in with the prefix's copy from wherever they
went (the store, here); and it is adopted as a READY HBM checkpoint the gate
and the restore read as any other. What a short, failed or vanished image
costs is a lower resume, never a wrong ring.

On a Python model of the UMBP L1 service with a write-through store.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_scheduler_early_pool_copy import _Delayer, _prefills
from test_umbp_ask_async import _Jobs
from test_umbp_l1_pool import UNIT, FakeL1, cache, make_pool, settle, toks

from atom.kv_transfer.offload.mooncake_store import state_tier as store_tier
from atom.kv_transfer.pool.midforward import pool_midforward_hook
from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.pool import (
    FabricFetchInDoubtError,
    UmbpBlockPool,
    UmbpL1Pool,
    make_umbp_block_pool,
)
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine import block_manager as bm_module
from atom.model_engine import pool_state_images
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    ORPHANED,
    PagedStateCheckpointSpec,
    PageUnitCheckpointStore,
)
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.model_engine.state_offload import (
    POOL_IMAGE_NAMESPACE,
    pool_image_unit_hashes,
    state_image_key,
    state_key_prefixes,
)
from atom.model_engine.state_runtime import StateRuntime, StateTransfer

BLOCK = 4
# Three units an image; the ring rebuilt in 16 tokens, read back 12.
SPEC = PagedStateCheckpointSpec(10, 25, "dspark-window-v1:w12r4", image_bytes=25)
REBUILD = StateRebuild(tokens=16, resume_read_tokens=12)
TOKENS = list(range(2000, 2080))


class StoreL1(FakeL1):
    """`FakeL1` with a backing store every published key is written to as it
    is published (`UMBP_L1_DRAM_WRITE=publish`), which a probe counts and a
    copy into held slots reads, as the native service's store tier."""

    def __init__(self):
        super().__init__()
        self.stored: set = set()

    def apply(self, pool_id, kinds, slots, keys, stamp=0):
        keys = list(keys)
        super().apply(pool_id, kinds, slots, keys, stamp)
        group = self.pools[pool_id]["group"]
        published = iter(keys)
        for kind in kinds:
            if kind == 2:
                self.stored.add((group, next(published)))

    def drop(self, pool_id, key: bytes) -> None:
        """The store evicts `key`."""
        self.stored.discard((self.pools[pool_id]["group"], key))

    def fetch(self, pool_id, keys, dst_slots=(), probe_only=False):
        pool = self.pools[pool_id]
        group = pool["group"]
        if probe_only:
            if self.fail_probe:
                raise RuntimeError("UMBP L1 RPC failed: Deadline Exceeded")
            available = 0
            for key in keys:
                if (
                    key not in pool["index"]
                    and self._source(pool_id, key) is None
                    and (group, key) not in self.stored
                ):
                    break
                available += 1
            return [], [], 0, 0, 0, available
        if dst_slots:
            if self.fail_fetch_into:
                raise RuntimeError("copy failed")
            slots = []
            for key, dst in zip(keys, dst_slots):
                source = self._source(pool_id, key)
                if source is None and (group, key) not in self.stored:
                    break
                if pool["state"][dst] != "H":
                    break
                self.copies.append((*(source or ("store", key)), pool_id, dst))
                slots.append(dst)
            if self.fetch_keeps is not None:
                slots = slots[: self.fetch_keeps]
            return slots, [], len(slots), len(slots) * UNIT, 0, 0
        return super().fetch(pool_id, keys, dst_slots, probe_only)


def _key(h: int) -> bytes:
    return h.to_bytes(8, "little")


def _held_as_seen(pool) -> None:
    """The service holds exactly what this view holds or was granted, and
    keys exactly the KV and image units this view knows."""
    pool.flush()
    state = pool._client.pools[pool.pool_id]
    held = {s for s in range(pool.num_blocks) if state["state"][s] == "H"}
    assert held == pool._used | set(pool._stash) | pool._granted | (
        {0} if pool._null_slot else set()
    )
    for slot in range(pool.num_blocks):
        key = state["key"][slot]
        if pool._indexed(slot):
            assert key == _key(pool.blocks[slot].hash), slot
        elif slot in pool._image_units:
            assert key == _key(pool._image_units[slot]), slot
        else:
            assert key is None, slot


def _wait(pool, owner):
    deadline = time.monotonic() + 10
    while pool.fetch_pending(owner):
        assert time.monotonic() < deadline, "the copy never landed"
        time.sleep(0.001)
        pool.poll_fetches()


class _Ask:
    """An image ask (`PoolImageAsk`'s interface), recording what the pool
    reports."""

    def __init__(self, candidates, kv_blocks=0, owner="ask"):
        self.candidates = candidates
        self.kv_blocks = kv_blocks
        self.unit_owner = ("state-transfer", owner)
        self.got, self.lost_ = [], []

    def landed(self, h, unit_ids):
        self.got.append((h, list(unit_ids)))

    def lost(self, h, why):
        self.lost_.append((h, why))


def _spilled(model, name="p", n=16, units=3, h=0xA1):
    """A pool with raw units whose image `h` was spilled: returns the pool,
    the image's keys and the units it was spilled from."""
    pool = make_pool(model, name, n, raw_units=True)
    keys = list(range(900 + h, 900 + h + units))
    ids = pool.reserve_units(units, "store")
    assert pool.spill_units(ids, "store", keys)
    settle(pool)
    return pool, keys, ids


BOUNDARY = 11


def _two_copies(model, n, *, copy_first=False, hash_=BOUNDARY):
    """A pool of `n` blocks with KV block `hash_` cached and an image twice:
    spilled once, and stored again since in raw units still held, which the
    eviction of KV `BOUNDARY` spills in turn, as `BlockManager` does. The KV
    block is the colder one, or with `copy_first` the older copy. Returns the
    pool, the image's keys, the older units and the newer ones."""
    keys = [101, 102, 103]

    def evicted(h):
        if h == BOUNDARY:
            assert pool.spill_units(new, "again", keys)

    pool = make_pool(model, "p", n, raw_units=True, on_evict=evicted, grant_batch=1)
    if not copy_first:
        cache(pool, [hash_])
    old = pool.reserve_units(3, "store")
    assert pool.spill_units(old, "store", keys)
    # Taken from the vacant blocks: neither is spent yet.
    new = pool.reserve_units(3, "again")
    if copy_first:
        cache(pool, [hash_])
    settle(pool)
    assert pool.image_unit_slots(keys) == old and pool.lookup(hash_) != -1
    return pool, keys, old, new


# --- the pool's image units ---------------------------------------------------


class TestImageUnits:
    def test_a_spilled_image_is_cached_under_its_keys_outside_the_kv_index(self):
        model = StoreL1()
        evicted = []
        pool = make_pool(model, "p", 8, raw_units=True, on_evict=evicted.append)
        assert pool.carries_unit_images
        ids = pool.reserve_units(3, "store")
        keys = [11, 12, 13]
        assert pool.spill_units(ids, "store", keys)
        pool.flush()
        state = model.pools["p"]
        assert [state["state"][i] for i in ids] == ["C"] * 3
        assert [state["key"][i] for i in ids] == [_key(k) for k in keys]
        assert all((state["group"], _key(k)) in model.stored for k in keys)
        # Free space like vacant blocks: nothing a prefix hit could claim.
        assert pool.num_free == 8 and pool.num_used == 0
        assert pool.num_reusable_free == 0 and pool.num_indexed == 0
        assert pool.image_unit_slots(keys) == ids
        stats = pool.eviction_stats()
        assert stats["image_units_cached"] == 3 and stats["image_units_spilled"] == 3
        # A grant spends them as any cached slot, with no KV eviction reported.
        for _ in range(8):
            pool.allocate(pool.pop())
        assert pool.image_unit_slots(keys) == [None] * 3
        assert evicted == [] and pool.blocks_evicted == 0
        assert pool.eviction_stats()["image_units_evicted"] == 3

    def test_a_pool_without_raw_units_keeps_no_image(self):
        pool = make_pool(StoreL1(), "kv", 4)
        assert not pool.carries_unit_images
        assert not pool.spill_units([], "store", [])
        assert pool.claim_image_units([1], "x") is None

    def test_an_image_still_cached_is_claimed_back_whole_or_not_at_all(self):
        model = StoreL1()
        pool, keys, ids = _spilled(model)
        assert pool.claim_image_units(keys + [77], "back") is None
        assert pool.num_used == 0
        units = pool.claim_image_units(keys, "back")
        assert units == ids and pool.num_used == 3
        pool.flush()
        state = model.pools["p"]
        # Held with their keys: released, they are cached under them again.
        assert [state["state"][i] for i in units] == ["H"] * 3
        assert [state["key"][i] for i in units] == [_key(k) for k in keys]
        pool.release_units(units, "back")
        pool.flush()
        assert [state["state"][i] for i in units] == ["C"] * 3
        assert pool.image_unit_slots(keys) == ids

    def test_spilling_a_key_again_moves_it_to_the_new_units(self):
        model = StoreL1()
        pool, keys, old = _spilled(model)
        new = pool.reserve_units(3, "again")
        assert pool.spill_units(new, "again", keys)
        pool.flush()
        state = model.pools["p"]
        assert pool.image_unit_slots(keys) == new
        assert [state["state"][i] for i in old] == ["V"] * 3

    @pytest.mark.parametrize("taken", [1, 2, 3, 4])
    @pytest.mark.parametrize("copy_first", [False, True], ids=["block", "copy"])
    def test_one_grant_takes_the_boundary_block_and_an_older_copy(
        self, taken, copy_first
    ):
        """The block's eviction spills the image (`_two_copies`) while the
        grant that took it is being read: what UMBP evicted there still counts
        under the keys the image's newer units now have."""
        model = StoreL1()
        pool, keys, old, new = _two_copies(model, 8, copy_first=copy_first)
        assert pool.num_free == 5
        # The vacant block, then the cached ones, coldest first.
        assert pool._refill(1 + taken)
        if copy_first and taken < 4:  # the block is still here
            left = [None] * taken + old[taken:]
            assert pool.image_unit_slots(keys) == left
            _held_as_seen(pool)
            return
        assert pool.image_unit_slots(keys) == new
        _held_as_seen(pool)
        settle(pool)
        assert pool.claim_image_units(keys, "back") == new
        _held_as_seen(pool)

    def test_a_fetch_empties_the_boundary_block_and_an_older_copy(self):
        """The same in the one call of the foreground `fetch`."""
        model = StoreL1()
        cache(make_pool(model, "a", 8), [1, 2, 3, 4, 5, 6])
        pool, keys, _, new = _two_copies(model, 8)
        model.fetch_keeps = 5  # its last copy fails: emptied, not filled
        assert pool.fetch([1, 2, 3, 4, 5, 6], lambda i: toks(i)) == 5
        assert pool.image_unit_slots(keys) == new
        _held_as_seen(pool)

    def test_a_block_kept_in_the_private_part_can_spend_a_boundary_block(self):
        """Shared first: what a grant reclaims moves into the private part,
        and the private block that takes is a boundary block. Its image is
        spilled before the slot being kept has even left the index."""
        model = StoreL1()
        umbp, keys, _, new = _two_copies(model, 8, hash_=21)
        private = BlockPool(1, on_evict=umbp._on_evict)
        block_id = private.pop()
        private.allocate(block_id)
        private.publish(block_id, BOUNDARY, toks(BOUNDARY))
        private.free(block_id)
        pool = UmbpBlockPool(private, umbp, 1, "shared")
        umbp._refill(umbp.num_free)
        assert pool.blocks_kept == 1 and pool.holds(21) and not pool.holds(BOUNDARY)
        assert umbp.image_unit_slots(keys) == new
        _held_as_seen(umbp)

    def test_a_clear_forgets_every_image(self):
        pool, keys, _ = _spilled(StoreL1())
        pool.clear_index()
        assert pool.image_unit_slots(keys) == [None] * 3
        assert pool.eviction_stats()["image_units_cached"] == 0


class TestImageLeg:
    """An image that rides a copy (`fetch_async`'s `image`)."""

    def _evicted(self, model):
        """Image 0xA1 spilled, then spent from this pool: in the store alone."""
        pool, keys, _ = _spilled(model)
        for _ in range(16):
            pool.allocate(pool.pop())
        for block_id in range(16):
            pool.free(block_id)
        assert pool.image_unit_slots(keys) == [None] * 3
        return pool, keys

    def test_an_image_only_copy_lands_as_raw_units_of_the_asker(self):
        model = StoreL1()
        pool, keys = self._evicted(model)
        ask = _Ask([(0, 0xA1, keys)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        assert pool.fetch_size("req") == 3
        _wait(pool, "req")
        ((h, units),) = ask.got
        assert h == 0xA1 and len(units) == 3 and ask.lost_ == []
        assert [pool._raw_unit_owner[u] for u in units] == [
            (ask.unit_owner, i) for i in range(3)
        ]
        # Into fresh slots, from the store: nothing indexed under the keys.
        assert all(model.copies[-i - 1][0] == "store" for i in range(3))
        assert pool.image_unit_slots(keys) == [None] * 3

    def test_the_image_rides_the_prefix_copy_and_the_kv_stops_at_its_boundary(self):
        model = StoreL1()
        pool, keys = self._evicted(model)
        other = make_pool(model, "other", 16)
        chain = [5001, 5002, 5003, 5004, 5005]
        cache(other, chain)
        # The image's boundary is three blocks into the asked chain.
        ask = _Ask([(3, 0xA1, keys)], kv_blocks=1)
        assert pool.fetch_async("req", chain, toks, image=ask)
        assert pool.fetch_size("req") == 3 + 3
        _wait(pool, "req")
        assert [pool.lookup(h) != -1 for h in chain] == [True] * 3 + [False] * 2
        assert len(ask.got) == 1

    def test_the_rightmost_image_the_copy_reaches_is_chosen(self):
        model = StoreL1()
        pool, keys = self._evicted(model)
        far = [1201, 1202, 1203]  # never stored anywhere
        other = make_pool(model, "other", 16)
        cache(other, [7001, 7002])
        ask = _Ask([(5, 0xB2, far), (4, 0xC3, far), (2, 0xA1, keys)])
        assert pool.fetch_async("req", [7001, 7002, 7003], toks, image=ask)
        # 0xB2 and 0xC3 lie past the two blocks other pools hold: not probed,
        # so not stale, and reported as the copy is on its way: it does not
        # bring them.
        assert ask.lost_ == [(0xB2, "unchosen"), (0xC3, "unchosen")]
        _wait(pool, "req")
        assert [h for h, _ in ask.got] == [0xA1]

    def test_a_candidate_the_copy_does_not_bring_is_reported_at_once(self):
        """The pool brings one candidate at most: every other one is
        reported as the ask is made, so a request waiting for it does not
        wait for a copy that will not bring it."""
        model = StoreL1()
        pool, keys, _ = _spilled(model)
        more = [2001, 2002, 2003]
        ids = pool.reserve_units(3, "store")
        assert pool.spill_units(ids, "store", more)
        settle(pool)
        for _ in range(16):
            pool.allocate(pool.pop())
        for block_id in range(16):
            pool.free(block_id)
        ask = _Ask([(0, 0xA1, keys), (0, 0xB2, more)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        assert ask.lost_ == [(0xB2, "unchosen")] and ask.got == []
        _wait(pool, "req")
        assert [h for h, _ in ask.got] == [0xA1]
        # An ask that fails brings none of them.
        model.fail_probe = True
        ask = _Ask([(1, 0xB2, more)], owner="again")
        assert not pool.fetch_async("again", [5001], toks, image=ask)
        assert ask.lost_ == [(0xB2, "unchosen")] and pool.probe_failures == 1

    @pytest.mark.parametrize(
        "stop, why",
        [(1, "untried"), (3, "failed"), ("raise", "untried")],
        ids=["in_the_kv", "at_the_units", "raised"],
    )
    def test_only_a_copy_that_reached_the_units_failed_the_image(self, stop, why):
        """A copy stops at the first key it cannot bring, and the image's
        units follow the KV: stopped in the KV (or raising, with no word of
        where), it never tried them, so the image is `untried`, not `failed`
        (which takes it out of the catalogue)."""
        model = StoreL1()
        pool, keys = self._evicted(model)
        other = make_pool(model, "other", 16)
        chain = [5001, 5002, 5003]
        cache(other, chain)
        ask = _Ask([(3, 0xA1, keys)])
        if stop == "raise":
            model.fail_fetch_into = True
        else:
            model.fetch_keeps = stop
        assert pool.fetch_async("req", chain, toks, image=ask)
        _wait(pool, "req")
        assert ask.got == [] and ask.lost_ == [(0xA1, why)]
        assert pool._raw_unit_owner == {} and pool.image_units_fetched == 0
        group = model.pools["p"]["group"]
        assert all((group, _key(k)) in model.stored for k in keys)
        _held_as_seen(pool)

    def test_the_units_a_copy_brings_are_counted_apart_from_its_kv(self, caplog):
        model = StoreL1()
        pool, keys = self._evicted(model)
        other = make_pool(model, "other", 16)
        chain = [5001, 5002, 5003]
        cache(other, chain)
        ask = _Ask([(3, 0xA1, keys)])
        assert pool.fetch_async("req", chain, toks, image=ask)
        # Blocks the copy takes, and of them the image's units.
        assert pool.fetch_size("req") == 6 and pool.fetch_image_units("req") == 3
        with caplog.at_level(logging.INFO, logger="atom"):
            _wait(pool, "req")
        assert len(ask.got) == 1
        assert pool.blocks_fetched == 3 and pool.bytes_fetched == 3 * UNIT
        assert pool.image_units_fetched == 3 and pool.image_bytes_fetched == 3 * UNIT
        assert pool.eviction_stats()["blocks_fetched"] == 3
        assert "fetched 3 of 3 blocks and 3 image units from peer pools" in caplog.text

    def test_a_short_image_is_dropped_before_any_unit_is_granted(self):
        model = StoreL1()
        pool, keys = self._evicted(model)
        model.drop("p", _key(keys[1]))
        ask = _Ask([(0, 0xA1, keys)])
        assert not pool.fetch_async("req", [], lambda i: None, image=ask)
        assert ask.lost_ == [(0xA1, "stale")] and ask.got == []
        assert pool.num_used == 0 and pool.copy_asks_empty == 1

    def test_a_partial_landing_gives_the_units_back_and_reports_the_image(self):
        model = StoreL1()
        pool, keys = self._evicted(model)
        model.fetch_keeps = 2
        ask = _Ask([(0, 0xA1, keys)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        _wait(pool, "req")
        assert ask.lost_ == [(0xA1, "failed")] and ask.got == []
        assert pool.num_used == 0 and pool._raw_unit_owner == {}
        _held_as_seen(pool)

    def test_pieces_still_cached_here_are_claimed_and_the_rest_copied(self):
        model = StoreL1()
        pool, keys, ids = _spilled(model)
        # The grant evicts the image's first unit only (least recently released).
        taken = []
        while pool.image_unit_slots(keys)[0] is not None:
            taken.append(pool.pop())
            pool.allocate(taken[-1])
        for block_id in taken:
            pool.free(block_id)  # vacant: room for the copy
        slots = pool.image_unit_slots(keys)
        assert slots[0] is None and slots[1:] == ids[1:]
        ask = _Ask([(0, 0xA1, keys)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        assert pool.fetch_size("req") == 1
        _wait(pool, "req")
        ((_, units),) = ask.got
        # The two pieces still here are its own units; the first came from
        # the store into a fresh one.
        assert units[1:] == ids[1:]
        assert model.copies[-1] == ("store", _key(keys[0]), "p", units[0])
        assert [pool._raw_unit_owner[u] for u in units] == [
            (ask.unit_owner, i) for i in range(3)
        ]

    def test_a_copy_started_before_a_clear_brings_no_image(self):
        model = StoreL1()
        pool, keys = self._evicted(model)
        ask = _Ask([(0, 0xA1, keys)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        pool.clear_index()
        _wait(pool, "req")
        # Not the image's failure: it is gone with the clear anyway.
        assert ask.got == [] and ask.lost_ == [(0xA1, "abandoned")]
        assert pool.num_used == 0

    def test_an_unknown_fabric_completion_keeps_the_units_held(self):
        model = StoreL1()
        pool, keys = self._evicted(model)
        pool._fabric = True
        model.fail_fetch_into = True
        ask = _Ask([(0, 0xA1, keys)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        deadline = time.monotonic() + 10
        with pytest.raises(FabricFetchInDoubtError):
            while time.monotonic() < deadline:
                time.sleep(0.001)
                pool.poll_fetches()
        assert pool.num_used == 3 and ask.got == [] and ask.lost_ == []


class TestImageLegOffThread:
    """ATOM_POOL_ASK_ASYNC: the probes and the grant on the ask threads."""

    @pytest.fixture
    def pool(self, monkeypatch):
        monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
        model = StoreL1()
        pool, keys, _ = _spilled(model)
        for _ in range(16):
            pool.allocate(pool.pop())
        for block_id in range(16):
            pool.free(block_id)
        pool.flush()  # as the pass that freed them ends
        jobs = _Jobs()
        pool._ask_executor = jobs
        return pool, keys, jobs

    def test_the_answer_is_committed_on_the_scheduler_thread(self, pool):
        pool, keys, jobs = pool
        ask = _Ask([(0, 0xA1, keys)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        assert pool.ask_pending("req") and pool.fetch_size("req") == 3
        jobs.run()
        _wait(pool, "req")
        assert [h for h, _ in ask.got] == [0xA1]

    def test_what_the_answer_does_not_bring_is_reported_at_its_commit(self, pool):
        pool, keys, jobs = pool
        far = [1201, 1202, 1203]  # never stored anywhere
        ask = _Ask([(0, 0xA1, keys), (0, 0xC3, far)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        # Out: either may come, and at most the larger image's units.
        assert ask.lost_ == [] and pool.fetch_image_units("req") == 3
        jobs.run()
        pool.poll_fetches()
        assert ask.lost_ == [(0xC3, "unchosen")]
        assert pool.fetch_size("req") == 3 and pool.fetch_image_units("req") == 3
        _wait(pool, "req")
        assert [h for h, _ in ask.got] == [0xA1]
        # Kept for the copy budget until its request is admitted or gone.
        assert pool.fetch_size("req") == 3 and pool.fetch_image_units("req") == 3
        pool.release_landed("req")
        assert pool.fetch_size("req") == 0 and pool.fetch_image_units("req") == 0

    def test_a_unit_taken_here_while_the_grant_was_out_drops_the_image(self, pool):
        pool, keys, jobs = pool
        ask = _Ask([(0, 0xA1, keys)])
        assert pool.fetch_async("req", [], lambda i: None, image=ask)
        # Before the grant runs: a request takes the lowest vacant block,
        # which the grant would hand out first.
        mine = pool.pop()
        pool.allocate(mine)
        pool.free(mine)
        jobs.run()
        pool.poll_fetches()
        _wait(pool, "req")
        # The view stays exact whichever way it went, and an image whose
        # destination went elsewhere is no loss of the image.
        assert ask.got or ask.lost_ == [(0xA1, "touched")]
        _held_as_seen(pool)


# --- keys -----------------------------------------------------------------------


def test_the_image_key_names_an_image_as_the_store_tier_does():
    """One naming for the two backends: the Store's keys are byte for byte
    what they were, and a pool's unit keys hash an image key of the same
    form, under a namespace of its own and this process's incarnation."""
    assert store_tier.state_key_prefixes is state_key_prefixes
    assert store_tier._image_key is state_image_key
    prefix = state_key_prefixes("atomkv1-m31", 1, 2, "pp2-joint:x")[0]
    assert prefix.startswith("atomkv1-m31/w1of2/state-")
    assert state_image_key(prefix, 0xABC) == f"{prefix}/{0xABC:016x}"
    mine = state_key_prefixes(f"{POOL_IMAGE_NAMESPACE}/{1:016x}", 0, 1, "lay")[0]
    other = state_key_prefixes(f"{POOL_IMAGE_NAMESPACE}/{2:016x}", 0, 1, "lay")[0]
    stage = state_key_prefixes(f"{POOL_IMAGE_NAMESPACE}/{1:016x}", 0, 1, "lay2")[0]
    units = pool_image_unit_hashes(mine, 7, 9)
    assert len(set(units)) == 9 and all(0 <= u < 1 << 64 for u in units)
    assert not set(units) & set(pool_image_unit_hashes(other, 7, 9))
    assert not set(units) & set(pool_image_unit_hashes(stage, 7, 9))
    assert pool_image_unit_hashes(mine, 7, 9) == units


# --- the store's sink -----------------------------------------------------------


class _Sink:
    def __init__(self, takes=False):
        self.calls, self.takes = [], takes

    def __call__(self, record, owner):
        self.calls.append((record.prefix_hash, record.fate, record.boundary_blocks))
        return self.takes


def _store(units=40):
    from atom.model_engine.block_pool import BlockPool

    store = PageUnitCheckpointStore(BlockPool(units, reserve_null_block=True), SPEC)
    store.image_sink = _Sink()
    return store


def test_only_an_image_leaving_hbm_is_offered_to_the_sink():
    store = _store()
    for h in (1, 2, 3, 4):
        assert store.begin_store(h, src_slot=0, boundary_blocks=10 + h)
    store.complete_inflight()
    # Evicted for room, and orphaned with its boundary block: offered.
    store._evict(store.lookup(1))
    store.unindex(2)
    # Pinned while orphaned: offered once the pin goes.
    checkpoint = store.pin_admission(3)
    store.unindex(3)
    assert [c[0] for c in store.image_sink.calls] == [1, 2]
    store.release_admission_pin(checkpoint)
    assert store.image_sink.calls == [
        (1, "evicted", 11),
        (2, ORPHANED, 12),
        (3, ORPHANED, 13),
    ]
    # Dropped before it was READY, or cleared: never.
    assert store.begin_store(5, src_slot=0)
    store.unindex(5)
    store.complete_inflight()
    store.clear()
    assert [c[0] for c in store.image_sink.calls] == [1, 2, 3]
    assert store.pool.num_used == 0


def test_a_sink_that_takes_the_units_releases_them_itself():
    store = _store()
    store.image_sink = _Sink(takes=True)
    assert store.begin_store(1, src_slot=0)
    store.complete_inflight()
    used = store.pool.num_used
    store._evict(store.lookup(1))
    assert store.pool.num_used == used  # the sink's to release


def test_demotion_is_kept_on_the_record_until_a_restore_or_touch():
    store = _store()
    assert store.begin_store(1, src_slot=0)
    store.complete_inflight()
    checkpoint = store.lookup(1)
    assert store.demote(1) and store.records[checkpoint].demoted
    store.touch(1)
    assert not store.records[checkpoint].demoted
    assert store.demote(1)
    assert store.begin_restore(1, dst_slot=2)
    assert not store.records[checkpoint].demoted


def test_a_reserved_transfer_is_still_reserved_as_before():
    """`reserve_transfer_units` now takes its units through
    `take_transfer_units`; what it reserves and refuses is unchanged."""
    from atom.model_engine.block_pool import BlockPool
    from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointCoordinator

    coordinator = PagedStateCheckpointCoordinator(
        BlockPool(12, reserve_null_block=True), SPEC, enabled=True
    )
    units = coordinator.reserve_transfer_units("load-1")
    assert len(units) == 3 and coordinator.reserve_transfer_units("load-1") is None
    with pytest.raises(ValueError):
        coordinator.reserve_transfer_units(None)
    assert coordinator.adopt_transfer_units("load-1", 0x5, boundary_blocks=7)
    record = coordinator.store.records[coordinator.store.lookup(0x5)]
    assert record.boundary_blocks == 7
    assert coordinator.take_transfer_units("t", lambda: None) is None
    assert coordinator.take_transfer_units("t", lambda: [1]) == (1,)


# --- through the block manager --------------------------------------------------


@pytest.fixture
def pools(monkeypatch):
    """`BlockManager` gets a `UmbpBlockPool` over one model of the service
    with a store; a config's `umbp_fetch` and `umbp_ratio` say how."""
    model = StoreL1()
    made = iter(range(16))

    def l1_pool(config, settings, num_blocks, **kwargs):
        return make_pool(model, f"rank{next(made)}", num_blocks, **kwargs)

    def make(config, num_blocks, *, on_evict=None, on_remap=None, **kwargs):
        fetch = getattr(config, "umbp_fetch", True)
        settings = UmbpPoolSettings(
            address="unix:///unused",
            fetch=fetch,
            share_ratio=getattr(config, "umbp_ratio", 1.0),
        )
        pool = make_umbp_block_pool(
            config,
            settings,
            num_blocks,
            on_evict=on_evict,
            on_remap=on_remap,
            reserve_null_block=kwargs.get("reserve_null_block", False),
        )
        pool.umbp.shares_content = fetch
        return pool

    monkeypatch.setattr(umbp_pool, "make_umbp_l1_pool", l1_pool)
    monkeypatch.setattr(bm_module, "make_block_pool", make)
    return model


def _p(num_blocks=24, **overrides):
    return BlockManager(
        MockConfig(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=num_blocks,
            enable_prefix_caching=True,
            pool_entries={"state": 4},
            state_checkpoint_interval_tokens=-1,
            state_rebuild=REBUILD,
            **overrides,
        ),
        state_runtime=StateRuntime(
            transfer=StateTransfer.copy(SPEC.layout_id), checkpoint_spec=SPEC
        ),
    )


def _seq(tokens):
    return Sequence(tokens, BLOCK, has_per_req_cache=True)


def _admit(bm, seq):
    bm.shared_prefix_pending(seq)
    deadline = time.monotonic() + 10
    while bm.kv.fetch_pending(seq.id):
        assert time.monotonic() < deadline
        time.sleep(0.001)
        bm.kv.poll_fetches()
    hit = bm.can_allocate(seq)
    assert hit >= 0 and bm.allocate(seq, hit)
    return hit


def _prefill(bm, seq):
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        start = seq.num_cached_tokens
        end = bm.checkpoint_cut(seq, start, seq.num_prompt_tokens)
        end = end or seq.num_prompt_tokens
        bm.hash_blocks(seq, end - start, start_tokens=start)
        seq.num_cached_tokens = end
        bm.take_state_maintenance_ops()
        bm.complete_previous_state_batch()


def _turn(bm, tokens):
    """A prompt prefilled on `bm`: its prompt-end image, then it finishes."""
    seq = _seq(tokens)
    _admit(bm, seq)
    _prefill(bm, seq)
    bm.deallocate(seq)
    return chained_block_hashes(tokens, BLOCK, 0, len(tokens) // BLOCK, -1)


def _evict_images(bm):
    """Spend every HBM image for room."""
    store = bm.paged_state_checkpoints.store
    while store.hash_to_checkpoint:
        assert store.ensure_free_units(bm.kv.num_free + 1)


def _spend_pool(bm, holding=None):
    """Spend every free block of `bm`'s pool, so what it cached is in the
    store alone; but `holding`'s prompt, held by a request meanwhile."""
    holder = None
    if holding is not None:
        holder = Sequence(holding, BLOCK)
        bm.copies_suppressed = True
        bm.allocate(holder, bm.can_allocate(holder))
        bm.copies_suppressed = False
    taken = []
    while bm.kv.num_free:
        taken.append(bm.kv.pop())
        bm.kv.allocate(taken[-1])
    for block_id in taken:
        bm.kv.free(block_id)
    if holder is not None:
        bm.deallocate(holder)
    bm.kv.flush()  # as the pass that freed them ends


def _passes(bm, seqs, jobs=None):
    """Scheduling passes until none of `seqs` is held back for a copy: each
    commits the asks answered off this thread (`jobs`, ATOM_POOL_ASK_ASYNC),
    indexes what landed and asks `shared_prefix_pending` for every one, as
    Phase 2 does."""
    deadline = time.monotonic() + 10
    while True:
        while jobs is not None and jobs.jobs:
            jobs.run()
        bm.kv.poll_fetches()
        pending = [seq for seq in seqs if bm.shared_prefix_pending(seq)]
        bm.kv.flush()  # as the pass ends
        if not pending:
            return
        assert time.monotonic() < deadline, "a copy never landed"
        time.sleep(0.001)


def _two_images_in_the_store(bm):
    """One session's prompt-end images at 20 and 36 tokens, spilled and then
    spent from the pool: in the store alone, the session's KV still here."""
    short = _turn(bm, TOKENS[:24])[4]
    long_ = _turn(bm, TOKENS[:40])[8]
    _evict_images(bm)
    _spend_pool(bm, holding=TOKENS[:40])
    images = bm.state_images
    for h in (short, long_):
        assert images.catalogue.could_serve(h)
        assert bm.kv.image_unit_slots(images.unit_hashes(h)) == [None] * 3
    return short, long_


def _first_image_copy_stops_after(bm, image: int, n: int) -> None:
    """The first copy that carries image `image`'s units lands its first `n`
    keys only, as one that cannot bring the next stops there."""
    client = bm.kv.umbp._client
    fetch = client.fetch
    units = {_key(k) for k in bm.state_images.unit_hashes(image)}
    stopped = []

    def fetch_stopping_once(pool_id, keys, dst_slots=(), probe_only=False):
        if dst_slots and not stopped and units & set(keys):
            stopped.append(pool_id)
            keys, dst_slots = list(keys)[:n], list(dst_slots)[:n]
        return fetch(pool_id, keys, dst_slots, probe_only)

    client.fetch = fetch_stopping_once


def _left_waiting(bm, image):
    """Two requests over the prefix of image `image`, whose KV and units
    only the store holds: `first` asks for both, and its copy stops in the
    KV (`_first_image_copy_stops_after`); `second` waits for `first`'s image
    while its own copy brings the KV. Returns them."""
    _first_image_copy_stops_after(bm, image, 2)
    first, second = _seq(TOKENS[:40] + [7] * 8), _seq(TOKENS[:40] + [8] * 8)
    assert bm.shared_prefix_pending(first)
    assert bm.shared_prefix_pending(second)
    assert bm.state_images.waits(second)
    assert bm.shared_copy_blocks(second) == 9
    return first, second


def _land_copies(bm, seqs):
    """Index what the copies of `seqs` bring once landed, asking nothing."""
    deadline = time.monotonic() + 10
    while any(bm.kv.fetch_pending(seq.id) for seq in seqs):
        assert time.monotonic() < deadline, "a copy never landed"
        time.sleep(0.001)
        bm.kv.poll_fetches()


def _count_probes(model) -> list[int]:
    """The keys of each probe the service answers from now on."""
    probes = []
    fetch = model.fetch

    def counting(pool_id, keys, dst_slots=(), probe_only=False):
        if probe_only:
            probes.append(len(keys))
        return fetch(pool_id, keys, dst_slots, probe_only)

    model.fetch = counting
    return probes


def test_an_image_leaving_hbm_stays_in_the_pool_and_is_claimed_back(pools):
    p = _p()
    images = p.state_images
    assert images is not None and p.kv.units_ride_pool
    chain = _turn(p, TOKENS[:40])
    image = chain[8]  # the anchor: 36 tokens, nine blocks
    assert p.paged_state_checkpoints.contains(image)
    kv_events = p.total_evicted_blocks
    _evict_images(p)
    assert not p.paged_state_checkpoints.contains(image)
    assert images.catalogue.could_serve(image)
    fates = p.state_checkpoint_fates()
    assert fates["image_spills"] == 1 and fates["state_offload_indexed"] == 1
    assert p.total_evicted_blocks == kv_events
    keys = images.unit_hashes(image)
    assert None not in p.kv.image_unit_slots(keys)

    asks = p.kv.umbp.copy_asks
    nxt = _seq(TOKENS[:40] + [7] * 8)
    assert _admit(p, nxt) == 9
    assert p.kv.umbp.copy_asks == asks  # claimed back: no ask at all
    assert p.state_checkpoint_fates()["image_claims"] == 1
    (restore,) = p.take_state_maintenance_ops().checkpoint_restores
    assert restore.dst_slot == nxt.state_slot
    # Admitted: the hold went, the restore's pin is what keeps it.
    assert images._admission == {}


def test_an_image_spent_from_the_pool_comes_back_from_the_store(pools):
    p = _p()
    chain = _turn(p, TOKENS[:40])
    _evict_images(p)
    # A request holds the prompt while the rest of the pool is spent.
    holder = Sequence(TOKENS[:40], BLOCK)
    p.copies_suppressed = True
    p.allocate(holder, p.can_allocate(holder))
    p.copies_suppressed = False
    taken = []
    while p.kv.num_free:
        taken.append(p.kv.pop())
        p.kv.allocate(taken[-1])
    for block_id in taken:
        p.kv.free(block_id)
    p.deallocate(holder)
    keys = p.state_images.unit_hashes(chain[8])
    assert p.kv.image_unit_slots(keys) == [None] * 3

    nxt = _seq(TOKENS[:40] + [7] * 8)
    assert p.shared_prefix_pending(nxt)
    assert p.shared_copy_blocks(nxt) == 3  # the image's units, no KV
    assert _admit(p, nxt) == 9
    fates = p.state_checkpoint_fates()
    assert fates["image_fetches"] == 1 and fates["state_offload_loads_completed"] == 1
    (restore,) = p.take_state_maintenance_ops().checkpoint_restores
    assert len(restore.unit_ids) == 3


def test_a_vanished_image_leaves_the_catalogue_and_the_hit_rebuilds_lower(pools):
    p = pools
    p = _p()
    chain = _turn(p, TOKENS[:40])
    _evict_images(p)
    keys = p.state_images.unit_hashes(chain[8])
    holder = Sequence(TOKENS[:40], BLOCK)
    p.copies_suppressed = True
    p.allocate(holder, p.can_allocate(holder))
    p.copies_suppressed = False
    taken = []
    while p.kv.num_free:
        taken.append(p.kv.pop())
        p.kv.allocate(taken[-1])
    for block_id in taken:
        p.kv.free(block_id)
    p.deallocate(holder)
    pools_model = p.kv.umbp._client
    pools_model.drop(p.kv.umbp.pool_id, _key(keys[2]))

    nxt = _seq(TOKENS[:40] + [7] * 8)
    assert _admit(p, nxt) == 0  # no image, and the rebuild rung lies within
    fates = p.state_checkpoint_fates()
    assert fates["image_verify_misses"] == 1
    assert not p.state_images.catalogue.could_serve(chain[8])


def test_a_demoted_short_or_cleared_image_does_not_stay(pools):
    # The prompt-end anchors alone, no demand rung beside them.
    p = _p(state_checkpoint_demand=False)
    images = p.state_images
    chain = _turn(p, TOKENS[:16])  # its anchor holds 12 tokens: short
    assert p.paged_state_checkpoints.contains(chain[2])
    _evict_images(p)
    assert images.spills == 0 and images.spills_skipped_short == 1
    long_chain = _turn(p, TOKENS[:40])
    p.paged_state_checkpoints.store.demote(long_chain[8])
    _evict_images(p)
    assert images.spills == 0 and images.spills_skipped_demoted == 1
    _turn(p, TOKENS[40:80])
    p.clear_cache()
    assert images.spills == 0 and not images.catalogue.hashes
    assert p.kv.umbp.eviction_stats()["image_units_cached"] == 0


def test_an_orphaned_image_stays_in_the_pool(pools):
    p = _p(num_blocks=16)
    chain = _turn(p, TOKENS[:40])
    image = chain[8]
    # Fresh blocks spend the prompt's: its boundary block takes the image along.
    taken = []
    while p.paged_state_checkpoints.contains(image):
        taken.append(p._fresh_block())
    assert p.state_images.spills == 1
    assert p.state_images.catalogue.could_serve(image)


def test_one_grant_takes_the_boundary_block_and_the_older_copy_of_its_image(pools):
    """An image spilled, computed again and stored again; then one admission
    needs every free block. The boundary block it takes orphans the newer
    image, which goes into the pool under the keys of the older copy the same
    grant took: the pool ends with the newer one whole."""
    bm = _p()
    h = _turn(bm, TOKENS[:24])[4]  # its prompt-end image, 5 of 6 blocks in
    store = bm.paged_state_checkpoints.store
    boundary_blocks = store.records[store.lookup(h)].boundary_blocks
    _evict_images(bm)
    keys = bm.state_images.unit_hashes(h)
    older = bm.kv.image_unit_slots(keys)
    assert not store.contains(h) and None not in older
    # A request whose KV was all here asked no pool, so nothing claimed it.
    assert store.begin_store(h, 0, boundary_blocks)
    store.complete_inflight()
    newer = list(store.records[store.lookup(h)].unit_ids)
    assert not set(newer) & set(older)

    bm.kv.prepare(bm.kv.num_free)

    assert bm.state_images.spills == 2 and not store.contains(h)
    assert bm.kv.image_unit_slots(keys) == newer
    _held_as_seen(bm.kv.umbp)


def test_a_second_request_waits_for_the_image_the_first_brings_in(pools):
    p = _p()
    chain = _turn(p, TOKENS[:40])
    _evict_images(p)
    holder = Sequence(TOKENS[:40], BLOCK)
    p.copies_suppressed = True
    p.allocate(holder, p.can_allocate(holder))
    p.copies_suppressed = False
    taken = []
    while p.kv.num_free:
        taken.append(p.kv.pop())
        p.kv.allocate(taken[-1])
    for block_id in taken:
        p.kv.free(block_id)
    p.deallocate(holder)
    gate = __import__("threading").Event()
    client = p.kv.umbp._client
    fetch = client.fetch

    def held_fetch(pool_id, keys, dst_slots=(), probe_only=False):
        if dst_slots:
            gate.wait(10)
        return fetch(pool_id, keys, dst_slots, probe_only)

    client.fetch = held_fetch
    asks = p.kv.umbp.copy_asks
    first, second = _seq(TOKENS[:40] + [7] * 8), _seq(TOKENS[:40] + [8] * 8)
    assert p.shared_prefix_pending(first)
    assert p.shared_prefix_pending(second)  # waits for `first`'s image
    assert p.kv.umbp.copy_asks == asks + 1
    gate.set()
    assert _admit(p, first) == 9
    assert not p.shared_prefix_pending(second)
    assert p.can_allocate(second) == 9
    del chain


@pytest.mark.parametrize("ask_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("behind", [False, True], ids=["alone", "behind_another"])
def test_a_request_behind_another_ask_gets_the_image_it_gets_alone(
    pools, monkeypatch, ask_async, behind
):
    """Two images of one session, at 20 and 36 tokens, are in the store
    alone. A request sharing both asks first, and its copy brings the longer
    one; a request sharing only the shorter one asks in the same tick and
    resumes on it as it does alone. The first ask does not keep the image it
    leaves behind (its copy reports it unchosen), and a request that waited
    for it while that ask was out (ATOM_POOL_ASK_ASYNC) asks for it itself
    once the answer is in."""
    if ask_async:
        monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    # The prompt-end anchors alone, no demand rung beside them.
    p = _p(state_checkpoint_demand=False)
    _two_images_in_the_store(p)
    jobs = _Jobs() if ask_async else None
    if jobs is not None:
        p.kv.umbp._ask_executor = jobs
    first = _seq(TOKENS[:40] + [7] * 8)
    second = _seq(TOKENS[:24] + [9] * 8)
    waiting = [first, second] if behind else [second]
    for seq in waiting:
        assert p.shared_prefix_pending(seq)
    if behind and ask_async:
        assert p.state_images.waits(second)  # for `first`'s answer
    _passes(p, waiting, jobs)
    if behind:
        assert p.can_allocate(first) == 9
    assert p.can_allocate(second) == 5
    fates = p.state_checkpoint_fates()
    assert fates["image_fetches"] == len(waiting)
    assert fates["image_reasks"] == int(behind and ask_async)


@pytest.mark.parametrize("dropped", ["abandoned", "untried"])
def test_a_request_waiting_for_an_image_another_copy_dropped_asks_itself(
    pools, monkeypatch, dropped
):
    """The copy a request waits for drops the image it chose, which is still
    in the store: its asker went away while the ask was out (`abandoned`,
    ATOM_POOL_ASK_ASYNC), or the copy stopped in the KV ahead of the image's
    units (`untried`). The waiting request asks for the image itself once
    that copy, and its own, is over."""
    if dropped == "abandoned":
        monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    # Room for both requests' first copies.
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    image = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    if dropped == "abandoned":
        _spend_pool(p, holding=TOKENS[:40])
    else:
        _spend_pool(p)  # the KV in the store alone too
        _first_image_copy_stops_after(p, image, 2)
    jobs = _Jobs()
    p.kv.umbp._ask_executor = jobs
    first, second = _seq(TOKENS[:40] + [7] * 8), _seq(TOKENS[:40] + [8] * 8)
    assert p.shared_prefix_pending(first)
    assert p.shared_prefix_pending(second)
    assert p.state_images.waits(second)  # for the image `first` asked for
    # Its own copy meanwhile: the KV up to that image, if not held here.
    assert p.shared_copy_blocks(second) == (0 if dropped == "abandoned" else 9)
    waiting = [first, second]
    if dropped == "abandoned":
        p.deallocate(first)  # aborted while its ask is out
        waiting = [second]
        # The pass that takes the answer in: no copy, the grant handed back.
        # (An ask made before that pass ends could be granted those blocks,
        # changed here meanwhile, and drop its own image leg: `touched`.)
        jobs.run()
        p.kv.poll_fetches()
        p.kv.flush()
    _passes(p, waiting, jobs)
    images = p.state_images
    assert images.catalogue.could_serve(image)
    assert images.reasks == 1
    assert p.can_allocate(second) == 9
    fates = p.state_checkpoint_fates()
    assert fates["image_fetches"] == 1
    assert fates["image_fetches_untried"] == int(dropped == "untried")
    assert fates["image_fetches_failed"] == 0
    assert fates["state_offload_loads_failed"] == 0


@pytest.mark.parametrize("dp", [1, 2])
def test_a_pair_over_one_image_gets_in_with_the_pools_work_under_a_forward(
    pools, monkeypatch, dp
):
    """ATOM_POOL_MIDFORWARD: `second` waits for the image `first` asked for, so
    neither can be scheduled until that ask gets its blocks. Under DP the dummy
    behind the empty pass takes the answer (`PoolMidForward`); one engine sends
    nothing behind it, so its passes take the answers themselves."""
    for name, value in {
        "ATOM_POOL_MIDFORWARD": "1",
        "ATOM_POOL_ASK_ASYNC": "1",
        "ATOM_POOL_ASK_PROBE_ONLY": "1",
        "ATOM_POOL_EARLY_COPY": "1",
        "ATOM_POOL_COPY_INPASS_WAIT_MS": "0",
    }.items():
        monkeypatch.setenv(name, value)
    sched = Scheduler(
        MockConfig(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=48,
            enable_prefix_caching=True,
            pool_entries={"state": 4},
            state_checkpoint_interval_tokens=-1,
            state_rebuild=REBUILD,
            state_checkpoint_demand=False,
            max_num_seqs=8,
        ),
        state_runtime=StateRuntime(
            transfer=StateTransfer.copy(SPEC.layout_id), checkpoint_spec=SPEC
        ),
    )
    p = sched.block_manager
    _two_images_in_the_store(p)
    mgr = SimpleNamespace(
        while_forward=None,
        wake=lambda: None,
        reply_arrived=lambda: False,
        _pending_kv_aggregation=object(),
    )
    engine = SimpleNamespace(
        label="test",
        runner_mgr=mgr,
        scheduler=sched,
        pull_and_process_input_queue=lambda: False,
        _collect_kv_transfer_progress=lambda: None,
    )
    config = SimpleNamespace(
        kv_transfer_config={"kv_role": "kv_producer"},
        parallel_config=SimpleNamespace(data_parallel_size=dp),
    )
    # No blocks granted ahead: a full batch's would be this whole small pool.
    pool_midforward_hook(engine, config)._spare = 0
    first, second = _seq(TOKENS[:40] + [7] * 8), _seq(TOKENS[:40] + [8] * 8)
    sched.add(first)
    sched.add(second)
    deadline = time.monotonic() + 10
    waited = False
    while first.status == SequenceStatus.WAITING:
        assert time.monotonic() < deadline, "never admitted"
        scheduled = _prefills(sched.schedule())
        waited |= p.state_images.waits(second)
        if scheduled or dp > 1:
            mgr.forward_sent()
        time.sleep(0.001)
    assert waited and first.num_cached_tokens == 36


def test_a_second_ask_counts_the_first_copy_as_copied(pools):
    """A request asking again for an image counts what its first copy
    brought as copied, as the first ask did (`_pool_rebuild`): when the image
    turns out gone, its hit rebuilds on those blocks as without the second
    ask. Its counters count the request once: the copied blocks admission
    leaves unclaimed are those of both copies, and the tail its ask leaves
    out is counted at the first."""
    # Room for both requests' first copies.
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    image = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    _spend_pool(p)  # the KV and the image in the store alone
    first, second = _left_waiting(p, image)
    model, pool_id = p.kv.umbp._client, p.kv.umbp.pool_id
    model.drop(pool_id, _key(p.state_images.unit_hashes(image)[2]))
    _passes(p, [first, second])
    fates = p.state_checkpoint_fates()
    assert fates["image_reasks"] == 1 and fates["image_verify_misses"] == 1
    # Its own copy brought the nine blocks: rebuilt past the ring's rung.
    assert p.can_allocate(second) == 8
    assert p.allocate(second, 8)
    funnel = p.checkpoint_funnel()
    # The first copy's nine blocks, eight of them claimed.
    assert funnel["pool_copy_blocks_unclaimed"] == 1
    # The turn's, `first`'s and `second`'s capped tails, each once.
    assert funnel["pool_ask_capped_blocks"] == 3 + 2 + 2


def test_an_ask_again_looks_no_lower_than_the_first_did(pools):
    """What a request's first copy brought is copied blocks to the rebuild
    (`_pool_rebuild`), so its ask again for an image looks past the same
    rebuild rung as the first: an older image below that rung, which the hit
    would never resume from, is neither probed nor copied."""
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    short = _turn(p, TOKENS[:24])[4]
    long_ = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    _spend_pool(p)  # the KV and both images in the store alone
    first, second = _left_waiting(p, long_)
    model, pool_id = p.kv.umbp._client, p.kv.umbp.pool_id
    model.drop(pool_id, _key(p.state_images.unit_hashes(long_)[2]))
    probes = _count_probes(model)
    _passes(p, [first, second])
    fates = p.state_checkpoint_fates()
    assert fates["image_reasks"] == 1 and fates["image_verify_misses"] == 1
    assert probes == [3]  # the longer image's units alone
    assert fates["image_fetches"] == 0
    assert not p.paged_state_checkpoints.contains(short)
    assert p.state_images.catalogue.could_serve(short)
    assert p.can_allocate(second) == 8


@pytest.mark.parametrize("reask", [False, True], ids=["asked_once", "asked_again"])
def test_asking_again_after_the_reask_time_keeps_the_rebuild(pools, reask):
    """ATOM_POOL_COPY_REASK_S asks again for a request whose copy landed
    long ago. The blocks that copy brought are copied blocks still, so the
    hit resumes on the rebuilt state as after the first ask, not from
    scratch; and the tail the ask leaves out is counted once."""
    p = _p(state_checkpoint_demand=False)
    image = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    p.state_images.catalogue.forget(image)  # no image: the rebuild alone
    _spend_pool(p)
    seq = _seq(TOKENS[:40] + [8] * 8)
    _passes(p, [seq])
    if reask:
        p._shared_prefix_reask_s = 0.001
        p._shared_prefix_asked_at[seq] -= 1
        assert p.rearm_shared_prefix(seq)
        _passes(p, [seq])
    assert p.shared_prefix_reasks == int(reask)
    assert p.can_allocate(seq) == 8
    assert p.pool_ask_capped_blocks == 3 + 3  # the turn's, the request's


def test_a_copy_kept_for_a_request_stays_held_through_its_second_ask(
    pools, monkeypatch
):
    """ATOM_POOL_COPY_KEEP_LANDED_S: what a request's first copy brought
    stays held for it while it asks again for an image, so other requests'
    grants cannot take the KV that image's hit needs; the hold goes at its
    admission."""
    monkeypatch.setenv("ATOM_POOL_COPY_KEEP_LANDED_S", "60")
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    image = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    _spend_pool(p)
    first, second = _left_waiting(p, image)
    _passes(p, [first, second])
    assert p.state_images.reasks == 1
    pool = p.kv.umbp
    kept = pool._landed[second.id][0]
    assert kept and all(block_id in pool._used for block_id in kept)
    _spend_pool(p)  # other requests' grants take every free block
    assert p.can_allocate(second) == 9
    assert p.allocate(second, 9)
    assert second.id not in pool._landed


def test_asking_again_after_the_reask_time_keeps_the_landed_hold(pools, monkeypatch):
    """ATOM_POOL_COPY_REASK_S asks again for a request whose copy landed and
    is held for it (ATOM_POOL_COPY_KEEP_LANDED_S). Held blocks are not
    evicted, so the hold stays until the admission, and the hit resumes on
    the rebuilt state whatever other requests' grants take meanwhile."""
    monkeypatch.setenv("ATOM_POOL_COPY_KEEP_LANDED_S", "60")
    p = _p(state_checkpoint_demand=False)
    image = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    p.state_images.catalogue.forget(image)  # no image: the rebuild alone
    _spend_pool(p)
    seq = _seq(TOKENS[:40] + [8] * 8)
    _passes(p, [seq])
    pool = p.kv.umbp
    kept = list(pool._landed[seq.id][0])
    assert len(kept) == 8
    p._shared_prefix_reask_s = 0.001
    p._shared_prefix_asked_at[seq] -= 1
    assert p.rearm_shared_prefix(seq)
    assert not p.shared_prefix_pending(seq)  # nothing left to copy
    assert pool._landed[seq.id][0] == kept
    _spend_pool(p)  # other requests' grants take every free block
    assert p.can_allocate(seq) == 8


def test_an_image_held_for_a_request_stays_held_through_a_rearm(pools):
    """ATOM_POOL_COPY_REASK_S asks again for a request an image was brought
    back for: the image stays held for its admission, the new ask looking
    past it, so room made meanwhile does not spend it."""
    p = _p()
    chain = _turn(p, TOKENS[:40])
    _evict_images(p)
    seq = _seq(TOKENS[:40] + [7] * 8)
    assert not p.shared_prefix_pending(seq)  # claimed back and held for it
    store = p.paged_state_checkpoints.store
    checkpoint = store.lookup(chain[8])
    assert store.records[checkpoint].pin_count == 1
    p._shared_prefix_reask_s = 0.001
    p._shared_prefix_asked_at[seq] -= 1
    assert p.rearm_shared_prefix(seq)
    assert not p.shared_prefix_pending(seq)
    assert store.records[checkpoint].pin_count == 1
    while (victim := store._next_victim()) >= 0:  # room made meanwhile
        store._evict(victim)
    assert store.lookup(chain[8]) == checkpoint
    assert p.can_allocate(seq) == 9


def test_an_ask_again_gets_the_wait_of_the_pass_that_makes_it(pools, monkeypatch):
    """The copy of a request's ask again for an image gets the pass's wait
    (`Scheduler._land_copy_in_pass`) as a first ask's copy does: the wait for
    arriving copies at the top of the pass leaves out a request with no copy
    of its own in flight. Here ATOM_POOL_COPY_BUDGET is full, so admission's
    probe asks again, and the request is admitted in that pass."""
    # A bound the copy lands well within, however loaded the host.
    monkeypatch.setenv("ATOM_POOL_COPY_INPASS_WAIT_MS", "1000")
    monkeypatch.setenv("ATOM_POOL_COPY_BUDGET", "0.1")
    sched = Scheduler(
        MockConfig(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=48,
            enable_prefix_caching=True,
            pool_entries={"state": 4},
            state_checkpoint_interval_tokens=-1,
            state_rebuild=REBUILD,
            state_checkpoint_demand=False,
            max_num_seqs=8,
        ),
        state_runtime=StateRuntime(
            transfer=StateTransfer.copy(SPEC.layout_id), checkpoint_spec=SPEC
        ),
    )
    delayer = _Delayer()
    delayer.allow = True
    sched.set_prefill_delayer(delayer)
    p = sched.block_manager
    image = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    _spend_pool(p)
    first, second = _left_waiting(p, image)
    _land_copies(p, [first, second])
    assert p.shared_copy_backlog([second]) >= p.shared_copy_budget > 0
    model = p.kv.umbp._client
    fetch = model.fetch

    def copies_take_a_while(pool_id, keys, dst_slots=(), probe_only=False):
        if dst_slots:
            time.sleep(0.005)
        return fetch(pool_id, keys, dst_slots, probe_only)

    model.fetch = copies_take_a_while
    sched.add(second)
    prefills = []
    deadline = time.monotonic() + 10
    while second.status == SequenceStatus.WAITING:
        assert time.monotonic() < deadline, "never admitted"
        prefills.append(_prefills(sched.schedule()))
    assert prefills == [1]  # one pass: no pass waiting for nothing first
    assert second.num_cached_tokens == 36  # on the image it asked again for
    assert p.state_images.reasks == 1


def test_a_request_due_to_ask_again_is_asked_by_the_early_copy_alone(pools):
    """A request due to ask again for an image is in flight to every probe
    (`shared_prefix_in_flight`), which asks nothing: admission and the early
    copy ask, the latter within ATOM_POOL_COPY_BUDGET. Its first copy waits
    for its admission all along, so the budget's backlog counts it before
    the ask again and after."""
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    image = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    _spend_pool(p)
    first, second = _left_waiting(p, image)
    _land_copies(p, [first, second])
    pool = p.kv.umbp
    asks = pool.copy_asks
    assert p.shared_copy_backlog([second]) == 9
    assert p.shared_prefix_in_flight(second)  # due to ask again
    assert pool.copy_asks == asks and p.state_images.reasks == 0
    assert p.start_shared_prefix_copy(second)
    assert pool.copy_asks == asks + 1 and p.state_images.reasks == 1
    assert p.shared_copy_backlog([second]) == 9 + 3  # and the image's units
    assert p.shared_prefix_in_flight(second)  # that copy
    _passes(p, [second])
    assert p.can_allocate(second) == 9


def test_a_copy_stopped_in_its_kv_keeps_the_image_for_the_next_ask(pools):
    """A copy stops at the first key it cannot bring, and an image's units
    come after its KV: one that stopped in the KV never tried them. The image
    stays in the catalogue, counted apart from a failed fetch, and the next
    request over the prefix brings it."""
    p = _p(state_checkpoint_demand=False)
    image = _turn(p, TOKENS[:40])[8]
    _evict_images(p)
    _spend_pool(p)  # the KV and the image in the store alone
    model = p.kv.umbp._client
    model.fetch_keeps = 2
    first = _seq(TOKENS[:40] + [7] * 8)
    assert _admit(p, first) == 2  # rebuilt on what came
    p.deallocate(first)
    model.fetch_keeps = None
    images = p.state_images
    assert images.catalogue.could_serve(image)
    group = model.pools[p.kv.umbp.pool_id]["group"]
    assert all((group, _key(k)) in model.stored for k in images.unit_hashes(image))
    fates = p.state_checkpoint_fates()
    assert fates["image_fetches_untried"] == 1 and fates["image_fetches"] == 0
    assert fates["image_fetches_failed"] == 0
    assert fates["state_offload_loads_failed"] == 0
    assert fates["state_offload_loads_attempted"] == 1
    assert _admit(p, _seq(TOKENS[:40] + [8] * 8)) == 9
    assert p.state_checkpoint_fates()["image_fetches"] == 1


@pytest.mark.parametrize("ask_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("kv_here", [True, False], ids=["kv_here", "kv_copied"])
def test_an_image_s_units_count_as_no_kv_copied(pools, monkeypatch, ask_async, kv_here):
    """An image's units ride the prefix's copy, but they are no KV:
    `pool_copy_blocks_unclaimed` (the KV a copy brought for nothing) and the
    pool's `blocks_fetched` / `bytes_fetched` leave them out, and the pool
    counts them on their own; the copy budget still counts the blocks they
    take."""
    if ask_async:
        monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    p = _p(state_checkpoint_demand=False)
    _turn(p, TOKENS[:40])
    _evict_images(p)
    _spend_pool(p, holding=TOKENS[:40] if kv_here else None)
    pool = p.kv.umbp
    kv = 0 if kv_here else 9
    seq = _seq(TOKENS[:40] + [7] * 8)
    assert p.shared_prefix_pending(seq)
    _passes(p, [seq])
    assert p.shared_copy_blocks(seq) == kv + 3
    assert pool.blocks_fetched == kv and pool.bytes_fetched == kv * UNIT
    assert pool.image_units_fetched == 3 and pool.image_bytes_fetched == 3 * UNIT
    assert _admit(p, seq) == 9
    assert p.checkpoint_funnel()["pool_copy_blocks_unclaimed"] == 0


def test_a_held_image_goes_at_deallocation_or_after_its_hold(pools, monkeypatch):
    p = _p()
    chain = _turn(p, TOKENS[:40])
    _evict_images(p)
    store = p.paged_state_checkpoints.store
    seq = _seq(TOKENS[:40] + [7] * 8)
    p.shared_prefix_pending(seq)  # claimed back and held for `seq`
    checkpoint = store.lookup(chain[8])
    assert store.records[checkpoint].pin_count == 1
    p.deallocate(seq)
    assert store.records[checkpoint].pin_count == 0
    again = _seq(TOKENS[:40] + [8] * 8)
    _evict_images(p)
    p.shared_prefix_pending(again)
    checkpoint = store.lookup(chain[8])
    assert store.records[checkpoint].pin_count == 1
    monkeypatch.setattr(pool_state_images, "ADMISSION_HOLD_S", 0.0)
    held = p.state_images._admission
    held[again.id] = (held[again.id][0], 0.0)
    p.complete_previous_state_batch()
    assert store.records[checkpoint].pin_count == 0
    assert p.state_checkpoint_fates()["image_pins_expired"] == 1


def test_d_keeps_no_image_and_a_split_pool_keeps_them_in_its_shared_part(pools):
    d = _p(umbp_fetch=False)
    assert d.state_images is None
    assert d.paged_state_checkpoints.store.image_sink is None
    split = _p(num_blocks=32, umbp_ratio=0.5)
    assert split.kv.offset > 0 and split.kv.units_ride_pool
    chain = _turn(split, TOKENS[:40])
    record = split.paged_state_checkpoints.store
    units = record.records[record.lookup(chain[8])].unit_ids
    assert all(u >= split.kv.offset for u in units)


def test_without_checkpoints_the_pool_keeps_no_image(pools):
    bm = BlockManager(
        MockConfig(
            kv_cache_block_size=BLOCK, num_kvcache_blocks=24, enable_prefix_caching=True
        )
    )
    assert bm.state_images is None and not bm.kv.carries_unit_images
    assert not bm.kv.fences_pipeline_progress


def test_an_image_fetched_into_other_units_is_the_ring_byte_for_byte():
    """The pool moves an image as whole units under their keys; gathered back
    into another slot's ring it is the ring it was stored from, the Mooncake
    Store's object byte for byte."""
    import ctypes

    import torch
    from test_draft_window_moriio_store import _ring_stage

    import atom.spec_decode.draft_window_state as dws

    ring, memory = _ring_stage()
    spec = ring.model_runner.state_runtime.checkpoint_spec

    def launch(descriptor, plan):
        for src, dst, size in descriptor.tolist():
            ctypes.memmove(dst, src, size)

    generator = torch.Generator().manual_seed(1)
    for view in ring.state_entry_views(0):
        view.copy_(torch.randint(0, 256, view.shape, generator=generator).byte())
    obj = torch.cat([v.clone() for v in ring.state_entry_views(0)])
    store_op = SimpleNamespace(
        src_slot=0,
        unit_ids=(4, 7),
        total_bytes=spec.op_bytes,
        layout_id=spec.layout_id,
        prefix_hash=-1,
    )
    original = dws.launch_copy_descriptor
    dws.launch_copy_descriptor = launch
    try:
        ring.execute_paged_state_copies([store_op], [])
        # The pool's copy: each unit's bytes, in every region, to a new unit.
        unit = ring._target_regions()[0].unit_bytes
        for region in memory:
            for src, dst in ((4, 1), (7, 9)):
                region[dst * unit : (dst + 1) * unit] = region[
                    src * unit : (src + 1) * unit
                ].clone()
        restore = SimpleNamespace(
            dst_slot=2,
            unit_ids=(1, 9),
            total_bytes=spec.op_bytes,
            layout_id=spec.layout_id,
            prefix_hash=-1,
        )
        ring.execute_paged_state_copies([], [restore])
    finally:
        dws.launch_copy_descriptor = original
    assert torch.equal(torch.cat(list(ring.state_entry_views(2))), obj)


@pytest.mark.parametrize("corrupt", [False, True])
def test_the_image_check_counts_a_restore_that_disagrees(monkeypatch, corrupt):
    import ctypes

    import torch
    from test_draft_window_moriio_store import _ring_stage

    import atom.spec_decode.draft_window_state as dws

    monkeypatch.setenv("ATOM_STATE_IMAGE_VERIFY", "1")
    ring, memory = _ring_stage()
    assert ring._verify
    spec = ring.model_runner.state_runtime.checkpoint_spec

    def launch(descriptor, plan):
        for src, dst, size in descriptor.tolist():
            ctypes.memmove(dst, src, size)

    monkeypatch.setattr(dws, "launch_copy_descriptor", launch)
    for view in ring.state_entry_views(0):
        view.copy_(torch.randint(0, 256, view.shape).byte())

    def op(**fields):
        return SimpleNamespace(
            unit_ids=(4, 7),
            total_bytes=spec.op_bytes,
            layout_id=spec.layout_id,
            prefix_hash=0x77,
            **fields,
        )

    ring.execute_paged_state_copies([op(src_slot=0)], [])
    if corrupt:
        memory[1][4 * ring._target_regions()[0].unit_bytes] ^= 0xFF
    ring.execute_paged_state_copies([], [op(dst_slot=2)])
    assert ring.image_mismatches == int(corrupt) and ring.images_unverified == 0
    unknown = op(dst_slot=1)
    unknown.prefix_hash = 0x99
    ring.execute_paged_state_copies([], [unknown])
    assert ring.images_unverified == 1


def test_without_the_image_check_ops_carry_no_hash(monkeypatch):
    monkeypatch.delenv("ATOM_STATE_IMAGE_VERIFY", raising=False)
    store = _store()
    op = store.begin_store(5, src_slot=0)
    store.complete_inflight()
    assert op.prefix_hash == -1
    assert store.begin_restore(5, dst_slot=1).prefix_hash == -1
    monkeypatch.setenv("ATOM_STATE_IMAGE_VERIFY", "1")
    checked = _store()
    assert checked.begin_store(6, src_slot=0).prefix_hash == 6


def test_a_pool_built_without_raw_units_takes_no_image_ask():
    pool = make_pool(StoreL1(), "kv", 8)
    assert isinstance(pool, UmbpL1Pool)
    ask = _Ask([(0, 0xA1, [1, 2, 3])])
    assert not pool.fetch_async("req", [], lambda i: None, image=ask)
    assert ask.got == [] and ask.lost_ == []
