# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STORE_COEVICT_ORPHANS on the Mooncake Store scheduler lookup, on CPU.

The Store clients are fakes set on the lookup's pools: one dict of objects per
master, every call recorded, and the keys each leasing ``exists`` granted a
read lease. Removals run inline (the background worker is replaced) so the
tests see their effect at once.
"""

from __future__ import annotations

import array
import logging
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.kv_store import scheduler as store_scheduler_mod
from atom.kv_transfer.offload.kv_store.client import CallStats
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store import scheduler as scheduler_mod
from atom.kv_transfer.offload.mooncake_store.config import StorePool

CHUNK = 8
NAMESPACE = "atomkv1-coevict"
MASTERS = ["10.0.0.1:26051", "10.0.0.1:26151"]
METADATA = "http://10.0.0.1:26080/metadata"


class FakeClient:
    """A `MooncakeStoreClient` stand-in for one pool."""

    def __init__(self, *, can_probe=True):
        self.objects: set[str] = set()
        self.calls: list[tuple[str, list[str]]] = []
        self.leased: set[str] = set()
        self.can_probe = can_probe
        self.remove_raises = False
        self.remove_codes: dict[str, int] = {}

    def exists(self, asked):
        self.calls.append(("exists", list(asked)))
        codes = [int(key in self.objects) for key in asked]
        self.leased.update(key for key in asked if key in self.objects)
        return codes

    def probe(self, asked):
        assert self.can_probe
        self.calls.append(("probe", list(asked)))
        return [int(key in self.objects) for key in asked]

    def remove_many(self, removed, *, force=False):
        self.calls.append(("remove", list(removed)))
        assert not force
        if self.remove_raises:
            raise RuntimeError("master down")
        codes = []
        for key in removed:
            # As the master: an unforced removal of a leased key is refused.
            lease = store_client.OBJECT_HAS_LEASE if key in self.leased else 0
            code = self.remove_codes.get(key, lease)
            if code == 0:
                self.objects.discard(key)
            codes.append(code)
        return codes

    def asked(self, op):
        return [batch for name, batch in self.calls if name == op]


class InlineExecutor:
    """`DaemonExecutor` that runs each task at once, on the caller's thread."""

    def __init__(self, name, limit=None):
        self.submitted = 0

    def submit(self, fn, *args):
        self.submitted += 1
        future = Future()
        try:
            future.set_result(fn(*args))
        except RuntimeError as exc:  # as a worker thread would
            future.set_exception(exc)
        return future

    def shutdown(self):
        pass


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        scheduler_mod,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock.now,
            perf_counter=scheduler_mod.time.perf_counter,
        ),
    )
    # The lookup stats' cadence is the store-agnostic base's clock.
    monkeypatch.setattr(store_scheduler_mod, "time", scheduler_mod.time)
    monkeypatch.setattr(scheduler_mod, "DaemonExecutor", InlineExecutor)
    return clock


def _lookup(monkeypatch, *, on, world=2, pools=2, can_probe=True):
    if on:
        monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", "1")
    else:
        monkeypatch.delenv("ATOM_STORE_COEVICT_ORPHANS", raising=False)
    cfg = SimpleNamespace(
        store_masters=lambda: [StorePool(m, METADATA) for m in MASTERS[:pools]],
        local_hostname="10.0.0.2",
    )
    lookup = scheduler_mod._StoreLookup(
        cfg, namespace=NAMESPACE, world=world, chunk_tokens=CHUNK
    )
    for pool in lookup._pools:
        pool.client = FakeClient(can_probe=can_probe)
    return lookup


def _seq(num_tokens):
    return SimpleNamespace(
        id=0,
        token_ids=array.array("i", range(num_tokens)),
        num_prompt_tokens=num_tokens,
    )


def _hashes(num_tokens):
    return keys.chunk_hash_chain(list(range(num_tokens)), CHUNK)


def _key(index, rank, world=2, hashes=None):
    [key] = keys.chunk_keys(
        NAMESPACE, rank, world, hashes or _hashes(48), index, index + 1
    )
    return key


def _store(lookup, pool, rank, chunks, world=2):
    """Rank ``rank``'s chunks, put through the pool ``pool`` (its NIC's)."""
    lookup._pools[pool].client.objects.update(
        _key(index, rank, world) for index in chunks
    )


def _hole_at_2(lookup):
    """Rank 0 (pool 0) holds chunks 0-5; rank 1 (pool 1) lost chunk 2."""
    _store(lookup, 0, 0, range(6))
    _store(lookup, 1, 1, [0, 1, 3, 4, 5])


def _index(key):
    return next(
        index for index in range(6) for rank in range(2) if _key(index, rank) == key
    )


# --- switch off ----------------------------------------------------------------


def test_off_asks_every_key_with_leases_and_removes_nothing(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=False)
    _hole_at_2(lookup)
    for _ in range(2):
        assert lookup.lookup(_seq(48)) == 2 * CHUNK
        clock.now += 60.0
    every = [keys.STORE_TAINT_KEY] + [
        _key(index, rank) for rank in range(2) for index in range(6)
    ]
    for pool in lookup._pools:
        client = pool.client
        # Unchanged: one leasing call per lookup, every rank's every chunk.
        assert client.asked("exists") == [every, every]
        assert client.asked("probe") == [] and client.asked("remove") == []
    # And the leases reach past the hole, as before.
    assert _key(5, 0) in lookup._pools[0].client.leased
    assert lookup.orphan_removed == 0


def test_off_logs_nothing_at_startup(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="atom"):
        _lookup(monkeypatch, on=False)
    assert "ATOM_STORE_COEVICT_ORPHANS" not in caplog.text


# --- switch on: leases ---------------------------------------------------------


def test_on_logs_one_info_line_at_startup(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="atom"):
        _lookup(monkeypatch, on=True)
    lines = [
        r for r in caplog.records if "ATOM_STORE_COEVICT_ORPHANS on" in r.getMessage()
    ]
    assert len(lines) == 1 and lines[0].levelno == logging.INFO


def test_on_leases_nothing_past_the_first_hole(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    hit_keys = [_key(index, rank) for rank in range(2) for index in range(2)]
    for pool in lookup._pools:
        client = pool.client
        # The probe asks every key, granting no lease ...
        [probed] = client.asked("probe")
        assert probed[0] == keys.STORE_TAINT_KEY and len(probed) == 13
        # ... and only the hit's chunks are asked with a lease.
        assert client.asked("exists") == [[keys.STORE_TAINT_KEY, *hit_keys]]
        assert all(_index(key) < 2 for key in client.leased)
    assert lookup._pools[0].client.leased == {_key(0, 0), _key(1, 0)}


def test_on_a_full_hit_leases_every_chunk(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _store(lookup, 0, 0, range(6))
    _store(lookup, 1, 1, range(6))
    assert lookup.lookup(_seq(48)) == 6 * CHUNK
    assert len(lookup._pools[1].client.leased) == 6
    assert all(p.client.asked("remove") == [] for p in lookup._pools)


def test_on_a_miss_asks_no_lease(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _store(lookup, 0, 0, range(6))  # rank 1 holds nothing
    assert lookup.lookup(_seq(48)) == 0
    assert all(p.client.asked("exists") == [] for p in lookup._pools)


def test_on_a_chunk_lost_between_probe_and_lease_shortens_the_hit(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _store(lookup, 0, 0, range(6))
    _store(lookup, 1, 1, range(4))
    client = lookup._pools[1].client
    probe = client.probe

    def probe_then_evict(asked):
        codes = probe(asked)
        client.objects.discard(_key(1, 1))
        return codes

    client.probe = probe_then_evict
    assert lookup.lookup(_seq(48)) == 1 * CHUNK


# --- switch on: co-eviction ----------------------------------------------------


def test_on_removes_the_orphans_past_a_truncated_hit(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    # A hole seen once may be a chunk a slower stage still writes.
    assert all(p.client.asked("remove") == [] for p in lookup._pools)
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    pool0, pool1 = (p.client for p in lookup._pools)
    assert pool0.asked("remove") == [[_key(i, 0) for i in range(2, 6)]]
    # The truncating rank's own chunks past its hole go too.
    assert pool1.asked("remove") == [[_key(i, 1) for i in range(3, 6)]]
    assert lookup.orphan_removed == 7 and lookup.orphan_remove_failed == 0
    # Nothing inside the hit is touched.
    assert pool0.objects == {_key(0, 0), _key(1, 0)}
    assert pool1.objects == {_key(0, 1), _key(1, 1)}
    # Removed once: the next lookup has no orphan left to remove.
    clock.now += 60.0
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert len(pool0.asked("remove")) == 1 and len(pool1.asked("remove")) == 1


def test_on_waits_the_full_grace_before_removing(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S - 0.1
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert all(p.client.asked("remove") == [] for p in lookup._pools)
    clock.now += 0.1
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert all(len(p.client.asked("remove")) == 1 for p in lookup._pools)


def test_on_a_hole_unseen_for_long_starts_its_grace_again(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    # Unseen past the stale window: a fresh put may be under way, so this
    # sighting is a first one, not a ripe one.
    clock.now += scheduler_mod._COEVICT_HOLE_STALE_S + 1.0
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert all(p.client.asked("remove") == [] for p in lookup._pools)
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert all(len(p.client.asked("remove")) == 1 for p in lookup._pools)


def test_on_never_removes_at_or_below_the_hit(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _store(lookup, 0, 0, range(6))
    _store(lookup, 1, 1, [0, 1, 2, 3, 5])  # hole at 4
    for _ in range(2):
        assert lookup.lookup(_seq(48)) == 4 * CHUNK
        clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    removed = [
        k for p in lookup._pools for batch in p.client.asked("remove") for k in batch
    ]
    assert sorted(_index(k) for k in removed) == [4, 5, 5]
    assert all(_index(key) >= 4 for key in removed)


def test_on_removes_nothing_while_a_pool_did_not_answer(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    lookup._pools[1].paused_until = clock.now + 3600.0
    for _ in range(2):
        # Pool 1 unasked: rank 1's chunks look absent, the hit is 0, and
        # nothing is removed on that answer.
        assert lookup.lookup(_seq(48)) == 0
        clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    assert all(p.client.asked("remove") == [] for p in lookup._pools)


def test_on_removes_nothing_when_a_pool_erred_on_a_key(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    # Rank 1's chunk 2 is in pool 1, which errs on it; pool 0 answers 0, so the
    # merge calls it absent: a false hole past which rank 1 holds usable chunks.
    _store(lookup, 1, 1, [2])
    client = lookup._pools[1].client
    probe = client.probe
    client.probe = lambda asked: [
        store_client.RPC_FAIL if key == _key(2, 1) else code
        for key, code in zip(asked, probe(asked))
    ]
    for _ in range(2):
        # The erring pool is paused before the lease, which then shortens the
        # hit: what matters here is that nothing is removed on that answer.
        lookup.lookup(_seq(48))
        clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
        for pool in lookup._pools:
            pool.paused_until = 0.0
    assert all(p.client.asked("remove") == [] for p in lookup._pools)


def test_on_a_repaired_hole_starts_its_grace_over(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    assert lookup.lookup(_seq(48)) == 2 * CHUNK  # hole first seen
    clock.now += 20.0
    _store(lookup, 1, 1, [2])  # repaired: a full hit forgets the hole
    assert lookup.lookup(_seq(48)) == 6 * CHUNK
    lookup._pools[1].client.objects.discard(_key(2, 1))  # a new save's hole
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S - 19.0
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert all(p.client.asked("remove") == [] for p in lookup._pools)
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert all(len(p.client.asked("remove")) == 1 for p in lookup._pools)


def test_on_a_pool_tainted_during_the_lookup_removes_nothing(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    _store(lookup, 0, 1, [0, 1, 3, 4, 5])  # pool 0 also holds rank 1's chunks
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    # The marker first appears once the hole is ripe: pool 1 answers zeros,
    # and the same hole would otherwise be removed past.
    lookup._pools[1].client.objects.add(keys.STORE_TAINT_KEY)
    lookup.lookup(_seq(48))
    assert all(p.client.asked("remove") == [] for p in lookup._pools)


def test_on_a_hole_repaired_in_a_lookup_whose_lease_failed_starts_over(
    monkeypatch, clock
):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    assert lookup.lookup(_seq(48)) == 2 * CHUNK  # hole first seen
    clock.now += 20.0
    _store(lookup, 1, 1, [2])  # repaired; the lease pass then gets no answer
    for pool in lookup._pools:
        exists = pool.client.exists

        def no_answer(asked, exists=exists):
            return [-1 if k == _key(0, 0) else c for k, c in zip(asked, exists(asked))]

        pool.client.exists = no_answer
    assert lookup.lookup(_seq(48)) is None
    for pool in lookup._pools:
        del pool.client.exists  # back to the class method
        pool.paused_until = 0.0
    lookup._pools[1].client.objects.discard(_key(2, 1))  # a new save's hole
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S - 19.0
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert all(p.client.asked("remove") == [] for p in lookup._pools)


def test_on_a_refused_removal_thread_keeps_the_hit_and_warns_once(
    monkeypatch, clock, caplog
):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)

    builds = []

    def refuse(name, limit=None):
        builds.append(name)
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(scheduler_mod, "DaemonExecutor", refuse)
    with caplog.at_level(logging.WARNING, logger="atom"):
        # Four lookups a grace apart: the hole ripens on the second and,
        # re-seen on the third, ripens again on the fourth.
        for _ in range(4):
            assert lookup.lookup(_seq(48)) == 2 * CHUNK
            clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    assert caplog.text.count("no thread for orphan removal") == 1
    assert builds == ["mooncake-store-coevict"]  # never tried again
    assert lookup.orphan_remove_skipped > 0 and lookup.orphan_removed == 0


def test_on_the_removal_worker_is_bounded(monkeypatch, clock):
    built = {}

    class Recording(InlineExecutor):
        def __init__(self, name, limit=None):
            super().__init__(name, limit)
            built[name] = limit

    lookup = _lookup(monkeypatch, on=True)
    monkeypatch.setattr(scheduler_mod, "DaemonExecutor", Recording)
    _hole_at_2(lookup)
    lookup.lookup(_seq(48))
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    lookup.lookup(_seq(48))
    assert built["mooncake-store-coevict"] == scheduler_mod._COEVICT_QUEUE_LIMIT


def test_on_remembered_holes_are_bounded(monkeypatch, clock):
    monkeypatch.setattr(scheduler_mod, "_COEVICT_HOLES_CAP", 1)
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    other = _seq(48)
    other.token_ids = array.array("i", range(100, 148))
    hashes = keys.chunk_hash_chain(list(range(100, 148)), CHUNK)
    lookup._pools[0].client.objects.update(_key(i, 0, hashes=hashes) for i in range(6))
    lookup._pools[1].client.objects.update(
        _key(i, 1, hashes=hashes) for i in (0, 2, 3, 4, 5)
    )
    lookup.lookup(_seq(48))  # first prompt's hole
    lookup.lookup(other)  # second prompt's hole evicts it
    assert list(lookup._holes) == [_key(1, 1, hashes=hashes)]


def test_on_a_probe_key_no_pool_answered_is_no_answer(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _store(lookup, 0, 0, range(6))
    _store(lookup, 1, 1, range(6))
    for pool in lookup._pools:
        probe = pool.client.probe
        pool.client.probe = lambda asked, probe=probe: [
            store_client.RPC_FAIL if k == _key(0, 1) else c
            for k, c in zip(asked, probe(asked))
        ]
    assert lookup.lookup(_seq(48)) is None


def test_on_without_probe_a_key_no_pool_answered_is_no_answer(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True, can_probe=False)
    _store(lookup, 0, 0, range(6))
    _store(lookup, 1, 1, range(6))
    for pool in lookup._pools:
        exists = pool.client.exists
        pool.client.exists = lambda asked, exists=exists: [
            store_client.RPC_FAIL if k == _key(1, 0) else c
            for k, c in zip(asked, exists(asked))
        ]
    assert lookup.lookup(_seq(48)) is None


def test_on_a_full_removal_queue_counts_the_orphans_skipped(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    lookup._coevict_executor = SimpleNamespace(submit=lambda *a: None)  # full
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert lookup.orphan_remove_skipped == 7 and lookup.orphan_removed == 0
    assert all(p.client.asked("remove") == [] for p in lookup._pools)


@pytest.mark.parametrize("failure", ["raise", "refused"])
def test_on_a_removal_failure_is_logged_and_ignored(
    monkeypatch, clock, caplog, failure
):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    pool0 = lookup._pools[0].client
    if failure == "raise":
        pool0.remove_raises = True
    else:
        pool0.remove_codes = {
            _key(i, 0): store_client.OBJECT_HAS_LEASE for i in range(2, 6)
        }
    assert lookup.lookup(_seq(48)) == 2 * CHUNK
    clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert "orphan object(s)" in caplog.text
    assert ("master down" if failure == "raise" else "OBJECT_HAS_LEASE") in caplog.text
    assert lookup.orphan_remove_failed == 4
    assert lookup.orphan_removed == 3  # pool 1's went
    assert len(pool0.objects) == 6


def test_off_logs_no_orphan_line(monkeypatch, clock, caplog):
    lookup = _lookup(monkeypatch, on=False)
    _hole_at_2(lookup)
    with caplog.at_level(logging.INFO, logger="atom"):
        for _ in range(3):
            lookup.lookup(_seq(48))
            clock.now += scheduler_mod._LOOKUP_STATS_INTERVAL_S
    assert "[OFFLOAD-LOOKUP-STATS] lookups=" in caplog.text
    assert "orphan_removed=" not in caplog.text


def test_on_leases_and_reports_state_images(monkeypatch, clock):
    from atom.kv_transfer.offload.mooncake_store import state_tier

    lookup = _lookup(monkeypatch, on=True)
    _store(lookup, 0, 0, range(6))
    _store(lookup, 1, 1, range(6))
    probe = state_tier.StoreImageProbe(NAMESPACE, 2, [0, 1], "layout", 4, CHUNK)
    lookup.image_probe = probe
    seq = _seq(48)
    seq.num_tokens, seq.cache_seed = 48, -1
    hashes, image_keys = probe.keys(seq)
    both, one = hashes[0], hashes[1]
    held = image_keys[:2] + image_keys[2:3]  # `one` lacks holder 1's part
    lookup._pools[0].client.objects.update(held)
    assert lookup.lookup(seq, "L") == 6 * CHUNK
    assert lookup.take_found_images("L") == [both]
    assert one not in lookup.take_found_images("L")
    # The probe pass leaves the images out; the lease pass asks every one.
    client = lookup._pools[0].client
    assert not set(image_keys) & set(client.asked("probe")[-1])
    assert client.asked("exists")[-1][-len(image_keys) :] == image_keys


def test_on_a_pool_whose_probe_raises_removes_nothing(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)

    def raise_(asked):
        raise RuntimeError("master down")

    lookup._pools[1].client.probe = raise_
    for _ in range(2):
        lookup.lookup(_seq(48))
        clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
        for pool in lookup._pools:
            pool.paused_until = 0.0
    assert all(p.client.asked("remove") == [] for p in lookup._pools)


def test_on_counts_are_logged_with_the_lookup_stats(monkeypatch, clock, caplog):
    lookup = _lookup(monkeypatch, on=True)
    _hole_at_2(lookup)
    lookup.lookup(_seq(48))
    clock.now += scheduler_mod._LOOKUP_STATS_INTERVAL_S
    with caplog.at_level(logging.INFO, logger="atom"):
        lookup.lookup(_seq(48))
        clock.now += scheduler_mod._LOOKUP_STATS_INTERVAL_S
        lookup.lookup(_seq(48))
    assert (
        "[OFFLOAD-LOOKUP-STATS] orphan_removed=7 orphan_remove_failed=0 "
        "orphan_remove_skipped=0" in caplog.text
    )


def test_on_a_lease_pass_error_is_no_answer_not_a_shorter_hit(monkeypatch, clock):
    lookup = _lookup(monkeypatch, on=True)
    _store(lookup, 0, 0, range(6))
    _store(lookup, 1, 1, range(6))
    # No pool answers rank 1's chunk 2 in the leasing pass.
    for pool in lookup._pools:
        exists = pool.client.exists

        def exists_with_an_error(asked, exists=exists):
            codes = exists(asked)
            return [-1 if k == _key(2, 1) else c for k, c in zip(asked, codes)]

        pool.client.exists = exists_with_an_error
    assert lookup.lookup(_seq(48)) is None


def test_on_without_probe_leases_as_before_and_removes_nothing(
    monkeypatch, clock, caplog
):
    lookup = _lookup(monkeypatch, on=True, can_probe=False)
    _hole_at_2(lookup)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert lookup.lookup(_seq(48)) == 2 * CHUNK
        clock.now += scheduler_mod._COEVICT_HOLE_GRACE_S
        assert lookup.lookup(_seq(48)) == 2 * CHUNK
    assert caplog.text.count("no batch_probe_key") == 1
    every = [keys.STORE_TAINT_KEY] + [
        _key(index, rank) for rank in range(2) for index in range(6)
    ]
    assert lookup._pools[0].client.asked("exists")[0] == every
    # The leasing lookup just leased every orphan: no removal is tried.
    assert all(p.client.asked("remove") == [] for p in lookup._pools)
    assert lookup.orphan_removed == 0


# --- the client ------------------------------------------------------------------


class _Native:
    def __init__(self, *, probe=True, batch_remove=True):
        self.calls = []
        if probe:
            self.batch_probe_key = lambda k, policy, n: (
                self.calls.append(("probe", list(k), policy, n)) or [1] * len(k)
            )
        if batch_remove:
            self.batch_remove = lambda k, force: (
                self.calls.append(("batch_remove", list(k), force)) or [0] * len(k)
            )

    def remove(self, key, force):
        self.calls.append(("remove", key, force))
        return store_client.OBJECT_HAS_LEASE


def _client(native):
    client = object.__new__(store_client.MooncakeStoreClient)
    client._store = native
    client._calls = CallStats()
    return client


def test_client_probe_asks_no_lease_mode():
    native = _Native()
    client = _client(native)
    assert client.can_probe
    assert client.probe(["a", "b"]) == [1, 1]
    assert native.calls == [("probe", ["a", "b"], "none", 1)]
    assert not _client(_Native(probe=False)).can_probe


def test_client_remove_many_batches_or_falls_back_unforced():
    native = _Native()
    assert _client(native).remove_many(["a", "b"]) == [0, 0]
    assert native.calls == [("batch_remove", ["a", "b"], False)]
    native = _Native(batch_remove=False)
    client = _client(native)
    assert client.remove_many(["a", "b"]) == [store_client.OBJECT_HAS_LEASE] * 2
    assert native.calls == [("remove", "a", False), ("remove", "b", False)]
    assert client.stats()["failures"] == {"remove:OBJECT_HAS_LEASE(-706)": 2}
