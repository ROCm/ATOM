# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STORE_IMAGE_PROBE_LASTHIT on the Mooncake Store lookup, on CPU.

The pools' clients are fakes of the master's lease rules (Mooncake 206d6340):
``exists`` leases every key it finds, ``probe`` with ``LastHitOnly`` only the
last group of ``candidate_size`` keys it still holds whole when it leases it
(the answer it returns shows that recheck), a lease runs ``TTL``
seconds, and an unforced remove of a leased key is refused (OBJECT_HAS_LEASE).
"""

from __future__ import annotations

import array
import logging
import random
from types import SimpleNamespace

import pytest
import test_mooncake_store_state_tier as _state_tier
from test_mooncake_store_offload import MASTER, FakeStore
from test_mooncake_store_offload import _seq as _store_seq
from test_mooncake_store_state_tier import (
    BLOCK,
    LAYOUT_ID,
    _bind_state,
    _completed_match,
    _k3_config,
)

from atom.kv_transfer.offload.kv_store import scheduler as store_scheduler_mod
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store import scheduler as scheduler_mod
from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3
from atom.kv_transfer.offload.mooncake_store.config import StorePool
from atom.model_engine.prefix_hash import chained_block_hashes

# The state tier's fixtures, bound by name so pytest finds them here.
aiter_arch = _state_tier.aiter_arch
cluster = _state_tier.cluster
k3_worker = _state_tier.k3_worker

CHUNK = 8  # two hash blocks of BLOCK tokens
NS = "atomkv1-lasthit"
MASTERS = ["10.0.0.1:26051", "10.0.0.1:26151"]
METADATA = "http://10.0.0.1:26080/metadata"
TTL = 10.0
WORLD = 2
HOLDERS = (0, 1)


class LeasingMaster:
    """One pool's master: objects, their read-lease deadlines, every call."""

    def __init__(self, clock):
        self.clock = clock
        self.objects: set[str] = set()
        self.deadline: dict[str, float] = {}
        self.calls: list[tuple] = []
        self.before_exists = None
        self.before_lease = None

    def _lease(self, key):
        # `Lease::GrantReadLease`: the later of the deadline and now + TTL.
        self.deadline[key] = max(self.deadline.get(key, 0.0), self.clock.now + TTL)

    def leased(self):
        return {k for k in self.objects if self.deadline.get(k, 0.0) > self.clock.now}

    def exists(self, asked):
        if self.before_exists is not None:
            self.before_exists()
        self.calls.append(("exists", list(asked)))
        codes = [int(k in self.objects) for k in asked]
        for key, code in zip(asked, codes):
            if code:
                self._lease(key)
        return codes

    def probe(self, asked, policy="none", candidate_size=1):
        self.calls.append(("probe", policy, candidate_size, list(asked)))
        codes = [int(k in self.objects) for k in asked]
        if policy == "LastHitOnly":
            if len(asked) % candidate_size:
                return [store_client.INVALID_PARAMS] * len(asked)
            for start in reversed(range(0, len(asked), candidate_size)):
                end = start + candidate_size
                if not all(codes[start:end]):
                    continue
                if self.before_lease is not None:
                    self.before_lease()
                # `BatchProbeKey` leases the group key by key and publishes
                # the fresh answer: a group lost meanwhile is not all 1, and
                # the group before is tried.
                codes[start:end] = [int(k in self.objects) for k in asked[start:end]]
                for key, code in zip(asked[start:end], codes[start:end]):
                    if code:
                        self._lease(key)
                if all(codes[start:end]):
                    break
        return codes

    def remove_many(self, removed, *, force=False):
        assert not force
        codes = []
        for key in removed:
            if key not in self.objects:
                codes.append(store_client.OBJECT_NOT_FOUND)
            elif key in self.leased():
                codes.append(store_client.OBJECT_HAS_LEASE)
            else:
                self.objects.discard(key)
                codes.append(0)
        return codes


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        scheduler_mod,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock.now, perf_counter=scheduler_mod.time.perf_counter
        ),
    )
    monkeypatch.setattr(store_scheduler_mod, "time", scheduler_mod.time)
    return clock


def _lookup(monkeypatch, clock, *, on, pools=1):
    monkeypatch.setenv("ATOM_STORE_IMAGE_PROBE_LASTHIT", "1" if on else "0")
    cfg = SimpleNamespace(
        store_masters=lambda: [StorePool(m, METADATA) for m in MASTERS[:pools]],
        local_hostname="10.0.0.2",
    )
    lookup = scheduler_mod._StoreLookup(
        cfg, namespace=NS, world=WORLD, chunk_tokens=CHUNK
    )
    for pool in lookup._pools:
        pool.client = LeasingMaster(clock)
    lookup.image_probe = store_k3.StoreImageProbe(
        NS, WORLD, HOLDERS, LAYOUT_ID, BLOCK, CHUNK
    )
    return lookup


def _seq(num_tokens):
    return SimpleNamespace(
        id=0,
        token_ids=array.array("i", range(num_tokens)),
        num_prompt_tokens=num_tokens,
        num_tokens=num_tokens,
        cache_seed=-1,
    )


SEQ = _seq(48)
# Image boundaries of a 48-token prompt: 8, 16, 24, 32 and 40 tokens.
IMAGES = chained_block_hashes(SEQ.token_ids, BLOCK, 0, 10, -1)[1::2]


def _part(holder, h):
    prefix = store_k3.state_key_prefixes(NS, holder, WORLD, LAYOUT_ID)[0]
    return store_k3._image_key(prefix, h)


def _kv(chunks, rank):
    return keys.chunk_keys(NS, rank, WORLD, prompt_chunk_hashes(SEQ, CHUNK), 0, chunks)


def _fill(master, kv_chunks=6, images=IMAGES, holders=HOLDERS):
    for rank in range(WORLD):
        master.objects.update(_kv(kv_chunks, rank))
    master.objects.update(_part(r, h) for h in images for r in holders)


def _parts(*images):
    return {_part(r, h) for h in images for r in HOLDERS}


def test_on_leases_only_the_deepest_image_and_shallower_ones_can_be_removed(
    monkeypatch, clock
):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)
    assert lookup.lookup(SEQ, "L") == 48
    # Every complete image is reported; only the deepest is leased.
    assert lookup.take_found_images("L") == IMAGES
    assert master.leased() & _parts(*IMAGES) == _parts(IMAGES[-1])
    # One call each: KV chunks leased by `exists`, images grouped by boundary,
    # shallowest first, so "the last group" is the deepest.
    [kv_call] = [c for c in master.calls if c[0] == "exists"]
    assert not set(kv_call[1]) & _parts(*IMAGES)
    [probe_call] = [c for c in master.calls if c[0] == "probe"]
    assert probe_call[:3] == ("probe", "LastHitOnly", len(HOLDERS))
    assert probe_call[3] == [_part(r, h) for h in IMAGES for r in HOLDERS]
    # The superseded images go at once; the deepest stays for its reader.
    shallower = [_part(r, h) for h in IMAGES[:-1] for r in HOLDERS]
    assert master.remove_many(shallower) == [0] * len(shallower)
    assert master.remove_many([_part(0, IMAGES[-1])]) == [store_client.OBJECT_HAS_LEASE]
    assert (lookup.image_probes, lookup.image_keys_leased) == (1, len(HOLDERS))
    assert lookup.image_fallbacks == 0


def test_off_leases_every_image_and_refuses_their_removal(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=False)
    master = lookup._pools[0].client
    _fill(master)
    assert lookup.lookup(SEQ, "L") == 48
    assert lookup.take_found_images("L") == IMAGES
    assert master.leased() >= _parts(*IMAGES)
    [call] = master.calls  # KV and images in one leasing `exists`
    assert call[0] == "exists" and set(call[1]) >= _parts(*IMAGES)
    shallower = [_part(0, h) for h in IMAGES[:-1]]
    assert master.remove_many(shallower) == [store_client.OBJECT_HAS_LEASE] * len(
        shallower
    )
    assert lookup.image_probes == 0


def test_images_past_the_kv_hit_are_not_asked(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master, kv_chunks=3)  # KV for 24 tokens; images up to 40
    assert lookup.lookup(SEQ, "L") == 24
    assert lookup.take_found_images("L") == IMAGES[:3]
    [probe_call] = [c for c in master.calls if c[0] == "probe"]
    assert probe_call[3] == [_part(r, h) for h in IMAGES[:3] for r in HOLDERS]
    assert master.leased() & _parts(*IMAGES) == _parts(IMAGES[2])


def test_a_missing_holder_falls_back_to_the_next_shallower_image(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)
    master.objects.discard(_part(1, IMAGES[-1]))  # holder 1 lost the deepest
    assert lookup.lookup(SEQ, "L") == 48
    assert lookup.take_found_images("L") == IMAGES[:-1]
    # The lone part is not leased: nothing keeps it.
    assert master.leased() & _parts(*IMAGES) == _parts(IMAGES[-2])
    assert lookup.image_fallbacks == 1


def test_a_lease_that_ran_out_before_the_load_falls_back_never_partial(
    monkeypatch, clock
):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)
    assert lookup.lookup(SEQ, "L") == 48
    assert lookup.take_found_images("L")[-1] == IMAGES[-1]
    clock.now += TTL + 1  # the request waited past the lease
    assert master.remove_many([_part(1, IMAGES[-1])]) == [0]
    # The lookup asked again before the load: the partial image is not
    # reported, the next complete one is, and only it is leased.
    assert lookup.lookup(SEQ, "L") == 48
    assert lookup.take_found_images("L") == IMAGES[:-1]
    assert master.leased() & _parts(*IMAGES) == _parts(IMAGES[-2])
    assert lookup.image_fallbacks == 1


def test_a_part_lost_while_the_master_leases_reports_the_group_it_leased(
    monkeypatch, clock
):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)
    # Gone between the master's probe and its lease of the deepest group.
    master.before_lease = lambda: master.objects.discard(_part(1, IMAGES[-1]))
    assert lookup.lookup(SEQ, "L") == 48
    # The reported deepest image is the group the master leased instead.
    assert lookup.take_found_images("L") == IMAGES[:-1]
    assert _parts(IMAGES[-2]) <= master.leased()
    assert _part(1, IMAGES[-1]) not in master.leased()
    assert (lookup.image_keys_leased, lookup.image_fallbacks) == (len(HOLDERS), 1)


def test_no_lookup_id_probes_no_image(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)
    assert lookup.lookup(SEQ) == 48
    assert not [c for c in master.calls if c[0] == "probe"]
    assert not master.leased() & _parts(*IMAGES)


def test_a_master_without_lasthit_finds_no_image(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)
    master.probe = lambda asked, *_: [store_client.INVALID_PARAMS] * len(asked)
    assert lookup.lookup(SEQ, "L") == 48  # the KV hit stands
    assert lookup.take_found_images("L") == []


@pytest.mark.parametrize("error", [RuntimeError, TypeError])
def test_a_failed_image_probe_keeps_the_kv_hit(monkeypatch, clock, error):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)

    def fail(*_):
        raise error("no LastHitOnly")

    master.probe = fail
    assert lookup.lookup(SEQ, "L") == 48
    assert lookup.take_found_images("L") == []


def _split(lookup):
    """Holder r's parts and rank r's chunks in pool r, as each NIC puts them."""
    for rank, pool in enumerate(lookup._pools):
        pool.client.objects.update(_kv(6, rank))
        pool.client.objects.update(_part(rank, h) for h in IMAGES)


def test_several_pools_probe_unleased_then_lease_the_deepest(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=True, pools=2)
    _split(lookup)
    assert lookup.lookup(SEQ, "L") == 48
    assert lookup.take_found_images("L") == IMAGES
    for rank, pool in enumerate(lookup._pools):
        master = pool.client
        [probe_call] = [c for c in master.calls if c[0] == "probe"]
        assert probe_call[1] == "none"
        assert master.leased() & _parts(*IMAGES) == {_part(rank, IMAGES[-1])}
    assert lookup.image_keys_leased == len(HOLDERS)


def test_several_pools_a_part_gone_before_its_lease_is_not_reported(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=True, pools=2)
    _split(lookup)
    second = lookup._pools[1].client
    calls = []

    def evict():  # between the probe and the lease of the image
        if any(c[0] == "probe" for c in second.calls) and not calls:
            calls.append(1)
            second.objects.discard(_part(1, IMAGES[-1]))

    second.before_exists = evict
    assert lookup.lookup(SEQ, "L") == 48
    # The next image below is leased whole instead; the lone part is not.
    assert lookup.take_found_images("L") == IMAGES[:-1]
    assert lookup._pools[0].client.leased() & _parts(*IMAGES) == {
        _part(0, IMAGES[-2])
    } | (
        {_part(0, IMAGES[-1])}
    )  # its own part leased in the failed try
    assert second.leased() & _parts(*IMAGES) == {_part(1, IMAGES[-2])}
    assert lookup.image_fallbacks == 1


def test_several_pools_report_nothing_unless_an_image_is_leased_whole(
    monkeypatch, clock
):
    lookup = _lookup(monkeypatch, clock, on=True, pools=2)
    _split(lookup)
    second = lookup._pools[1].client

    def evict():  # every image's part leaves just before its lease
        if any(c[0] == "probe" for c in second.calls):
            second.objects -= {_part(1, h) for h in IMAGES}

    second.before_exists = evict
    assert lookup.lookup(SEQ, "L") == 48
    assert lookup.take_found_images("L") == []
    assert lookup.image_fallbacks == 1


@pytest.mark.parametrize("pools", [1, 2])
def test_found_images_are_the_complete_ones_and_only_the_deepest_is_leased(
    monkeypatch, clock, pools
):
    lookup = _lookup(monkeypatch, clock, on=True, pools=pools)
    rng = random.Random(pools)
    for step in range(60):
        clock.now += TTL + 1  # last step's leases are over
        stored = {(r, h) for h in IMAGES for r in HOLDERS if rng.random() < 0.7}
        for at, pool in enumerate(lookup._pools):
            # One pool holds everything; two hold holder / rank r in pool r.
            mine = [r for r in HOLDERS if pools == 1 or r == at]
            master = pool.client
            master.objects = {k for r in mine for k in _kv(6, r)}
            master.objects |= {_part(r, h) for r, h in stored if r in mine}
        assert lookup.lookup(SEQ, "L") == 48
        want = [h for h in IMAGES if all((r, h) in stored for r in HOLDERS)]
        assert lookup.take_found_images("L") == want, step
        leased = set().union(*(p.client.leased() for p in lookup._pools))
        assert leased & _parts(*IMAGES) == (_parts(want[-1]) if want else set())


def test_the_scheduler_indexes_the_image_probed_apart(monkeypatch, request):
    fakes = request.getfixturevalue("cluster")
    monkeypatch.setenv("ATOM_STORE_IMAGE_PROBE_LASTHIT", "1")
    probes = []

    def batch_probe_key(self, keys, policy, candidate_size):
        probes.append((policy, candidate_size, list(keys)))
        return [int(k in self.objects) for k in keys]

    monkeypatch.setattr(FakeStore, "batch_probe_key", batch_probe_key)
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config(offload_min_load_tokens=0)
    )
    try:
        index = _bind_state(scheduler)
        seq = _store_seq(1, 40, num_tokens=40, cache_seed=-1)
        kv = keys.chunk_keys(
            scheduler._namespace, 0, 1, prompt_chunk_hashes(seq, CHUNK), 0, 5
        )
        chain = chained_block_hashes(seq.token_ids, BLOCK, 0, 8, -1)
        image = store_k3._image_key(
            store_k3.state_key_prefixes(scheduler._namespace, 0, 1, LAYOUT_ID)[0],
            chain[7],
        )
        fakes.objects.setdefault(MASTER, {}).update(dict.fromkeys([*kv, image], b"x"))
        _completed_match(scheduler, seq)
        assert index.could_serve(chain[7]) and not index.could_serve(chain[5])
        [(policy, size, asked)] = probes
        assert (policy, size) == ("LastHitOnly", 1)
        assert asked[-1] == image
        exists = [
            k
            for store in fakes.stores
            for call in store.calls
            if call[0] == "exists"
            for k in call[1]
        ]
        assert image not in exists
    finally:
        scheduler.close()


@pytest.mark.parametrize("coevict", [False, True])
def test_the_stats_line_counts_the_lookup_that_logs_it(
    monkeypatch, clock, caplog, coevict
):
    monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", "1" if coevict else "0")
    lookup = _lookup(monkeypatch, clock, on=True)
    _fill(lookup._pools[0].client)
    clock.now += scheduler_mod._LOOKUP_STATS_INTERVAL_S
    with caplog.at_level(logging.INFO, logger="atom"):
        assert lookup.lookup(SEQ, "L") == 48
    assert (
        "[OFFLOAD-LOOKUP-STATS] image_probes=1 image_keys_leased=2 "
        "image_fallbacks=0" in caplog.text
    )
