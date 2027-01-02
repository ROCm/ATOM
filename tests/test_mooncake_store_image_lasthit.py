# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STORE_IMAGE_PROBE_LASTHIT on the Mooncake Store lookup, on CPU.

The pools' clients are fakes of the master's lease rules (Mooncake 206d6340):
``exists`` leases every key it finds, ``probe`` with ``LastHitOnly`` only the
last group of ``candidate_size`` keys it still holds whole when it leases it
(the answer it returns shows that recheck), and a lease runs ``TTL`` seconds.
"""

from __future__ import annotations

import array
import logging
from types import SimpleNamespace

import pytest
from test_mooncake_store_state_tier import BLOCK, LAYOUT_ID

from atom.kv_transfer.offload.kv_store import scheduler as store_scheduler_mod
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store import scheduler as scheduler_mod
from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3
from atom.kv_transfer.offload.mooncake_store.config import StorePool
from atom.model_engine.prefix_hash import chained_block_hashes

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
    # Only the deepest image is leased and reported: a reported image is
    # marked verified, so none may be left unleased.
    assert lookup.take_found_images("L") == IMAGES[-1:]
    assert master.leased() & _parts(*IMAGES) == _parts(IMAGES[-1])
    # One call each: KV chunks leased by `exists`, images grouped by boundary,
    # shallowest first, so "the last group" is the deepest.
    [kv_call] = [c for c in master.calls if c[0] == "exists"]
    assert not set(kv_call[1]) & _parts(*IMAGES)
    [probe_call] = [c for c in master.calls if c[0] == "probe"]
    assert probe_call[:3] == ("probe", "LastHitOnly", len(HOLDERS))
    assert probe_call[3] == [_part(r, h) for h in IMAGES for r in HOLDERS]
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
    assert lookup.image_probes == 0


def test_images_past_the_kv_hit_are_not_asked(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master, kv_chunks=3)  # KV for 24 tokens; images up to 40
    assert lookup.lookup(SEQ, "L") == 24
    assert lookup.take_found_images("L") == [IMAGES[2]]
    [probe_call] = [c for c in master.calls if c[0] == "probe"]
    assert probe_call[3] == [_part(r, h) for h in IMAGES[:3] for r in HOLDERS]
    assert master.leased() & _parts(*IMAGES) == _parts(IMAGES[2])
    master.objects -= _parts(*IMAGES)  # no image at all: no fallback counted
    assert lookup.lookup(SEQ, "L") == 24 and lookup.take_found_images("L") == []
    assert lookup.image_fallbacks == 0


@pytest.mark.parametrize("coevict", ["0", "1"])
def test_no_lookup_id_probes_no_image(monkeypatch, clock, coevict):
    monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", coevict)
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)
    assert lookup.lookup(SEQ) == 48
    assert not {k for call in master.calls for k in call[-1]} & _parts(*IMAGES)


def test_a_failed_image_probe_keeps_the_kv_hit(monkeypatch, clock):
    lookup = _lookup(monkeypatch, clock, on=True)
    master = lookup._pools[0].client
    _fill(master)

    def fail(*_):
        raise RuntimeError("no LastHitOnly")

    master.probe = fail
    assert lookup.lookup(SEQ, "L") == 48
    assert lookup.take_found_images("L") == []


def _split(lookup):
    """Holder r's parts and rank r's chunks in pool r, as each NIC puts them."""
    for rank, pool in enumerate(lookup._pools):
        pool.client.objects.update(_kv(6, rank))
        pool.client.objects.update(_part(rank, h) for h in IMAGES)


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
    # The next image below is leased whole instead; the failed try's other
    # part keeps its lease.
    assert lookup.take_found_images("L") == [IMAGES[-2]]
    assert lookup._pools[0].client.leased() & _parts(*IMAGES) == {
        _part(0, IMAGES[-2]),
        _part(0, IMAGES[-1]),
    }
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


def test_the_client_hands_the_policy_to_batch_probe_key():
    calls = []
    client = object.__new__(store_client.MooncakeStoreClient)
    client._count = lambda *a, **kw: None
    client._store = SimpleNamespace(
        batch_probe_key=lambda keys, *args: calls.append(args) or [1] * len(keys)
    )
    assert client.probe(["a", "b"], "LastHitOnly", 2) == [1, 1]
    assert calls == [("LastHitOnly", 2)]


@pytest.mark.parametrize("coevict, on", [(False, True), (True, True), (False, False)])
def test_the_stats_line_counts_the_lookup_that_logs_it(
    monkeypatch, clock, caplog, coevict, on
):
    monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", "1" if coevict else "0")
    lookup = _lookup(monkeypatch, clock, on=on)
    _fill(lookup._pools[0].client)
    clock.now += scheduler_mod._LOOKUP_STATS_INTERVAL_S
    with caplog.at_level(logging.INFO, logger="atom"):
        for _ in range(2):  # one stats line
            assert lookup.lookup(SEQ, "L") == 48
    line = "image_probes=1 image_keys_leased=2 image_fallbacks=0"
    assert caplog.text.count("image_probes=") == on and (line in caplog.text) == on
