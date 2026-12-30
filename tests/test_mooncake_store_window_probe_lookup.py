# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The SWA tail probe in the Mooncake Store scheduler lookup, on CPU.

The lookup asks for the SWA tails of Muse Spark's hybrid layout in the same
RPC as the chunks (`muse_swa.StoreTailProbe`). With
``ATOM_STORE_COEVICT_ORPHANS`` the chunks are first probed without a lease and
only the hit's chunks are then asked with one; the tails ride that second
call, up to the hit, so the lookup still leases nothing past it.
"""

from __future__ import annotations

import array
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store import scheduler as scheduler_mod
from atom.kv_transfer.offload.mooncake_store.config import StorePool
from atom.kv_transfer.offload.muse_swa import StoreTailProbe, tail_keys

CHUNK = 8
NAMESPACE = "atomkv1-window-probe"
MASTER = "10.0.0.1:26051"
METADATA = "http://10.0.0.1:26080/metadata"
WORLD = 2
PROMPT = 48  # six chunks


class FakeClient:
    """A `MooncakeStoreClient` stand-in: one set of objects, every call recorded,
    the keys the leasing ``exists`` granted a lease."""

    def __init__(self):
        self.objects: set[str] = set()
        self.leased: set[str] = set()
        self.calls: list[tuple[str, list[str]]] = []

    def exists(self, asked):
        self.calls.append(("exists", list(asked)))
        self.leased.update(key for key in asked if key in self.objects)
        return [int(key in self.objects) for key in asked]

    def probe(self, asked):
        self.calls.append(("probe", list(asked)))
        return [int(key in self.objects) for key in asked]

    def asked(self, op):
        return [batch for name, batch in self.calls if name == op]


def _lookup(monkeypatch, *, coevict):
    if coevict:
        monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", "1")
    else:
        monkeypatch.delenv("ATOM_STORE_COEVICT_ORPHANS", raising=False)
    cfg = SimpleNamespace(
        store_masters=lambda: [StorePool(MASTER, METADATA)],
        local_hostname="10.0.0.2",
    )
    lookup = scheduler_mod._StoreLookup(
        cfg, namespace=NAMESPACE, world=WORLD, chunk_tokens=CHUNK
    )
    lookup._pools[0].client = FakeClient()
    lookup.window_probe = StoreTailProbe(
        NAMESPACE, WORLD, set().__contains__, set().__contains__
    )
    return lookup


def _seq(num_tokens=PROMPT):
    return SimpleNamespace(
        id=0,
        token_ids=array.array("i", range(num_tokens)),
        num_prompt_tokens=num_tokens,
    )


HASHES = keys.chunk_hash_chain(list(range(PROMPT)), CHUNK)


def _chunk_key(index, rank):
    [key] = keys.chunk_keys(NAMESPACE, rank, WORLD, HASHES, index, index + 1)
    return key


def _tail_key(index, rank):
    return tail_keys(NAMESPACE, rank, WORLD, chunk_digest(HASHES, index), 1)[0]


def _store_chunks(lookup, count):
    lookup._pools[0].client.objects.update(
        _chunk_key(index, rank) for index in range(count) for rank in range(WORLD)
    )


def _store_tails(lookup, indices, ranks=range(WORLD)):
    lookup._pools[0].client.objects.update(
        _tail_key(index, rank) for index in indices for rank in ranks
    )


def _digests(indices):
    return [chunk_digest(HASHES, index) for index in indices]


# --- ATOM_STORE_COEVICT_ORPHANS off --------------------------------------------


def test_off_asks_the_tails_of_every_boundary_in_the_chunk_rpc(monkeypatch):
    lookup = _lookup(monkeypatch, coevict=False)
    _store_chunks(lookup, 3)
    _store_tails(lookup, [1, 4])  # one inside the hit, one past it
    assert lookup.lookup(_seq(), "L") == 3 * CHUNK
    [asked] = lookup._pools[0].client.asked("exists")
    assert asked[-WORLD * 6 :] == [
        _tail_key(index, rank) for index in range(6) for rank in range(WORLD)
    ]
    assert lookup.take_found_windows("L") == _digests([1, 4])
    assert lookup.take_found_windows("L") == []  # taken once


def test_off_a_tail_one_rank_lacks_is_not_found(monkeypatch):
    lookup = _lookup(monkeypatch, coevict=False)
    _store_chunks(lookup, 3)
    _store_tails(lookup, [1])
    _store_tails(lookup, [2], ranks=[0])
    assert lookup.lookup(_seq(), "L") == 3 * CHUNK
    assert lookup.take_found_windows("L") == _digests([1])


def test_off_images_and_tails_ride_the_same_rpc_and_are_told_apart(monkeypatch):
    from atom.kv_transfer.offload.mooncake_store import state_tier

    lookup = _lookup(monkeypatch, coevict=False)
    _store_chunks(lookup, 6)
    _store_tails(lookup, [2])
    probe = state_tier.StoreImageProbe(NAMESPACE, WORLD, [0], "layout", 4, CHUNK)
    lookup.image_probe = probe
    seq = _seq()
    seq.num_tokens, seq.cache_seed = PROMPT, -1
    images, image_keys = probe.keys(seq)
    lookup._pools[0].client.objects.update(image_keys)
    assert lookup.lookup(seq, "L") == 6 * CHUNK
    assert lookup.take_found_images("L") == images
    assert lookup.take_found_windows("L") == _digests([2])


# --- ATOM_STORE_COEVICT_ORPHANS on ---------------------------------------------


def test_on_the_tails_up_to_the_hit_ride_the_lease_pass(monkeypatch):
    lookup = _lookup(monkeypatch, coevict=True)
    _store_chunks(lookup, 3)
    _store_tails(lookup, [1, 4])
    assert lookup.lookup(_seq(), "L") == 3 * CHUNK
    client = lookup._pools[0].client
    # The probe pass asks the chunk keys only and leases nothing.
    [probed] = client.asked("probe")
    assert not any(key in probed for index in range(6) for key in _tails_at(index))
    # The lease pass asks the hit's chunks, then the tails of boundaries 0..hit.
    [leased] = client.asked("exists")
    assert leased[-WORLD * 3 :] == [
        _tail_key(index, rank) for index in range(3) for rank in range(WORLD)
    ]
    # A tail past the hit is neither asked nor leased.
    assert not any(key in leased for key in _tails_at(4))
    assert client.leased == {
        _chunk_key(index, rank) for index in range(3) for rank in range(WORLD)
    } | set(_tails_at(1))
    assert lookup.take_found_windows("L") == _digests([1])


def _tails_at(index):
    return [_tail_key(index, rank) for rank in range(WORLD)]


def test_on_a_full_hit_asks_every_boundary(monkeypatch):
    lookup = _lookup(monkeypatch, coevict=True)
    _store_chunks(lookup, 6)
    _store_tails(lookup, [0, 5])
    assert lookup.lookup(_seq(), "L") == 6 * CHUNK
    assert lookup.take_found_windows("L") == _digests([0, 5])


def test_on_a_miss_asks_no_tail_and_leases_nothing(monkeypatch):
    lookup = _lookup(monkeypatch, coevict=True)
    _store_tails(lookup, [0, 1, 2])
    assert lookup.lookup(_seq(), "L") == 0
    client = lookup._pools[0].client
    assert client.asked("exists") == [] and client.leased == set()
    assert lookup.take_found_windows("L") == []


def test_on_a_tail_one_rank_lacks_is_not_found(monkeypatch):
    lookup = _lookup(monkeypatch, coevict=True)
    _store_chunks(lookup, 4)
    _store_tails(lookup, [1])
    _store_tails(lookup, [2], ranks=[1])
    assert lookup.lookup(_seq(), "L") == 4 * CHUNK
    assert lookup.take_found_windows("L") == _digests([1])


@pytest.mark.parametrize("coevict", [False, True])
def test_of_the_known_tails_only_the_last_is_asked_for_and_leased(monkeypatch, coevict):
    lookup = _lookup(monkeypatch, coevict=coevict)
    known, saving = set(_digests([0, 2])), set(_digests([3]))
    lookup.window_probe = StoreTailProbe(
        NAMESPACE, WORLD, known.__contains__, saving.__contains__
    )
    _store_chunks(lookup, 5)
    _store_tails(lookup, [0, 1, 2, 3])
    assert lookup.lookup(_seq(), "L") == 5 * CHUNK
    leased = lookup._pools[0].client.leased
    # A load within this hit resumes at 2. 1 is not known yet, and 3 is still
    # being saved: its first object is there before its last.
    for boundary, asked in ((0, False), (1, True), (2, True), (3, False)):
        assert [key in leased for key in _tails_at(boundary)] == [asked] * WORLD
    assert lookup.take_found_windows("L") == _digests([1, 2])


def test_on_images_and_tails_ride_the_lease_pass_and_are_told_apart(monkeypatch):
    from atom.kv_transfer.offload.mooncake_store import state_tier

    lookup = _lookup(monkeypatch, coevict=True)
    _store_chunks(lookup, 6)
    _store_tails(lookup, [3])
    probe = state_tier.StoreImageProbe(NAMESPACE, WORLD, [0], "layout", 4, CHUNK)
    lookup.image_probe = probe
    seq = _seq()
    seq.num_tokens, seq.cache_seed = PROMPT, -1
    images, image_keys = probe.keys(seq)
    lookup._pools[0].client.objects.update(image_keys)
    assert lookup.lookup(seq, "L") == 6 * CHUNK
    assert lookup.take_found_images("L") == images
    assert lookup.take_found_windows("L") == _digests([3])
    [leased] = lookup._pools[0].client.asked("exists")
    # chunks, then images, then tails
    assert leased[-(len(image_keys) + WORLD * 6) : -WORLD * 6] == image_keys


def test_off_and_on_find_the_same_tails_inside_the_hit(monkeypatch):
    found = {}
    for coevict in (False, True):
        lookup = _lookup(monkeypatch, coevict=coevict)
        _store_chunks(lookup, 5)
        _store_tails(lookup, [0, 2, 4])
        assert lookup.lookup(_seq(), "L") == 5 * CHUNK
        found[coevict] = lookup.take_found_windows("L")
    assert found[False] == found[True] == _digests([0, 2, 4])


@pytest.mark.parametrize("coevict", [False, True])
def test_no_window_probe_leaves_the_lookup_as_before(monkeypatch, coevict):
    lookup = _lookup(monkeypatch, coevict=coevict)
    lookup.window_probe = None
    _store_chunks(lookup, 3)
    _store_tails(lookup, [1])
    assert lookup.lookup(_seq(), "L") == 3 * CHUNK
    assert lookup.take_found_windows("L") == []
    client = lookup._pools[0].client
    assert not any(
        key in call for call in client.asked("exists") for key in _tails_at(1)
    )
