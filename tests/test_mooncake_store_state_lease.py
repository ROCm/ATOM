# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STORE_STATE_LEASE_USED on the Mooncake Store scheduler lookup, on CPU.

One fake client per pool, as in `test_mooncake_store_coevict`: its ``exists``
records the keys it leased, its ``probe`` leases nothing. Four ranks, a pool
each; the last rank holds the state images, as a PP4 draft window does.
"""

from __future__ import annotations

import logging
import random
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.mooncake_store import keys, state_tier
from atom.kv_transfer.offload.mooncake_store import scheduler as scheduler_mod
from atom.kv_transfer.offload.mooncake_store.config import StorePool
from tests.test_mooncake_store_coevict import (
    CHUNK,
    METADATA,
    NAMESPACE,
    FakeClient,
    InlineExecutor,
    _hashes,
)

WORLD = 4
CHUNKS = 6
MASTERS = [f"10.0.0.1:{26051 + 100 * i}" for i in range(WORLD)]


class OrderedClient(FakeClient):
    """A pool that evicts by lease deadline, the oldest first."""

    def __init__(self, can_probe=True):
        super().__init__()
        self.can_probe = can_probe
        self.now = 0
        self.deadline: dict[str, int] = {}

    def exists(self, asked):
        self.now += 1
        codes = super().exists(asked)
        for key, code in zip(asked, codes):
            if code:
                self.deadline[key] = self.now
        return codes


def _lookup(monkeypatch, *, used, coevict=False, can_probe=True, holders=(3,)):
    monkeypatch.setenv("ATOM_STORE_STATE_LEASE_USED", "1" if used else "0")
    monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", "1" if coevict else "0")
    monkeypatch.setattr(scheduler_mod, "DaemonExecutor", InlineExecutor)
    cfg = SimpleNamespace(
        store_masters=lambda: [StorePool(m, METADATA) for m in MASTERS],
        local_hostname="10.0.0.2",
    )
    lookup = scheduler_mod._StoreLookup(
        cfg, namespace=NAMESPACE, world=WORLD, chunk_tokens=CHUNK
    )
    for pool in lookup._pools:
        pool.client = OrderedClient(can_probe=can_probe)
    lookup.image_probe = state_tier.StoreImageProbe(
        NAMESPACE, WORLD, holders, "layout", CHUNK // 2, CHUNK
    )
    return lookup


def _seq(num_tokens=CHUNKS * CHUNK + 1):
    return SimpleNamespace(
        id=0,
        token_ids=list(range(num_tokens)),
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        cache_seed=-1,
    )


def _fill(lookup, seq, *, kv=CHUNKS, images=range(CHUNKS)):
    """Every rank's first `kv` chunks and the images at the end of `images`."""
    hashes = _hashes(CHUNKS * CHUNK)
    for rank, pool in enumerate(lookup._pools):
        pool.client.objects.update(
            keys.chunk_keys(NAMESPACE, rank, WORLD, hashes, 0, kv)
        )
    found, _, _ = lookup.image_probe.keys(seq)
    for i in images:
        for key in lookup.image_probe.image_keys([found[i]]):
            rank = int(key.split("/w")[1].split("of")[0])
            lookup._pools[rank].client.objects.add(key)
    return found


def _leased_images(lookup, images):
    """Chunk indices of the images whose every holder's key was leased."""
    leased = set().union(*(pool.client.leased for pool in lookup._pools))
    return [
        i
        for i, h in enumerate(images)
        if leased.issuperset(lookup.image_probe.image_keys([h]))
    ]


def _leased_kv(lookup):
    leased = set().union(*(pool.client.leased for pool in lookup._pools))
    return {key for key in leased if "/state-" not in key}


@pytest.mark.parametrize("coevict", [False, True])
def test_off_leases_every_image_in_the_same_calls_as_before(monkeypatch, coevict):
    lookup, seq = _lookup(monkeypatch, used=False, coevict=coevict), _seq()
    images = _fill(lookup, seq)
    assert lookup.lookup(seq, "r") == CHUNKS * CHUNK
    assert _leased_images(lookup, images) == list(range(CHUNKS))
    client = lookup._pools[3].client
    [asked] = client.asked("exists")
    assert asked[-CHUNKS:] == lookup.image_probe.image_keys(images)
    assert len(client.asked("probe")) == int(coevict)
    assert lookup.take_found_images("r") == images
    assert lookup.state_images_found == 0


@pytest.mark.parametrize("coevict", [False, True])
@pytest.mark.parametrize("holders", [(3,), (2, 3), range(WORLD)])
def test_on_leases_the_two_rightmost_usable_images(monkeypatch, coevict, holders):
    on = _lookup(monkeypatch, used=True, coevict=coevict, holders=holders)
    off = _lookup(monkeypatch, used=False, coevict=coevict, holders=holders)
    seq = _seq()
    images = _fill(on, seq)
    _fill(off, seq)
    assert on.lookup(seq, "r") == off.lookup(seq, "r") == CHUNKS * CHUNK
    assert _leased_images(on, images) == [4, 5]
    # The hit, the images found and the KV leases are the switch-off lookup's.
    assert on.take_found_images("r") == off.take_found_images("r") == images
    assert _leased_kv(on) == _leased_kv(off)
    assert (on.state_images_found, on.state_images_leased) == (6, 2)
    assert (on.state_images_not_leased, on.state_images_lost) == (4, 0)


@pytest.mark.parametrize("coevict", [False, True])
def test_on_leases_the_images_past_a_short_kv_hit_too(monkeypatch, coevict):
    lookup, seq = _lookup(monkeypatch, used=True, coevict=coevict), _seq()
    # KV to chunk 4; images at 0, 1, 2 and past the hit at 5, which a longer
    # KV hit in HBM may resume from.
    images = _fill(lookup, seq, kv=4, images=[0, 1, 2, 5])
    assert lookup.lookup(seq, "r") == 4 * CHUNK
    assert _leased_images(lookup, images) == [1, 2, 5]
    assert lookup.take_found_images("r") == [images[i] for i in (0, 1, 2, 5)]


def test_on_no_kv_hit_leases_every_image(monkeypatch):
    lookup, seq = _lookup(monkeypatch, used=True), _seq()
    images = _fill(lookup, seq, kv=0)
    assert lookup.lookup(seq, "r") == 0
    assert _leased_images(lookup, images) == list(range(CHUNKS))
    assert lookup.state_images_not_leased == 0


def _lose(lookup, images, lost):
    """Evict `lost` between the probe and the leasing call that follows."""
    client = lookup._pools[3].client
    probe = client.probe

    def probe_then_evict(asked):
        codes = probe(asked)
        if any("/state-" in key for key in asked):
            client.objects.difference_update(
                lookup.image_probe.image_keys([images[i] for i in lost])
            )
        return codes

    client.probe = probe_then_evict


@pytest.mark.parametrize("coevict", [False, True])
@pytest.mark.parametrize(
    ("lost", "leased"), [([5], [4]), ([4, 5], [0, 1, 2, 3]), (range(6), [])]
)
def test_on_an_image_lost_before_its_lease_is_not_found(
    monkeypatch, coevict, lost, leased
):
    lookup, seq = _lookup(monkeypatch, used=True, coevict=coevict), _seq()
    images = _fill(lookup, seq)
    _lose(lookup, images, lost)
    assert lookup.lookup(seq, "r") == CHUNKS * CHUNK
    assert _leased_images(lookup, images) == leased
    found = lookup.take_found_images("r")
    assert found == [h for i, h in enumerate(images) if i not in lost]
    assert lookup.state_images_lost == len(lost)
    # Two leasing calls at most, however many images the prefix has.
    leasing = [
        batch
        for batch in lookup._pools[3].client.asked("exists")
        if any("/state-" in key for key in batch)
    ]
    assert len(leasing) == (1 if lost == [5] else 2)


@pytest.mark.parametrize("coevict", [False, True])
@pytest.mark.parametrize("call", ["_ask", "_ask_each"])
def test_on_an_unanswered_image_call_keeps_the_kv_hit(monkeypatch, coevict, call):
    lookup, seq = _lookup(monkeypatch, used=True, coevict=coevict), _seq()
    _fill(lookup, seq)
    ask = getattr(lookup, call)

    def no_image_answer(asked, **kwargs):
        if "/state-" not in asked[0]:
            return ask(asked, **kwargs)
        return None if call == "_ask" else (None, *ask(asked, **kwargs)[1:])

    monkeypatch.setattr(lookup, call, no_image_answer)
    assert lookup.lookup(seq, "r") == CHUNKS * CHUNK
    assert _leased_images(lookup, lookup.image_probe.keys(seq)[0]) == []
    assert lookup.take_found_images("r") == []


@pytest.mark.parametrize("coevict", [False, True])
def test_on_without_probe_leases_every_image(monkeypatch, caplog, coevict):
    lookup = _lookup(monkeypatch, used=True, coevict=coevict, can_probe=False)
    seq = _seq()
    images = _fill(lookup, seq)
    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(2):
            assert lookup.lookup(seq, "r") == CHUNKS * CHUNK
    assert _leased_images(lookup, images) == list(range(CHUNKS))
    assert lookup.take_found_images("r") == images
    assert caplog.text.count("no batch_probe_key") == 1


def test_on_the_older_images_become_the_first_to_evict(monkeypatch):
    """A growing prompt looked up turn after turn: with the switch, only the
    images the last turns used are younger than the older images."""
    orders = {}
    for used in (False, True):
        lookup, seq = _lookup(monkeypatch, used=used), _seq()
        images = _fill(lookup, seq)
        for turn in range(2, CHUNKS + 1):
            assert lookup.lookup(_seq(turn * CHUNK + 1), "r") == turn * CHUNK
        deadline = lookup._pools[3].client.deadline
        orders[used] = [
            deadline.get(lookup.image_probe.image_keys([h])[0], 0) for h in images
        ]
    assert len(set(orders[False])) == 1  # every image as young as the last
    assert orders[True] == sorted(orders[True]) and len(set(orders[True])) == 5


@pytest.mark.parametrize("coevict", [False, True])
def test_on_and_off_agree_and_the_used_image_is_leased(monkeypatch, coevict):
    rng = random.Random(0)
    for _ in range(200):
        kv = rng.randrange(CHUNKS + 1)
        held = [i for i in range(CHUNKS) if rng.random() < 0.5]
        seq, answers = _seq(), []
        for used in (False, True):
            lookup = _lookup(monkeypatch, used=used, coevict=coevict)
            images = _fill(lookup, seq, kv=kv, images=held)
            answers.append(
                (
                    lookup.lookup(seq, "r"),
                    lookup.take_found_images("r"),
                    _leased_kv(lookup),
                )
            )
        assert answers[0] == answers[1]
        usable, past = [i for i in held if i < kv], [i for i in held if i >= kv]
        assert _leased_images(lookup, images) == usable[-2:] + past


def test_on_counts_are_logged_with_the_lookup_stats(monkeypatch, caplog):
    lookup, seq = _lookup(monkeypatch, used=True), _seq()
    _fill(lookup, seq)
    lookup._next_stats_at = 0.0
    with caplog.at_level(logging.INFO, logger="atom"):
        lookup.lookup(seq, "r")
        lookup._next_stats_at = 0.0
        lookup.lookup(seq, "r")
    assert "[OFFLOAD-STATE-LEASES] found=12 leased=4 not_leased=8 lost=0" in caplog.text


@pytest.mark.parametrize("retired", [0, 5])
def test_on_a_retired_image_shifts_no_other(monkeypatch, retired):
    """`StoreImageProbe.skip` drops an image from the ask; the others keep the
    chunk they end."""
    lookup, seq = _lookup(monkeypatch, used=True), _seq()
    images = _fill(lookup, seq, kv=5)
    lookup.image_probe.skip = {images[retired]: None}
    assert lookup.lookup(seq, "r") == 5 * CHUNK
    assert _leased_images(lookup, images) == ([3, 4, 5] if retired == 0 else [3, 4])
