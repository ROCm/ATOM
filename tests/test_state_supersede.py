# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A session's older CPU state images are demoted once it moves two turns on.

Without this, every turn of every session leaves one image in the CPU tier and
the tier's LRU cap is spent on images no request will load again (c80 AgentX:
600 kept, 5,485 evicted in 3,600 s).
"""

import itertools
import threading
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.dense.connector import DenseOffloadScheduler
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
    KimiK3OffloadConnector,
    KimiK3OffloadScheduler,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import (
    StateByteCodec,
    TouchResult,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.superseded import DemoteSuperseded
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.model_engine import state_retention
from atom.model_engine.state_offload import StateOffloadIndex
from atom.model_engine.state_retention import DemotedFirstLRU


def _index(cap=1000, **kw):
    """An index of about `cap` images with the LMCache tier's policy on it."""
    ix = StateOffloadIndex(max_cpu_entries=cap + 16, **kw)
    ix.retention = DemoteSuperseded()
    return ix


def _load(ix, req, h):
    assert ix.request_load(req, h)
    ix.complete_load(req)


def _release(ix, req, resumed, *stored):
    ix.on_release(req, resumed, stored, lambda h: False, lambda: stored)


def _turns(ix, *images):
    """A session: each image is stored by a request resumed from the last."""
    for parent, h in zip((-1,) + images, images):
        if parent != -1:
            ix.on_restore(parent)
        ix.note_stored(h)
        _release(ix, f"r{h}", parent, h)


def _order(ix):  # the index's images, the next one trimmed first
    return list(ix._eviction)


class _Codec:
    """A `StateByteCodec` with only its eviction order: the real `put` (which
    trims at `cap`), `demote`, `rewarm` and `touch`."""

    def __init__(self, cap):
        self._eviction = DemotedFirstLRU()
        self._cache_lock = threading.Lock()
        self._store_lock = threading.Lock()
        self._max_entries = cap
        self._storage = SimpleNamespace(remove=lambda key: None)
        self._local_cpu = None
        self._refresh = lambda key: (
            TouchResult.REFRESHED if key in self._eviction else TouchResult.GONE
        )
        self._put = lambda h, unit_ids, on_source_released: True
        self.key = lambda h: h
        for name in ("put", "demote", "rewarm", "touch", "_touch_key"):
            setattr(self, name, getattr(StateByteCodec, name).__get__(self))


@pytest.fixture
def plain_meta(monkeypatch):  # the dense half of the K3 metadata is empty
    monkeypatch.setattr(
        DenseOffloadScheduler,
        "build_connector_meta",
        lambda s: LMCacheOffloadMetadata(),
    )


def _k3(ix):
    """The K3 scheduler's metadata half, bound to `ix` as the engine binds it."""
    k3 = KimiK3OffloadScheduler.__new__(KimiK3OffloadScheduler)
    k3._block_manager = None
    k3._pending_state_loads, k3._pending_state_stores = [], []
    k3._pending_state_touches, k3._touch_generation = [], 0
    k3._refresh_save_stall = lambda: None
    k3.bind_block_manager(SimpleNamespace(state_offload=ix))
    return k3


def _worker(codec, loads):
    """A worker whose `start_load_kv` runs the real reorders and touches."""
    worker = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    worker._state_tier = SimpleNamespace(codec=codec)
    worker._touch_verdicts, worker._warned_touch_failure = {}, False
    worker._arm_joint_loads = worker._start_state_stores = lambda m: None
    worker._start_state_loads = lambda m: loads.append(list(codec._eviction))
    worker.producer_fence = SimpleNamespace(reset=lambda: None)
    return worker


class _Tier:
    """The engine's index and policy and a worker codec that trims at put,
    stepped as the scheduler steps them. `run` checks both hold the same images
    after each store and the same order after each step, unless a put is not
    reported or the codec lost an image the index has not heard of (a store put
    before a touch and reported after it is ordered at the report)."""

    def __init__(self, cap, clock):
        self.ix = _index(cap=cap, verified_for_s=1.0)
        self.k3 = _k3(self.ix)
        self.codec = _Codec(cap)
        self.loads = []  # the codec's order as each step's loads start
        self.worker = _worker(self.codec, self.loads)
        self.clock = clock
        self.puts, self.lost = set(), set()

    def run(self, ops):
        for op in ops.split():
            name, _, args = op.partition(":")
            getattr(self, name)(*(int(a) for a in args.split(",") if a))
            if self.puts or self.lost & self.ix.hashes:
                continue
            if name == "send":
                # The step's reorders and touches went before its loads.
                assert self.loads[-1] == list(self.codec._eviction), op
                assert list(self.codec._eviction) == _order(self.ix), op
            assert set(self.codec._eviction) == self.ix.hashes, op

    def put(self, h):  # the worker's put, reported later
        assert self.codec.put(h, ())
        self.puts.add(h)

    def store(self, h):
        if h not in self.puts:
            self.put(h)
        self.puts.discard(h)
        self.ix.note_stored(h)

    def turns(self, *images):
        for parent, h in zip((-1,) + images, images):
            self.turn(parent, h)

    def turn(self, parent, h):
        if parent != -1:
            self.ix.on_restore(parent)
        self.store(h)
        _release(self.ix, f"r{h}", parent, h)

    def link(self, parent, *stored):  # a release of images stored already
        _release(self.ix, f"l{stored[-1]}", parent, *stored)

    def use(self, h):
        self.ix.on_restore(h)

    def load(self, h):  # offered, not landed
        assert self.ix.request_load(f"load{h}", h)

    def loaded(self, h, image):  # a tier load for the turn storing `image`
        _load(self.ix, f"r{image}", h)
        self.codec._eviction.use(h)  # its `get`

    def forget(self, h):  # a failed load: gone on both sides
        self.ix.forget(h)
        self.codec._eviction.discard(h)

    def lose(self, h):  # LMCache evicted it itself
        self.codec._eviction.discard(h)
        self.lost.add(h)

    def want(self, h):
        self.ix.want_touch(h)

    def wait(self):  # the touch throttle interval passes
        self.clock[0] += 1.0

    def send(self):  # a step: the engine's metadata, applied by the worker
        self.ix.publish_touches(self.k3)
        self.worker.start_load_kv(self.k3.build_connector_meta())

    def verdict(self, h):  # the next verdict for `h` comes back
        touch = next(t for t in self.worker._touch_verdicts if t.prefix_hash == h)
        found = self.worker._touch_verdicts.pop(touch) is not TouchResult.GONE
        self.ix.apply_touch_verdict(h, found)


def test_a_load_that_lands_after_its_image_left_leaves_no_trace():
    ix = StateOffloadIndex(max_cpu_entries=1016, verified_for_s=5.0)
    ix.note_stored(1)
    assert ix.request_load("a", 1) and ix.request_load("b", 1)
    ix.fail_load("b")  # forgets 1
    ix.complete_load("a")
    assert 1 not in ix._verified_at and _order(ix) == []


def test_a_purge_keeps_the_links_of_indexed_images():
    ix = _index(cap=20)
    _turns(ix, 11, 22)
    # Stores that never land, up to the purge they trigger.
    for i in range(2 * 20 + 1024):
        _release(ix, f"x{i}", 11, -2 - i)
    assert ix.retention._parent == {22: 11}
    assert ix.retention._children == {11: {22}}


def test_when_a_request_leaves_no_image_in_the_tier():
    ix = _index()
    _turns(ix, 11, 22)
    ix.on_restore(22)
    _release(ix, "aborted before it stored one", 22)
    ix.on_restore(11)
    _release(ix, "its store failed", 22, 33)
    assert ix.request_load("load failed", 22)
    ix.abandon_load("load failed")
    ix.note_stored(44)
    _release(ix, "load failed", -1, 44)
    _release(ix, "stored what it resumed from", 22, 22)
    assert ix.retention.superseded_demoted == 0


def test_an_image_hbm_records_as_shared():
    # HBM's own record of 11 (`is_shared`), whatever this policy counted.
    ix = _index()
    _turns(ix, 11, 22)
    ix.note_stored(33)
    ix.on_release("r", 22, (33,), lambda h: h == 11, lambda: (33,))
    assert ix.retention.superseded_demoted == 0


def test_an_indexed_image_stays_shared_past_the_uses_cap(monkeypatch):
    monkeypatch.setattr(state_retention, "_RETENTION_CAP", 8)
    ix = _index(cap=3)
    ix.note_stored(5)
    for h in (5, 5, 6, 6):  # 6 is not in the tier
        ix.on_restore(h)
    for h in range(100, 200):  # HBM only
        ix.on_restore(h)
    policy = ix.retention
    never = lambda h: False
    assert policy.is_shared(5, never)
    assert not policy.is_shared(6, never)
    assert len(policy._uses) == 8 + len(ix.hashes)
    _turns(ix, 50, 51)  # 5 -> 50 -> 51 would supersede 5
    _release(ix, "r50", 5, 50)
    assert 5 not in policy._demoted and policy.superseded_demoted == 0


def test_a_shared_or_demoted_image_is_not_scanned(monkeypatch):
    # A shared prefix (a system prompt) has one child per request that
    # resumed from it; no turn scans them.
    ix = _index(cap=4 * 64 + 64)
    ix.note_stored(1)
    for c in range(100, 164):
        ix.on_restore(1)
        ix.note_stored(c)
        _release(ix, f"r{c}", 1, c)
    _turns(ix, 7, 8, 9)  # 7 demoted
    assert ix.retention.take_reorders(ix) == ([7], [])
    scanned = []
    real = DemoteSuperseded._superseded
    monkeypatch.setattr(
        DemoteSuperseded,
        "_superseded",
        lambda self, index, x: scanned.append(x) or real(self, index, x),
    )
    for c in (500, 501):  # a turn: another child of the shared 1
        ix.on_restore(1)
        ix.note_stored(c)
        _release(ix, f"r{c}", 1, c)
        ix.note_stored(c + 100)  # and its child
        _release(ix, f"r{c + 100}", c, c + 100)
    _release(ix, "r51", 50, 51)  # 50 never reached the tier
    ix.note_stored(51)
    ix.note_stored(52)
    _release(ix, "r52", 51, 52)
    ix.note_stored(19)  # 8 -> 19: 7, its grandparent, is demoted
    _release(ix, "r19", 8, 19)
    ix.note_stored(10)
    _release(ix, "r10", 9, 10)
    assert not {1, 7, 50} & set(scanned)
    assert ix.retention.take_reorders(ix) == ([8], [])


# `_Tier` ops; `_D`: 9, then 11 -> 22 -> 33, which demotes 11.
_D = "store:9 turns:11,22,33"
_F = "store:9 turns:11,22"
_V = ("verdict:11 send", "send verdict:11 send")

# "[cap:N] ops -> the index's order at the end (* unchecked) [; superseded_demoted
# superseded_rewarmed]"; the codec ends in the same order.
_CASES = [
    # What is demoted: the image two turns back, once its request ended
    # and the stores landed, in any order; oldest demote first, then LRU.
    "turns:11,22 use:22 store:33 send -> 11 22 33 ; 0 0",
    f"{_D} send -> 11 9 22 33 ; 1 0",
    "turns:11,22 link:22,33 send -> 11 22 ; 0 0",
    "turns:11,22 link:22,33 send store:33 send -> 11 22 33 ; 1 0",
    "turns:11 use:11 store:22 use:22 store:33 link:22,33 send -> 11 22 33 ; 0 0",
    (
        "turns:11 use:11 store:22 use:22 store:33 link:22,33 link:11,22 send "
        "-> 11 22 33 ; 1 0"
    ),
    (
        "cap:8 store:9 turns:1,2,3 turns:5 use:5 store:6 use:3 store:4 link:3,4 "
        "link:5,6 use:6 store:7 link:6,7 send store:101 store:102 store:103 "
        "store:104 send -> 3 6 4 7 101 102 103 104 ; 3 0"
    ),
    # The cap trims it first once the demote went out; before, the LRU
    # image, also when the store that demotes it fills the tier.
    f"cap:4 {_D} send store:44 send -> 9 22 33 44 ; 1 0",
    f"cap:4 {_D} store:44 send -> 11 22 33 44 ; 1 0",
    f"cap:3 {_F} link:22,33 store:33 send -> 11 22 33 ; 1 0",
    *(  # Chain 11 -> 22 -> 33 -> 44, all released first, landing in any order.
        "use:11 link:11,22 use:22 link:22,33 use:33 link:33,44 "
        + " ".join(f"store:{h}" for h in landing)
        + " send -> * ; 2 0"
        for landing in itertools.permutations((11, 22, 33, 44))
    ),
    # A request resumed by a tier load; its HBM image wins over the load.
    "turns:11,22 loaded:22,33 turn:-1,33 send -> 11 22 33 ; 1 0",
    "turns:11,22 loaded:11,33 turn:22,33 turn:33,44 send -> 22 11 33 44 ; 1 0",
    # An interval checkpoint nobody resumed from is left to the LRU.
    "turns:11 use:11 store:5 store:22 link:11,5,22 turn:22,33 send -> 11 5 22 33 ; 1 0",
    # What is kept: an image out of the tier already; the grandparent of
    # a parent not in the tier, its store failed or gone; an image the
    # next turn left nothing in the tier for; an image being loaded; an image
    # two requests resumed from, by HBM, by a tier load or both.
    "turns:11,22 forget:11 turn:22,33 send -> 22 33 ; 0 0",
    "turns:11 use:11 link:11,22 turn:22,33 send -> 11 33 ; 0 0",
    "turns:11,22 forget:22 turn:22,33 send -> 11 33 ; 0 0",
    "turns:11 use:11 store:22 use:22 link:22,33 link:11,22 send -> 11 22 ; 0 0",
    "turns:11,22 load:11 turn:22,33 send -> 11 22 33 ; 0 0",
    "turns:11,22 use:11 turn:22,33 send -> 11 22 33 ; 0 0",
    "turns:11,22 loaded:11,99 turn:22,33 send -> 22 11 33 ; 0 0",
    # Used again: restores, a load offered, before or after the demote
    # went out.
    f"{_D} use:11 send -> 9 22 33 11 ; 1 1",
    f"{_D} send use:11 use:11 send send -> 9 22 33 11 ; 1 1",
    f"{_D} send load:11 send -> 9 22 33 11 ; 1 1",
    "turns:1,2,3,4 send use:2 use:1 send -> 3 4 2 1 ; 2 2",
    f"{_D} send turn:22,34 send use:11 send -> 9 22 33 34 11 ; 1 1",
    # A re-store: a use, whose rewarm both sides apply with the next
    # metadata; until then both keep the demote, also when the worker put it
    # before the demote reached the codec and reported it after.
    f"cap:4 {_D} put:11 send store:11 store:44 send -> 9 22 33 44 ; 1 0",
    f"{_D} send store:11 store:44 send -> 9 22 33 44 11 ; 1 1",
    f"{_D} send use:11 store:11 store:44 send -> 9 22 33 44 11 ; 1 1",
    f"{_D} send store:11 turn:22,34 send -> 11 9 22 33 34 ; 2 0",
    f"{_D} send turn:9,11 send -> 9 22 33 11 ; 2 1",
    # A forget: a live successor gone makes the ancestor the fallback.
    f"{_D} send forget:22 send -> 9 33 11 ; 1 1",
    f"{_D} send forget:33 send -> 9 22 11 ; 1 1",
    f"{_D} send forget:33 store:44 send -> 9 22 44 11 ; 1 1",
    f"{_D} send turn:22,34 send forget:33 send -> 11 9 22 34 ; 1 0",
    f"{_D} send forget:33 turn:22,34 send -> 11 9 22 34 ; 2 0",
    f"{_D} send use:11 forget:11 send -> 9 22 33 ; 1 0",
    "turns:11,22,33,44 send forget:22 send -> 11 33 44 ; 2 0",
    (
        "turns:11,22,33 turns:40,41,42 turns:44,45,46 send forget:33 turn:22,35 "
        "send -> 40 44 11 22 41 42 45 46 35 ; 4 0"
    ),
    # A trim, with the demote or the rewarm not sent: stored again, it is
    # judged by what is left, two turns behind 33 still or the fallback once
    # 33 went; a rewarm owed goes out then.
    "cap:3 turns:11,22,33 store:44 store:55 store:66 store:11 send -> 55 66 11 ; 1 0",
    (
        "cap:3 turns:11,22,33 send use:11 store:44 store:55 store:66 store:11 send "
        "-> 55 66 11 ; 1 1"
    ),
    "cap:3 turns:11,22,33 store:44 forget:44 store:11 send -> 11 22 33 ; 2 0",
    "cap:3 turns:11,22,33 store:44 forget:33 store:11 send -> 22 44 11 ; 1 0",
    # A re-link moves the image to its new parent.
    f"{_D} send link:9,22 send forget:22 send -> 33 11 9 ; 2 2",
    # Around touches, at a full tier; `_V`: the verdict comes back before or
    # after the next metadata. A touch out while a store demotes its image,
    # the store put before the touch or after it; a found verdict is a use.
    *(f"cap:4 {_F} want:11 send turn:22,33 {v} -> 9 22 33 11" for v in _V),
    *(f"cap:4 {_F} put:33 want:11 send turn:22,33 {v} -> *" for v in _V),
    # A touch after the demote, sent or not, with a store reported first.
    *(f"cap:4 {_D} want:11 send store:44 {v} -> *" for v in _V),
    *(f"cap:4 {_D} send want:11 send store:44 {v} -> *" for v in _V),
    # A re-store while the touch is out.
    *(f"cap:4 {_D} send want:11 send store:11 {v} -> *" for v in _V),
    # Two touches out.
    (
        f"cap:4 {_D} send want:11 send wait want:11 send verdict:11 store:11 send "
        "verdict:11 send -> *"
    ),
    # A rewarm riding the same metadata as a touch.
    f"cap:4 {_D} send use:11 want:22 send -> 9 33 11 22",
    # A touch finds 33 gone, which rewarms 11, before a full tier's
    # stores are reported; 11's demote went out, or not yet.
    (
        f"cap:4 {_D} send want:33 lose:33 send put:44 put:45 verdict:33 store:44 "
        "store:45 send -> 9 22 44 45"
    ),
    (
        f"cap:4 {_F} store:33 want:33 lose:33 send link:22,33 put:44 put:45 "
        "verdict:33 store:44 store:45 send -> 22 44 45 11"
    ),
]


@pytest.mark.parametrize("case", _CASES)
def test_the_index_and_a_codec_trim_alike(case, offload_clock, plain_meta):
    """The policy's decisions, handed from the K3 metadata to a worker codec
    that trims at put, the index and the codec at equal caps keeping the same
    images at every put and the same order at every step, through each case
    and (at cap 4) the puts after it."""
    ops, _, expected = case.partition(" -> ")
    order, _, counts = expected.partition(" ; ")
    cap = int(ops.split()[0][4:]) if ops.startswith("cap:") else 1000
    tier = _Tier(cap, offload_clock)
    tier.run(ops.removeprefix(f"cap:{cap} "))
    assert order == "*" or _order(tier.ix) == [int(h) for h in order.split()]
    policy = tier.ix.retention
    counts = counts and [int(n) for n in counts.split()]
    assert not counts or counts == [
        policy.superseded_demoted,
        policy.superseded_rewarmed,
    ]
    if cap == 4:
        tier.run("store:55 send store:66 send store:77 send store:88 send")


@pytest.mark.parametrize(
    "cap, ops",
    [  # Its demote out before the trim, or not yet.
        (4, f"{_D} send store:44 store:11 send store:55 store:66"),
        (3, "turns:11,22,33 store:44 send forget:33 store:11 send store:55 store:66"),
    ],
)
def test_an_image_the_index_trimmed_demoted_is_warm_when_stored_again(
    cap, ops, offload_clock, plain_meta
):
    """A codec trims at a larger cap: stored again, it holds it warm too."""
    t = _Tier(cap, offload_clock)
    t.codec._max_entries = cap + 1
    for op in ops.split():
        name, _, args = op.partition(":")
        getattr(t, name)(*(int(a) for a in args.split(",") if a))
    assert 11 in t.ix.hashes and 11 in t.codec._eviction


def test_requests_never_released_leave_nothing_behind(monkeypatch):
    monkeypatch.setattr(state_retention, "_RETENTION_CAP", 4)
    ix = _index(cap=20)
    policy = ix.retention
    for h in range(1, 3000):
        ix.note_stored(h)
        _load(ix, f"never released {h}", h)
        _release(ix, f"r{h}", h, -h - 1)  # an image whose store never lands
    assert len(policy._loaded) == 4 and len(policy._parent) <= 2 * 20 + 1024
    assert sum(map(len, policy._children.values())) == len(policy._parent)
    assert policy._demoted <= ix.hashes


def test_a_step_with_only_a_reorder_is_work():
    # The engine drops metadata without work, and the lists are drained by then.
    for field in ("state_demotes", "state_rewarms"):
        meta = LMCacheOffloadMetadata()
        setattr(meta, field, [11])
        assert meta.has_work()
    setattr(meta, field, [11])
    assert meta.has_work()
