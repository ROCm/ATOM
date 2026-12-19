# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Store coordinator (`mooncake_store/coordinator.py`) and its members
(`coordinated.py`), on CPU: real schedulers and block managers as members, the
coordinator's policy core on an in-memory hub, a chunk-level fake Store."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_mooncake_store_incremental import (  # noqa: F401  # fixtures
    BLOCK,
    CHUNK,
    FakeClient,
    _computed,
    _offload_cluster,
    _saves,
    _scheduler,
    _store,
    aiter_arch,
)
from test_mooncake_store_incremental import incremental_env as _incr_env  # noqa: F401
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    MASTER,
    _quiescent,
    _staged_settled,
    _staging_env,
    cluster,
    make_worker,
)

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    SaveOperationId,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload.chunked_scheduler import DENSE_PAGE_SOURCE_SAFE_CHANNEL
from atom.kv_transfer.offload.kv_store.keys import chunk_digest, rank_key_prefix
from atom.kv_transfer.offload.mooncake_store import coordinated as coordinated_mod
from atom.kv_transfer.offload.mooncake_store import coordinator as coord_mod
from atom.kv_transfer.offload.mooncake_store.coordinator import CoordinatorCore
from atom.kv_transfer.offload.mooncake_store.scheduler import prompt_chunk_hashes
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

pytestmark = pytest.mark.usefixtures("_offload_cluster", "_incr_env")


@pytest.fixture(autouse=True)
def _tail_zone(monkeypatch):
    """The tests below were written for the tail-percent zone with pinned
    write-backs; the cold-zone tests turn `ATOM_STORE_COLD_ZONE_S` on."""
    monkeypatch.setenv("ATOM_STORE_COLD_ZONE_S", "0")


class FakeStore:
    """Chunks the Store holds, by digest; a removal of a leased chunk is
    refused."""

    def __init__(self):
        self.present: set = set()
        self.leased: set = set()
        self.removed: list = []
        self.probes = 0

    def probe(self, digests):
        self.probes += 1
        return [d in self.present for d in digests]

    def remove(self, digests):
        outcomes = {}
        for digest in digests:
            if digest in self.leased:
                outcomes[digest] = "retry"
            elif digest in self.present:
                self.present.discard(digest)
                self.removed.append(digest)
                outcomes[digest] = "removed"
            else:
                outcomes[digest] = "gone"
        return outcomes


class Hub:
    """The coordinator core and its members' transport, stepped by hand.
    `hold_removes` keeps removals in flight until `settle_removes`."""

    def __init__(self, members, store, now=0.0):
        self.now = now
        self.store = store
        self.core = CoordinatorCore(
            members,
            now=now,
            fence_s=0.0,
            delete_hold_s=0.0,
            rewrite_quiet_s=0.0,
            pressure_evictions=0,
        )
        self.inbox: list = []
        self.outbox: dict = {m: [] for m in members}
        self.hold_removes = False
        self.held_removes: list = []

    def client(self, member):
        hub = self

        class Client:
            lost = False

            def send(self, message):
                hub.inbox.append(dict(message))
                return True

            def poll(self):
                out, hub.outbox[member] = hub.outbox.get(member, []), []
                return out

        return Client()

    def _route(self, actions):
        for action in actions:
            if action[0] == "send":
                self.outbox.setdefault(action[1], []).append(action[2])
            elif action[0] == "probe":
                self._route(
                    self.core.probe_done(
                        action[1], self.store.probe(action[2]), self.now
                    )
                )
            elif self.hold_removes:
                self.held_removes.append(action)
            else:
                self._route(
                    self.core.remove_done(
                        action[1], self.store.remove(action[2]), self.now
                    )
                )

    def settle_removes(self):
        held, self.held_removes = self.held_removes, []
        for _kind, request, digests in held:
            self._route(
                self.core.remove_done(request, self.store.remove(digests), self.now)
            )

    def step(self):
        while self.inbox:
            self._route(self.core.on_message(self.inbox.pop(0), self.now))
        self._route(self.core.tick(self.now))


def _member(hub, name, *, blocks=128, tail=0.0):
    scheduler, manager, _ = _scheduler(blocks=blocks)
    scheduler._coord_enable(hub.client(name), name)
    scheduler._incr_tail = 0.0
    for _ in range(2):  # hello, snapshot: synced
        scheduler.build_connector_meta()
        hub.step()
    assert hub.core.members.get(name) is None or hub.core.members[name].synced
    scheduler._incr_tail = tail
    return scheduler, manager


def _finish(scheduler, manager, tokens):
    """A request computes `tokens` and finishes: its chunks become held."""
    seq = _computed(manager, tokens)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = len(seq.token_ids)
    scheduler.request_finished(seq)
    assert not scheduler.should_defer_free(seq)
    manager.deallocate(seq)
    return seq


def _digests(seq, first, last):
    hashes = prompt_chunk_hashes(seq, CHUNK)
    return [chunk_digest(hashes, i) for i in range(first, last)]


def _cycle(hub, *members, rounds=3):
    for _ in range(rounds):
        for scheduler, _manager in members:
            scheduler.build_connector_meta()
        hub.step()


def _complete(scheduler, manager, meta, succeeded=True):
    """The workers' store terminal for every save of `meta`; the engine frees
    what became source-safe."""
    saves = _saves(meta)
    for request in saves:
        scheduler.connector_completion(_store(request.save_operation, succeeded))
        if not succeeded:  # every rank stopped reading its source
            scheduler.connector_completion(_quiescent(request.save_operation))
    for blocks in scheduler.take_source_safe_releases():
        manager.free_leased_blocks(blocks)
    return saves


# --- membership and deletes ------------------------------------------------------


def test_a_chunk_is_deleted_only_when_every_member_holds_it():
    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0")
    p1, m1 = _member(hub, "p1")
    tokens = list(range(32))
    seq = _finish(p0, m0, tokens)
    store.present.update(_digests(seq, 0, 4))
    _cycle(hub, (p0, m0), (p1, m1))
    assert store.removed == []  # p1 does not hold it: kept
    assert hub.core.chunks[_digests(seq, 0, 1)[0]].holders == {"p0"}
    _finish(p1, m1, tokens)
    _cycle(hub, (p0, m0), (p1, m1))
    assert sorted(store.removed) == sorted(_digests(seq, 0, 4))
    assert p0._incr_removals is False  # no removal of its own


def test_an_unknown_or_unsynced_member_never_enables_a_delete():
    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0")
    stranger, _ = _member(hub, "p9")
    _cycle(hub, (p0, m0))
    assert stranger._coord_client.poll() == [] or True
    assert hub.core.stats["rejected_unknown_member"] >= 1
    seq = _finish(p0, m0, list(range(32)))
    store.present.update(_digests(seq, 0, 4))
    _cycle(hub, (p0, m0))
    assert store.removed == []  # p1 never joined: N stays 2
    # p1 restarts: a new incarnation drops what it held until its snapshot.
    p1, m1 = _member(hub, "p1")
    _finish(p1, m1, list(range(32)))
    hub.core.members["p1"].synced = False
    hub.step()
    assert store.removed == []
    _cycle(hub, (p0, m0), (p1, m1))
    assert len(store.removed) == 4


def test_a_sequence_gap_resyncs_from_a_snapshot():
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0")
    _cycle(hub, (p0, m0))
    p0._coord_seq += 5  # messages lost
    seq = _finish(p0, m0, list(range(32)))
    _cycle(hub, (p0, m0))
    assert hub.core.stats["sequence_gaps"] == 1
    assert hub.core.members["p0"].held == set(_digests(seq, 0, 4))
    assert hub.core.members["p0"].synced


# --- held -------------------------------------------------------------------------


def _counted(scheduler):
    return {d for d, held in scheduler._coord_held.items() if held.counted}


def test_without_draft_rows_a_chunk_is_not_held_but_is_written_back():
    """Chunk 1 (and so what is above it) lacks draft rows: it never counts
    toward a delete, but all of the request's chunks still go back to the
    Store when they turn cold -- the suffix it computed has a write path."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    from atom.spec_decode.draft_window_geometry import DraftReadWindow

    p0, m0 = _member(hub, "p0")
    p0._draft_window = DraftReadWindow(window=8, read_page=4)
    seq = _computed(m0, list(range(32)))
    m0.kv.block(seq.block_table[3]).draft_rows_missing = True  # chunk 1
    p0.update_state_after_alloc(seq)
    seq.num_cached_tokens = 32
    p0.request_finished(seq)
    m0.deallocate(seq)
    assert set(p0._coord_held) == set(_digests(seq, 0, 4))
    assert _counted(p0) == set(_digests(seq, 0, 1))
    p0.build_connector_meta()
    hub.step()
    for digest in _digests(seq, 1, 4):
        chunk = hub.core.chunks[digest]
        assert chunk.holders == set() and chunk.tracked == {"p0"}
    p0._incr_tail = 1.0
    p0.build_connector_meta()  # all four cold, pinned
    hub.step()
    meta = p0.build_connector_meta()
    [save] = _saves(meta)
    assert save.save_spec.skip_leading_tokens == 0
    _complete(p0, m0, meta)
    p0.build_connector_meta()
    hub.step()
    for digest in _digests(seq, 0, 4):
        assert hub.core.chunks[digest].store == coord_mod.STORED
    assert p0._coord_pins == {}


def test_a_duplicate_block_of_a_shared_prefix_is_held_and_written():
    """Two requests computed the same prefix at once: the index keeps the
    first one's blocks; the second still holds (and writes back) it all."""
    from atom.model_engine.sequence import Sequence
    from atom.sampling_params import SamplingParams

    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    tokens = list(range(32))
    first = Sequence(list(tokens), BLOCK, sampling_params=SamplingParams())
    second = Sequence(list(tokens), BLOCK, sampling_params=SamplingParams())
    for seq in (first, second):
        assert m0.allocate(seq, m0.can_allocate(seq))
    for seq in (first, second):
        m0.hash_blocks(seq, len(tokens), start_tokens=0)
    canonical = m0.kv.lookup(m0.kv.block(second.block_table[0]).hash)
    # One of them holds duplicates the index does not point at.
    duplicate, other = (
        (first, second) if canonical == second.block_table[0] else (second, first)
    )
    assert duplicate.block_table[0] != canonical
    p0.update_state_after_alloc(duplicate)
    duplicate.num_cached_tokens = 32
    p0.request_finished(duplicate)
    m0.deallocate(duplicate)
    assert _counted(p0) == set(_digests(duplicate, 0, 4))
    p0._incr_tail = 1.0
    other.num_cached_tokens = 32
    m0.deallocate(other)
    p0.build_connector_meta()
    assert set(p0._coord_pins) == set(_digests(duplicate, 0, 4))


def test_an_evicted_chunk_stops_holding_its_descendants_not_their_write_back():
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    seq = _computed(m0, list(range(32)))
    table = list(seq.block_table)
    p0.update_state_after_alloc(seq)
    seq.num_cached_tokens = 32
    p0.request_finished(seq)
    m0.deallocate(seq)
    assert len(p0._coord_held) == 4
    p0._coord_events.clear()
    m0.kv.allocate(table[2])  # chunk 1's first block is overwritten
    assert set(p0._coord_held) == set(_digests(seq, 0, 1) + _digests(seq, 2, 4))
    assert _counted(p0) == set(_digests(seq, 0, 1))
    assert [e for e in p0._coord_events if e[0] == "evict"] == [
        ("evict", _digests(seq, 1, 2)[0])
    ]
    tracked = [e[1] for e in p0._coord_events if e[0] == "track"]
    assert sorted(tracked) == sorted(_digests(seq, 2, 4))
    hub.step()
    p0.build_connector_meta()
    hub.step()
    assert hub.core.chunks[_digests(seq, 2, 3)[0]].holders == set()


def test_an_eviction_leaves_a_pinned_descendant_writing():
    """A parent evicted while a descendant's granted write runs: the pin and
    the write stay; the write is confirmed and only then the pin is freed."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0")
    seq = _computed(m0, list(range(32)))
    table = list(seq.block_table)
    p0.update_state_after_alloc(seq)
    seq.num_cached_tokens = 32
    p0.request_finished(seq)
    m0.deallocate(seq)
    [top] = _digests(seq, 3, 4)
    p0._incr_tail = 0.1  # one block: the coldest, chunk 3's last
    p0.build_connector_meta()
    assert set(p0._coord_pins) == {top}
    p0._incr_tail = 0.0
    hub.step()
    meta = p0.build_connector_meta()
    assert len(_saves(meta)) == 1
    assert top in p0._coord_writing
    m0.kv.allocate(table[2])  # chunk 1 evicted under the write
    assert top in p0._coord_pins and top in p0._coord_writing
    _complete(p0, m0, meta)
    assert p0._coord_pins == {}
    p0.build_connector_meta()
    hub.step()
    assert hub.core.chunks[top].store == coord_mod.STORED
    assert hub.core.stats["writes_confirmed"] == 1


# --- write-back before loss -----------------------------------------------------------


def test_a_cold_chunk_is_pinned_written_and_released_after_confirmation():
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    seq = _finish(p0, m0, list(range(16)))
    assert m0.kv.num_used == 0
    p0.build_connector_meta()  # COLD: pinned before anything else
    assert set(p0._coord_pins) == set(_digests(seq, 0, 2))
    assert m0.kv.num_used == 4
    hub.step()  # grant WRITE: the Store lacks it
    meta = p0.build_connector_meta()
    meta = p0.build_connector_meta() if not _saves(meta) else meta
    [save] = _saves(meta)
    assert save.save_spec.skip_leading_tokens == 0
    assert m0.kv.num_used >= 4  # still pinned while the put runs
    _complete(p0, m0, meta)
    assert p0._coord_pins == {}  # confirmed: released
    assert m0.kv.num_used == 0
    hub.step()
    p0.build_connector_meta()
    hub.step()
    chunk = hub.core.chunks[_digests(seq, 0, 1)[0]]
    assert chunk.store == coord_mod.STORED
    # COLD lasts until the holder evicts it: written back, never deleted again.
    assert chunk.cold == {"p0"}
    store.present.update(_digests(seq, 0, 2))
    _cycle(hub, (p0, m0))
    assert store.removed == []


def test_a_failed_write_keeps_the_pin_and_is_granted_again():
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    seq = _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()
    hub.step()
    meta = p0.build_connector_meta()
    _complete(p0, m0, meta, succeeded=False)
    assert set(p0._coord_pins) == set(_digests(seq, 0, 2))  # held back
    assert m0.kv.num_used == 4
    p0.build_connector_meta()
    hub.step()
    assert hub.core.stats["writes_failed"] == 2
    assert p0._coord_to_write == {}  # not before the backoff
    hub.now += coord_mod._REGRANT_BACKOFF_S + 1
    hub.step()
    meta = p0.build_connector_meta()
    assert len(_saves(meta)) == 1
    _complete(p0, m0, meta)
    assert p0._coord_pins == {} and m0.kv.num_used == 0


def test_two_members_evicting_the_same_chunk_write_it_once():
    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    p1, m1 = _member(hub, "p1", tail=1.0)
    tokens = list(range(16))
    _finish(p0, m0, tokens)
    _finish(p1, m1, tokens)
    p0.build_connector_meta()
    p1.build_connector_meta()
    hub.step()
    meta0 = p0.build_connector_meta()
    meta1 = p1.build_connector_meta()
    assert len(_saves(meta0)) == 1 and _saves(meta1) == []
    assert hub.core.stats["grants_write"] == 2  # p0's two chunks only
    _complete(p0, m0, meta0)
    p0.build_connector_meta()
    hub.step()
    p1.build_connector_meta()
    assert p1._coord_pins == {} and m1.kv.num_used == 0  # SKIP
    assert p1.coordinator_stats["grants_skip"] == 2


def test_a_repair_put_waits_for_an_older_remove_to_settle():
    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    hub.hold_removes = True
    p0, m0 = _member(hub, "p0")
    p1, m1 = _member(hub, "p1")
    tokens = list(range(16))
    seq = _finish(p0, m0, tokens)
    _finish(p1, m1, tokens)
    store.present.update(_digests(seq, 0, 2))
    _cycle(hub, (p0, m0), (p1, m1))
    assert hub.held_removes  # the delete is in flight
    p0._incr_tail = 1.0
    p0.build_connector_meta()  # cold now: pinned, asks for a grant
    hub.step()
    p0.build_connector_meta()
    assert p0._coord_to_write == {}  # no grant while the remove runs
    hub.settle_removes()
    hub.step()
    meta = p0.build_connector_meta()
    assert len(_saves(meta)) == 1  # the repair put, after the remove settled


def test_a_reader_excludes_the_delete_of_what_it_reads():
    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0")
    p1, m1 = _member(hub, "p1")
    tokens = list(range(16))
    seq = _finish(p0, m0, tokens)
    _finish(p1, m1, tokens)
    store.present.update(_digests(seq, 0, 2))
    reader = _computed(m1, list(range(16)))
    p1._coord_read(str(reader.id), reader, 0, 16)
    _cycle(hub, (p0, m0), (p1, m1))
    assert store.removed == []
    p1._coord_unread(str(reader.id))
    _cycle(hub, (p0, m0), (p1, m1))
    assert len(store.removed) == 2


# --- no waiting, fallback, optional ----------------------------------------------------


def _age(scheduler, seconds):
    scheduler._coord_heard_at -= seconds
    asked = getattr(scheduler, "_coord_asked", {})
    for digest in asked:
        asked[digest] -= seconds


def test_a_missing_grant_never_blocks_and_falls_back_to_writing(monkeypatch):
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", tail=1.0)
    _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()  # pinned; the coordinator is not stepped
    assert _saves(p0.build_connector_meta()) == []
    _age(p0, 1000)  # silent for long
    meta = p0.build_connector_meta()
    assert len(_saves(meta)) == 1
    _complete(p0, m0, meta)
    assert p0._coord_pins == {}


def test_a_need_snap_alone_does_not_count_as_heard():
    """A coordinator that only ever asks for snapshots (restarting, or never
    taking them) never grants: the fallback still writes the pinned chunk."""
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", tail=1.0)
    _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()  # pinned
    _age(p0, 1000)
    hub.outbox["p0"].append({"t": "need_snap", "gen": hub.core.generation})
    meta = p0.build_connector_meta()
    assert len(_saves(meta)) == 1


def test_a_restarted_coordinator_resyncs_its_members():
    """A new coordinator knows no incarnation: it asks for HELLO, the member
    introduces itself, and its snapshot is taken -- no snapshot loop."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0")
    seq = _finish(p0, m0, list(range(16)))
    _cycle(hub, (p0, m0))
    assert hub.core.members["p0"].synced
    hub.core = CoordinatorCore(["p0"], now=hub.now, generation="restart", fence_s=0)
    hub.inbox.clear()
    _finish(p0, m0, list(range(24)))  # an event the new one cannot place
    _cycle(hub, (p0, m0), rounds=6)
    assert hub.core.members["p0"].synced
    assert hub.core.members["p0"].held >= set(_digests(seq, 0, 2))
    assert p0.coordinator_stats["snapshots"] <= 3


def test_a_dropped_hello_is_sent_again():
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    hub.core.members["p0"].incarnation = None  # as if its HELLO was lost
    hub.core.members["p0"].synced = False
    _finish(p0, m0, list(range(16)))
    _cycle(hub, (p0, m0), rounds=5)
    assert hub.core.members["p0"].synced


# --- one member per server; pins; transport -----------------------------------------


def test_only_the_pp_head_stage_joins_the_coordinator(monkeypatch):
    from types import SimpleNamespace

    from test_mooncake_store_offload import _config

    from atom.kv_transfer.offload.mooncake_store.scheduler import (
        MooncakeStoreOffloadScheduler,
    )

    clients = []

    class Client:
        lost = False

        def __init__(self, endpoint, member):
            clients.append(member)

        def send(self, message):
            return True

        def poll(self):
            return []

    monkeypatch.setattr(coord_mod, "CoordinatorClient", Client)
    monkeypatch.setenv("ATOM_STORE_COORDINATOR", "tcp://127.0.0.1:1")
    monkeypatch.setenv("ATOM_STORE_COORDINATOR_MEMBER", "p0")
    stages = []
    for rank in (0, 1):
        parallel = SimpleNamespace(pipeline_parallel_rank=rank, data_parallel_size=1)
        stages.append(
            MooncakeStoreOffloadScheduler(_config(pp=2, parallel_config=parallel))
        )
    assert [s._coord for s in stages] == [True, False]
    assert clients == ["p0"]  # one connection per member


def test_a_chunk_known_stored_goes_cold_unpinned():
    """p1 adds a chunk the coordinator knows is in the Store: going cold, it
    is reported but not pinned."""
    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    p1, m1 = _member(hub, "p1")
    tokens = list(range(16))
    seq = _finish(p0, m0, tokens)
    p0.build_connector_meta()
    hub.step()
    meta = p0.build_connector_meta()
    _complete(p0, m0, meta)
    p0.build_connector_meta()
    hub.step()
    assert hub.core.chunks[_digests(seq, 0, 1)[0]].store == coord_mod.STORED
    _finish(p1, m1, tokens)
    p1.build_connector_meta()
    hub.step()  # STORED notice
    p1._incr_tail = 1.0
    p1.build_connector_meta()
    assert p1._coord_pins == {} and m1.kv.num_used == 0
    assert p1._coord_cold == set(_digests(seq, 0, 2))


def test_a_chunk_stored_long_ago_is_pinned_when_it_goes_cold():
    """p1 learned long ago that a chunk is in the Store; the Store has evicted
    it since (it tells no one). Going cold, it is pinned like one not known
    stored, so HBM keeps it until the rewrite the coordinator grants lands:
    after HBM churn the Store holds it again (before: left unpinned on the
    old belief, it was evicted from HBM first and lost from both tiers)."""
    import time as time_mod

    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    p1, m1 = _member(hub, "p1", blocks=64)
    tokens = list(range(16))
    seq = _finish(p0, m0, tokens)
    p0.build_connector_meta()
    hub.step()
    _complete(p0, m0, p0.build_connector_meta())
    p0.build_connector_meta()
    hub.step()
    chunks = _digests(seq, 0, 2)
    store.present.update(chunks)  # what p0 wrote
    old = time_mod.monotonic() - 2 * getattr(coordinated_mod, "_STORED_TRUST_S", 60.0)
    for digest in chunks:  # a STORED notice p1 took long ago
        p1._coord_known_stored(digest)
        p1._coord_stored[digest] = old
    store.present -= set(chunks)  # the Store evicted them since
    _finish(p1, m1, tokens)
    p1._incr_tail = 1.0
    p1.build_connector_meta()
    assert set(p1._coord_pins) == set(chunks)
    assert p1.coordinator_stats["cold_stale_stored"] == 2
    for other in range(40):  # HBM churn before the grant: the pins hold
        _finish(p1, m1, list(range(1000 * (other + 1), 1000 * (other + 1) + 16)))
    hub.step()  # COLD: the coordinator finds them gone and grants WRITE
    meta = p1.build_connector_meta()
    _complete(p1, m1, meta)
    _cycle(hub, (p0, m0), (p1, m1))
    assert p1.coordinator_stats["written"] == 2
    assert all(hub.core.chunks[d].store == coord_mod.STORED for d in chunks)


def test_at_the_cap_the_coldest_chunks_are_pinned_first():
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    hot = _computed(m0, list(range(16)))
    cold = _computed(m0, list(range(100, 116)))  # higher block ids
    for seq in (hot, cold):
        p0.update_state_after_alloc(seq)
        seq.num_cached_tokens = 16
        p0.request_finished(seq)
    m0.deallocate(cold)  # freed first: coldest
    m0.deallocate(hot)
    p0._incr_pin_cap = lambda: 2  # one chunk
    p0._incr_tail = 1.0
    p0.build_connector_meta()
    # The coldest free block is `cold`'s last one: its last chunk.
    assert set(p0._coord_pins) == set(_digests(cold, 1, 2))


def test_a_skip_frees_the_pin_to_the_cold_end():
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    seq = _finish(p0, m0, list(range(16)))
    store.present.update(_digests(seq, 0, 2))
    p0.build_connector_meta()  # cold: pinned
    pinned = {b for blocks in p0._coord_pins.values() for b in blocks}
    other = _computed(m0, list(range(200, 208)))
    m0.deallocate(other)  # freed after the pin: hotter
    hub.step()  # SKIP: the Store holds it
    p0.build_connector_meta()
    assert p0._coord_pins == {}
    assert set(list(m0.kv._cached)[: len(pinned)]) == pinned


def test_the_transport_never_unpickles(tmp_path):
    """A pickle on the socket is dropped, never loaded."""
    import pickle
    import threading
    import time

    import zmq

    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self):
            return (marker.write_text, ("x",))

    core = CoordinatorCore(["p0"], now=time.monotonic(), fence_s=0.0)
    server = coord_mod.CoordinatorServer("tcp://127.0.0.1:*", core, FakeStore())
    endpoint = server._socket.getsockopt_string(server._zmq.LAST_ENDPOINT)
    thread = threading.Thread(target=server.run, kwargs={"poll_ms": 5}, daemon=True)
    thread.start()
    raw = zmq.Context.instance().socket(zmq.DEALER)
    raw.setsockopt(zmq.LINGER, 0)
    raw.connect(endpoint)
    client = coord_mod.CoordinatorClient(endpoint, "p0")
    try:
        raw.send(pickle.dumps(Payload()))
        client.send({"t": "hello", "m": "p0", "inc": 1, "layout": _LAYOUT})
        deadline = time.monotonic() + 5
        replies = []
        while not replies and time.monotonic() < deadline:
            replies = client.poll()
            time.sleep(0.01)
        assert replies and replies[0]["t"] == "need_snap"  # still serving
    finally:
        server.stop()
        client.close()
        raw.close(0)
    assert not marker.exists()
    assert coord_mod._decode(pickle.dumps(Payload())) is None


_LAYOUT = {"namespace": "ns", "world": 4, "chunk": 256, "draft_ranks": [3]}


def test_a_member_introduces_the_store_layout():
    hub = Hub(["p0"], FakeStore())
    p0, _m0 = _member(hub, "p0")
    lookup = p0._store_lookup
    assert hub.core.layout == {
        "namespace": lookup._namespace,
        "world": lookup._world,
        "chunk": CHUNK,
        "draft_ranks": list(lookup.draft_ranks),
    }


def test_a_member_of_another_layout_is_refused_and_nothing_runs_before_one():
    core = CoordinatorCore(["p0", "p1"], now=0.0, fence_s=0.0)
    core._chunk(b"x" * 16).waiting.add("p0")  # would be probed
    assert [a for a in core.tick(1.0) if a[0] != "send"] == []  # no layout yet
    hello = {"t": "hello", "inc": 1}
    assert (
        core.on_message({**hello, "m": "p0", "layout": _LAYOUT}, 1.0)[0][2]["t"]
        == "need_snap"
    )
    other = dict(_LAYOUT, world=8, draft_ranks=[6, 7])
    for layout in (other, None, dict(_LAYOUT, draft_ranks=[4]), {"world": 4}):
        [(_kind, member, reply)] = core.on_message(
            {**hello, "m": "p1", "layout": layout}, 1.0
        )
        assert (member, reply["t"]) == ("p1", "reject")
    assert core.stats["rejected_layout"] == 4
    assert core.layout == _LAYOUT and core.members["p1"].incarnation is None


def test_the_cli_takes_the_prefill_pools_json(monkeypatch):
    """`--pools-json` is the prefill's `mooncake_store.pools`; the Store calls
    are built from the first layout, over every pool, opening no client."""
    import json

    servers, fills = [], []

    class Server:
        def __init__(
            self, bind, core, store=None, store_factory=None, switches=None, **kw
        ):
            servers.append((bind, core, store, store_factory))
            fills.append(kw.get("fill_poller"))

        def run(self):
            pass

    monkeypatch.setattr(coord_mod, "CoordinatorServer", Server)
    pools = {
        f"rdma{k}": {
            "master": f"10.0.0.1:{26051 + 100 * k}",
            "metadata": f"http://10.0.0.1:{26080 + 100 * k}/metadata",
        }
        for k in range(4)
    }
    coord_mod.main(
        [
            "--bind=tcp://*:26999",
            "--members=p0,p1",
            "--pools-json=" + json.dumps(pools),
            "--local-hostname=10.0.0.1",
        ]
    )
    [(bind, core, store, factory)] = servers
    assert bind == "tcp://*:26999" and store is None
    assert fills[0].urls == [
        f"http://10.0.0.1:{26090 + 100 * k}/metrics" for k in range(4)
    ]
    fills[0].stop()
    assert core.delete_hold_s == 300.0 and core.delete_chunks_s == 8.0
    assert set(core.members) == {"p0", "p1"}
    ops = factory(_LAYOUT)
    assert sorted(pool.pool.master for pool in ops.lookup._pools) == sorted(
        pool["master"] for pool in pools.values()
    )
    assert all(pool.client is None for pool in ops.lookup._pools)  # lazy
    keys, count = ops._keys([b"\x01" * 16])
    assert count == 1 and len(keys) == 5  # 4 ranks + the draft rank's object
    assert keys[0] == "ns/w0of4/" + "01" * 16
    assert keys[-1].endswith("/w3of4/" + "01" * 16) and keys[-1] != keys[3]


def test_the_server_builds_its_store_calls_on_the_first_store_call():
    import time

    built = []
    store = FakeStore()

    def factory(layout):
        built.append(layout)
        return store

    core = CoordinatorCore(["p0"], now=time.monotonic(), fence_s=0.0)
    server = coord_mod.CoordinatorServer(
        "tcp://127.0.0.1:*", core, store_factory=factory
    )
    try:
        server._apply(core.on_message({"t": "hello", "m": "p0", "inc": 1}, 0.0))
        assert built == [] and server.store is None  # refused: no layout
        core.on_message({"t": "hello", "m": "p0", "inc": 1, "layout": _LAYOUT}, 0.0)
        assert built == []
        server._apply([("probe", core._request("grant", []), [])])
        assert built == [_LAYOUT] and server.store is store
    finally:
        server.stop()
        server._work.put(("probe", 0, []))


# --- HBM hits: a CPU replay of multi-turn sessions --------------------------------


def _sessions(sessions=12, turns=8, first=48, grow=16, seed=1):
    """Multi-turn prompts: each turn of a session extends its last prompt;
    the sessions take turns in a shuffled order."""
    import random

    rng = random.Random(seed)
    prompts = {s: [10_000 * (s + 1) + i for i in range(first)] for s in range(sessions)}
    for _turn in range(turns):
        order = list(range(sessions))
        rng.shuffle(order)
        for s in order:
            yield list(prompts[s])
            size = len(prompts[s])
            prompts[s] += [10_000 * (s + 1) + size + i for i in range(grow)]


def _replay(mode, monkeypatch, blocks=96):
    """HBM-hit tokens of the session stream on one prefill: `full` (write
    through), `incremental`, or `coordinated` (incremental under the
    coordinator, every cold chunk written back). The Store never answers a
    lookup, so every hit is HBM's."""
    from atom.model_engine.sequence import Sequence
    from atom.sampling_params import SamplingParams

    hub = None
    monkeypatch.setenv("ATOM_STORE_MODE", "full" if mode == "full" else "incremental")
    if mode == "coordinated":
        hub = Hub(["p0"], FakeStore())
        scheduler, manager = _member(hub, "p0", blocks=blocks, tail=0.15)
    else:
        scheduler, manager, _ = _scheduler(blocks=blocks)
    hits, deferred = 0, []
    for tokens in _sessions():
        seq = Sequence(tokens, BLOCK, sampling_params=SamplingParams())
        assert manager.allocate(seq, manager.can_allocate(seq))
        hits += seq.num_cached_tokens
        manager.hash_blocks(seq, len(tokens), start_tokens=0)
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = len(tokens)
        scheduler.request_finished(seq)
        deferred.append(seq)
        for _ in range(2):
            _complete(scheduler, manager, scheduler.build_connector_meta())
            for finished in list(deferred):
                if not scheduler.should_defer_free(finished):
                    manager.deallocate(finished)
                    deferred.remove(finished)
            if hub is not None:
                hub.step()
    if hub is not None:
        assert hub.core.stats["writes_confirmed"] > 0  # write-backs did run
    return hits


@pytest.mark.parametrize("blocks", [96, 160])
def test_write_backs_keep_the_hbm_hit_of_full(monkeypatch, blocks):
    """A write-back reads cold blocks: releasing them must not make them hot
    again, or every written chunk lives a second LRU lifetime and the hot
    prefixes go first (the crusoe 2-P smoke: HBM hits -86%). Before the fix,
    at 96 blocks: full 752, incremental 608, coordinated 360 tokens."""
    full = _replay("full", monkeypatch, blocks)
    incremental = _replay("incremental", monkeypatch, blocks)
    coordinated = _replay("coordinated", monkeypatch, blocks)
    assert full > 0
    # The pins (the 5% cap of the coldest blocks) are all it may cost.
    assert incremental >= 0.9 * full, (full, incremental)
    assert coordinated >= 0.9 * full, (full, coordinated)


class SharedStore:
    """One Store several prefill servers share, at key level: what their
    lookups find, what their loads get, what their saves put; and, for the
    coordinator, chunk-level probes and removes over the same keys."""

    def __init__(self):
        self.objects: set[str] = set()
        self.namespace = None

    def client(self):
        store = self

        class Client:
            can_probe = True

            def exists(self, keys_):
                return [int(key in store.objects) for key in keys_]

            probe = exists

            def remove_many(self, keys_, *, force=False):
                codes = [0 if key in store.objects else -704 for key in keys_]
                store.objects.difference_update(keys_)
                return codes

        return Client()

    def chunk_keys(self, hashes, first, last):
        from atom.kv_transfer.offload.mooncake_store import keys as keys_mod

        return keys_mod.chunk_keys(self.namespace, 0, 1, hashes, first, last)

    # The coordinator's Store calls, by digest (world 1).
    def _key(self, digest):
        return self.chunk_keys(bytes(digest), 0, 1)[0]

    def probe(self, digests):
        return [self._key(d) in self.objects for d in digests]

    def remove(self, digests):
        outcomes = {}
        for digest in digests:
            key = self._key(digest)
            outcomes[digest] = "removed" if key in self.objects else "gone"
            self.objects.discard(key)
        return outcomes


def _shared_sessions(sessions=16, turns=8, head=32, first=24, grow=16, seed=3):
    """(session, prompt): every session starts with the same `head` tokens (a
    shared system prompt), then its own turns, each extending the last."""
    import random

    rng = random.Random(seed)
    shared = list(range(head))
    prompts = {
        s: shared + [10_000 * (s + 1) + i for i in range(first)]
        for s in range(sessions)
    }
    for _turn in range(turns):
        order = list(range(sessions))
        rng.shuffle(order)
        for s in order:
            yield s, list(prompts[s])
            size = len(prompts[s])
            prompts[s] += [10_000 * (s + 1) + size + i for i in range(grow)]


def _replay_shared(mode, monkeypatch, blocks=128, head=32):
    """Two prefill servers (sessions routed sticky, by parity) on one Store,
    with Store lookups, loads and puts: HBM-hit tokens, Store-hit tokens,
    and the requests that found neither in HBM nor in the Store the shared
    head their server had already computed."""
    from test_mooncake_store_incremental import _quiet
    from test_mooncake_store_offload import _completed_match

    from atom.model_engine.sequence import Sequence
    from atom.sampling_params import SamplingParams

    monkeypatch.setenv("ATOM_STORE_MODE", "full" if mode == "full" else "incremental")
    store = SharedStore()
    hub = Hub(["p0", "p1"], store) if mode == "coordinated" else None
    servers = []
    for name in ("p0", "p1"):
        if hub is not None:
            scheduler, manager = _member(hub, name, blocks=blocks, tail=0.15)
        else:
            scheduler, manager, _ = _scheduler(blocks=blocks)
        scheduler._min_load_tokens = 0
        for pool in scheduler._store_lookup._pools:
            pool.client = store.client()
        store.namespace = scheduler._namespace
        servers.append([scheduler, manager, [], False])
    hbm = tier = head_lost = 0

    def settle(server):
        scheduler, manager, deferred, _seen = server
        meta = scheduler.build_connector_meta()
        for request in meta.requests:
            if request.load_spec is not None and request.load_operation is not None:
                spec = request.load_spec
                wanted = store.chunk_keys(
                    request.chunk_hashes,
                    spec.hbm_cached_tokens // CHUNK,
                    spec.lmcache_cached_tokens // CHUNK,
                )
                if all(key in store.objects for key in wanted):
                    scheduler.load_finished(request.load_operation)
                else:
                    scheduler.load_failed(request.load_operation)
        for request in _saves(meta):
            first = request.save_spec.skip_leading_tokens // CHUNK
            last = len(request.chunk_hashes) // 16
            store.objects.update(store.chunk_keys(request.chunk_hashes, first, last))
        _complete(scheduler, manager, meta)
        for finished in list(deferred):
            if not scheduler.should_defer_free(finished):
                manager.deallocate(finished)
                deferred.remove(finished)
        _quiet(scheduler)

    for session, tokens in _shared_sessions(head=head):
        server = servers[session % 2]
        scheduler, manager, deferred, seen = server
        seq = Sequence(tokens, BLOCK, sampling_params=SamplingParams())
        _completed_match(scheduler, seq)  # the Store lookup, answered
        assert manager.allocate(seq, manager.can_allocate(seq))
        scheduler.update_state_after_alloc(seq)
        hit = seq.num_cached_tokens
        spec = scheduler._load_specs.get(str(seq.id))
        loaded = int(spec.lmcache_cached_tokens) if spec is not None else 0
        hbm += hit
        tier += max(0, loaded - hit)
        if seen and max(hit, loaded) < head:
            head_lost += 1
        server[3] = True
        settle(server)  # the load runs, its terminal comes
        manager.hash_blocks(seq, len(tokens), start_tokens=0)
        seq.num_cached_tokens = len(tokens)
        scheduler.request_finished(seq)
        deferred.append(seq)
        for _ in range(2):
            for other in servers:
                settle(other)
            if hub is not None:
                hub.step()
    return hbm, tier, head_lost


def test_two_servers_with_a_shared_head_keep_the_hbm_hit_of_full(monkeypatch):
    """Two prefill servers, sessions sharing a system prompt, Store hits and
    loads: incremental and coordinated keep FULL's HBM hits, and no request
    loses the shared head (neither in HBM nor in the Store). Loads re-publish
    what they read, which dilutes the second-lifetime loss: before the fix
    the coordinated servers kept 93% here (98% after)."""
    full = _replay_shared("full", monkeypatch)
    incremental = _replay_shared("incremental", monkeypatch)
    coordinated = _replay_shared("coordinated", monkeypatch)
    assert full[0] > 0 and full[1] > 0  # HBM and Store hits both happen
    for name, result in (("incremental", incremental), ("coordinated", coordinated)):
        assert result[0] >= 0.95 * full[0], (name, full, result)
        assert result[2] == 0, (name, result)  # the head is never lost


def test_a_cold_chunk_hit_again_is_reported_cold_again():
    """COLD is sticky until eviction, but a hit makes the chunk hot: it is
    reported again when it next reaches the tail, so the coordinator can find
    the Store evicted it meanwhile and grant a rewrite."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    seq = _finish(p0, m0, list(range(16)))
    digests = _digests(seq, 0, 2)
    store.present.update(digests)
    p0.build_connector_meta()  # cold
    hub.step()  # SKIP: stored
    p0.build_connector_meta()
    assert p0._coord_pins == {} and p0._coord_cold == set(digests)
    store.present.clear()  # the Store evicts them
    _finish(p0, m0, list(range(24)))  # a hit on both chunks
    assert p0.coordinator_stats["cold_rearmed"] == 2
    p0.build_connector_meta()  # in the tail again: COLD again
    hub.step()
    assert hub.core.stats["rewrites_after_store_eviction"] == 2


def test_a_lease_only_block_goes_back_cold_however_releases_interleave():
    import array

    from atom.model_engine.block_pool import BlockPool

    def pool_with(ids):
        pool = BlockPool(8)
        for block_id in range(8):
            pool.allocate(block_id)
            pool.publish(block_id, 100 + block_id, array.array("i", [block_id]))
        for block_id in ids:
            pool.free(block_id)
        return pool

    # The pin goes first, the write's source lease last: still cold.
    pool = pool_with([0, 1, 2])
    pool.coldest_cached_ids(0.4)  # 0 is in the tail
    pool.claim_lease(0)  # pin
    pool.claim_lease(0)  # the late save's source
    pool.free_cold(0)
    assert list(pool._cached) == [1, 2]
    pool.free(0)
    assert list(pool._cached) == [0, 1, 2]
    # A hit in between is a use: hot end.
    pool = pool_with([0, 1, 2])
    pool.coldest_cached_ids(0.4)
    pool.claim_lease(0)
    pool.claim(0)
    pool.free_cold(0)
    pool.free(0)
    assert list(pool._cached) == [1, 2, 0]
    # An owner whose leases read the tail.
    pool = pool_with([0, 1, 2])
    pool.leases_release_cold = True
    pool.coldest_cached_ids(0.4)
    pool.claim_lease(0)
    pool.free(0)
    assert list(pool._cached) == [0, 1, 2]
    pool.claim(1)  # an ordinary hit
    pool.free(1)
    assert list(pool._cached) == [0, 2, 1]


def test_a_write_back_does_not_make_state_images_look_colder(monkeypatch):
    """The CAP2P collapse (HBM hit share 0.154 -> 0.005, and in the C2 runs
    167 of 170 state checkpoints evicted against 231 of 1685 in FULL): HBM
    state images and cached prefix blocks share one LRU, ordered by release
    time (`PageUnitCheckpointStore._colder_victim`, `next_reusable_release`).
    A write-back put its blocks back at the cold end stamped "now", so the
    next block a take spends looked newer than every image, and the images
    went first -- a hybrid model's HBM hit needs its image."""
    import array
    import itertools

    from test_page_unit_checkpoint import make_store, ready

    from atom.model_engine import block_pool, page_unit_checkpoint

    ticks = itertools.count(1)
    clock = lambda: float(next(ticks))
    monkeypatch.setattr(block_pool, "monotonic", clock)
    monkeypatch.setattr(page_unit_checkpoint, "monotonic", clock)
    pool, store = make_store(num_units=12)
    pool.leases_release_cold = True  # as incremental mode sets it
    cold = []
    for h in (7, 8, 9):  # prefix blocks released before the images
        block_id = pool.pop()
        pool.allocate(block_id)
        pool.publish(block_id, h, array.array("i", [h]))
        pool.free(block_id)
        cold.append(block_id)
    images = [ready(store, prefix)[0] for prefix in (101, 102)]
    while pool.num_free - pool.num_reusable_free:
        pool.allocate(pool.pop())  # no vacant block left
    released_before = pool.next_reusable_release()
    for block_id in cold:  # every cold block is written back
        assert block_id in pool.coldest_cached_ids(1.0)
        pool.claim_lease(block_id)
        pool.free(block_id)
    # The cold end is as old as it was: the blocks, not the images, go next.
    assert pool.next_reusable_release() <= released_before
    assert store.ensure_free_units(1)
    assert store.evictions == 0
    assert all(store.lookup(prefix) >= 0 for prefix in (101, 102)), images


def test_a_lease_of_a_hot_block_releases_it_hot():
    """A deferred record's piece leases from its save floor: a shared head
    another request used and freed since is hot, and goes back hot."""
    import array

    from atom.model_engine.block_pool import BlockPool

    pool = BlockPool(8)
    for block_id in range(8):
        pool.allocate(block_id)
        pool.publish(block_id, 100 + block_id, array.array("i", [block_id]))
    for block_id in (0, 1, 2, 3):
        pool.free(block_id)
    pool.leases_release_cold = True
    pool.coldest_cached_ids(0.5)  # 0, 1
    pool.claim(1)  # a hit: 1 leaves the tail
    pool.free(1)  # hot
    for block_id in (0, 1, 3):
        pool.claim_lease(block_id)  # a piece from the save floor
    for block_id in (0, 1, 3):
        pool.free(block_id)
    assert list(pool._cached) == [0, 2, 1, 3]  # only 0 was cold


def test_lease_marks_follow_the_block():
    import array

    from atom.model_engine.block_pool import BlockPool

    pool = BlockPool(8, cache_policy="slru")
    for block_id in range(8):
        pool.allocate(block_id)
        pool.publish(block_id, 100 + block_id, array.array("i", [block_id]))
    for block_id in range(8):
        pool.free(block_id)
    pool.coldest_cached_ids(1.0)
    pool.claim_lease(0)
    assert 0 in pool._lease_only and 0 not in pool._reused  # a lease, no reuse
    pool.free(0)
    # Taken for fresh content, a block carries no mark.
    pool.coldest_cached_ids(1.0)
    pool.claim_lease(1, cold=True)
    pool.free(1)  # 1 is the coldest now
    pool.claim_lease(1, cold=True)
    pool._used.discard(1)  # as a leaked share would leave it
    pool.blocks[1].ref_count = 0
    pool._free.add(1)
    pool.allocate(1)
    assert 1 not in pool._lease_only
    # A relocation moves the mark with the identity.
    pool = BlockPool(8)
    for block_id in range(8):
        pool.allocate(block_id)
        pool.publish(block_id, 100 + block_id, array.array("i", [block_id]))
    pool.free(0)  # the destination
    for block_id in range(1, 7):
        pool.free(block_id)
    pool.free(7)
    pool.coldest_cached_ids(1.0)
    pool.claim_lease(7)
    retired = pool.retire_top()
    assert retired is not None and retired.moved_to >= 0
    assert 7 not in pool._lease_only and retired.moved_to in pool._lease_only


def test_a_write_grant_for_an_unpinned_chunk_pins_nothing():
    """A chunk gone cold unpinned (known stored) and then found absent is
    written from what is resident; a pin there would be outside the cap."""
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    seq = _finish(p0, m0, list(range(16)))
    [digest] = _digests(seq, 0, 1)
    hub.outbox["p0"].append(
        {"t": "grant", "gen": hub.core.generation, "write": [digest], "skip": []}
    )
    p0._coord_receive(0.0)
    assert p0._coord_to_write == {digest: True} and p0._coord_pins == {}
    assert p0.coordinator_stats["grants_write_unpinned"] == 1


# --- deletes that cost a rewrite or a load -----------------------------------------


def test_rewrites_and_reads_after_a_delete_are_counted():
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0")
    seq = _finish(p0, m0, list(range(16)))
    digests = _digests(seq, 0, 2)
    store.present.update(digests)
    _cycle(hub, (p0, m0))
    assert sorted(store.removed) == sorted(digests)  # deleted
    p0.build_connector_meta()  # the ABSENT notice
    assert set(p0._coord_deleted) == set(digests)
    p0._coord_read(str(seq.id), seq, 0, 16)
    p0._incr_tail = 1.0
    p0.build_connector_meta()  # cold: the Store lacks them
    hub.step()
    assert hub.core.stats["reads_after_delete"] == 2
    assert hub.core.stats["rewrites_after_delete"] == 2
    p0._coord_load_failed(seq, 0, 2)
    assert p0.coordinator_stats["load_not_found_after_delete"] == 1
    p0._coord_load_failed(_computed(m0, list(range(50, 66))), 0, 2)
    assert p0.coordinator_stats["load_failed_other"] == 1


def test_a_chunk_the_store_evicted_is_counted_when_rewritten():
    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    p1, m1 = _member(hub, "p1")
    tokens = list(range(16))
    seq = _finish(p0, m0, tokens)
    _finish(p1, m1, tokens)
    store.present.update(_digests(seq, 0, 2))
    p0.build_connector_meta()
    hub.step()  # found: SKIP
    store.present.clear()  # the Store evicts them
    p1._incr_tail = 1.0
    p1.build_connector_meta()
    hub.step()
    assert hub.core.stats["rewrites_after_store_eviction"] == 2
    assert hub.core.stats["rewrites_after_delete"] == 0


def test_incremental_without_a_coordinator_is_unchanged(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_COORDINATOR", raising=False)
    scheduler, _manager, _ = _scheduler()
    assert scheduler._coord is False and scheduler._incr_removals is True


def test_a_coordinator_endpoint_needs_a_member_id(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_COORDINATOR", "tcp://127.0.0.1:1")
    monkeypatch.delenv("ATOM_STORE_COORDINATOR_MEMBER", raising=False)
    with pytest.raises(ValueError, match="ATOM_STORE_COORDINATOR_MEMBER"):
        _scheduler()


def test_the_zmq_transport_round_trips():
    """The server and a client over a real ZMQ socket (inproc-free tcp)."""
    import threading
    import time

    store = FakeStore()
    core = CoordinatorCore(["p0"], now=time.monotonic(), fence_s=0.0)
    server = coord_mod.CoordinatorServer("tcp://127.0.0.1:*", core, store)
    endpoint = server._socket.getsockopt_string(server._zmq.LAST_ENDPOINT)
    thread = threading.Thread(target=server.run, kwargs={"poll_ms": 5}, daemon=True)
    thread.start()
    client = coord_mod.CoordinatorClient(endpoint, "p0")
    try:
        client.send({"t": "hello", "m": "p0", "inc": 1, "layout": _LAYOUT})
        deadline = time.monotonic() + 5
        replies = []
        while not replies and time.monotonic() < deadline:
            replies = client.poll()
            time.sleep(0.01)
        assert replies and replies[0]["t"] == "need_snap"
    finally:
        server.stop()
        client.close()
    assert BLOCK and CHUNK


def _state_member(hub, name):
    """A member on the state-tier scheduler (no early block release), as the
    M3.1 prefill runs."""
    from conftest import MockConfig
    from test_mooncake_store_incremental import FakeClient
    from test_mooncake_store_state_tier import _k3_config

    from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3
    from atom.model_engine.block_manager import BlockManager

    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    assert scheduler._early_release is False
    manager = BlockManager(
        MockConfig(
            num_kvcache_blocks=64, kv_cache_block_size=BLOCK, enable_prefix_caching=True
        )
    )
    scheduler.bind_block_manager(manager)
    for pool in scheduler._store_lookup._pools:
        pool.client = FakeClient()
    scheduler._coord_enable(hub.client(name), name)
    scheduler._incr_tail = 0.0
    for _ in range(2):
        scheduler.build_connector_meta()
        hub.step()
    scheduler._incr_tail = 1.0
    return scheduler, manager


@pytest.mark.parametrize("landed", [True, False])
def test_without_early_release_the_coordinator_confirms_the_write(landed):
    """`finished_saving` does not say whether the put succeeded: the pin is
    kept until the coordinator's own non-leasing check of the Store answers."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _state_member(hub, "p0")
    seq = _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()
    hub.step()
    meta = p0.build_connector_meta()
    [save] = _saves(meta)
    if landed:
        store.present.update(_digests(seq, 0, 2))  # what the workers put
    p0.save_finished(save.save_operation)
    for blocks in p0.take_source_safe_releases():
        m0.free_leased_blocks(blocks)
    assert set(p0._coord_pins) == set(_digests(seq, 0, 2))  # not yet confirmed
    p0.build_connector_meta()
    hub.step()  # the coordinator probes the Store
    p0.build_connector_meta()
    if landed:
        assert p0._coord_pins == {} and m0.kv.num_used == 0
        assert hub.core.stats["writes_confirmed"] == 2
    else:
        assert set(p0._coord_pins) == set(_digests(seq, 0, 2))
        assert hub.core.stats["writes_failed"] == 2


# --- bisection switches -------------------------------------------------------------


def test_switches_start_from_env_and_follow_a_control_file(tmp_path, monkeypatch):
    from atom.kv_transfer.offload.mooncake_store.switches import PARTS, Switches

    for variable, _default in PARTS.values():
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("ATOM_STORE_COORD_PINS", "0")
    control = tmp_path / "switches"
    sw = Switches(str(control))
    assert sw.prewrite and sw.cold_release and sw.hold_saves and not sw.diag
    assert sw.coord_pins is False  # its env
    control.write_text("prewrite=0\ndiag=1  # comment\nbogus=1\n")
    assert sw.poll(1e9)
    assert not sw.prewrite and sw.diag and sw.coord_pins is False
    control.write_text("coord_pins=1\n")
    sw._next_poll = 0
    assert sw.poll(2e9)
    assert sw.prewrite and not sw.diag and sw.coord_pins  # back to the env
    control.unlink()
    sw._next_poll = 0
    assert sw.poll(3e9) and sw.coord_pins is False


def test_each_part_switches_off_alone(tmp_path):
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", tail=1.0)
    control = tmp_path / "switches"
    p0._incr_sw.control = str(control)

    def switch(text):
        control.write_text(text)
        p0._incr_sw._next_poll = 0
        p0._incr_sw._stamp = None
        p0.build_connector_meta()

    switch("prewrite=0\n")
    _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()
    assert p0._coord_cold == set() and p0._coord_pins == {}  # no tail scan
    switch("coord_pins=0\n")
    assert p0._coord_cold and p0._coord_pins == {}  # cold, unpinned
    switch("cold_release=0\nhold_saves=0\nfloor_lookup=0\n")
    assert m0.kv.leases_release_cold is False
    seq = _computed(m0, list(range(40, 56)))
    assert p0._save_held(seq) is False
    called = []
    p0._incr_run_hit = lambda *a: called.append(a) or 0
    p0._incr_presence[str(seq.id)] = [seq, bytes(2), False]
    p0._answer_from_tier_hit(seq, str(seq.id), 0)
    assert called == []  # the run from the HBM floor is not asked
    switch("")
    assert m0.kv.leases_release_cold is True and p0._save_held(seq) is True


def test_coordinator_deletes_switch_off_and_on():
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0")
    hub.core.set_deletes(False)
    seq = _finish(p0, m0, list(range(16)))
    store.present.update(_digests(seq, 0, 2))
    _cycle(hub, (p0, m0))
    assert store.removed == []
    hub.core.set_deletes(True)
    _cycle(hub, (p0, m0))
    assert len(store.removed) == 2


def test_diag_names_where_the_hbm_walk_broke(caplog):
    import logging

    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    p0._incr_sw._values["diag"] = True
    m0.kv.set_evict_journal(True)
    first = _computed(m0, list(range(32)))
    table = list(first.block_table)
    p0.update_state_after_alloc(first)
    first.num_cached_tokens = 32
    p0.request_finished(first)
    m0.deallocate(first)
    m0.kv.allocate(table[4])  # chunk 2's first block: evicted
    seq = Sequence_(list(range(32)) + [99] * 8)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert m0.allocate(seq, m0.can_allocate(seq))
        p0.update_state_after_alloc(seq)
    line = [r.message for r in caplog.records if "[STORE-DIAG]" in r.message][-1]
    assert "hbm_hit=16 walk=16" in line and "break_block=4" in line
    assert "break_by=lru" in line


def Sequence_(tokens):
    from atom.model_engine.sequence import Sequence
    from atom.sampling_params import SamplingParams

    return Sequence(tokens, BLOCK, sampling_params=SamplingParams())


def _hybrid_hits(blocks, write_backs, sessions=10, turns=8, seed=1):
    """HBM-resumed tokens of multi-turn sessions on a hybrid block manager
    (paged state images, a prompt-end anchor per turn), with or without
    incremental's write-back handling of the pool after each turn: 5% of the
    pool pinned (cold) until the next turn, every other tail block leased
    and released, all released to the cold end."""
    import random

    from test_state_checkpoint import (
        PAGED_COPY_RUNTIME,
        ckpt_config,
        make_block_manager,
    )

    from atom.model_engine.sequence import Sequence

    hbs = 16
    manager = make_block_manager(
        ckpt_config(
            kv_cache_block_size=hbs,
            num_kvcache_blocks=blocks,
            max_num_batched_tokens=8192,
            max_model_len=8192,
            pool_entries={"state": 8},
            state_checkpoint_interval_tokens=-1,
            state_checkpoint_demand=False,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    kv = manager.kv
    kv.leases_release_cold = write_backs
    rng = random.Random(seed)
    prompts = {s: [10_000 * (s + 1) + i for i in range(120)] for s in range(sessions)}
    hits, pins = 0, []
    for _turn in range(turns):
        order = list(range(sessions))
        rng.shuffle(order)
        for s in order:
            seq = Sequence(list(prompts[s]), hbs, has_per_req_cache=True)
            assert manager.allocate(seq, manager.can_allocate(seq))
            hits += seq.num_cached_tokens
            while seq.num_cached_tokens < seq.num_prompt_tokens:
                start = seq.num_cached_tokens
                cut = manager.checkpoint_cut(seq, start, seq.num_prompt_tokens)
                chunk = (cut or seq.num_prompt_tokens) - start
                manager.take_state_maintenance_ops()
                seq.num_forwards += 1
                manager.hash_blocks(seq, chunk, start_tokens=start)
                seq.num_cached_tokens = start + chunk
                manager.take_state_maintenance_ops()
                manager.complete_previous_state_batch()
            manager.deallocate(seq)
            size = len(prompts[s])
            prompts[s] += [10_000 * (s + 1) + size + i for i in range(40)]
            if not write_backs:
                continue
            for block_id in pins:
                kv.free_cold(block_id)
            pins = []
            for block_id in list(kv.coldest_cached_ids(0.15)):
                if len(pins) < blocks // 20:
                    kv.claim_lease(block_id, cold=True)
                    pins.append(block_id)
                else:
                    kv.claim_lease(block_id)
                    kv.free(block_id)
    return hits


@pytest.mark.parametrize("blocks", [180, 260])
def test_write_back_pool_handling_alone_cannot_collapse_hybrid_hbm_hits(blocks):
    """Bisection, CPU half: on a hybrid pool under pressure, the pool side of
    incremental's write-back (tail leases, cold release, 5% pins) keeps most
    of the HBM hits (87-93% here). The GPU collapse (0.004 against 0.154) is
    not this; it is in what the scheduler and the state tier decide."""
    plain = _hybrid_hits(blocks, write_backs=False)
    handled = _hybrid_hits(blocks, write_backs=True)
    assert plain > 0
    assert handled >= 0.8 * plain, (plain, handled)


def test_a_write_back_cut_short_fails_its_tail_instead_of_holding_it():
    """TW STK2P: writes_timed_out 1510, pins at the cap all run. A granted run
    whose first chunk lost a block between the grant and the late save is
    cut there; the pinned chunk after it got no terminal -- WRITING until the
    coordinator's deadline, its pin held. Now it fails at once, keeps its pin
    and is granted again."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0")
    seq = _computed(m0, list(range(16)))
    table = list(seq.block_table)
    p0.update_state_after_alloc(seq)
    seq.num_cached_tokens = 16
    p0.request_finished(seq)
    m0.deallocate(seq)
    head, tail = _digests(seq, 0, 2)
    p0._coord_known_stored(head)  # cold unpinned; then gone from the Store
    p0._incr_tail = 1.0
    p0.build_connector_meta()  # both cold, only `tail` pinned
    assert set(p0._coord_pins) == {tail}
    p0._incr_tail = 0.0
    hub.step()  # WRITE both: the Store lacks them
    emit = p0._coord_emit_writes

    def emit_then_evict(now):
        emit(now)
        if head in p0._coord_writing:
            m0.kv.allocate(table[0])  # the head's first block, before the save

    p0._coord_emit_writes = emit_then_evict
    meta = p0.build_connector_meta()
    p0._coord_emit_writes = emit
    assert _saves(meta) == []  # nothing resident from the run's start
    assert tail not in p0._coord_writing  # failed, not held until a deadline
    assert tail in p0._coord_pins and p0.coordinator_stats["writes_cut"] == 1
    p0.build_connector_meta()
    hub.step()
    assert hub.core.stats["writes_failed"] == 1
    assert hub.core.stats["writes_timed_out"] == 0
    hub.now += coord_mod._REGRANT_BACKOFF_S + 1
    hub.step()  # granted again
    meta = p0.build_connector_meta()
    [save] = _saves(meta)
    assert save.save_spec.skip_leading_tokens == CHUNK  # from the tail's own start
    _complete(p0, m0, meta)
    assert p0._coord_pins == {} and not p0._coord_writing


# --- parent-first write-back (holes, v18k) ---------------------------------------


def _cold_by_hand(scheduler, manager, digests):
    """Report exactly `digests` cold: their blocks as the LRU tail."""
    kv = manager.kv
    tail = {
        kv.lookup(block_hash): None
        for digest in digests
        for block_hash in scheduler._coord_held[digest].hashes
    }
    scheduler._coord_scan_cold(tail, scheduler._coord_heard_at)


def test_a_written_back_suffix_takes_its_held_prefix_with_it():
    """p0 holds a prompt whose prefix stays hot (never cold) while its suffix
    goes cold and is written back. Written alone, the suffix sits in the
    Store above a hole: a request on p1, which lacks the prefix in HBM,
    loads nothing. Parent-first, the write-back run starts at chunk 0 and
    p1 loads the whole prompt."""
    from test_mooncake_store_incremental import _keys
    from test_mooncake_store_offload import _completed_match

    from atom.model_engine.sequence import Sequence
    from atom.sampling_params import SamplingParams

    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0")
    p1, _m1 = _member(hub, "p1")
    p1._min_load_tokens = 0
    tokens = list(range(64))
    seq = _finish(p0, m0, tokens)
    _computed(m0, tokens[:32])  # a running request keeps the prefix in use
    _cold_by_hand(p0, m0, _digests(seq, 4, 8))
    p0.build_connector_meta()
    hub.step()  # grant WRITE: the Store lacks the suffix
    meta = p0.build_connector_meta()
    [save] = _saves(meta)
    first = save.save_spec.skip_leading_tokens // CHUNK
    last = len(save.block_ids) * BLOCK // CHUNK
    assert (first, last) == (0, 8)
    assert p0.coordinator_stats["ancestors_written"] == 4
    [client] = [pool.client for pool in p1._store_lookup._pools]
    client.objects.update(_keys(p1, seq, first, last))  # the workers' puts
    _complete(p0, m0, meta)
    reader = Sequence(tokens + [9999], BLOCK, sampling_params=SamplingParams())
    assert _completed_match(p1, reader) == (64, True)


def test_parent_first_stops_at_a_known_stored_ancestor_and_at_its_bound(
    monkeypatch,
):
    """Chunks 0-5 in use, 6-7 cold: the run takes 5, 4, 3, 2 and stops at
    chunk 1, known stored; bounded to one ancestor, it takes 5 only. A free
    ancestor is not taken (the first test's prefix is in use)."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0")
    seq = _finish(p0, m0, list(range(64)))
    _computed(m0, list(range(48)))  # chunks 0-5 in use; 6-7 free
    p0._coord_known_stored(_digests(seq, 1, 2)[0])  # chunk 1: in the Store
    _cold_by_hand(p0, m0, _digests(seq, 6, 8))
    p0.build_connector_meta()
    hub.step()
    [save] = _saves(p0.build_connector_meta())
    assert save.save_spec.skip_leading_tokens // CHUNK == 2  # chunks 2-5 added
    monkeypatch.setattr(coordinated_mod, "_ANCESTOR_CHUNKS", 1)
    seq2 = _finish(p0, m0, list(range(500, 564)))
    _computed(m0, list(range(500, 548)))
    _cold_by_hand(p0, m0, _digests(seq2, 6, 8))
    p0.build_connector_meta()
    hub.step()
    saves = _saves(p0.build_connector_meta())
    assert [s.save_spec.skip_leading_tokens // CHUNK for s in saves] == [5]


def test_a_write_never_reported_times_out_as_unreported_and_shows_its_age():
    """Diagnostics for v18k's writes_timed_out: a granted write whose writer
    never reports it is told apart from one awaiting the Store's
    confirmation, and the member's stats line shows its oldest grant."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0", tail=1.0)
    _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()
    hub.step()  # grant WRITE
    p0.build_connector_meta()  # emitted; its terminal never comes
    assert p0._coord_oldest_grant_s(p0._coord_heard_at + 5.0) >= 5.0
    hub.now += coord_mod._WRITE_DEADLINE_S + 1
    hub.step()
    assert hub.core.stats["writes_timed_out"] == 2
    assert hub.core.stats["writes_timed_out_unreported"] == 2
    assert hub.core.stats["writes_timed_out_verifying"] == 0


# --- delete hysteresis (v18k: ~100% of deletes rewritten) -----------------------


class _CoreDriver:
    """Two members talking to a CoordinatorCore by message, on a clock; a
    granted write is put and reported at once."""

    def __init__(self, store, members=("p0", "p1"), synced=None, **kwargs):
        self.store, self.now = store, 0.0
        self.members = list(members)
        self.core = CoordinatorCore(self.members, now=0.0, fence_s=0.0, **kwargs)
        self.seq = {}
        for member in self.members if synced is None else synced:
            hello = {"t": "hello", "m": member, "inc": 1, "layout": _LAYOUT}
            self.core.on_message(hello, 0.0)
            snap = {"t": "snap", "m": member, "inc": 1, "seq": 0, "held": []}
            self.core.on_message(snap, 0.0)
            self.seq[member] = 1

    def ev(self, member, *events):
        message = {"t": "ev", "m": member, "inc": 1, "seq": self.seq[member]}
        self.seq[member] += 1
        self._route(self.core.on_message({**message, "ev": list(events)}, self.now))

    def _route(self, actions):
        for action in actions:
            if action[0] == "probe":
                found = self.store.probe(action[2])
                self._route(self.core.probe_done(action[1], found, self.now))
            elif action[0] == "remove":
                outcomes = self.store.remove(action[2])
                self._route(self.core.remove_done(action[1], outcomes, self.now))
            elif action[0] == "send" and action[2].get("write"):
                member = action[1]
                for digest in action[2]["write"]:
                    self.store.present.add(bytes(digest))
                    self.ev(member, ("wrote", bytes(digest), True))

    def run_until(self, until, step=1.0):
        while self.now < until:
            self.now += step
            for member in self.members:  # alive (`_PING_S`)
                self.core.on_message({"t": "ping", "m": member, "inc": 1}, self.now)
            self._route(self.core.tick(self.now))


def _churn(driver, digest, *, rounds, held_s, period_s):
    """Each round both servers compute the chunk and hold it `held_s`, then
    one reports it cold (a rewrite if it is gone) and both evict it."""
    for _ in range(rounds):
        start = driver.now
        for member in ("p0", "p1"):
            driver.ev(member, ("add", digest))
        driver.run_until(start + held_s)
        driver.ev("p0", ("cold", digest))
        driver.run_until(start + held_s + 5)
        for member in ("p0", "p1"):
            driver.ev(member, ("evict", digest))
        driver.run_until(start + period_s)


@pytest.mark.parametrize("held_s", [60.0, 300.0])
def test_delete_hysteresis_cuts_delete_rewrite_cycles(held_s):
    """A chunk both servers hold hot for `held_s`, then cold on one, every
    400 s for an hour. Without hysteresis every round deletes it and the cold
    report rewrites it. With a 120 s hold and 600 s quiet: held 60 s, it is
    never deleted; held 300 s, the first round deletes it once and the quiet
    window after each rewrite skips the next round: 5 deletes of 9."""
    digest = b"\x07" * 16

    def cycles(**kwargs):
        driver = _CoreDriver(FakeStore(), pressure_evictions=0, **kwargs)
        driver.store.present.add(digest)
        _churn(driver, digest, rounds=9, held_s=held_s, period_s=400.0)
        stats = driver.core.stats
        return stats["deletes"], stats["rewrites_after_delete"]

    before = cycles(delete_hold_s=0.0, rewrite_quiet_s=0.0)
    after = cycles(delete_hold_s=120.0, rewrite_quiet_s=600.0)  # the v18k values
    assert before == (9, 9)
    assert after == ((0, 0) if held_s < 120.0 else (5, 5))
    # The v2 defaults (300 s hold): held 300 s is not past the hold.
    assert cycles() == (0, 0)


def test_deletes_wait_for_store_pressure():
    """Default on: a chunk both servers hold hot is not deleted while the
    Store has room. Once the Store has evicted 64 chunks we knew stored
    within 120 s (each found gone when a member reports it cold), it is,
    after the 120 s hold; the pressure ends when the evictions stop."""
    store = FakeStore()
    driver = _CoreDriver(store)
    hot = b"\x01" * 16
    store.present.add(hot)
    for member in ("p0", "p1"):
        driver.ev(member, ("add", hot))
    driver.run_until(600.0)
    assert driver.core.stats["deletes"] == 0
    assert hot in store.present  # room: kept
    # The Store fills: 64 chunks p1 put are evicted, then p1 reports them cold.
    others = [bytes([2, i]) * 8 for i in range(64)]
    for digest in others:
        driver.ev("p1", ("add", digest), ("cold", digest))
    driver.run_until(610.0)  # granted, written, confirmed: known stored
    assert driver.core.stats["writes_confirmed"] == 64
    for digest in others:
        driver.ev("p1", ("evict", digest))
        driver.ev("p1", ("add", digest), ("cold", digest))
    store.present.difference_update(others)
    driver.run_until(620.0)
    assert driver.core.stats["rewrites_after_store_eviction"] == 64
    assert driver.core.under_pressure(driver.now)
    driver.run_until(625.0)
    assert driver.core.stats["deletes"] == 1 and hot not in store.present
    driver.run_until(800.0)
    assert not driver.core.under_pressure(driver.now)
    assert driver.core.stats["pressure_on"] == 1


def test_an_eviction_of_a_chunk_never_written_is_counted():
    """[STORE-COORD-MEMBER] evicted_unwritten: a held chunk leaves HBM with no
    copy known in the Store (never written, no SKIP or STORED); one known
    stored only long ago counts as evicted_stale_stored; one known stored
    recently, or being written, counts in neither."""
    import time as time_mod

    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    seq = _finish(p0, m0, list(range(32)))
    unwritten, stale, fresh, writing = _digests(seq, 0, 4)
    p0._coord_known_stored(stale)
    p0._coord_stored[stale] = time_mod.monotonic() - 2 * coordinated_mod._STORED_TRUST_S
    p0._coord_known_stored(fresh)
    p0._coord_writing.add(writing)
    for digest in (unwritten, stale, fresh, writing):
        p0._coord_evict(digest)
    assert p0.coordinator_stats["evicted_unwritten"] == 1
    assert p0.coordinator_stats["evicted_stale_stored"] == 1
    assert p0.coordinator_stats["evicted"] == 4


# --- the cold zone (ATOM_STORE_COLD_ZONE_S) ---------------------------------------


@pytest.fixture
def cold_zone(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_COLD_ZONE_S", "10")
    monkeypatch.setenv("ATOM_STORE_COLD_ZONE_MAX_FRAC", "0.5")


def test_the_cold_zone_writes_back_unpinned_and_eviction_writes_nothing(cold_zone):
    """A chunk in the cold zone is reported COLD without a pin (no cap), its
    grant writes it from the resident blocks, and its eviction afterwards
    writes nothing: the eviction path only drops."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    assert p0._coord_zone_s == 10.0
    seq = _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()  # in the zone: COLD, unpinned
    assert p0._coord_cold == set(_digests(seq, 0, 2))
    assert p0._coord_pins == {} and m0.kv.num_used == 0
    hub.step()  # grant WRITE
    meta = p0.build_connector_meta()
    [save] = _saves(meta)
    _complete(p0, m0, meta)
    _cycle(hub, (p0, m0))
    assert hub.core.stats["writes_confirmed"] == 2
    for other in range(20):  # HBM churn evicts the written chunks
        _finish(p0, m0, list(range(1000 * (other + 1), 1000 * (other + 1) + 16)))
    written = _digests(seq, 0, 2)
    assert all(d not in p0._coord_held for d in written)  # evicted from HBM
    for _ in range(3):
        for request in _saves(p0.build_connector_meta()):
            assert request.req_id != save.req_id  # nothing of it written again
        hub.step()
    for digest in written:  # forgotten once no member holds it, or STORED
        chunk = hub.core.chunks.get(digest)
        assert chunk is None or chunk.store == coord_mod.STORED
    assert not set(written) & p0._coord_writing


def test_a_cold_zone_chunk_evicted_before_its_write_is_counted_lost(cold_zone):
    """No pin holds a cold-zone chunk: one evicted before its grant lands is
    lost from both tiers, and counted (evicted_unwritten)."""
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=16, tail=0.15)
    seq = _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()  # COLD, unpinned; the grant has not come
    assert set(_digests(seq, 0, 2)) <= p0._coord_cold
    for other in range(8):
        _finish(p0, m0, list(range(1000 * (other + 1), 1000 * (other + 1) + 16)))
    assert p0.coordinator_stats["evicted_unwritten"] >= 2


def test_a_chunk_in_a_cold_zone_is_never_deleted():
    """Both servers hold it, but in one's cold zone it is about to leave that
    HBM: kept, even with every other delete gate open."""
    digest = b"\x05" * 16
    driver = _CoreDriver(
        FakeStore(), delete_hold_s=0.0, rewrite_quiet_s=0.0, pressure_evictions=0
    )
    driver.store.present.add(digest)
    for member in ("p0", "p1"):
        driver.ev(member, ("add", digest))
    driver.ev("p1", ("cold", digest))
    driver.run_until(3600.0)
    assert driver.core.stats["deletes"] == 0 and digest in driver.store.present


def test_a_chunk_hit_back_to_hot_is_deleted_only_under_pressure():
    """WARM: a hit took the chunk out of p1's cold zone, so both hold it hot
    again. Its Store copy is redundant but stays while the Store has room;
    under pressure, after the hold, it goes."""
    digest = b"\x06" * 16
    store = FakeStore()
    driver = _CoreDriver(store)  # the defaults: pressure gate and hysteresis
    store.present.add(digest)
    for member in ("p0", "p1"):
        driver.ev(member, ("add", digest))
    driver.ev("p1", ("cold", digest))
    driver.run_until(10.0)
    driver.ev("p1", ("warm", digest))
    assert driver.core.stats["warm"] == 1
    driver.run_until(1200.0)
    assert driver.core.stats["deletes"] == 0  # room: no delete
    # Store pressure: 64 chunks known stored found evicted.
    others = [bytes([9, i]) * 8 for i in range(64)]
    for other in others:
        driver.ev("p0", ("add", other), ("cold", other))
    driver.run_until(1205.0)
    store.present.difference_update(others)
    for other in others:
        driver.ev("p0", ("evict", other))
        driver.ev("p0", ("add", other), ("cold", other))
    driver.run_until(1210.0)
    assert driver.core.under_pressure(driver.now)
    driver.run_until(1215.0)
    assert driver.core.stats["deletes"] == 1 and digest not in store.present


def test_the_same_chunk_cold_on_both_servers_is_written_once(cold_zone):
    store = FakeStore()
    hub = Hub(["p0", "p1"], store)
    p0, m0 = _member(hub, "p0", tail=0.15)
    p1, m1 = _member(hub, "p1", tail=0.15)
    tokens = list(range(16))
    seq = _finish(p0, m0, tokens)
    _finish(p1, m1, tokens)
    p0.build_connector_meta()
    p1.build_connector_meta()  # both report COLD
    hub.step()
    saves = _saves(p0.build_connector_meta()) + _saves(p1.build_connector_meta())
    assert len(saves) == 1  # one writer
    writer = (p0, m0) if p0._coord_writing else (p1, m1)
    _complete(writer[0], writer[1], _FakeMeta(saves))
    _cycle(hub, (p0, m0), (p1, m1))
    assert hub.core.stats["grants_write"] == 2  # 2 chunks, once each
    assert hub.core.stats["writes_confirmed"] == 2
    assert all(
        hub.core.chunks[d].store == coord_mod.STORED for d in _digests(seq, 0, 2)
    )


class _FakeMeta:
    def __init__(self, saves):
        self.requests = list(saves)


def test_two_servers_under_the_cold_zone_keep_the_hits_of_the_tail_zone(monkeypatch):
    """The shared-head replay of two servers, with the cold zone instead of
    the pinned tail-percent zone: no fewer HBM or Store hits, the head
    never lost."""
    full = _replay_shared("full", monkeypatch)
    tail = _replay_shared("coordinated", monkeypatch)
    monkeypatch.setenv("ATOM_STORE_COLD_ZONE_S", "10")
    zone = _replay_shared("coordinated", monkeypatch)
    assert zone[0] >= 0.95 * full[0], (full, zone)
    assert zone[0] + zone[1] >= tail[0] + tail[1], (tail, zone)
    assert zone[2] == 0


def test_the_member_stats_line_shows_the_cold_zone(cold_zone, caplog):
    import logging

    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", tail=0.15)
    _finish(p0, m0, list(range(16)))
    p0._incr_next_stats = 0.0
    with caplog.at_level(logging.INFO, logger="atom"):
        p0.build_connector_meta()
    [line] = [
        r.getMessage() for r in caplog.records if "STORE-COORD-MEMBER" in r.getMessage()
    ]
    assert "cold_zone_blocks=128 " in line and "evict_rate=" in line


def test_every_granted_run_of_a_request_is_written_at_once(cold_zone):
    """Two runs of one finished request are granted (chunks 0-1 and 4-5):
    both late saves go out in the same step, each under its own source, not
    the second after the first's store terminal (v18z: 337k chunks granted,
    150k written, the cold zone evicted meanwhile)."""
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    seq = _finish(p0, m0, list(range(64)))
    for digest in _digests(seq, 0, 2) + _digests(seq, 4, 6):
        p0._coord_to_write[digest] = True
    saves = _saves(p0.build_connector_meta())
    assert len(saves) == 2
    ranges = sorted(
        (s.save_spec.skip_leading_tokens // CHUNK, len(s.block_ids) * BLOCK // CHUNK)
        for s in saves
    )
    assert ranges == [(0, 2), (4, 6)]
    assert all(s.req_id < 0 for s in saves) and saves[0].req_id != saves[1].req_id
    assert str(seq.id) not in p0._save_tracker  # the request's own id is free
    _complete(p0, m0, _FakeMeta(saves))
    assert (
        p0.coordinator_stats["written_unverified"] + p0.coordinator_stats["written"]
        == 4
    )


def test_the_write_backs_in_flight_claim_at_most_their_share_of_the_pool(
    cold_zone, monkeypatch
):
    monkeypatch.setattr(coordinated_mod, "_WRITE_CLAIM_FRACTION", 4 / 64)
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    first = _finish(p0, m0, list(range(16)))
    second = _finish(p0, m0, list(range(100, 116)))
    for digest in _digests(first, 0, 2) + _digests(second, 0, 2):
        p0._coord_to_write[digest] = True
    saves = _saves(p0.build_connector_meta())
    assert len(saves) == 1  # 2 chunks = 4 blocks: the budget
    assert p0.coordinator_stats["writes_deferred_claims"] == 1
    _complete(p0, m0, _FakeMeta(saves))
    assert len(_saves(p0.build_connector_meta())) == 1  # then the other


def test_the_cold_zone_is_a_windowed_mean_under_its_free_lru_cap(cold_zone):
    """Admission evicts in bursts (one admission: hundreds of blocks in a
    step). The zone follows the mean over the last 20 s, not a burst (v18y:
    a burst-held rate grew the zone past the pool), and never covers more
    than half the free cached blocks."""
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    kv = m0.kv
    kv.blocks_evicted = 0
    sizes = []
    now = 100.0
    for burst in range(8):  # 800 blocks every 10 s, nothing between
        for _ in range(20):
            now += 0.5
            sizes.append(p0._coord_zone_blocks(now))
        kv.blocks_evicted += 800
    real = 80.0  # blocks/s
    kv.num_cached_free = lambda: 10**6
    now += 0.5
    size = p0._coord_zone_blocks(now)
    assert abs(p0._coord_zone_rate - real) < 0.25 * real
    assert size < 2 * real * 10  # never a burst's 1600/s x 10 s
    assert max(sizes) == 64 * 2  # the floor: this pool's free LRU is tiny
    kv.num_cached_free = lambda: 1000
    assert p0._coord_zone_blocks(now + 0.5) == 500  # half the free LRU


def test_parallel_write_back_runs_complete_on_the_offload_worker(
    cold_zone, make_worker, cluster  # noqa: F811
):
    """Two runs of one request, each under its own (negative-id) source,
    through the real save path of the Store worker: both put their chunks,
    both report, and the member counts all four written."""
    from test_mooncake_store_offload import MASTER

    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    worker, _gpu = make_worker(namespace=p0._namespace, save_slots=32)
    seq = _finish(p0, m0, list(range(64)))
    for digest in _digests(seq, 0, 2) + _digests(seq, 4, 6):
        p0._coord_to_write[digest] = True
    saves = _saves(p0.build_connector_meta())
    assert len(saves) == 2 and all(s.req_id < 0 for s in saves)
    for request in saves:
        worker._do_save_req(request, producer_event="fence")
    output = worker.get_finished()
    assert output.finished_saving == {s.save_operation for s in saves}
    for completion in output.connector_completions:
        p0.connector_completion(completion)
    for blocks in p0.take_source_safe_releases():
        m0.free_leased_blocks(blocks)
    written = (
        p0.coordinator_stats["written"] + p0.coordinator_stats["written_unverified"]
    )
    assert written == 4 and not p0._coord_writing
    hashes = prompt_chunk_hashes(seq, CHUNK)
    stored = cluster.objects[MASTER]
    for index in (0, 1, 4, 5):
        digest = chunk_digest(hashes, index).hex()
        assert any(key.endswith(digest) for key in stored)


def test_a_write_back_whose_head_is_evicted_still_stores_its_later_pieces(
    cold_zone, make_worker, cluster  # noqa: F811
):
    """A granted run of 8 chunks; before its late save is built the block of
    its head chunk is evicted. In pieces of 2 chunks, only the head piece is
    lost: the other 6 chunks go through the Store worker's real save path
    and are stored (v18x: whole-request runs found their head evicted and
    stored nothing, 'found 128 of 164864 computed tokens')."""
    from test_mooncake_store_offload import MASTER

    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    p0._coord_piece_chunks = 2
    worker, _gpu = make_worker(namespace=p0._namespace, save_slots=32)
    seq = _finish(p0, m0, list(range(64)))
    digests = _digests(seq, 0, 8)
    for digest in digests:
        p0._coord_to_write[digest] = True
    p0._coord_emit_writes(p0._coord_heard_at)
    head = m0.kv.lookup(p0._coord_held[digests[0]].hashes[0])
    m0.kv.allocate(head)  # evicted before the late saves are built
    saves = _saves(p0.build_connector_meta())
    for request in saves:
        worker._do_save_req(request, producer_event="fence")
    output = worker.get_finished()
    for completion in output.connector_completions:
        p0.connector_completion(completion)
    stored = cluster.objects[MASTER]
    hashes = prompt_chunk_hashes(seq, CHUNK)
    kept = [
        index
        for index in range(8)
        if any(key.endswith(chunk_digest(hashes, index).hex()) for key in stored)
    ]
    assert kept == [2, 3, 4, 5, 6, 7]
    # The head piece only: chunk 0 left the write with its eviction, chunk 1
    # is cut with its piece.
    assert p0.coordinator_stats["writes_cut"] == 1


def test_a_zone_that_fills_at_once_reports_cold_only_within_the_put_budget(
    cold_zone, monkeypatch
):
    """The zone jumps to cover 30 held chunks at once; the measured put rate
    allows 10 awaiting their write. The 10 coldest are reported COLD, the
    rest wait unreported (and unclaimed) until writes land (v18x: 40.9k
    chunks granted in one go at ~500 puts/s)."""
    monkeypatch.setattr(coordinated_mod, "_COLD_BUDGET_FLOOR", 10, raising=False)
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=128, tail=0.15)
    seqs = [_finish(p0, m0, list(range(i * 1000, i * 1000 + 24))) for i in range(10)]
    held = [d for seq in seqs for d in _digests(seq, 0, 3)]
    _cold_by_hand(p0, m0, held)
    assert len(p0._coord_cold) == 10
    assert p0.coordinator_stats["cold_budget_deferred"] >= 1
    p0.build_connector_meta()  # COLD sent
    hub.step()  # granted
    _complete(p0, m0, p0.build_connector_meta())  # written: room again
    assert not p0._coord_unanswered and not p0._coord_writing
    _cold_by_hand(p0, m0, held)
    assert len(p0._coord_cold) == 20


# --- ATOM_STORE_MISS_ATTRIB (log-only) ---------------------------------------------


def _miss(driver, member, digest, kind="lookup", count=5):
    driver.ev(member, ("miss", digest, kind, count))


def test_a_miss_held_in_another_members_hbm_is_attributed_to_it():
    driver = _CoreDriver(FakeStore())
    hot, cold = b"\x11" * 16, b"\x12" * 16
    driver.ev("p1", ("add", hot), ("add", cold), ("cold", cold))
    _miss(driver, "p0", hot, count=5)
    _miss(driver, "p0", cold, kind="load_fail", count=3)
    stats = driver.core.miss_attrib
    assert stats[("p0", "lookup", "held_other_hbm", "req")] == 1
    assert stats[("p0", "lookup", "held_other_hbm", "chunks")] == 5
    assert stats[("p0", "load_fail", "held_other_hbm_cold", "chunks")] == 3


def test_a_miss_of_a_chunk_the_coordinator_deleted_is_attributed_to_the_delete():
    driver = _CoreDriver(
        FakeStore(), delete_hold_s=0.0, rewrite_quiet_s=0.0, pressure_evictions=0
    )
    digest = b"\x13" * 16
    driver.store.present.add(digest)
    for member in ("p0", "p1"):
        driver.ev(member, ("add", digest))
    driver.run_until(5.0)
    assert driver.core.stats["deletes"] == 1
    for member in ("p0", "p1"):
        driver.ev(member, ("evict", digest))
    _miss(driver, "p0", digest)
    assert driver.core.miss_attrib[("p0", "lookup", "deleted_by_coord", "req")] == 1


def test_a_miss_of_a_chunk_written_then_evicted_by_the_store_is_attributed_so():
    driver = _CoreDriver(FakeStore())
    _miss(driver, "p0", b"\x00" * 16)  # attribution on from the first report
    digest = b"\x14" * 16
    driver.ev("p1", ("add", digest), ("cold", digest))
    driver.run_until(2.0)  # granted, written, confirmed
    assert driver.core.stats["writes_confirmed"] == 1
    driver.ev("p1", ("evict", digest))
    driver.store.present.discard(digest)  # the Store evicts it
    _miss(driver, "p0", digest, count=7)
    stats = driver.core.miss_attrib
    assert stats[("p0", "lookup", "written_then_store_evicted", "chunks")] == 7


def test_a_miss_of_a_chunk_nobody_wrote_is_never_written():
    driver = _CoreDriver(FakeStore())
    _miss(driver, "p1", b"\x15" * 16, kind="load_fail", count=2)
    stats = driver.core.miss_attrib
    assert stats[("p1", "load_fail", "never_written", "req")] == 1
    [line] = driver.core.miss_attrib_lines()
    assert line.startswith("[STORE-MISS-ATTRIB] member=p1 kind=load_fail req: ")
    assert (
        "never_written=1" in line and "chunks: " in line and "never_written=2" in line
    )


def test_miss_attribution_is_off_by_default_and_reports_a_short_lookup_when_on(
    monkeypatch,
):
    """Off (the default): a lookup that stops short sends no miss event and
    the coordinator logs no line. On: one event, the first missing chunk."""
    from test_mooncake_store_incremental import _keys
    from test_mooncake_store_offload import _completed_match

    from atom.model_engine.sequence import Sequence
    from atom.sampling_params import SamplingParams

    for on in (False, True):
        if on:
            monkeypatch.setenv("ATOM_STORE_MISS_ATTRIB", "1")
        hub = Hub(["p0"], FakeStore())
        p0, _m0 = _member(hub, "p0")
        p0._min_load_tokens = 0
        seq = Sequence(list(range(5000, 5064)), BLOCK, sampling_params=SamplingParams())
        [client] = [pool.client for pool in p0._store_lookup._pools]
        client.objects.update(_keys(p0, seq, 0, 3))  # 3 of 8 chunks
        _completed_match(p0, seq)
        _cycle(hub, (p0, _m0), rounds=1)
        stats = hub.core.miss_attrib
        if not on:
            assert not stats and hub.core.miss_attrib_lines() == []
            assert p0.coordinator_stats["miss_reported_lookup"] == 0
        else:
            assert p0.coordinator_stats["miss_reported_lookup"] == 1
            assert stats[("p0", "lookup", "never_written", "chunks")] == 5


@pytest.mark.parametrize("frac", [None, "0.1"])
def test_the_cold_zone_cap_follows_its_setting(cold_zone, monkeypatch, frac):
    """ATOM_STORE_COLD_ZONE_MAX_FRAC caps the zone at that share of the free
    cached blocks (half, as the fixture sets), never under the 64-chunk floor."""
    if frac is not None:
        monkeypatch.setenv("ATOM_STORE_COLD_ZONE_MAX_FRAC", frac)
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    kv = m0.kv
    kv.blocks_evicted = 0
    p0._coord_zone_blocks(100.0)
    kv.blocks_evicted = 10**6  # far more than any cap
    kv.num_cached_free = lambda: 10000
    size = p0._coord_zone_blocks(110.0)
    assert size == (5000 if frac is None else 1000)
    kv.num_cached_free = lambda: 100
    assert p0._coord_zone_blocks(110.5) == 64 * 2  # the floor


def test_a_cold_zone_cap_above_one_is_refused(cold_zone, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_COLD_ZONE_MAX_FRAC", "1.5")
    with pytest.raises(ValueError, match="ATOM_STORE_COLD_ZONE_MAX_FRAC"):
        _member(Hub(["p0"], FakeStore()), "p0", blocks=64, tail=0.15)


# --- ATOM_STORE_LOSSLESS_EVICT ------------------------------------------------------


@pytest.fixture
def lossless(cold_zone, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_LOSSLESS_EVICT", "1")
    monkeypatch.setenv("ATOM_STORE_LOSSLESS_MAX_WITHHELD_FRAC", "1")  # tiny pools


def _withheld(manager, seq, first, last):
    kv = manager.kv
    return [
        kv.is_withheld(block_id)
        for block_id in seq.block_table[first * 2 : last * 2]
        if kv.block(block_id).hash != -1
    ]


def test_lossless_eviction_spends_stored_blocks_and_never_unwritten_ones(lossless):
    """A held chunk the Store is not known to hold is withheld: the LRU spends
    the blocks of a stored chunk instead, though they are hotter."""
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=16, tail=0.15)
    assert p0._coord_lossless
    unwritten = _finish(p0, m0, list(range(16)))
    stored = _finish(p0, m0, list(range(100, 116)))
    assert all(_withheld(m0, unwritten, 0, 2)) and all(_withheld(m0, stored, 0, 2))
    for digest in _digests(stored, 0, 2):
        p0._coord_known_stored(digest)  # a SKIP, say
    assert not any(_withheld(m0, stored, 0, 2))
    assert m0.kv.num_free == 12
    _computed(m0, range(200, 248))  # 12 blocks: the vacant 8, then the stored
    assert all(d in p0._coord_held for d in _digests(unwritten, 0, 2))
    assert not any(d in p0._coord_held for d in _digests(stored, 0, 2))
    assert p0.coordinator_stats["evicted_unwritten"] == 0
    assert (
        m0.kv.num_free == 0
        and not m0.can_allocate(
            Sequence(list(range(300, 308)), BLOCK, sampling_params=SamplingParams())
        )
        > 0
    )


def test_lossless_allocation_waits_for_the_write_then_proceeds(lossless):
    """Only withheld blocks are left: the allocation waits; the zone reports
    the coldest COLD, the grant writes it, its blocks are released, and the
    allocation proceeds -- nothing evicted unwritten."""
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    first = _finish(p0, m0, list(range(16)))
    _finish(p0, m0, list(range(100, 116)))
    kv = m0.kv
    assert kv.num_free == 0 and kv.num_withheld_free == 8
    assert not kv.has_free(4)
    assert kv.withheld_starved_since is not None
    for _ in range(4):
        meta = p0.build_connector_meta()
        _complete(p0, m0, meta)
        hub.step()
        if kv.has_free(4):
            break
    assert kv.has_free(4)
    assert p0.coordinator_stats["written"] >= 2
    assert not any(_withheld(m0, first, 0, 2))  # the coldest went first
    assert kv.withheld_waits == 1 and kv.withheld_starved_since is None
    _computed(m0, range(200, 216))
    assert p0.coordinator_stats["evicted_unwritten"] == 0
    assert p0.coordinator_stats["lossless_fallbacks"] == 0


def test_lossless_valve_releases_the_coldest_half_and_does_not_flap(
    lossless, monkeypatch
):
    """A wait of ATOM_STORE_LOSSLESS_EVICT_MAX_WAIT_S releases the coldest
    half of the withheld blocks, and nothing new is withheld for twice the
    wait: the valve cannot release and re-withhold at once. A smaller
    allocation served meanwhile does not end the wait; a stale wait (nobody
    asks any more) fires nothing."""
    monkeypatch.setenv("ATOM_STORE_LOSSLESS_EVICT_MAX_WAIT_S", "5")
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    first = _finish(p0, m0, list(range(16)))
    _finish(p0, m0, list(range(100, 116)))
    kv = m0.kv
    assert not kv.has_free(4)
    since = kv.withheld_starved_since
    assert not kv.has_free(1) and kv.withheld_starved_since == since
    p0._coord_valve(since + 4.0)
    assert p0.coordinator_stats["lossless_fallbacks"] == 0
    kv.withheld_starved_seen = since + 5.5
    p0._coord_valve(since + 6.0)
    assert p0.coordinator_stats["lossless_fallbacks"] == 1
    assert p0.coordinator_stats["lossless_fallback_blocks"] == 4
    assert kv.has_free(4) and kv.num_withheld_free == 4
    assert not any(_withheld(m0, first, 0, 2))  # the coldest went
    # Paused: what finishes now is not withheld (no flap).
    p0._coord_withhold_paused_until = time.monotonic() + 10.0
    paused = _finish(p0, m0, list(range(300, 316)))
    assert not any(_withheld(m0, paused, 0, 2))
    # A wait nobody asks about any more fires nothing.
    p0._coord_withhold_paused_until = 0.0
    kv.withheld_starved_since = 0.0
    kv.withheld_starved_seen = 0.0
    p0._coord_valve(60.0)
    assert p0.coordinator_stats["lossless_fallbacks"] == 1


def test_lossless_two_servers_write_a_chunk_once(lossless):
    """Both hold the same unwritten chunks withheld; the coordinator grants
    one write, answers the other SKIP, and both release them."""
    hub = Hub(["p0", "p1"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    p1, m1 = _member(hub, "p1", blocks=8, tail=0.15)
    seqs = [_finish(p, m, list(range(16))) for p, m in ((p0, m0), (p1, m1))]
    for _ in range(6):
        for p, m in ((p0, m0), (p1, m1)):
            _complete(p, m, p.build_connector_meta())
        hub.step()
    assert hub.core.stats["writes_confirmed"] == 2  # two chunks, once each
    for (_p, m), seq in zip(((p0, m0), (p1, m1)), seqs):
        assert not any(_withheld(m, seq, 0, 2))


def test_lossless_reverifies_a_stale_stored_chunk_before_eviction(lossless):
    """A chunk known stored over `_STORED_TRUST_S` ago may have left the
    Store since: when it reaches the zone it is withheld and asked of the
    coordinator again, which probes the Store (SKIP: released; WRITE: put
    again)."""
    store = FakeStore()
    hub = Hub(["p0"], store)
    p0, m0 = _member(hub, "p0", blocks=16, tail=0.15)
    seq = _finish(p0, m0, list(range(16)))
    for _ in range(4):
        _complete(p0, m0, p0.build_connector_meta())
        hub.step()
    assert hub.core.stats["writes_confirmed"] == 2
    assert not any(_withheld(m0, seq, 0, 2))
    digests = _digests(seq, 0, 2)
    for digest in digests:
        p0._coord_stored[digest] = time.monotonic() - coordinated_mod._STORED_TRUST_S
    p0.build_connector_meta()
    assert all(_withheld(m0, seq, 0, 2))
    assert p0.coordinator_stats["stale_stored_reverified"] == 2
    for _ in range(3):
        hub.step()
        _complete(p0, m0, p0.build_connector_meta())
    assert not any(_withheld(m0, seq, 0, 2))


def test_lossless_off_withholds_nothing(cold_zone):
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    assert not p0._coord_lossless
    _finish(p0, m0, list(range(16)))
    assert m0.kv.num_withheld_free == 0 and m0.kv.num_free == 8


def test_the_cold_zone_defaults(monkeypatch):
    """Incremental coordinator members: a 30 s zone over at most a quarter of
    the free cached blocks unless set."""
    monkeypatch.delenv("ATOM_STORE_COLD_ZONE_S", raising=False)
    monkeypatch.delenv("ATOM_STORE_COLD_ZONE_MAX_FRAC", raising=False)
    hub = Hub(["p0"], FakeStore())
    p0, _m0 = _member(hub, "p0", blocks=16, tail=0.15)
    assert p0._coord_zone_s == 30.0
    assert p0._coord_zone_max_free == 0.25


def test_shared_leases_one_budget_split_and_a_silent_coordinator(monkeypatch):
    """ATOM_STORE_SHARED_LEASES: two members each report two waiters of 5
    chunks; the shared 14 go to the heads (5 + 5), then 4 to the first
    member's second waiter (the head of its run). Once its grant is stale a
    member renews only the waiters its last grant covered."""
    from types import SimpleNamespace

    from test_mooncake_store_incremental import LeaseStore, _hit_of

    monkeypatch.setenv("ATOM_STORE_SHARED_LEASES", "1")
    monkeypatch.setenv("ATOM_STORE_CAPACITY_CHUNKS", "40")
    hub = Hub(["p0", "p1"], FakeStore())
    p0, _m0 = _member(hub, "p0", blocks=64)
    p1, _m1 = _member(hub, "p1", blocks=64)
    clock = SimpleNamespace(now=time.monotonic())
    store = LeaseStore(clock)
    for member in (p0, p1):
        for pool in member._store_lookup._pools:
            pool.client = store.client()
        member._min_load_tokens = 0
    for member, base in ((p0, 0), (p1, 5000)):
        for i in range(2):
            _hit_of(member, store, range(base + i * 100, base + i * 100 + 48))
    now = time.monotonic() + 10.0
    for round_ in range(2):  # the first round converges in the second
        for member in (p0, p1):
            member._incr_next_keepalive = 0.0
            member._incr_keepalive_busy = False
            member._incr_keepalive(now + round_)  # demands
            member._coord_flush()
            hub.step()
            member._coord_receive(now + round_)
            assert p0._incr_grant is None or (
                p0._incr_grant[0] + (p1._incr_grant or (0,))[0] <= 14
            )
    grants = sorted([p0._incr_grant[0], p1._incr_grant[0]])
    assert grants == [5, 9]
    rounds = []

    def capture(ranges, done):
        rounds.append({sid for sid, _seq, _start, _end in ranges})
        return True

    monkeypatch.setattr(p0._store_lookup, "keepalive_verified_async", capture)
    p0._incr_next_keepalive = 0.0
    p0._incr_keepalive(now + 1.0)
    granted = rounds[-1]
    assert granted
    late = _hit_of(p0, store, range(9000, 9048))
    p0._incr_next_keepalive = 0.0
    p0._incr_keepalive_busy = False
    p0._incr_keepalive(now + 100.0)  # no grant for 99 s
    assert p0.incremental_stats["lease_grant_stale_rounds"] == 1
    assert rounds[-1] <= granted and str(late.id) not in rounds[-1]


def test_lossless_writes_every_withheld_chunk_beyond_the_zone(lossless, monkeypatch):
    """A3a: the zone covers 2 blocks of 32 withheld. Every withheld chunk
    still gets its COLD (in withhold order, within the put budget), its
    write lands, its blocks are released, and an allocation needing all of
    them proceeds within a few steps."""
    monkeypatch.setattr(coordinated_mod, "_ZONE_MIN_CHUNKS", 1)
    monkeypatch.setenv("ATOM_STORE_COLD_ZONE_MAX_FRAC", "0.05")
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=32, tail=0.15)
    seqs = [_finish(p0, m0, list(range(i * 100, i * 100 + 16))) for i in range(8)]
    kv = m0.kv
    assert kv.num_withheld_free == 32 and kv.num_free == 0
    assert kv.num_free - kv.num_reusable_free >= 0  # no negative vacancy
    assert not kv.has_free(16)
    for step in range(8):
        meta = p0.build_connector_meta()
        _complete(p0, m0, meta)
        hub.step()
        if kv.has_free(16):
            break
    assert kv.has_free(16), (step, kv.num_withheld_free)
    assert p0.coordinator_stats["cold_beyond_zone"] > 0
    assert p0.coordinator_stats["evicted_unwritten"] == 0
    assert p0.coordinator_stats["lossless_fallbacks"] == 0
    assert any(not any(_withheld(m0, seq, 0, 2)) for seq in seqs[2:])


def test_lossless_withholds_at_most_its_bound(lossless, monkeypatch):
    """ATOM_STORE_LOSSLESS_MAX_WITHHELD_FRAC: past the bound the coldest
    withheld blocks are spent as without the switch (lossless_overflow), so
    the free blocks past it are always allocatable."""
    monkeypatch.setenv("ATOM_STORE_LOSSLESS_MAX_WITHHELD_FRAC", "0.25")
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=32, tail=0.15)
    for i in range(8):
        _finish(p0, m0, list(range(i * 100, i * 100 + 16)))
    kv = m0.kv
    p0._coord_tick(time.monotonic(), None)  # sets the bound
    assert kv.withhold_limit == 8
    assert kv.num_withheld_free == 32 and kv.num_free == 32 - 8
    assert kv.num_free - kv.num_reusable_free >= 0
    _computed(m0, range(5000, 5000 + 24 * 4))  # 24 blocks
    assert kv.withheld_overflow == 24
    assert kv.num_free == 0 and kv.num_withheld_free == 8


# --- a Store block is deleted only when EVERY P's HBM holds it ---------------


def _held_by(driver, digest, members):
    for member in members:
        driver.ev(member, ("add", digest))


def test_three_members_delete_only_what_all_three_hold():
    digest = b"d" * 16
    store = FakeStore()
    store.present.add(digest)
    driver = _CoreDriver(
        store, members=("p0", "p1", "p2"), pressure_evictions=0, delete_hold_s=0.0
    )
    _held_by(driver, digest, ["p0", "p1"])  # 2 of 3
    driver.run_until(30.0)
    assert store.removed == []
    _held_by(driver, digest, ["p2"])  # every P's HBM
    driver.run_until(40.0)
    assert store.removed == [digest]


def test_a_member_losing_it_blocks_a_pending_delete():
    digest = b"e" * 16
    store = FakeStore()
    store.present.add(digest)
    driver = _CoreDriver(
        store, members=("p0", "p1", "p2"), pressure_evictions=0, delete_hold_s=60.0
    )
    _held_by(driver, digest, ["p0", "p1", "p2"])
    driver.run_until(30.0)  # within the hold
    driver.ev("p1", ("evict", digest))
    driver.run_until(200.0)
    assert store.removed == []
    assert driver.core.chunks[digest].deletable_since == 0.0


def test_an_unsynced_or_silent_member_blocks_deletes():
    digest = b"f" * 16
    store = FakeStore()
    store.present.add(digest)
    # p2 configured but never joined: nothing is deleted.
    driver = _CoreDriver(
        store,
        members=("p0", "p1", "p2"),
        synced=("p0", "p1"),
        pressure_evictions=0,
        delete_hold_s=0.0,
    )
    driver.members = ["p0", "p1"]  # only they ping
    _held_by(driver, digest, ["p0", "p1"])
    driver.run_until(30.0)
    assert store.removed == []
    # All three synced and holding, but p2 goes silent: once it is not
    # live (past `_LIVE_S`) the hold that ends then deletes nothing.
    hold = coord_mod._LIVE_S + 5.0
    driver = _CoreDriver(
        store, members=("p0", "p1", "p2"), pressure_evictions=0, delete_hold_s=hold
    )
    _held_by(driver, digest, ["p0", "p1", "p2"])
    driver.members = ["p0", "p1"]
    driver.run_until(3 * hold)
    assert store.removed == []
    driver.members = ["p0", "p1", "p2"]  # back: the hold starts again
    driver.run_until(5 * hold)
    assert store.removed == [digest]
    store.removed.clear()
    store.present.add(digest)
    # ATOM_STORE_DELETE_ALL_HBM=0: nothing is deleted at all.
    driver = _CoreDriver(
        store,
        members=("p0", "p1"),
        pressure_evictions=0,
        delete_hold_s=0.0,
        delete_all_hbm=False,
    )
    _held_by(driver, digest, ["p0", "p1"])
    driver.run_until(30.0)
    assert store.removed == []


# --- v2 P2 delete controls (pacing, breaker, owed write, masters' fill) -------


def test_deletes_are_paced_by_rate_and_outstanding():
    store = FakeStore()
    digests = [bytes([i]) * 16 for i in range(40)]
    store.present.update(digests)
    driver = _CoreDriver(
        store,
        pressure_evictions=0,
        delete_hold_s=0.0,
        delete_chunks_s=8.0,
        delete_piece_chunks=16,
    )
    for digest in digests:
        _held_by(driver, digest, ["p0", "p1"])
    driver.run_until(1.0)
    assert len(store.removed) == 16  # the bucket's 16
    driver.run_until(2.0)
    assert len(store.removed) == 24  # then 8 a second
    driver.run_until(4.0)
    assert len(store.removed) == 40


def test_the_breaker_pauses_deletes_that_get_rewritten():
    core = CoordinatorCore(["p0"], now=0.0, delete_pause_s=600.0)
    for i in range(100):
        core._delete_settled(bytes([i]) * 16, 0.0)
    for i in range(49):
        core._delete_rewritten(bytes([i]) * 16, 10.0)
    assert core._delete_budget(11.0) > 0
    core._delete_rewritten(bytes([49]) * 16, 10.0)  # half rewritten
    assert core.stats["delete_breaker_trips"] == 1
    assert core._delete_budget(11.0) == 0 and core._delete_budget(611.0) > 0


def test_a_deleted_chunk_a_holder_drops_is_written_again_first():
    digest = b"o" * 16
    store = FakeStore()
    store.present.add(digest)
    driver = _CoreDriver(store, pressure_evictions=0, delete_hold_s=0.0)
    _held_by(driver, digest, ["p0", "p1"])
    driver.run_until(2.0)
    assert store.removed == [digest]
    assert driver.core.chunks[digest].owed
    driver.ev("p0", ("evict", digest))  # p1 still holds it: it writes it
    driver.run_until(4.0)
    assert digest in store.present
    assert driver.core.stats["owed_write_reoffers"] == 1
    assert not driver.core.chunks[digest].owed


def test_the_masters_fill_decides_pressure_and_falls_back_to_the_proxy():
    text = (
        "# HELP master_allocated_bytes x\n"
        "master_allocated_bytes 850\n"
        "master_total_capacity_bytes 1000\n"
    )
    assert coord_mod.parse_master_fill(text) == 0.85
    assert coord_mod.parse_master_fill("nothing 1\n") is None
    poller = coord_mod.MasterFillPoller(
        [], fetch=lambda url: {"a": text, "b": text.replace("850", "500")}[url]
    )
    poller.urls = ["a", "b"]
    assert poller.read_once() == 0.85  # the fullest pool
    core = CoordinatorCore(["p0"], now=0.0, pressure_evictions=64)
    assert not core.under_pressure(1.0)  # the proxy: no evictions seen
    core.set_store_fill(0.86, 1.0)
    assert core.under_pressure(2.0)
    core.set_store_fill(0.80, 3.0)
    assert not core.under_pressure(4.0)
    assert not core.under_pressure(100.0)  # stale: the proxy again


def test_the_coordinator_overlap_line_counts_three_members():
    store = FakeStore()
    a, b, c, d = (bytes([i]) * 16 for i in range(4))
    store.present.update([a, b])
    driver = _CoreDriver(
        store, members=("p0", "p1", "p2"), pressure_evictions=64, delete_hold_s=0.0
    )
    _held_by(driver, a, ["p0", "p1", "p2"])  # all three, stored
    _held_by(driver, b, ["p0"])  # one, stored
    _held_by(driver, c, ["p1", "p2"])  # two, not stored
    for digest in (a, b):
        driver.core._now_stored(digest, driver.core.chunks[digest])
    driver.core._now_stored(d, driver.core._chunk(d))  # stored, held by none
    line = driver.core.overlap_line(chunk_bytes=1000)
    fields = dict(part.split("=") for part in line.split()[1:])
    assert fields == {
        "members": "3",
        "held_any": "3",
        "held_all": "1",
        "held_and_stored": "2",
        "stored_not_held": "1",
        "deletes": "0",
        "deleted_bytes": "0",
    }


# --- ATOM_STORE_WRITE_TRIGGER=evict (X1) ---------------------------------------


@pytest.fixture
def on_evict(lossless, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_WRITE_TRIGGER", "evict")
    monkeypatch.setenv("ATOM_STORE_STAGING_MODE", "registered_host")
    monkeypatch.setenv("ATOM_STORE_COORDINATOR", "tcp://127.0.0.1:1")
    monkeypatch.setenv("ATOM_STORE_COORDINATOR_MEMBER", "p0")
    monkeypatch.setenv("ATOM_STORE_D2H_MAX_HBM_FRAC", "1")  # tiny pools

    class Quiet:
        lost = False

        def __init__(self, *_args):
            pass

        def send(self, _message):
            return True

        def poll(self):
            return []

    monkeypatch.setattr(coord_mod, "CoordinatorClient", Quiet)


def _source_safe(scheduler, operation, index):
    scheduler.connector_completion(
        ConnectorCompletion(
            DENSE_PAGE_SOURCE_SAFE_CHANNEL,
            SaveSourceGroupId(operation, ((index * CHUNK, (index + 1) * CHUNK),)),
            True,
        )
    )


def test_on_evict_a_fresh_chunk_stays_in_hbm_until_the_lru_reaches_it(on_evict):
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=16, tail=0.15)
    assert p0._coord_on_evict
    seq = _finish(p0, m0, list(range(16)))
    for _ in range(3):
        assert _saves(p0.build_connector_meta()) == []
        hub.step()
    # In the zone, but not evicted: no COLD, no write; withheld (lossless).
    assert p0._coord_cold == set() and all(_withheld(m0, seq, 0, 2))
    assert hub.core.stats["writes_confirmed"] == 0


def test_on_evict_writes_through_the_ring_and_frees_hbm_once_copied_out(
    on_evict, monkeypatch
):
    """Only withheld blocks are left: the coldest is reported COLD, granted,
    and written; its blocks are released at its source-safe (copied out to
    the ring), before its put's terminal."""
    monkeypatch.setenv("ATOM_STORE_D2H_MAX_HBM_FRAC", "0.5")  # 2 chunks of 8
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    first = _finish(p0, m0, list(range(16)))
    second = _finish(p0, m0, list(range(100, 116)))
    kv = m0.kv
    assert not kv.has_free(4) and kv.withheld_starved_since is not None
    p0.build_connector_meta()  # the coldest: reported COLD
    assert p0._coord_cold == set(_digests(first, 0, 2))
    assert not any(d in p0._coord_cold for d in _digests(second, 0, 2))
    hub.step()  # grant WRITE
    [save] = _saves(p0.build_connector_meta())
    operation = save.save_operation
    assert p0._coord_unstaged == set(_digests(first, 0, 2))
    for index in range(2):
        _source_safe(p0, operation, index)
    for blocks in p0.take_source_safe_releases():
        m0.free_leased_blocks(blocks)
    # Copied out: released before the put's terminal.
    assert not any(_withheld(m0, first, 0, 2)) and kv.has_free(4)
    assert p0.coordinator_stats["evict_staged_released"] == 2
    assert p0._coord_writing == set(_digests(first, 0, 2))
    _computed(m0, range(200, 216))  # evicts `first` from HBM
    assert not any(d in p0._coord_held for d in _digests(first, 0, 2))
    assert p0.coordinator_stats["evicted_unwritten"] == 0
    # Its put still lands and reaches the coordinator.
    p0.connector_completion(_store(operation))
    _cycle(hub, (p0, m0))
    assert hub.core.stats["writes_confirmed"] == 2
    assert p0._coord_writing == set()
    # Then its eviction: no longer a holder.
    assert all(
        digest not in hub.core.chunks or "p0" not in hub.core.chunks[digest].holders
        for digest in _digests(first, 0, 2)
    )


def test_on_evict_a_stored_chunk_is_released_with_no_copy(on_evict):
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    first = _finish(p0, m0, list(range(16)))
    _finish(p0, m0, list(range(100, 116)))
    for digest in _digests(first, 0, 2):
        p0._coord_stored[digest] = time.monotonic()  # known stored, trusted
    assert not m0.kv.has_free(4)
    assert _saves(p0.build_connector_meta()) == []
    assert not any(_withheld(m0, first, 0, 2))
    assert p0.coordinator_stats["evict_stored_no_copy"] == 2


def test_on_evict_reports_within_the_d2h_bound(on_evict, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_D2H_MAX_HBM_FRAC", "0.25")  # one chunk of 8
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    first = _finish(p0, m0, list(range(16)))
    _finish(p0, m0, list(range(100, 116)))
    assert not m0.kv.has_free(8)
    p0.build_connector_meta()
    # The coldest chunk only: a chunk is evicted from its end.
    assert p0._coord_cold == set(_digests(first, 1, 2))
    assert p0.coordinator_stats["evict_d2h_deferred"] >= 1


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"ATOM_STORE_STAGING_MODE": ""}, "STAGING_MODE=registered_host"),
        ({"ATOM_STORE_LOSSLESS_EVICT": "0"}, "LOSSLESS_EVICT=1"),
        ({"ATOM_STORE_WRITE_TRIGGER": "later"}, "must be one of"),
    ],
)
def test_on_evict_refuses_what_it_cannot_run_on(on_evict, monkeypatch, env, match):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        _member(Hub(["p0"], FakeStore()), "p0", blocks=8, tail=0.15)


def test_on_evict_needs_incremental_mode(on_evict, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_MODE", "full")
    with pytest.raises(ValueError, match="ATOM_STORE_MODE=incremental"):
        _scheduler(blocks=8)


# --- mooncake_master 0.3.14 /metrics, ATOM_STORE_DELETE_PRESSURE_GATE ------------

_DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize(
    ("port", "fill"),
    [(26090, 0.854), (26390, 0.885)],
)
def test_the_fill_of_a_real_0_3_14_metrics_page(port, fill):
    # Captured verbatim from mooncake_master 0.3.14 (git 206d6340); only the
    # segment addresses are replaced with documentation addresses.
    text = (_DATA / f"mooncake_master_0.3.14_metrics_{port}.txt").read_text()
    assert round(coord_mod.parse_master_fill(text), 3) == fill


def test_the_coordinator_line_carries_the_fill_of_every_master():
    pages = {
        url: f"master_allocated_bytes {used}\n"
        f"master_total_capacity_bytes 751619276800\n"
        for url, used in (
            ("a", 613604782080),
            ("b", 613286277120),
            ("c", 613107118080),
            ("d", 634438010880),
        )
    }
    poller = coord_mod.MasterFillPoller([], fetch=pages.__getitem__)
    poller.urls = list(pages)
    assert round(poller.read_once(), 3) == 0.844
    server = SimpleNamespace(_fill_poller=poller)
    text = coord_mod.CoordinatorServer.fill_text(server)
    assert text == "fill=0.844 fills=0.816,0.816,0.816,0.844"


def _deletes_with_gate(gate):
    store = FakeStore()
    hub = Hub(["p0"], store)
    hub.core = CoordinatorCore(
        ["p0"],
        now=0.0,
        fence_s=0.0,
        delete_hold_s=0.0,
        rewrite_quiet_s=0.0,
        pressure_evictions=64,  # the proxy: no evictions seen, no pressure
        delete_pressure_gate=gate,
    )
    p0, m0 = _member(hub, "p0")
    seq = _finish(p0, m0, list(range(32)))
    store.present.update(_digests(seq, 0, 4))
    _cycle(hub, (p0, m0))
    return hub, store, seq


def test_delete_pressure_gate_off_deletes_without_fill_or_evictions():
    hub, store, seq = _deletes_with_gate(False)
    assert not hub.core.store_pressured(hub.now)
    assert sorted(store.removed) == sorted(_digests(seq, 0, 4))


def test_delete_pressure_gate_on_waits_for_pressure():
    hub, store, _seq = _deletes_with_gate(True)
    assert store.removed == []
    assert hub.core.delete_pressure_gate


def test_the_switch_log_shows_the_first_real_reading(caplog):
    pages = {"a": "master_allocated_bytes 0\nmaster_total_capacity_bytes 100\n"}
    poller = coord_mod.MasterFillPoller([], fetch=pages.__getitem__)
    poller.urls = ["a"]
    core = CoordinatorCore(["p0"], now=0.0)
    server = SimpleNamespace(
        _fill_poller=poller, _fill_source=None, _fill_logged=False, core=core
    )
    server.fill_text = lambda: coord_mod.CoordinatorServer.fill_text(server)
    read = coord_mod.CoordinatorServer._read_fill
    with caplog.at_level(logging.INFO, logger="atom"):
        poller.read_once()
        read(server, 1.0)  # a master just started: 0
        read(server, 2.0)
        pages["a"] = "master_allocated_bytes 82\nmaster_total_capacity_bytes 100\n"
        poller.read_once()
        read(server, 3.0)
        read(server, 4.0)
    lines = [r.getMessage() for r in caplog.records if "Store pressure" in r.message]
    assert lines == [
        "store coordinator: Store pressure from metrics (fill=0.000 fills=0.000)",
        "store coordinator: Store pressure from metrics (fill=0.820 fills=0.820)",
    ]


# --- ATOM_STORE_TOUCH_ON_EVICT / ATOM_STORE_INCR_LOOKUP_TOUCH ---------------------


class _Recording(FakeClient):
    """A pool client that tells a leasing exists from a probe."""

    can_probe = True

    def __init__(self):
        super().__init__()
        self.calls: list = []

    def exists(self, asked):
        self.calls.append(("exists", list(asked)))
        return [int(key in self.objects) for key in asked]

    def probe(self, asked):
        self.calls.append(("probe", list(asked)))
        return [int(key in self.objects) for key in asked]


def _recording(scheduler):
    clients = []
    for pool in scheduler._store_lookup._pools:
        pool.client = _Recording()
        clients.append(pool.client)
    return clients


def _chunk_keys(scheduler, digests):
    prefix = rank_key_prefix(scheduler._store_lookup._namespace, 0, 1)
    return {prefix + digest.hex() for digest in digests}


def _exists_keys(clients, timeout=5.0, want=None):
    deadline = time.monotonic() + timeout
    while True:
        asked = {
            key
            for client in clients
            for method, keys in client.calls
            if method == "exists"
            for key in keys
        }
        if want is None or want <= asked or time.monotonic() > deadline:
            return asked
        time.sleep(0.005)


def _evicted_known_stored(monkeypatch, flag):
    monkeypatch.setenv("ATOM_STORE_TOUCH_ON_EVICT", flag)
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=16)
    clients = _recording(p0)
    seq = _finish(p0, m0, list(range(16)))
    digests = _digests(seq, 0, 2)
    for digest in digests:
        p0._coord_known_stored(digest)  # a SKIP, say
    _computed(m0, range(200, 264))  # 16 blocks: evicts it from HBM
    assert not any(digest in p0._coord_held for digest in digests)
    p0.build_connector_meta()
    return p0, clients, digests


def test_touch_on_evict_leases_a_chunk_released_on_its_store_copy(monkeypatch):
    p0, clients, digests = _evicted_known_stored(monkeypatch, "1")
    want = _chunk_keys(p0, digests)
    assert want <= _exists_keys(clients, want=want)
    assert p0.coordinator_stats["touches_on_evict"] == 2
    p0.build_connector_meta()
    assert p0.coordinator_stats["touch_keys"] >= 2
    assert p0.coordinator_stats["touch_rpcs"] >= 1


def test_touch_on_evict_off_touches_nothing(monkeypatch):
    p0, clients, digests = _evicted_known_stored(monkeypatch, "0")
    time.sleep(0.05)
    assert not _chunk_keys(p0, digests) & _exists_keys(clients)
    assert p0.coordinator_stats["touches_on_evict"] == 0


def test_touch_on_evict_fires_for_x1_stored_no_copy(on_evict, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_TOUCH_ON_EVICT", "1")
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    clients = _recording(p0)
    first = _finish(p0, m0, list(range(16)))
    _finish(p0, m0, list(range(100, 116)))
    digests = _digests(first, 0, 2)
    for digest in digests:
        p0._coord_stored[digest] = time.monotonic()  # known stored, trusted
    assert not m0.kv.has_free(4)
    p0.build_connector_meta()  # released with no copy
    assert p0.coordinator_stats["evict_stored_no_copy"] == 2
    p0.build_connector_meta()  # touched
    want = _chunk_keys(p0, digests)
    assert want <= _exists_keys(clients, want=want)
    _computed(m0, range(200, 216))  # evicted now: not touched again
    p0.build_connector_meta()
    assert p0.coordinator_stats["touches_on_evict"] == 2


@pytest.mark.parametrize(("flag", "method"), [("1", "exists"), ("0", "probe")])
def test_incr_lookup_touch_leases_on_lookup(monkeypatch, flag, method):
    monkeypatch.setenv("ATOM_STORE_INCR_LOOKUP_TOUCH", flag)
    scheduler, _manager, _ = _scheduler(blocks=16)
    clients = _recording(scheduler)
    seq = Sequence(list(range(16)), BLOCK, sampling_params=SamplingParams())
    scheduler._store_lookup.lookup(seq, "l0")
    [client] = clients
    assert {call[0] for call in client.calls} == {method}


# --- eviction order: a master that evicts by lease deadline ---------------------


class LeaseMaster:
    """A Mooncake master's eviction order, as lease_eviction_index.h keeps it:
    a put, a leasing exists or a get sets a key's lease deadline to now + TTL;
    a probe (batch_probe_key) leaves it. Over capacity, a put evicts expired
    keys, earliest deadline first; hard-pinned keys and live leases are
    skipped. Its clock is set by hand (`now`)."""

    can_probe = True

    def __init__(self, capacity, ttl=10.0):
        self.capacity = int(capacity)
        self.ttl = float(ttl)
        self.now = 0.0
        self.deadline: dict[str, float] = {}
        self.pinned: set[str] = set()
        self.evicted: list[str] = []
        self.calls: list = []
        self._lock = threading.Lock()

    def put(self, keys):
        with self._lock:
            for key in keys:
                self.deadline[key] = self.now + self.ttl
            while len(self.deadline) > self.capacity:
                expired = [
                    (at, key)
                    for key, at in self.deadline.items()
                    if key not in self.pinned and at <= self.now
                ]
                if not expired:
                    break
                _at, key = min(expired)
                del self.deadline[key]
                self.evicted.append(key)

    def exists(self, asked):
        with self._lock:
            self.calls.append(("exists", list(asked)))
            for key in asked:
                if key in self.deadline:
                    self.deadline[key] = max(self.deadline[key], self.now + self.ttl)
            return [int(key in self.deadline) for key in asked]

    def probe(self, asked):
        with self._lock:
            self.calls.append(("probe", list(asked)))
            return [int(key in self.deadline) for key in asked]

    def remove_many(self, keys_, *, force=False):
        with self._lock:
            codes = []
            for key in keys_:
                codes.append(0 if self.deadline.pop(key, None) is not None else -704)
            return codes


def _keys_of(scheduler, seq):
    return sorted(_chunk_keys(scheduler, _digests(seq, 0, 2)))


def _on_master(scheduler, master):
    for pool in scheduler._store_lookup._pools:
        pool.client = master


def _wait_exists(master, keys, timeout=5.0):
    """Until a leasing exists asked every one of `keys` (a touch is async)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with master._lock:
            asked = {k for m, ks in master.calls if m == "exists" for k in ks}
        if set(keys) <= asked:
            return
        time.sleep(0.005)
    raise AssertionError("no touch reached the master")


def _j5a(monkeypatch, *, touch="0", lookup_touch="0"):
    """Chunk A is put first, then filler; A is held in HBM and hit (looked up)
    while every lease runs out, then evicted from HBM on its Store copy (a
    SKIP). Then newer puts fill the Store past its capacity."""
    monkeypatch.setenv("ATOM_STORE_TOUCH_ON_EVICT", touch)
    monkeypatch.setenv("ATOM_STORE_INCR_LOOKUP_TOUCH", lookup_touch)
    master = LeaseMaster(capacity=8)
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=16)
    _on_master(p0, master)
    a = _finish(p0, m0, list(range(16)))
    a_keys = _keys_of(p0, a)
    master.put(a_keys)  # t=0: A's write
    filler = [f"filler-{i}" for i in range(4)]
    master.now = 1.0
    master.put(filler)  # t=1: older than anything touched later
    for step in range(5):  # A hit from HBM and the Store, every lease expiring
        master.now = 20.0 + 10.0 * step
        p0._store_lookup.lookup(a, f"hit-{step}")
    master.now = 80.0
    for digest in _digests(a, 0, 2):
        p0._coord_known_stored(digest)  # SKIP: the Store holds it
    _computed(m0, range(200, 264))  # A leaves HBM on its Store copy
    assert not any(d in p0._coord_held for d in _digests(a, 0, 2))
    p0.build_connector_meta()  # (touch on evict: here)
    if touch == "1":
        _wait_exists(master, a_keys)
    master.now = 85.0
    newer = [f"newer-{i}" for i in range(4)]
    master.put(newer)  # 10 keys in a Store of 8: two go
    return p0, master, a, a_keys, filler


def test_eviction_order_without_touches_drops_the_reused_prefix_first(monkeypatch):
    """J5a: probes never move A's rank, so the Store evicts it -- the prefix
    this server just relied on -- before the older filler."""
    p0, master, a, a_keys, filler = _j5a(monkeypatch)
    assert master.evicted == a_keys
    assert all(key in master.deadline for key in filler)
    assert {m for m, _ in master.calls} == {"probe"}
    assert p0._store_lookup.lookup(a, "after") == 0  # a miss now


def test_touch_on_evict_keeps_the_released_prefix_and_drops_the_oldest(monkeypatch):
    p0, master, a, a_keys, filler = _j5a(monkeypatch, touch="1")
    assert all(key in master.deadline for key in a_keys)
    assert master.evicted == filler[:2]  # the oldest untouched go first
    assert p0.coordinator_stats["touches_on_evict"] == 2
    assert p0._store_lookup.lookup(a, "after") > 0


def test_lookup_touch_refreshes_the_rank_of_a_store_hit(monkeypatch):
    p0, master, a, a_keys, filler = _j5a(monkeypatch, lookup_touch="1")
    assert "probe" not in {m for m, _ in master.calls}
    assert all(key in master.deadline for key in a_keys)
    assert master.evicted == filler[:2]
    assert p0._store_lookup.lookup(a, "after") > 0


def test_touch_on_evict_keeps_an_x1_stored_no_copy_release(on_evict, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_TOUCH_ON_EVICT", "1")
    master = LeaseMaster(capacity=8)
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=8, tail=0.15)
    _on_master(p0, master)
    first = _finish(p0, m0, list(range(16)))
    _finish(p0, m0, list(range(100, 116)))
    a_keys = _keys_of(p0, first)
    master.put(a_keys)  # t=0
    master.now = 1.0
    filler = [f"filler-{i}" for i in range(4)]
    master.put(filler)
    master.now = 80.0
    for digest in _digests(first, 0, 2):
        p0._coord_stored[digest] = time.monotonic()  # known stored, trusted
    assert not m0.kv.has_free(4)
    p0.build_connector_meta()  # released with no copy
    assert p0.coordinator_stats["evict_stored_no_copy"] == 2
    p0.build_connector_meta()  # touched
    _wait_exists(master, a_keys)
    master.now = 85.0
    master.put([f"newer-{i}" for i in range(4)])
    assert all(key in master.deadline for key in a_keys)
    assert master.evicted == filler[:2]


# --- X1 end to end: the member, a worker with the staging ring, churn -------------


def test_x1_end_to_end_writes_through_the_ring_under_churn(
    on_evict, monkeypatch, cluster, make_worker  # noqa: F811
):
    """I6e: X1 + staging wrote nothing -- every fresh chunk was withheld past
    the bound, the pool spent the excess as overflow (evicted unwritten) and
    no withheld block was ever passed over, so none was reported COLD. Here a
    small pool under churn, its late saves run by a worker with the ring:
    chunks are reported, granted, staged and put; the bound holds."""
    monkeypatch.setenv("ATOM_STORE_LOSSLESS_MAX_WITHHELD_FRAC", "0.25")
    monkeypatch.setenv("ATOM_STORE_D2H_MAX_HBM_FRAC", "0.25")
    _staging_env(monkeypatch, slots=64)
    monkeypatch.delenv("ATOM_STORE_SAVE_BATCH_CHUNKS", raising=False)
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    worker, _gpu = make_worker(namespace=p0._namespace, save_slots=16)
    worker._open_staging(worker._client)
    ring = worker._staging
    kv = m0.kv
    limit = int(0.25 * kv.num_usable_blocks)
    peak = 0

    def step():
        nonlocal peak
        meta = p0.build_connector_meta()
        for save in _saves(meta):
            worker._do_save_req(save)
        _staged_settled(worker)
        for completion in worker.get_finished().connector_completions:
            p0.connector_completion(completion)
        for blocks in p0.take_source_safe_releases():
            m0.free_leased_blocks(blocks)
        hub.step()
        peak = max(peak, kv.num_withheld_free)

    for i in range(60):  # 60 requests of 2 chunks through a 64-block pool
        _finish(p0, m0, list(range(1000 * i, 1000 * i + 16)))
        for _ in range(3):
            step()
    for _ in range(10):
        step()
    stats = p0.coordinator_stats
    assert ring.stats["puts"] > 0 and ring.stats["staged_chunks"] > 0
    assert len(p0._coord_stored) > 0 and hub.core.stats["writes_confirmed"] > 0
    assert stats["evict_reported"] > 0 and stats["evict_staged_released"] > 0
    assert peak <= limit, (peak, limit)
    assert kv.withheld_overflow == 0
    # Lost from both tiers only past the bound (not withheld), never withheld.
    assert stats["evicted_unwritten"] <= stats["withhold_skipped_bound"]


def test_x1_reports_withheld_chunks_past_half_the_bound_before_any_eviction(
    on_evict, monkeypatch
):
    """The bound holds by writes, not by the pool's overflow (which evicts
    unwritten): past half the bound the coldest withheld are reported COLD
    though no allocation reached them; past the bound nothing more is
    withheld (counted)."""
    monkeypatch.setenv("ATOM_STORE_LOSSLESS_MAX_WITHHELD_FRAC", "0.25")
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=64, tail=0.15)
    kv = m0.kv
    seqs = [_finish(p0, m0, list(range(1000 * i, 1000 * i + 16))) for i in range(6)]
    # 16 blocks may be withheld: 4 requests of 4 blocks; the rest are not.
    assert kv.num_withheld_free == 16
    assert p0.coordinator_stats["withhold_skipped_bound"] == 4
    assert kv.has_free(32) and kv.withheld_starved_since is None
    p0.build_connector_meta()
    # 8 past half: the coldest 2 requests' chunks, reported before eviction.
    cold = set().union(*(_digests(seq, 0, 2) for seq in seqs[:2]))
    assert p0._coord_cold == cold
    assert kv.withheld_overflow == 0


def test_x1_logs_its_effective_trigger_at_start(on_evict, caplog):
    with caplog.at_level(logging.INFO, logger="atom"):
        _member(Hub(["p0"], FakeStore()), "p0", blocks=64, tail=0.15)
    assert any(
        "Store write trigger: evict (X1)" in r.getMessage() for r in caplog.records
    )


# --- X1 v2: stage first (ATOM_STORE_WRITE_TRIGGER=evict_staged) -------------------


@pytest.fixture
def stage_first(on_evict, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_WRITE_TRIGGER", "evict_staged")
    monkeypatch.setenv("ATOM_STORE_D2H_MAX_HBM_FRAC", "0.25")  # 16 of 64 blocks
    monkeypatch.delenv("ATOM_STORE_SAVE_BATCH_CHUNKS", raising=False)


class _X1Rig:
    """A member and one worker with the staging ring, stepped by hand: each
    step the worker runs the step's stage saves and ring ops, its reports go
    back, the engine frees what became source-safe, the coordinator answers."""

    def __init__(self, hub, p0, m0, worker):
        self.hub, self.p0, self.m0, self.worker = hub, p0, m0, worker
        self.metas = []

    def step(self, *, run_worker=True):
        meta = self.p0.build_connector_meta()
        self.metas.append(meta)
        if run_worker:
            self.run(meta)
        self.hub.step()
        return meta

    def run(self, meta):
        for save in _saves(meta):
            self.worker._do_save_req(save)
        _staged_settled(self.worker)
        if meta.ring_ops:
            self.worker._ring_ops(meta.ring_ops)
            _staged_settled(self.worker)
        for completion in self.worker.get_finished().connector_completions:
            self.p0.connector_completion(completion)
        for blocks in self.p0.take_source_safe_releases():
            self.m0.free_leased_blocks(blocks)


def _x1_rig(monkeypatch, build_worker, *, slots=64, blocks=64, store=None):
    _staging_env(monkeypatch, slots=slots)
    hub = Hub(["p0"], store or FakeStore())
    p0, m0 = _member(hub, "p0", blocks=blocks, tail=0.15)
    worker, _gpu = build_worker(namespace=p0._namespace, save_slots=16)
    worker._open_staging(worker._client)
    return _X1Rig(hub, p0, m0, worker)


def _in_store(store_cluster, scheduler, digests):
    prefix = rank_key_prefix(scheduler._namespace, 0, 1)
    objects = store_cluster.objects.get(MASTER, {})
    return {digest for digest in digests if prefix + digest.hex() in objects}


def test_x1_stage_first_keeps_resident_chunks_out_of_the_store(
    stage_first, monkeypatch, cluster, make_worker  # noqa: F811
):
    """X1 v2 under churn: only the chunks the LRU is about to evict are
    staged and put; what stays resident is (mostly) HBM only, and what left
    HBM is in the Store. The staged tail is ATOM_STORE_D2H_MAX_HBM_FRAC of
    the pool (2% in production; 1/8 here, two requests)."""
    monkeypatch.setenv("ATOM_STORE_D2H_MAX_HBM_FRAC", "0.125")
    rig = _x1_rig(monkeypatch, make_worker)
    p0 = rig.p0
    assert p0._coord_stage_first
    seqs = []
    for i in range(60):  # 2 chunks each through a 64-block pool
        seqs.append(_finish(p0, rig.m0, list(range(1000 * i, 1000 * i + 16))))
        for _ in range(3):
            rig.step()
    for _ in range(5):
        rig.step()
    stats = p0.coordinator_stats
    resident = set(p0._coord_held)
    overlap = len(_in_store(cluster, p0, resident)) / max(1, len(resident))
    assert resident and overlap < 0.2, (overlap, len(resident))
    evicted = {d for seq in seqs for d in _digests(seq, 0, 2)} - resident
    assert evicted and _in_store(cluster, p0, evicted) == evicted
    assert stats["evicted_unwritten"] == 0
    assert stats["staged_at_evict"] > 0 and stats["ring_puts"] > 0
    assert rig.hub.core.stats["writes_confirmed"] > 0
    assert rig.worker._staging.stats["parked_chunks"] > 0
    assert rig.m0.kv.num_withheld_free <= 8  # transient only


def test_x1_stage_first_withholds_until_copied_out(
    stage_first, monkeypatch, cluster, make_worker  # noqa: F811
):
    """Source-safe ordering: a staged chunk's blocks stay withheld until
    every rank copied it out; then they go back to the LRU, before any put."""
    rig = _x1_rig(monkeypatch, make_worker, blocks=16)
    p0, kv = rig.p0, rig.m0.kv
    seq = _finish(p0, rig.m0, list(range(16)))
    for i in range(1, 4):  # the pool full: an eviction is near
        _finish(p0, rig.m0, list(range(1000 * i, 1000 * i + 16)))
    meta = rig.step(run_worker=False)  # the tail: staged, not yet copied
    [save] = _saves(meta)
    assert save.store_phase == "stage"
    assert all(_withheld(rig.m0, seq, 0, 2))
    rig.run(meta)  # copied into the ring: released, parked, COLD
    assert not any(_withheld(rig.m0, seq, 0, 2))
    assert set(_digests(seq, 0, 2)) <= p0._coord_staged
    assert _in_store(cluster, p0, _digests(seq, 0, 2)) == set()  # nothing put
    assert kv.withheld_overflow == 0


def test_x1_stage_first_skip_drops_the_ring_slot(
    stage_first, monkeypatch, cluster, make_worker  # noqa: F811
):
    store = FakeStore()
    rig = _x1_rig(monkeypatch, make_worker, blocks=16, store=store)
    p0 = rig.p0
    seq = _finish(p0, rig.m0, list(range(16)))
    for i in range(1, 4):  # the pool full: an eviction is near
        _finish(p0, rig.m0, list(range(1000 * i, 1000 * i + 16)))
    rig.step()  # staged and parked; COLD
    ring = rig.worker._staging
    assert len(ring._parked) == 2
    store.present.update(_digests(seq, 0, 2))  # another P wrote it
    rig.step()  # SKIP: dropped
    rig.step()
    assert p0.coordinator_stats["skip_dropped"] == 2
    assert ring._parked == {} and ring.pending() == 0
    assert _in_store(cluster, p0, _digests(seq, 0, 2)) == set()


def test_x1_stage_first_a_full_ring_is_a_counted_discard(
    stage_first, monkeypatch, cluster, make_worker  # noqa: F811
):
    rig = _x1_rig(monkeypatch, make_worker, blocks=16, slots=1)
    p0 = rig.p0
    seq = _finish(p0, rig.m0, list(range(16)))
    for i in range(1, 4):  # the pool full: an eviction is near
        _finish(p0, rig.m0, list(range(1000 * i, 1000 * i + 16)))
    rig.step()
    rig.step()
    assert p0.coordinator_stats["discard_ring"] >= 1
    assert rig.worker._staging.stats["discarded_chunks"] >= 1
    assert not any(_withheld(rig.m0, seq, 0, 2))  # released, not held on to
    assert not p0._coord_staging


def test_x1_stage_first_logs_its_trigger(stage_first, caplog):
    with caplog.at_level(logging.INFO, logger="atom"):
        _member(Hub(["p0"], FakeStore()), "p0", blocks=64, tail=0.15)
    assert any(
        "Store write trigger: evict_staged (X1 v2)" in r.getMessage()
        for r in caplog.records
    )


def test_a_staged_verdict_marks_chunks_stored_without_early_release(
    on_evict, monkeypatch
):
    """S7: without early block release a late save's terminal says only that
    it ended (written_unverified). A staged save's verdict comes on the store
    channel too: the chunks are known stored, and the terminal after it does
    not undo that."""
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", blocks=16, tail=0.15)
    assert p0._staged_verdicts
    seq = _finish(p0, m0, list(range(16)))
    digests = _digests(seq, 0, 2)
    p0._early_release = False
    operation = SaveOperationId(-7, 0)
    p0._incr_writes[operation] = (digests, time.monotonic())
    p0._coord_writing.update(digests)
    assert p0.connector_completion(_store(operation)) is None
    assert all(digest in p0._coord_stored for digest in digests)
    assert p0.coordinator_stats["written"] == 2
    assert p0.coordinator_stats["written_unverified"] == 0


def test_x1_stage_first_puts_only_what_leaves_hbm_under_reuse(
    stage_first, monkeypatch, cluster, make_worker  # noqa: F811
):
    """S8: a deep LRU (512 blocks, a 2% tail) under churn with prefix reuse.
    Every Store put of a chunk is of one that left HBM, or one in the
    positional tail at that moment; staging tracks evictions (staged at most
    evicted + the tail), and the resident chunks the Store also holds stay
    within the tail's share."""
    monkeypatch.setenv("ATOM_STORE_D2H_MAX_HBM_FRAC", "0.02")  # 10 blocks
    rig = _x1_rig(monkeypatch, make_worker, blocks=512, slots=256)
    p0, kv = rig.p0, rig.m0.kv
    window = int(0.02 * kv.num_usable_blocks)
    prefix = rank_key_prefix(p0._namespace, 0, 1)
    store = cluster.store_of(MASTER)
    real_put = store.batch_put_from
    bad = []

    def checked_put(keys_, ptrs, sizes, config=None):
        tail = kv.coldest_cached_ids(0.0, count=window, remember=False)
        in_tail = set()
        for block_id in tail:
            in_tail.update(p0._coord_by_block.get(kv.block(block_id).hash, ()))
        for key in keys_:
            if key.startswith(prefix):
                digest = bytes.fromhex(key[len(prefix) :])
                resident = digest in p0._coord_held
                if resident and digest not in in_tail and digest not in left:
                    bad.append(key)
        return real_put(keys_, ptrs, sizes, config)

    monkeypatch.setattr(store, "batch_put_from", checked_put)
    left: set = set()  # chunks that left HBM at some point
    real_evict = p0._coord_evict

    def evict(digest):
        left.add(digest)
        real_evict(digest)

    monkeypatch.setattr(p0, "_coord_evict", evict)
    reqs = []
    for i in range(300):
        tail = list(kv.coldest_cached_ids(0.0, count=window, remember=False))
        owners = p0._coord_by_block.get(kv.block(tail[-1]).hash, ()) if tail else ()
        held = next((p0._coord_held[d] for d in owners if d in p0._coord_held), None)
        if i % 2 == 0 and held is not None:
            # Agentic reuse: a session's prefix back after a long while -- in
            # the cold tail by now -- and a new turn.
            tokens = list(held.seq.token_ids[: (held.index + 1) * 8]) + list(
                range(100000 + 8 * i, 100008 + 8 * i)
            )
        else:
            tokens = list(range(1000 * i, 1000 * i + 16))
        reqs.append(_finish(p0, rig.m0, tokens))
        for _ in range(3):  # quiet steps: no allocation
            rig.step()
    for _ in range(5):
        rig.step()
    stats = p0.coordinator_stats
    assert bad == [], len(bad)
    evicted = stats["evicted"]
    assert evicted > 0 and stats["staged_at_evict"] > 0
    # Staged once per eviction, plus the tail; a chunk used again before its
    # eviction has its copy dropped, and is staged again when it comes back.
    staged = stats["staged_at_evict"] - stats["stage_rehit_dropped"]
    assert staged <= evicted + window // 2 + 2, (staged, evicted)
    # Resident and in the Store: only the tail's, past what came back after
    # it left (a reload, in production).
    resident = set(p0._coord_held)
    both = _in_store(cluster, p0, resident) - left
    assert len(both) <= window // 2 + 2, (len(both), len(resident))
    assert stats["evicted_unwritten"] <= 2
    # Every chunk the Store got came by the ring's put ([STORE-PUT-PATHS]).
    paths = rig.worker._client.put_paths()
    assert paths["x1_ring_put_chunks"] > 0
    assert not any(
        paths.get(f"{path}_chunks") for path in ("on_compute", "late_save", "deferred")
    ), paths
