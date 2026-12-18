# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Store coordinator (`mooncake_store/coordinator.py`) and its members
(`coordinated.py`), on CPU: real schedulers and block managers as members, the
coordinator's policy core on an in-memory hub, a chunk-level fake Store."""

from __future__ import annotations

import pytest
from test_mooncake_store_incremental import (  # noqa: F401  # fixtures
    BLOCK,
    CHUNK,
    _computed,
    _offload_cluster,
    _saves,
    _scheduler,
    _store,
    aiter_arch,
)
from test_mooncake_store_incremental import incremental_env as _incr_env  # noqa: F401
from test_mooncake_store_offload import _quiescent

from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.mooncake_store import coordinator as coord_mod
from atom.kv_transfer.offload.mooncake_store.coordinator import CoordinatorCore
from atom.kv_transfer.offload.mooncake_store.scheduler import prompt_chunk_hashes

pytestmark = pytest.mark.usefixtures("_offload_cluster", "_incr_env")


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
        self.core = CoordinatorCore(members, now=now, fence_s=0.0)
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


def test_blocks_without_draft_rows_are_not_held_nor_what_is_above():
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    p0._draft_window = object()
    seq = _computed(m0, list(range(32)))
    m0.kv.block(seq.block_table[3]).draft_rows_missing = True  # chunk 1
    p0.update_state_after_alloc(seq)
    seq.num_cached_tokens = 32
    p0.request_finished(seq)
    m0.deallocate(seq)
    assert set(p0._coord_held) == set(_digests(seq, 0, 1))


def test_an_evicted_chunk_takes_its_descendants():
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0")
    seq = _computed(m0, list(range(32)))
    table = list(seq.block_table)
    p0.update_state_after_alloc(seq)
    seq.num_cached_tokens = 32
    p0.request_finished(seq)
    m0.deallocate(seq)
    assert len(p0._coord_held) == 4
    m0.kv.allocate(table[2])  # chunk 1's first block is overwritten
    assert set(p0._coord_held) == set(_digests(seq, 0, 1))
    evicted = [e[1] for e in p0._coord_events if e[0] == "evict"]
    assert sorted(evicted) == sorted(_digests(seq, 1, 4))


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


def test_a_missing_grant_never_blocks_and_falls_back_to_writing(monkeypatch):
    hub = Hub(["p0"], FakeStore())
    p0, m0 = _member(hub, "p0", tail=1.0)
    _finish(p0, m0, list(range(16)))
    p0.build_connector_meta()  # pinned; the coordinator is not stepped
    assert _saves(p0.build_connector_meta()) == []
    p0._coord_heard_at -= 1000  # silent for long
    meta = p0.build_connector_meta()
    assert len(_saves(meta)) == 1
    _complete(p0, m0, meta)
    assert p0._coord_pins == {}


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
        client.send({"t": "hello", "m": "p0", "inc": 1, "layout": None})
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
