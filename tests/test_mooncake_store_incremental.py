# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STORE_MODE (full / incremental) on the Mooncake Store scheduler, on CPU.

A real `BlockManager` with prefix caching supplies the HBM LRU and the late
save's reacquisition; the Store clients of the scheduler's lookup are fakes
that record every call and the thread it ran on.
"""

from __future__ import annotations

import array
import itertools
import math
import threading
import time
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    BLOCK,
    CHUNK,
    _completed_match,
    _config,
    _store,
    aiter_arch,
)
from test_mooncake_store_offload import cluster as _offload_cluster  # noqa: F401

from atom.kv_transfer.disaggregation.types import KVConnectorOutput, SaveOperationId
from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.mooncake_store import incremental as incremental_mod
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store import scheduler as scheduler_mod
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
    prompt_chunk_hashes,
)
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

# Every test runs against the fake Mooncake cluster.
pytestmark = pytest.mark.usefixtures("_offload_cluster")


class FakeClient:
    """One pool's Store client: what it holds, every call and its thread."""

    def __init__(self):
        self.objects: set[str] = set()
        self.removed: list[list[str]] = []
        self.threads: list[threading.Thread] = []
        self.event = threading.Event()
        # key -> codes its next removals answer instead of removing it.
        self.scripted: dict[str, list[int]] = {}

    def exists(self, asked):
        return [int(key in self.objects) for key in asked]

    probe = exists

    def remove_many(self, keys_, *, force=False):
        assert not force
        self.threads.append(threading.current_thread())
        codes = []
        for key in keys_:
            scripted = self.scripted.get(key)
            if scripted:
                codes.append(scripted.pop(0))  # refused: the object stays
            elif key in self.objects:
                self.objects.discard(key)
                codes.append(0)
            else:
                codes.append(-704)
        self.removed.append(list(keys_))
        self.event.set()
        return codes


@pytest.fixture
def incremental_env(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_MODE", "incremental")
    # The removal mechanics (a sole prefill server's own removals).
    monkeypatch.setenv("ATOM_STORE_INCR_SOLE_PREFILL", "1")
    monkeypatch.delenv("ATOM_STORE_INCREMENTAL_REMOVALS", raising=False)
    monkeypatch.delenv("ATOM_STORE_COEVICT_ORPHANS", raising=False)
    monkeypatch.setattr(incremental_mod, "_CHECK_INTERVAL_S", 0.0)
    monkeypatch.setattr(incremental_mod, "_REMOVE_DELAY_S", 0.0)


def _scheduler(blocks=64, world=1):
    scheduler = MooncakeStoreOffloadScheduler(_config(pp=world))
    manager = BlockManager(
        MockConfig(
            num_kvcache_blocks=blocks,
            kv_cache_block_size=BLOCK,
            enable_prefix_caching=True,
        )
    )
    scheduler.bind_block_manager(manager)
    clients = []
    for pool in scheduler._store_lookup._pools:
        pool.client = FakeClient()
        clients.append(pool.client)
    return scheduler, manager, clients


def _computed(manager, tokens, *, req_id=None):
    """A request whose prompt `tokens` is allocated, computed and hashed."""
    kwargs = {} if req_id is None else {"id": req_id}
    seq = Sequence(list(tokens), BLOCK, sampling_params=SamplingParams(), **kwargs)
    assert manager.allocate(seq, manager.can_allocate(seq))
    manager.hash_blocks(seq, len(tokens), start_tokens=0)
    return seq


def _finish(scheduler, manager, seq):
    """What the engine does for a finished request: report it, then free."""
    seq.num_cached_tokens = seq.num_prompt_tokens
    scheduler.request_finished(seq)
    assert not scheduler.should_defer_free(seq)
    manager.deallocate(seq)


def _saves(meta):
    return [r for r in meta.requests if r.save_operation is not None]


def _keys(scheduler, seq, first, last, world=1):
    hashes = prompt_chunk_hashes(seq, CHUNK)
    namespace = scheduler._namespace
    return [
        key
        for rank in range(world)
        for key in keys.chunk_keys(namespace, rank, world, hashes, first, last)
    ]


def _wait(client, count=1):
    deadline = time.monotonic() + 5
    while len(client.removed) < count and time.monotonic() < deadline:
        client.event.wait(0.05)
    assert len(client.removed) >= count


def _recycle(manager, tokens):
    """Another request reuses `tokens`' blocks and frees them: they turn hot."""
    other = Sequence(list(tokens), BLOCK, sampling_params=SamplingParams())
    assert manager.allocate(other, manager.can_allocate(other))
    manager.deallocate(other)


# --- BlockPool ---------------------------------------------------------------


def test_coldest_cached_ids_is_the_eviction_order_head():
    pool = BlockPool(10)
    for block_id in range(10):
        pool.allocate(block_id)
        pool.publish(block_id, 100 + block_id, array.array("i", [block_id]))
    for block_id in (3, 1, 4, 0, 5):
        pool.free(block_id)
    assert list(pool.coldest_cached_ids(0.4)) == [3, 1]
    assert list(pool.coldest_cached_ids(1.0)) == [3, 1, 4, 0, 5]
    assert not pool.coldest_cached_ids(0.0)
    pool.claim(3)  # a hit takes it off the free list: skipped
    assert list(pool.coldest_cached_ids(0.4)) == [1, 4]


# --- no write-through ----------------------------------------------------------


@pytest.mark.parametrize("mode", [None, "full", " FULL "])
def test_full_mode_writes_through_during_prefill(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("ATOM_STORE_MODE", raising=False)
    else:
        monkeypatch.setenv("ATOM_STORE_MODE", mode)
    scheduler, manager, _ = _scheduler()
    assert scheduler._incremental is False
    seq = _computed(manager, range(32))
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 16
    [save] = _saves(scheduler.build_connector_meta())
    assert save.save_spec.skip_leading_tokens == 0
    assert len(save.chunk_hashes) == 2 * keys.DIGEST_BYTES
    # And a finished request keeps the base's tracker (its final save).
    scheduler.connector_completion(_store(save.save_operation))
    seq.num_cached_tokens = 32
    scheduler.request_finished(seq)
    assert str(seq.id) in scheduler._save_tracker
    assert not hasattr(scheduler, "_incr_records")


def test_full_mode_adds_no_thread_state_tail_scan_or_removal(monkeypatch):
    """`full`: the hooks check one bool; nothing else exists or runs, even with
    the incremental parameters set (they are read only in incremental mode)."""
    monkeypatch.setenv("ATOM_STORE_MODE", "full")
    monkeypatch.setenv("ATOM_STORE_INCREMENTAL_TAIL_PCT", "not a number")
    monkeypatch.setenv("ATOM_STORE_INCREMENTAL_REMOVALS", "not a flag")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("full mode must not call this")

    monkeypatch.setattr(BlockPool, "coldest_cached_ids", forbidden)
    monkeypatch.setattr(incremental_mod.StoreIncrementalMixin, "_incr_tick", forbidden)
    monkeypatch.setattr(scheduler_mod, "DaemonExecutor", forbidden)
    threads_before = set(threading.enumerate())
    scheduler, manager, [client] = _scheduler()
    client.remove_many = forbidden
    scheduler._min_load_tokens = 0
    # A prefill with an HBM hit, a Store load and a finish: every hook runs.
    seq = _computed(manager, range(48))
    sid = str(seq.id)
    scheduler._hit_save_floors[sid] = 40
    seq.num_cached_tokens = 40
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 48
    [save] = _saves(scheduler.build_connector_meta())
    scheduler.connector_completion(_store(save.save_operation))
    loaded = Sequence(list(range(100, 148)), BLOCK, sampling_params=SamplingParams())
    scheduler._answer_from_tier_hit(loaded, str(loaded.id), 40)
    assert manager.allocate(loaded, manager.can_allocate(loaded))
    scheduler.update_state_after_alloc(loaded)
    [load] = [r for r in scheduler.build_connector_meta().requests if r.load_spec]
    assert scheduler.load_finished(load.load_operation)
    seq.num_cached_tokens = 48
    scheduler.request_finished(seq)
    scheduler.build_connector_meta()
    assert scheduler._incremental is False
    assert scheduler._store_lookup._incremental_executor is None
    assert not [
        name
        for name in vars(scheduler)
        if name.startswith("_incr_") or name == "incremental_stats"
    ]
    assert not [
        t
        for t in set(threading.enumerate()) - threads_before
        if "incremental" in t.name
    ]


@pytest.mark.parametrize(
    "env, match",
    [
        (
            {"ATOM_STORE_MODE": "dedup"},
            "ATOM_STORE_MODE must be one of full/incremental",
        ),
        ({"ATOM_STORE_MODE": "1"}, "ATOM_STORE_MODE must be one of"),
        (
            {"ATOM_STORE_MODE": "incremental", "ATOM_STORE_INCREMENTAL_TAIL_PCT": "0"},
            "ATOM_STORE_INCREMENTAL_TAIL_PCT needs 1-50",
        ),
        (
            {"ATOM_STORE_MODE": "incremental", "ATOM_STORE_INCREMENTAL_TAIL_PCT": "51"},
            "ATOM_STORE_INCREMENTAL_TAIL_PCT needs 1-50",
        ),
        (
            {"ATOM_STORE_MODE": "incremental", "ATOM_STORE_INCR_PIN_PCT": "60"},
            "ATOM_STORE_INCR_PIN_PCT needs 1-50",
        ),
    ],
)
def test_bad_settings_are_refused_at_init(monkeypatch, env, match):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        MooncakeStoreOffloadScheduler(_config())


def test_incremental_defaults(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_MODE", "incremental")
    monkeypatch.delenv("ATOM_STORE_INCREMENTAL_TAIL_PCT", raising=False)
    monkeypatch.delenv("ATOM_STORE_INCREMENTAL_REMOVALS", raising=False)
    scheduler = MooncakeStoreOffloadScheduler(_config())
    assert scheduler._incremental is True
    assert scheduler._incr_tail == 0.15
    # A Store object goes only when every prefill server's HBM holds it:
    # without the coordinator, only a sole prefill server removes.
    assert scheduler._incr_removals is False
    monkeypatch.setenv("ATOM_STORE_INCR_SOLE_PREFILL", "1")
    assert MooncakeStoreOffloadScheduler(_config())._incr_removals is True
    assert not hasattr(scheduler, "_incr_keep_chunks")  # no kept prefix
    # A decode-only (load) server is unaffected.
    assert MooncakeStoreOffloadScheduler(_config("kv_consumer"))._incremental is False


def test_no_save_during_prefill_and_a_finished_prefix_is_deferred(incremental_env):
    scheduler, manager, _ = _scheduler()
    seq = _computed(manager, range(32))
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 32
    assert _saves(scheduler.build_connector_meta()) == []
    _finish(scheduler, manager, seq)
    sid = str(seq.id)
    assert sid not in scheduler._save_tracker
    assert scheduler._incr_records[sid].frontier == 32
    assert not scheduler.has_pending_work()


# --- pre-write from the tail ----------------------------------------------------


def test_record_is_put_only_once_its_blocks_reach_the_tail(incremental_env):
    scheduler, manager, _ = _scheduler(blocks=64)
    filler = list(range(1000, 1048))  # 12 blocks, freed first: the coldest
    _finish_plain = _computed(manager, filler)
    manager.deallocate(_finish_plain)
    seq = _computed(manager, range(16))
    scheduler.update_state_after_alloc(seq)
    _finish(scheduler, manager, seq)
    # 16 cached blocks, tail 15% = 3 blocks, all filler.
    assert _saves(scheduler.build_connector_meta()) == []
    assert str(seq.id) in scheduler._incr_records
    _recycle(manager, filler)  # the filler turns hot; the record is coldest now
    [save] = _saves(scheduler.build_connector_meta())
    assert save.save_spec.skip_leading_tokens == 0
    assert save.chunk_hashes == prompt_chunk_hashes(seq, CHUNK)
    assert str(seq.id) not in scheduler._incr_records
    hashes = prompt_chunk_hashes(seq, CHUNK)
    assert scheduler._incr_state[chunk_digest(hashes, 1)] == incremental_mod.WRITING
    scheduler.connector_completion(_store(save.save_operation))
    assert scheduler._incr_state[chunk_digest(hashes, 1)] == incremental_mod.STORED
    assert str(seq.id) not in scheduler._save_tracker


def test_newer_request_covering_an_older_record_supersedes_it(incremental_env):
    scheduler, manager, _ = _scheduler()
    older = _computed(manager, range(16))
    scheduler.update_state_after_alloc(older)
    _finish(scheduler, manager, older)
    newer = _computed(manager, range(32))  # the next turn: same prefix
    scheduler.update_state_after_alloc(newer)
    _finish(scheduler, manager, newer)
    assert list(scheduler._incr_records) == [str(newer.id)]
    assert scheduler.incremental_stats["superseded"] == 1
    # A request on another prefix supersedes nothing.
    other = _computed(manager, range(500, 516))
    scheduler.update_state_after_alloc(other)
    _finish(scheduler, manager, other)
    assert set(scheduler._incr_records) == {str(newer.id), str(other.id)}


def test_chunks_already_stored_are_skipped(incremental_env, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_INCREMENTAL_TAIL_PCT", "50")
    scheduler, manager, _ = _scheduler()
    seq = _computed(manager, range(32))
    hashes = prompt_chunk_hashes(seq, CHUNK)
    for index in (0, 1):
        scheduler._incr_set(chunk_digest(hashes, index), incremental_mod.STORED)
    scheduler.update_state_after_alloc(seq)
    _finish(scheduler, manager, seq)
    [save] = _saves(scheduler.build_connector_meta())
    assert save.save_spec.skip_leading_tokens == 16
    # All of it known: nothing is put (a fresh pool, the record alone in it).
    scheduler, manager, _ = _scheduler()
    again = _computed(manager, range(100, 116))
    for index in (0, 1):
        scheduler._incr_set(
            chunk_digest(prompt_chunk_hashes(again, CHUNK), index),
            incremental_mod.WRITING,
        )
    scheduler.update_state_after_alloc(again)
    _finish(scheduler, manager, again)
    assert _saves(scheduler.build_connector_meta()) == []
    assert scheduler.incremental_stats["prewrite_skipped"] == 1
    assert str(again.id) not in scheduler._incr_records


def test_a_block_evicted_before_the_prewrite_truncates_it(incremental_env):
    scheduler, manager, _ = _scheduler()
    filler = _computed(manager, range(1000, 1048))
    manager.deallocate(filler)
    seq = _computed(manager, range(32))
    table = list(seq.block_table)
    scheduler.update_state_after_alloc(seq)
    _finish(scheduler, manager, seq)
    _recycle(manager, range(1000, 1048))
    manager.kv.allocate(table[5])  # chunk 2's last block is overwritten
    saved: dict = {}
    meta = scheduler.build_connector_meta()
    for _ in range(20):
        if not _saves(meta) and not scheduler._incr_records:
            break
        meta = _drain_saves(scheduler, manager, meta, saved)
    # Put piece by piece (the pin cap is 4 blocks here): what is resident.
    assert saved[seq.id] == [(0, 16)]
    assert scheduler.get_statistics()["truncated_late_saves"] == 1


# --- delete on reuse ----------------------------------------------------------


def test_hbm_hit_removes_its_chunks_off_the_scheduler_thread(incremental_env):
    """No prefix is kept: every chunk the HBM hit covers goes, from chunk 0."""
    scheduler, manager, [client] = _scheduler(world=2)
    seq = _computed(manager, range(48))
    sid = str(seq.id)
    client.objects.update(_keys(scheduler, seq, 0, 5, world=2))
    scheduler._hit_save_floors[sid] = 40  # the Store holds 5 chunks
    seq.num_cached_tokens = 40  # and HBM covers them
    scheduler.update_state_after_alloc(seq)
    # The save floor drops to the first removed chunk: its record puts them.
    assert scheduler._save_tracker[sid][1] == 0
    assert client.removed == []  # queued, issued by the next step
    scheduler.build_connector_meta()
    _wait(client)
    [removed] = client.removed
    assert sorted(removed) == sorted(_keys(scheduler, seq, 0, 5, world=2))
    assert client.threads[0] is not threading.main_thread()
    assert client.objects == set()
    deadline = time.monotonic() + 5
    while not scheduler._incr_done and time.monotonic() < deadline:
        time.sleep(0.01)
    scheduler.build_connector_meta()
    assert scheduler.incremental_stats["objects_removed"] == 10
    assert chunk_digest(prompt_chunk_hashes(seq, CHUNK), 2) not in (
        scheduler._incr_state
    )


def test_removals_off_removes_nothing_and_keeps_the_save_floor(
    incremental_env, monkeypatch
):
    """ATOM_STORE_INCREMENTAL_REMOVALS=0: no removal on HBM reuse or after a
    load; deferral and pre-writes stay."""
    monkeypatch.setenv("ATOM_STORE_INCREMENTAL_REMOVALS", "0")
    scheduler, manager, [client] = _scheduler()
    assert scheduler._incr_removals is False
    seq = _computed(manager, range(48))
    sid = str(seq.id)
    client.objects.update(_keys(scheduler, seq, 0, 5))
    scheduler._hit_save_floors[sid] = 40
    seq.num_cached_tokens = 40
    scheduler.update_state_after_alloc(seq)
    scheduler.build_connector_meta()
    assert not scheduler._incr_queue and client.removed == []
    assert scheduler._save_tracker[sid][1] == 40  # the Store keeps [0, 40)
    seq.num_cached_tokens = 48
    assert _saves(scheduler.build_connector_meta()) == []  # still no write-through


def test_a_taken_back_admission_withdraws_its_removal(incremental_env):
    scheduler, manager, [client] = _scheduler()
    seq = _computed(manager, range(48))
    scheduler._hit_save_floors[str(seq.id)] = 40
    seq.num_cached_tokens = 40
    scheduler.update_state_after_alloc(seq)
    scheduler.cancel_preadmission(seq)
    scheduler.build_connector_meta()
    assert client.removed == []
    assert scheduler.incremental_stats["removals_issued"] == 0


def test_a_completed_store_load_removes_what_it_loaded(incremental_env):
    scheduler, manager, [client] = _scheduler()
    scheduler._min_load_tokens = 0
    seq = Sequence(list(range(48)), BLOCK, sampling_params=SamplingParams())
    sid = str(seq.id)
    client.objects.update(_keys(scheduler, seq, 0, 5))
    assert scheduler._answer_from_tier_hit(seq, sid, 40) == (40, True)
    assert manager.allocate(seq, manager.can_allocate(seq))
    scheduler.update_state_after_alloc(seq)
    [load] = [r for r in scheduler.build_connector_meta().requests if r.load_spec]
    scheduler.build_connector_meta()
    assert client.removed == []  # not while the load runs
    assert scheduler.load_finished(load.load_operation)
    assert scheduler._save_tracker[sid][1] == 0
    scheduler.build_connector_meta()
    _wait(client)
    assert sorted(client.removed[0]) == sorted(_keys(scheduler, seq, 0, 5))


def test_a_failed_store_load_removes_nothing(incremental_env):
    scheduler, manager, [client] = _scheduler()
    scheduler._min_load_tokens = 0
    seq = Sequence(list(range(48)), BLOCK, sampling_params=SamplingParams())
    sid = str(seq.id)
    client.objects.update(_keys(scheduler, seq, 0, 5))
    scheduler._answer_from_tier_hit(seq, sid, 40)
    assert manager.allocate(seq, manager.can_allocate(seq))
    scheduler.update_state_after_alloc(seq)
    [load] = [r for r in scheduler.build_connector_meta().requests if r.load_spec]
    assert scheduler.load_failed(load.load_operation)
    scheduler.build_connector_meta()
    assert client.removed == []
    assert sid not in scheduler._incr_loads


def test_a_delete_of_a_writing_chunk_waits_for_its_write(incremental_env, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_INCREMENTAL_TAIL_PCT", "50")
    scheduler, manager, [client] = _scheduler()
    seq = _computed(manager, range(16))
    scheduler.update_state_after_alloc(seq)
    _finish(scheduler, manager, seq)
    [save] = _saves(scheduler.build_connector_meta())
    # The next turn hits the same prefix in HBM while the put runs.
    turn = _computed(manager, range(24))
    scheduler._hit_save_floors[str(turn.id)] = 16
    turn.num_cached_tokens = 16
    scheduler.update_state_after_alloc(turn)
    scheduler.build_connector_meta()
    assert client.removed == []
    assert scheduler.incremental_stats["removals_after_write"] == 2
    scheduler.connector_completion(_store(save.save_operation))
    scheduler.build_connector_meta()
    _wait(client)
    assert sorted(client.removed[0]) == sorted(_keys(scheduler, seq, 0, 2))


def test_a_prewrite_keeps_a_chunk_whose_removal_is_still_queued(
    incremental_env, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_INCREMENTAL_TAIL_PCT", "50")
    monkeypatch.setattr(incremental_mod, "_REMOVE_DELAY_S", 60.0)
    scheduler, manager, _ = _scheduler()
    seq = _computed(manager, range(16))
    scheduler._hit_save_floors[str(seq.id)] = 16
    seq.num_cached_tokens = 16
    scheduler.update_state_after_alloc(seq)  # removal of chunks 0-1 queued
    _finish(scheduler, manager, seq)
    # Cold at once: the queued removal is withdrawn, the chunks stay stored.
    assert _saves(scheduler.build_connector_meta()) == []
    assert scheduler.incremental_stats["removals_withdrawn"] == 2
    assert scheduler.incremental_stats["prewrite_skipped"] == 1
    hashes = prompt_chunk_hashes(seq, CHUNK)
    assert scheduler._incr_state[chunk_digest(hashes, 0)] == incremental_mod.STORED


def test_abandoned_save_releases_its_writing_chunks(incremental_env, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_INCREMENTAL_TAIL_PCT", "50")
    scheduler, manager, _ = _scheduler()
    seq = _computed(manager, range(16))
    scheduler.update_state_after_alloc(seq)
    _finish(scheduler, manager, seq)
    [save] = _saves(scheduler.build_connector_meta())
    assert isinstance(save.save_operation, SaveOperationId)
    scheduler.abandon_save(save.save_operation)
    assert scheduler._incr_writes == {}
    hashes = prompt_chunk_hashes(seq, CHUNK)
    assert chunk_digest(hashes, 0) not in scheduler._incr_state


# --- pre-write source pins (T62: the first GPU smoke deadlocked) --------------


def _drain_saves(scheduler, manager, meta, saved):
    """Complete every save of `meta` as the workers and engine would: the store
    terminal, then the engine frees what became source-safe. Returns the next
    step's metadata."""
    for request in _saves(meta):
        start = request.save_spec.skip_leading_tokens
        end = len(request.chunk_hashes) // keys.DIGEST_BYTES * CHUNK
        saved.setdefault(request.req_id, []).append((start, end))
        scheduler.connector_completion(_store(request.save_operation))
    for blocks in scheduler.take_source_safe_releases():
        manager.free_leased_blocks(blocks)
    return scheduler.build_connector_meta()


def test_prewrite_pins_are_bounded_so_admission_is_not_starved(incremental_env):
    """Records that all turn cold at once must not pin the whole pool.

    The smoke: ~350 records promoted in one burst, each late save claiming its
    whole resident prefix until its chunks were packed, left the KV pool 99.7%
    used with nothing running and admission starved. Here six records of 8
    blocks fill 48 of 64 blocks; a newcomer needing 40 blocks must still be
    admissible while the pre-writes run, and every record is still put whole.
    """
    scheduler, manager, _ = _scheduler(blocks=64)
    scheduler._incr_tail = 1.0  # every record is cold at once
    seqs = []
    for index in range(6):
        seq = _computed(manager, range(index * 1000, index * 1000 + 32))
        scheduler.update_state_after_alloc(seq)
        _finish(scheduler, manager, seq)
        seqs.append(seq)
    newcomer = Sequence(
        list(range(9000, 9160)), BLOCK, sampling_params=SamplingParams()
    )
    meta = scheduler.build_connector_meta()
    saved: dict = {}
    for _ in range(200):
        cap = max(
            CHUNK // BLOCK,
            math.ceil(
                manager.kv.num_usable_blocks
                * getattr(incremental_mod, "_PIN_FRACTION", 0.05)
            ),
        )
        assert manager.kv.num_used <= cap
        assert manager.can_allocate(newcomer, record=False) >= 0
        if not _saves(meta) and not scheduler._incr_records:
            break
        meta = _drain_saves(scheduler, manager, meta, saved)
    assert not scheduler._incr_records
    assert manager.kv.num_used == 0
    for seq in seqs:
        ranges = sorted(saved[seq.id])
        assert ranges[0][0] == 0 and ranges[-1][1] == 32
        assert all(a[1] == b[0] for a, b in itertools.pairwise(ranges))


def test_a_truncated_piece_drops_the_rest_of_its_record(incremental_env):
    """Past an evicted block the Store would hold chunks no lookup reaches."""
    scheduler, manager, _ = _scheduler(blocks=64)
    scheduler._incr_tail = 1.0
    seq = _computed(manager, range(64))  # 16 blocks, larger than one piece
    table = list(seq.block_table)
    scheduler.update_state_after_alloc(seq)
    _finish(scheduler, manager, seq)
    manager.kv.allocate(table[3])  # chunk 1's last block is overwritten
    meta = scheduler.build_connector_meta()
    saved: dict = {}
    for _ in range(20):
        if not _saves(meta) and not scheduler._incr_records:
            break
        meta = _drain_saves(scheduler, manager, meta, saved)
    assert saved[seq.id] == [(0, 8)]
    assert not scheduler._incr_records


def test_an_idle_engine_keeps_polling_a_prewrite_until_it_reports(incremental_env):
    """No cycle with a starved engine: a pre-write is emitted by an idle build
    (no request running) and reported as pending work until its terminal, so
    the engine keeps polling the workers instead of waiting for a forward."""
    scheduler, manager, _ = _scheduler()
    scheduler._incr_tail = 1.0
    seq = _computed(manager, range(16))
    scheduler.update_state_after_alloc(seq)
    _finish(scheduler, manager, seq)
    assert not scheduler.has_pending_work()  # a record alone is not work
    [save] = _saves(scheduler.build_connector_meta())  # the idle drain's build
    assert scheduler.has_pending_work()
    assert manager.kv.num_used > 0  # its source is pinned until it reports
    scheduler.connector_completion(_store(save.save_operation))
    for blocks in scheduler.take_source_safe_releases():
        manager.free_leased_blocks(blocks)
    assert not scheduler.has_pending_work()
    assert manager.kv.num_used == 0


# --- the state-tier scheduler: no early block release (T62, INC2) -------------


def _engine_finish(scheduler, manager, seq):
    """`Scheduler.postprocess`'s teardown of a finished request, as written:
    `request_finished`, then `should_defer_free` decides between a plain free,
    a partial one with leases, and deferring the whole table."""
    seq.num_cached_tokens = seq.num_prompt_tokens
    scheduler.request_finished(seq)
    if not scheduler.should_defer_free(seq):
        manager.deallocate(seq)
        return "freed"
    protected = scheduler.protected_block_ids(seq)
    if protected is None:
        return "deferred"
    manager.deallocate_partial(seq, protected)
    scheduler.activate_block_leases(seq, protected)
    return "partial"


@pytest.fixture
def state_scheduler(incremental_env):
    from test_mooncake_store_state_tier import _k3_config

    from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3

    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    assert scheduler._early_release is False and scheduler._incremental
    manager = BlockManager(
        MockConfig(
            num_kvcache_blocks=64,
            kv_cache_block_size=BLOCK,
            enable_prefix_caching=True,
        )
    )
    scheduler.bind_block_manager(manager)
    for pool in scheduler._store_lookup._pools:
        pool.client = FakeClient()
    scheduler._incr_tail = 1.0
    yield scheduler, manager
    scheduler.close()


def _report_saved(scheduler, manager, meta):
    """The worker's terminal without early release (`finished_saving`), then
    the engine's `_drain_source_safe_releases`."""
    for request in _saves(meta):
        scheduler.save_finished(request.save_operation)
    for blocks in scheduler.take_source_safe_releases():
        manager.free_leased_blocks(blocks)


def test_state_tier_prewrite_gives_back_the_blocks_it_reacquired(state_scheduler):
    """INC2: the M3.1 state-tier scheduler has no early block release, so the
    late save's reacquired prefix was never leased, and never freed: every
    pre-write leaked its blocks until the pool was 'used' with nothing running.
    """
    scheduler, manager = state_scheduler
    seq = _computed(manager, range(32))
    scheduler.update_state_after_alloc(seq)
    assert _saves(scheduler.build_connector_meta()) == []  # no write-through
    assert _engine_finish(scheduler, manager, seq) == "freed"
    assert manager.kv.num_used == 0
    assert manager.kv.num_reusable_free == 8
    meta = scheduler.build_connector_meta()
    [save] = _saves(meta)
    assert save.save_spec.skip_leading_tokens == 0
    assert manager.kv.num_used > 0  # reacquired while the workers read it
    assert scheduler.has_pending_work()
    _report_saved(scheduler, manager, meta)
    # Every piece, until the record is put whole.
    for _ in range(10):
        meta = scheduler.build_connector_meta()
        if not _saves(meta):
            break
        _report_saved(scheduler, manager, meta)
    assert not scheduler._incr_records
    assert manager.kv.num_used == 0
    assert manager.kv.num_reusable_free == 8
    assert not scheduler.has_pending_work()


def test_state_tier_prewrite_blocks_come_back_when_its_save_is_abandoned(
    state_scheduler,
):
    scheduler, manager = state_scheduler
    seq = _computed(manager, range(16))
    scheduler.update_state_after_alloc(seq)
    _engine_finish(scheduler, manager, seq)
    [save] = _saves(scheduler.build_connector_meta())
    assert manager.kv.num_used > 0
    scheduler.abandon_save(save.save_operation)
    for blocks in scheduler.take_source_safe_releases():
        manager.free_leased_blocks(blocks)
    assert manager.kv.num_used == 0


def test_state_tier_prewrite_that_never_reports_is_reclaimed(state_scheduler):
    scheduler, manager = state_scheduler
    seq = _computed(manager, range(16))
    scheduler.update_state_after_alloc(seq)
    _engine_finish(scheduler, manager, seq)
    _saves(scheduler.build_connector_meta())
    assert manager.kv.num_used > 0 and scheduler.has_pending_work()
    # Past the abandon window (the workers stopped reading at their deadline).
    scheduler._incr_tick(time.monotonic() + scheduler.save_abandon_timeout_s() + 1)
    for blocks in scheduler.take_source_safe_releases():
        manager.free_leased_blocks(blocks)
    assert manager.kv.num_used == 0
    assert not scheduler.has_pending_work()
    assert scheduler.incremental_stats["claims_reclaimed"] == 1


def test_state_tier_c64_like_stream_never_starves_admission(state_scheduler):
    """A C64-like agentic stream on the state-tier scheduler: sessions finish
    and come back with a longer prompt on the same prefix, every finished
    request goes through `request_finished` / `should_defer_free` / the block
    free as the engine does it, and every pre-write reports. Finished blocks
    must come back reusable-free and every arrival must be admissible."""
    scheduler, manager = state_scheduler
    sessions, turns, grow = 8, 6, 8
    prompts = {s: list(range(s * 10_000, s * 10_000 + 16)) for s in range(sessions)}
    for turn in range(turns):
        for session in range(sessions):
            tokens = prompts[session] = prompts[session] + [
                session * 10_000 + 5_000 + turn * grow + i for i in range(grow)
            ]
            seq = Sequence(list(tokens), BLOCK, sampling_params=SamplingParams())
            hit = manager.can_allocate(seq)
            assert hit >= 0, f"admission starved at turn {turn} session {session}"
            assert manager.allocate(seq, hit)
            scheduler.update_state_after_alloc(seq)
            manager.hash_blocks(seq, len(tokens), start_tokens=0)
            seq.num_cached_tokens = len(tokens)
            _report_saved(scheduler, manager, scheduler.build_connector_meta())
            assert _engine_finish(scheduler, manager, seq) == "freed"
            _report_saved(scheduler, manager, scheduler.build_connector_meta())
    for _ in range(50):
        meta = scheduler.build_connector_meta()
        if not _saves(meta) and not scheduler._incr_records:
            break
        _report_saved(scheduler, manager, meta)
    assert manager.kv.num_used == 0
    assert manager.kv.num_reusable_free == manager.kv.num_indexed
    assert not scheduler.has_pending_work()


# --- refused removals are retried (INC3d: objects_refused > objects_removed) --


def _reused(scheduler, manager, tokens=16):
    """A request whose whole prompt the Store held and HBM serves: its chunks'
    removal is queued at admission."""
    seq = _computed(manager, range(tokens))
    scheduler._hit_save_floors[str(seq.id)] = tokens
    seq.num_cached_tokens = tokens
    scheduler.update_state_after_alloc(seq)
    return seq


def _settle(scheduler):
    """Steps until no removal is queued, in flight or unreported."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        scheduler.build_connector_meta()
        in_flight = any(
            state == incremental_mod.DELETING and digest not in scheduler._incr_queued
            for digest, state in scheduler._incr_state.items()
        )
        if not (in_flight or scheduler._incr_done or scheduler._incr_queue):
            return
        time.sleep(0.005)
    raise AssertionError("removals did not settle")


@pytest.fixture
def retry_now(incremental_env, monkeypatch):
    monkeypatch.setattr(incremental_mod, "_RETRY_BASE_S", 0.0)


def test_a_removal_refused_for_a_lease_is_retried_until_it_succeeds(retry_now):
    scheduler, manager, [client] = _scheduler()
    seq = _reused(scheduler, manager)
    first, second = _keys(scheduler, seq, 0, 2)
    client.objects.update((first, second))
    client.scripted[first] = [-706, -706]  # OBJECT_HAS_LEASE twice
    _settle(scheduler)
    assert len(client.removed) == 3
    assert client.removed[1] == client.removed[2] == [first]
    assert client.objects == set()
    stats = scheduler.incremental_stats
    assert stats["removals_retried"] == 2
    assert stats["removals_retry_ok"] == 1
    assert stats["removals_gave_up"] == 0
    assert not scheduler._incr_state and not scheduler._incr_queue


def test_a_refused_removal_of_an_object_evicted_meanwhile_gives_up_quietly(
    retry_now,
):
    scheduler, manager, [client] = _scheduler()
    seq = _reused(scheduler, manager, tokens=8)
    [key] = _keys(scheduler, seq, 0, 1)
    client.objects.add(key)
    client.scripted[key] = [-706]
    client.objects.discard(key)  # evicted before the retry: NOT_FOUND
    _settle(scheduler)
    for _ in range(5):  # no retry storm
        scheduler.build_connector_meta()
    assert len(client.removed) == 2
    stats = scheduler.incremental_stats
    assert stats["removals_gone"] == 1
    assert stats["removals_retried"] == 1
    assert stats["removals_gave_up"] == 0
    assert not scheduler._incr_state and not scheduler._incr_queue


def test_a_removal_is_retried_at_most_the_limit_and_others_once(retry_now):
    scheduler, manager, [client] = _scheduler()
    seq = _reused(scheduler, manager)
    leased, refused = _keys(scheduler, seq, 0, 2)
    client.objects.update((leased, refused))
    client.scripted[leased] = [-706] * 99
    client.scripted[refused] = [-600]  # INVALID_PARAMS: not transient
    _settle(scheduler)
    assert len(client.removed) == 1 + incremental_mod._RETRY_LIMIT
    assert all(batch == [leased] for batch in client.removed[1:])
    stats = scheduler.incremental_stats
    assert stats["removals_gave_up"] == 2
    assert stats["removals_retried"] == incremental_mod._RETRY_LIMIT
    assert not scheduler._incr_state and not scheduler._incr_queue


def _reported(scheduler):
    """Wait for the removal worker's report, undrained."""
    deadline = time.monotonic() + 5
    while not scheduler._incr_done:
        assert time.monotonic() < deadline, "no removal report"
        time.sleep(0.005)


def test_the_retry_backs_off(incremental_env, monkeypatch):
    monkeypatch.setattr(incremental_mod, "_RETRY_BASE_S", 11.0)
    scheduler, manager, [client] = _scheduler()
    seq = _reused(scheduler, manager, tokens=8)
    [key] = _keys(scheduler, seq, 0, 1)
    client.objects.add(key)
    client.scripted[key] = [-706] * 99
    scheduler._incr_issue(time.monotonic())
    delays = []
    for attempt in range(incremental_mod._RETRY_LIMIT):
        _reported(scheduler)
        scheduler._incr_drain(1000.0)
        [(due, _order, retry)] = scheduler._incr_queue
        delays.append(due - 1000.0)
        assert retry.attempt == attempt + 1
        scheduler._incr_issue(due)
    _reported(scheduler)
    scheduler._incr_drain(2000.0)
    assert delays == [11.0, 22.0, 44.0, 60.0, 60.0]
    assert not scheduler._incr_queue
    assert scheduler.incremental_stats["removals_gave_up"] == 1


def test_a_retry_is_dropped_once_the_chunk_is_written_or_kept(
    incremental_env, monkeypatch
):
    """A retry is ours only while the chunk is still DELETING: written again
    meanwhile, or kept by a pre-write that withdrew the queued retry, it is
    not removed."""
    monkeypatch.setattr(incremental_mod, "_RETRY_BASE_S", 60.0)
    scheduler, manager, [client] = _scheduler()
    seq = _reused(scheduler, manager)
    first, second = _keys(scheduler, seq, 0, 2)
    hashes = prompt_chunk_hashes(seq, CHUNK)
    client.objects.update((first, second))
    client.scripted[first] = [-706]
    client.scripted[second] = [-706]
    scheduler._incr_issue(time.monotonic())
    _reported(scheduler)
    # Chunk 0 is written again while its removal is in flight (as a save
    # emitted meanwhile would mark it).
    scheduler._incr_set(chunk_digest(hashes, 0), incremental_mod.WRITING)
    scheduler._incr_drain(time.monotonic())  # only chunk 1 is retried
    [(_due, _order, retry)] = scheduler._incr_queue
    assert retry.digests == [chunk_digest(hashes, 1)]
    assert scheduler._incr_state[chunk_digest(hashes, 0)] == incremental_mod.WRITING
    # The request finishes and its prefix turns cold: the pre-write keeps
    # chunk 1, withdrawing its queued retry.
    scheduler._incr_tail = 1.0
    _finish(scheduler, manager, seq)
    scheduler.build_connector_meta()
    assert scheduler.incremental_stats["removals_withdrawn"] == 1
    scheduler._incr_tick(time.monotonic() + 1000)
    assert len(client.removed) == 1
    assert scheduler.incremental_stats["removals_retried"] == 1


# --- two prefill servers on one Store: read-lease keepalive (v16) ------------


class LeaseStore:
    """One Store two schedulers share, with the master's read leases on a fake
    clock: `batch_is_exist` leases each present key for 10 s, an unforced
    remove of a leased key is refused (OBJECT_HAS_LEASE), a get of a missing
    key fails (OBJECT_NOT_FOUND)."""

    LEASE_S = 10.0

    def __init__(self, clock):
        self.clock = clock
        self.objects: set[str] = set()
        self.lease_until: dict[str, float] = {}
        self.lock = threading.Lock()
        self.removes: list[tuple[float, list[str], list[int]]] = []

    def client(self):
        store = self

        class Client:
            can_probe = True

            def exists(self, keys_):
                with store.lock:
                    now = store.clock.now
                    codes = []
                    for key in keys_:
                        present = key in store.objects
                        if present:
                            store.lease_until[key] = max(
                                store.lease_until.get(key, 0.0), now + store.LEASE_S
                            )
                        codes.append(int(present))
                    return codes

            def probe(self, keys_):
                with store.lock:
                    return [int(key in store.objects) for key in keys_]

            def remove_many(self, keys_, *, force=False):
                assert not force
                with store.lock:
                    now = store.clock.now
                    codes = []
                    for key in keys_:
                        if key not in store.objects:
                            codes.append(-704)
                        elif store.lease_until.get(key, 0.0) > now:
                            codes.append(-706)
                        else:
                            store.objects.discard(key)
                            codes.append(0)
                    store.removes.append((now, list(keys_), codes))
                    return codes

        return Client()

    def get(self, keys_):
        """A load's all-or-nothing get: 0, or OBJECT_NOT_FOUND."""
        with self.lock:
            return 0 if all(key in self.objects for key in keys_) else -704


@pytest.fixture
def fake_clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    fake = SimpleNamespace(
        monotonic=lambda: clock.now,
        perf_counter=time.perf_counter,
        sleep=time.sleep,
        time=time.time,
    )
    from atom.kv_transfer.offload.kv_store import scheduler as store_scheduler_mod
    from atom.kv_transfer.offload.mooncake_store import async_lookup

    for module in (incremental_mod, scheduler_mod, store_scheduler_mod, async_lookup):
        monkeypatch.setattr(module, "time", fake)
    return clock


def _pair(store, *, p1_mode="incremental", monkeypatch):
    """P0 and P1, each with its own HBM pool, on one Store."""
    servers = []
    monkeypatch.delenv("ATOM_STORE_INCREMENTAL_REMOVALS", raising=False)
    # The per-server removal mechanics, as the sole-server switch allows them.
    monkeypatch.setenv("ATOM_STORE_INCR_SOLE_PREFILL", "1")
    for mode in ("incremental", p1_mode):
        monkeypatch.setenv("ATOM_STORE_MODE", mode)
        scheduler, manager, _ = _scheduler(blocks=64)
        scheduler._min_load_tokens = 0
        for pool in scheduler._store_lookup._pools:
            pool.client = store.client()
        servers.append((scheduler, manager))
    return servers


def _quiet(scheduler):
    """Wait for this server's background removals and keepalive to report."""
    if not getattr(scheduler, "_incremental", False):
        return
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        in_flight = any(
            state == incremental_mod.DELETING and digest not in scheduler._incr_queued
            for digest, state in list(scheduler._incr_state.items())
        )
        removals = not in_flight or scheduler._incr_done
        busy = getattr(scheduler, "_incr_keepalive_busy", False)
        keepalive = not busy or scheduler._incr_keepalive_done
        if removals and keepalive:
            return
        time.sleep(0.002)
    raise AssertionError("background Store work did not report")


def _run_until(clock, until, *schedulers):
    while clock.now < until:
        clock.now += 1.0
        for scheduler in schedulers:
            scheduler.build_connector_meta()
            _quiet(scheduler)


def _waiting_hit(scheduler, store, tokens):
    """P1: a request whose lookup found its whole prefix in the Store, still
    waiting for KV blocks."""
    seq = Sequence(list(tokens), BLOCK, sampling_params=SamplingParams())
    store.objects.update(_keys(scheduler, seq, 0, len(tokens) // CHUNK))
    assert _completed_match(scheduler, seq) == (40, True)
    return seq


def _admit_and_load(scheduler, manager, store, seq):
    """P1 admits it: the load is dispatched and its get runs at once."""
    assert manager.allocate(seq, manager.can_allocate(seq))
    scheduler.update_state_after_alloc(seq)
    [load] = [r for r in scheduler.build_connector_meta().requests if r.load_spec]
    spec = load.load_spec
    code = store.get(
        _keys(
            scheduler,
            seq,
            spec.hbm_cached_tokens // CHUNK,
            spec.lmcache_cached_tokens // CHUNK,
        )
    )
    return load, code


def _hbm_reuse(scheduler, manager, tokens, hit):
    """P0: the same prefix is an HBM hit; its chunks' removal is queued."""
    seq = _computed(manager, tokens)
    scheduler._hit_save_floors[str(seq.id)] = hit
    seq.num_cached_tokens = hit
    scheduler.update_state_after_alloc(seq)
    return seq


def test_another_servers_waiting_hit_survives_our_removal(fake_clock, monkeypatch):
    """(a) P1 looks up a hit and waits 30 s for KV blocks; P0 HBM-hits the
    same chunks meanwhile and removes them. The keepalive keeps P1's lease, so
    P0's removal is refused until P1 loaded, and P1's get succeeds. (b) Once
    the load reported the keepalive stops and the removal lands."""
    store = LeaseStore(fake_clock)
    (p0, m0), (p1, m1) = _pair(store, monkeypatch=monkeypatch)
    tokens = list(range(48))
    waiting = _waiting_hit(p1, store, tokens)
    _hbm_reuse(p0, m0, tokens, 40)
    _run_until(fake_clock, 1030.0, p0, p1)
    load, code = _admit_and_load(p1, m1, store, waiting)
    assert code == 0, "P1's load lost its prefix to P0's removal"
    assert p1.load_finished(load.load_operation)
    # Every other round: a hold leased under _RENEW_AGE_S ago is skipped.
    assert p1.incremental_stats["lookup_keepalive_rpcs"] >= 3
    assert p1.incremental_stats["keepalive_skipped_young"] >= 3
    assert p1.incremental_stats["lookup_keepalive_keys"] > 0
    # (b) No keepalive after the load: the removals land once its lease ran out.
    _run_until(fake_clock, 1031.0, p0, p1)  # a round already sent reports
    rounds = p1.incremental_stats["lookup_keepalive_rpcs"]
    _run_until(fake_clock, 1120.0, p0, p1)
    assert p1.incremental_stats["lookup_keepalive_rpcs"] == rounds
    assert not set(_keys(p1, waiting, 0, 5)) & store.objects
    refused_then_removed = [when for when, _keys_, codes in store.removes if 0 in codes]
    assert refused_then_removed and min(refused_then_removed) > 1030.0


def test_a_cancelled_waiter_stops_renewing(fake_clock, monkeypatch):
    """(c) A waiting request that is aborted no longer holds its hit."""
    store = LeaseStore(fake_clock)
    (p0, m0), (p1, _m1) = _pair(store, monkeypatch=monkeypatch)
    tokens = list(range(48))
    waiting = _waiting_hit(p1, store, tokens)
    _hbm_reuse(p0, m0, tokens, 40)
    _run_until(fake_clock, 1009.0, p0, p1)
    assert p1._store_lookup.held_snapshot()
    p1.request_finished(waiting)
    assert not p1._store_lookup.held_snapshot()
    _run_until(fake_clock, 1010.0, p0, p1)  # a round already sent reports
    rounds = p1.incremental_stats["lookup_keepalive_rpcs"]
    _run_until(fake_clock, 1060.0, p0, p1)
    assert p1.incremental_stats["lookup_keepalive_rpcs"] == rounds
    assert not set(_keys(p1, waiting, 0, 5)) & store.objects


def test_this_server_never_removes_what_its_own_waiter_will_load(
    fake_clock, monkeypatch
):
    """Same-server guard: a chunk another request of this server holds as a
    Store hit is not removed by this server; its reader removes it after the
    load."""
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    tokens = list(range(48))
    waiting = _waiting_hit(p0, store, tokens)
    _run_until(fake_clock, 1001.0, p0)  # a keepalive round records the hold
    _hbm_reuse(p0, m0, tokens, 40)
    _run_until(fake_clock, 1040.0, p0)
    assert p0.incremental_stats["removals_held"] == 5
    assert not store.removes
    assert set(_keys(p0, waiting, 0, 5)) <= store.objects


def test_full_mode_holds_no_hit_and_renews_nothing(fake_clock, monkeypatch):
    """(d) FULL: no hit is held, no keepalive worker, no keepalive RPC."""
    store = LeaseStore(fake_clock)
    _, (p1, m1) = _pair(store, p1_mode="full", monkeypatch=monkeypatch)
    assert p1._incremental is False
    waiting = _waiting_hit(p1, store, list(range(48)))
    _run_until(fake_clock, 1030.0, p1)
    backend = p1._store_lookup
    assert backend.held_hits is None
    assert backend._keepalive_executors == {}
    _load, code = _admit_and_load(p1, m1, store, waiting)
    assert code == 0  # nobody removed anything: P0 never reused the prefix
    assert not store.removes


# --- the keepalive and the pre-load renewal stay off the scheduler (v17) -----


class SlowMasterClient(FakeClient):
    """A pool whose master takes `delay` seconds per batch_is_exist."""

    def __init__(self, delay=1.0):
        super().__init__()
        self.delay = 0.0
        self.slow = delay
        self.asked: list[int] = []

    def exists(self, asked):
        if self.delay:
            time.sleep(self.delay)
        self.asked.append(len(asked))
        return super().exists(asked)


def test_a_slow_master_does_not_hold_the_dispatch_of_loads(incremental_env):
    """(a) Pre-load renewals never block the scheduler: four loads whose hits
    need renewing dispatch in one step, not in 4 x 1 s; their keys are renewed
    in one batch on a worker."""
    scheduler, manager, _ = _scheduler(blocks=128)
    scheduler._min_load_tokens = 0
    [pool] = scheduler._store_lookup._pools
    client = pool.client = SlowMasterClient(delay=1.0)
    seqs = []
    for index in range(4):
        tokens = list(range(index * 1000, index * 1000 + 48))
        seq = Sequence(tokens, BLOCK, sampling_params=SamplingParams())
        client.objects.update(_keys(scheduler, seq, 0, 6))
        assert _completed_match(scheduler, seq) == (40, True)
        seqs.append(seq)
    backend = scheduler._store_lookup
    with backend._held_lock:  # their lookups' leases are old by now
        for sid, entry in backend.held_hits.items():
            backend.held_hits[sid] = (*entry[:3], 0.0)
    for sid in list(scheduler._looked_up_at):  # and so are the lookups
        scheduler._looked_up_at[sid] = 0.0
    client.delay = client.slow
    scheduler._incr_next_keepalive = float("inf")  # isolate the pre-load path
    # The admission lease (`_incr_admit_lease`) of the first is slow: the
    # others are not leased on this thread, they go with the pre-load batch.
    admitted = time.monotonic()
    for seq in seqs:
        assert manager.allocate(seq, manager.can_allocate(seq))
        scheduler.update_state_after_alloc(seq)
    assert time.monotonic() - admitted < 1.5
    assert scheduler.incremental_stats["admit_leases"] == 1
    assert scheduler.incremental_stats["admit_lease_deferred"] == 3
    asked_before = len(client.asked)
    started = time.monotonic()
    meta = scheduler.build_connector_meta()
    elapsed = time.monotonic() - started
    assert len([r for r in meta.requests if r.load_spec]) == 4
    assert elapsed < 0.5, f"dispatch took {elapsed:.2f}s"
    deadline = time.monotonic() + 5
    while not scheduler._incr_preload_done and time.monotonic() < deadline:
        time.sleep(0.01)
    scheduler.build_connector_meta()
    assert len(client.asked) == asked_before + 1  # one batch for all four
    assert client.asked[-1] == 3 * 5
    stats = scheduler.incremental_stats
    assert stats["loads_dispatched"] == 4
    assert stats["preload_renew_rpcs"] == 1 and stats["preload_renew_keys"] == 15
    assert scheduler._incr_window["preload_renew_n"] == 1
    assert scheduler._incr_window["preload_renew_ms_max"] >= 900


def test_keepalive_renews_only_old_holds_of_the_nearest_waiters(
    fake_clock, monkeypatch
):
    """(b) A round renews the holds of the earliest waiters whose chunks fit
    the keepalive bound (here two of 5 chunks each) and whose keys were leased
    `_RENEW_AGE_S` or more ago, and loads in flight."""
    store = LeaseStore(fake_clock)
    (p0, _m0), _ = _pair(store, monkeypatch=monkeypatch)
    p0._incr_keepalive_chunks = 10
    waiters = [
        _waiting_hit(p0, store, list(range(i * 1000, i * 1000 + 48))) for i in range(4)
    ]
    rounds = []
    backend = p0._store_lookup

    def capture(ranges, done):
        rounds.append([(seq.id, start, end) for seq, start, end in ranges])
        done(1, 0, 0.0)
        return True

    monkeypatch.setattr(backend, "keepalive_async", capture)
    p0._incr_keepalive(1001.0)  # every hold was leased by its lookup at 1000
    assert rounds == []
    assert p0.incremental_stats["keepalive_skipped_young"] == 2
    assert p0.incremental_stats["keepalive_skipped_far"] == 2
    p0._incr_keepalive(1006.0)
    assert rounds == [[(waiters[0].id, 0, 40), (waiters[1].id, 0, 40)]]
    p0._incr_keepalive(1010.0)  # leased at 1006: young again
    assert len(rounds) == 1
    p0._incr_keepalive(1014.0)
    assert len(rounds) == 2
    # The nearest waiter goes: the next one comes into the near set.
    p0.request_finished(waiters[0])
    p0._incr_keepalive(1018.0)
    assert rounds[-1] == [(waiters[2].id, 0, 40)]
    assert p0.incremental_stats["keepalive_skipped_far"] == 2 + 2 + 2 + 2 + 1


# --- the Store hit counted from the HBM floor (coord_design 6.1, 6.3, 6.9) ----


def _floor_case(store_chunks, *, hbm_tokens=16, prompt=64):
    """A Store holding `store_chunks` of a `prompt`-token prompt, and HBM
    holding its first `hbm_tokens` (a finished request's cached blocks)."""
    scheduler, manager, [client] = _scheduler(blocks=128)
    scheduler._min_load_tokens = 0
    if hbm_tokens:
        manager.deallocate(_computed(manager, range(hbm_tokens)))
    seq = Sequence(list(range(prompt)), BLOCK, sampling_params=SamplingParams())
    for index in store_chunks:
        client.objects.update(_keys(scheduler, seq, index, index + 1))
    return scheduler, manager, client, seq


def _admit(scheduler, manager, seq, hit=None):
    hit = manager.can_allocate(seq) if hit is None else hit
    assert manager.allocate(seq, hit)
    scheduler.update_state_after_alloc(seq)
    return scheduler._load_specs.get(str(seq.id))


@pytest.mark.parametrize("removals", ["1", "0"])
def test_a_suffix_above_a_deleted_chunk_loads_from_the_hbm_floor(
    incremental_env, monkeypatch, removals
):
    """Chunk 1 was removed (this server held it in HBM); chunks 2-6 are
    retained. The HBM floor (16 tokens) covers the hole, so the run from the
    floor loads [16, 56); counted from chunk 0 the hit would end at 8."""
    monkeypatch.setenv("ATOM_STORE_INCREMENTAL_REMOVALS", removals)
    scheduler, manager, _client, seq = _floor_case([0, 2, 3, 4, 5, 6])
    assert _completed_match(scheduler, seq) == (56, True)
    spec = _admit(scheduler, manager, seq)
    assert seq.num_cached_tokens == 16 and spec.lmcache_cached_tokens == 56
    assert scheduler.should_park_for_load_after_alloc(seq)
    [load] = [r for r in scheduler.build_connector_meta().requests if r.load_spec]
    assert load.load_spec.hbm_cached_tokens == 16
    assert len(load.chunk_hashes) == 7 * keys.DIGEST_BYTES
    # The save floor is the first absent chunk from 0 (8), not the hit: the
    # hole this request holds in HBM is put again by its own record. With
    # removals on, its HBM reuse also removes chunk 0, so it starts at 0.
    assert scheduler._save_tracker[str(seq.id)][1] == (0 if removals == "1" else 8)


def test_the_run_stops_at_a_hole_above_the_floor(incremental_env):
    scheduler, manager, _client, seq = _floor_case([0, 1, 2, 3, 5, 6])
    assert _completed_match(scheduler, seq) == (32, True)
    spec = _admit(scheduler, manager, seq)
    assert spec.lmcache_cached_tokens == 32  # never past the hole at chunk 4


def test_a_lowered_hbm_hit_recounts_the_run_from_the_lower_floor(incremental_env):
    """The walk saw 16 HBM tokens; admission claims only 8 (a gate lowered
    it). From chunk 1, absent, the Store adds nothing: no load, no park."""
    scheduler, manager, _client, seq = _floor_case([0, 2, 3, 4, 5, 6])
    assert _completed_match(scheduler, seq) == (56, True)
    spec = _admit(scheduler, manager, seq, hit=2)  # 2 blocks = 8 tokens
    assert spec.lmcache_cached_tokens == 8
    assert scheduler.incremental_stats["run_shortened_at_admission"] == 1
    assert not scheduler.should_park_for_load_after_alloc(seq)


def test_the_draft_gate_cuts_the_run(incremental_env):
    """A chunk in the draft read window whose draft object some draft rank
    lacks is not present: the run stops there."""
    scheduler, _manager, _client, _seq = _floor_case([])
    backend = scheduler._store_lookup
    present = incremental_mod.PRESENT
    absent = incremental_mod.ABSENT
    # 4 chunks, world 1; draft window chunks 2-3, two draft ranks (rank-major).
    merged = [1, 1, 1, 1] + [1, 1, 1, 0]
    assert backend._presence_of(merged, 4, range(2, 4)) == bytes(
        [present, present, present, absent]
    )
    assert backend._presence_of([1, 1, 1, 1, 1, None], 4, range(2, 4))[3] == (
        incremental_mod.UNKNOWN
    )
    vector = backend._presence_of(merged, 4, range(2, 4))
    assert scheduler._run_from(vector, 1) == 3
    assert scheduler._run_from(vector, 3) == 3


def test_a_chunk_without_its_draft_rows_is_not_held(incremental_env):
    """Removal on HBM reuse skips a chunk whose blocks lack their draft rows:
    its Store copy (with the draft objects) is the only complete one."""
    scheduler, manager, _ = _scheduler()
    scheduler._draft_window = object()  # a draft read window is configured
    seq = _computed(manager, range(48))
    table = list(seq.block_table)
    manager.kv.block(table[1]).draft_rows_missing = True  # chunk 0
    sid = str(seq.id)
    scheduler._hit_save_floors[sid] = 40
    seq.num_cached_tokens = 40
    scheduler.update_state_after_alloc(seq)
    [(_due, _order, removal)] = scheduler._incr_queue
    hashes = prompt_chunk_hashes(seq, CHUNK)
    assert removal.digests == [chunk_digest(hashes, i) for i in range(1, 5)]
    assert scheduler._save_tracker[sid][1] == 8


def test_lookups_probe_and_lease_only_the_run_they_load(fake_clock, monkeypatch):
    """The lookup asks every key without a lease; the run the load reads,
    [floor, end), is leased once the floor is known, nothing else."""
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    m0.deallocate(_computed(m0, range(16)))
    seq = Sequence(list(range(64)), BLOCK, sampling_params=SamplingParams())
    for index in (0, 2, 3, 4, 6):
        store.objects.update(_keys(p0, seq, index, index + 1))
    assert _completed_match(p0, seq) == (40, True)
    assert store.lease_until == {}  # probed, not leased
    p0.build_connector_meta()
    _quiet(p0)
    deadline = time.monotonic() + 5
    while not p0._incr_preload_done and time.monotonic() < deadline:
        time.sleep(0.005)
    assert set(store.lease_until) == set(_keys(p0, seq, 2, 5))
    assert p0.incremental_stats["run_leases"] == 1
    assert p0.incremental_stats["lookup_stranded_chunks"] == 1  # chunk 6


def test_this_server_never_removes_the_run_its_waiter_will_load(
    fake_clock, monkeypatch
):
    """The guard covers the waiter's run from its floor, [16, 56): another
    request's HBM reuse removes chunks 0-1 (below that floor) only."""
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    m0.deallocate(_computed(m0, range(16)))
    waiter = Sequence(list(range(64)), BLOCK, sampling_params=SamplingParams())
    store.objects.update(_keys(p0, waiter, 0, 7))
    assert _completed_match(p0, waiter) == (56, True)
    _run_until(fake_clock, 1001.0, p0)  # a keepalive round records the hold
    _hbm_reuse(p0, m0, list(range(64)), 56)
    assert p0.incremental_stats["removals_held"] == 5
    [(_due, _order, removal)] = p0._incr_queue
    hashes = prompt_chunk_hashes(waiter, CHUNK)
    assert removal.digests == [chunk_digest(hashes, i) for i in range(2)]


@pytest.mark.parametrize("mode", ["incremental", "full"])
def test_coevict_is_forced_off_in_incremental_only(monkeypatch, mode):
    monkeypatch.setenv("ATOM_STORE_MODE", mode)
    monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", "1")
    scheduler = MooncakeStoreOffloadScheduler(_config())
    assert scheduler._store_lookup._coevict is (mode == "full")


# --- a far waiter's run is leased again before its load (v18jb -704) --------


def _master_evicts_unleased(store, keys_):
    """The master under pressure: every one of `keys_` without a live lease goes."""
    with store.lock:
        now = store.clock.now
        for key in keys_:
            if store.lease_until.get(key, 0.0) <= now:
                store.objects.discard(key)


def test_a_far_waiters_run_is_leased_before_dispatch_and_cut_at_a_loss(
    fake_clock, monkeypatch
):
    """A waiter past the keepalive's near set holds no lease while it waits.
    (a) The master evicts its tail meanwhile: the admission leases what is
    left on the scheduler thread and the load reads that prefix (before: the
    whole run, and the get failed OBJECT_NOT_FOUND). (b) What it leased
    survives an eviction between the dispatch and the get."""
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    p0._incr_keepalive_chunks = 0
    seq = _waiting_hit(p0, store, list(range(48)))
    _run_until(fake_clock, 1030.0, p0)
    assert p0.incremental_stats["keepalive_skipped_far"] > 0
    _master_evicts_unleased(store, _keys(p0, seq, 3, 5))
    assert manager_admits(m0, seq)
    p0.update_state_after_alloc(seq)
    _master_evicts_unleased(store, _keys(p0, seq, 0, 5))  # (b)
    [load] = [r for r in p0.build_connector_meta().requests if r.load_spec]
    spec = load.load_spec
    first, last = spec.hbm_cached_tokens // CHUNK, spec.lmcache_cached_tokens // CHUNK
    assert store.get(_keys(p0, seq, first, last)) == 0
    assert (first, last) == (0, 3)
    assert p0.incremental_stats["admit_leases"] == 1
    assert p0.incremental_stats["run_shortened_at_dispatch"] == 1


def test_a_young_hold_is_not_leased_again_at_admission(fake_clock, monkeypatch):
    """A hold leased under `_RENEW_AGE_S` ago (a near waiter, a fresh lookup)
    costs the admission no RPC."""
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    seq = _waiting_hit(p0, store, list(range(48)))
    calls = []
    monkeypatch.setattr(
        p0._store_lookup, "lease_run", lambda *a: calls.append(a) or None
    )
    assert manager_admits(m0, seq)
    p0.update_state_after_alloc(seq)
    assert calls == []


def test_admission_leases_are_bounded_per_step(fake_clock, monkeypatch):
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    p0._incr_keepalive_chunks = 0
    limit = incremental_mod._ADMIT_LEASES_PER_STEP
    seqs = [
        _waiting_hit(p0, store, list(range(i * 1000, i * 1000 + 48)))
        for i in range(limit + 1)
    ]
    fake_clock.now += 30.0
    for seq in seqs:
        assert manager_admits(m0, seq)
        p0.update_state_after_alloc(seq)
    assert p0.incremental_stats["admit_leases"] == limit
    assert p0.incremental_stats["admit_lease_deferred"] == 1


def manager_admits(manager, seq) -> bool:
    return bool(manager.allocate(seq, manager.can_allocate(seq)))


@pytest.mark.parametrize("fix", ["0", "1"])
def test_keepalive_covers_every_waiter_that_fits_its_chunk_bound(
    fake_clock, monkeypatch, fix
):
    """Not a fixed count of waiters: all 60 here (5 chunks each, 300 in all)
    fit the default bound and are renewed. Under a bound of 52 chunks the
    first ten fit, by arrival; the other 50 and their 250 chunks are counted
    unprotected. With ATOM_STORE_INCR_LEASE_FIX the eleventh has the head of
    its run (2 chunks) leased, and 248 chunks are left out."""
    monkeypatch.setenv("ATOM_STORE_INCR_LEASE_FIX", fix)
    store = LeaseStore(fake_clock)
    (p0, _m0), _ = _pair(store, monkeypatch=monkeypatch)
    waiters = [
        _waiting_hit(p0, store, list(range(i * 1000, i * 1000 + 48))) for i in range(60)
    ]
    rounds = []

    def capture(ranges, done):
        rounds.append([seq.id for seq, _start, _end in ranges])
        done(1, 0, 0.0)
        return True

    monkeypatch.setattr(p0._store_lookup, "keepalive_async", capture)
    p0._incr_keepalive(1006.0)
    assert sorted(rounds[-1]) == sorted(seq.id for seq in waiters)
    assert p0.incremental_stats["keepalive_skipped_far"] == 0
    p0._incr_keepalive_chunks = 52
    p0._incr_keepalive(1012.0)
    near = 10 + int(fix)
    assert rounds[-1] == [seq.id for seq in waiters[:near]]
    assert p0.incremental_stats["keepalive_skipped_far"] == 50
    assert p0.incremental_stats["keepalive_unprotected_chunks"] == 250 - 2 * int(fix)
    assert p0._incr_protected == (near, 250 - 2 * int(fix))


def test_the_pin_cap_follows_its_setting(incremental_env, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_INCR_PIN_PCT", "20")
    scheduler, manager, _ = _scheduler(blocks=100)
    assert scheduler._incr_pin_cap() == math.ceil(manager.kv.num_usable_blocks * 0.2)


# --- -704: head-first leases, a rate-driven budget, the prefix still there ---


@pytest.fixture
def lease_fix(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_INCR_LEASE_FIX", "1")


def _hit_of(scheduler, store, tokens):
    """A waiting request whose lookup found its whole prefix in the Store."""
    seq = Sequence(list(tokens), BLOCK, sampling_params=SamplingParams())
    hit = (len(tokens) - 1) // CHUNK * CHUNK
    store.objects.update(_keys(scheduler, seq, 0, hit // CHUNK))
    assert _completed_match(scheduler, seq) == (hit, True)
    return seq


def test_a_queue_deeper_than_the_bound_keeps_its_head_leased(
    fake_clock, monkeypatch, lease_fix
):
    """The head waiter's run (15 chunks) is longer than the bound (10): it has
    the head of its run leased, not nothing while two later, smaller waiters
    take the bound (first fit). The master then evicts every unleased chunk;
    admitted, the head loads the 10 chunks its leases kept."""
    store = LeaseStore(fake_clock)
    (p0, _m0), _ = _pair(store, monkeypatch=monkeypatch)
    p0._incr_keepalive_chunks = 10
    head = _hit_of(p0, store, range(128))
    for i in (1, 2):
        _hit_of(p0, store, range(i * 1000, i * 1000 + 48))
    rounds = []

    def capture(ranges, done):
        rounds.append([(seq.id, start, end) for seq, start, end in ranges])
        done(1, 0, 0.0)
        return True

    monkeypatch.setattr(p0._store_lookup, "keepalive_async", capture)
    p0._incr_keepalive(1006.0)
    assert rounds == [[(head.id, 0, 10 * CHUNK)]]
    assert p0._incr_protected == (1, 5 + 5 + 5)
    # The leases themselves, through the real keepalive.
    store2 = LeaseStore(fake_clock)
    (p1, m1), _ = _pair(store2, monkeypatch=monkeypatch)
    p1._incr_keepalive_chunks = 10
    head = _hit_of(p1, store2, range(128))
    for i in (1, 2):
        _hit_of(p1, store2, range(i * 1000, i * 1000 + 48))
    _run_until(fake_clock, fake_clock.now + 30.0, p1)
    _master_evicts_unleased(store2, list(store2.objects))
    # Only the head's leased head is left (first fit kept the two behind).
    assert store2.objects == set(_keys(p1, head, 0, 10))
    assert manager_admits(m1, head)
    p1.update_state_after_alloc(head)
    [load] = [r for r in p1.build_connector_meta().requests if r.load_spec]
    spec = load.load_spec
    first, last = spec.hbm_cached_tokens // CHUNK, spec.lmcache_cached_tokens // CHUNK
    assert (first, last) == (0, 10)
    assert store2.get(_keys(p1, head, first, last)) == 0


def test_the_lease_budget_follows_the_rates_and_its_cap(
    fake_clock, monkeypatch, lease_fix
):
    """Admission rate x Store turnover (capacity / put rate), within
    [floor, ATOM_STORE_LEASE_CAP_FRAC x capacity]; without a capacity, the
    fixed bound. The rates are the chunks loads dispatched and puts confirmed."""
    monkeypatch.setenv("ATOM_STORE_CAPACITY_CHUNKS", "1000000")
    monkeypatch.setenv("ATOM_STORE_LEASE_CAP_FRAC", "0.25")
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    assert p0._incr_lease_cap == 250000
    now = 1000.0
    assert p0._incr_lease_budget(now) == 250000  # nothing measured: the cap
    p0._incr_admitted += 100 * 30
    p0._incr_put += 1000 * 30
    # 100 chunks/s admitted x (1e6 / 1000 chunks/s put) = 100000.
    assert p0._incr_lease_budget(now + 30) == 100000
    p0._incr_admitted += 10000 * 30
    p0._incr_put += 1000 * 30
    assert p0._incr_lease_budget(now + 60) == 250000  # capped
    p0._incr_put += 10**7 * 60
    p0._incr_admitted += 60
    assert p0._incr_lease_budget(now + 120) == incremental_mod._LEASE_BUDGET_FLOOR
    # The keepalive spends it, and the rates come from the real paths.
    seq = _hit_of(p0, store, range(48))
    admitted = p0._incr_admitted
    _admit_and_load(p0, m0, store, seq)
    assert p0._incr_admitted == admitted + 5
    put = p0._incr_put
    p0._incr_writes[SaveOperationId(seq.id, 999)] = ([b"a", b"b"], 0.0)
    p0._incr_write_done(SaveOperationId(seq.id, 999), True)
    assert p0._incr_put == put + 2
    monkeypatch.setenv("ATOM_STORE_CAPACITY_CHUNKS", "0")
    (p2, _m2), _ = _pair(LeaseStore(fake_clock), monkeypatch=monkeypatch)
    assert p2._incr_lease_budget(now) == p2._incr_keepalive_chunks == 16384
    monkeypatch.setenv("ATOM_STORE_LEASE_CAP_FRAC", "1.5")
    with pytest.raises(ValueError, match="ATOM_STORE_LEASE_CAP_FRAC"):
        _pair(LeaseStore(fake_clock), monkeypatch=monkeypatch)


def test_a_stale_hit_at_admission_keeps_the_prefix_still_there(
    fake_clock, monkeypatch, lease_fix
):
    """A remembered hit whose leases ran out is leased again when admission
    asks for it, before the allocation, and cut where the Store lost a chunk:
    the request is admitted against (and joins any hybrid state at) the run
    still there, not the stale one (before: 40, then a failed get)."""
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    p0._incr_keepalive_chunks = 0
    seq = _hit_of(p0, store, range(48))
    _run_until(fake_clock, 1030.0, p0)
    _master_evicts_unleased(store, _keys(p0, seq, 3, 5))
    p0.build_connector_meta()  # a new step
    assert p0.get_num_new_matched_tokens(seq) == (24, True)
    assert p0.incremental_stats["run_shortened_at_match"] == 1
    assert p0.get_num_new_matched_tokens(seq) == (24, True)  # remembered so
    _master_evicts_unleased(store, list(store.objects))  # leased: kept
    assert manager_admits(m0, seq)
    p0.update_state_after_alloc(seq)
    [load] = [r for r in p0.build_connector_meta().requests if r.load_spec]
    assert load.load_spec.lmcache_cached_tokens == 24
    assert store.get(_keys(p0, seq, 0, 3)) == 0


def _dispatch(scheduler, manager, seq):
    assert manager_admits(manager, seq)
    scheduler.update_state_after_alloc(seq)
    [load] = [r for r in scheduler.build_connector_meta().requests if r.load_spec]
    return load


def _failed(scheduler, load):
    return scheduler.process_completions(
        KVConnectorOutput(failed_loading={load.load_operation})
    )


def test_a_failed_load_loads_the_prefix_still_there_once(
    fake_clock, monkeypatch, lease_fix
):
    """The get fails OBJECT_NOT_FOUND (chunks 3-4 evicted after the dispatch):
    the engine is not told; the run left is leased and loaded with the next
    step into the same blocks. A second failure, or a load with a hybrid state
    joint, is reported as before (a full prefill)."""
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    seq = _hit_of(p0, store, range(48))
    load = _dispatch(p0, m0, seq)
    assert load.load_spec.lmcache_cached_tokens == 40
    store.objects.difference_update(_keys(p0, seq, 3, 5))
    assert store.get(_keys(p0, seq, 0, 5)) == -704
    assert _failed(p0, load).failed_loading == set()
    [again] = [r for r in p0.build_connector_meta().requests if r.load_spec]
    assert again.load_operation != load.load_operation
    assert (
        again.load_spec.hbm_cached_tokens,
        again.load_spec.lmcache_cached_tokens,
    ) == (
        0,
        24,
    )
    assert seq.offload_loaded_tokens == 24
    assert store.get(_keys(p0, seq, 0, 3)) == 0
    assert p0.incremental_stats["load_retries"] == 1
    assert p0.incremental_stats["load_retry_chunks"] == 3
    done = p0.process_completions(
        KVConnectorOutput(finished_loading={again.load_operation})
    )
    assert done.finished_loading == {seq.id}
    # Once: the retry's own failure goes to the engine.
    other = _hit_of(p0, store, range(5000, 5048))
    load = _dispatch(p0, m0, other)
    store.objects.difference_update(_keys(p0, other, 4, 5))
    assert _failed(p0, load).failed_loading == set()
    [again] = [r for r in p0.build_connector_meta().requests if r.load_spec]
    assert again.load_spec.lmcache_cached_tokens == 32
    assert _failed(p0, again).failed_loading == {other.id}
    assert p0._repeat_load_suppressed(other, str(other.id))
    # A hybrid state joint keeps its end: no retry.
    joint = _hit_of(p0, store, range(7000, 7048))
    load = _dispatch(p0, m0, joint)
    joint.offload_joint.load_hash = 7
    assert _failed(p0, load).failed_loading == {joint.id}
    assert p0.incremental_stats["load_retry_skipped_joint"] == 1


def test_a_failed_load_is_not_retried_with_the_switch_off_or_outside_completions(
    fake_clock, monkeypatch, lease_fix
):
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    seq = _hit_of(p0, store, range(48))
    load = _dispatch(p0, m0, seq)
    store.objects.difference_update(_keys(p0, seq, 3, 5))
    assert p0.load_failed(load.load_operation)  # the vLLM plugin's path
    monkeypatch.setenv("ATOM_STORE_INCR_LOAD_RETRY", "0")
    (p1, m1), _ = _pair(store, monkeypatch=monkeypatch)
    seq = _hit_of(p1, store, range(3000, 3048))
    load = _dispatch(p1, m1, seq)
    store.objects.difference_update(_keys(p1, seq, 3, 5))
    assert _failed(p1, load).failed_loading == {seq.id}


def test_without_the_lease_fix_nothing_of_it_acts(fake_clock, monkeypatch):
    """ATOM_STORE_INCR_LEASE_FIX=0 (default): no lease at the match, the
    fixed bound whatever the capacity, and a failed load goes to the engine."""
    monkeypatch.delenv("ATOM_STORE_INCR_LEASE_FIX", raising=False)
    monkeypatch.setenv("ATOM_STORE_CAPACITY_CHUNKS", "1000000")
    store = LeaseStore(fake_clock)
    (p0, m0), _ = _pair(store, monkeypatch=monkeypatch)
    assert p0._incr_lease_budget(1000.0) == p0._incr_keepalive_chunks
    p0._incr_keepalive_chunks = 0
    seq = _hit_of(p0, store, range(48))
    _run_until(fake_clock, 1030.0, p0)
    _master_evicts_unleased(store, _keys(p0, seq, 3, 5))
    p0.build_connector_meta()
    assert p0.get_num_new_matched_tokens(seq) == (40, True)
    assert p0.incremental_stats["match_leases"] == 0
    other = _hit_of(p0, store, range(3000, 3048))
    load = _dispatch(p0, m0, other)
    store.objects.difference_update(_keys(p0, other, 3, 5))
    assert _failed(p0, load).failed_loading == {other.id}
    assert p0.incremental_stats["load_retries"] == 0


# --- ATOM_STORE_FLOOR_PROBE: no key below the HBM floor ------------------------


class RecordingClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.asked: list[str] = []

    def exists(self, asked):
        self.asked += list(asked)
        return super().exists(asked)

    probe = exists


@pytest.mark.parametrize("mode", ["incremental", "full"])
def test_the_floor_probe_asks_no_key_below_the_hbm_floor(monkeypatch, mode):
    """HBM holds the first 16 tokens (chunks 0-1): the lookup asks chunks
    2-6 only, the hit is the floor plus the run from it, and the load reads
    from the floor."""
    monkeypatch.setenv("ATOM_STORE_MODE", mode)
    monkeypatch.setenv("ATOM_STORE_FLOOR_PROBE", "1")
    monkeypatch.setattr(incremental_mod, "_CHECK_INTERVAL_S", 0.0)
    scheduler, manager, [_] = _scheduler(blocks=128)
    client = RecordingClient()
    scheduler._store_lookup._pools[0].client = client
    scheduler._min_load_tokens = 0
    manager.deallocate(_computed(manager, range(16)))
    seq = Sequence(list(range(64)), BLOCK, sampling_params=SamplingParams())
    client.objects.update(_keys(scheduler, seq, 2, 7))  # nothing below the floor
    assert _completed_match(scheduler, seq) == (56, True)
    below = set(_keys(scheduler, seq, 0, 2))
    assert client.asked and not below & set(client.asked)
    spec = _admit(scheduler, manager, seq)
    assert seq.num_cached_tokens == 16 and spec.lmcache_cached_tokens == 56
    [load] = [r for r in scheduler.build_connector_meta().requests if r.load_spec]
    assert load.load_spec.hbm_cached_tokens == 16
    assert not below & set(client.asked)
    assert scheduler._store_lookup.floor_probe_skipped_chunks == 2


def test_without_the_floor_probe_the_lookup_asks_from_chunk_0(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_MODE", "full")
    monkeypatch.delenv("ATOM_STORE_FLOOR_PROBE", raising=False)
    scheduler, manager, [_] = _scheduler(blocks=128)
    client = RecordingClient()
    scheduler._store_lookup._pools[0].client = client
    scheduler._min_load_tokens = 0
    manager.deallocate(_computed(manager, range(16)))
    seq = Sequence(list(range(64)), BLOCK, sampling_params=SamplingParams())
    client.objects.update(_keys(scheduler, seq, 0, 7))
    assert _completed_match(scheduler, seq) == (56, True)
    assert set(_keys(scheduler, seq, 0, 2)) <= set(client.asked)


def test_a_floor_lowered_below_the_probe_is_counted_and_not_loaded(
    incremental_env, monkeypatch
):
    """HBM loses the prefix between the lookup and admission: the chunks
    below the probed floor were never asked, so nothing is loaded there."""
    monkeypatch.setenv("ATOM_STORE_FLOOR_PROBE", "1")
    scheduler, manager, [_] = _scheduler(blocks=128)
    client = RecordingClient()
    scheduler._store_lookup._pools[0].client = client
    scheduler._min_load_tokens = 0
    cached = _computed(manager, range(16))
    manager.deallocate(cached)
    seq = Sequence(list(range(64)), BLOCK, sampling_params=SamplingParams())
    client.objects.update(_keys(scheduler, seq, 0, 7))
    assert _completed_match(scheduler, seq) == (56, True)
    seq._store_probe_floor = 16
    assert manager.allocate(seq, 0)  # admission without the HBM hit
    scheduler.update_state_after_alloc(seq)
    assert scheduler.incremental_stats["floor_below_probe"] == 1
    assert scheduler.incremental_stats["floor_below_probe_chunks"] == 2
    spec = scheduler._load_specs.get(str(seq.id))
    assert spec is None or spec.lmcache_cached_tokens == 0


def test_the_interim_first_gap_truncation_is_counted(incremental_env):
    """INTERIM no-hole policy: chunk 3 is missing, chunks 4-6 are stranded
    past it; the load stops at 3 and [24, 56) is recomputed."""
    scheduler, manager, _client, seq = _floor_case([0, 1, 2, 4, 5, 6], hbm_tokens=0)
    assert _completed_match(scheduler, seq)[0] == 24
    spec = _admit(scheduler, manager, seq)
    assert spec.lmcache_cached_tokens == 24
    stats = scheduler.incremental_stats
    assert stats["gap_truncations"] == 1
    assert stats["gap_stranded_chunks"] == 3
    assert stats["gap_recomputed_tokens"] == 56 - 24


# --- ATOM_STORE_SHARED_LEASES: verified renewal, one budget ---------------------


def test_lease_grants_take_loads_first_then_waiters_in_turn():
    from atom.kv_transfer.offload.mooncake_store.coordinator import lease_grants

    demands = {"p0": (10, [5, 5, 5]), "p1": (0, [8, 8])}
    # 10 loads; then p0 5, p1 8, p0 5, p1 the last 2 (its run's head).
    assert lease_grants(demands, 30) == {"p0": 20, "p1": 10}
    assert lease_grants(demands, 5) == {"p0": 10, "p1": 0}  # loads past it
    assert lease_grants(demands, 1000) == {"p0": 25, "p1": 16}


@pytest.fixture
def shared_leases(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_SHARED_LEASES", "1")
    monkeypatch.setenv("ATOM_STORE_CAPACITY_CHUNKS", "40")  # 0.35: 14 chunks
    monkeypatch.delenv("ATOM_STORE_INCR_LEASE_FIX", raising=False)


def _verified_rounds(scheduler, monkeypatch):
    rounds = []
    backend = scheduler._store_lookup
    real = backend._keepalive_verified

    def capture(ranges, done):
        rounds.append([(sid, start, end) for sid, _seq, start, end in ranges])
        real(ranges, done)
        return True

    monkeypatch.setattr(backend, "keepalive_verified_async", capture)
    return rounds


def test_verified_renewal_moves_the_deadline_only_on_success(
    fake_clock, monkeypatch, shared_leases
):
    """Without a coordinator half the shared budget (7 chunks): the first
    waiter (5 chunks) whole, the next one's head (2). Renewed and all
    present: its deadline moves to the renewal's start. A chunk answered
    absent cuts the hold there; one nobody answered moves nothing."""
    store = LeaseStore(fake_clock)
    (p0, _m0), _ = _pair(store, monkeypatch=monkeypatch)
    assert p0._incr_shared and p0._incr_global_budget == 14
    first = _hit_of(p0, store, range(48))
    second = _hit_of(p0, store, range(1000, 1048))
    rounds = _verified_rounds(p0, monkeypatch)
    fake_clock.now = 1006.0
    p0._incr_keepalive(1006.0)
    assert rounds[-1] == [(str(first.id), 0, 40), (str(second.id), 0, 16)]
    p0._incr_keepalive(1006.0)  # drains the answers
    held = {
        sid: (hit, leased)
        for sid, _q, hit, _h, leased in p0._store_lookup.held_snapshot()
    }
    assert held[str(first.id)][1] == 1006.0  # the renewal's start
    assert held[str(second.id)][1] < 1006.0  # only its head: no deadline
    # Chunk 2 of the first one is gone: its hold is cut to [0, 16).
    store.objects.difference_update(_keys(p0, first, 2, 3))
    fake_clock.now = 1012.0
    p0._incr_keepalive(1012.0)
    p0._incr_keepalive(1012.0)
    held = {sid: hit for sid, _q, hit, _h, _l in p0._store_lookup.held_snapshot()}
    assert held[str(first.id)] == 16
    assert p0.incremental_stats["renew_absent"] == 1
    assert p0.incremental_stats["renew_cut_chunks"] == 3
    # No pool answers: nothing moves, nothing is cut.
    before = {s: l for s, _q, _h, _a, l in p0._store_lookup.held_snapshot()}
    monkeypatch.setattr(p0._store_lookup, "_ask", lambda keys, method="exists": None)
    fake_clock.now = 1020.0
    p0._incr_keepalive(1020.0)
    p0._incr_keepalive(1020.0)
    after = {s: (h, l) for s, _q, h, _a, l in p0._store_lookup.held_snapshot()}
    assert {s: l for s, (_h, l) in after.items()} == before
    assert after[str(first.id)][0] == 16
    assert p0.incremental_stats["renew_unknown"] >= 1


# --- ATOM_STORE_SHARED_LEASES in full mode -------------------------------------


def _full_server(store, monkeypatch, *, on=True):
    monkeypatch.setenv("ATOM_STORE_MODE", "full")
    if on:
        monkeypatch.setenv("ATOM_STORE_SHARED_LEASES", "1")
        monkeypatch.setenv("ATOM_STORE_CAPACITY_CHUNKS", "40")  # 14 shared, 7 a P
    else:
        monkeypatch.delenv("ATOM_STORE_SHARED_LEASES", raising=False)
    scheduler, manager, _ = _scheduler(blocks=64)
    scheduler._min_load_tokens = 0
    for pool in scheduler._store_lookup._pools:
        pool.client = store.client()
    return scheduler, manager


def test_full_mode_waiter_leases_renew_cut_and_respect_the_budget(
    fake_clock, monkeypatch
):
    store = LeaseStore(fake_clock)
    p0, _m0 = _full_server(store, monkeypatch)
    assert p0._waiter_leases and not p0._incremental
    first = _hit_of(p0, store, range(48))
    second = _hit_of(p0, store, range(1000, 1048))
    held = {sid for sid, *_ in p0._store_lookup.held_snapshot()}
    assert held == {str(first.id), str(second.id)}
    rounds = _verified_rounds(p0, monkeypatch)
    # Past the lookup's 10 s lease: renewed, head first, within 7 chunks.
    for now in (1006.0, 1012.0):
        fake_clock.now = now
        p0.build_connector_meta()
        p0.build_connector_meta()  # drains the answers
    assert rounds[-1] == [(str(first.id), 0, 40), (str(second.id), 0, 16)]
    _master_evicts_unleased(store, list(store.objects))
    assert store.get(_keys(p0, first, 0, 5)) == 0  # leased: kept
    assert store.get(_keys(p0, second, 0, 2)) == 0  # its head
    assert store.get(_keys(p0, second, 2, 5)) == -704  # past the budget
    # An absent chunk cuts the hold.
    store.objects.difference_update(_keys(p0, first, 3, 4))
    fake_clock.now = 1018.0
    p0.build_connector_meta()
    p0.build_connector_meta()
    hits = {sid: hit for sid, _q, hit, _h, _l in p0._store_lookup.held_snapshot()}
    assert hits[str(first.id)] == 24
    assert p0.incremental_stats["renew_cut_chunks"] == 2


def test_full_mode_waiter_holds_end_at_load_finish_and_abort(fake_clock, monkeypatch):
    store = LeaseStore(fake_clock)
    p0, m0 = _full_server(store, monkeypatch)
    loaded = _hit_of(p0, store, range(48))
    load = _dispatch(p0, m0, loaded)
    assert str(loaded.id) in p0._incr_loads
    done = p0.process_completions(
        KVConnectorOutput(finished_loading={load.load_operation})
    )
    assert done.finished_loading == {loaded.id}
    held = {sid for sid, *_ in p0._store_lookup.held_snapshot()}
    assert str(loaded.id) not in held and str(loaded.id) not in p0._incr_loads
    aborted = _hit_of(p0, store, range(2000, 2048))
    finished = _hit_of(p0, store, range(3000, 3048))
    p0.cancel_pending_load(aborted)
    p0.request_finished(finished)
    held = {sid for sid, *_ in p0._store_lookup.held_snapshot()}
    assert str(aborted.id) not in held and str(finished.id) not in held


def _wait_reval(scheduler, timeout=5.0):
    deadline = time.monotonic_ns() + int(timeout * 1e9)
    while scheduler._full_reval_inflight and not scheduler._full_reval_done:
        assert time.monotonic_ns() < deadline, "revalidation never answered"
        time.sleep(0.002)
    while scheduler._full_reval_inflight and time.monotonic_ns() < deadline:
        scheduler._full_reval_drain()
        time.sleep(0.002)


@pytest.mark.parametrize("hold", ["released", "kept"])
def test_full_mode_the_queue_head_is_revalidated_ahead_without_a_sync_rpc(
    fake_clock, monkeypatch, hold
):
    """F6c: a full-mode waiter answers every step from its one lookup. Past
    its lease (its hold released, or kept past the keepalive's budget) the
    master evicts chunks 3-4: the head is leased again off the scheduler
    thread (`prefetch_lookups`) and its hit cut there, so admission asks
    nothing and loads what is still stored instead of failing whole."""
    store = LeaseStore(fake_clock)
    p0, m0 = _full_server(store, monkeypatch)
    seq = _hit_of(p0, store, range(48))  # 40 tokens: chunks 0-4
    sid = str(seq.id)
    if hold == "released":
        p0._store_lookup.release_hit(sid)
    fake_clock.now = 1030.0  # 30 s on: every lease ran out, none renewed
    store.objects.difference_update(_keys(p0, seq, 3, 5))
    p0.prefetch_lookups([seq])
    _wait_reval(p0)
    assert not p0.lookup_pending(seq)  # leased just now: nothing to wait for
    assert p0.get_num_new_matched_tokens(seq) == (24, True)
    stats = p0.incremental_stats
    assert stats["full_reval_async"] == 1 and stats["full_reval_sync"] == 0
    assert stats["full_hit_shortened"] == 1 and stats["full_reval_skips"] == 0
    load = _dispatch(p0, m0, seq)
    end = int(load.load_spec.lmcache_cached_tokens) // CHUNK
    assert end == 3 and store.get(_keys(p0, seq, 0, end)) == 0


def test_full_mode_a_deep_waiter_takes_no_admission_slot(fake_clock, monkeypatch):
    store = LeaseStore(fake_clock)
    p0, _m0 = _full_server(store, monkeypatch)
    seq = _hit_of(p0, store, range(48))
    fake_clock.now = 1030.0
    store.objects.difference_update(_keys(p0, seq, 3, 5))
    calls = []
    real = p0._store_lookup.lease_run
    monkeypatch.setattr(
        p0._store_lookup, "lease_run", lambda *a: calls.append(a) or real(*a)
    )
    # Asked outside admission (an early-load scan, a vote): no RPC on this
    # thread, no per-step slot.
    for _ in range(10):
        p0.get_num_new_matched_tokens(seq)
    assert p0._incr_admit_leases == 0
    assert p0.incremental_stats["full_reval_sync"] == 0
    assert calls == []


def test_full_mode_a_stale_admission_is_skipped_then_admitted(fake_clock, monkeypatch):
    store = LeaseStore(fake_clock)
    p0, _m0 = _full_server(store, monkeypatch)
    seq = _hit_of(p0, store, range(48))
    fake_clock.now = 1030.0
    store.objects.difference_update(_keys(p0, seq, 3, 5))
    assert p0.lookup_pending(seq)  # stale: revalidating, passed over once
    assert p0.incremental_stats["full_reval_skips"] == 1
    _wait_reval(p0)
    assert not p0.lookup_pending(seq)  # answered: admitted, cut
    assert p0.get_num_new_matched_tokens(seq) == (24, True)
    assert p0.incremental_stats["full_reval_sync"] == 0


def test_full_mode_an_unanswered_revalidation_is_skipped_at_most_n_times(
    fake_clock, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_FULL_REVALIDATE_MAX_SKIPS", "2")
    store = LeaseStore(fake_clock)
    p0, _m0 = _full_server(store, monkeypatch)
    seq = _hit_of(p0, store, range(48))
    fake_clock.now = 1030.0
    gate = threading.Event()
    real = p0._store_lookup.lease_run
    monkeypatch.setattr(
        p0._store_lookup, "lease_run", lambda *a: gate.wait(5) and real(*a)
    )
    try:
        assert p0.lookup_pending(seq) and p0.lookup_pending(seq)
        # Two skips: it loads what the last renewal confirmed.
        assert not p0.lookup_pending(seq)
        assert p0.incremental_stats["full_reval_skip_limit"] == 1
        assert p0.get_num_new_matched_tokens(seq) == (40, True)
    finally:
        gate.set()


def test_full_mode_a_renewal_cut_shortens_the_answer(fake_clock, monkeypatch):
    store = LeaseStore(fake_clock)
    p0, _m0 = _full_server(store, monkeypatch)
    seq = _hit_of(p0, store, range(48))
    _verified_rounds(p0, monkeypatch)
    fake_clock.now = 1003.0  # lookup lease still young: no revalidation
    store.objects.difference_update(_keys(p0, seq, 3, 4))
    p0._incr_renewed(1003.0, [(str(seq.id), seq, 0, 3, 5, "cut")])
    assert not p0.lookup_pending(seq)
    assert p0.get_num_new_matched_tokens(seq) == (24, True)
    assert p0.incremental_stats["full_reval_async"] == 0


def test_full_mode_a_young_hit_is_not_asked_again(fake_clock, monkeypatch):
    store = LeaseStore(fake_clock)
    p0, _m0 = _full_server(store, monkeypatch)
    seq = _hit_of(p0, store, range(48))
    fake_clock.now = 1002.0
    store.objects.difference_update(_keys(p0, seq, 3, 5))
    p0.prefetch_lookups([seq])
    assert not p0.lookup_pending(seq)
    assert p0.get_num_new_matched_tokens(seq) == (40, True)  # trusted, young
    assert p0.incremental_stats["full_reval_async"] == 0


def test_full_mode_without_the_switch_holds_nothing(fake_clock, monkeypatch):
    store = LeaseStore(fake_clock)
    p0, _m0 = _full_server(store, monkeypatch, on=False)
    assert not p0._waiter_leases
    assert p0._store_lookup.held_hits is None
    _hit_of(p0, store, range(48))
    p0.build_connector_meta()
    assert not hasattr(p0, "_incr_loads")


def test_incremental_removes_nothing_without_the_coordinator_or_a_sole_server(
    monkeypatch,
):
    """Every-HBM rule: a server that knows only its own HBM never removes a
    Store object it reuses or loaded, nor drops superseded state images."""
    monkeypatch.setenv("ATOM_STORE_MODE", "incremental")
    monkeypatch.delenv("ATOM_STORE_INCR_SOLE_PREFILL", raising=False)
    monkeypatch.setattr(incremental_mod, "_CHECK_INTERVAL_S", 0.0)
    monkeypatch.setattr(incremental_mod, "_REMOVE_DELAY_S", 0.0)
    scheduler, manager, [client] = _scheduler()
    scheduler._min_load_tokens = 0
    seq = _computed(manager, range(48))
    client.objects.update(_keys(scheduler, seq, 0, 5))
    scheduler._hit_save_floors[str(seq.id)] = 40
    seq.num_cached_tokens = 40
    scheduler.update_state_after_alloc(seq)  # an HBM reuse of Store chunks
    for _ in range(3):
        scheduler.build_connector_meta()
    time.sleep(0.05)
    assert client.removed == []
    assert scheduler._store_lookup._coevict is False
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    with pytest.raises(ValueError, match="STATE_DROP_SUPERSEDED"):
        _scheduler()


# --- ATOM_STORE_JOURNEY_LOG (log-only) -------------------------------------------


def _journey_fields(caplog, tag):
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(tag)]
    return [dict(part.split("=", 1) for part in line.split()[1:]) for line in lines]


@pytest.mark.parametrize("mode", ["full", "incremental"])
def test_the_journey_log_joins_a_request_and_its_evictions(
    fake_clock, monkeypatch, caplog, mode
):
    monkeypatch.setenv("ATOM_STORE_JOURNEY_LOG", "1")
    monkeypatch.setenv("ATOM_STORE_MODE", mode)
    monkeypatch.setattr(incremental_mod, "_CHECK_INTERVAL_S", 0.0)
    store = LeaseStore(fake_clock)
    scheduler, manager, _ = _scheduler(blocks=64)
    scheduler._min_load_tokens = 0
    for pool in scheduler._store_lookup._pools:
        pool.client = store.client()
    caplog.set_level("INFO", logger="atom")
    manager.deallocate(_computed(manager, range(16)))  # HBM: chunks 0-1
    seq = Sequence(list(range(48)), BLOCK, sampling_params=SamplingParams())
    store.objects.update(_keys(scheduler, seq, 0, 5))
    scheduler.offer_lookups([seq])
    assert _completed_match(scheduler, seq)[0] == 40
    load = _dispatch(scheduler, manager, seq)
    scheduler.process_completions(
        KVConnectorOutput(finished_loading={load.load_operation})
    )
    seq.num_cached_tokens = 48
    manager.hash_blocks(seq, 48, start_tokens=0)  # the engine publishes them
    scheduler.request_finished(seq)
    [line] = _journey_fields(caplog, "[STORE-JOURNEY]")
    assert (line["prompt"], line["hbm_arrival"], line["admitted"]) == ("48", "16", "16")
    assert (line["store_hit"], line["loaded"], line["load_failed"]) == ("24", "24", "0")
    assert line["computed"] == "8" and line["recompute"] == "0"
    # The loaded blocks, evicted, count as reloaded; the others as fresh.
    manager.deallocate(seq)
    for i in range(8):
        manager.deallocate(
            _computed(manager, range(1000 * (i + 1), 1000 * (i + 1) + 48))
        )
    fake_clock.now += 61.0
    scheduler.build_connector_meta()
    [mix] = _journey_fields(caplog, "[STORE-EVICT-MIX]")
    assert int(mix["reloaded"]) > 0 and int(mix["fresh"]) > 0
    assert int(mix["blocks_evicted"]) == int(mix["reloaded"]) + int(mix["fresh"])


def test_the_journey_log_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_JOURNEY_LOG", raising=False)
    scheduler, _manager, _ = _scheduler()
    assert scheduler._journey is None


def test_the_journey_counts_a_recompute_of_the_same_digests(caplog):
    from atom.kv_transfer.offload.mooncake_store.journey import StoreJourney

    caplog.set_level("INFO", logger="atom")
    journey = StoreJourney("p0")
    for _ in range(2):  # the same prompt, computed from scratch twice
        seq = Sequence(list(range(48)), BLOCK, sampling_params=SamplingParams())
        journey.arrived(seq, 0)
        journey.admitted(seq, 0)
        seq.num_cached_tokens = 48
        journey.finished(seq, CHUNK, 0, None)
    first, second = _journey_fields(caplog, "[STORE-JOURNEY]")
    assert first["computed"] == second["computed"] == "48"
    assert (first["recompute"], second["recompute"]) == ("0", "48")


@pytest.mark.parametrize("mode", ["full", "incremental"])
def test_the_overlap_sample_probes_resident_chunks_without_a_lease(
    fake_clock, monkeypatch, caplog, mode
):
    """[STORE-OVERLAP]: of the complete chunks this server's HBM holds, the
    share the Store also holds -- probed without a lease."""
    monkeypatch.setenv("ATOM_STORE_JOURNEY_LOG", "1")
    monkeypatch.setenv("ATOM_STORE_MODE", mode)
    monkeypatch.setattr(incremental_mod, "_CHECK_INTERVAL_S", 0.0)
    store = LeaseStore(fake_clock)
    scheduler, manager, _ = _scheduler(blocks=128)
    for pool in scheduler._store_lookup._pools:
        pool.client = store.client()
    caplog.set_level("INFO", logger="atom")
    seqs = []
    for i in range(4):
        seq = _computed(manager, range(i * 1000, i * 1000 + 48))
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = 48
        scheduler.request_finished(seq)
        manager.deallocate(seq)
        seqs.append(seq)
    for seq in seqs[:2]:  # the Store holds half of them
        store.objects.update(_keys(scheduler, seq, 0, 6))
    journey = scheduler._journey
    assert len(journey.resident) == 4 * 6
    scheduler.build_connector_meta()  # the clock starts
    fake_clock.now += 61.0
    scheduler.build_connector_meta()  # probes, off this thread
    deadline = time.monotonic() + 5
    while not journey.overlap_done and time.monotonic() < deadline:
        time.sleep(0.01)
    scheduler.build_connector_meta()  # logs it
    [line] = _journey_fields(caplog, "[STORE-OVERLAP]")
    assert line["hbm_chunks_total"] == "24" and line["sampled"] == "24"
    assert (line["in_store"], line["absent"], line["unknown"]) == ("12", "12", "0")
    assert store.lease_until == {}  # probed, not leased
    # An evicted block takes its chunk out of the resident set.
    victim = journey.resident[next(iter(journey.resident))][0]
    journey.block_evicted(victim)
    assert len(journey.resident) == 23
