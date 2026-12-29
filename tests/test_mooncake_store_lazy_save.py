# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""`ATOM_STORE_LAZY_SAVE` (`mooncake_store.lazy_save`), on CPU with the fake
Store: what is stored, when, from which blocks, and where a hit starts."""

# ruff: noqa: F811

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    BLOCK,
    CHUNK,
    MASTER,
    _await_store_lookup,
    _config,
    _extra,
    _key,
    _quiescent,
    _seq,
    _store,
    aiter_arch,
    cluster,
    make_worker,
)
from test_mooncake_store_state_tier import _k3_config
from test_muse_plan_c_sa import _muse_hybrid
from test_state_checkpoint import (
    PAGED_COPY_RUNTIME,
    make_block_manager,
    paged_copy_config,
    run_prompt,
    stateful_seq,
)

from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store import config as store
from atom.kv_transfer.offload.mooncake_store import lazy_save
from atom.kv_transfer.offload.mooncake_store.lazy_save import (
    LazyMooncakeStoreScheduler,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.model_engine.block_pool import BlockPool, RetainingBlockPool
from atom.model_engine.sequence import SequenceStatus

SIZE = CHUNK // BLOCK  # blocks of a chunk


def _make(monkeypatch, config):
    monkeypatch.setenv("ATOM_STORE_LAZY_SAVE", "1")
    return store.store_scheduler_class(config)(config)


@pytest.fixture
def lazy(cluster, monkeypatch):
    scheduler = _make(monkeypatch, _config(extra=_extra(lease_ttl_s=60)))
    assert type(scheduler) is LazyMooncakeStoreScheduler
    scheduler._horizon, scheduler._min_load_tokens = 8, 0
    pool, chains = BlockPool(32, cache_policy="slru"), {}
    pool.stamp_release = True  # as `bind_block_manager` does

    def prefix_hit_blocks(seq):
        return [*map(pool.index_get, chains[seq.id]), None].index(None)

    scheduler._block_manager = SimpleNamespace(
        kv=pool, state_offload=None, prefix_hit_blocks=prefix_hit_blocks
    )
    yield scheduler, pool, chains
    scheduler.close()


def _released(lazy, tokens=4 * CHUNK):
    """A finished request: its prompt computed, published, and let go."""
    scheduler, pool, chains = lazy
    seq = _seq(1, tokens)
    seq.block_table = [pool.pop() for _ in range(tokens // BLOCK)]
    chains[seq.id] = [1000 + i for i in range(tokens // BLOCK)]
    for b, h in zip(seq.block_table, chains[seq.id]):
        pool.allocate(b)
        pool.publish(b, h, b"")
    seq.num_cached_tokens = tokens
    scheduler._note_released(seq)
    pool.free_many(reversed(seq.block_table))
    return seq


def _step(scheduler, allocated=1):
    """What the next look at the cold end stores, `allocated` blocks later."""
    scheduler._block_manager.kv.blocks_allocated += allocated
    builds = [scheduler.build_connector_meta() for _ in range(lazy_save._EVERY)]
    return [request for meta in builds for request in meta.requests]


def _fill(pool, vacant=0):
    while pool.num_free - pool.num_reusable_free > vacant:
        pool.pop()


def _demotion(lazy):
    """The demotion of what is left when two vacant blocks are."""
    _fill(lazy[1], vacant=2)
    [request] = _step(lazy[0])
    return request


def _evict(pool, blocks):
    for b in blocks:
        pool._take_named(b)
        pool.allocate(b)


def _settle(scheduler, worker):
    scheduler.process_completions(worker.get_finished())


# -- what is stored ----------------------------------------------------------------


def test_a_request_stores_its_own_prompt_only_without_the_switch(lazy, monkeypatch):
    monkeypatch.delenv("ATOM_STORE_LAZY_SAVE")
    eager = store.store_scheduler_class(_config())(_config())
    assert type(eager) is MooncakeStoreOffloadScheduler
    for scheduler in (eager, lazy[0]):
        seq = _seq(1, 4 * CHUNK)
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = 4 * CHUNK
        stored = scheduler.build_connector_meta().requests
        assert bool(stored) is (scheduler is eager)
    eager.close()


def test_chunks_near_eviction_are_stored_under_their_prompts_keys(
    lazy, cluster, make_worker
):
    scheduler, pool, chains = lazy
    first = _released(lazy)
    table = list(first.block_table)
    assert _step(scheduler) == []  # the pool has room
    request = _demotion(lazy)
    # The prompt's tail is the coldest: chunks 3, 2, 1, whole.
    order = [b for c in (3, 2, 1) for b in table[c * SIZE : (c + 1) * SIZE]]
    assert request.block_ids == order and not set(order) & pool._free
    assert _step(scheduler) == [] and scheduler.has_pending_work()  # once
    namespace = scheduler._namespace
    worker, _ = make_worker(namespace=namespace)
    worker._do_save_req(request)
    _settle(scheduler, worker)
    assert not scheduler.has_pending_work()
    assert list(pool.coldest()) == table[::-1]  # back where they were
    assert pool.lookup(chains[first.id][-1]) == table[-1]  # still a hit
    digests = prompt_chunk_hashes(first, CHUNK)
    assert set(cluster.objects[MASTER]) == {
        _key(digests, c, namespace=namespace) for c in (1, 2, 3)
    }
    assert scheduler.total_saved_tokens == 3 * CHUNK
    backend = scheduler._lookup_client.backend
    backend._world = 2  # a chunk counts once every rank has it
    for rank, held in ((0, [0, 0, 0, 0]), (1, [0, 1, 1, 1])):
        other, _ = make_worker(rank=rank, world=2, namespace=namespace)
        other._do_save_req(request)
        backend.lookup(first, lookup_id="x")
        assert backend.presence["x"] == bytes(held)


def test_a_chunk_a_block_of_which_was_reused_is_not_stored(lazy):
    last = _released(lazy).block_table[3 * SIZE :]
    _evict(lazy[1], last[:1])  # its other blocks are still the indexed copies
    stored = _demotion(lazy).block_ids
    assert stored and not set(stored) & set(last)


def test_two_copies_of_a_chunk_are_stored_once(lazy):
    """The Store refuses a call with one key twice, and all its chunks with it."""
    scheduler, pool, _ = lazy
    _released(lazy, 2 * CHUNK)
    seq = _released(lazy, 2 * CHUNK)  # computed again beside the first
    _fill(pool)
    scheduler._horizon = 4 * SIZE
    stored = b"".join(r.chunk_hashes for _ in range(4) for r in _step(scheduler))
    expected = prompt_chunk_hashes(seq, CHUNK)
    assert stored == expected[16:] + expected[:16]


@pytest.mark.parametrize("slots", [6, 1])
def test_prompts_that_part_inside_a_chunk_are_stored_by_two_saves(
    lazy, cluster, make_worker, monkeypatch, slots
):
    """They share its first block, and a save cannot read one block twice."""
    scheduler, pool, _ = lazy
    monkeypatch.setattr(lazy_save, "_MAX_SAVES", slots)
    first, second = _released(lazy), _seq(2, 4 * CHUNK)
    table, own = first.block_table[:-1], pool.pop()
    second.token_ids[-1] += 1
    pool.claim_many(table)
    pool.allocate(own)
    pool.publish(own, 2000, b"")
    second.block_table, second.num_cached_tokens = [*table, own], 4 * CHUNK
    scheduler._note_released(second)
    pool.free_many(reversed(second.block_table))
    _fill(pool, vacant=8)  # room for every chunk
    scheduler._horizon, order = 32, list(pool.coldest())
    worker, _ = make_worker(namespace=scheduler._namespace)
    while requests := _step(scheduler):
        assert all(len(set(r.block_ids)) == len(r.block_ids) for r in requests)
        for request in requests:
            worker._do_save_req(request)
            _settle(scheduler, worker)
    for seq in (first, second):
        key = _key(prompt_chunk_hashes(seq, CHUNK), 3, namespace=scheduler._namespace)
        assert key in cluster.objects[MASTER]
    assert list(pool.coldest()) == order


def test_demotions_leave_free_blocks_to_the_requests(lazy):
    scheduler, pool, _ = lazy
    scheduler._horizon = 32
    _released(lazy)
    _fill(pool)
    free = pool.num_free
    while _step(scheduler):
        pass
    assert scheduler._pinned and pool.num_free >= free // 4


def test_a_load_only_build_stores_nothing(lazy):
    """`build_load_meta` is sent inside a forward, where no save may leave."""
    _released(lazy)
    _fill(lazy[1], vacant=2)
    for _ in range(2 * lazy_save._EVERY):
        assert not lazy[0].build_load_meta().requests
    assert _step(lazy[0], allocated=0)  # still to be stored, by a step


@pytest.mark.parametrize("stored", [True, False])
def test_pending_work_ends_soon_after_the_last_allocation(lazy, monkeypatch, stored):
    """An engine that stops, sleeps or pauses waits for it to end. Not at once: a
    long prompt allocates all its blocks first, and saves catch up behind it."""
    scheduler, pool, _ = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    monkeypatch.setattr(lazy_save, "_MAX_SAVES", 1)  # each look leaves more
    scheduler._horizon = 32
    _released(lazy)
    _fill(pool)
    clock, quiet = [time.monotonic()], lazy_save._QUIET_S
    monkeypatch.setattr(lazy_save.time, "monotonic", lambda: clock[0])
    for later, allocated, saves in ((0, 1, 1), (1, 0, 1), (quiet, 0, 0), (0, 1, 1)):
        clock[0] += later
        requests = _step(scheduler, allocated)
        assert len(requests) == saves
        assert scheduler.has_pending_work() is bool(saves)
        for request in requests:
            scheduler.connector_completion(_store(request.save_operation, stored))
            scheduler.connector_completion(_quiescent(request.save_operation))
        scheduler._saves_paused_until = 0.0


# -- failures ------------------------------------------------------------------------


def test_saves_start_in_time_after_a_cache_reset(lazy):
    """It makes the cold end vacant: what fills it again was not looked at."""
    scheduler, pool, _ = lazy
    scheduler._horizon = 16  # looked at again after one more eviction
    _released(lazy, 8 * CHUNK)
    _fill(pool)
    while requests := _step(scheduler):  # until all of the cold end was looked at
        for request in requests:
            scheduler._demotion_stored(request.save_operation)
    evicted = pool.blocks_evicted
    pool.clear_index()
    assert not _step(scheduler)
    _released(lazy, 8 * CHUNK)
    assert pool.blocks_evicted == evicted
    assert _step(scheduler)


def test_failed_demotions_are_tried_again_after_a_pause(
    lazy, make_worker, monkeypatch, caplog
):
    """A longer one each time, counted once for the saves that fail together."""
    caplog.set_level("INFO", "atom")
    scheduler, pool, _ = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._horizon = 32
    table = _released(lazy).block_table
    worker, _ = make_worker()
    for pause in (1, 2, 4, 0):
        scheduler._saves_paused_until = 0.0
        requests = _step(scheduler)
        assert {b for r in requests for b in r.block_ids} == set(table)
        for request in requests:
            if pause:
                worker._record_save_failure(request, source_quiescent=True)
            else:
                worker._record_store_terminal(request, True)
        _settle(scheduler, worker)
        left = scheduler._saves_paused_until - time.monotonic()
        assert round(max(left, 0)) == pause and set(table) <= pool._free
        scheduler._next_log = 0.0
        caplog.clear()
        assert _step(scheduler) == []  # paused, or all of them stored
        assert "[OFFLOAD-LAZY]" in caplog.text
    assert scheduler.total_saved_tokens == 4 * CHUNK


@pytest.mark.parametrize(
    "report",
    [
        lambda save: None,
        lambda save: _store(save, False),
        lambda save: replace(_quiescent(save), succeeded=False),
        lambda save: replace(_quiescent(save), channel="other"),
    ],
    ids=["none", "failed", "a rank still reads", "another channel"],
)
def test_blocks_some_rank_may_still_read_are_held_for_the_abandon_window(
    lazy, monkeypatch, report
):
    scheduler, pool, _ = lazy
    first = _released(lazy)
    request = _demotion(lazy)
    if report(request.save_operation) is not None:
        scheduler.connector_completion(report(request.save_operation))
    scheduler.build_connector_meta()
    assert not set(request.block_ids) & pool._free
    late = time.monotonic() + scheduler.save_abandon_timeout_s() + 1
    monkeypatch.setattr(lazy_save.time, "monotonic", lambda: late)
    scheduler.build_connector_meta()
    assert set(first.block_table) <= pool._free and not scheduler.has_pending_work()
    scheduler.connector_completion(_store(request.save_operation))  # after all
    assert set(first.block_table) <= pool._free and not scheduler._stored_at


# -- hits ----------------------------------------------------------------------------


def test_a_hit_starts_where_hbms_ends(lazy):
    scheduler, pool, chains = lazy
    seq = _released(lazy)
    later = _seq(1, 4 * CHUNK + 3)
    chains[later.id] = chains[seq.id]
    sid = str(later.id)

    def answer(chunks_in_store):
        scheduler._presence[sid] = bytes(chunks_in_store)
        scheduler._hit_save_floors.pop(sid, None)
        return scheduler._answer_from_tier_hit(later, sid, 0)[0]

    assert answer([0, 0, 0, 0]) == 0  # HBM holds it all, the Store nothing
    _evict(pool, seq.block_table[2 * SIZE :])
    assert answer([0, 0, 1, 1]) == 4 * CHUNK
    assert answer([0, 0, 1, 0]) == 3 * CHUNK
    assert sid in scheduler._load_specs
    assert answer([1, 1, 0, 1]) == 0  # nothing past what HBM holds
    assert sid not in scheduler._load_specs  # nor the load it armed


def _waiting(lazy, first):
    """A request over `first`'s prompt whose lookup answered while it queues."""
    scheduler, _, chains = lazy
    waiting = _seq(2, 4 * CHUNK + 3)
    chains[waiting.id] = chains[first.id]
    client, sid = scheduler._lookup_client, str(waiting.id)
    _await_store_lookup(scheduler, waiting)
    return waiting, client, sid


@pytest.mark.parametrize("armed", [False, True])
def test_a_prefix_evicted_while_its_request_queues_is_asked_for_again(
    lazy, make_worker, armed
):
    """The Store is asked on arrival, when HBM still holds the prefix and the
    Store nothing; by admission the prefix has moved from one to the other."""
    scheduler, pool, _ = lazy
    first = _released(lazy)
    waiting, client, sid = _waiting(lazy, first)
    assert not scheduler.lookup_pending(waiting)  # nothing moved: the answer holds
    if armed:
        scheduler._get_num_new_matched_tokens(waiting)
        scheduler._load_specs[sid] = SimpleNamespace(lmcache_cached_tokens=CHUNK)
    worker, _ = make_worker(namespace=scheduler._namespace)
    worker._do_save_req(_demotion(lazy))
    _settle(scheduler, worker)
    _evict(pool, first.block_table[SIZE:])  # chunks 1 to 3 leave HBM
    asked = client.query_started(sid)
    scheduler.lookup_pending(waiting)
    assert sid not in scheduler._load_specs
    _await_store_lookup(scheduler, waiting)
    assert client.query_started(sid) > asked
    assert not scheduler.lookup_pending(waiting)
    assert scheduler._get_num_new_matched_tokens(waiting) == (4 * CHUNK, True)
    assert scheduler._counts["asked_again"] == 1
    scheduler.request_finished(waiting)
    assert sid not in scheduler._presence


@pytest.mark.parametrize("by", ["prefetch_lookups", "lookup_pending"])
def test_an_answer_older_than_its_lease_is_asked_for_again(lazy, by):
    scheduler, _, _ = lazy
    waiting, client, sid = _waiting(lazy, _released(lazy))
    ask, about = getattr(scheduler, by), waiting
    if by == "prefetch_lookups":
        about = [waiting]
    client.asked_at[sid] -= 30  # of the 60 the fixture sets
    ask(about)
    assert scheduler._counts["asked_again"] == 0
    client.asked_at[sid] -= 30
    asked = client.query_started(sid)
    # A wait that stopped looking left its clock: it is not the new query's.
    scheduler._lookup_defer_since[sid] = 0.0
    waiting.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    ask(about)
    assert client.query_started(sid) == asked  # its load is out
    waiting.status = SequenceStatus.WAITING
    ask(about)
    assert scheduler._counts["asked_again"] == 1
    assert scheduler._lookup_defer_since.get(sid) != 0.0
    _await_store_lookup(scheduler, waiting)
    assert client.query_started(sid) > asked


# -- where it applies ------------------------------------------------------------------


def _bound(monkeypatch, *, ranks=1, **config):
    # One rank may take any routing: there is no other whose chunks it misses.
    scheduler = _make(monkeypatch, _config(dp_load_balance="share_cache"))
    scheduler._config.parallel_config = SimpleNamespace(data_parallel_size=ranks)
    bm = make_block_manager(
        paged_copy_config(num_kvcache_blocks=16, **config),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    return scheduler, bm


def test_a_released_request_is_stored_through_the_real_block_manager(
    cluster, monkeypatch
):
    """Admission, release and demotion with the engine's own block manager: the
    release hook is what the whole policy hangs on."""
    monkeypatch.setenv("ATOM_STORE_LAZY_SAVE_HORIZON", "10")
    scheduler, bm = _bound(monkeypatch)
    bm.kv._stamp_release = False  # its state store turned it on
    scheduler.bind_block_manager(bm)
    assert scheduler._horizon == 10 and bm.kv.stamp_release
    seq = stateful_seq(list(range(4 * CHUNK)))
    run_prompt(bm, seq)
    seq.num_cached_tokens = seq.num_prompt_tokens
    digests, last = prompt_chunk_hashes(seq, CHUNK), seq.block_table[-1]
    bm.deallocate(seq)
    [request] = _step(scheduler)
    scheduler.close()
    assert request.chunk_hashes[:16] == digests[48:]  # its tail first
    # HBM holds all of the prompt a load could bring, whatever the Store holds.
    again, longer = (stateful_seq(list(range(4 * CHUNK + n))) for n in (0, 3))
    scheduler._presence[str(again.id)] = b"\1" * 4
    assert scheduler._answer_from_tier_hit(again, str(again.id), 0) == (0, False)
    assert scheduler._first_missing_chunk(longer) == 4
    scheduler._demotion_stored(request.save_operation)
    _evict(bm.kv, [last])
    assert scheduler._first_missing_chunk(longer) == 3


@pytest.mark.parametrize(
    "why, build, fields",
    [
        ("role", _config, {"role": "kv_producer"}),
        ("COEVICT_ORPHANS", _config, {}),
        ("migrate_margin", _config, {"extra": _extra(session_migrate_margin=0.5)}),
        ("share_cache", _config, {"dp_load_balance": "share_cache"}),
        ("prefix_spread", _config, {"dp_load_balance": "prefix_spread"}),
        ("state images", _k3_config, {}),
        # Without the draft's ring, which the Store would keep as state images.
        ("SWA", _muse_hybrid, {"dspark": SimpleNamespace(draft_window_state=False)}),
    ],
)
def test_what_it_cannot_run_with_is_refused(cluster, monkeypatch, why, build, fields):
    monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", str(int("ORPHANS" in why)))
    config = build(**fields)
    config.parallel_config = SimpleNamespace(data_parallel_size=8)
    with pytest.raises(ValueError, match=why):
        _make(monkeypatch, config)


def test_a_block_manager_it_cannot_read_is_refused(cluster, monkeypatch):
    scheduler, bm = _bound(monkeypatch, enable_prefix_caching=False)
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        scheduler.bind_block_manager(bm)
    scheduler.close()
    scheduler, bm = _bound(monkeypatch)
    bm.kv = RetainingBlockPool(16)
    with pytest.raises(ValueError, match="RetainingBlockPool"):
        scheduler.bind_block_manager(bm)
    scheduler.close()


def test_ranks_without_session_affinity_are_warned_about(cluster, monkeypatch, caplog):
    for affinity in ("1", "0"):
        assert "ATOM_DP_SESSION_AFFINITY" not in caplog.text
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", affinity)
        scheduler, bm = _bound(monkeypatch, ranks=8)
        scheduler.bind_block_manager(bm)
        scheduler.close()
    assert "ATOM_DP_SESSION_AFFINITY" in caplog.text
    assert scheduler._horizon == bm.kv.num_usable_blocks * 3 // 16
