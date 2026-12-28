# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""`ATOM_STORE_LAZY_SAVE` (`mooncake_store.lazy_save`), on CPU with the fake
Store: what is stored, when, from which blocks, and where a hit starts."""

# ruff: noqa: F811

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    BLOCK,
    CHUNK,
    MASTER,
    _config,
    _extra,
    _key,
    _seq,
    aiter_arch,
    cluster,
    make_worker,
)
from test_mooncake_store_state_tier import _k3_config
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
    scheduler = _make(monkeypatch, _config())
    assert type(scheduler) is LazyMooncakeStoreScheduler
    scheduler._horizon, scheduler._min_load_tokens = 8, 0
    pool, chains = BlockPool(32, cache_policy="slru"), {}
    pool.stamp_release = True  # as `bind_block_manager` does
    scheduler._block_manager = SimpleNamespace(
        kv=pool, state_offload=None, full_prompt_chain=lambda seq: chains[seq.id]
    )
    yield scheduler, pool, chains
    scheduler.close()


def _released(lazy, seq_id=1, tokens=4 * CHUNK):
    """A finished request: its prompt computed, published, and let go."""
    scheduler, pool, chains = lazy
    seq = _seq(seq_id, tokens)
    seq.block_table = [pool.pop() for _ in range(tokens // BLOCK)]
    chains[seq.id] = [seq_id * 1000 + i for i in range(tokens // BLOCK)]
    for b, h in zip(seq.block_table, chains[seq.id]):
        pool.allocate(b)
        pool.publish(b, h, b"")
    seq.num_cached_tokens = tokens
    scheduler._note_released(seq)
    pool.free_many(reversed(seq.block_table))
    return seq


def _step(scheduler):
    for _ in range(4):
        requests = scheduler.build_connector_meta().requests
        if requests:
            return requests
    return []


def _demotion(lazy):
    """The demotion of what is left when two vacant blocks are."""
    while lazy[1].num_free - lazy[1].num_reusable_free > 2:
        lazy[1].pop()
    [request] = _step(lazy[0])
    return request


def _evict(pool, blocks):
    for b in blocks:
        pool._take_named(b)
        pool.allocate(b)


def _settle(scheduler, worker):
    scheduler.process_completions(worker.get_finished())


# -- what is stored ----------------------------------------------------------------


def test_off_is_the_eager_scheduler(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_LAZY_SAVE", raising=False)
    assert store.store_scheduler_class(_config()) is MooncakeStoreOffloadScheduler


def test_a_request_does_not_store_its_own_prompt(cluster, lazy):
    eager = MooncakeStoreOffloadScheduler(_config())
    for scheduler in (eager, lazy[0]):
        seq = _seq(1, 4 * CHUNK)
        seq.block_table = list(range(4 * SIZE))
        scheduler.update_state_after_alloc(seq)
        assert (str(seq.id) in scheduler._save_tracker) is (scheduler is eager)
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
    for n in (1, 2):
        seq = _seq(n, 2 * CHUNK)
        seq.token_ids[:] = _seq(1, 2 * CHUNK).token_ids
        seq.block_table = [pool.pop() for _ in range(2 * SIZE)]
        seq.num_cached_tokens = 2 * CHUNK
        for i, b in enumerate(seq.block_table):
            pool.allocate(b)
            pool.publish(b, 1000 + i, b"")
        scheduler._note_released(seq)
        pool.free_many(reversed(seq.block_table))
    while pool.num_free > pool.num_reusable_free:
        pool.pop()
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
    second.token_ids[:] = first.token_ids
    second.token_ids[-1] += 1
    pool.claim_many(table)
    pool.allocate(own)
    pool.publish(own, 2000, b"")
    second.block_table, second.num_cached_tokens = [*table, own], 4 * CHUNK
    scheduler._note_released(second)
    pool.free_many(reversed(second.block_table))
    while pool.num_free - pool.num_reusable_free > 8:  # room for every chunk
        pool.pop()
    scheduler._horizon, order = 32, list(pool.coldest())
    worker, _ = make_worker(namespace=scheduler._namespace)
    rounds = []
    while requests := _step(scheduler):
        rounds.append(len(requests))
        assert all(len(set(r.block_ids)) == len(r.block_ids) for r in requests)
        for request in requests:
            worker._do_save_req(request)
            _settle(scheduler, worker)
    assert rounds == ([2] if slots > 1 else [1, 1])
    for seq in (first, second):
        key = _key(prompt_chunk_hashes(seq, CHUNK), 3, namespace=scheduler._namespace)
        assert key in cluster.objects[MASTER]
    assert list(pool.coldest()) == order


def test_demotions_do_not_change_what_is_evicted_when(lazy, monkeypatch):
    """In whatever order they end. Blocks a request used meanwhile go where its
    release put them, its prompt's tail still ahead of its head."""
    scheduler, pool, _ = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._horizon = 32
    table = _released(lazy).block_table
    while pool.num_free > pool.num_reusable_free:
        pool.pop()
    order, requests = list(pool.coldest()), _step(scheduler)
    hit = table[SIZE : 3 * SIZE + 1]  # all of two demoted chunks, part of one
    assert {b for r in requests for b in r.block_ids} >= set(hit)
    pool.claim_many(hit)
    pool.free_many(reversed(hit))
    for request in requests[1:] + requests[:1]:
        scheduler._demotion_stored(request.save_operation)
    want = [b for b in order if b not in hit] + hit[::-1]
    assert list(pool.coldest()) == want and pool.num_reusable_free == len(want)


def test_demotions_leave_free_blocks_to_the_requests(lazy):
    scheduler, pool, _ = lazy
    scheduler._horizon = 32
    _released(lazy)
    while pool.num_free > pool.num_reusable_free:
        pool.pop()
    free = pool.num_free
    while _step(scheduler):
        pass
    assert scheduler._pinned and pool.num_free >= free // 4


# -- failures ------------------------------------------------------------------------


@pytest.mark.parametrize("quiescent", [True, False])
def test_a_failed_demotion_is_tried_again(lazy, make_worker, monkeypatch, quiescent):
    """Its blocks come back once every rank stopped reading them; a worker that
    cannot say so leaves them pinned until the abandon window."""
    scheduler, pool, _ = lazy
    first = _released(lazy)
    request = _demotion(lazy)
    chunks = len(request.chunk_hashes) // 16
    worker, _ = make_worker()
    worker._record_save_failure(request, source_quiescent=quiescent)
    _settle(scheduler, worker)
    assert scheduler._counts["failed"] == chunks and not scheduler._stored_at
    assert bool(set(request.block_ids) <= pool._free) is quiescent
    assert _step(scheduler) == []  # paused
    now = time.monotonic()
    late = now if quiescent else now + scheduler.save_abandon_timeout_s() + 1
    monkeypatch.setattr(lazy_save.time, "monotonic", lambda: late)
    scheduler._saves_paused_until = 0.0
    scheduler.build_connector_meta()
    assert set(first.block_table) <= pool._free
    [again] = _step(scheduler)
    assert again.chunk_hashes == request.chunk_hashes
    worker._record_store_terminal(again, True)
    _settle(scheduler, worker)
    assert len(scheduler._stored_at) == chunks
    assert scheduler._failed_saves_in_a_row == 0
    assert scheduler.total_saved_tokens == chunks * CHUNK


def test_the_pause_grows_with_each_failure_but_once_a_fault(
    lazy, make_worker, monkeypatch
):
    scheduler, _, _ = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._horizon = 32
    _released(lazy)
    worker, _ = make_worker()
    pauses = []
    for _ in range(3):
        scheduler._saves_paused_until = 0.0
        requests = _step(scheduler)
        assert len(requests) > 1
        for request in requests:
            worker._record_save_failure(request, source_quiescent=True)
        _settle(scheduler, worker)
        pauses.append(round(scheduler._saves_paused_until - time.monotonic()))
    assert pauses == [1, 2, 4]


def test_a_lost_demotion_is_unpinned_after_the_abandon_window(
    lazy, make_worker, monkeypatch
):
    scheduler, pool, _ = lazy
    first = _released(lazy)
    request = _demotion(lazy)
    late = time.monotonic() + scheduler.save_abandon_timeout_s() + 1
    monkeypatch.setattr(lazy_save.time, "monotonic", lambda: late)
    scheduler.build_connector_meta()
    assert set(first.block_table) <= pool._free and not scheduler.has_pending_work()
    worker, _ = make_worker()
    worker._record_store_terminal(request, True)  # its report comes after all
    _settle(scheduler, worker)
    assert set(first.block_table) <= pool._free and not scheduler._stored_at


def test_a_cleared_prefix_cache_leaves_nothing_to_store(lazy, make_worker):
    scheduler, pool, _ = lazy
    first = _released(lazy)
    request = _demotion(lazy)
    pool.clear_index()
    worker, _ = make_worker()
    worker._record_store_terminal(request, True)
    _settle(scheduler, worker)
    assert set(first.block_table) <= pool._free
    scheduler._clean_at = None
    assert _step(scheduler) == []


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


def _wait_answer(client, sid):
    deadline = time.monotonic() + 5
    while client.is_pending(sid) and time.monotonic() < deadline:
        time.sleep(0.001)


def _waiting(lazy, first):
    """A request over `first`'s prompt whose lookup answered while it queues."""
    scheduler, _, chains = lazy
    waiting = _seq(2, 4 * CHUNK + 3, status=SequenceStatus.WAITING)
    chains[waiting.id] = chains[first.id]
    client, sid = scheduler._lookup_client, str(waiting.id)
    assert client.submit(waiting, sid)
    _wait_answer(client, sid)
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
    _wait_answer(client, sid)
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
    ask = getattr(scheduler, by)
    ask([waiting] if by == "prefetch_lookups" else waiting)
    assert scheduler._counts["asked_again"] == 0
    client.asked_at[sid] -= scheduler._lease_ttl_s
    asked = client.query_started(sid)
    # A wait that stopped looking left its clock: it is not the new query's.
    scheduler._lookup_defer_since[sid] = 0.0
    waiting.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    ask([waiting] if by == "prefetch_lookups" else waiting)
    assert client.query_started(sid) == asked  # its load is out
    waiting.status = SequenceStatus.WAITING
    ask([waiting] if by == "prefetch_lookups" else waiting)
    assert scheduler._counts["asked_again"] == 1
    assert scheduler._lookup_defer_since.get(sid) != 0.0
    _wait_answer(client, sid)
    assert client.query_started(sid) > asked


# -- the pool --------------------------------------------------------------------------


def test_a_copy_does_not_make_a_block_reused_under_slru():
    pool = BlockPool(8, cache_policy="slru")
    pool.stamp_release = True
    ids = [pool.pop() for _ in range(4)]
    for i, b in enumerate(ids):
        pool.allocate(b)
        pool.publish(b, 100 + i, b"")
    for b in ids:
        pool.free(b)
    for b in ids[2:]:
        pool.claim(b)  # a hit: protected from now on
        pool.free(b)
    now = time.monotonic()
    for b in (ids[3], ids[1]):  # the second of each half
        pool.pin(b)
    pool.unpin([ids[3], ids[1]], now)
    assert list(pool.coldest()) == ids and pool._reused == set(ids[2:])
    assert [pool.pop() for _ in range(8)][4:] == ids


# -- where it applies ------------------------------------------------------------------


def _bound(monkeypatch, *, ranks=1, **config):
    scheduler = _make(monkeypatch, _config())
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
    scheduler, bm = _bound(monkeypatch)
    bm.kv._stamp_release = False  # its state store turned it on
    scheduler.bind_block_manager(bm)
    assert scheduler._horizon == bm.kv.num_usable_blocks * 3 // 16
    assert bm.kv.stamp_release
    scheduler._horizon = 10
    seq = stateful_seq(list(range(4 * CHUNK)))
    run_prompt(bm, seq)
    seq.num_cached_tokens = seq.num_prompt_tokens
    digests = prompt_chunk_hashes(seq, CHUNK)
    bm.deallocate(seq)
    [request] = _step(scheduler)
    scheduler.close()
    n = len(request.chunk_hashes) // 16
    assert n and request.chunk_hashes == b"".join(
        digests[c * 16 : (c + 1) * 16] for c in range(3, 3 - n, -1)
    )


@pytest.mark.parametrize(
    "why, env, config",
    [
        ("role", {}, {"role": "kv_producer"}),
        ("COEVICT_ORPHANS", {"ATOM_STORE_COEVICT_ORPHANS": "1"}, {}),
        ("migrate_margin", {}, {"extra": _extra(session_migrate_margin=0.5)}),
        ("share_cache", {}, {"dp_load_balance": "share_cache"}),
        ("state images", {}, None),
    ],
)
def test_what_it_cannot_run_with_is_refused(cluster, monkeypatch, why, env, config):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config = _k3_config() if config is None else _config(**config)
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


@pytest.mark.parametrize("affinity", ["0", "1"])
def test_ranks_without_session_affinity_are_warned_about(
    cluster, monkeypatch, caplog, affinity
):
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", affinity)
    scheduler, bm = _bound(monkeypatch, ranks=8)
    with caplog.at_level("WARNING", "atom"):
        scheduler.bind_block_manager(bm)
    scheduler.close()
    assert ("ATOM_DP_SESSION_AFFINITY" in caplog.text) is (affinity == "0")
