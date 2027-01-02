# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_STORE_LAZY_SAVE` (`mooncake_store.lazy_save`) on CPU, through the engine's
own scheduler and block manager, with a worker over the fake Store: what is stored,
when, from which blocks, and where a hit starts."""

import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as offload
import test_multi_connector as multi
from test_mooncake_store_offload import BLOCK, CHUNK, _config, _extra, _seq, _store
from test_mooncake_store_state_tier import _k3_config
from test_muse_plan_c_sa import _muse_hybrid
from test_state_checkpoint import run_prompt

from atom.kv_transfer.disaggregation.types import ConnectorMetadata, KVConnectorOutput
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store import config as store
from atom.kv_transfer.offload.mooncake_store import lazy_save
from atom.model_engine import f1_diag
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_worker = offload.make_worker

SIZE = CHUNK // BLOCK  # blocks of a chunk
PROMPT = list(range(4 * CHUNK))


def _make(monkeypatch, config):
    monkeypatch.setenv("ATOM_STORE_LAZY_SAVE", "1")
    return store.store_scheduler_class(config)(config)


def _engine(monkeypatch, scheduler, **config):
    config = {"num_kvcache_blocks": 32, "enable_prefix_caching": True} | config
    module = "atom.utils.forward_context"
    monkeypatch.setattr(f"{module}.get_kvconnector", lambda *_: scheduler)
    return offload.Scheduler(offload.MockConfig(**config))


# Plain LRU hands an admission its blocks in one call (`take_fresh`), SLRU does not.
@pytest.fixture(params=[("glm_moe_dsa", "lru"), ("minimax_m3", "slru")])
def lazy(cluster, monkeypatch, request):
    """The engine's scheduler, its Store scheduler and its block pool."""
    model, policy = request.param
    monkeypatch.setattr(offload.store_client, "READ_LEASE_S", 60.0)
    monkeypatch.setenv("ATOM_PREFIX_CACHE_POLICY", policy)
    monkeypatch.setenv("ATOM_STORE_LAZY_SAVE_HORIZON", "8")
    config = _config()
    config.hf_config.model_type = model
    scheduler = _make(monkeypatch, config)
    scheduler._min_load_tokens = 0
    engine = _engine(monkeypatch, scheduler)
    yield engine, scheduler, engine.block_manager.kv
    scheduler.close()


def _request(tokens):
    return offload.Sequence(list(tokens), BLOCK)


def _released(lazy, tokens=PROMPT, answer=0, unpublished=()):
    """A request let go after it computed `tokens`, the last `answer` of them
    generated, and the blocks it had."""
    seq, bm = _request(tokens), lazy[0].block_manager
    run_prompt(bm, seq)
    seq.num_prompt_tokens, seq.num_cached_tokens = len(tokens) - answer, len(tokens)
    table = list(seq.block_table)
    for index in unpublished:
        bm.kv._unindex(table[index])
    bm.deallocate(seq)
    return seq, table


def _step(scheduler):
    """What the next look at the cold end stores."""
    steps = range(lazy_save._STEPS_PER_LOOK)
    return [r for _ in steps for r in scheduler.build_connector_meta().requests]


def _fill(pool, vacant=0):
    while pool.num_free - pool.num_reusable_free > vacant:
        pool.pop()


def _demotion(lazy):
    """The save of what is left in the horizon when two vacant blocks are."""
    _fill(lazy[2], vacant=2)
    [request] = _step(lazy[1])
    return request


def _complete(lazy, completion):
    output = KVConnectorOutput(connector_completions={completion})
    lazy[0]._update_from_kv_xfer_finished(output)


def _report(lazy, *requests, stored=True):
    """What the workers say of saves none of them reads for any more."""
    for save in [request.save_operation for request in requests]:
        _complete(lazy, _store(save, stored))
        _complete(lazy, offload._quiescent(save))


def _save(lazy, worker, *requests):
    for request in requests:
        worker._do_save_req(request)
    lazy[0]._update_from_kv_xfer_finished(worker.get_finished())


def test_a_request_stores_its_own_prompt_only_without_the_switch(lazy, monkeypatch):
    monkeypatch.delenv("ATOM_STORE_LAZY_SAVE")
    eager = store.store_scheduler_class(_config())(_config())
    assert type(eager) is offload.MooncakeStoreOffloadScheduler
    for scheduler in (eager, lazy[1]):
        seq = _seq(1, 4 * CHUNK)
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = 4 * CHUNK
        # In a drain too, as before.
        drained, stepped = scheduler.build_drain_meta().requests, _step(scheduler)
        assert bool(drained) is (scheduler is eager)
        assert bool(drained + stepped) is (scheduler is eager)
        assert scheduler.should_defer_free(seq) is (scheduler is eager)
    eager.close()


def test_chunks_near_eviction_are_stored_under_their_prompts_keys(
    lazy, cluster, make_worker
):
    engine, scheduler, pool = lazy
    first, table = _released(lazy)
    assert _step(scheduler) == []  # the pool has room
    request = _demotion(lazy)
    # Chunks 1 to 3, whole. The workers store the last one first, the prompt's tail.
    order = table[SIZE:]
    assert request.block_ids == order and not set(order) & pool._free
    # The workers read none of them for longer than the lease is held.
    [leased_at] = scheduler._save_lease_at.values()
    assert leased_at - 1 < request.dispatched_at <= leased_at
    assert request.dispatch_clock == offload.store_scheduler_mod.monotonic_clock_id()
    held = f1_diag.snapshot(engine)
    assert (held["save_inflight"], held["save_pinned"]) == (1, len(order))
    assert _step(scheduler) == [] and scheduler.has_pending_work()  # once
    setup = {"config": scheduler._config, "namespace": scheduler._namespace}
    _save(lazy, make_worker(**setup)[0], request)
    assert not scheduler.has_pending_work()
    assert list(pool.coldest()) == table[::-1]  # back where they were
    digests = prompt_chunk_hashes(first, CHUNK)
    assert set(cluster.objects[offload.MASTER]) == {
        offload._key(digests, c, namespace=scheduler._namespace) for c in (1, 2, 3)
    }
    assert scheduler.total_saved_tokens == 3 * CHUNK
    backend = scheduler._lookup_client.backend
    backend._world = 2  # a chunk counts once every rank has it
    for rank, found in ((0, [0, 0, 0, 0]), (1, [0, 1, 1, 1])):
        make_worker(rank=rank, world=2, **setup)[0]._do_save_req(request)
        backend.lookup(first, lookup_id="x")
        assert backend.found_chunks("x") == bytes(found)


def test_a_chunk_a_block_of_which_was_reused_is_not_stored(lazy):
    last = _released(lazy)[1][3 * SIZE :]
    lazy[2].allocate(last[0])  # its other block is still the indexed copy
    stored = _demotion(lazy).block_ids
    assert stored and not set(stored) & set(last)


def test_a_chunk_with_an_unpublished_block_is_not_stored(lazy):
    """The block reads -1 at release, and still does once another request has it."""
    _, table = _released(lazy, unpublished=[3 * SIZE])
    stored = _demotion(lazy).block_ids
    assert table[3 * SIZE] not in lazy[2]._free | set(stored)


def test_a_look_ends_when_no_save_is_free(lazy, monkeypatch):
    _, scheduler, pool = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._horizon, scheduler._max_pending_saves = 32, 1
    _released(lazy)
    _fill(pool)
    seen, cold = [], pool.coldest
    monkeypatch.setattr(pool, "coldest", lambda: (seen.append(b) or b for b in cold()))
    [request] = _step(scheduler)
    assert len(seen) == SIZE + 1  # its chunk, and a block of the next one
    # A failed save that some rank still reads leaves none free.
    _complete(lazy, _store(request.save_operation, False))
    scheduler._saves_paused_until = 0.0
    seen.clear()
    assert not _step(scheduler) and not seen


def test_a_chunk_is_stored_from_the_copy_a_hit_finds(lazy):
    """The Store refuses a call with one key twice, and all its chunks with it."""
    _, scheduler, pool = lazy
    _, table = _released(lazy)
    _, again = _released(lazy)  # a hit leaves the last block to compute
    assert again[:-1] == table[:-1] and again[-1] != table[-1]
    _fill(pool)
    scheduler._horizon, stored = 32, []
    while requests := _step(scheduler):
        stored += [b for request in requests for b in request.block_ids]
        _report(lazy, *requests)
    assert sorted(stored) == sorted(again)


def test_generated_tokens_are_not_stored(lazy):
    """A request preempted while it decoded computes its answer again as a prefix,
    and no digest names those chunks: a save would put each under a wrong key."""
    _, scheduler, pool = lazy
    scheduler._horizon = 32
    seq, table = _released(lazy, answer=CHUNK)
    _fill(pool)
    [request] = _step(scheduler)
    assert set(request.block_ids) == set(table[: 3 * SIZE])
    digests = prompt_chunk_hashes(seq, CHUNK)
    assert request.chunk_hashes == digests[:48]


def test_what_is_remembered_of_the_store_is_bounded(lazy, monkeypatch):
    scheduler = lazy[1]
    monkeypatch.setattr(lazy_save, "_STORED_CAP", 2)
    monkeypatch.setattr(offload.scheduler_mod, "_LOOKUP_RECORDS_CAP", 2)
    (first, _), request = _released(lazy), _demotion(lazy)
    _report(lazy, request)
    kept = [request.chunk_hashes[i : i + 16] for i in (16, 32)]
    assert list(scheduler._stored_at) == kept  # the last two of three
    backend = scheduler._lookup_client.backend
    for lookup_id in "abac":  # "a" was asked about again after "b"
        backend.lookup(first, lookup_id=lookup_id)
    assert list(backend._found_chunks) == ["a", "c"]


@pytest.mark.parametrize(
    "slots, size, looks", [(6, 128, [7]), (1, 128, [6, 1]), (2, 2, [4, 3])]
)
def test_prompts_that_part_inside_a_chunk_are_stored_by_two_saves(
    lazy, cluster, make_worker, monkeypatch, slots, size, looks
):
    """They share its first block, and a save cannot read one block twice: the
    chunks behind the one that has to wait go with the first look all the same."""
    _, scheduler, pool = lazy
    scheduler._max_pending_saves = slots
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", size)
    _released(lazy, range(200, 200 + 2 * CHUNK))  # fills the first of two small saves
    seqs = [_released(lazy, p)[0] for p in (PROMPT, [*PROMPT[:-1], 99])]
    _fill(pool, vacant=8)  # room for every chunk
    scheduler._horizon, order = 32, list(pool.coldest())
    worker, stored = make_worker(namespace=scheduler._namespace)[0], []
    while requests := _step(scheduler):
        stored.append(sum(len(r.block_ids) for r in requests) // SIZE)
        assert len(requests) <= slots
        assert all(len(set(r.block_ids)) == len(r.block_ids) for r in requests)
        _save(lazy, worker, *requests)
    for seq in seqs:
        digests = prompt_chunk_hashes(seq, CHUNK)
        key = offload._key(digests, 3, namespace=scheduler._namespace)
        assert key in cluster.objects[offload.MASTER]
    assert stored == looks and list(pool.coldest()) == order


def test_demotions_leave_free_blocks_to_the_requests(lazy):
    _, scheduler, pool = lazy
    scheduler._horizon = 32
    _released(lazy)
    _fill(pool)
    free = pool.num_free
    while _step(scheduler):
        pass
    assert scheduler.has_pending_work() and pool.num_free >= free // 4


@pytest.mark.parametrize("stored", [True, False])
def test_saves_go_on_until_the_horizon_is_clean_or_a_drain(lazy, monkeypatch, stored):
    """Also while nothing is allocated: a long prompt allocates all its blocks
    first, and saves catch up as it prefills. None may leave inside a forward, and
    an engine that stops, sleeps or pauses waits for pending work to end."""
    _, scheduler, pool = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._horizon, scheduler._max_pending_saves = 32, 1  # each look leaves more
    _released(lazy)
    _fill(pool)
    for _ in range(4):
        [request] = _step(scheduler)
        assert scheduler.has_pending_work()
        _report(lazy, request, stored=stored)
        scheduler._saves_paused_until = 0.0
        for build in (scheduler.build_load_meta, scheduler.build_drain_meta) * 8:
            assert not build().requests
        assert not scheduler.has_pending_work()
    assert bool(_step(scheduler)) is not stored  # a failed chunk is still to go


def test_saves_start_in_time_after_a_cache_reset(lazy, monkeypatch):
    """It makes the cold end vacant: what fills it again was not looked at."""
    _, scheduler, pool = lazy
    scheduler._horizon = 16  # looked at again after one more eviction
    _released(lazy, range(8 * CHUNK))
    _fill(pool)
    while requests := _step(scheduler):  # until all of the cold end was looked at
        _report(lazy, *requests)
    with monkeypatch.context() as patch:
        patch.setattr(pool, "coldest", None)
        assert not _step(scheduler)  # nothing more was evicted: no look
    evicted = pool.blocks_evicted
    pool.clear_index()
    assert not _step(scheduler)
    _released(lazy, range(8 * CHUNK))
    assert pool.blocks_evicted == evicted
    assert _step(scheduler)


def test_failed_demotions_are_tried_again_after_a_pause(lazy, monkeypatch, caplog):
    """A longer one each time, counted once for the saves that fail together."""
    caplog.set_level("INFO", "atom")
    _, scheduler, pool = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._horizon = 32
    _, table = _released(lazy)
    for pause in (1, 2, 4, 0):
        scheduler._saves_paused_until = 0.0
        requests = _step(scheduler)
        assert len(requests) == 4
        assert {b for r in requests for b in r.block_ids} == set(table)
        if not pause:  # another one failed meanwhile: a stored save ends the pause
            scheduler._saves_paused_until = time.monotonic() + 9
        _report(lazy, *requests, stored=not pause)
        left = scheduler._saves_paused_until - time.monotonic()
        assert round(max(left, 0)) == pause and set(table) <= pool._free
        scheduler._next_log = 0.0
        caplog.clear()
        assert _step(scheduler) == []  # paused, or all of them stored
        assert "[OFFLOAD-LAZY]" in caplog.text
    assert scheduler.total_saved_tokens == 4 * CHUNK


@pytest.mark.parametrize("report", ["none", "failed", "a rank still reads", "read"])
def test_blocks_some_rank_may_still_read_are_held_for_the_abandon_window(
    lazy, monkeypatch, report
):
    engine, scheduler, pool = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._max_pending_saves = 1
    _, table = _released(lazy)
    request = _demotion(lazy)
    save = request.save_operation
    if report == "failed":
        _complete(lazy, _store(save, False))
        scheduler._saves_paused_until = 0.0
    elif report == "a rank still reads":
        _complete(lazy, replace(offload._quiescent(save), succeeded=False))
    elif report == "read":  # each chunk by every rank, but the Store does not answer
        _complete(lazy, offload._safe(save, 0))
    # It counts as one of the saves in flight until then.
    assert not set(request.block_ids) & pool._free and not _step(scheduler)
    engine._reconcile_stalled_deferred_saves()
    assert not set(request.block_ids) & pool._free and scheduler.has_pending_work()
    late = time.monotonic() + scheduler.save_abandon_timeout_s() + 1
    monkeypatch.setattr(time, "monotonic", lambda: late)
    engine._reconcile_stalled_deferred_saves()
    assert set(table) <= pool._free and not scheduler.has_pending_work()
    _complete(lazy, _store(save))  # after all
    assert set(table) <= pool._free and not scheduler._stored_at
    assert _step(scheduler)


def test_a_hit_starts_where_hbms_ends(lazy):
    _, scheduler, pool = lazy
    _, table = _released(lazy)
    later = _request(range(4 * CHUNK + 3))
    sid, found = str(later.id), scheduler._lookup_client.backend._found_chunks
    scheduler._begin_load_lifecycle(later)
    scheduler._remember_tier_hit(later, sid, 0)  # counted from chunk 0

    def answer(*chunks_in_store):
        found[sid] = bytes(chunks_in_store)
        looks = range(envs.OFFLOAD_LOOKUP_MEMO_STEPS + 2)  # however often
        hits = {scheduler.get_num_new_matched_tokens(later)[0] for _ in looks}
        assert hits == {scheduler.peek_prefix_for_order(later)}
        return hits.pop()

    assert answer(0, 0, 0, 0) == 0  # HBM holds it all, the Store nothing
    for block in table[2 * SIZE :]:
        pool.allocate(block)
    assert answer(0, 0, 1, 1) == 4 * CHUNK
    assert answer(0, 0, 1, 0) == 3 * CHUNK
    assert sid in scheduler._load_specs
    scheduler._handoff_loads.add(sid)  # as when HBM's run ends inside a chunk
    assert answer(1, 1, 0, 1) == 0  # nothing past what HBM holds
    # Nor the load it armed.
    assert sid not in scheduler._load_specs and sid not in scheduler._handoff_loads
    assert answer(0, 0, 1, 1) == 4 * CHUNK
    del found[sid]  # the row went to the cap
    assert scheduler.get_num_new_matched_tokens(later) == (0, False)
    assert sid not in scheduler._load_specs


def _waiting(lazy):
    """A request over a released prompt whose lookup answered while it queues."""
    _, table = _released(lazy)
    waiting = _request(range(4 * CHUNK + 3))
    offload._await_store_lookup(lazy[1], waiting)
    return table, waiting, str(waiting.id)


def test_a_prefix_evicted_while_its_request_queues_is_asked_for_again(
    lazy, make_worker, monkeypatch
):
    """The Store is asked on arrival, when HBM still holds the prefix and the
    Store nothing; by admission the prefix has moved from one to the other."""
    monkeypatch.setenv("OFFLOAD_LOOKUP_DEFER_S", "60")
    _, scheduler, pool = lazy
    table, waiting, sid = _waiting(lazy)
    assert not scheduler.lookup_pending(waiting)  # nothing moved: the answer holds
    scheduler._get_num_new_matched_tokens(waiting)
    scheduler._load_specs[sid] = SimpleNamespace(lmcache_cached_tokens=CHUNK)
    worker, _ = make_worker(config=scheduler._config, namespace=scheduler._namespace)
    _save(lazy, worker, _demotion(lazy))
    for block in table[SIZE:]:  # chunks 1 to 3 leave HBM
        pool.allocate(block)
    client = scheduler._lookup_client
    asked = client.query_started(sid)
    scheduler._lookup_defer_since[sid] = 1.0
    scheduler._lookup_in_flight(waiting)
    # A start that moves at every look is one wait.
    assert scheduler._lookup_defer_since[sid] == 1.0
    assert sid not in scheduler._load_specs
    offload._await_store_lookup(scheduler, waiting)
    assert client.query_started(sid) > asked
    assert not scheduler.lookup_pending(waiting)
    assert scheduler._get_num_new_matched_tokens(waiting) == (4 * CHUNK, True)
    assert scheduler._counts["lookups_again"] == 1
    scheduler.request_finished(waiting)
    assert client.backend.found_chunks(sid) is None


def test_an_answer_that_comes_after_its_request_ended_is_dropped(lazy, monkeypatch):
    client, seq = lazy[1]._lookup_client, _request(PROMPT)
    asked, answers = threading.Event(), threading.Event()

    def ask(keys):
        asked.set()
        return [1] * len(keys) if answers.wait(offload.WAIT_S) else None

    monkeypatch.setattr(client.backend, "_ask", ask)
    client.submit(seq, str(seq.id))
    query = client.pending[str(seq.id)]
    assert asked.wait(offload.WAIT_S)
    lazy[1].request_finished(seq)
    answers.set()
    assert query.result(offload.WAIT_S) == 4 * CHUNK
    assert not client.backend._found_chunks


@pytest.mark.parametrize("by", ["prefetch_lookups", "lookup_pending"])
def test_an_answer_older_than_its_lease_is_asked_for_again(lazy, monkeypatch, by):
    scheduler = lazy[1]
    _, waiting, sid = _waiting(lazy)
    client, ask = scheduler._lookup_client, getattr(scheduler, by)
    about = [waiting] if by == "prefetch_lookups" else waiting
    waiting.block_table = [0]  # as a load that has landed leaves it
    client.asked_at[sid] -= 30  # of the 60 the fixture sets
    ask(about)
    client.asked_at[sid] -= 30
    # Not one whose load is out, has landed or failed, nor while the Store answers.
    for hold in (
        lambda m: m.setattr(waiting, "status", SequenceStatus.WAITING_FOR_REMOTE_KVS),
        lambda m: m.setattr(waiting, "offload_loaded", True),
        lambda m: m.setitem(scheduler._load_failed_seqs, sid, waiting),
        lambda m: m.setattr(client, "is_pending", lambda _: True),
    ):
        with monkeypatch.context() as patch:
            hold(patch)
            ask(about)
        assert scheduler._counts["lookups_again"] == 0
    # A wait that stopped looking left its clock: it is not the new query's.
    scheduler._lookup_defer_since[sid] = 0.0
    ask(about)
    assert scheduler._counts["lookups_again"] == 1
    assert scheduler._lookup_defer_since.get(sid) != 0.0


def test_a_configured_save_cap_only_lowers_the_limit(cluster, monkeypatch):
    for cap, saves in ((None, 6), (2, 2), (9, 6)):
        extra = _extra() | ({"max_pending_saves": cap} if cap else {})
        scheduler = _make(monkeypatch, _config(extra=extra))
        scheduler.close()
        assert scheduler._max_pending_saves == saves


@pytest.mark.parametrize(
    "why, build, fields",
    [
        ("role", _config, {"role": "kv_producer"}),
        ("role", _config, {"role": "kv_consumer"}),
        ("pipeline", _config, {"pp": 2}),
        ("COEVICT_ORPHANS", _config, {}),
        ("RETAIN_WAITING_PREFIX", _config, {}),
        ("margin", _config, {"extra": _extra(session_migrate_margin=0.5)}),
        ("share_cache", _config, {"dp_load_balance": "share_cache"}),
        ("prefix_spread", _config, {"dp_load_balance": "prefix_spread"}),
        ("state images", _k3_config, {}),
        # Without the draft's ring, which the Store would keep as state images.
        ("SWA", _muse_hybrid, {"dspark": SimpleNamespace(draft_window_state=False)}),
    ],
)
def test_what_it_cannot_run_with_is_refused(cluster, monkeypatch, why, build, fields):
    monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", str(int("ORPHANS" in why)))
    monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", str(int("RETAIN" in why)))
    config = build(**fields)
    config.parallel_config = SimpleNamespace(data_parallel_size=8)
    with pytest.raises(ValueError, match=why):
        _make(monkeypatch, config)


def test_beside_a_pd_producer_a_save_goes_out_and_comes_back(lazy, monkeypatch):
    producer = multi._InheritingPDSched((0, False))
    producer.is_producer, producer.build_connector_meta = True, ConnectorMetadata
    both = multi._sched([producer, lazy[1]])
    lazy[1]._block_manager = None
    engine = _engine(monkeypatch, both)
    lazy = engine, lazy[1], engine.block_manager.kv
    _released(lazy)
    _fill(lazy[2], vacant=2)
    metas = [both.build_connector_meta() for _ in range(lazy_save._STEPS_PER_LOOK)]
    [request] = [r for meta in metas for r in meta.metas[1].requests]
    free = lazy[2].num_free
    _report(lazy, request)
    assert lazy[2].num_free == free + len(request.block_ids)


def test_what_it_asks_of_the_engine(cluster, monkeypatch, caplog):
    # One rank may take any routing: there is no other whose chunks it misses.
    scheduler = _make(monkeypatch, _config(dp_load_balance="share_cache"))
    scheduler.close()
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        _engine(monkeypatch, scheduler, enable_prefix_caching=False)
    scheduler._config.parallel_config = SimpleNamespace(data_parallel_size=8)
    # Past the pool the looks at the cold end, one per sixteenth, would be too rare.
    for affinity, asked, horizon in (("1", "0", 32 * 3 // 16), ("0", "100", 32)):
        assert "ATOM_DP_SESSION_AFFINITY" not in caplog.text
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", affinity)
        monkeypatch.setenv("ATOM_STORE_LAZY_SAVE_HORIZON", asked)
        scheduler._block_manager = None
        _engine(monkeypatch, scheduler)
        assert scheduler._horizon == horizon
    assert "ATOM_DP_SESSION_AFFINITY" in caplog.text
