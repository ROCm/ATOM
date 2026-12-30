# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_STORE_LAZY_SAVE` (`mooncake_store.lazy_save`), on CPU with the fake
Store: what is stored, when, from which blocks, and where a hit starts."""

import time
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as offload
import test_multi_connector as multi
import test_state_checkpoint as checkpoint
from test_mooncake_store_offload import BLOCK, CHUNK, _seq, _store
from test_mooncake_store_state_tier import _k3_config
from test_muse_plan_c_sa import _muse_hybrid

from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
)
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store import config as store
from atom.kv_transfer.offload.mooncake_store import lazy_save
from atom.model_engine.block_pool import PinningBlockPool
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_worker = offload.make_worker

SIZE = CHUNK // BLOCK  # blocks of a chunk
DENSE = "glm_moe_dsa"
m3_too = pytest.mark.parametrize("lazy", [DENSE, "minimax_m3"], indirect=True)
_extra = partial(offload._extra, protocol="rdma")


def _config(**fields):
    return offload._config(**{"extra": _extra(), **fields})


def _make(monkeypatch, config):
    monkeypatch.setenv("ATOM_STORE_LAZY_SAVE", "1")
    return store.store_scheduler_class(config)(config)


@pytest.fixture
def lazy(cluster, monkeypatch, request):
    model = getattr(request, "param", DENSE)
    protocol = "rdma" if model == DENSE else "tcp"  # refused for dense KV
    config = _config(extra=_extra(protocol=protocol, lease_ttl_s=60))
    config.hf_config.model_type = model
    scheduler = _make(monkeypatch, config)
    assert type(scheduler) is lazy_save.LazyMooncakeStoreScheduler
    scheduler._horizon, scheduler._min_load_tokens = 8, 0
    pool, chains = PinningBlockPool(32, cache_policy="slru"), {}

    def prefix_hit_blocks(seq):
        return [*map(pool.index_get, chains[seq.id]), None].index(None)

    scheduler._block_manager = SimpleNamespace(
        kv=pool, state_offload=None, prefix_hit_blocks=prefix_hit_blocks
    )
    yield scheduler, pool, chains
    scheduler.close()


def _released(lazy, tokens=4 * CHUNK, prompt=None):
    """A finished request: its prompt (all of it, or `prompt` tokens and an answer)
    computed, published, and let go."""
    scheduler, pool, chains = lazy
    seq = _seq(1, prompt or tokens)
    seq.block_table = [pool.pop() for _ in range(tokens // BLOCK)]
    chains[seq.id] = [1000 + i for i in range(tokens // BLOCK)]
    for b, h in zip(seq.block_table, chains[seq.id]):
        pool.allocate(b)
        pool.publish(b, h, b"")
    seq.num_cached_tokens = tokens
    scheduler._note_released(seq)
    pool.free_many(reversed(seq.block_table))
    return seq


def _step(scheduler):
    """What the next look at the cold end stores."""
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


def _save(scheduler, worker, *requests):
    for request in requests:
        worker._do_save_req(request)
    scheduler.process_completions(worker.get_finished())


def _report(scheduler, request, stored=True):
    """What the workers say of a save none of them reads for any more."""
    scheduler.connector_completion(_store(request.save_operation, stored))
    if not stored:
        scheduler.connector_completion(offload._quiescent(request.save_operation))


def test_a_request_stores_its_own_prompt_only_without_the_switch(lazy, monkeypatch):
    monkeypatch.delenv("ATOM_STORE_LAZY_SAVE")
    eager = store.store_scheduler_class(_config())(_config())
    assert type(eager) is offload.MooncakeStoreOffloadScheduler
    for scheduler in (eager, lazy[0]):
        seq = _seq(1, 4 * CHUNK)
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = 4 * CHUNK
        # In a drain too, as before.
        drained, stepped = scheduler.build_drain_meta().requests, _step(scheduler)
        assert bool(drained) is (scheduler is eager)
        assert bool(drained + stepped) is (scheduler is eager)
        assert scheduler.should_defer_free(seq) is (scheduler is eager)
    eager.close()


@m3_too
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
    # Without them no worker reads the blocks, or not within the abandon window.
    assert request.dispatched_at == scheduler._pinned[request.save_operation][1]
    assert request.dispatch_clock == lazy_save.monotonic_clock_id()
    assert _step(scheduler) == [] and scheduler.has_pending_work()  # once
    setup = {"config": scheduler._config, "namespace": scheduler._namespace}
    _save(scheduler, make_worker(**setup)[0], request)
    assert not scheduler.has_pending_work()
    assert list(pool.coldest()) == table[::-1]  # back where they were
    assert pool.lookup(chains[first.id][-1]) == table[-1]  # still a hit
    digests = prompt_chunk_hashes(first, CHUNK)
    assert set(cluster.objects[offload.MASTER]) == {
        offload._key(digests, c, namespace=scheduler._namespace) for c in (1, 2, 3)
    }
    assert scheduler.total_saved_tokens == 3 * CHUNK
    backend = scheduler._lookup_client.backend
    backend._world = 2  # a chunk counts once every rank has it
    for rank, held in ((0, [0, 0, 0, 0]), (1, [0, 1, 1, 1])):
        make_worker(rank=rank, world=2, **setup)[0]._do_save_req(request)
        backend.lookup(first, lookup_id="x")
        assert backend.presence["x"] == bytes(held)


def test_a_chunk_a_block_of_which_was_reused_is_not_stored(lazy):
    last = _released(lazy).block_table[3 * SIZE :]
    _evict(lazy[1], last[:1])  # its other blocks are still the indexed copies
    stored = _demotion(lazy).block_ids
    assert stored and not set(stored) & set(last)


def test_generated_tokens_are_not_stored(lazy):
    """A request preempted while it decoded computes its answer again as a prefix,
    and no digest names those chunks: a save would put each under a wrong key."""
    scheduler, pool, _ = lazy
    scheduler._horizon = 32
    seq = _released(lazy, 4 * CHUNK, prompt=3 * CHUNK)
    _fill(pool)
    [request] = _step(scheduler)
    assert set(request.block_ids) == set(seq.block_table[: 3 * SIZE])
    digests = prompt_chunk_hashes(seq, CHUNK)
    assert request.chunk_hashes == digests[32:48] + digests[16:32] + digests[:16]


def test_what_is_remembered_of_the_store_is_bounded(lazy, monkeypatch):
    scheduler, _, _ = lazy
    monkeypatch.setattr(lazy_save, "_STORED_CAP", 2)
    module = "atom.kv_transfer.offload.mooncake_store.scheduler"
    monkeypatch.setattr(f"{module}._FOUND_IMAGES_CAP", 2)
    first, request = _released(lazy), _demotion(lazy)
    _report(scheduler, request)
    kept = [request.chunk_hashes[i : i + 16] for i in (16, 32)]
    assert list(scheduler._stored_at) == kept  # the last two of three
    for lookup_id in "abac":  # "a" was asked about again after "b"
        scheduler._lookup_client.backend.lookup(first, lookup_id=lookup_id)
    assert list(scheduler._presence) == ["a", "c"]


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
    lazy, cluster, make_worker, slots
):
    """They share its first block, and a save cannot read one block twice."""
    scheduler, pool, _ = lazy
    scheduler._max_saves = slots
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
        assert len(requests) <= slots
        pinned = {b for request in requests for b in request.block_ids}
        assert scheduler.pinned_save_blocks() == len(pinned)
        assert all(len(set(r.block_ids)) == len(r.block_ids) for r in requests)
        _save(scheduler, worker, *requests)
    for seq in (first, second):
        digests = prompt_chunk_hashes(seq, CHUNK)
        key = offload._key(digests, 3, namespace=scheduler._namespace)
        assert key in cluster.objects[offload.MASTER]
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


@pytest.mark.parametrize("build", ["build_load_meta", "build_drain_meta"])
@pytest.mark.parametrize("stored", [True, False])
def test_saves_go_on_until_the_horizon_is_clean_or_a_drain(
    lazy, monkeypatch, build, stored
):
    """Also while nothing is allocated: a long prompt allocates all its blocks
    first, and saves catch up as it prefills. None may leave inside a forward, and
    an engine that stops, sleeps or pauses waits for pending work to end."""
    scheduler, pool, _ = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._horizon, scheduler._max_saves = 32, 1  # each look leaves more
    _released(lazy)
    _fill(pool)
    for _ in range(4):
        [request] = _step(scheduler)
        assert scheduler.has_pending_work()
        _report(scheduler, request, stored)
        scheduler._saves_paused_until = 0.0
        for _ in range(2 * lazy_save._EVERY):
            assert not getattr(scheduler, build)().requests
        assert not scheduler.has_pending_work()
    assert bool(_step(scheduler)) is not stored  # a failed chunk is still to go


def test_saves_start_in_time_after_a_cache_reset(lazy):
    """It makes the cold end vacant: what fills it again was not looked at."""
    scheduler, pool, _ = lazy
    scheduler._horizon = 16  # looked at again after one more eviction
    _released(lazy, 8 * CHUNK)
    _fill(pool)
    while requests := _step(scheduler):  # until all of the cold end was looked at
        for request in requests:
            _report(scheduler, request)
    evicted = pool.blocks_evicted
    pool.clear_index()
    assert not _step(scheduler)
    _released(lazy, 8 * CHUNK)
    assert pool.blocks_evicted == evicted
    assert _step(scheduler)


def test_failed_demotions_are_tried_again_after_a_pause(lazy, monkeypatch, caplog):
    """A longer one each time, counted once for the saves that fail together."""
    caplog.set_level("INFO", "atom")
    scheduler, pool, _ = lazy
    monkeypatch.setattr(lazy_save, "_CHUNKS_PER_SAVE", 1)
    scheduler._horizon = 32
    table = _released(lazy).block_table
    for pause in (1, 2, 4, 0):
        scheduler._saves_paused_until = 0.0
        requests = _step(scheduler)
        assert {b for r in requests for b in r.block_ids} == set(table)
        if not pause:  # another one failed meanwhile: a stored save ends the pause
            scheduler._saves_paused_until = time.monotonic() + 9
        for request in requests:
            _report(scheduler, request, stored=not pause)
        left = scheduler._saves_paused_until - time.monotonic()
        assert round(max(left, 0)) == pause and set(table) <= pool._free
        scheduler._next_log = 0.0
        caplog.clear()
        assert _step(scheduler) == []  # paused, or all of them stored
        assert "[OFFLOAD-LAZY]" in caplog.text
    assert scheduler.total_saved_tokens == 4 * CHUNK


@pytest.mark.parametrize("report", ["none", "failed", "a rank still reads"])
def test_blocks_some_rank_may_still_read_are_held_for_the_abandon_window(
    lazy, monkeypatch, report
):
    scheduler, pool, _ = lazy
    first = _released(lazy)
    request = _demotion(lazy)
    save = request.save_operation
    if report == "failed":
        scheduler.connector_completion(_store(save, False))
    elif report != "none":
        still = replace(offload._quiescent(save), succeeded=False)
        scheduler.connector_completion(still)
    scheduler.build_drain_meta()
    assert not set(request.block_ids) & pool._free
    late = time.monotonic() + scheduler.save_abandon_timeout_s() + 1
    monkeypatch.setattr(lazy_save.time, "monotonic", lambda: late)
    scheduler.build_drain_meta()
    assert set(first.block_table) <= pool._free and not scheduler.has_pending_work()
    scheduler.connector_completion(_store(save))  # after all
    assert set(first.block_table) <= pool._free and not scheduler._stored_at


@m3_too
def test_a_hit_starts_where_hbms_ends(lazy):
    scheduler, pool, chains = lazy
    seq = _released(lazy)
    later = _seq(1, 4 * CHUNK + 3)
    chains[later.id] = chains[seq.id]
    sid = str(later.id)
    scheduler._begin_load_lifecycle(later)
    scheduler._remember_tier_hit(later, sid, 0)  # counted from chunk 0

    def answer(chunks_in_store):
        scheduler._presence[sid] = bytes(chunks_in_store)
        scheduler._hit_save_floors.pop(sid, None)
        ranked_by = scheduler.peek_prefix_for_order(later)
        hit = scheduler.get_num_new_matched_tokens(later)[0]
        assert ranked_by == hit
        return hit

    assert answer([0, 0, 0, 0]) == 0  # HBM holds it all, the Store nothing
    _evict(pool, seq.block_table[2 * SIZE :])
    assert answer([0, 0, 1, 1]) == 4 * CHUNK
    assert answer([0, 0, 1, 0]) == 3 * CHUNK
    assert sid in scheduler._load_specs
    assert answer([1, 1, 0, 1]) == 0  # nothing past what HBM holds
    assert sid not in scheduler._load_specs  # nor the load it armed
    assert answer([0, 0, 1, 1]) == 4 * CHUNK
    del scheduler._presence[sid]  # the row went to the cap
    assert scheduler.get_num_new_matched_tokens(later) == (0, False)
    assert sid not in scheduler._load_specs


def _waiting(lazy):
    """A request over a released prompt whose lookup answered while it queues."""
    scheduler, _, chains = lazy
    first = _released(lazy)
    waiting = _seq(2, 4 * CHUNK + 3, status=SequenceStatus.WAITING)
    chains[waiting.id] = chains[first.id]
    offload._await_store_lookup(scheduler, waiting)
    return first, waiting, str(waiting.id)


@m3_too
@pytest.mark.parametrize("armed", [False, True])
def test_a_prefix_evicted_while_its_request_queues_is_asked_for_again(
    lazy, make_worker, armed
):
    """The Store is asked on arrival, when HBM still holds the prefix and the
    Store nothing; by admission the prefix has moved from one to the other."""
    scheduler, pool, _ = lazy
    first, waiting, sid = _waiting(lazy)
    assert not scheduler.lookup_pending(waiting)  # nothing moved: the answer holds
    if armed:
        scheduler._get_num_new_matched_tokens(waiting)
        scheduler._load_specs[sid] = SimpleNamespace(lmcache_cached_tokens=CHUNK)
    worker, _ = make_worker(config=scheduler._config, namespace=scheduler._namespace)
    _save(scheduler, worker, _demotion(lazy))
    _evict(pool, first.block_table[SIZE:])  # chunks 1 to 3 leave HBM
    asked = scheduler._lookup_client.query_started(sid)
    scheduler.lookup_pending(waiting)
    assert sid not in scheduler._load_specs
    offload._await_store_lookup(scheduler, waiting)
    assert scheduler._lookup_client.query_started(sid) > asked
    assert not scheduler.lookup_pending(waiting)
    assert scheduler._get_num_new_matched_tokens(waiting) == (4 * CHUNK, True)
    assert scheduler._counts["asked_again"] == 1
    scheduler.request_finished(waiting)
    assert sid not in scheduler._presence


@pytest.mark.parametrize("looks", [1, envs.OFFLOAD_LOOKUP_MEMO_STEPS + 2])
def test_an_answer_lasts_however_often_it_is_looked_at(lazy, make_worker, looks):
    """HBM and the Store hold the prefix when its request arrives, and HBM loses it
    after `looks` looks, while the request waits for blocks. A look without an answer
    would admit it to compute what the Store holds, or what a load still armed then
    writes to the same blocks."""
    scheduler, pool, chains = lazy
    first = _released(lazy)
    worker, _ = make_worker(config=scheduler._config, namespace=scheduler._namespace)
    _save(scheduler, worker, _demotion(lazy))  # chunks 1 to 3
    waiting = _seq(2, 4 * CHUNK + 3, status=SequenceStatus.WAITING)
    chains[waiting.id] = chains[first.id]
    offload._await_store_lookup(scheduler, waiting)

    def answers(times):
        for _ in range(times):
            assert not scheduler.lookup_pending(waiting)
            yield scheduler.get_num_new_matched_tokens(waiting)
            scheduler.build_connector_meta()

    assert set(answers(looks)) == {(0, False)}
    _evict(pool, first.block_table[SIZE:])
    assert set(answers(envs.OFFLOAD_LOOKUP_MEMO_STEPS + 2)) == {(4 * CHUNK, True)}
    waiting.block_table = list(range(4 * SIZE + 1))
    waiting.num_cached_tokens = CHUNK
    scheduler.update_state_after_alloc(waiting)
    requests = scheduler.build_connector_meta().requests
    assert [r.req_id for r in requests if r.load_spec] == [waiting.id]


def test_a_request_preempted_before_its_load_asks_without_one(lazy, monkeypatch):
    """HBM's run ends inside a chunk: the request is to compute the rest of it, then
    load. Preempted on the way, it is looked at before the Store answered again."""
    scheduler, pool, _ = lazy
    first, waiting, sid = _waiting(lazy)
    assert scheduler.get_num_new_matched_tokens(waiting) == (0, False)
    scheduler.build_connector_meta()
    _evict(pool, first.block_table[SIZE + 1 :])
    scheduler._presence[sid] = bytes([0, 1, 1, 1])
    assert scheduler.get_num_new_matched_tokens(waiting) == (4 * CHUNK, True)
    waiting.num_cached_tokens = CHUNK + BLOCK
    scheduler.update_state_after_alloc(waiting)
    assert not scheduler.should_park_for_load_after_alloc(waiting)
    assert sid in scheduler._load_specs and sid in scheduler._handoff_loads
    waiting.num_cached_tokens = 0
    monkeypatch.setattr(scheduler._lookup_client, "lookup", lambda *_, **__: None)
    assert scheduler.get_num_new_matched_tokens(waiting) == (0, False)
    assert sid not in scheduler._load_specs and sid not in scheduler._handoff_loads


@pytest.mark.parametrize("by", ["prefetch_lookups", "lookup_pending"])
def test_an_answer_older_than_its_lease_is_asked_for_again(lazy, monkeypatch, by):
    scheduler, _, _ = lazy
    _, waiting, sid = _waiting(lazy)
    client, ask = scheduler._lookup_client, getattr(scheduler, by)
    about = [waiting] if by == "prefetch_lookups" else waiting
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
        assert scheduler._counts["asked_again"] == 0
    asked = client.query_started(sid)
    # A wait that stopped looking left its clock: it is not the new query's.
    scheduler._lookup_defer_since[sid] = 0.0
    ask(about)
    assert scheduler._counts["asked_again"] == 1
    assert scheduler._lookup_defer_since.get(sid) != 0.0
    offload._await_store_lookup(scheduler, waiting)
    assert client.query_started(sid) > asked


def test_a_lease_shorter_than_a_step_holds_no_request_for_good(lazy, monkeypatch):
    """Every look then asks again, and all of them are one wait."""
    scheduler, now, asked = lazy[0], [0.0], [0.0]
    scheduler._store_cfg = replace(scheduler._store_cfg, lease_ttl_s=1e-3)
    waiting = _seq(2, CHUNK + 1, status=SequenceStatus.WAITING)
    client = SimpleNamespace(  # it answers between two looks
        is_pending=lambda sid: asked[0] == now[0],
        poll=lambda sid: False,
        query_started=lambda sid: asked[0],
        submit=lambda seq, sid: asked.__setitem__(0, now[0]),
    )
    held = []
    with monkeypatch.context() as patch:
        patch.setattr(scheduler, "_lookup_client", client)
        patch.setattr(lazy_save.time, "monotonic", lambda: now[0])
        for _ in range(4):
            now[0] += 0.4 * envs.OFFLOAD_LOOKUP_DEFER_S
            held.append(scheduler.lookup_pending(waiting))
    assert held == [True, True, True, False]


@pytest.mark.parametrize("cap, saves", [(None, 6), (2, 2), (9, 6)])
def test_a_configured_save_cap_only_lowers_the_limit(cluster, monkeypatch, cap, saves):
    extra = _extra() | ({} if cap is None else {"max_pending_saves": cap})
    scheduler = _make(monkeypatch, _config(extra=extra))
    scheduler.close()
    assert scheduler._max_saves == saves


def _bound(monkeypatch, *, ranks=1, **config):
    # One rank may take any routing: there is no other whose chunks it misses.
    scheduler = _make(monkeypatch, _config(dp_load_balance="share_cache"))
    scheduler._config.parallel_config = SimpleNamespace(data_parallel_size=ranks)
    bm = checkpoint.make_block_manager(
        checkpoint.paged_copy_config(num_kvcache_blocks=16, **config),
        state_runtime=checkpoint.PAGED_COPY_RUNTIME,
        kv_connector=scheduler,
    )
    return scheduler, bm


def test_a_released_request_is_stored_through_the_real_block_manager(
    cluster, monkeypatch
):
    """Admission, release and demotion with the engine's own block manager: the
    release hook is what the whole policy hangs on."""
    monkeypatch.setenv("ATOM_STORE_LAZY_SAVE_HORIZON", "10")
    scheduler, bm = _bound(monkeypatch)
    scheduler.bind_block_manager(bm)
    assert scheduler._horizon == 10
    seq = checkpoint.stateful_seq(list(range(4 * CHUNK)))
    checkpoint.run_prompt(bm, seq)
    seq.num_cached_tokens = seq.num_prompt_tokens
    digests, last = prompt_chunk_hashes(seq, CHUNK), seq.block_table[-1]
    bm.deallocate(seq)
    [request] = _step(scheduler)
    scheduler.close()
    assert request.chunk_hashes[:16] == digests[48:]  # its tail first
    # HBM holds all of the prompt a load could bring, whatever the Store holds.
    again = checkpoint.stateful_seq(list(range(4 * CHUNK)))
    longer = checkpoint.stateful_seq(list(range(4 * CHUNK + 3)))
    scheduler._presence[str(again.id)] = b"\1" * 4
    assert scheduler._answer_from_tier_hit(again, str(again.id), 0) == (0, False)
    assert scheduler._first_missing_chunk(longer) == 4
    _report(scheduler, request)
    _evict(bm.kv, [last])
    assert scheduler._first_missing_chunk(longer) == 3


def test_beside_a_pd_producer_a_request_is_stored_after_its_send(cluster, monkeypatch):
    """Under `multi`, through the engine's own scheduler: the producer holds the
    blocks of a finished request until they are sent."""
    monkeypatch.setenv("ATOM_STORE_LAZY_SAVE_HORIZON", "40")
    scheduler = _make(monkeypatch, _config())
    once = offload.SamplingParams(max_tokens=1)
    seq = offload.Sequence(list(range(4 * CHUNK)), BLOCK, sampling_params=once)
    producer, sending = multi._InheritingPDSched((0, False)), {seq.id}
    producer.is_producer = True
    producer.should_defer_free = lambda seq: seq.id in sending
    producer.send_finished = sending.discard
    producer.build_connector_meta = ConnectorMetadata
    both = multi._sched([producer, scheduler])
    monkeypatch.setattr("atom.utils.forward_context.get_kvconnector", lambda *_: both)
    engine = offload.Scheduler(
        offload.MockConfig(num_kvcache_blocks=40, enable_prefix_caching=True)
    )

    def stored(build):
        metas = [build() for _ in range(lazy_save._EVERY)]
        return [request for meta in metas for request in meta.metas[1].requests]

    engine.add(seq)
    batch, _ = engine.schedule()
    output = offload.ScheduledBatchOutput(
        req_ids=[seq.id],
        token_ids=[(7,)],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    engine.postprocess([seq], output, batch=batch)
    assert seq.id in engine.deferred_free_blocks
    engine._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending={seq.id}))
    assert seq.id not in engine.deferred_free_blocks  # no save of its own holds it
    assert not stored(both.build_drain_meta)
    [request] = stored(both.build_connector_meta)
    assert request.req_id == lazy_save.LAZY_SAVE_REQ_ID
    assert len(request.block_ids) == 4 * SIZE
    scheduler.close()


@pytest.mark.parametrize(
    "why, build, fields",
    [
        ("role", _config, {"role": "kv_producer"}),
        ("pipeline", _config, {"pp": 2}),
        ("COEVICT_ORPHANS", _config, {}),
        ("RETAIN_WAITING_PREFIX", _config, {}),
        ("margin", _config, {"extra": _extra(session_migrate_margin=0.5)}),
        ("protocol tcp", _config, {"extra": _extra(protocol="tcp")}),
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


def test_the_horizon_is_at_most_the_pool(cluster, monkeypatch):
    """Beyond it the looks at the cold end, one per sixteenth, would be too rare."""
    monkeypatch.setenv("ATOM_STORE_LAZY_SAVE_HORIZON", "1000000")
    scheduler, bm = _bound(monkeypatch)
    scheduler.bind_block_manager(bm)
    scheduler.close()
    assert scheduler._horizon == bm.kv.num_usable_blocks


def test_an_engine_without_prefix_caching_is_refused(cluster, monkeypatch):
    scheduler, bm = _bound(monkeypatch, enable_prefix_caching=False)
    with pytest.raises(ValueError, match="enable_prefix_caching"):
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
