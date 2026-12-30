# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STORE_UNCAPPED_SAVES: the KV-store scheduler's saves, batch by batch.

Under PP the save frontier moves as each batch is dispatched. With the switch a
store save per batch rides the next metadata, behind the forward that computed
it, however many of the request's earlier saves are in flight. Without it a
request has one save in flight, and a state tier's KV saves share its stores'
bound."""

from __future__ import annotations

import itertools
import random
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as offload
import test_mooncake_store_state_tier as state_tier
import test_offload_early_block_release as lmcache

from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.kv_store.scheduler import (
    _SAVE_RETRY_BASE_S,
    _SAVE_RETRY_MAX_S,
)
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateScheduler,
)
from atom.model_engine import f1_diag

aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_worker = offload.make_worker
scheduler_clock = offload.scheduler_clock
CHUNK = offload.CHUNK


@pytest.fixture(autouse=True)
def uncapped_saves(monkeypatch):
    """A test of the default clears it."""
    monkeypatch.setenv("ATOM_STORE_UNCAPPED_SAVES", "1")


@pytest.fixture
def store_scheduler(cluster):
    built = []

    def build(config, cls=MooncakeStoreOffloadScheduler):
        scheduler = cls(config)
        built.append(scheduler)
        return scheduler

    yield build
    for scheduler in built:
        scheduler.close()


@pytest.fixture
def store_with_worker(store_scheduler, make_worker):
    """A producer's scheduler, a worker of it over the fake Store, and the
    worker's GPU connector."""
    config = offload._config("kv_producer")
    worker, gpu = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    return store_scheduler(config), worker, gpu


def _run_saves(scheduler, worker, saves):
    """The worker runs ``saves``; the scheduler takes its reports at once."""
    for request in saves:
        worker._guard("save", worker._do_save_req, request)
    scheduler.process_completions(worker.get_finished())


def _save_each_batch(scheduler, seq, ends):
    """One build per dispatched batch ending at each of ``ends``; its saves."""
    saves = []
    for end in ends:
        seq.num_cached_tokens = end
        saves.append([r for r in scheduler.build_connector_meta().requests])
    return saves


def _stored(scheduler, operation, ok=True, quiescent=True):
    completions = {offload._store(operation, ok)}
    if quiescent:
        completions.add(offload._quiescent(operation))
    scheduler.process_completions(
        KVConnectorOutput(
            finished_saving={operation}, connector_completions=completions
        )
    )


def _quiesced(scheduler, operation):
    scheduler.process_completions(
        KVConnectorOutput(connector_completions={offload._quiescent(operation)})
    )


def test_each_batch_is_saved_while_the_requests_earlier_saves_are_in_flight(
    store_scheduler,
):
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(95, 48)  # six chunks over three batches
    scheduler.update_state_after_alloc(seq)
    saves = _save_each_batch(scheduler, seq, (16, 32, 48))

    # Each batch's chunks, and only those: no save covers two forwards.
    for (request,), start in zip(saves, (0, 16, 32)):
        assert request.save_spec.skip_leading_tokens == start
        assert len(request.chunk_hashes) == (start + 16) // CHUNK * DIGEST_BYTES
    first, second, third = (request.save_operation for (request,) in saves)
    assert scheduler._saves_in_flight(str(seq.id)) == [first, second, third]
    # They complete in any order; the request is held until the last one.
    scheduler.request_finished(seq)
    for operation in (third, first):
        _stored(scheduler, operation)
        assert scheduler.should_defer_free(seq)
    _stored(scheduler, second)
    assert not scheduler.should_defer_free(seq)
    assert not scheduler._save_inflight and not scheduler.has_pending_work()


def test_a_failed_save_is_retried_once_the_requests_saves_settled(store_scheduler):
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(96, 40)  # five chunks, one a batch
    scheduler.update_state_after_alloc(seq)
    saves = _save_each_batch(scheduler, seq, (8, 16, 24, 32, 40))
    ops = [request.save_operation for (request,) in saves]
    assert len(ops) == 5  # five in flight at once

    _stored(scheduler, ops[0])
    _stored(scheduler, ops[2], ok=False)
    # The store now holds chunks 0 and maybe 1, 3, 4: the frontier is back at
    # chunk 2, and nothing is re-saved while a save above it is in flight.
    assert scheduler._save_tracker[str(seq.id)][1] == 16
    assert scheduler.build_connector_meta().requests == []
    for index in (4, 1):
        _stored(scheduler, ops[index])
        assert scheduler.build_connector_meta().requests == []
    _stored(scheduler, ops[3])
    [retry] = scheduler.build_connector_meta().requests
    assert retry.save_spec.skip_leading_tokens == 16
    assert len(retry.chunk_hashes) == 5 * DIGEST_BYTES


def test_a_state_tier_store_holds_the_request_until_its_last_save(
    store_scheduler, monkeypatch
):
    """The layout with a state tier: no early release, a save's one terminal
    is its `finished_saving`."""
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    scheduler = store_scheduler(
        state_tier._k3_config("kv_producer", pp=8), MooncakeStoreStateScheduler
    )
    assert not scheduler._early_release
    seq = offload._seq(97, 32)
    scheduler.update_state_after_alloc(seq)
    saves = _save_each_batch(scheduler, seq, (8, 16, 24, 32))
    ops = [request.save_operation for (request,) in saves]
    assert len(ops) == 4 and len(scheduler._all_saves_in_flight()) == 4
    # The stall clock ages every save in flight, not only each request's oldest.
    scheduler._refresh_save_stall()
    assert set(scheduler._save_inflight_since) == set(ops)
    scheduler.request_finished(seq)
    for operation in (ops[3], ops[0], ops[2]):
        scheduler.process_completions(KVConnectorOutput(finished_saving={operation}))
        assert scheduler.should_defer_free(seq)
    scheduler.process_completions(KVConnectorOutput(finished_saving={ops[1]}))
    assert not scheduler.should_defer_free(seq)
    assert len(scheduler._all_saves_in_flight()) == 0


def test_an_abandoned_request_drops_every_save_in_flight(store_scheduler):
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(98, 24)
    scheduler.update_state_after_alloc(seq)
    saves = _save_each_batch(scheduler, seq, (8, 16, 24))
    assert len([r for batch in saves for r in batch]) == 3
    scheduler.abandon_save(seq.id)
    assert len(scheduler._all_saves_in_flight()) == 0
    assert scheduler.get_statistics()["saves_pending"] == 0
    assert not scheduler.should_defer_free(seq)


def test_an_lmcache_transport_keeps_one_save_of_a_request_in_flight(monkeypatch):
    """The switch is the KV store's: nothing says LMCache's transports may take
    a request's saves in any order."""
    scheduler = lmcache._early_release_scheduler(monkeypatch)
    seq = lmcache._seq(95, 24, 6)
    scheduler.update_state_after_alloc(seq)
    first, second, third = _save_each_batch(scheduler, seq, (8, 16, 24))
    assert len(first) == 1 and second == third == []
    _stored(scheduler, first[0].save_operation)
    [rest] = scheduler.build_connector_meta().requests
    assert rest.save_spec.skip_leading_tokens == 8


def test_off_a_request_keeps_one_save_in_flight(store_scheduler, monkeypatch):
    """The default: a request's next save goes out once its last reported."""
    monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES")
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(95, 48)
    scheduler.update_state_after_alloc(seq)
    first, second, third = _save_each_batch(scheduler, seq, (16, 32, 48))
    assert len(first) == 1 and second == third == []
    assert scheduler._saves_in_flight(str(seq.id)) == [first[0].save_operation]
    _stored(scheduler, first[0].save_operation)
    [rest] = scheduler.build_connector_meta().requests
    assert rest.save_spec.skip_leading_tokens == 16
    assert len(rest.chunk_hashes) == 6 * DIGEST_BYTES


def _pp2_state_tier(store_scheduler, monkeypatch, *, cap=None):
    """A PP2 producer's head over the Store state tier, one copy worker."""
    if cap is None:
        monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    else:
        monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", str(cap))
    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "1")
    return store_scheduler(
        state_tier._k3_config("kv_producer", pp=2), MooncakeStoreStateScheduler
    )


def _a_long_prefill_then_finished_requests(scheduler, finished):
    """A 64-token prompt prefilled in 4 batches, then ``finished`` 8-token
    requests done; what the next build sends of the finished ones."""
    long = offload._seq(1, 64)
    scheduler.update_state_after_alloc(long)
    _save_each_batch(scheduler, long, (8, 16, 24, 32))
    shorts = [offload._seq(10 + i, 8, offset=1000 * (i + 1)) for i in range(finished)]
    for seq in shorts:
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = 8
        scheduler.request_finished(seq)
    sent = sorted(r.req_id for r in scheduler.build_connector_meta().requests)
    return long, shorts, sent


def test_off_the_state_tiers_kv_saves_take_its_bound_one_a_request(
    store_scheduler, monkeypatch
):
    """The default: KV saves beside a state tier are capped at max(2, 2 x 1) x
    PP2 = 4, one save a request, so a long prefill holds one slot and three
    finished requests' saves go out."""
    monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES")
    scheduler = _pp2_state_tier(store_scheduler, monkeypatch)
    assert scheduler._max_pending_saves == 4 == scheduler.max_pending_saves
    long, shorts, sent = _a_long_prefill_then_finished_requests(scheduler, 4)
    assert len(scheduler._saves_in_flight(str(long.id))) == 1
    assert sent == [10, 11, 12]  # the fourth waits for a slot
    assert scheduler._perf_counters["save_cap_block_steps"] >= 1
    assert all(scheduler.should_defer_free(seq) for seq in shorts)


def test_on_the_state_tiers_kv_saves_go_out_uncapped(store_scheduler, monkeypatch):
    scheduler = _pp2_state_tier(store_scheduler, monkeypatch)
    assert scheduler._max_pending_saves is None and scheduler.max_pending_saves == 4
    long, _shorts, sent = _a_long_prefill_then_finished_requests(scheduler, 4)
    assert len(scheduler._saves_in_flight(str(long.id))) == 4
    assert sent == [10, 11, 12, 13]


def test_on_an_operators_cap_counts_saves_so_four_is_stricter_than_off(
    store_scheduler, monkeypatch
):
    """With the switch OFFLOAD_MAX_PENDING_SAVES=4 counts saves: one long
    prefill's per-batch saves fill it and the finished requests' wait."""
    scheduler = _pp2_state_tier(store_scheduler, monkeypatch, cap=4)
    assert scheduler._max_pending_saves == 4
    long, shorts, sent = _a_long_prefill_then_finished_requests(scheduler, 3)
    assert len(scheduler._saves_in_flight(str(long.id))) == 4
    assert sent == []
    assert all(scheduler.should_defer_free(seq) for seq in shorts)


def test_failures_one_retry_covers_count_once_against_the_retry_budget(
    store_scheduler, scheduler_clock, monkeypatch
):
    """`OFFLOAD_MAX_FAILED_SAVE_RETRIES` counts retries set up. Saves of one
    request in flight together that fail before its retry goes out are
    retried by that one retry (from the lowest start), so they count once."""
    monkeypatch.setenv("OFFLOAD_MAX_FAILED_SAVE_RETRIES", "1")
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(99, 32)
    sid = str(seq.id)
    scheduler.update_state_after_alloc(seq)
    ops = [
        request.save_operation
        for (request,) in _save_each_batch(scheduler, seq, (8, 16, 24, 32))
    ]
    for index in (2, 3, 1, 0):
        _stored(scheduler, ops[index], ok=False)
        assert sid in scheduler._save_tracker, "dropped within its budget"
    assert scheduler._failed_save_retries[sid][1] == 1
    assert scheduler._save_tracker[sid][1] == 0
    scheduler_clock.now += _SAVE_RETRY_BASE_S
    [retry] = scheduler.build_connector_meta().requests
    assert retry.save_spec.skip_leading_tokens == 0
    assert len(retry.chunk_hashes) == 4 * DIGEST_BYTES
    assert not scheduler._unsent_retries  # the retry went out
    # That retry failing is the second: past a budget of one, it is dropped.
    _stored(scheduler, retry.save_operation, ok=False)
    assert sid not in scheduler._save_tracker
    assert not scheduler.should_defer_free(seq)
    assert not scheduler.has_pending_work()


def test_saves_failing_together_pause_saves_as_one_failure(
    store_with_worker, cluster, scheduler_clock
):
    """A Store that refuses six saves of one prompt at once has failed once:
    one retry covers them. The failure of that retry doubles the pause."""
    scheduler, worker, _ = store_with_worker
    seq = offload._seq(105, 48)
    scheduler.update_state_after_alloc(seq)
    saves = _save_each_batch(scheduler, seq, range(8, 56, 8))
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE
    _run_saves(scheduler, worker, [request for (request,) in saves])
    assert scheduler.build_connector_meta().requests == []
    scheduler_clock.now += _SAVE_RETRY_BASE_S
    [retry] = scheduler.build_connector_meta().requests
    assert retry.save_spec.skip_leading_tokens == 0
    _run_saves(scheduler, worker, [retry])
    scheduler_clock.now += _SAVE_RETRY_BASE_S
    assert scheduler.build_connector_meta().requests == []
    scheduler_clock.now += _SAVE_RETRY_BASE_S
    cluster.put_code = None
    [retry] = scheduler.build_connector_meta().requests
    _run_saves(scheduler, worker, [retry])
    assert scheduler.get_statistics()["saved_tokens"] == 48


def test_of_two_failures_held_for_quiescence_the_lower_retries_both(
    store_scheduler, scheduler_clock
):
    """`_block_retry`: the lower failure's retry covers the higher one, whose
    own quiescence (its source-safe groups, or its report) then retries
    nothing and is not kept."""
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(100, 24)
    sid = str(seq.id)
    scheduler.update_state_after_alloc(seq)
    ops = [
        request.save_operation
        for (request,) in _save_each_batch(scheduler, seq, (8, 16, 24))
    ]
    _stored(scheduler, ops[2], ok=False, quiescent=False)
    _stored(scheduler, ops[1], ok=False, quiescent=False)
    assert scheduler._save_retry_blocked[sid] == ops[1]
    assert ops[2] not in scheduler._save_previous_frontier
    _stored(scheduler, ops[0])
    # Every chunk of ops[2] source-safe, then its quiescent report.
    scheduler.process_completions(
        KVConnectorOutput(connector_completions={offload._safe(ops[2], 2)})
    )
    assert ops[2] not in scheduler._save_quiescent
    _quiesced(scheduler, ops[2])
    assert ops[2] not in scheduler._save_quiescent
    assert scheduler.build_connector_meta().requests == []  # ops[1] may still read
    _quiesced(scheduler, ops[1])
    assert sid not in scheduler._save_retry_blocked
    assert not scheduler._save_quiescent
    scheduler_clock.now += _SAVE_RETRY_BASE_S
    [retry] = scheduler.build_connector_meta().requests
    assert retry.save_spec.skip_leading_tokens == 8
    assert len(retry.chunk_hashes) == 3 * DIGEST_BYTES
    assert scheduler._failed_save_retries[sid][1] == 1


def test_a_floor_lowered_under_saves_in_flight_waits_for_them(store_scheduler):
    """A range reopened below the newest save in flight (a detached lookup that
    found the tier short) goes out once, after every save of it settled."""
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(101, 32)
    sid = str(seq.id)
    scheduler.update_state_after_alloc(seq)
    ops = [
        request.save_operation
        for (request,) in _save_each_batch(scheduler, seq, (8, 16, 24))
    ]
    assert scheduler._lower_save_floor(sid, seq, 0)
    seq.num_cached_tokens = 32
    assert scheduler.build_connector_meta().requests == []
    for operation in ops[:2]:
        _stored(scheduler, operation)
        assert scheduler.build_connector_meta().requests == []
    _stored(scheduler, ops[2])
    [again] = scheduler.build_connector_meta().requests
    assert again.save_spec.skip_leading_tokens == 0
    assert len(again.chunk_hashes) == 4 * DIGEST_BYTES


def test_an_operators_cap_counts_saves_not_requests(store_scheduler, monkeypatch):
    monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", "2")
    scheduler = store_scheduler(offload._config("kv_producer"))
    assert scheduler._max_pending_saves == 2
    seq = offload._seq(102, 24)
    scheduler.update_state_after_alloc(seq)
    first, second, third = _save_each_batch(scheduler, seq, (8, 16, 24))
    assert len(first) == len(second) == 1 and third == []
    assert scheduler._perf_counters["save_cap_block_steps"] == 1
    _stored(scheduler, first[0].save_operation)
    [request] = scheduler.build_connector_meta().requests
    assert request.save_spec.skip_leading_tokens == 16


def test_a_stale_lease_reclaim_retires_every_save_it_owned(store_scheduler):
    """Early release: a finished request's lease outlives the abandon window;
    its reclaim retires each of the request's saves in flight, not only the
    oldest, so none keeps the engine polling or counts as pending."""
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(103, 24)
    scheduler.update_state_after_alloc(seq)
    _save_each_batch(scheduler, seq, (8, 16, 24))
    assert len(scheduler._all_saves_in_flight()) == 3
    protected = scheduler.protected_block_ids(seq)
    assert protected
    scheduler.activate_block_leases(seq, protected)
    scheduler.request_finished(seq)
    [released] = scheduler.reclaim_stale_leases(1e-9)
    assert released == protected
    assert len(scheduler._all_saves_in_flight()) == 0
    assert scheduler.get_statistics()["saves_pending"] == 0
    assert not scheduler.should_defer_free(seq)
    assert not scheduler.has_pending_work()


def test_a_stale_lease_reclaim_drops_every_failed_save_it_owned(store_with_worker):
    """A GPU copy that raises fails its save and never calls the source idle:
    only the reclaim of the finished request's lease ends it. Of two such saves
    one is held for the retry of both, and neither may outlive the lease."""
    scheduler, worker, gpu = store_with_worker
    seq = offload._seq(107, 24)
    scheduler.update_state_after_alloc(seq)
    saves = [request for (request,) in _save_each_batch(scheduler, seq, (8, 16, 24))]
    lmcache._finish_and_lease(scheduler, seq)
    _run_saves(scheduler, worker, saves[2:])
    gpu.fail_from = True
    _run_saves(scheduler, worker, saves[:2])
    assert scheduler.should_defer_free(seq)
    assert scheduler.reclaim_stale_leases(1e-9) == [frozenset({0, 1, 2, 3})]
    assert not scheduler.should_defer_free(seq)
    assert not scheduler.has_pending_work()
    for table in (
        scheduler._save_operation_owner,
        scheduler._save_operation_blocks,
        scheduler._save_operation_safe,
        scheduler._save_previous_owner,
        scheduler._save_previous_frontier,
        scheduler._save_retry_blocked,
    ):
        assert not table, table


def test_a_reused_ids_save_waits_for_the_earlier_requests(store_scheduler):
    """The earlier request finished, one of its saves failed, so its record is
    gone, and another is still in flight under the ID."""
    scheduler = store_scheduler(offload._config("kv_producer"))
    old, new = offload._seq(108, 16), offload._seq(108, 16, offset=100)
    scheduler.update_state_after_alloc(old)
    failed, slow = (
        request.save_operation
        for (request,) in _save_each_batch(scheduler, old, (8, 16))
    )
    lmcache._finish_and_lease(scheduler, old)
    _stored(scheduler, failed, ok=False)
    scheduler.update_state_after_alloc(new)
    assert _save_each_batch(scheduler, new, (8, 16)) == [[], []]
    _stored(scheduler, slow)
    [request] = scheduler.build_connector_meta().requests
    assert request.save_spec.skip_leading_tokens == 0


@pytest.mark.parametrize("uncapped", [False, True])
def test_a_reused_ids_failed_save_is_retried_beside_a_held_one(
    store_scheduler, scheduler_clock, monkeypatch, uncapped
):
    """Both requests' first save fails while its source may still be read, and both
    start at token 0: the finished one's must not count as covering the new
    one's, which would then never be stored."""
    if not uncapped:
        monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES")
    scheduler = store_scheduler(offload._config("kv_producer"))
    old, new = offload._seq(112, 8), offload._seq(112, 8, offset=100)
    scheduler.update_state_after_alloc(old)
    [(first,)] = _save_each_batch(scheduler, old, (8,))
    lmcache._finish_and_lease(scheduler, old)
    _stored(scheduler, first.save_operation, ok=False, quiescent=False)
    scheduler.update_state_after_alloc(new)
    [(second,)] = _save_each_batch(scheduler, new, (8,))
    _stored(scheduler, second.save_operation, ok=False, quiescent=False)
    assert scheduler.build_connector_meta().requests == []  # may still be read
    _quiesced(scheduler, second.save_operation)
    scheduler_clock.now += _SAVE_RETRY_BASE_S
    [retry] = scheduler.build_connector_meta().requests
    assert retry.save_spec.skip_leading_tokens == 0
    assert retry.chunk_hashes == second.chunk_hashes != first.chunk_hashes


def test_the_occupancy_line_counts_saves_not_requests(store_scheduler):
    """`[KV-OCC]`'s `save_inflight` shows the backlog the switch lets grow."""
    scheduler = store_scheduler(offload._config("kv_producer"))
    for req_id, ends in ((109, (8, 16, 24)), (110, (24,))):
        seq = offload._seq(req_id, 24, offset=100 * req_id)
        scheduler.update_state_after_alloc(seq)
        _save_each_batch(scheduler, seq, ends)
    engine = SimpleNamespace(kv_connector=scheduler)
    assert f1_diag.snapshot(engine)["save_inflight"] == 4


def test_the_occupancy_line_reads_the_save_budget_through_wrappers(store_scheduler):
    """The pinned blocks, held saves and dropped tails of `[KV-OCC]` were read off
    attributes that neither `multi` nor the LMCache shell passes on."""
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(111, 24)
    scheduler.update_state_after_alloc(seq)
    _save_each_batch(scheduler, seq, (8, 16, 24))
    scheduler.f1_budget_skips, scheduler.f1_stale_dropped = 5, 2
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [SimpleNamespace(), scheduler]
    shell = LMCacheOffloadConnectorScheduler.__new__(LMCacheOffloadConnectorScheduler)
    shell._impl = scheduler
    for connector in (scheduler, multi, shell):
        line = f1_diag.snapshot(SimpleNamespace(kv_connector=connector))
        assert line["save_pinned"] == 24 // offload.BLOCK
        assert (line["budget_skips"], line["held_dropped"]) == (5, 2)
    # Without a save budget there is nothing to report.
    line = f1_diag.snapshot(SimpleNamespace(kv_connector=None))
    assert (line["save_pinned"], line["budget_skips"]) == (-1, 0)


def test_the_pin_budget_counts_every_save_in_flight(store_scheduler):
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(104, 24)
    scheduler.update_state_after_alloc(seq)
    _save_each_batch(scheduler, seq, (8, 16, 24))
    assert len(scheduler._all_saves_in_flight()) == 3
    assert scheduler.pinned_save_blocks() == 24 // offload.BLOCK


# --- a replay of random interleavings ----------------------------------------


def _in_flight_ranges(pending):
    """sid -> [(start chunk, end chunk, operation)] of the saves in flight."""
    by_sid = {}
    for operation, (sid, start, end, phase) in pending.items():
        if phase == "in_flight":
            by_sid.setdefault(sid, []).append((start, end, operation))
    return by_sid


def _check_in_flight(scheduler, seqs, pending):
    """No two saves of a request in flight overlap; the scheduler's view of
    them is the replay's; the request is held while any is."""
    by_sid = _in_flight_ranges(pending)
    for sid, ranges in by_sid.items():
        ranges.sort()
        for (_, end, _), (start, _, _) in itertools.pairwise(ranges):
            assert end <= start, ("overlapping saves", sid, ranges)
        assert set(scheduler._saves_in_flight(sid)) == {op for *_, op in ranges}
        assert scheduler.should_defer_free(seqs[sid])
    for sid, followers in scheduler._save_followers.items():
        assert followers and sid in scheduler._save_inflight
    assert len(scheduler._all_saves_in_flight()) == sum(map(len, by_sid.values()))
    if not scheduler._overlapping_saves:
        assert not scheduler._save_followers
        assert all(len(ranges) == 1 for ranges in by_sid.values())
    cap = scheduler._max_pending_saves
    assert cap is None or len(scheduler._all_saves_in_flight()) <= cap


def _replay(scheduler, rng, events, clock, *, early_release=True):
    """Random batches, request ends (an abort mid-prompt too), abandons and
    store reports (stored; failed and quiescent; failed with its quiescence
    later), checked after each scheduler pass; then the store recovers. Every
    computed prompt chunk of every request not abandoned is stored at least
    once, and nothing is left over.

    An abandon drops the request's saves in flight; their reports may still
    come, late, and are delivered like any other (they must change nothing).
    Without early release (a state tier) a save's one terminal is its
    `finished_saving`, which the worker also sends for a failure, and nothing
    is retried: every report there is taken as stored.
    """
    seqs, stored, pending = {}, {}, {}
    finished, released, abandoned = set(), set(), set()

    def build():
        clock.now += _SAVE_RETRY_MAX_S  # past any pause: they have their own tests
        for request in scheduler.build_connector_meta().requests:
            start = request.save_spec.skip_leading_tokens // CHUNK
            end = len(request.chunk_hashes) // DIGEST_BYTES
            pending[request.save_operation] = (
                str(request.req_id),
                start,
                end,
                "in_flight",
            )
        _check_in_flight(scheduler, seqs, pending)

    def report(operation, outcome):
        if not early_release:
            sid, start, end, phase = pending.pop(operation)
            if phase == "in_flight":
                stored[sid].update(range(start, end))
            scheduler.process_completions(
                KVConnectorOutput(finished_saving={operation})
            )
            return
        sid, start, end, phase = pending.pop(operation)
        # Each chunk's source-safe group, before the terminal or after it (the
        # aggregators quorum the channels apart).
        safe = {offload._safe(operation, index) for index in range(start, end)}
        safe_first = rng.random() < 0.5
        if safe_first:  # an unquiesced failure's groups, if any, come first
            scheduler.process_completions(KVConnectorOutput(connector_completions=safe))
        saving, completions = {operation}, {offload._quiescent(operation)}
        if phase == "unquiesced":
            saving = set()
        elif outcome == "stored":
            completions.add(offload._store(operation, True))
            if phase == "in_flight":  # not a late one, which stores nothing kept
                stored[sid].update(range(start, end))
        elif outcome == "failed":
            completions.add(offload._store(operation, False))
        else:  # failed while its source may still be read; quiescent later
            completions = {offload._store(operation, False)}
            pending[operation] = (sid, start, end, "unquiesced")
        scheduler.process_completions(
            KVConnectorOutput(finished_saving=saving, connector_completions=completions)
        )
        if phase != "unquiesced" and not safe_first:
            scheduler.process_completions(KVConnectorOutput(connector_completions=safe))

    def release_settled():
        for sid in finished - released:
            if not scheduler.should_defer_free(seqs[sid]):
                scheduler.source_blocks_released(seqs[sid])
                released.add(sid)

    for _ in range(events):
        draw = rng.random()
        live = sorted(set(seqs) - finished)
        if draw < 0.12 or not live:
            seq = offload._seq(
                1000 + len(seqs), rng.choice((8, 16, 40, 64)), offset=100 * len(seqs)
            )
            scheduler.update_state_after_alloc(seq)
            seqs[str(seq.id)], stored[str(seq.id)] = seq, set()
        elif draw < 0.45:
            seq = seqs[rng.choice(live)]
            seq.num_cached_tokens = min(
                seq.num_prompt_tokens, seq.num_cached_tokens + rng.choice((4, 8, 16))
            )
        elif draw < 0.55:
            seq = seqs[rng.choice(live)]
            if seq.num_cached_tokens >= seq.num_prompt_tokens or rng.random() < 0.2:
                scheduler.request_finished(seq)
                finished.add(str(seq.id))
        elif draw < 0.9 and pending:
            outcome = rng.choices(("stored", "failed", "unquiesced"), (14, 3, 3))[0]
            report(rng.choice(sorted(pending, key=str)), outcome)
            if not early_release:  # the stall clock ages every save in flight
                scheduler._refresh_save_stall()
                assert set(scheduler._save_inflight_since) == {
                    op for op, v in pending.items() if v[3] == "in_flight"
                }
        elif draw < 0.91:
            sid = rng.choice(live)
            scheduler.abandon_save(seqs[sid].id)
            for operation, (owner, start, end, phase) in list(pending.items()):
                if owner == sid and phase == "in_flight":
                    pending[operation] = (owner, start, end, "late")
            finished.add(sid)
            abandoned.add(sid)
        build()
        release_settled()

    for sid, seq in seqs.items():  # the rest computes; the store recovers
        if sid not in finished:
            seq.num_cached_tokens = seq.num_prompt_tokens
    for _ in range(10 * events):
        build()
        if not pending:
            break
        report(next(iter(pending)), "stored")
    assert not pending, "the saves never drained"
    for sid, seq in seqs.items():
        if sid not in finished:
            scheduler.request_finished(seq)
            finished.add(sid)
    release_settled()
    assert released == finished == set(seqs)
    for sid in set(seqs) - abandoned:
        chunks = set(range(seqs[sid].num_cached_tokens // CHUNK))
        assert chunks <= stored[sid], (sid, sorted(chunks - stored[sid]))
    for table in (
        scheduler._save_inflight,
        scheduler._save_followers,
        scheduler._save_tracker,
        scheduler._save_previous_frontier,
        scheduler._save_previous_owner,
        scheduler._save_quiescent,
        scheduler._save_retry_blocked,
        scheduler._save_operation_blocks,
        scheduler._save_operation_safe,
        scheduler._save_operation_owner,
        scheduler._failed_save_retries,
        scheduler._unsent_retries,
        scheduler._save_progress,
    ):
        assert not table, table
    assert scheduler.get_statistics()["saves_pending"] == 0
    assert not scheduler.has_pending_work()


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("tier", ["kv_store", "state_tier"])
@pytest.mark.parametrize("uncapped", [True, False])
def test_random_interleavings_store_every_chunk_and_leave_nothing(
    store_scheduler, scheduler_clock, monkeypatch, seed, tier, uncapped
):
    monkeypatch.setenv("OFFLOAD_MAX_FAILED_SAVE_RETRIES", "1000")
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    if not uncapped:  # one save a request; the state tier's KV saves capped
        monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES")
    if tier == "kv_store":
        scheduler = store_scheduler(offload._config("kv_producer"))
    else:
        scheduler = store_scheduler(
            state_tier._k3_config("kv_producer", pp=2), MooncakeStoreStateScheduler
        )
    _replay(
        scheduler,
        random.Random(seed),
        events=300,
        clock=scheduler_clock,
        early_release=scheduler._early_release,
    )
