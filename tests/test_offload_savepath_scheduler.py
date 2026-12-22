# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KV-store scheduler's saves, batch by batch.

Under PP the save frontier moves as each batch is dispatched; a store save
per batch then rides the next metadata, right behind the forward that computed
it, however many of the request's earlier saves are still in flight.

The first four tests are the P/D fork's; the rest hold the parts of
this tree the fork does not have (the failed-save retry budget, lease reclaim)
and the bounds to that machinery.
"""

from __future__ import annotations

import pytest
import test_mooncake_store_offload as offload
import test_mooncake_store_state_tier as state_tier

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.kv_transfer.offload.dense.connector import DenseOffloadScheduler
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import KimiK3OffloadScheduler
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateScheduler,
)

aiter_arch = offload.aiter_arch
cluster = offload.cluster
CHUNK = offload.CHUNK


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
    assert not scheduler._early_release and scheduler._overlapping_saves
    seq = offload._seq(97, 32)
    scheduler.update_state_after_alloc(seq)
    saves = _save_each_batch(scheduler, seq, (8, 16, 24, 32))
    ops = [request.save_operation for (request,) in saves]
    assert len(ops) == 4 and scheduler._saves_in_flight_count() == 4
    # The stall clock ages every save in flight, not only each request's oldest.
    scheduler._refresh_save_stall()
    assert set(scheduler._save_inflight_since) == set(ops)
    scheduler.request_finished(seq)
    for operation in (ops[3], ops[0], ops[2]):
        scheduler.process_completions(KVConnectorOutput(finished_saving={operation}))
        assert scheduler.should_defer_free(seq)
    scheduler.process_completions(KVConnectorOutput(finished_saving={ops[1]}))
    assert not scheduler.should_defer_free(seq)
    assert scheduler._saves_in_flight_count() == 0


def test_an_abandoned_request_drops_every_save_in_flight(store_scheduler):
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(98, 24)
    scheduler.update_state_after_alloc(seq)
    saves = _save_each_batch(scheduler, seq, (8, 16, 24))
    assert len([r for batch in saves for r in batch]) == 3
    scheduler.abandon_save(seq.id)
    assert scheduler._saves_in_flight_count() == 0
    assert scheduler.get_statistics()["saves_pending"] == 0
    assert not scheduler.should_defer_free(seq)


# --- this tree's paths ---------------------------------------------------------


def test_only_a_store_keyed_per_chunk_overlaps_a_requests_saves():
    """LMCache's chunked transports keep one save of a request in flight."""
    assert MooncakeStoreOffloadScheduler._overlapping_saves
    assert MooncakeStoreStateScheduler._overlapping_saves
    assert not DenseOffloadScheduler._overlapping_saves
    assert not KimiK3OffloadScheduler._overlapping_saves


def test_failures_one_retry_covers_count_once_against_the_retry_budget(
    store_scheduler, monkeypatch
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
    scheduler._saves_paused_until = 0.0  # the Store's pause is its own test's
    [retry] = scheduler.build_connector_meta().requests
    assert retry.save_spec.skip_leading_tokens == 0
    assert len(retry.chunk_hashes) == 4 * DIGEST_BYTES
    assert scheduler._failed_save_retries[sid][2] is False  # the retry went out
    # That retry failing is the second: past a budget of one, it is dropped.
    _stored(scheduler, retry.save_operation, ok=False)
    assert sid not in scheduler._save_tracker
    assert not scheduler.should_defer_free(seq)
    assert not scheduler.has_pending_work()


def test_of_two_failures_held_for_quiescence_the_lower_retries_both(
    store_scheduler,
):
    """`_block_retry`: the lower failure's retry covers the higher one, whose
    own quiescence then retries nothing and is not kept."""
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
    _quiesced(scheduler, ops[2])
    assert ops[2] not in scheduler._save_quiescent
    assert scheduler.build_connector_meta().requests == []  # ops[1] may still read
    _quiesced(scheduler, ops[1])
    assert sid not in scheduler._save_retry_blocked
    assert not scheduler._save_quiescent
    scheduler._saves_paused_until = 0.0  # the Store's pause is its own test's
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
    assert scheduler._saves_in_flight_count() == 3
    protected = scheduler.protected_block_ids(seq)
    assert protected
    scheduler.activate_block_leases(seq, protected)
    scheduler.request_finished(seq)
    [released] = scheduler.reclaim_stale_leases(1e-9)
    assert released == protected
    assert scheduler._saves_in_flight_count() == 0
    assert scheduler.get_statistics()["saves_pending"] == 0
    assert not scheduler.should_defer_free(seq)
    assert not scheduler.has_pending_work()
