# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KV-store scheduler's saves, batch by batch.

Under PP the save frontier moves as each batch is dispatched; with
ATOM_STORE_UNCAPPED_SAVES a store save per batch then rides the next metadata,
right behind the forward that computed it, however many of the request's
earlier saves are still in flight. Off (the default), a request keeps one save
in flight and a state tier's KV saves share its stores' bound, as before.

The first four tests are the P/D fork's; the rest hold the parts of
this tree the fork does not have (the failed-save retry budget, lease reclaim,
the switch) and the bounds to that machinery.
"""

from __future__ import annotations

import itertools
import os
import random

import pytest
import test_mooncake_store_offload as offload
import test_mooncake_store_state_tier as state_tier

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.kv_transfer.offload._offload_common import (
    max_pending_saves,
    max_pending_saves_configured,
)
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


@pytest.fixture(autouse=True)
def uncapped_saves(monkeypatch):
    """Most of these tests are of the saves that overlap, which are
    ATOM_STORE_UNCAPPED_SAVES's; a test of the default clears it."""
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


@pytest.mark.parametrize("uncapped", [False, True])
def test_only_a_store_keyed_per_chunk_overlaps_a_requests_saves(
    store_scheduler, monkeypatch, uncapped
):
    """LMCache's chunked transports keep one save of a request in flight; the
    Store's overlap them only under ATOM_STORE_UNCAPPED_SAVES."""
    if not uncapped:
        monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES")
    kv_store = store_scheduler(offload._config("kv_producer"))
    tier = store_scheduler(
        state_tier._k3_config("kv_producer", pp=2), MooncakeStoreStateScheduler
    )
    assert kv_store._overlapping_saves is uncapped
    assert tier._overlapping_saves is uncapped
    assert not DenseOffloadScheduler._overlapping_saves
    assert not KimiK3OffloadScheduler._overlapping_saves


def test_a_null_cap_in_the_connector_config_sets_no_bound(monkeypatch):
    """As `max_pending_saves` reads it: a state tier's KV saves are then lifted
    under ATOM_STORE_UNCAPPED_SAVES, and a window's image stores raised."""
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    null = {"kv_connector_extra_config": {"max_pending_saves": None}}
    assert not max_pending_saves_configured(null)
    assert max_pending_saves(null, 1, pp_size=2) == 4
    assert max_pending_saves_configured({"max_pending_saves": 3})
    monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", "5")
    assert max_pending_saves_configured(null)


def test_off_a_request_keeps_one_save_in_flight(store_scheduler, monkeypatch):
    """The default: a request's next save goes out once its last reported."""
    monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES")
    scheduler = store_scheduler(offload._config("kv_producer"))
    seq = offload._seq(95, 48)
    scheduler.update_state_after_alloc(seq)
    first, second, third = _save_each_batch(scheduler, seq, (16, 32, 48))
    assert len(first) == 1 and second == third == []
    assert scheduler._saves_in_flight(str(seq.id)) == [first[0].save_operation]
    assert not scheduler._save_followers
    _stored(scheduler, first[0].save_operation)
    [rest] = scheduler.build_connector_meta().requests
    assert rest.save_spec.skip_leading_tokens == 16
    assert len(rest.chunk_hashes) == 6 * DIGEST_BYTES


def _p_state_tier(store_scheduler, monkeypatch, *, cap=None):
    """P's PP head over the Store state tier: PP2, one copy worker."""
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
    """The default on P (as before the port): KV saves next to the window's
    state tier are capped at max(2, 2 x 1) x PP2 = 4, one save a request, so a
    long prefill holds one slot and three finished requests' saves go out."""
    monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES")
    scheduler = _p_state_tier(store_scheduler, monkeypatch)
    assert scheduler._max_pending_saves == 4 == scheduler.max_pending_saves
    long, shorts, sent = _a_long_prefill_then_finished_requests(scheduler, 4)
    assert len(scheduler._saves_in_flight(str(long.id))) == 1
    assert sent == [10, 11, 12]  # the fourth waits for a slot
    assert scheduler._perf_counters["save_cap_block_steps"] >= 1
    assert all(scheduler.should_defer_free(seq) for seq in shorts)


def test_on_the_state_tiers_kv_saves_go_out_uncapped(store_scheduler, monkeypatch):
    scheduler = _p_state_tier(store_scheduler, monkeypatch)
    assert scheduler._max_pending_saves is None and scheduler.max_pending_saves == 4
    long, _shorts, sent = _a_long_prefill_then_finished_requests(scheduler, 4)
    assert len(scheduler._saves_in_flight(str(long.id))) == 4
    assert sent == [10, 11, 12, 13]


def test_on_an_operators_cap_counts_saves_so_four_is_stricter_than_off(
    store_scheduler, monkeypatch
):
    """Under ATOM_STORE_UNCAPPED_SAVES, OFFLOAD_MAX_PENDING_SAVES=4 counts
    saves: one long prefill's per-batch saves fill it and the finished
    requests' wait (off, three would have gone out). No A/B against off."""
    scheduler = _p_state_tier(store_scheduler, monkeypatch, cap=4)
    assert scheduler._max_pending_saves == 4
    long, shorts, sent = _a_long_prefill_then_finished_requests(scheduler, 3)
    assert len(scheduler._saves_in_flight(str(long.id))) == 4
    assert sent == []
    assert all(scheduler.should_defer_free(seq) for seq in shorts)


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
        assert sid in scheduler._save_emitted_end
    for sid, followers in scheduler._save_followers.items():
        assert followers and sid in scheduler._save_inflight
    assert set(scheduler._save_emitted_end) <= set(scheduler._save_inflight)
    assert scheduler._saves_in_flight_count() == sum(map(len, by_sid.values()))
    if not scheduler._overlapping_saves:
        assert not scheduler._save_followers
        assert all(len(ranges) == 1 for ranges in by_sid.values())
    cap = scheduler._max_pending_saves
    assert cap is None or scheduler._saves_in_flight_count() <= cap


def _replay(scheduler, rng, events, *, early_release=True):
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
        scheduler._saves_paused_until = 0.0  # the Store's pause: its own tests'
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
            if not early_release:  # the K3 stall clock ages every save in flight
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
        scheduler._save_emitted_end,
        scheduler._save_tracker,
        scheduler._save_previous_frontier,
        scheduler._save_previous_owner,
        scheduler._save_quiescent,
        scheduler._save_retry_blocked,
        scheduler._save_operation_blocks,
        scheduler._failed_save_retries,
        scheduler._save_progress,
    ):
        assert not table, table
    assert scheduler.get_statistics()["saves_pending"] == 0
    assert not scheduler.has_pending_work()


_REPLAY_SEEDS = int(os.environ.get("ATOM_TEST_SAVE_REPLAY_SEEDS", "12"))


@pytest.mark.parametrize("seed", range(_REPLAY_SEEDS))
@pytest.mark.parametrize("tier", ["kv_store", "state_tier"])
@pytest.mark.parametrize("uncapped", [True, False])
def test_random_interleavings_store_every_chunk_and_leave_nothing(
    store_scheduler, monkeypatch, seed, tier, uncapped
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
        early_release=scheduler._early_release,
    )
