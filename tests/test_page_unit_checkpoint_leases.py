# SPDX-License-Identifier: MIT

"""Native PAGE image leases used by external checkpoint transfers."""

import pytest

from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    PagedStateCheckpointSpec,
)


def coordinator(num_units=9):
    return PagedStateCheckpointCoordinator(
        BlockPool(num_units),
        PagedStateCheckpointSpec(10, 50, "lease-layout", image_bytes=25),
        enabled=True,
    )


def ready(c, prefix_hash):
    op = c.store.begin_store(prefix_hash, src_slot=7)
    assert op is not None
    c.complete_previous_batch()
    return op.unit_ids


def test_source_lease_exposes_only_an_existing_exact_ready_image():
    c = coordinator()
    assert c.acquire_checkpoint_source(101) is None
    original = c.store.begin_store(101, src_slot=7)
    assert original is not None
    assert c.acquire_checkpoint_source(101) is None

    c.complete_previous_batch()
    leased = c.acquire_checkpoint_source(101)
    assert leased is not None
    operation, units = leased
    assert operation.prefix_hash == 101
    assert units == original.unit_ids
    assert c.acquire_checkpoint_source(102) is None
    assert c.take_checkpoint_ops() == ((), ())
    assert c.store.pool.num_used == 3
    assert len(c.store.records) == 1
    assert c.checkpoints_kept == 0


def test_source_lease_blocks_eviction_until_reader_release():
    c = coordinator(num_units=3)
    units = ready(c, 101)
    operation, leased_units = c.acquire_checkpoint_source(101)
    assert leased_units == units
    assert not c.has_available_units(1)
    assert c.store.begin_store(202, src_slot=8) is None

    c.unindex(101)
    assert not c.contains(101)
    assert c.store.pool.num_free == 0
    c.release_offload_store_source(operation)
    assert c.store.pool.num_free == 3
    assert c.has_offload_pins()
    c.release_offload_store_source(operation)
    c.settle_offload_store(operation)
    c.settle_offload_store(operation)
    assert c.store.pool.num_free == 3
    assert not c.has_offload_pins()


def test_source_release_keeps_duplicate_guard_until_settlement():
    c = coordinator(num_units=3)
    ready(c, 101)
    first, _ = c.acquire_checkpoint_source(101)
    assert c.acquire_checkpoint_source(101) is None
    c.release_offload_store_source(first)
    assert c.acquire_checkpoint_source(101) is None

    c.settle_offload_store(first)
    second, _ = c.acquire_checkpoint_source(101)
    assert second.prefix_hash == first.prefix_hash
    assert second.generation > first.generation
    c.release_offload_store_source(first)
    c.settle_offload_store(first)
    assert not c.has_available_units(1)
    assert c.has_offload_pins()
    c.settle_offload_store(second)
    assert c.has_available_units(3)


def test_operation_limit_includes_source_released_results_still_pending():
    c = coordinator()
    ready(c, 101)
    ready(c, 202)
    assert c.acquire_checkpoint_source(101, max_inflight=0) is None
    first, _ = c.acquire_checkpoint_source(101, max_inflight=1)
    assert c.acquire_checkpoint_source(202, max_inflight=1) is None
    c.release_offload_store_source(first)
    assert c.acquire_checkpoint_source(202, max_inflight=1) is None
    c.settle_offload_store(first)
    assert c.acquire_checkpoint_source(202, max_inflight=1) is not None


def test_external_source_never_times_out_while_legacy_policy_is_preserved(
    monkeypatch,
):
    monkeypatch.setattr("atom.model_engine.page_unit_checkpoint.monotonic", lambda: 1.0)
    c = coordinator(num_units=6)
    c.store._offload_sink = True
    ready(c, 101)
    ready(c, 202)
    external, _ = c.acquire_checkpoint_source(101)
    [(legacy, _)] = c.take_offload_stores(max_inflight=2)
    assert legacy.prefix_hash == 202
    assert legacy.generation > external.generation

    monkeypatch.setattr(
        "atom.model_engine.page_unit_checkpoint.monotonic", lambda: 1000.0
    )
    assert c.reclaim_stale_offload_pins(timeout_s=1) == 1
    assert c.was_reclaimed(legacy)
    assert not c.was_reclaimed(external)
    c.unindex(101)
    assert c.store.pool.num_free == 0
    assert c.reclaim_stale_offload_pins(timeout_s=1) == 0
    assert c.has_offload_pins()
    c.release_offload_store_source(external)
    assert c.store.pool.num_free == 3
    assert c.reclaim_stale_offload_pins(timeout_s=1) == 0
    assert c.has_offload_pins()
    c.settle_offload_store(external)
    assert not c.has_offload_pins()


def test_source_lease_survives_cache_reset_until_terminal_completion():
    c = coordinator(num_units=3)
    ready(c, 101)
    operation, _ = c.acquire_checkpoint_source(101)
    c.clear_index()
    assert c.store.pool.num_free == 0
    assert c.acquire_checkpoint_source(101) is None
    # A terminal cancellation before DMA starts may settle in one phase.
    c.settle_offload_store(operation)
    assert c.store.pool.num_free == 3


def test_external_load_reserves_raw_image_units_without_publishing_checkpoint():
    c = coordinator(num_units=3)
    owner = ("request-a", 1)
    units = c.reserve_transfer_units(owner)
    assert units is not None and len(units) == 3
    assert c.store.pool.num_free == 0
    assert c.reserve_transfer_units(owner) is None
    assert c.reserve_transfer_units(("request-b", 1)) is None
    assert c.store.records == {}
    assert c.take_checkpoint_ops() == ((), ())

    c.clear_index()
    c.complete_previous_batch()
    assert c.store.pool.num_free == 0
    c.release_transfer_units(("request-a", 0))
    assert c.store.pool.num_free == 0
    c.release_transfer_units(owner)
    c.release_transfer_units(owner)
    assert c.store.pool.num_free == 3

    new_owner = ("request-a", 2)
    assert c.reserve_transfer_units(new_owner) is not None
    c.release_transfer_units(owner)
    assert c.store.pool.num_free == 0
    c.release_transfer_units(new_owner)
    assert c.store.pool.num_free == 3


def test_completed_external_load_is_adopted_as_ready_without_free_list_window():
    c = coordinator(num_units=3)
    owner = ("request-a", 1)
    units = c.reserve_transfer_units(owner)
    assert units is not None
    assert c.store.pool.num_free == 0

    assert c.adopt_transfer_units(owner, 101)
    assert c.contains(101)
    checkpoint_id = c.store.lookup(101)
    record = c.store.records[checkpoint_id]
    assert record.unit_ids == units
    assert record.pin_count == 0
    assert c.store.pool.num_free == 0
    assert not c.store._offload_ready

    c.unindex(101)
    assert c.store.pool.num_free == 3


def test_duplicate_external_load_adoption_releases_incoming_units():
    c = coordinator(num_units=6)
    canonical = ready(c, 101)
    owner = ("request-a", 1)
    incoming = c.reserve_transfer_units(owner)
    assert incoming is not None and incoming != canonical
    assert c.store.pool.num_free == 0

    assert not c.adopt_transfer_units(owner, 101)
    assert c.store.records[c.store.lookup(101)].unit_ids == canonical
    assert c.store.pool.num_free == 3


def test_failed_adoption_keeps_transfer_units_releasable(monkeypatch):
    """If adoption raises, the units must still be owned by the transfer
    record, or no release path could ever return them to the pool."""
    c = coordinator(num_units=3)
    owner = ("request-a", 1)
    assert c.reserve_transfer_units(owner) is not None

    def broken(*_args):
        raise AssertionError("owner mismatch")

    monkeypatch.setattr(c.store, "adopt_units", broken)
    with pytest.raises(AssertionError):
        c.adopt_transfer_units(owner, 101)
    c.release_transfer_units(owner)
    assert c.store.pool.num_free == 3


def test_suspended_restore_can_resume_or_release_its_source_pin():
    c = coordinator(num_units=3)
    ready(c, 101)
    checkpoint_id = c.store.lookup(101)

    assert c.begin_restore(101, dst_slot=9)
    suspended = c.suspend_queued_restore(9)
    assert suspended is not None
    assert c.take_checkpoint_ops()[1] == ()
    assert c.store.records[checkpoint_id].pin_count == 1

    c.resume_suspended_restore(suspended)
    [restore] = c.take_checkpoint_ops()[1]
    assert restore.dst_slot == 9
    c.complete_previous_batch()
    assert c.store.records[checkpoint_id].pin_count == 0

    assert c.begin_restore(101, dst_slot=10)
    suspended = c.suspend_queued_restore(10)
    assert suspended is not None
    c.release_suspended_restore(suspended)
    assert c.store.records[checkpoint_id].pin_count == 0
    assert c.take_checkpoint_ops()[1] == ()


def test_external_load_evicts_only_available_checkpoint_sources():
    c = coordinator(num_units=6)
    ready(c, 101)
    ready(c, 202)
    operation, source_units = c.acquire_checkpoint_source(101)
    incoming = c.reserve_transfer_units(("request-a", 1))
    assert incoming is not None
    assert set(incoming).isdisjoint(source_units)
    assert c.contains(101)
    assert not c.contains(202)
    assert c.store.evictions == 1
    assert c.reserve_transfer_units(("request-b", 1)) is None
    assert c.store.evictions == 1

    c.release_transfer_units(("request-a", 1))
    c.settle_offload_store(operation)
    assert c.has_available_units(6)


def test_change_log_names_the_hashes_behind_each_generation():
    c = coordinator(num_units=6)
    start = c.store.generation
    ready(c, 101)
    ready(c, 202)
    assert c.store.changed_since(start) >= {101, 202}
    assert c.store.changed_since(c.store.generation) == set()
    middle = c.store.generation
    c.unindex(101)
    assert 101 in c.store.changed_since(middle)
    assert 202 not in c.store.changed_since(middle)
    c.store.clear()
    assert c.store.changed_since(middle) is None


# -- a lazy offload tier's leases (UMBP save_policy lazy) --------------------


def test_a_reclaimable_lease_is_reclaimed_like_a_nomination_and_forfeited():
    c = coordinator(num_units=6)
    ready(c, 101)
    ready(c, 202)
    explicit, _ = c.acquire_checkpoint_source(101)
    lazy, _ = c.acquire_checkpoint_source(202, timeout_reclaimable=True)
    # Only the reclaimable lease goes after the window: the explicit one's
    # reader may still be reading, and only a report can end it.
    assert c.reclaim_stale_offload_pins(timeout_s=1e-9) == 1
    assert c.was_reclaimed(lazy) and not c.was_reclaimed(explicit)
    assert c.store.records[c.store.lookup(202)].pin_count == 0
    assert c.store.records[c.store.lookup(101)].pin_count == 1
    c.settle_offload_store(explicit)


def test_restores_of_counts_the_reads_of_a_ready_image():
    c = coordinator(num_units=6)
    assert c.restores_of(101) is None
    ready(c, 101)
    assert c.restores_of(101) == 0
    assert c.begin_restore(101, dst_slot=1)
    c.take_checkpoint_ops()
    c.complete_previous_batch()
    assert c.restores_of(101) == 1


def test_cold_candidates_are_ready_unpinned_and_not_spent_coldest_first():
    c = coordinator(num_units=9)
    for h in (101, 202, 303):
        ready(c, h)
    assert list(c.cold_offload_candidates(5)) == [101, 202, 303]
    assert list(c.cold_offload_candidates(2)) == [101, 202]
    assert list(c.cold_offload_candidates(0)) == []
    # An image a store is reading is not one; the walk from the cold end is
    # bounded (here to the coldest image alone, the pinned one).
    operation, _ = c.acquire_checkpoint_source(101)
    assert list(c.cold_offload_candidates(5, scan=1)) == []
    assert list(c.cold_offload_candidates(5)) == [202, 303]
    c.settle_offload_store(operation)
    # Nor is a spent anchor (read once by the turn that superseded it).
    assert c.begin_restore(202, dst_slot=1)
    c.take_checkpoint_ops()
    c.complete_previous_batch()
    assert list(c.cold_offload_candidates(5)) == [101, 303]


def test_an_anchor_read_by_the_turn_it_is_the_anchor_of_is_still_a_candidate():
    """A turn that stays inside its previous anchor's block resumes there and
    files no anchor past it (`superseded=False`): the image is still its
    session's newest, so a lazy tier still takes it, T1 and T2 alike."""
    c = coordinator(num_units=9)
    for h in (101, 202, 303):
        ready(c, h)
    assert c.begin_restore(101, dst_slot=1, superseded=False)
    c.take_checkpoint_ops()
    c.complete_previous_batch()
    assert c.restores_of(101) == 0
    # At the warm end, as an anchor filed now: the last candidate, not gone.
    assert list(c.cold_offload_candidates(5)) == [202, 303, 101]
