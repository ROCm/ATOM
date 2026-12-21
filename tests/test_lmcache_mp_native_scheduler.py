# SPDX-License-Identifier: MIT

"""Native-state MP admission and PAGE-image lifetime contracts."""

from types import SimpleNamespace
from weakref import WeakKeyDictionary

import numpy as np
import pytest
from conftest import MockConfig, with_min_load
from test_lmcache_mp_async_lookup import _Adapter, _Client

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
    LoadOperationId,
    SaveOperationId,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload.chunked_scheduler import DENSE_PAGE_SOURCE_SAFE_CHANNEL
from atom.kv_transfer.offload.mp import deployment, transfer
from atom.kv_transfer.offload.mp import scheduler as mp_scheduler
from atom.kv_transfer.offload.mp.connector import LMCacheMPConnectorScheduler
from atom.kv_transfer.offload.mp.native_state_scheduler import (
    NativeStateLMCacheMPConnectorScheduler,
)
from atom.kv_transfer.offload.mp.native_state_worker import (
    NATIVE_STATE_MP_STORE_CHANNEL,
)
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    PagedStateCheckpointSpec,
)
from atom.model_engine.scheduler import ScheduledBatch, ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Replay, Sequence, SequenceStatus, SequenceType
from atom.model_engine.state_runtime import StateRuntime, StateTransfer
from atom.sampling_params import SamplingParams
from tests.lmcache_mp_support import shipped_tokens as _shipped_tokens


@pytest.fixture(autouse=True)
def storage_config(monkeypatch):
    # The transport is a double; retain config/chunk validation without needing
    # the optional LMCache package or a standalone server on a CPU test runner.
    monkeypatch.setattr(
        deployment.offcfg,
        "build_lmcache_config",
        lambda kvc: SimpleNamespace(
            chunk_size=kvc["kv_connector_extra_config"]["lmcache.chunk_size"]
        ),
    )


class Adapter:
    lmcache_tokens_per_chunk = 8

    def __init__(self):
        self.queries = []
        self.freed = []
        self.ended = []
        self.closed = False

    def maybe_submit_lookup_request(self, request_id, token_ids):
        self.queries.append((request_id, list(token_ids)))

    def check_lookup_result(self, request_id):
        return len(self.queries[-1][1])

    def free_lookup_locks(self, **kwargs):
        self.freed.append(kwargs)

    def cleanup_lookup_result(self, request_id):
        pass

    def end_session(self, request_id):
        self.ended.append(request_id)

    def shutdown(self):
        self.closed = True


def make_scheduler(
    monkeypatch,
    *,
    capacity=2,
    units=30,
    role="offload",
    min_save_tokens=0,
    dcp=1,
):
    monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", str(capacity))
    if min_save_tokens is None:
        monkeypatch.delenv("OFFLOAD_MIN_SAVE_TOKENS", raising=False)
    else:
        monkeypatch.setenv("OFFLOAD_MIN_SAVE_TOKENS", str(min_save_tokens))
    adapter = Adapter()
    adapter.lmcache_tokens_per_chunk = 8 * dcp
    connections = []

    def connect(config, *, checkpoint_spec=None, images=True):
        assert images  # no bounded replay here, so saves carry their images
        connections.append(checkpoint_spec)
        return adapter

    monkeypatch.setattr(mp_scheduler, "_make_scheduler_adapter", connect)
    config = with_min_load(
        SimpleNamespace(
            kv_cache_block_size=4,
            tensor_parallel_size=8,
            decode_context_parallel_size=dcp,
            dcp_config=SimpleNamespace(interleave_size=1),
            speculative_config=None,
            hf_config=SimpleNamespace(model_type="kimi_linear"),
            kv_transfer_config={
                "kv_role": role,
                "kv_connector_extra_config": {
                    "lmcache.chunk_size": 8 * dcp,
                },
            },
        )
    )
    scheduler = NativeStateLMCacheMPConnectorScheduler(config)
    assert connections == []
    checkpoints = PagedStateCheckpointCoordinator(
        BlockPool(units),
        PagedStateCheckpointSpec(10, 50, "native-test", image_bytes=25),
        enabled=True,
    )
    manager = SimpleNamespace(
        paged_state_checkpoints=checkpoints,
        enable_prefix_caching=True,
        hash_block_size=4 * dcp,
        compute_hash=BlockManager.compute_hash,
    )
    # BlockManager's own chain walk (seed, algorithm, token slices).
    manager._hash_block_tokens = lambda seq, index: BlockManager._hash_block_tokens(
        manager, seq, index
    )
    manager._prompt_hash_chains = WeakKeyDictionary()
    manager._prompt_hashes = lambda seq: BlockManager._prompt_hashes(manager, seq)
    manager._adopt_shipped_chain = lambda seq: BlockManager._adopt_shipped_chain(
        manager, seq
    )
    manager._block_hash = lambda seq, chain, i, prev: BlockManager._block_hash(
        manager, seq, chain, i, prev
    )
    manager.prefix_hash_chain = lambda seq, hashes, blocks: BlockManager._chain_to(
        manager, seq, hashes, blocks
    )
    scheduler.bind_block_manager(manager)
    scheduler.bind_block_manager(manager)
    assert connections == [checkpoints.store.spec]
    scheduler._min_load_tokens = 0
    return scheduler, checkpoints, adapter


def test_native_scheduler_explicitly_guarantees_partial_state_deallocation(
    monkeypatch,
):
    scheduler, _, _ = make_scheduler(monkeypatch)
    seq = Sequence(list(range(24)), 4, has_per_req_cache=True)

    assert scheduler.can_partially_deallocate_state(seq) is True


def sequence(request_id=1, *, count=24, computed=16, token_offset=0):
    seq = Sequence(
        list(range(token_offset, token_offset + count)),
        4,
        id=request_id,
        has_per_req_cache=True,
    )
    seq.num_cached_tokens = computed
    seq.state_slots = [5]
    seq.block_table = list(range((count + 3) // 4))
    return seq


def checkpoint(scheduler, checkpoints, seq, boundary, *, ready=True):
    prefix_hash = scheduler._boundary_hash(seq, boundary)
    op = checkpoints.store.begin_store(prefix_hash, src_slot=seq.state_slot)
    assert op is not None
    if ready:
        checkpoints.complete_previous_batch()
    return prefix_hash, op


def terminal(scheduler, operation, *, succeeded=True):
    output = KVConnectorOutput(
        finished_saving={operation},
        connector_completions={
            ConnectorCompletion(NATIVE_STATE_MP_STORE_CHANNEL, operation, succeeded)
        },
    )
    return scheduler.process_completions(output)


def test_save_uses_ready_native_hash_and_never_copies_active_slot(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    assert seq.block_hashes == []
    prefix_hash, image = checkpoint(scheduler, checkpoints, seq, 16, ready=False)
    scheduler.update_state_after_alloc(seq)
    assert scheduler.build_connector_meta().requests == []
    assert scheduler.should_defer_free(seq) is False

    checkpoints.complete_previous_batch()
    seq.state_slots = [99]  # The native image is independent of this live slot.
    [request] = scheduler.build_connector_meta().requests
    assert isinstance(request.save_operation, SaveOperationId)
    assert request.native_state.prefix_hash == prefix_hash
    assert request.native_state.boundary_tokens == 16
    assert request.native_state.unit_ids == image.unit_ids
    assert request.native_state.destination_slot is None
    assert _shipped_tokens(request) == list(seq.token_ids[:16])
    assert request.save_spec.skip_leading_tokens == 0
    assert checkpoints.take_checkpoint_ops() == ((), ())
    checkpoints.clear_index()
    assert checkpoints.store.pool.num_free == 27

    terminal(scheduler, request.save_operation)
    assert checkpoints.store.pool.num_free == 30


def test_save_credit_is_reserved_before_native_pin(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch, capacity=1)
    seqs = [sequence(1), sequence(2, token_offset=100)]
    ids = []
    for seq in seqs:
        prefix_hash, _ = checkpoint(scheduler, checkpoints, seq, 16)
        ids.append(checkpoints.store.lookup(prefix_hash))
        scheduler.update_state_after_alloc(seq)
    [first] = scheduler.build_connector_meta().requests
    assert first.req_id == 1
    assert checkpoints.store.records[ids[0]].pin_count == 1
    assert checkpoints.store.records[ids[1]].pin_count == 0
    assert scheduler._save_tracker["2"][1] == 0
    assert scheduler.build_connector_meta().requests == []
    terminal(scheduler, first.save_operation)
    [second] = scheduler.build_connector_meta().requests
    assert second.req_id == 2
    assert second.native_state.unit_ids != first.native_state.unit_ids


def test_save_frontier_selects_existing_checkpoint_below_computed_tokens(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(computed=24)
    checkpoint(scheduler, checkpoints, seq, 8)
    scheduler.update_state_after_alloc(seq)
    [request] = scheduler.build_connector_meta().requests
    assert len(_shipped_tokens(request)) == 8
    assert request.native_state.boundary_tokens == 8
    assert scheduler._save_tracker["1"][1] == 8


def test_save_frontier_skips_checkpoints_shorter_than_min_save_tokens(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch, min_save_tokens=16)
    seq = sequence(computed=24)
    checkpoint(scheduler, checkpoints, seq, 8)
    scheduler.update_state_after_alloc(seq)
    assert scheduler.build_connector_meta().requests == []

    checkpoint(scheduler, checkpoints, seq, 16)
    [request] = scheduler.build_connector_meta().requests
    assert request.native_state.boundary_tokens == 16


def test_boundary_hash_seeds_from_cache_seed_like_block_manager(monkeypatch):
    """Multimodal requests seed their chain with cache_seed != -1; the fallback
    walk must agree with BlockManager's own chain from block 0 onward."""
    scheduler, _, _ = make_scheduler(monkeypatch)
    manager = scheduler._block_manager
    seq = sequence()
    seq.cache_seed = 987654321
    seq.block_hashes = []
    fallback = scheduler._boundary_hash(seq, 8)
    expected = manager.prefix_hash_chain(seq, [], 2)
    assert fallback == expected[1]
    assert fallback != manager.prefix_hash_chain(sequence(), [], 2)[1]

    chained = sequence(request_id=2)
    chained.cache_seed = seq.cache_seed
    chained.block_hashes = list(expected)
    assert scheduler._boundary_hash(chained, 8) == fallback


def test_save_frontier_rescans_only_when_frontier_or_checkpoints_change(
    monkeypatch,
):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(computed=24)
    checkpoint(scheduler, checkpoints, seq, 8)
    calls = []
    contains = checkpoints.contains
    monkeypatch.setattr(
        checkpoints, "contains", lambda h: calls.append(h) or contains(h)
    )

    assert scheduler._save_frontier(seq) == 8
    scanned = len(calls)
    assert scanned > 0
    assert scheduler._save_frontier(seq) == 8
    assert len(calls) == scanned  # same frontier, same checkpoints: cached

    other = sequence(2, token_offset=100)
    checkpoint(scheduler, checkpoints, other, 8)  # another request's traffic
    assert scheduler._save_frontier(seq) == 8
    assert len(calls) == scanned  # moves the store, but none of our boundaries

    checkpoint(scheduler, checkpoints, seq, 16)  # a newer checkpoint publishes
    assert scheduler._save_frontier(seq) == 16
    assert len(calls) > scanned
    rescanned = len(calls)

    checkpoints.store.unindex(scheduler._boundary_hash(seq, 16))  # ours drops
    assert scheduler._save_frontier(seq) == 8
    assert len(calls) > rescanned


def test_default_min_save_tokens_skips_a_short_prompt(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch, min_save_tokens=None)
    seq = sequence(computed=24)
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    assert scheduler._min_save_tokens == 8192
    assert scheduler.build_connector_meta().requests == []


def test_late_save_threshold_is_the_absolute_boundary_not_the_remainder(
    monkeypatch,
):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch, min_save_tokens=16)
    seq = sequence(computed=24)
    checkpoint(scheduler, checkpoints, seq, 24)
    # Already saved 16; the 8-token remainder still reaches boundary 24 >= 16.
    assert scheduler._late_save_frontier(seq, 16, 24) == 24
    scheduler._min_save_tokens = 32
    assert scheduler._late_save_frontier(seq, 16, 24) == 16


def test_store_failure_rolls_back_for_bounded_retry_and_ignores_stale_reports(
    monkeypatch,
):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    [first] = scheduler.build_connector_meta().requests
    terminal(scheduler, first.save_operation, succeeded=False)
    assert scheduler._save_tracker["1"][1] == 0
    [second] = scheduler.build_connector_meta().requests
    assert second.save_operation != first.save_operation
    terminal(scheduler, first.save_operation)
    assert scheduler._save_inflight["1"] == second.save_operation
    terminal(scheduler, second.save_operation, succeeded=False)
    [third] = scheduler.build_connector_meta().requests
    terminal(scheduler, third.save_operation, succeeded=False)
    assert scheduler.build_connector_meta().requests == []
    assert scheduler.should_defer_free(seq) is False
    assert scheduler.get_statistics()["saved_tokens"] == 0
    scheduler.request_finished(seq)
    assert scheduler._save_tracker == {}
    assert scheduler._save_failures == {}


def test_no_timeout_or_abandon_recycles_dispatched_source(monkeypatch):
    """The engine's clock-based reclaimers stay on for everything else, but
    none of them may release what a dispatched MP transfer still uses."""
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    [request] = scheduler.build_connector_meta().requests
    assert scheduler.save_abandon_timeout_s() > 0
    assert scheduler.waits_for_transfer_report(seq)
    scheduler.abandon_save(request.save_operation)
    assert scheduler.reclaim_stale_leases(1e-9) == []
    assert checkpoints.reclaim_stale_offload_pins(1e-9) == 0
    assert scheduler.should_defer_free(seq)
    terminal(scheduler, request.save_operation)


def test_page_source_safe_never_releases_the_state_image(monkeypatch):
    """PAGE chunk milestones do not prove the server read the STATE groups:
    the image stays pinned, units included, until the STORE terminal."""
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    [request] = scheduler.build_connector_meta().requests
    [pin] = checkpoints.store._offload_pins.values()
    scheduler.process_completions(
        KVConnectorOutput(
            connector_completions={
                ConnectorCompletion(
                    DENSE_PAGE_SOURCE_SAFE_CHANNEL,
                    SaveSourceGroupId(request.save_operation, ((0, 8), (8, 16))),
                    True,
                )
            }
        )
    )
    assert not pin.source_released
    terminal(scheduler, request.save_operation)
    assert not checkpoints.has_offload_pins()


@pytest.mark.parametrize("kind", ["save", "load"])
def test_a_transfer_that_never_reports_stops_the_engine(monkeypatch, kind):
    """A lost completion or a TP rank that never reports cannot be told from
    a slow DMA, so past the deadline the scheduler fails stop -- holding the
    lease rather than recycling it."""
    now = [1000.0]
    monkeypatch.setattr(transfer.time, "monotonic", lambda: now[0])
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    assert scheduler._scheduler_deadline_s == 40.0
    seq = sequence(computed=0 if kind == "load" else 16)
    if kind == "save":
        checkpoint(scheduler, checkpoints, seq, 16)
        scheduler.update_state_after_alloc(seq)
    else:
        scheduler.get_num_new_matched_tokens(seq)
        scheduler.update_state_after_alloc(seq)
        assert scheduler.should_park_for_load_after_alloc(seq)
    [request] = scheduler.build_connector_meta().requests
    assert (request.save_operation or request.load_operation) is not None

    scheduler.process_completions(KVConnectorOutput())
    now[0] += scheduler._scheduler_deadline_s - 1
    scheduler.process_completions(KVConnectorOutput())
    now[0] += 2
    with pytest.raises(transfer.LMCacheTransferUnprovable):
        scheduler.process_completions(KVConnectorOutput())


def test_a_transfer_that_reports_leaves_the_watchdog(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(transfer.time, "monotonic", lambda: now[0])
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    [request] = scheduler.build_connector_meta().requests
    scheduler.process_completions(KVConnectorOutput())
    terminal(scheduler, request.save_operation)
    assert scheduler._transfer_seen_at == {}
    now[0] += scheduler._scheduler_deadline_s + 1
    scheduler.process_completions(KVConnectorOutput())


@pytest.mark.parametrize("prompt", [8, 16, 19, 24])
@pytest.mark.parametrize("dcp", [1, 8])
def test_load_queries_safe_chunk_boundary_before_reserving_state(
    monkeypatch, prompt, dcp
):
    scheduler, checkpoints, adapter = make_scheduler(monkeypatch, dcp=dcp)
    prompt *= dcp
    seq = sequence(count=prompt, computed=0)
    seq.block_table = list(range(-(-prompt // (4 * dcp))))
    expected = ((prompt - 1) // (8 * dcp)) * (8 * dcp)
    assert scheduler.get_num_new_matched_tokens(seq) == (expected, expected > 0)
    if expected == 0:
        assert adapter.queries == []
        return
    assert adapter.queries == [
        (f"atom-offload-dp0:{seq.id}", list(seq.token_ids[:expected]))
    ]
    scheduler.update_state_after_alloc(seq)
    assert scheduler.should_park_for_load_after_alloc(seq)
    operation = seq._load_operation
    assert isinstance(operation, LoadOperationId)
    assert checkpoints.store.pool.num_free == 27
    [request] = scheduler.build_connector_meta().requests
    assert request.load_operation == operation
    assert request.native_state.boundary_tokens == expected
    assert request.native_state.destination_slot == seq.state_slot
    assert request.load_spec.lmcache_cached_tokens == expected
    assert request.load_spec.transfer_end_tokens is None
    assert _shipped_tokens(request) == list(seq.token_ids[:expected])
    assert request.block_ids == seq.block_table
    assert (
        scheduler.load_finished(LoadOperationId(seq.id, operation.generation + 1))
        is False
    )
    assert scheduler.load_finished(operation) is True
    # The completed transfer is now a reusable, unpinned READY checkpoint.
    assert checkpoints.store.pool.num_free == 27
    assert checkpoints.contains(request.native_state.prefix_hash)
    checkpoint_id = checkpoints.store.lookup(request.native_state.prefix_hash)
    assert checkpoints.store.records[checkpoint_id].pin_count == 0
    assert scheduler.load_finished(operation) is False


def test_aligned_hbm_hit_uses_incremental_native_restore(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(computed=0)
    assert scheduler.get_num_new_matched_tokens(seq) == (16, True)
    seq.num_cached_tokens = 8
    scheduler.update_state_after_alloc(seq)
    assert scheduler.should_park_for_load_after_alloc(seq) is True
    [request] = scheduler.build_connector_meta().requests
    assert request.load_spec.hbm_cached_tokens == 8
    assert request.load_spec.lmcache_cached_tokens == 16
    assert _shipped_tokens(request) == list(seq.token_ids[:16])
    assert seq.offload_load_start_tokens == 8
    assert checkpoints.store.pool.num_free == 27


def test_unaligned_hbm_hit_prefills_to_chunk_then_uses_native_restore(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(computed=0)
    assert scheduler.get_num_new_matched_tokens(seq) == (16, True)
    seq.num_cached_tokens = 4
    scheduler.update_state_after_alloc(seq)
    assert scheduler.should_park_for_load_after_alloc(seq) is False
    assert scheduler.build_connector_meta().requests == []
    assert scheduler._handoff_loads == {str(seq.id)}
    assert scheduler.adjust_prefill_chunk_after_alloc(seq, 16) == 4

    # The local prefill reaches the next LMCache chunk boundary. The same
    # lookup lease is then handed off to an incremental [8, 16) retrieve.
    seq.num_cached_tokens = 8
    assert scheduler.should_park_partial_prefill_for_load(seq) is True
    [request] = scheduler.build_connector_meta().requests
    assert request.load_spec.hbm_cached_tokens == 8
    assert request.load_spec.lmcache_cached_tokens == 16
    assert seq.offload_load_start_tokens == 8
    assert scheduler._handoff_loads == set()
    assert checkpoints.store.pool.num_free == 27


def test_incremental_restore_supersedes_queued_local_state_restore(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(computed=0)
    local_hash, _ = checkpoint(scheduler, checkpoints, seq, 8)
    assert checkpoints.begin_restore(local_hash, seq)
    local_id = checkpoints.store.lookup(local_hash)
    assert checkpoints.store.records[local_id].pin_count == 1

    assert scheduler.get_num_new_matched_tokens(seq) == (16, True)
    seq.num_cached_tokens = 8
    scheduler.update_state_after_alloc(seq)
    assert scheduler.should_park_for_load_after_alloc(seq)
    assert not checkpoints.restore_queued_for(seq.state_slot)
    [request] = scheduler.build_connector_meta().requests

    assert scheduler.load_finished(request.load_operation)
    assert checkpoints.store.records[local_id].pin_count == 0
    assert checkpoints.contains(request.native_state.prefix_hash)


def test_incremental_restore_failure_resumes_queued_local_state_restore(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(computed=0)
    local_hash, _ = checkpoint(scheduler, checkpoints, seq, 8)
    assert checkpoints.begin_restore(local_hash, seq)

    scheduler.get_num_new_matched_tokens(seq)
    seq.num_cached_tokens = 8
    scheduler.update_state_after_alloc(seq)
    assert scheduler.should_park_for_load_after_alloc(seq)
    [request] = scheduler.build_connector_meta().requests
    assert not checkpoints.restore_queued_for(seq.state_slot)

    assert scheduler.load_failed(request.load_operation)
    assert checkpoints.restore_queued_for(seq.state_slot)
    [restore] = checkpoints.take_checkpoint_ops()[1]
    assert restore.dst_slot == seq.state_slot


def test_load_capacity_failure_never_parks_or_claims_missing_state(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch, units=2)
    seq = sequence(computed=0)
    assert scheduler.get_num_new_matched_tokens(seq) == (16, True)
    scheduler.update_state_after_alloc(seq)
    assert scheduler.should_park_for_load_after_alloc(seq) is False
    assert seq.offload_loaded_tokens == 0
    assert scheduler._native_loads == {}
    assert checkpoints.store.pool.num_free == 2


def test_session_outlives_a_save_emitted_after_request_finished(monkeypatch):
    """The final save is emitted and submitted under the request's MP session
    after request_finished, so the session must not end before it settles."""
    scheduler, checkpoints, adapter = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    scheduler.request_finished(seq)
    assert adapter.ended == []

    [request] = scheduler.build_connector_meta().requests
    assert adapter.ended == []

    terminal(scheduler, request.save_operation)
    scheduler.build_connector_meta()
    assert adapter.ended == [f"atom-offload-dp0:{seq.id}"]


def test_save_admission_returns_lease_when_it_raises(monkeypatch):
    from atom.kv_transfer.offload.chunked_scheduler import (
        ChunkedOffloadSchedulerBase,
    )

    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)

    def boom(*_args, **_kwargs):
        raise RuntimeError("request construction failed")

    monkeypatch.setattr(ChunkedOffloadSchedulerBase, "_build_save_request", boom)
    with pytest.raises(RuntimeError, match="request construction failed"):
        scheduler.build_connector_meta()
    assert scheduler._native_saves == {}
    assert checkpoints.store._offload_pins == {}


def test_load_admission_returns_units_when_it_raises(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    free_before = checkpoints.store.pool.num_free
    seq = sequence(computed=0)
    scheduler.get_num_new_matched_tokens(seq)

    def boom(_slot):
        raise AssertionError("two queued restores target one slot")

    monkeypatch.setattr(scheduler._checkpoints, "suspend_queued_restore", boom)
    scheduler.update_state_after_alloc(seq)
    with pytest.raises(AssertionError, match="two queued restores"):
        scheduler.should_park_for_load_after_alloc(seq)
    assert scheduler._native_loads == {}
    assert checkpoints.store.pool.num_free == free_before


def test_load_failure_and_cancellation_wait_for_exact_terminal_report(monkeypatch):
    scheduler, checkpoints, adapter = make_scheduler(monkeypatch)
    seq = sequence(computed=0)
    scheduler.get_num_new_matched_tokens(seq)
    scheduler.update_state_after_alloc(seq)
    assert scheduler.should_park_for_load_after_alloc(seq)
    [request] = scheduler.build_connector_meta().requests
    scheduler.cancel_pending_load(seq)
    scheduler.request_finished(seq)
    assert scheduler.should_defer_free(seq)
    assert scheduler.has_pending_work()
    assert adapter.ended == []
    assert scheduler.load_failed(request.load_operation)
    assert checkpoints.store.pool.num_free == 30
    assert adapter.ended == [f"atom-offload-dp0:{seq.id}"]
    assert not scheduler.should_defer_free(seq)


def test_cancel_before_dispatch_releases_reserved_load_units(monkeypatch):
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(computed=0)
    scheduler.get_num_new_matched_tokens(seq)
    scheduler.update_state_after_alloc(seq)
    assert scheduler.should_park_for_load_after_alloc(seq)
    scheduler.cancel_pending_load(seq)
    assert scheduler._native_loads == {}
    assert checkpoints.store.pool.num_free == 30
    assert scheduler.build_connector_meta().requests == []


def test_loads_are_not_limited_by_the_save_limit(monkeypatch):
    """A restore is admitted while the save limit is full and beside other loads.

    Refusing it would recompute a prefix the tier holds. One load per request
    bounds loads by the admitted batch, and the PAGE pool itself refuses an
    image it has no room for (see the capacity-failure test above).
    """
    scheduler, checkpoints, _ = make_scheduler(monkeypatch, capacity=1)
    saving = sequence(1)
    checkpoint(scheduler, checkpoints, saving, 16)
    scheduler.update_state_after_alloc(saving)
    [request] = scheduler.build_connector_meta().requests
    loading = [
        sequence(2 + i, computed=0, token_offset=100 * (i + 1)) for i in range(3)
    ]
    for seq in loading:
        scheduler.get_num_new_matched_tokens(seq)
        scheduler.update_state_after_alloc(seq)
        assert scheduler.should_park_for_load_after_alloc(seq) is True
    assert len(scheduler._native_loads) == 3
    # Three 3-unit images reserved beside the save's pinned source.
    assert checkpoints.store.pool.num_free == 30 - 3 - 3 * 3
    terminal(scheduler, request.save_operation)


def engine_scheduler(
    monkeypatch, *, adapter=None, role="offload", midstep=False, **overrides
):
    adapter = adapter if adapter is not None else Adapter()
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    monkeypatch.setenv("OFFLOAD_MIN_SAVE_TOKENS", "0")
    monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", "2")
    monkeypatch.setattr(
        mp_scheduler, "_make_scheduler_adapter", lambda _config, **kwargs: adapter
    )
    defaults = {
        "num_kvcache_blocks": 40,
        "enable_prefix_caching": True,
        "pool_entries": {"state": 4},
        "state_checkpoint_interval_tokens": 0,
        "state_checkpoint_demand": False,
        "kv_transfer_config": {
            "kv_connector": "lmcache_mp",
            "kv_role": role,
            "kv_connector_extra_config": {"lmcache.chunk_size": 8},
        },
    }
    config = MockConfig(**{**defaults, **overrides})
    connector = LMCacheMPConnectorScheduler(config)
    monkeypatch.setattr(
        "atom.utils.forward_context.get_kvconnector", lambda _role, _config: connector
    )
    spec = PagedStateCheckpointSpec(10, 50, "native-engine-test", image_bytes=25)
    transfer = (  # readable midstep: Kimi-K3 / GDN write the anchor mid-forward
        StateTransfer.copy(spec.layout_id, readable_midstep=True, midstep_grid=1)
        if midstep
        else StateTransfer.copy(spec.layout_id)
    )
    engine = Scheduler(
        config,
        state_runtime=StateRuntime(transfer=transfer, checkpoint_spec=spec),
    )
    assert connector._block_manager is engine.block_manager
    return engine, connector, adapter


def start_engine_load(engine):
    seq = Sequence(list(range(24)), 4, has_per_req_cache=True)
    engine.add(seq)
    batch, scheduled = engine.schedule()
    assert scheduled == {}
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert seq.num_cached_tokens == 0
    assert seq.state_slot >= 0
    assert len(seq.block_table) == 6
    [request] = batch.connector_meta_output.requests
    assert request.load_operation == seq._load_operation
    assert request.native_state.destination_slot == seq.state_slot
    assert set(request.native_state.unit_ids).isdisjoint(seq.block_table)
    return seq, request


def test_engine_allocates_then_parks_and_wakes_at_exact_native_boundary(monkeypatch):
    engine, _connector, adapter = engine_scheduler(monkeypatch)
    seq, request = start_engine_load(engine)
    block_table = list(seq.block_table)
    state_slot = seq.state_slot
    expected_free = (
        engine.block_manager.kv.num_usable_blocks
        - len(block_table)
        - len(request.native_state.unit_ids)
    )
    assert engine.block_manager.kv.num_free == expected_free

    batch, scheduled = engine.schedule()
    assert scheduled == {} and batch.connector_meta_output.requests == []
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(
            finished_loading={
                LoadOperationId(seq.id, request.load_operation.generation + 1)
            }
        )
    )
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS

    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={request.load_operation})
    )
    # The transfer units remain as an unpinned READY checkpoint.
    assert engine.block_manager.kv.num_free == expected_free
    assert engine.block_manager.paged_state_checkpoints.contains(
        request.native_state.prefix_hash
    )
    batch, scheduled = engine.schedule()
    assert scheduled[seq.id] is seq
    assert seq.num_cached_tokens == 16
    assert list(batch.num_cached_tokens) == [16]
    assert list(seq.block_table) == block_table
    assert seq.state_slot == state_slot
    assert engine._num_parked_remote_kv == 0
    assert len(adapter.queries) == 1


class _MissFromAdapter(Adapter):
    """A server holding every prompt below token id `miss_from`, none above."""

    def __init__(self, miss_from):
        super().__init__()
        self.miss_from = miss_from

    def check_lookup_result(self, request_id):
        tokens = self.queries[-1][1]
        return 0 if tokens[0] >= self.miss_from else len(tokens)


def test_engine_holds_back_a_restore_while_every_restore_slot_is_taken(monkeypatch):
    """A load dispatched past the worker's two restore slots would wait there
    with no worker clock running, while its deadline counts from dispatch."""
    engine, connector, _adapter = engine_scheduler(
        monkeypatch, adapter=_MissFromAdapter(400)
    )
    seqs = [
        Sequence(list(range(100 * i, 100 * i + 24)), 4, has_per_req_cache=True)
        for i in range(3)
    ]
    for seq in seqs:
        engine.add(seq)
    batch, _ = engine.schedule()
    assert [seq.status for seq in seqs] == [
        SequenceStatus.WAITING_FOR_REMOTE_KVS,
        SequenceStatus.WAITING_FOR_REMOTE_KVS,
        SequenceStatus.WAITING,
    ]
    first = batch.connector_meta_output.requests[0]

    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={first.load_operation})
    )
    engine.schedule()
    assert seqs[2].status == SequenceStatus.WAITING_FOR_REMOTE_KVS

    # Both slots are taken again; a request the tier misses still goes ahead.
    impl = connector._require_impl()
    fourth = Sequence(list(range(400, 424)), 4, has_per_req_cache=True)
    assert connector.lookup_pending(fourth) is True
    assert impl._lookup_client.lookup(fourth.token_ids, str(fourth.id)) == 0
    assert connector.lookup_pending(fourth) is False


def test_full_restore_slots_do_not_hold_a_request_once_lookups_are_off(monkeypatch):
    """With lookups off a request without an answer starts no load, so it
    needs no restore slot; one that holds an answer still waits for one."""
    engine, connector, adapter = engine_scheduler(
        monkeypatch, adapter=_MissFromAdapter(400), role="kv_consumer"
    )
    seqs = [
        Sequence(list(range(100 * i, 100 * i + 24)), 4, has_per_req_cache=True)
        for i in range(3)
    ]
    for seq in seqs:
        engine.add(seq)
    engine.schedule()
    assert seqs[2].status == SequenceStatus.WAITING  # both slots are taken

    assert connector.set_offload_lookups(False) is True
    queries = len(adapter.queries)
    newcomer = Sequence(list(range(300, 324)), 4, has_per_req_cache=True)
    engine.add(newcomer)
    engine.schedule()
    assert seqs[2].status == newcomer.status == SequenceStatus.RUNNING
    assert len(adapter.queries) == queries

    impl = connector._require_impl()
    holder = Sequence(list(range(200, 224)), 4, has_per_req_cache=True)
    hit = impl._lookup_client.lookup(holder.token_ids, str(holder.id))
    impl._lookup_results[str(holder.id)] = (holder, hit)
    assert connector.lookup_pending(holder) is True


class _AsyncAdapter(_Adapter):
    lmcache_tokens_per_chunk = 8

    def end_session(self, request_id):
        pass


@pytest.mark.parametrize("third, runs", [(0, True), (2, False)])
def test_engine_gates_a_prefetched_answer_while_every_restore_slot_is_taken(
    monkeypatch, third, runs
):
    # Prefetched lookups answer in order: two 2-chunk hits, then `third` chunks.
    engine, _connector, _adapter = engine_scheduler(
        monkeypatch, adapter=_AsyncAdapter(_Client(0, status=[2, 2, third]))
    )
    seqs = [
        Sequence(list(range(100 * i, 100 * i + 24)), 4, has_per_req_cache=True)
        for i in range(3)
    ]
    for seq in seqs:
        engine.add(seq)
    _, scheduled = engine.schedule()
    assert [seq.status for seq in seqs] == [
        SequenceStatus.WAITING_FOR_REMOTE_KVS
    ] * 2 + [SequenceStatus.RUNNING if runs else SequenceStatus.WAITING]
    assert scheduled == ({seqs[2].id: seqs[2]} if runs else {})


def test_unaligned_hbm_handoffs_do_not_reserve_past_the_restore_slots(monkeypatch):
    """A hand-off reserves its load after admission, so `lookup_pending` never
    weighed it: three of them must not dispatch past the two restore slots."""
    scheduler, _, _ = make_scheduler(monkeypatch)
    seqs = [sequence(1 + i, computed=0, token_offset=100 * i) for i in range(3)]
    for seq in seqs:
        assert scheduler.get_num_new_matched_tokens(seq) == (16, True)
        seq.num_cached_tokens = 4
        scheduler.update_state_after_alloc(seq)
        assert scheduler.should_park_for_load_after_alloc(seq) is False
    assert scheduler._handoff_loads == {"1", "2", "3"}

    for seq in seqs:
        seq.num_cached_tokens = 8
    assert [scheduler.should_park_partial_prefill_for_load(s) for s in seqs] == [
        True,
        True,
        False,
    ]
    first, second = scheduler.build_connector_meta().requests
    assert (first.req_id, second.req_id) == (1, 2)
    assert scheduler._handoff_loads == {"3"}
    assert scheduler.should_park_partial_prefill_for_load(seqs[2]) is False

    assert scheduler.load_finished(first.load_operation)
    assert scheduler.should_park_partial_prefill_for_load(seqs[2]) is True
    [third] = scheduler.build_connector_meta().requests
    assert third.req_id == 3 and third.load_spec.hbm_cached_tokens == 8
    assert len(scheduler._native_loads) == 2


@pytest.mark.parametrize("succeeded", [True, False])
def test_engine_aborted_load_keeps_page_units_and_slot_until_terminal(
    monkeypatch, succeeded
):
    engine, _, _ = engine_scheduler(monkeypatch)
    seq, request = start_engine_load(engine)
    block_table = list(seq.block_table)
    state_slot = seq.state_slot
    seq.status = SequenceStatus.ABORTED
    engine.schedule()
    assert seq.status == SequenceStatus.FINISHED
    assert engine.deferred_free_blocks[seq.id] is seq
    assert list(seq.block_table) == block_table
    assert seq.state_slot == state_slot
    assert engine.block_manager.kv.num_free == (
        engine.block_manager.kv.num_usable_blocks
        - len(block_table)
        - len(request.native_state.unit_ids)
    )

    kwargs = {
        "finished_loading" if succeeded else "failed_loading": {request.load_operation}
    }
    engine._update_from_kv_xfer_finished(KVConnectorOutput(**kwargs))
    assert seq.id not in engine.deferred_free_blocks
    assert list(seq.block_table) == []
    assert seq.state_slot == -1
    expected_free = engine.block_manager.kv.num_usable_blocks - (
        len(request.native_state.unit_ids) if succeeded else 0
    )
    assert engine.block_manager.kv.num_free == expected_free
    assert (
        engine.block_manager.paged_state_checkpoints.contains(
            request.native_state.prefix_hash
        )
        is succeeded
    )
    assert engine._num_parked_remote_kv == 0


def test_engine_failed_native_load_recomputes_from_zero_without_reallocation(
    monkeypatch,
):
    engine, connector, adapter = engine_scheduler(monkeypatch)
    seq, request = start_engine_load(engine)
    state_slot = seq.state_slot
    block_table = list(seq.block_table)
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(failed_loading={request.load_operation})
    )
    assert connector._save_tracker[str(seq.id)][1] == 0
    batch, scheduled = engine.schedule()
    assert scheduled[seq.id] is seq
    assert seq.num_cached_tokens == 0
    assert list(batch.num_cached_tokens) == [0]
    assert seq.offload_load_failed is True
    assert list(seq.block_table) == block_table
    assert seq.state_slot == state_slot
    assert engine._num_parked_remote_kv == 0
    assert len(adapter.queries) == 1


def test_engine_releases_retired_request_when_unpinned_candidate_is_evicted(
    monkeypatch,
):
    engine, connector, _ = engine_scheduler(monkeypatch)
    bm = engine.block_manager
    seq = Sequence(list(range(24)), 4, has_per_req_cache=True)
    assert bm.allocate(seq, bm.can_allocate(seq))
    bm.hash_blocks(seq, 16)
    seq.num_cached_tokens = 16
    checkpoints = bm.paged_state_checkpoints
    prefix_hash, _ = checkpoint(connector, checkpoints, seq, 16)
    connector.update_state_after_alloc(seq)
    seq.type = SequenceType.PREFILL
    seq.status = SequenceStatus.RUNNING
    engine.running.append(seq)
    batch = ScheduledBatch(
        {seq.id: seq},
        [8],
        8,
        total_tokens_num_prefill=8,
        total_seqs_num=1,
        total_seqs_num_prefill=1,
        num_cached_tokens=[16],
        is_final_chunk=[True],
    )
    engine.postprocess(
        [seq],
        ScheduledBatchOutput([seq.id], [(engine.eos_token_id,)], None, None, None),
        batch=batch,
    )
    assert seq.status == SequenceStatus.FINISHED
    # A not-yet-admitted candidate owns no PAGE lease. The request's KV blocks
    # and active SLOT are therefore released immediately.
    assert seq.id not in engine.deferred_free_blocks
    assert seq.state_slot == -1
    assert list(seq.block_table) == []
    assert connector._native_saves == {}
    checkpoint_id = checkpoints.store.lookup(prefix_hash)
    assert checkpoints.store.records[checkpoint_id].pin_count == 0

    # The next admission may evict this waiting candidate. It has never been
    # sent, so there will be no GPU completion naming this finished request.
    checkpoints.unindex(prefix_hash)
    assert connector.has_pending_work()
    engine._update_from_kv_xfer_finished(KVConnectorOutput())
    assert seq.id not in engine.deferred_free_blocks
    assert bm.kv.num_free == bm.kv.num_usable_blocks
    assert connector._retired_requests == {}
    assert connector._save_tracker == {}
    assert not connector.has_pending_work()


# --- Bounded replay over a KV-only load ------------------------------------


class _ReachAdapter(Adapter):
    """A stock server whose PAGE KV for the prompt reaches `reach` tokens."""

    def __init__(self, reach):
        super().__init__()
        self.reach = reach

    def check_lookup_result(self, request_id):
        return self.reach


_REPLAY = 7


def replaying_engine(monkeypatch, *, reach=32, hbm=16, **overrides):
    """A replaying engine whose HBM holds `hbm` prompt tokens with no checkpoint
    and whose LMCache holds the PAGE KV to `reach`, and a waiting 40-token
    prompt over both."""
    adapter = _ReachAdapter(reach)
    engine, connector, _ = engine_scheduler(
        monkeypatch, adapter=adapter, state_replay_tokens=_REPLAY, **overrides
    )
    bm = engine.block_manager
    if hbm:
        first = Sequence(list(range(hbm)) + [900] * 4, 4, has_per_req_cache=True)
        assert bm.allocate(first, bm.can_allocate(first))
        bm.hash_blocks(first, first.num_tokens)
        bm.deallocate(first)
    seq = Sequence(list(range(40)), 4, has_per_req_cache=True)
    engine.add(seq)
    return engine, connector, adapter, seq


def test_engine_kv_only_load_then_replays_below_the_reach(monkeypatch):
    engine, _, _, seq = replaying_engine(monkeypatch)
    batch, scheduled = engine.schedule()
    assert scheduled == {}
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert seq.replays_hit and seq.replay_kv_load
    assert seq.num_cached_tokens == 16  # the HBM hit; the load runs from there
    [request] = batch.connector_meta_output.requests
    assert request.native_state.kv_only and not request.native_state.unit_ids
    assert request.native_state.boundary_tokens == 32
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={request.load_operation})
    )
    batch, scheduled = engine.schedule()
    assert scheduled[seq.id] is seq
    # The slot is fresh: the forward replays the field below the reach.
    assert seq.replay == Replay(32, True, (), 32 - _REPLAY)
    assert list(batch.num_cached_tokens) == [32 - _REPLAY]
    assert batch.replaying == {0: seq.replay}
    # The replayed rows are recomputed, not a hit.
    assert seq.prefix_cache_hit_tokens == 32 - _REPLAY


def test_engine_failed_kv_only_load_replays_below_the_hbm_hit(monkeypatch):
    engine, _, _, seq = replaying_engine(monkeypatch)
    batch, _ = engine.schedule()
    [request] = batch.connector_meta_output.requests
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(failed_loading={request.load_operation})
    )
    batch, scheduled = engine.schedule()
    assert scheduled[seq.id] is seq
    # `num_cached_tokens` stayed at the HBM hit; the slot is fresh, so the
    # resume replays below it.
    assert seq.replay == Replay(16, True, (), 16 - _REPLAY)
    assert list(batch.num_cached_tokens) == [16 - _REPLAY]


def test_engine_replay_wider_than_the_budget_resumes_after_its_load(monkeypatch):
    """After the load the replay (7 rows) is wider than a 4-token budget: it
    resumes anyway and continues in the next forwards."""
    adapter = _ReachAdapter(32)
    engine, _, _ = engine_scheduler(
        monkeypatch,
        adapter=adapter,
        state_replay_tokens=_REPLAY,
        max_num_batched_tokens=4,
    )
    seq = Sequence(list(range(40)), 4, has_per_req_cache=True)
    engine.add(seq)
    batch, _ = engine.schedule()
    [request] = batch.connector_meta_output.requests
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={request.load_operation})
    )
    batch, scheduled = engine.schedule()
    assert scheduled[seq.id] is seq
    assert list(batch.num_scheduled_tokens) == [4]
    assert seq.replay == Replay(32, True, (), 32 - _REPLAY)


def _woken(engine, seq):
    """Land `seq`'s KV-only load and wake it without admitting it: no room yet,
    so it waits at the head of `waiting` holding its blocks."""
    batch, _ = engine.schedule()
    [request] = batch.connector_meta_output.requests
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={request.load_operation})
    )
    engine._resolve_offload_load(seq)
    assert engine._is_offload_prefill_resume(seq)
    assert seq.status == SequenceStatus.WAITING and seq.replays_hit
    assert seq.num_cached_tokens == 32


def test_engine_head_probe_keeps_a_woken_replay(monkeypatch):
    """The delayer's head probe does not re-decide a woken request's hit: a
    checkpoint cut just below the reach since would turn the replay off, and
    the forward resume at the reach on a fresh state slot."""
    engine, _, _, seq = replaying_engine(monkeypatch)
    _woken(engine, seq)
    monkeypatch.setattr(
        engine.block_manager,
        "_gated_hit",
        lambda _seq, compressed_hit, _hashes, **_kw: compressed_hit,
    )
    assert engine._can_admit_head_prefill()
    assert seq.replays_hit
    batch, scheduled = engine.schedule()
    assert scheduled[seq.id] is seq
    assert seq.replay == Replay(32, True, (), 32 - _REPLAY)
    assert list(batch.num_cached_tokens) == [32 - _REPLAY]


def test_engine_estimates_a_woken_replay_from_its_forward_start(monkeypatch):
    """The local prefill probe and the DP cost estimate (#2551) start a woken
    replay below the reach, as admission does."""
    engine, _, _, seq = replaying_engine(monkeypatch)
    _woken(engine, seq)
    assert engine._local_prefill_pending_work(limits=engine._prefill_limits()) == (
        True,
        40 - (32 - _REPLAY),
        1,
        False,
    )
    starts = []
    real_cost = engine._chunk_cost
    monkeypatch.setattr(
        engine,
        "_chunk_cost",
        lambda start, k: starts.append(start) or real_cost(start, k),
    )
    engine._estimate_prefill_chunk_cost(limits=engine._prefill_limits())
    assert starts == [32 - _REPLAY]


def test_engine_kv_only_loads_count_against_parked_capacity(monkeypatch):
    """A replay that loads its KV first parks, so it waits for a parked slot
    like any remote load."""
    engine, _, _, seq = replaying_engine(monkeypatch, max_num_seqs=1)
    other = Sequence(list(range(40)), 4, has_per_req_cache=True)
    engine.add(other)
    engine.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert other.status == SequenceStatus.WAITING
    assert not other.block_table and engine._num_parked_remote_kv == 1


def test_engine_unaligned_hbm_hit_replays_without_a_load(monkeypatch):
    """An HBM hit off LMCache's chunk grid cannot start a KV-only load: the
    request replays below the HBM hit at once."""
    engine, _, _, seq = replaying_engine(monkeypatch, hbm=12)
    batch, scheduled = engine.schedule()
    assert scheduled[seq.id] is seq
    assert not seq.replay_kv_load
    assert seq.replay == Replay(12, True, (), 12 - _REPLAY)
    assert list(batch.num_cached_tokens) == [12 - _REPLAY]


# -- early tier load on the native-state engine ------


class _EarlyDelayer:
    """A prefill delayer that holds until `allow` is set."""

    is_local = False
    max_queue_ms = None
    kv_high_watermark = 0.9
    rank_prefill_costs = []  # noqa: RUF012

    def __init__(self):
        self.allow = False

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, **_):
        from atom.model_engine.prefill_delayer import PrefillDecision

        return PrefillDecision(allow=self.allow, prefillable_ranks=1)

    def notify_prefill_executed(self): ...


def _async_adapter(chunks, base=Adapter):
    """`base` with the async-lookup surface over a fake server answering
    `chunks` LMCache chunks: what the lookup client needs to answer a lookup
    without blocking the scheduler."""
    from test_lmcache_mp_async_lookup import _Adapter as AsyncAdapter
    from test_lmcache_mp_async_lookup import _Client

    class _Both(base):
        lmcache_tokens_per_chunk = 8

        def __init__(self, *args):
            base.__init__(self, *args)
            fake = AsyncAdapter(_Client(chunks=chunks))
            self._client = fake._client
            self._parallel = fake._parallel
            self._pending_lookups = fake._pending_lookups
            self._lookup_results = fake._lookup_results
            self._create_key = fake._create_key

    return _Both


def _holding_engine(monkeypatch, adapter, **overrides):
    # A 40-block pool: the default 15% cap would not fit one prompt.
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC", "0.9")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK", "0.95")
    engine, connector, _ = engine_scheduler(monkeypatch, adapter=adapter, **overrides)
    # Only the Mooncake Store opts in; these tests cover the scheduler's
    # state-carrying early-load path through a connector that holds state, the
    # scheduler-side implementation behind the shell.
    connector = connector._require_impl()
    engine.kv_connector = connector
    monkeypatch.setattr(type(connector), "supports_early_load", True)
    delayer = _EarlyDelayer()
    engine.set_prefill_delayer(delayer)
    return engine, connector, delayer


def _until_parked(engine, seq, ticks=6):
    for _ in range(ticks):
        batch, scheduled = engine.schedule()
        if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
            return batch, scheduled
    raise AssertionError(
        f"never parked {dict(engine._early_load.skips)} {engine._early_load.settled}"
    )


def test_early_load_page_only_replay_parks_on_a_hold_tick_and_prefills_on_fire(
    monkeypatch,
):
    """PAGE-only + bounded replay (DeepSeek-V4): the KV-only load is submitted on
    a HOLD tick the lookup answered on; the replayed prefill waits for a FIRE."""
    adapter = _async_adapter(4, _ReachAdapter)(32)
    engine, _, delayer = _holding_engine(
        monkeypatch, adapter, state_replay_tokens=_REPLAY
    )
    bm = engine.block_manager
    first = Sequence(list(range(16)) + [900] * 4, 4, has_per_req_cache=True)
    assert bm.allocate(first, bm.can_allocate(first))
    bm.hash_blocks(first, first.num_tokens)
    bm.deallocate(first)
    seq = Sequence(list(range(40)), 4, has_per_req_cache=True)
    engine.add(seq)

    batch, scheduled = _until_parked(engine, seq)

    assert scheduled == {} and not delayer.allow  # a HOLD tick
    assert seq.replays_hit and seq.replay_kv_load
    assert seq.num_cached_tokens == 16
    assert list(engine.waiting) == [seq]
    [request] = batch.connector_meta_output.requests  # shipped with this tick
    assert request.native_state.kv_only and not request.native_state.unit_ids
    assert request.native_state.boundary_tokens == 32
    assert engine._early_load.submitted == 1

    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={request.load_operation})
    )
    batch, scheduled = engine.schedule()  # loaded, still HOLD: no prefill
    assert scheduled == {}
    # The loaded boundary is resolved before sizing prefill; HOLD still
    # launches no model work and leaves the owned blocks reserved.
    assert seq.status == SequenceStatus.WAITING

    delayer.allow = True
    batch, scheduled = engine.schedule()
    assert scheduled[seq.id] is seq
    assert seq.replay == Replay(32, True, (), 32 - _REPLAY)
    assert list(batch.num_cached_tokens) == [32 - _REPLAY]
    assert engine._num_parked_remote_kv == 0
    assert seq.id not in engine._early_load.entries


def test_early_load_waits_for_an_answered_lookup(monkeypatch):
    """No answer yet (the server has not acked): nothing is allocated, and the
    engine does not block on a synchronous lookup."""
    adapter = _async_adapter(4, _ReachAdapter)(32)
    adapter._client.lookup_future.done = False
    engine, _, _ = _holding_engine(monkeypatch, adapter, state_replay_tokens=_REPLAY)
    seq = Sequence(list(range(40)), 4, has_per_req_cache=True)
    engine.add(seq)

    for _ in range(4):
        engine.schedule()

    assert seq.status == SequenceStatus.WAITING and not seq.block_table
    assert engine._early_load.skips["lookup_not_ready"] == 1
    assert len(adapter._client.lookups) == 1  # one async lookup, no sync ones
    adapter._client.lookup_future.done = True
    _until_parked(engine, seq)


def test_early_load_state_image_load_parks_early(monkeypatch):
    """Without a replay the load carries a state image; it is parked early
    exactly as the admission pass would park it."""
    adapter = _async_adapter(2)()
    engine, _, _ = _holding_engine(monkeypatch, adapter)
    seq = Sequence(list(range(24)), 4, has_per_req_cache=True)
    engine.add(seq)
    for _ in range(4):
        engine.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert seq.state_slot >= 0 and len(seq.block_table) == 6


def test_early_load_abort_gives_the_native_load_back(monkeypatch):
    adapter = _async_adapter(4, _ReachAdapter)(32)
    engine, _, _ = _holding_engine(monkeypatch, adapter, state_replay_tokens=_REPLAY)
    free = engine.block_manager.kv.num_free
    seq = Sequence(list(range(40)), 4, has_per_req_cache=True)
    engine.add(seq)
    batch, _ = _until_parked(engine, seq)
    [request] = batch.connector_meta_output.requests

    assert engine.abort_request(seq.id)
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={request.load_operation})
    )
    engine.schedule()

    assert engine._num_parked_remote_kv == 0
    assert not engine._early_load.entries
    assert engine.block_manager.kv.num_free == free


def test_the_shell_forwards_a_taken_back_admission_to_the_scheduler(monkeypatch):
    """Phase 2 takes an admission back through the connector the engine holds;
    the shell must hand it to the implementation that armed it."""
    _, connector, _ = engine_scheduler(monkeypatch)
    taken_back = []
    monkeypatch.setattr(
        connector._require_impl(), "cancel_preadmission", taken_back.append
    )
    connector.cancel_preadmission("seq")
    assert taken_back == ["seq"]


@pytest.mark.parametrize("switch", ["0", "1"])
def test_a_decoding_requests_save_waits_until_it_finishes(monkeypatch, switch):
    """`OFFLOAD_MP_DEFER_DECODE_SAVE`: once the prompt is computed, the save is
    held while the request decodes (prefill saves are not) and goes out at the
    first build after the request finishes."""
    monkeypatch.setenv("OFFLOAD_MP_DEFER_DECODE_SAVE", switch)
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    prefilling = sequence(request_id=1, count=24, computed=16)
    checkpoint(scheduler, checkpoints, prefilling, 16)
    decoding = sequence(request_id=2, count=16, computed=16, token_offset=100)
    h, _ = checkpoint(scheduler, checkpoints, decoding, 16)
    for seq in (prefilling, decoding):
        scheduler.update_state_after_alloc(seq)
        seq.status = SequenceStatus.RUNNING

    emitted = {r.req_id for r in scheduler.build_connector_meta().requests}
    assert emitted == ({1} if switch == "1" else {1, 2})
    if switch == "0":
        return
    assert scheduler.build_connector_meta().requests == []
    assert scheduler._perf_counters["save_deferred_steps"] == 2
    assert scheduler.should_defer_free(decoding) is False  # preemptable

    decoding.leave_reason = "stop"  # as `Scheduler._mark_finished`
    assert scheduler.should_defer_free(decoding) is True  # the late save is owed
    scheduler.request_finished(decoding)
    decoding.status = SequenceStatus.FINISHED
    [request] = scheduler.build_connector_meta().requests
    assert request.req_id == 2
    assert request.native_state.prefix_hash == h
    assert request.native_state.boundary_tokens == 16
    terminal(scheduler, request.save_operation)
    assert scheduler.should_defer_free(decoding) is False


def test_held_decode_saves_never_pin_their_requests(monkeypatch):
    """Every decoding request may hold its save, and none is pinned by it:
    preempting one drops its held save; one with a save in flight, or one
    finishing, stays pinned."""
    monkeypatch.setenv("OFFLOAD_MP_DEFER_DECODE_SAVE", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    first = sequence(request_id=1, count=16, computed=16)
    checkpoint(scheduler, checkpoints, first, 16)
    second = sequence(request_id=2, count=16, computed=16, token_offset=100)
    checkpoint(scheduler, checkpoints, second, 16)
    for seq in (first, second):
        scheduler.update_state_after_alloc(seq)
        seq.status = SequenceStatus.RUNNING

    prefilling = sequence(request_id=3, count=24, computed=16, token_offset=200)
    checkpoint(scheduler, checkpoints, prefilling, 16)
    scheduler.update_state_after_alloc(prefilling)
    prefilling.status = SequenceStatus.RUNNING

    [request] = scheduler.build_connector_meta().requests  # the other two hold
    assert request.req_id == 3
    assert scheduler._perf_counters["save_deferred_steps"] == 2
    assert scheduler.should_defer_free(first) is False
    assert scheduler.should_defer_free(second) is False
    prefilling.num_cached_tokens = 24  # decoding now, its prefill save in flight
    assert scheduler.should_defer_free(prefilling) is True
    second.status = SequenceStatus.ABORTED  # aborted, its leave reason not set yet
    assert scheduler.should_defer_free(second) is True
    second.status = SequenceStatus.RUNNING
    scheduler._active_load_operations["1"] = (first, None)  # a load into its blocks
    assert scheduler.should_defer_free(first) is True
    del scheduler._active_load_operations["1"]

    first.status = SequenceStatus.WAITING  # as `Scheduler.preempt`, before the free
    scheduler.release_stalled_save(first)
    assert "1" not in scheduler._save_tracker
    first.num_cached_tokens = 0
    assert scheduler.build_connector_meta().requests == []  # nothing reads its blocks

    second.leave_reason = "stop"
    assert scheduler.should_defer_free(second) is True
    scheduler.request_finished(second)
    second.status = SequenceStatus.FINISHED
    [late] = scheduler.build_connector_meta().requests
    assert late.req_id == 2
    assert scheduler.should_defer_free(second) is True  # in flight
    scheduler.release_stalled_save(second)
    assert "2" in scheduler._save_tracker


def test_dropping_a_held_save_cleans_up_only_its_own_lifecycle(monkeypatch):
    """Preempting a holder whose earlier save failed drops its retry record
    with the held save; releasing a stale request object leaves the tracker
    entry of a newer request under the same id alone."""
    monkeypatch.setenv("OFFLOAD_MP_DEFER_DECODE_SAVE", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(request_id=1, count=24, computed=16)
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    seq.status = SequenceStatus.RUNNING
    [request] = scheduler.build_connector_meta().requests  # a prefill save
    terminal(scheduler, request.save_operation, succeeded=False)
    assert scheduler._failed_save_retries["1"][0] is seq
    seq.num_cached_tokens = 24  # decoding now: its save is held
    assert scheduler.build_connector_meta().requests == []
    assert scheduler.should_defer_free(seq) is False

    seq.status = SequenceStatus.WAITING  # as `Scheduler.preempt`
    scheduler.release_stalled_save(seq)
    assert "1" not in scheduler._save_tracker
    assert "1" not in scheduler._failed_save_retries

    newer = sequence(request_id=1, count=16, computed=16, token_offset=100)
    checkpoint(scheduler, checkpoints, newer, 16)
    scheduler.update_state_after_alloc(newer)  # the same id, a new request
    seq.num_cached_tokens = 24
    scheduler.release_stalled_save(seq)  # the stale object again
    assert scheduler._save_tracker["1"][0] is newer


@pytest.mark.parametrize("switch", ["0", "1"])
def test_a_request_finishing_before_its_checkpoint_is_ready_still_saves(
    monkeypatch, switch
):
    """`ATOM_SCHED_SAVE_PENDING_CKPT`: a max_tokens=1 request finishes while
    its prompt-end image is still being stored. Off, the save is dropped at
    `request_finished` (the image is not READY yet); on, the save stays open
    and the ordinary save loop emits it once the image lands."""
    monkeypatch.setenv("ATOM_SCHED_SAVE_PENDING_CKPT", switch)
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    h, _op = checkpoint(scheduler, checkpoints, seq, 16, ready=False)  # being stored
    scheduler.update_state_after_alloc(seq)
    seq.leave_reason = "stop"
    scheduler.request_finished(seq)
    assert scheduler.should_defer_free(seq) is (switch == "1")

    checkpoints.complete_previous_batch()  # READY a batch later
    assert checkpoints.contains(h)
    requests = scheduler.build_connector_meta().requests
    if switch == "0":
        assert requests == []
        return
    [request] = requests
    assert request.native_state.prefix_hash == h
    assert request.native_state.boundary_tokens == 16
    assert scheduler.should_defer_free(seq) is True  # in flight
    terminal(scheduler, request.save_operation)
    assert scheduler.should_defer_free(seq) is False


def test_a_save_that_exhausted_its_retries_does_not_hold_the_request(monkeypatch):
    """`ATOM_SCHED_SAVE_PENDING_CKPT`: a boundary whose save failed
    `_MAX_SAVE_ATTEMPTS` times is not waited for again. The MP connector opts
    out of the engine's clock-based reclaim, so it would hold the finished
    request forever."""
    monkeypatch.setenv("ATOM_SCHED_SAVE_PENDING_CKPT", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    for _ in range(3):
        [request] = scheduler.build_connector_meta().requests
        terminal(scheduler, request.save_operation, succeeded=False)
    assert scheduler.build_connector_meta().requests == []
    seq.leave_reason = "stop"
    assert scheduler.should_defer_free(seq) is False


def test_an_image_only_filed_does_not_hold_the_request(monkeypatch):
    """A filed image dies with the request (`forget_pending`) and an idle
    engine never drains it, so it must not keep the request open."""
    monkeypatch.setenv("ATOM_SCHED_SAVE_PENDING_CKPT", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoints.checkpoint(seq, 0, scheduler._boundary_hash(seq, 16))
    scheduler.update_state_after_alloc(seq)
    seq.leave_reason = "stop"
    assert scheduler.should_defer_free(seq) is False


def test_a_store_dropped_before_it_lands_stops_the_wait(monkeypatch):
    monkeypatch.setenv("ATOM_SCHED_SAVE_PENDING_CKPT", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    h, _op = checkpoint(scheduler, checkpoints, seq, 16, ready=False)
    scheduler.update_state_after_alloc(seq)
    seq.leave_reason = "stop"
    assert scheduler.should_defer_free(seq) is True
    checkpoints.unindex(h)  # its boundary block was evicted
    assert scheduler.should_defer_free(seq) is False


def test_an_unaligned_or_aborted_pending_checkpoint_is_not_waited_for(monkeypatch):
    monkeypatch.setenv("ATOM_SCHED_SAVE_PENDING_CKPT", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence()
    checkpoint(scheduler, checkpoints, seq, 12, ready=False)  # off the 8-grid
    scheduler.update_state_after_alloc(seq)
    seq.leave_reason = "stop"
    assert scheduler.should_defer_free(seq) is False
    other = sequence(2, token_offset=100)
    checkpoint(scheduler, checkpoints, other, 16, ready=False)
    scheduler.update_state_after_alloc(other)
    other.leave_reason = "aborted"
    assert scheduler.should_defer_free(other) is False


def test_another_request_under_the_same_id_is_not_held(monkeypatch):
    """The save tracker names the request object it tracks: another request
    under the same id (a resubmitted id) is not held for that one's store."""
    monkeypatch.setenv("ATOM_SCHED_SAVE_PENDING_CKPT", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    tracked = sequence()
    checkpoint(scheduler, checkpoints, tracked, 16, ready=False)
    scheduler.update_state_after_alloc(tracked)
    other = sequence()  # same id and prompt, another request object
    other.leave_reason = "stop"
    assert scheduler.should_defer_free(other) is False
    tracked.leave_reason = "stop"
    assert scheduler.should_defer_free(tracked) is True


def _one_token_beside_a_decode(monkeypatch):
    """An engine in deferred-output mode, the anchor written mid-forward
    (Kimi-K3), with a decoding request and a one-token request added."""
    monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")  # anchor on the 8 grid
    engine, _connector, _ = engine_scheduler(
        monkeypatch,
        adapter=_MissFromAdapter(0),  # nothing in the tier
        midstep=True,
        state_checkpoint_interval_tokens=-1,
        pool_entries={"state": 8},
    )
    assert engine.is_deferred_out
    decode = Sequence(
        list(range(5000, 5010)),
        4,
        sampling_params=SamplingParams(max_tokens=12),
        has_per_req_cache=True,
    )
    one = Sequence(
        list(range(100, 126)),
        4,
        sampling_params=SamplingParams(max_tokens=1),
        has_per_req_cache=True,
    )
    for seq in (decode, one):
        engine.add(seq)
    return engine, decode, one


def _engine_step(engine, held, saves, k):
    """One `schedule()`/`postprocess()` round in deferred-output mode; every
    save it emits completes at once. Returns the ids sampled this step (their
    output is processed next step) and the running token counter."""
    result = engine.schedule()
    batch = result[0] if result is not None else None
    meta = batch.connector_meta_output if batch is not None else None
    new = [r for r in getattr(meta, "requests", []) if r.save_operation]
    saves += [(r.save_operation.req_id, r.native_state.boundary_tokens) for r in new]
    if batch is None or not batch.req_ids:
        if engine.owes_output():
            engine.postprocess((), _deferred_out(held), batch=None)
            held = []
    else:
        out, held = _deferred_out(held), []
        for i, rid in enumerate(batch.req_ids):
            if i < batch.total_seqs_num_prefill and not batch.is_final_chunk[i]:
                continue
            k += 1
            held.append((rid, (1000 + k,)))
        engine.postprocess(list(result[1].values()), out, batch=batch)
    ops = {r.save_operation for r in new}
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(
            finished_saving=set(ops),
            connector_completions={
                ConnectorCompletion(NATIVE_STATE_MP_STORE_CHANNEL, op, True)
                for op in ops
            },
        )
    )
    return held, k


@pytest.mark.parametrize("switch", ["0", "1"])
def test_a_one_token_request_beside_a_decode_saves_its_anchor(monkeypatch, switch):
    """`ATOM_SCHED_SAVE_PENDING_CKPT` through `schedule()`/`postprocess()` in
    deferred-output mode, the anchor written mid-forward (Kimi-K3): another
    request keeps decoding, so the step after the one-token request's prefill
    begins its store before the finish lands, and the save is emitted. A lone
    request (the next step runs nothing) still gets no save, switch or not."""
    monkeypatch.setenv("ATOM_SCHED_SAVE_PENDING_CKPT", switch)
    engine, decode, one = _one_token_beside_a_decode(monkeypatch)
    saves, held, k = [], [], 0  # held: ids sampled last step (deferred output)
    for _ in range(40):
        held, k = _engine_step(engine, held, saves, k)
    assert one.is_finished and decode.is_finished
    assert ((one.id, 24) in saves) is (switch == "1"), saves


def test_a_deferral_whose_store_is_dropped_is_freed_by_the_next_engine_step(
    monkeypatch,
):
    """A finished request held whole for its pending prompt-end store gets no
    transfer report when that store is dropped before it lands: the next
    engine step's completion poll asks the connector again (its retired-request
    sweep) and the request's blocks are freed."""
    monkeypatch.setenv("ATOM_SCHED_SAVE_PENDING_CKPT", "1")
    engine, _decode, one = _one_token_beside_a_decode(monkeypatch)
    # No early block release (as behind a MultiConnector with a P/D producer,
    # which reports no protected blocks): the whole request waits in
    # `deferred_free_blocks`.
    engine.kv_connector._impl._early_release = False
    saves, held, k = [], [], 0
    for _ in range(40):
        held, k = _engine_step(engine, held, saves, k)
        if one.id in engine.deferred_free_blocks:
            break
    assert one.id in engine.deferred_free_blocks, "never held for its store"
    assert one.block_table
    checkpoints = engine.block_manager.paged_state_checkpoints
    anchor = engine.kv_connector._impl._boundary_hash(one, 24)  # on the 8 grid
    assert checkpoints.store.contains_or_pending(anchor)
    checkpoints.unindex(anchor)  # dropped before it lands
    engine.schedule()
    engine._update_from_kv_xfer_finished(KVConnectorOutput())  # nothing reported
    assert one.id not in engine.deferred_free_blocks
    assert list(one.block_table) == []


def _deferred_out(ids_tokens):
    n = len(ids_tokens)
    return ScheduledBatchOutput(
        req_ids=[rid for rid, _ in ids_tokens],
        token_ids=[tuple(t) for _, t in ids_tokens],
        num_rejected=np.zeros(n, np.int32),
        num_bonus=np.zeros(n, np.int32),
        draft_token_ids=None,
        is_deferred_out=True,
    )


def _anchor_chunk(monkeypatch, switch="1", **overrides):
    """The anchor grid a real `Scheduler` + `BlockManager` gets from binding
    the real LMCache MP shell (server chunk 8, hash block 4)."""
    monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", switch)
    engine, _, _ = engine_scheduler(monkeypatch, adapter=_ReachAdapter(32), **overrides)
    return engine.block_manager._anchor_chunk_tokens


@pytest.mark.parametrize("role", ["offload", "kv_producer"])
def test_a_tier_saving_images_floors_anchors_to_the_server_chunk(monkeypatch, role):
    """`ATOM_SCHED_ANCHOR_TIER_CHUNK`: the native-state bind floors prompt-end
    anchors to the server's chunk. A save-only role saves on the same grid."""
    assert _anchor_chunk(monkeypatch, role=role) == 8


@pytest.mark.parametrize(
    "off",
    [
        {"role": "kv_consumer"},  # saves nothing
        {"state_replay_tokens": _REPLAY},  # PAGE KV alone: no image on the grid
        {"switch": "0"},
    ],
)
def test_no_floor_without_image_saves_or_with_the_switch_off(monkeypatch, off):
    """Beside the same engine with the floor engaged, so the case is what
    keeps the anchors where they are."""
    assert _anchor_chunk(monkeypatch) == 8
    assert _anchor_chunk(monkeypatch, **off) == 0


@pytest.mark.parametrize("switch", ["0", "1"])
def test_a_decoding_requests_save_waits_until_it_finishes(monkeypatch, switch):
    """`OFFLOAD_MP_DEFER_DECODE_SAVE`: once the prompt is computed, the save is
    held while the request decodes (prefill saves are not) and goes out at the
    first build after the request finishes."""
    monkeypatch.setenv("OFFLOAD_MP_DEFER_DECODE_SAVE", switch)
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    prefilling = sequence(request_id=1, count=24, computed=16)
    checkpoint(scheduler, checkpoints, prefilling, 16)
    decoding = sequence(request_id=2, count=16, computed=16, token_offset=100)
    h, _ = checkpoint(scheduler, checkpoints, decoding, 16)
    for seq in (prefilling, decoding):
        scheduler.update_state_after_alloc(seq)
        seq.status = SequenceStatus.RUNNING

    emitted = {r.req_id for r in scheduler.build_connector_meta().requests}
    assert emitted == ({1} if switch == "1" else {1, 2})
    if switch == "0":
        return
    assert scheduler.build_connector_meta().requests == []
    assert scheduler._perf_counters["save_deferred_steps"] == 2
    assert scheduler.should_defer_free(decoding) is False  # preemptable

    decoding.leave_reason = "stop"  # as `Scheduler._mark_finished`
    assert scheduler.should_defer_free(decoding) is True  # the late save is owed
    scheduler.request_finished(decoding)
    decoding.status = SequenceStatus.FINISHED
    [request] = scheduler.build_connector_meta().requests
    assert request.req_id == 2
    assert request.native_state.prefix_hash == h
    assert request.native_state.boundary_tokens == 16
    terminal(scheduler, request.save_operation)
    assert scheduler.should_defer_free(decoding) is False


def test_held_decode_saves_never_pin_their_requests(monkeypatch):
    """Every decoding request may hold its save, and none is pinned by it:
    preempting one drops its held save; one with a save in flight, or one
    finishing, stays pinned."""
    monkeypatch.setenv("OFFLOAD_MP_DEFER_DECODE_SAVE", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    first = sequence(request_id=1, count=16, computed=16)
    checkpoint(scheduler, checkpoints, first, 16)
    second = sequence(request_id=2, count=16, computed=16, token_offset=100)
    checkpoint(scheduler, checkpoints, second, 16)
    for seq in (first, second):
        scheduler.update_state_after_alloc(seq)
        seq.status = SequenceStatus.RUNNING

    prefilling = sequence(request_id=3, count=24, computed=16, token_offset=200)
    checkpoint(scheduler, checkpoints, prefilling, 16)
    scheduler.update_state_after_alloc(prefilling)
    prefilling.status = SequenceStatus.RUNNING

    [request] = scheduler.build_connector_meta().requests  # the other two hold
    assert request.req_id == 3
    assert scheduler._perf_counters["save_deferred_steps"] == 2
    assert scheduler.should_defer_free(first) is False
    assert scheduler.should_defer_free(second) is False
    prefilling.num_cached_tokens = 24  # decoding now, its prefill save in flight
    assert scheduler.should_defer_free(prefilling) is True
    second.status = SequenceStatus.ABORTED  # aborted, its leave reason not set yet
    assert scheduler.should_defer_free(second) is True
    second.status = SequenceStatus.RUNNING
    scheduler._active_load_operations["1"] = (first, None)  # a load into its blocks
    assert scheduler.should_defer_free(first) is True
    del scheduler._active_load_operations["1"]

    first.status = SequenceStatus.WAITING  # as `Scheduler.preempt`, before the free
    scheduler.release_stalled_save(first)
    assert "1" not in scheduler._save_tracker
    first.num_cached_tokens = 0
    assert scheduler.build_connector_meta().requests == []  # nothing reads its blocks

    second.leave_reason = "stop"
    assert scheduler.should_defer_free(second) is True
    scheduler.request_finished(second)
    second.status = SequenceStatus.FINISHED
    [late] = scheduler.build_connector_meta().requests
    assert late.req_id == 2
    assert scheduler.should_defer_free(second) is True  # in flight
    scheduler.release_stalled_save(second)
    assert "2" in scheduler._save_tracker


def test_dropping_a_held_save_cleans_up_only_its_own_lifecycle(monkeypatch):
    """Preempting a holder whose earlier save failed drops its retry record
    with the held save; releasing a stale request object leaves the tracker
    entry of a newer request under the same id alone."""
    monkeypatch.setenv("OFFLOAD_MP_DEFER_DECODE_SAVE", "1")
    scheduler, checkpoints, _ = make_scheduler(monkeypatch)
    seq = sequence(request_id=1, count=24, computed=16)
    checkpoint(scheduler, checkpoints, seq, 16)
    scheduler.update_state_after_alloc(seq)
    seq.status = SequenceStatus.RUNNING
    [request] = scheduler.build_connector_meta().requests  # a prefill save
    terminal(scheduler, request.save_operation, succeeded=False)
    assert scheduler._failed_save_retries["1"][0] is seq
    seq.num_cached_tokens = 24  # decoding now: its save is held
    assert scheduler.build_connector_meta().requests == []
    assert scheduler.should_defer_free(seq) is False

    seq.status = SequenceStatus.WAITING  # as `Scheduler.preempt`
    scheduler.release_stalled_save(seq)
    assert "1" not in scheduler._save_tracker
    assert "1" not in scheduler._failed_save_retries

    newer = sequence(request_id=1, count=16, computed=16, token_offset=100)
    checkpoint(scheduler, checkpoints, newer, 16)
    scheduler.update_state_after_alloc(newer)  # the same id, a new request
    seq.num_cached_tokens = 24
    scheduler.release_stalled_save(seq)  # the stale object again
    assert scheduler._save_tracker["1"][0] is newer
