# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Early Store allocation is resource bookkeeping, not a prefill commit."""

import pytest
from conftest import MockConfig
from test_mooncake_store_offload import (
    MooncakeStoreOffloadScheduler,
    _completed_match,
    _config,
    _hashes,
    _store_chunks,
)
from test_mooncake_store_offload import (
    aiter_arch as store_aiter_arch,
)
from test_mooncake_store_offload import (
    cluster as store_cluster,
)
from test_pd_early_handoff import (
    _d_scheduler,
    _pair,
    _wire,
    decode_worker,
    idle_producer,
    make_scheduler_connector,
    mc,
    p_params,
    post_write_requests,
)
from test_scheduler import _step
from test_scheduler_early_load import _Connector, _Delayer

from atom.kv_transfer.disaggregation.multi import multi_connector as multi_mod
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.sampling_params import SamplingParams

aiter_arch = store_aiter_arch
cluster = store_cluster


def _composite(monkeypatch, tier, sched=None):
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    sched = sched or Scheduler(
        MockConfig(
            num_kvcache_blocks=100,
            max_num_batched_tokens=64,
            max_num_seqs=8,
            enable_prefix_caching=True,
        )
    )
    producer = make_scheduler_connector(monkeypatch, True, early=True)
    monkeypatch.setattr(
        multi_mod, "_build_subconnectors", lambda config, role: [producer, tier]
    )
    sched.kv_connector = multi_mod.MultiConnectorScheduler(sched.config)
    sched.kv_connector.bind_block_manager(sched.block_manager)
    delayer = _Delayer()
    sched.set_prefill_delayer(delayer)
    return sched, producer, delayer


@pytest.mark.parametrize("parks", [True, False])
def test_hold_load_acceptance_or_refusal_never_answers_uncommitted_prefill(
    monkeypatch, seq_factory, parks
):
    """Real scheduler/composite/P-D path; the tier's IO decision is controlled."""
    tier = _Connector()
    tier.parks = parks
    sched, producer, _ = _composite(monkeypatch, tier)
    seq = seq_factory(list(range(16)), kv_transfer_params=p_params("hold-decision"))
    clock = [100.0]
    monkeypatch.setattr(mc.time, "monotonic", lambda: clock[0])
    sched.add(seq)
    batch, scheduled = sched.schedule()
    assert not scheduled and batch.total_seqs_num_prefill == 0
    assert not producer._early_answer.sent
    assert not producer._answered and not producer._chunked_waiting
    if parks:
        assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        assert len(seq.block_table) == producer._pinned_pages == 4
        assert str(seq.id) in producer._awaiting_send
        assert batch.connector_meta_output.metas[0].chunked_admissions == {
            seq.id: "hold-decision"
        }
    else:
        assert seq.status == SequenceStatus.WAITING and not seq.block_table
        assert not producer._pinned_pages and not producer._awaiting_send
        assert not batch.connector_meta_output.metas[0].chunked_admissions
    clock[0] += 301
    producer.build_connector_meta()
    assert seq.status != SequenceStatus.ABORTED
    assert not producer._early_answer.sent and not producer._chunked_waiting


def test_real_store_hold_completion_answers_at_first_fire_without_recharging_pins(
    monkeypatch, seq_factory, cluster, aiter_arch
):
    """Native Store scheduler/metadata with CPU Store IO; continue actual
    HOLD -> loaded HOLD -> FIRE, not a direct invocation of the answer hook."""
    store = MooncakeStoreOffloadScheduler(_config("offload", offload_min_load_tokens=0))
    store._min_load_tokens = 0
    sched, producer, delayer = _composite(monkeypatch, store)
    seq, ds = _pair(seq_factory, "real-store-hold", list(range(16)))
    try:
        _store_chunks(cluster, _hashes(16), range(2))
        assert _completed_match(store, seq)[0] > 0
        sched.add(seq)
        hold, selected = sched.schedule()
        assert not selected and hold.total_seqs_num_prefill == 0
        assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        assert producer._pinned_pages == len(seq.block_table) == 4
        assert not producer._early_answer.sent
        assert hold.connector_meta_output.metas[0].chunked_admissions == {
            seq.id: "real-store-hold"
        }
        worker, _, _, destinations = idle_producer()
        worker.start_load_kv(hold.connector_meta_output.metas[0])
        assert worker._chunked_prefills["real-store-hold"].num_ready_blocks == 0
        assert worker._chunked_admissions == {seq.id: "real-store-hold"}
        assert not worker._pending_chunked_requests
        sched.finished_recving_kv_req_ids.append(
            seq.id
        )  # completed controlled Store IO
        loaded_hold, selected = sched.schedule()
        assert not selected and loaded_hold.total_seqs_num_prefill == 0
        assert not producer._early_answer.sent and producer._pinned_pages == 4
        delayer.allow = True
        fired, selected = sched.schedule()
        assert seq.id in selected and fired.total_seqs_num_prefill == 1
        assert producer._early_answer.sent == ["real-store-hold"]
        assert producer._pinned_pages == 4  # no double charge at the later commit
        assert not fired.connector_meta_output.metas[0].chunked_admissions
        worker.start_load_kv(fired.connector_meta_output.metas[0])
        assert worker._chunked_admissions == {seq.id: "real-store-hold"}
        assert not worker._pending_chunked_requests  # no D write before relay
        d = _d_scheduler(monkeypatch, num_blocks=100)
        d.add(ds)  # the first real notice may now be relayed
        dbatch, _ = d.schedule()
        receiver = decode_worker(destinations[0])
        _wire(worker, receiver)
        receiver.start_load_kv(dbatch.connector_meta_output)
        post_write_requests(receiver, monkeypatch)
        output = worker.get_finished()
        assert mc.ConnectorCompletion("pd_admission_ready", seq.id, True) in (
            output.connector_completions
        )
        producer.process_pd_completions(output)
        assert not producer._pinned_pages and not producer._early_sources
    finally:
        store.close()


def test_real_store_hbm_skip_rolls_back_hold_without_starting_a_clock(
    monkeypatch, seq_factory, cluster, aiter_arch
):
    monkeypatch.setenv("OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT", "0")
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=100,
            max_num_batched_tokens=64,
            max_num_seqs=8,
            enable_prefix_caching=True,
        )
    )
    seed = seq_factory(list(range(20)), sampling_params=SamplingParams(max_tokens=1))
    sched.add(seed)
    batch, selected = sched.schedule()
    assert seed.id in selected
    _step(sched, batch, [seed.id])
    store = MooncakeStoreOffloadScheduler(_config("offload", offload_min_load_tokens=0))
    store._min_load_tokens = 0
    sched, producer, _ = _composite(monkeypatch, store, sched)
    seq = seq_factory(list(range(20)), kv_transfer_params=p_params("store-skip"))
    try:
        _store_chunks(cluster, _hashes(20), range(1))
        assert _completed_match(store, seq) == (8, True)  # real HBM already has 16
        sched.add(seq)
        batch, selected = sched.schedule()
        assert not selected and batch.total_seqs_num_prefill == 0
        assert seq.status == SequenceStatus.WAITING and not seq.block_table
        assert not producer._early_answer.sent and not producer._chunked_waiting
        assert not producer._pinned_pages and not producer._awaiting_send
        assert not batch.connector_meta_output.metas[0].chunked_admissions
        clock = mc.time.monotonic()
        monkeypatch.setattr(mc.time, "monotonic", lambda: clock + 301)
        producer.build_connector_meta()
        assert seq.status == SequenceStatus.WAITING
    finally:
        store.close()


def test_abort_after_hold_source_dispatch_clears_internal_registration_and_claim(
    monkeypatch, seq_factory
):
    sched, producer, _ = _composite(monkeypatch, _Connector())
    seq = seq_factory(list(range(16)), kv_transfer_params=p_params("hold-abort"))
    sched.add(seq)
    hold, selected = sched.schedule()
    assert not selected and not producer._early_answer.sent
    worker, _, _, _ = idle_producer()
    worker.start_load_kv(hold.connector_meta_output.metas[0])
    assert worker._chunked_admissions == {seq.id: "hold-abort"}
    assert sched.abort_request(seq.id)
    assert seq._awaiting_aborted_load_cleanup
    # The external tier IO is now complete. Only then may the scheduler
    # finish the abort and publish cancellation of the P/D source.
    assert sched._finish_aborted_load_cleanup(seq.id)
    worker.start_load_kv(producer.build_connector_meta())
    sched._update_from_kv_xfer_finished(worker.get_finished())
    sched._update_from_kv_xfer_finished(
        worker.get_finished()
    )  # retire pending admission
    assert not worker._chunked_prefills and not worker._chunked_local_ids
    assert not worker._chunked_admissions and not worker._pending_chunked_requests
    assert not producer._early_answer.sent and not producer._awaiting_send
    assert not producer._pinned_pages and not producer._early_sources
