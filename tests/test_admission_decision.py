# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One test per condition of the per-request admission answer
(`Scheduler._admission_decision`), of the walk the prefill probes read
(`Scheduler._admission_walk`) and of the estimate that reads it."""

import pytest
from conftest import MockConfig
from test_pd_admission import HoldingDelayer
from test_pd_chunked_transfer import mc, scheduler_connector
from test_scheduler_early_load import _Connector, _make

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine import scheduler as scheduler_mod
from atom.model_engine.request import NO_KV_RECEIVER, server_abort
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus


def _probe_rows(sched):
    """`(rows, requests)` the local probe counts for this tick."""
    _prefillable, rows, requests, _stopped = sched._probe_local_prefill_work(
        sched._unreserved_prefill_limits
    )
    return rows, requests


def _parked(sched, seq):
    """Queue `seq` as a request parked for a load in flight: it takes a parked
    seat."""
    seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched.waiting.append(seq)
    sched._count_inflight_load(seq)
    return seq


class _TierConnector(_Connector):
    """An offload tier with nothing to load early. `detachable`: a request
    with an HBM hit need not wait for its lookup."""

    supports_early_load = False

    def __init__(self, match=(0, False), detachable=False):
        super().__init__()
        self.match = match
        self.detachable = detachable

    def can_detach_lookup(self, seq, num_hbm_tokens):
        return self.detachable

    def detach_lookup(self, seq, num_hbm_tokens):
        return self.detachable


# -- the estimate's `prefillable` -------------------------------------


def _estimate_and_head(sched):
    limits = sched._unreserved_prefill_limits
    cost, prefillable = sched._estimate_prefill_work(limits)
    return cost, prefillable, sched._can_admit_head_prefill(limits)


def test_the_estimate_is_prefillable_on_a_request_only_admission_can_tell(
    seq_factory,
):
    """An offload tier, every seat taken by a parked load, and a request too
    large for the free blocks: whether it needs a seat for a load of its own
    only the connector can tell. The estimate counts no row for it, yet
    answers prefillable as the head probe does."""
    sched = Scheduler(MockConfig(max_num_seqs=1, num_kvcache_blocks=10))
    sched.kv_connector = _TierConnector()
    _parked(sched, seq_factory(list(range(8))))
    holder = seq_factory(list(range(32)))
    assert sched.block_manager.allocate(holder, 0)
    sched.add(seq_factory(list(range(100, 116))))
    cost, prefillable, head = _estimate_and_head(sched)
    assert cost == 0
    assert prefillable is head is True


def _sched_with_a_held_partial(seq_factory):
    """A 48-token prompt after its first 16-token chunk, held until the batch
    that files its checkpoint is out (`_checkpoint_holds`)."""
    sched = Scheduler(
        MockConfig(
            max_num_batched_tokens=16,
            num_kvcache_blocks=64,
            enable_chunked_prefill=True,
        )
    )
    partial = seq_factory(list(range(48)))
    sched.add(partial)
    assert sched.schedule() is not None
    sched._advance_prefill_on_schedule([partial], [16], [False])
    assert partial.is_partial_prefill and sched._partial_prefill_count == 1
    sched._checkpoint_holds[partial.id] = 16
    return sched


def test_the_estimate_is_prefillable_with_only_a_held_partial_prefill(seq_factory):
    """A held partial prefill runs no chunk and nothing waits: the estimate
    still answers prefillable, as the head probe does for any partial."""
    sched = _sched_with_a_held_partial(seq_factory)
    _cost, prefillable, head = _estimate_and_head(sched)
    assert prefillable is head is True


def test_no_probe_counts_a_held_partial_prefill(seq_factory):
    """Phase 1 skips a held partial prefill, so the tick runs only the waiting
    request's rows: the estimate and the local probe count those alone."""
    sched = _sched_with_a_held_partial(seq_factory)
    waiting = seq_factory(list(range(100, 108)))
    sched.add(waiting)
    cost, _prefillable, _head = _estimate_and_head(sched)
    assert cost == pytest.approx(sched._chunk_cost(0, 8))
    assert _probe_rows(sched) == (8, 1)
    batch, _ = sched.schedule()
    assert list(batch.req_ids) == [waiting.id]
    assert list(batch.num_scheduled_tokens) == [8]


# -- a request aborted between the tick's start and Phase 2 -----------


def test_an_admission_that_expires_under_the_probes_is_finished_the_same_tick(
    monkeypatch, seq_factory
):
    """Asking the P/D admission gate expires a request whose decode never
    answered: the Mooncake connector marks it ABORTED. The probes ask the gate
    after the tick's start has finished the aborted requests and before
    Phase 2, which therefore meets an aborted request and finishes it, rather
    than leaving it in the queue for another tick."""
    sched = Scheduler(MockConfig())
    sched.kv_connector = scheduler_connector(monkeypatch, True, admission_timeout_s=5)
    sched.set_prefill_delayer(HoldingDelayer(allow=True))
    now = [100.0]
    monkeypatch.setattr(mc.time, "monotonic", lambda: now[0])
    seq = seq_factory(
        list(range(10)),
        kv_transfer_params={
            "chunked_transfer": True,
            "do_remote_decode": True,
            "transfer_id": "xfer",
        },
    )
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING and seq in sched.waiting
    now[0] += 10.0
    sched.schedule()
    assert not sched.waiting
    assert seq in sched._rejected and seq.leave_reason == "aborted"


def _chunked_prefill(seq_factory, first, transfer_id):
    """A P/D prefill request whose decode has not reserved its blocks yet."""
    return seq_factory(
        list(range(first, first + 10)),
        kv_transfer_params={
            "chunked_transfer": True,
            "do_remote_decode": True,
            "transfer_id": transfer_id,
        },
    )


@pytest.mark.parametrize("why", ["expired", "retired"])
def test_a_held_tick_finishes_a_request_the_connector_aborts_behind_the_head(
    monkeypatch, seq_factory, why
):
    """The Mooncake connector aborts a waiting request in place, when its
    admission expires or when its transfer was retired before the decode
    reached it. Not at the head, and on ticks the delayer holds, so neither the
    aborted-head loop nor Phase 2 reaches it: the start of the next tick
    finishes it from the connector's record (`take_aborted_waiting`)."""
    sched = Scheduler(MockConfig())
    conn = scheduler_connector(monkeypatch, True, admission_timeout_s=5)
    sched.kv_connector = conn
    sched.set_prefill_delayer(HoldingDelayer())
    now = [100.0]
    monkeypatch.setattr(mc.time, "monotonic", lambda: now[0])
    head = seq_factory(list(range(200, 204)))  # local: no admission to wait for
    aborted = _chunked_prefill(seq_factory, 0, "xfer")
    sched.add(head)
    sched.add(aborted)
    sched.schedule()
    assert list(sched.waiting) == [head, aborted]
    if why == "expired":
        now[0] += 10.0
        assert not conn.admission_ready(aborted)
    else:
        report = mc.ConnectorCompletion("pd_admission_ready", aborted.id, False)
        conn.process_pd_completions(KVConnectorOutput(connector_completions={report}))
    assert aborted.status == SequenceStatus.ABORTED and aborted in sched.waiting
    sched.schedule()
    assert list(sched.waiting) == [head]
    assert aborted in sched._rejected and aborted.leave_reason == "aborted"


# -- parks ------------------------------------------------------------


def test_an_early_load_in_flight_keeps_its_place_through_phase_2(
    monkeypatch, seq_factory
):
    """On a tick that admits prefill, Phase 2 parks a request whose early load
    is in flight where it stands: a request that arrived later and does not
    fit the step stays behind it."""
    sched, delayer, (loading,) = _make(monkeypatch, seq_factory)
    sched.schedule()  # held: only the early load runs
    assert loading.id in sched._early_load.entries
    assert loading.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched.kv_connector.match = (0, False)
    first, later = seq_factory(list(range(64))), seq_factory(list(range(8)))
    for seq in (first, later):
        sched.add(seq)
    delayer.allow = True
    batch, _ = sched.schedule()
    assert list(batch.req_ids) == [first.id]  # the step's whole budget
    assert list(sched.waiting) == [loading, later]


# -- the walk's seats -------------------------------------------------


@pytest.mark.parametrize("detachable", [True, False])
def test_the_probes_count_a_request_that_need_not_wait_for_its_lookup(
    monkeypatch, seq_factory, detachable
):
    """Every parked seat is taken. A request whose HBM hit makes its tier
    lookup pointless (`_can_detach_tier_lookup`) loads nothing and needs none:
    the probes count its rows, as Phase 2 admits it. Without that answer it may
    still load, so they count none and leave it to admission."""
    monkeypatch.setattr(scheduler_mod.envs, "OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT", True)
    sched = Scheduler(
        MockConfig(max_num_seqs=1, num_kvcache_blocks=64, enable_prefix_caching=True)
    )
    sched.kv_connector = _TierConnector(match=(8, True), detachable=detachable)
    bm = sched.block_manager
    cached = seq_factory(list(range(16)))
    assert bm.allocate(cached, 0)
    bm.hash_blocks(cached, cached.num_tokens)
    bm.deallocate(cached)
    _parked(sched, seq_factory(list(range(200, 208))))
    seq = seq_factory(list(range(24)))
    sched.add(seq)
    rows = _probe_rows(sched)
    assert rows == ((8, 1) if detachable else (0, 0))
    batch = sched.schedule()
    assert (seq in sched.running) is detachable
    if detachable:
        assert list(batch[0].num_scheduled_tokens) == [8]


# -- media, seats and budget ------------------------------------------


def test_a_decode_leg_whose_tier_declines_its_load_is_finished_without_its_media(
    seq_factory,
):
    """A decode leg whose media its prefill kept passes admission on a tier
    hit. The tier declining the load after `allocate` leaves a local prefill,
    which would run its image placeholders as text: Phase 2 finishes the
    request and frees its blocks."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=16))
    sched.kv_connector = _TierConnector(match=(8, True))
    sched.kv_connector.parks = False
    free = sched.block_manager.pool_occupancy()["free"]
    seq = seq_factory(list(range(16)), kv_transfer_params={"transfer_id": "x"})
    seq.media_on_prefill_instance = True
    sched.add(seq)
    sched.schedule()
    assert not sched.waiting and seq not in sched.running
    assert seq in sched._rejected
    assert server_abort(seq.leave_reason) == NO_KV_RECEIVER
    assert sched.block_manager.pool_occupancy()["free"] == free


def test_the_estimate_is_not_prefillable_when_nothing_can_be_admitted(seq_factory):
    """No partial prefill, and a waiting request the free blocks cannot hold:
    the estimate answers as the head probe does, not prefillable."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=10))
    holder = seq_factory(list(range(32)))
    assert sched.block_manager.allocate(holder, 0)
    sched.add(seq_factory(list(range(100, 116))))
    cost, prefillable, head = _estimate_and_head(sched)
    assert cost == 0
    assert prefillable is head is False


def test_the_probes_count_no_second_partial_prefill_the_first_leaves_no_room_for(
    seq_factory,
):
    """Two partial prefills with 12 tokens left each, under a 16-token budget:
    the first leaves 4, under one aligned chunk, so Phase 1 resumes it alone
    and the probes count its rows alone."""
    sched = Scheduler(
        MockConfig(
            max_num_batched_tokens=16,
            num_kvcache_blocks=64,
            enable_chunked_prefill=True,
        )
    )
    for first in (0, 100):
        seq = seq_factory(list(range(first, first + 32)))
        assert sched.block_manager.allocate(seq, 0)
        seq.num_cached_tokens = 20
        seq.is_partial_prefill = True
        seq.status = SequenceStatus.RUNNING
        sched.running.append(seq)
        sched._partial_prefill_count += 1
    cost, _prefillable, _head = _estimate_and_head(sched)
    assert cost == pytest.approx(sched._chunk_cost(20, 12))
    assert _probe_rows(sched) == (12, 0)
    batch, _ = sched.schedule()
    assert list(batch.num_scheduled_tokens) == [12]


# -- the tier's lookup, hit and load ----------------------------------


def _cached_prefix(sched, seq_factory, tokens):
    """Leave the first `tokens` tokens of `range(...)` cached and free."""
    bm = sched.block_manager
    cached = seq_factory(list(range(tokens)))
    assert bm.allocate(cached, 0)
    bm.hash_blocks(cached, cached.num_tokens)
    bm.deallocate(cached)


@pytest.mark.parametrize("declined", [False, True])
def test_only_a_request_that_may_detach_is_admitted_over_a_pending_lookup(
    monkeypatch, seq_factory, declined
):
    """The tier has not answered yet. An HBM hit admits the request without the
    answer, and the connector is told (`detach_lookup`); one whose earlier
    detach was undone (`_decline_lookup_detach`) waits. The probes count the
    same."""
    monkeypatch.setattr(scheduler_mod.envs, "OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT", True)
    sched = Scheduler(MockConfig(num_kvcache_blocks=64, enable_prefix_caching=True))
    conn = sched.kv_connector = _TierConnector(detachable=True)
    told = []
    conn.lookup_pending = conn.lookup_would_defer = lambda seq: True
    conn.detach_lookup = lambda seq, num_hbm_tokens: told.append(seq.id) or True
    _cached_prefix(sched, seq_factory, 16)
    seq = seq_factory(list(range(24)))
    sched.add(seq)
    if declined:
        sched._decline_lookup_detach(seq)
    assert _probe_rows(sched) == ((0, 0) if declined else (8, 1))
    sched.schedule()
    assert (seq in sched.running) is not declined
    assert told == ([] if declined else [seq.id])


def test_the_probes_leave_a_declined_detach_to_admission_when_seats_are_full(
    monkeypatch, seq_factory
):
    """Its earlier detach undone, a request takes the ordinary lookup path and
    may need a parked seat for a load; every one is taken."""
    monkeypatch.setattr(scheduler_mod.envs, "OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT", True)
    sched = Scheduler(
        MockConfig(max_num_seqs=1, num_kvcache_blocks=64, enable_prefix_caching=True)
    )
    sched.kv_connector = _TierConnector(match=(8, True), detachable=True)
    _cached_prefix(sched, seq_factory, 16)
    _parked(sched, seq_factory(list(range(200, 208))))
    seq = seq_factory(list(range(24)))
    sched.add(seq)
    sched._decline_lookup_detach(seq)
    assert _probe_rows(sched) == (0, 0)
    sched.schedule()
    assert seq not in sched.running


def test_phase_2_lowers_an_unaligned_hit_so_the_tiers_load_starts_there(seq_factory):
    """The HBM hit ends 4 tokens into the tier's second 16-token chunk: Phase 2
    parks the request for a load that starts at the chunk's floor."""
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=64, enable_prefix_caching=True, offload_min_load_tokens=8
        )
    )
    conn = sched.kv_connector = _TierConnector(match=(32, True))
    conn.chunk_size, conn.lowers_hbm_hit_to_chunk = 16, True
    conn.held_tier_hit = lambda seq: 48
    _cached_prefix(sched, seq_factory, 20)
    seq = seq_factory(list(range(64)))
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert seq.num_cached_tokens == 16


def test_a_load_covering_the_whole_prompt_resumes_without_a_replay(seq_factory):
    """The load covers all 16 tokens, so the last block is computed again for
    its logits. That is where the request resumes: no rows below the resume
    point, no replay."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    sched.kv_connector = _TierConnector()
    seq = seq_factory(list(range(16)))
    assert sched.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = 16
    seq.offload_loaded = True
    sched.waiting.append(seq)
    batch, _ = sched.schedule()
    assert list(batch.num_scheduled_tokens) == [4]
    assert seq.num_cached_tokens == 12
    assert seq.replay is None


@pytest.mark.parametrize("hbm, tier, expected", [(16, 0, 16), (16, 32, 32)])
def test_the_prefix_wait_is_asked_past_what_hbm_and_the_tier_hold(
    seq_factory, hbm, tier, expected
):
    """A request waits for a running producer's prefix only for what neither
    HBM nor the tier already gives it."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=64, enable_prefix_caching=True))
    _cached_prefix(sched, seq_factory, hbm)
    sched._local_prefill_coalescing = True
    asked = []
    sched._wait_for_inflight_prefix = lambda seq, cached: asked.append(cached) or True
    seq = seq_factory(list(range(64)))
    seq.offload_joint.kv_prefix_tokens = tier
    sched.add(seq)
    sched.schedule()
    assert asked == [expected]
    assert seq in sched.waiting


# -- a request the probes register and Phase 2 rejects ----------------


@pytest.mark.parametrize("held_first", [False, True])
def test_a_rejected_request_a_probe_registered_with_the_transport_is_withdrawn(
    monkeypatch, seq_factory, held_first
):
    """A chunked P/D prefill request over `max_model_len`, behind one whose
    decode has not answered. The walk asks the admission gate first, which
    registers the request with Mooncake; Phase 2 then rejects it. Finishing it
    ends the wait for its decode, and the worker is told to cancel the
    transfer, in the same metadata as the registration or after it. On a held
    tick Phase 2 does not run, so the request stays registered until one that
    does."""
    sched = Scheduler(MockConfig(max_model_len=16, num_kvcache_blocks=64))
    conn = sched.kv_connector = scheduler_connector(monkeypatch, True)
    delayer = HoldingDelayer(allow=not held_first)
    sched.set_prefill_delayer(delayer)
    head = _chunked_prefill(seq_factory, 0, "head")
    long = seq_factory(
        list(range(100, 120)),
        kv_transfer_params={
            "chunked_transfer": True,
            "do_remote_decode": True,
            "transfer_id": "long",
        },
    )
    sched.add(head)
    sched.add(long)
    assert not sched._can_admit_head_prefill(sched._unreserved_prefill_limits)
    assert conn._pending_chunked_admissions == {head.id: "head", long.id: "long"}
    if held_first:
        batch, _ = sched.schedule()
        meta = batch.connector_meta_output
        assert meta.chunked_admissions == {head.id: "head", long.id: "long"}
        assert long.id not in meta.reqs_to_save
        assert list(sched.waiting) == [head, long]
        assert set(conn._chunked_waiting) == {head.id, long.id}
        delayer.allow = True
    batch, _ = sched.schedule()
    assert list(sched.waiting) == [head]
    assert long in sched._rejected and long.leave_reason.startswith("unschedulable")
    assert set(conn._chunked_waiting) == {head.id}
    if not held_first:
        # Registered by the walk and withdrawn in the same metadata.
        assert long.id in batch.connector_meta_output.chunked_admissions
    assert batch.connector_meta_output.reqs_to_save[long.id].prefill_aborted
    sched.schedule()  # nothing registers it again
    assert set(conn._chunked_waiting) == {head.id}
