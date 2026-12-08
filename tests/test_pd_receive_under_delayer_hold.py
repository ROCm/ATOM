# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A P/D consumer takes a landed receive into its next decode batch whatever
the prefill delayer decides (jgong5/ATOM#4477).

The first decode of a receive runs no prefill, so it must not wait for a tick
the delayer fires: under DP that tick comes only once the group's prefill
fills or stalls (`ATOM_PREFILL_DELAYER_STALL_TICKS`). Prefill admission stays
behind the delayer, and the delayer is still asked once a tick on every rank.

CPU only: a real `Scheduler` with a P/D consumer connector double, and either a
scripted delayer or a real two-rank `PrefillDelayer` whose peer is injected
into its all_reduce.
"""

from types import SimpleNamespace

import pytest
import torch
from conftest import MockConfig
from test_scheduler import _ConnectorNamespace

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.prefill_delayer import (
    _FIXED_SLOTS,
    PrefillDecision,
    PrefillDelayer,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus, SequenceType
from atom.sampling_params import SamplingParams

T0 = 42  # the producer's first sampled token


class _Delayer:
    """Scripted cross-DP delayer: `allow` is the group's decision and
    `prefillable_ranks` how many ranks of the group have prefill."""

    is_local = False
    max_queue_ms = None
    rank_prefill_costs: tuple = ()

    def __init__(self, allow=False, prefillable_ranks=1):
        self.allow = allow
        self.prefillable_ranks = prefillable_ranks
        self.calls = []

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, **kwargs):
        self.calls.append(kwargs)
        return PrefillDecision(self.allow, self.prefillable_ranks)


def _consumer(*, mixed=False, max_num_seqs=8, delayer=None, token_graphs=False):
    sched = Scheduler(
        MockConfig(
            enable_mixed_prefill_decode=mixed,
            kv_cache_block_size=16,
            num_kvcache_blocks=64,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=64,
            max_model_len=256,
        ),
        prefill_token_graphs=token_graphs,
    )
    sched.kv_connector = _ConnectorNamespace(is_producer=False, is_offload=False)
    sched.set_prefill_delayer(delayer)
    return sched


def _decoding(sched, max_tokens=1000):
    """A request already decoding on this rank."""
    seq = Sequence(
        [11] * 15, block_size=16, sampling_params=SamplingParams(max_tokens=max_tokens)
    )
    assert sched.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = len(seq)
    seq.append_token(7)
    seq.type = SequenceType.DECODE
    seq.status = SequenceStatus.RUNNING
    seq.prefill_completed = True
    sched.running.append(seq)
    return seq


def _parked_receive(sched, token=22):
    """A P/D request admitted earlier: its blocks are allocated and its KV is
    in flight from the producer."""
    seq = Sequence(
        [token] * 15,
        block_size=16,
        sampling_params=SamplingParams(max_tokens=1000),
        kv_transfer_params={"first_token_id": T0},
    )
    sched.add(seq)
    assert sched.block_manager.allocate(seq, sched.block_manager.can_allocate(seq))
    seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched._count_inflight_load(seq)
    return seq


def _report(sched, seq):
    """The worker's `get_finished` report of the receive, as the engine hands
    it over after a step."""
    sched._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_recving={str(seq.id)})
    )


def _step(sched, batch, scheduled):
    """Postprocess the forward the engine ran for `batch`."""
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=list(scheduled),
            token_ids=[(999,)] * len(scheduled),
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
        batch=batch,
    )


def _assert_first_decode(sched, seq):
    assert seq.status == SequenceStatus.RUNNING
    assert seq not in sched.waiting
    assert list(sched.running).count(seq) == 1
    assert seq.token_ids.count(T0) == 1
    assert sched._num_parked_remote_kv == 0
    assert sched.finished_recving_kv_req_ids == []


@pytest.mark.parametrize("mixed", [False, True])
def test_receive_reported_on_a_held_tick_runs_in_the_next_decode_batch(mixed):
    """The named result of #4477: red before the fix without mixed
    scheduling, where only Phase 2 (behind the delayer) resolved a receive."""
    delayer = _Delayer(allow=False)  # a peer's prefill holds the group
    sched = _consumer(mixed=mixed, delayer=delayer)
    older = _decoding(sched)
    receive = _parked_receive(sched)

    batch, scheduled = sched.schedule()  # its KV is still in flight
    assert list(scheduled) == [older.id]
    assert receive.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    _step(sched, batch, scheduled)
    _report(sched, receive)

    batch, scheduled = sched.schedule()

    assert len(delayer.calls) == 2  # asked once a tick, still holding
    assert list(scheduled) == [older.id, receive.id]
    assert batch.total_seqs_num_prefill == 0
    assert batch.total_seqs_num_decode == 2
    assert receive.type == SequenceType.DECODE
    assert batch.remote_kv_seq_blocks == {receive.id: list(receive.block_table)}
    _assert_first_decode(sched, receive)
    # The delayer was told what this rank runs: a receive is never prefill
    # work, and once promoted it is decode.
    held, promoted = delayer.calls
    assert not held["prefillable"] and not promoted["prefillable"]
    assert held["running_decode_batch"] == 1
    assert promoted["running_decode_batch"] == 2


def test_prefill_admission_still_waits_for_the_delayer():
    """A rank's own prefill is admitted only on a FIRE; the receive beside it
    decodes on the held tick, and a non-mixed FIRE stays a prefill-only step."""
    delayer = _Delayer(allow=False)
    sched = _consumer(delayer=delayer)
    older = _decoding(sched)
    receive = _parked_receive(sched)
    fresh = Sequence(list(range(100, 120)), block_size=16)
    sched.add(fresh)
    _report(sched, receive)

    batch, scheduled = sched.schedule()

    assert list(scheduled) == [older.id, receive.id]
    assert batch.total_seqs_num_prefill == 0
    assert fresh.status == SequenceStatus.WAITING
    assert list(sched.waiting) == [fresh] and not fresh.block_table
    assert delayer.calls[-1]["prefillable"]  # its prefill is still reported
    _step(sched, batch, scheduled)

    delayer.allow = True
    batch, scheduled = sched.schedule()

    assert list(scheduled) == [fresh.id]
    assert batch.total_seqs_num_prefill == 1
    assert batch.total_seqs_num_decode == 0
    assert list(sched.running)[:2] == [older, receive]


def test_group_prefill_tick_still_keeps_the_peers_company():
    """With token graphs recorded, a rank with no prefill of its own runs a
    dummy on its peers' prefill tick (`_group_prefill_tick`), receive or not.
    The receive is promoted on that tick and decodes on the next."""
    delayer = _Delayer(allow=True, prefillable_ranks=1)
    sched = _consumer(delayer=delayer, token_graphs=True)
    older = _decoding(sched)
    receive = _parked_receive(sched)
    _report(sched, receive)

    assert sched.schedule() is None
    _assert_first_decode(sched, receive)
    assert receive.is_first_decode

    delayer.allow = False
    batch, scheduled = sched.schedule()
    assert list(scheduled) == [older.id, receive.id]
    assert batch.remote_kv_seq_blocks == {receive.id: list(receive.block_table)}


@pytest.mark.parametrize("mixed", [False, True])
def test_a_firing_tick_resolves_the_receive_once(mixed, monkeypatch):
    """Phase 2 runs on a FIRE; the receive was promoted before it and is not
    resolved a second time (one T0, one first decode)."""
    sched = _consumer(mixed=mixed, delayer=_Delayer(allow=True, prefillable_ranks=0))
    older = _decoding(sched)
    receive = _parked_receive(sched)
    _report(sched, receive)
    first_decodes = []
    promote = sched._schedule_first_decode_after_remote_kv

    def spy(seq):
        first_decodes.append(seq)
        promote(seq)

    monkeypatch.setattr(sched, "_schedule_first_decode_after_remote_kv", spy)

    _, scheduled = sched.schedule()

    assert first_decodes == [receive]
    assert list(scheduled) == [older.id, receive.id]
    _assert_first_decode(sched, receive)


def test_a_receive_without_a_running_slot_waits_for_one_not_for_the_delayer():
    delayer = _Delayer(allow=False)
    sched = _consumer(max_num_seqs=1, delayer=delayer)
    older = _decoding(sched, max_tokens=2)
    receive = _parked_receive(sched)
    _report(sched, receive)

    batch, scheduled = sched.schedule()

    assert list(scheduled) == [older.id]
    assert receive.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert list(sched.waiting) == [receive]
    assert sched.finished_recving_kv_req_ids == [str(receive.id)]  # kept
    assert sched._num_parked_remote_kv == 1
    _step(sched, batch, scheduled)  # `older` reaches max_tokens
    assert older.status == SequenceStatus.FINISHED

    batch, scheduled = sched.schedule()

    assert list(scheduled) == [receive.id]
    _assert_first_decode(sched, receive)


def _peer(slots):
    """all_reduce that adds one more DP rank's contribution."""

    def all_reduce(tensor, op=None, group=None):
        for index, value in slots.items():
            tensor[index] += value
        return tensor

    return all_reduce


class _Recorder:
    """A delayer that records the decisions of the one it wraps."""

    def __init__(self, delayer):
        self._delayer = delayer
        self.decisions = []

    def __getattr__(self, name):
        return getattr(self._delayer, name)

    def should_allow_prefill(self, **kwargs):
        decision = self._delayer.should_allow_prefill(**kwargs)
        self.decisions.append(decision.allow)
        return decision


def test_real_delayer_holding_for_a_peer_does_not_hold_the_receive(monkeypatch):
    """Two DP ranks: the peer has a short prefill and decodes, this rank only
    decodes. The group holds until the stall bound, as in the measured cell
    (`ATOM_PREFILL_DELAYER_STALL_TICKS` 10); the receive reported meanwhile
    decodes on the next tick, and the FIRE comes on the tick it did before."""
    stall_ticks = 10
    delayer = PrefillDelayer(
        dp_size=2,
        cpu_group=SimpleNamespace(),
        max_num_batched_tokens=64,
        target_fill=0.9,
        ttft_max_ticks=200,
        stall_ticks=stall_ticks,
    )
    # prefillable, pending tokens, running decodes, prefill budget
    peer = {0: 1, 1: 8, 2: 4, 12: 64}
    assert max(peer) < _FIXED_SLOTS
    monkeypatch.setattr(torch.distributed, "all_reduce", _peer(peer))
    recorder = _Recorder(delayer)
    decisions = recorder.decisions
    sched = _consumer(delayer=recorder)
    older = _decoding(sched)
    receive = _parked_receive(sched)

    reported_at = 3
    decoded_at = None
    for tick in range(4 * stall_ticks):
        if tick == reported_at:
            _report(sched, receive)
        batch, scheduled = sched.schedule()
        if receive.id in scheduled and decoded_at is None:
            decoded_at = tick
        _step(sched, batch, scheduled)
        if tick > 0 and decisions[-1]:
            break
    else:
        pytest.fail("the delayer never fired")

    assert older.id in scheduled
    assert decoded_at == reported_at
    assert not any(decisions[1:-1])  # held between the warmup and stall FIREs
    fired_at = len(decisions) - 1
    # The first decision after the warmup FIRE sees the peer's prefill appear
    # and restarts the stall count; the group fires `stall_ticks` ticks later,
    # as it does with the receive still parked (blocked) on this rank.
    assert fired_at == stall_ticks + 1
    assert decoded_at < fired_at
