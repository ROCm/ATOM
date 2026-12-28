# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_DP_ROBUST on a DEP decode: while the cross-DP delayer holds, a P/D receive
is admitted (it runs no prefill forward) and a local prefill waits."""

from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus


class MooncakeLike(KVConnectorSchedulerBase):
    """Mooncake's consumer lookup and allocation hook; the base's default answer."""

    is_producer = False

    def __init__(self):
        self.receives = []

    def get_num_new_matched_tokens(self, seq):
        if (seq.kv_transfer_params or {}).get("do_remote_prefill"):
            return len(seq.prompt_token_ids), True
        return 0, False

    def update_state_after_alloc(self, seq):
        params = seq.kv_transfer_params or {}
        if params.get("do_remote_prefill"):
            self.receives.append(seq.id)
            params["do_remote_prefill"] = False

    def build_connector_meta(self):
        return None

    def request_finished(self, seq): ...

    def should_defer_free(self, seq):
        return False

    def send_finished(self, req_id): ...

    def source_blocks_released(self, seq): ...


class Peers:
    """The other ranks of the delayer's all_reduce, all decoding; `prefillable` of
    them have a local prefill (1: the group holds). Records this rank's vote."""

    def __init__(self, dp):
        self.dp, self.prefillable, self.votes = dp, 1, []

    def align(self, aligned):
        self.prefillable = self.dp - 1 if aligned else 1

    def __call__(self, tensor, op=None, group=None):
        self.votes.append((int(tensor[0]), int(tensor[1]), int(tensor[9])))
        n = self.prefillable
        tensor[0] += n  # prefillable ranks
        tensor[1] += 8 * n  # their pending prefill tokens
        tensor[2] += 16 * (self.dp - 1)  # decode rows
        tensor[12] += 64 * n  # their prefill budget
        return tensor


def make_rank(monkeypatch, dp, config, connector=None):
    """Rank 0 of a DEP decode under ATOM_DP_ROBUST, delayer set as on an EP16 decode
    (fill, TTFT bound, stall, KV watermark, decode interval; no cost exchange)."""
    monkeypatch.setenv("ATOM_DP_ROBUST", "1")
    peers = Peers(dp)
    monkeypatch.setattr("torch.distributed.all_reduce", peers)
    sched = Scheduler(config)
    if connector is not None:
        sched.kv_connector = connector
    sched.set_prefill_delayer(
        PrefillDelayer(
            dp_size=dp,
            cpu_group=object(),
            max_num_batched_tokens=sched.max_num_batched_tokens,
            target_fill=0.01,
            ttft_max_ticks=200,
            stall_ticks=1,
            kv_high_watermark=0.9,
            prefill_decode_interval=4,
        )
    )
    assert sched.schedule() is None  # the delayer's first decision always fires
    peers.votes.clear()
    return SimpleNamespace(sched=sched, peers=peers)


@pytest.fixture(params=[8, 16], ids=["dep8", "dep16"])
def dp(request):
    return request.param


@pytest.fixture
def rank(monkeypatch, dp):
    config = MockConfig(num_kvcache_blocks=40, max_num_seqs=4)
    return make_rank(monkeypatch, dp, config, MooncakeLike())


def new_request(first, *, remote, **params):
    """An 8-token request; `remote`: a P/D receive (`do_remote_prefill`)."""
    if remote:
        params = {"do_remote_prefill": True, "first_token_id": 42, **params}
    return Sequence(list(range(first, first + 8)), 4, kv_transfer_params=params or None)


def tick(rank):
    """One pass: the batch, the ids it scheduled, and whether the delayer held."""
    holds = rank.sched.prefill_delayer._stat_hold
    out = rank.sched.schedule()
    held = rank.sched.prefill_delayer._stat_hold > holds
    return (None, [], held) if out is None else (out[0], list(out[1]), held)


def test_held_tick_admits_a_receive_and_holds_a_local_prefill(rank):
    receive, local = new_request(10, remote=True), new_request(100, remote=False)
    rank.sched.add(receive)
    rank.sched.add(local)
    _, scheduled, held = tick(rank)
    assert held
    # (a) allocated, its receive queued and parked: no prefill forward
    assert receive.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert rank.sched.kv_connector.receives == [receive.id]
    assert receive.block_table and rank.sched._num_parked_remote_kv == 1
    # (b) the local prefill waits for the group
    assert local.id not in scheduled and not local.block_table
    assert local.status == SequenceStatus.WAITING and scheduled == []


@pytest.mark.parametrize("remote, vote", [(True, (0, 0, 1)), (False, (1, 8, 0))])
def test_the_vote_counts_a_local_prefill_and_not_a_receive(rank, remote, vote):
    # the vote: (prefillable, pending prefill tokens, blocked)
    rank.sched.add(new_request(10, remote=remote))
    tick(rank)
    assert rank.peers.votes == [vote]


def test_a_group_with_only_receives_fires_vacuously(rank):
    rank.peers.prefillable = 0
    receive = new_request(10, remote=True)
    rank.sched.add(receive)
    vacuous = rank.sched.prefill_delayer._stat_fire_vacuous
    _, scheduled, held = tick(rank)
    assert not held and scheduled == []
    assert rank.sched.prefill_delayer._stat_fire_vacuous == vacuous + 1
    assert receive.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_a_receive_refused_for_capacity_is_admitted_on_a_later_held_tick(rank):
    receives = [new_request(10 * (i + 1), remote=True) for i in range(5)]
    for seq in receives:
        rank.sched.add(seq)
    _, scheduled, held = tick(rank)
    parked, last = receives[:4], receives[4]
    assert held and scheduled == []
    assert all(seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS for seq in parked)
    # refused before its allocation: still flagged, no receive queued
    assert last.status == SequenceStatus.WAITING and not last.block_table
    assert last.kv_transfer_params["do_remote_prefill"] is True
    rank.sched._update_from_kv_xfer_finished(
        KVConnectorOutput(failed_recving={parked[0].id})
    )
    assert rank.sched.take_rejected() == [parked[0]]  # aborted, its seat freed
    _, scheduled, held = tick(rank)
    assert held and scheduled == []
    assert last.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert rank.sched.kv_connector.receives == [seq.id for seq in receives]


def test_a_receive_behind_a_held_local_prefill_waits_with_it(rank):
    # Phase 2 stops at the first request the delayer holds
    local, receive = new_request(100, remote=False), new_request(10, remote=True)
    rank.sched.add(local)
    rank.sched.add(receive)
    _, scheduled, held = tick(rank)
    assert held and scheduled == []
    assert receive.status == SequenceStatus.WAITING and not receive.block_table
    assert rank.sched.kv_connector.receives == []


def test_a_receive_back_in_waiting_is_held_again(rank):
    receive = new_request(10, remote=True)
    rank.sched.add(receive)
    rank.peers.align(True)  # admitted on a fired tick, with or without the default
    assert not tick(rank)[2]
    assert receive.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    rank.peers.align(False)
    rank.sched._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_recving={receive.id})
    )
    batch, scheduled, _ = tick(rank)
    assert scheduled == [receive.id] and receive.status == SequenceStatus.RUNNING
    out = ScheduledBatchOutput(
        req_ids=[receive.id],
        token_ids=[(7,)],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    rank.sched.postprocess([receive], out, batch=batch)
    assert rank.sched.preempt_running() == 1
    # (c) back in WAITING with its flag cleared: a local recompute, held
    assert not receive.kv_transfer_params["do_remote_prefill"]
    _, scheduled, held = tick(rank)
    assert held and scheduled == []
    assert receive.status == SequenceStatus.WAITING and not receive.block_table
    assert rank.sched.kv_connector.receives == [receive.id]


def consumer_config(backend, dp):
    return MockConfig(
        num_kvcache_blocks=40,
        max_num_seqs=4,
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=dp, data_parallel_rank=0),
        kv_transfer_config={"kv_connector": backend, "kv_role": "kv_consumer"},
    )


@pytest.fixture
def consumer(monkeypatch):
    def make(backend, config):
        with stubbed_aiter():
            if backend == "mooncake":
                from atom.kv_transfer.disaggregation.mooncake import (
                    mooncake_connector as module,
                )

                cls = module.MooncakeConnectorScheduler
            else:
                module = pytest.importorskip(
                    "atom.kv_transfer.disaggregation.moriio.moriio_connector"
                )
                cls = module.MoRIIOConnectorScheduler
        monkeypatch.setattr(module, "get_open_port", lambda: 30000)
        monkeypatch.setattr(module, "get_ip", lambda: "127.0.0.1")
        return cls(config)

    return make


@pytest.mark.parametrize("backend", ["mooncake", "moriio"])
def test_pd_consumers_answer_as_their_lookup(consumer, backend):
    conn = consumer(backend, consumer_config(backend, 16))
    default = KVConnectorSchedulerBase.remote_prefill_pending
    assert type(conn).remote_prefill_pending is default
    receive, local = new_request(10, remote=True), new_request(100, remote=False)
    assert conn.remote_prefill_pending(receive) is True
    assert conn.get_num_new_matched_tokens(receive) == (8, True)
    conn.update_state_after_alloc(receive)  # queues the receive, clears the flag
    for seq in (receive, local):
        assert conn.remote_prefill_pending(seq) is False
        assert conn.get_num_new_matched_tokens(seq) == (0, False)


# What the router relays to the decode besides the flag (P's pages and address)
WIRE = {
    "transfer_id": "p-1",
    "remote_block_ids": [0, 1],
    "block_size": 4,
    "dcp_size": 1,
    "remote_host": "127.0.0.1",
    "remote_port": 30000,
    "remote_handshake_port": 30000,
    "tp_size": 1,
    "remote_pp_size": 1,
}


@pytest.mark.parametrize("backend", ["mooncake", "moriio"])
def test_a_real_consumer_starts_the_receive_on_a_held_tick(
    monkeypatch, consumer, dp, backend
):
    config = consumer_config(backend, dp)
    conn = consumer(backend, config)
    monkeypatch.setattr("atom.utils.forward_context.get_kvconnector", lambda *a: conn)
    rank = make_rank(monkeypatch, dp, config)
    receive = new_request(10, remote=True, **WIRE)
    local = new_request(100, remote=False)
    rank.sched.add(receive)
    rank.sched.add(local)
    batch, scheduled, held = tick(rank)
    assert held and scheduled == []
    assert receive.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    # the held tick's batch hands the receive to the worker
    assert receive.id in batch.connector_meta_output.reqs_to_recv
    assert local.status == SequenceStatus.WAITING and not local.block_table
