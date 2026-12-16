# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Pytest discovers the imported fixtures by their original names.
# ruff: noqa: F811
"""ATOM_PD_RECV_BYPASS_DELAYER: while the prefill delayer holds prefill, a P/D
decode instance still admits remote KV receives and moves a landed receive to
its first decode; a local prefill still waits for the delayer."""

import pytest
from test_pd_admission import build, mooncake_module, receive_success  # noqa: F401

from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.sequence import SequenceStatus


class HoldingDelayer:
    """A delayer that vetoes (or allows) prefill every tick."""

    is_local = False
    max_queue_ms = None
    ttft_max_ticks = 8
    rank_prefill_costs = ()

    def __init__(self, allow=False):
        self.allow = allow
        self.calls = 0

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, **_):
        self.calls += 1
        return PrefillDecision(allow=self.allow, prefillable_ranks=0)


def scheduler(build, monkeypatch, *, bypass=True, allow=False):
    monkeypatch.setenv("ATOM_PD_RECV_BYPASS_DELAYER", "1" if bypass else "0")
    sched, request = build(options={"enabled": False})
    delayer = HoldingDelayer(allow=allow)
    sched.set_prefill_delayer(delayer)
    return sched, request, delayer


def test_held_delayer_still_admits_a_receive_and_its_first_decode(build, monkeypatch):
    sched, request, delayer = scheduler(build, monkeypatch)
    seq = request()
    sched.add(seq)
    batch, _ = sched.schedule()
    assert delayer.calls == 1
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert set(batch.connector_meta_output.reqs_to_recv) == {seq.id}

    sched._update_from_kv_xfer_finished(receive_success(seq))
    batch, _ = sched.schedule()
    assert seq.status == SequenceStatus.RUNNING
    assert seq.id in batch.req_ids
    assert batch.total_seqs_num_prefill == 0  # a decode, not a prefill


def test_flag_off_keeps_the_receive_behind_the_delayer(build, monkeypatch):
    sched, request, _ = scheduler(build, monkeypatch, bypass=False)
    seq = request()
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING
    assert not seq.block_table


def test_landed_receive_waits_for_the_delayer_with_the_flag_off(build, monkeypatch):
    sched, request, delayer = scheduler(build, monkeypatch, bypass=False, allow=True)
    seq = request()
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    delayer.allow = False
    sched._update_from_kv_xfer_finished(receive_success(seq))
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_local_prefill_still_waits_for_the_delayer(build, monkeypatch, seq_factory):
    sched, request, delayer = scheduler(build, monkeypatch)
    local = seq_factory(list(range(8)))  # no remote prefill: prefills here
    remote = request()
    sched.extend([local, remote])
    batch, _ = sched.schedule()
    assert local.status == SequenceStatus.WAITING and not local.block_table
    assert remote.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert batch.total_seqs_num_prefill == 0
    assert sched.waiting[0] is local  # it kept its place in line

    delayer.allow = True
    batch, _ = sched.schedule()
    assert local.id in batch.req_ids
    assert batch.total_seqs_num_prefill == 1


@pytest.mark.parametrize("bypass", [True, False])
def test_producer_is_unaffected(monkeypatch, bypass):
    from atom.model_engine.scheduler import Scheduler

    class Conn:
        is_producer = True
        is_offload = False

    monkeypatch.setenv("ATOM_PD_RECV_BYPASS_DELAYER", "1" if bypass else "0")
    sched = Scheduler.__new__(Scheduler)
    sched.kv_connector = Conn()
    assert sched._receive_bypasses_delayer() is False
