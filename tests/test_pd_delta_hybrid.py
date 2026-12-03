# SPDX-License-Identifier: MIT
# Copyright (C) 2026-2027, Advanced Micro Devices, Inc. All rights reserved.

"""A P/D receive of a hybrid model keeps the prefix the consumer already holds.

The producer pushes the per-request state whole, so the consumer's prefix needs
no state checkpoint behind it and must not restore one. The BlockManager asks
the connector (`supplies_state`, through `receives_state_whole`) on every
`can_allocate`; which blocks the receive then moves is the connector's.
"""

import os
import types
from collections import deque
from unittest import mock

import test_moriio_connector as moriio_tests
from test_state_checkpoint import (
    BLOCK,
    PAGED_COPY_RUNTIME,
    ckpt_config,
    make_block_manager,
)

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi import multi_connector
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence

PROMPT = list(range(100, 100 + 6 * BLOCK))
LONGER = PROMPT + list(range(900, 900 + 2 * BLOCK))


def receive(token_ids, **params):
    seq = Sequence(list(token_ids), BLOCK, has_per_req_cache=True)
    seq.kv_transfer_params = {"do_remote_prefill": True, **params}
    return seq


def consumer(**checkpointing):
    """A decode consumer that received PROMPT once; no checkpoint unless asked."""
    bm = make_block_manager(
        ckpt_config(**({"state_checkpoint_interval_tokens": 0} | checkpointing)),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    first = receive(PROMPT)
    bm.allocate(first, bm.can_allocate(first))
    bm.register_received_prefix(first)
    bm.deallocate(first)
    return bm


class Leg:
    """A connector leg: its lookup answer and whether it brings the state."""

    def __init__(self, matched=True, whole=True, is_offload=False):
        self.matched, self.whole, self.is_offload = matched, whole, is_offload
        self.cancels_undispatched_loads = False

    def get_num_new_matched_tokens(self, seq):
        return (len(seq.prompt_token_ids), True) if self.matched else (0, False)

    def supplies_state(self, seq):
        return (
            self.matched
            and self.whole
            and bool((seq.kv_transfer_params or {}).get("do_remote_prefill"))
        )

    def cancel_pending_load(self, seq):
        pass


def admit(bm, connector, seq):
    """Hand `bm` the connector its `can_allocate` asks; its answer for `seq`."""
    bm._kv_connector = connector
    return bm.receives_state_whole(seq)


def composite(*legs):
    """The real multi scheduler over `legs`."""
    with mock.patch.object(
        multi_connector, "_build_subconnectors", return_value=list(legs)
    ):
        return multi_connector.MultiConnectorScheduler(types.SimpleNamespace())


def test_a_receive_keeps_the_prefix_without_a_checkpoint():
    bm = consumer()
    seq = receive(LONGER)
    assert admit(bm, Leg(), seq)
    hit = bm.can_allocate(seq)
    # Every full prompt block of the earlier receive.
    assert hit == len(PROMPT) // BLOCK
    bm.allocate(seq, hit)
    assert seq.num_cached_tokens == len(PROMPT)
    # A fresh state slot that nothing restores: the producer fills it.
    assert seq.state_slot >= 0
    assert not bm.paged_state_checkpoints.restore_queued_for(seq.state_slot)
    assert not seq.replays_hit


def test_a_kept_prefix_demands_no_checkpoint():
    """With checkpointing on, the hit the gate lifts is not a hit the ladder
    lost, so a receive files no checkpoint demand."""
    bm = consumer(state_checkpoint_interval_tokens=BLOCK)
    seq = receive(LONGER)
    assert admit(bm, Leg(), seq)
    assert bm.can_allocate(seq) == len(PROMPT) // BLOCK
    assert seq.checkpoint_demand_pos == 0
    assert bm.demands_recorded == 0


def test_a_receive_that_brings_no_state_keeps_the_gate():
    bm = consumer()
    seq = receive(LONGER)
    assert not admit(bm, Leg(whole=False), seq)
    assert bm.can_allocate(seq) == 0


def test_a_local_prefill_still_needs_a_checkpoint():
    bm = consumer()
    seq = receive(LONGER)
    assert not admit(bm, Leg(matched=False), seq)
    assert bm.can_allocate(seq) == 0


def test_a_held_back_receive_that_prefills_locally_keeps_the_gate():
    """Asked again after a hold-back, a connector may answer "no remote load"
    while the params still say remote prefill; that pass prefills here."""
    bm = consumer()
    seq = receive(LONGER)
    leg = Leg()
    admit(bm, leg, seq)
    assert bm.can_allocate(seq) == len(PROMPT) // BLOCK
    leg.matched = False
    assert bm.can_allocate(seq) == 0


def test_an_offload_leg_in_a_composite_brings_no_state():
    """An offload tier never brings the state; the P/D leg beside it does,
    for its own receives only."""
    bm = consumer()
    seq = receive(LONGER)
    offload = Leg(whole=False, is_offload=True)
    assert not admit(bm, composite(Leg(matched=False), offload), seq)
    assert bm.can_allocate(seq) == 0
    assert admit(bm, composite(Leg(), offload), seq)
    assert bm.can_allocate(seq) == len(PROMPT) // BLOCK
    assert not composite(offload).supplies_state(seq)
    # A connector that says nothing brings none.
    assert not KVConnectorSchedulerBase.supplies_state(None, seq)


def moriio_consumer():
    """The real MoRIIO scheduler, as a write-mode decode of BLOCK-token pages."""
    return moriio_tests.SchedulerSlotTest.built(dcp=1, mode="write")


def test_a_push_from_a_producer_paging_alike_skips_the_held_prefix():
    bm = consumer()
    seq = receive(LONGER, block_size=BLOCK, dcp_size=1, transfer_id=7)
    pusher = moriio_consumer()
    assert admit(bm, pusher, seq)
    hit = bm.can_allocate(seq)
    assert hit == len(PROMPT) // BLOCK
    bm.allocate(seq, hit)
    pusher.update_state_after_alloc(seq)
    assert seq.kv_transfer_params["num_computed_blocks"] == hit


def test_a_producer_without_page_geometry_moves_every_block():
    """The hit is KV-only (the producer writes the state whole), but with no
    paging to number a kept prefix by, the receive moves every block."""
    bm = consumer()
    seq = receive(LONGER, transfer_id=7)
    pusher = moriio_consumer()
    assert admit(bm, pusher, seq)
    hit = bm.can_allocate(seq)
    assert hit == len(PROMPT) // BLOCK
    bm.allocate(seq, hit)
    pusher.update_state_after_alloc(seq)
    assert seq.kv_transfer_params["num_computed_blocks"] == 0
    assert not bm.paged_state_checkpoints.restore_queued_for(seq.state_slot)


def test_an_rdma_read_moves_every_block_and_restores_nothing():
    """A read outside the V4.1 FABRIC delta moves every block; its state still
    comes whole from the producer, so nothing local is restored."""
    bm = consumer()
    seq = receive(LONGER, block_size=BLOCK, dcp_size=1, transfer_id=7)
    reader = moriio_tests.SchedulerSlotTest.built(dcp=1, mode="read")
    assert admit(bm, reader, seq)
    hit = bm.can_allocate(seq)
    bm.allocate(seq, hit)
    reader.update_state_after_alloc(seq)
    assert "num_computed_blocks" not in seq.kv_transfer_params
    assert not bm.paged_state_checkpoints.restore_queued_for(seq.state_slot)


def v41_fabric_reader(flag="1"):
    """The real MoRIIO scheduler as a DeepSeek-V4.1 FABRIC read decode of
    BLOCK-token pages, with ATOM_PD_DELTA_STATEFUL_RECEIVE set to `flag`."""
    with mock.patch.dict(os.environ, {"ATOM_PD_DELTA_STATEFUL_RECEIVE": flag}):
        return moriio_tests.SchedulerSlotTest.built(
            dcp=1,
            mode="read",
            backend="fabric",
            arch="DeepseekV41ForCausalLM",
            model_type="deepseek_v41_text",
        )


def test_a_v41_fabric_read_keeps_the_claimed_prefix_and_restores_nothing():
    """The pages the read skips are exactly the prefix `allocate` claimed, and
    no checkpoint restore is queued into the slot the producer's state fills."""
    bm = consumer(state_checkpoint_interval_tokens=BLOCK)
    seq = receive(LONGER, block_size=BLOCK, dcp_size=1, transfer_id=7)
    reader = v41_fabric_reader()
    assert admit(bm, reader, seq)
    hit = bm.can_allocate(seq)
    assert hit == len(PROMPT) // BLOCK
    bm.allocate(seq, hit)
    assert seq.num_cached_tokens == len(PROMPT)
    assert not bm.paged_state_checkpoints.restore_queued_for(seq.state_slot)
    claimed = list(seq.block_table[:hit])
    reader.update_state_after_alloc(seq)
    assert seq.kv_transfer_params["num_computed_blocks"] == hit
    # The worker reads only past them; the slot rides the metadata.
    meta = reader.build_connector_meta()
    (recv,) = meta.reqs_to_recv.values()
    assert list(recv.local_block_ids[: recv.num_computed_blocks]) == claimed
    assert recv.local_slot_index == seq.state_slot
    # A failed receive aborts the request (`_abort_failed_remote_receive`),
    # which frees its blocks: the shared prefix stays indexed for the next
    # turn, and nothing was ever queued to resume.
    bm.deallocate(seq)
    again = receive(LONGER, block_size=BLOCK, dcp_size=1)
    assert admit(bm, reader, again)
    assert bm.can_allocate(again) == hit


def test_without_the_flag_a_v41_fabric_read_moves_every_page():
    bm = consumer()
    seq = receive(LONGER, block_size=BLOCK, dcp_size=1, transfer_id=7)
    reader = v41_fabric_reader("0")
    assert admit(bm, reader, seq)
    bm.allocate(seq, bm.can_allocate(seq))
    reader.update_state_after_alloc(seq)
    assert "num_computed_blocks" not in seq.kv_transfer_params


def test_a_preempted_receive_recomputes_behind_the_gate():
    """Preemption is the only way a received request reaches `can_allocate`
    again; the receive was queued (`do_remote_prefill` cleared), so its
    recompute resumes nothing a peer pushed."""
    bm = consumer()
    seq = receive(LONGER)
    assert admit(bm, Leg(), seq)
    bm.allocate(seq, bm.can_allocate(seq))
    # What every connector's `update_state_after_alloc` does on queueing it.
    seq.kv_transfer_params["do_remote_prefill"] = False
    sched = types.SimpleNamespace(
        _is_preemptable=lambda s: True,
        total_preemptions=0,
        _partial_prefill_count=0,
        _connector_release_stalled_save=lambda s: None,
        block_manager=bm,
        _behind_settled_resumes=lambda: 0,
        waiting=deque(),
        pd_admission=None,
    )
    assert Scheduler.preempt(sched, seq)
    assert not bm.receives_state_whole(seq)
    assert bm.can_allocate(seq) == 0


def test_the_producers_hit_is_reported_even_when_it_is_zero():
    """`cached_tokens` is the producer's hit: the decode's local prefix only
    saved a transfer. A reported 0 is an answer, not a missing one."""
    sched = types.SimpleNamespace(
        _lookup_detach_declined=set(),
        _notify_connector_after_prefill_alloc=lambda seq: None,
    )
    for params, reported in (
        ({"prefix_cache_hit_tokens": 0}, 0),
        # A request no producer answered for records the local hit.
        ({}, len(PROMPT)),
    ):
        bm = consumer()
        seq = receive(LONGER, **params)
        admit(bm, Leg(), seq)
        bm.allocate(seq, bm.can_allocate(seq))
        assert seq.num_cached_tokens == len(PROMPT)
        Scheduler._finish_prefill_admission(sched, seq)
        assert seq.prefix_cache_hit_tokens == reported
