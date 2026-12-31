# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_SCHED_DROP_SUPERSEDED_CKPT`: a PAGE state checkpoint at an interior
boundary of a prompt whose deeper checkpoint has landed is released."""

import pytest
from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config, stateful_seq

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    PagedStateCheckpointSpec,
)
from atom.model_engine.supersede import SupersedePolicy

BS = 4  # tokens per prompt-chain block
CHAIN = [10, 11, 12, 13, 14, 15]


def coordinator(chain_of=lambda s: CHAIN, restored_are_anchors=False, on=True):
    spec = PagedStateCheckpointSpec(10, 25, "layout-v1", image_bytes=25)
    c = PagedStateCheckpointCoordinator(BlockPool(40), spec, True, hash_block_size=BS)
    if on:  # as `BlockManager` does under the switch
        c.store.policy = SupersedePolicy(c.store, chain_of, restored_are_anchors)
    c._scratch = type("Scratch", (), {"release": lambda self, slot: None})()
    return c


def manager(monkeypatch, switch="1", **config):
    monkeypatch.setenv("ATOM_SCHED_DROP_SUPERSEDED_CKPT", switch)
    return BlockManager(ckpt_config(**config), state_runtime=PAGED_COPY_RUNTIME)


def blocks(h):
    return h % 10 + 1  # the test chains name block n `x(n - 1)`


class Seq:

    has_per_req_cache, num_forwards, midstep_anchor_pos, checkpoint_end_pos = 1, 0, 0, 0

    def __init__(self, slot=5):
        self.state_slot, self.state_slots = slot, [slot]


def queue(c, s, h):
    s.checkpoint_end_pos = s.checkpoint_end_pos or blocks(h) * BS
    c.checkpoint(s, blocks(h), h)


def land(c, s, h):
    queue(c, s, h)
    (_op,), _ = c.take_checkpoint_ops()
    c.complete_previous_batch()
    assert c.store.contains(h)


def publish(c, s, *hashes):  # through the midstep scratch path
    c.publish_midstep([(3, blocks(h) * BS, h) for h in hashes], s)
    s.midstep_anchor_pos = 0  # `commit_midstep` clears it before the stores begin
    c._take_scratch_stores(4)
    c.take_checkpoint_ops()
    c.complete_previous_batch()


@pytest.mark.parametrize("restored_are_anchors", [True, False])
def test_an_image_restored_from_the_tier(restored_are_anchors):
    c = coordinator(restored_are_anchors=restored_are_anchors)
    assert c.reserve_transfer_units("load-1") is not None
    assert c.adopt_transfer_units("load-1", 11)
    land(c, Seq(), 13)
    assert c.store.contains(11) is not restored_are_anchors


def test_the_block_manager_attaches_the_policy(monkeypatch, seq_factory):
    for demand in (True, False):
        monkeypatch.setenv("ATOM_STATE_CHECKPOINT_DEMAND", str(int(demand)))
        bm = manager(monkeypatch, state_checkpoint_interval_tokens=-1)
        policy = bm.paged_state_checkpoints.store.policy
        assert policy.restored_are_anchors is not demand
    s = seq_factory(list(range(1, 22)))
    assert policy.chain_of(s) == bm.full_prompt_chain(s)
    assert bm.paged_state_checkpoints.hash_block_size == bm.hash_block_size


def test_off_runs_mains_path(monkeypatch):
    assert manager(monkeypatch, "0").paged_state_checkpoints.store.policy is None
    c = coordinator(on=False)
    assert "checkpoints_superseded" not in c.checkpoint_fates()
    s = Seq()
    s.midstep_anchor_pos = blocks(11) * BS
    c.publish_midstep([(3, s.midstep_anchor_pos, 11)], s)
    assert c._scratch_queued == [(11, 3, None)]  # a scratch store carries no seq


def test_a_deeper_image_on_the_same_chain_releases_the_interior_one():
    c = coordinator()
    first = Seq()  # turn 1's anchor, stored mid-forward: filed as one when queued
    first.midstep_anchor_pos = blocks(11) * BS
    publish(c, first, 11)
    late = Seq(slot=6)  # turn 2's, copied right after its forward (P/D producer)
    late.checkpoint_end_pos = blocks(13) * BS
    c.checkpoint_after_forward(late, 13, late.checkpoint_end_pos)
    (_op,) = c.take_post_forward_ops()
    c.complete_previous_batch()
    assert not c.store.contains(11) and c.store.contains(13)
    land(c, Seq(), 15)
    assert not c.store.contains(13)
    assert c.checkpoint_fates()["checkpoints_superseded"] == 2


def test_rungs_decode_images_and_other_branches_are_kept():
    branch = Seq()
    c = coordinator(lambda s: [10, 21, 22, 23] if s is branch else CHAIN)
    rung = Seq()
    rung.checkpoint_end_pos = blocks(13) * BS  # this request's anchor is elsewhere
    land(c, rung, 11)
    land(c, Seq(), 12)
    land(c, branch, 23)
    land(c, rung, 99)  # a decode image past its prompt
    assert all(c.store.contains(h) for h in (11, 12, 23, 99))
    assert c.checkpoint_fates()["checkpoints_superseded"] == 0


@pytest.mark.parametrize("anchor", ["own", "refused", "snapped midstep"])
def test_a_rung_past_the_requests_anchor_keeps_that_anchor(anchor):
    c = coordinator()
    s = Seq()
    if anchor == "own":
        land(c, s, 11)
    elif anchor == "refused":  # 11 is another request's image: s resumes from it
        land(c, Seq(6), 11)
        queue(c, s, 11)
        assert c.take_checkpoint_ops()[0] == ()
        c.complete_previous_batch()
    else:  # filed where the grid snapped it, not at `checkpoint_end_pos`
        s.checkpoint_end_pos = blocks(12) * BS
        s.midstep_anchor_pos = blocks(11) * BS
        publish(c, s, 11)
    land(c, s, 13)
    assert c.store.contains(11) and c.store.contains(13)


def test_the_filed_anchor_hash_outlives_the_free(monkeypatch, seq_factory):
    bm = manager(monkeypatch)
    s = seq_factory(list(range(1, 22)))
    s.midstep_anchor_pos = 3 * bm.hash_block_size
    anchor = bm.full_prompt_chain(s)[2]
    bm.paged_state_checkpoints.publish_midstep([(3, s.midstep_anchor_pos, anchor)], s)
    bm.deallocate(s)
    assert bm.paged_state_checkpoints.store.policy._anchor_hash[s] == anchor


def test_a_chunk_scheduled_to_the_prompt_end_files_the_anchor(monkeypatch):
    bm = manager(monkeypatch)
    paged = bm.paged_state_checkpoints
    monkeypatch.setattr(bm, "checkpointers_at", lambda seq, pos: [paged])
    s = stateful_seq(list(range(1, 22)))
    s.state_slot = 0
    s.checkpoint_end_pos = 3 * bm.hash_block_size
    assert bm.checkpoint_when_scheduled(s, s.checkpoint_end_pos)
    assert paged.store.policy._anchor_hash[s] == bm.full_prompt_chain(s)[2]


def test_a_pinned_image_goes_when_its_pin_drops_an_unlanded_one_supersedes_nothing():
    c = coordinator()
    land(c, Seq(), 11)
    free_one = c.store.pool.num_free
    queue(c, Seq(), 13)
    c.take_checkpoint_ops()
    c.store.unindex(13)  # its boundary evicted while still COPYING
    c.complete_previous_batch()
    assert c.store.contains(11) and c.store.policy._supersedes == {}
    assert c.begin_restore(11, Seq(7))
    queue(c, Seq(), 13)
    c.take_checkpoint_ops()
    c.complete_previous_batch()  # 13 READY (11 still pinned), then the pin drops
    assert c.store.contains(13) and not c.store.contains(11)
    fates = c.checkpoint_fates()
    assert fates["checkpoints_superseded_deferred"] == fates["supersede_landings"] == 1
    assert c.store.pool.num_free == free_one


def test_an_image_with_offload_stores_in_flight_waits_for_their_reports():
    c = coordinator()
    land(c, Seq(), 11)
    leased, _ = c.store.acquire_checkpoint_source(11)  # a native save leases it
    pin = c.store._pin_offload_source
    pinned, _ = pin(c.store.lookup(11), timeout_reclaimable=False)
    land(c, Seq(), 13)
    for op, kept in ((leased, True), (pinned, False)):
        c.store.release_offload_store_source(op)  # the gather drained
        assert c.store.contains(11)
        c.store.settle_offload_store(op)  # the report
        assert c.store.contains(11) is kept  # until the last store's report
    assert c.checkpoint_fates()["checkpoints_superseded_after_offload"] == 1


def test_a_reclaimed_offload_pin_drops_the_pending_supersede():
    c = coordinator()
    land(c, Seq(), 11)
    cid = c.store.lookup(11)
    op, _ = c.store._pin_offload_source(cid, timeout_reclaimable=True)
    land(c, Seq(), 13)
    c.store._offload_pins[op].pinned_at -= 10_000
    c.store.reclaim_stale_offload_pins(1.0)
    assert cid not in c.store.policy._supersede_after_offload
    land(c, Seq(), 12)  # the next landing on the chain supersedes it normally
    assert not c.store.contains(11)
