# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_SCHED_DROP_SUPERSEDED_CKPT`: a PAGE state checkpoint at an interior
boundary of a prompt whose deeper checkpoint has landed is released.

On a Kimi-K3.1 C48 agentic run one prompt-end image per past turn stayed
resident until its boundary KV block was evicted: about 7.5K of 21.4K pool
blocks were held by stale images."""

from types import SimpleNamespace

import pytest

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    PagedStateCheckpointSpec,
)
from atom.model_engine.supersede import SupersedePolicy

BS = 4  # tokens per prompt-chain block


def coordinator(units=40):
    c = PagedStateCheckpointCoordinator(
        BlockPool(units),
        PagedStateCheckpointSpec(10, 25, "layout-v1", image_bytes=25),
        enabled=True,
        hash_block_size=BS,
    )
    return c


def drop_superseded(c, chain_of, restored_are_anchors=False):
    """Switch `ATOM_SCHED_DROP_SUPERSEDED_CKPT` on, as `BlockManager` does."""
    c.store.policy = SupersedePolicy(
        c.store, chain_of, restored_are_anchors=restored_are_anchors
    )


def blocks(h):
    """The block a hash ends: the test chains name block n `x(n - 1)`."""
    return h % 10 + 1


class _Seq(SimpleNamespace):
    """A request stand-in the policy can key weakly, as it keys `Sequence`."""

    __eq__ = object.__eq__
    __hash__ = object.__hash__


def seq(slot=5):
    return _Seq(
        has_per_req_cache=True,
        state_slot=slot,
        state_slots=[slot],
        num_forwards=0,
        # the `Sequence` fields the policy reads when a store is queued
        midstep_anchor_pos=0,
        checkpoint_end_pos=0,
    )


def queue(c, s, h):
    """Queue a boundary store of `h` for `s`, its prompt-end anchor unless `s`
    places one elsewhere."""
    if not s.checkpoint_end_pos:
        s.checkpoint_end_pos = blocks(h) * BS
    c.checkpoint(s, blocks(h), h)


def land(c, s, h):
    """Store `h` for `s` (`queue`) and make it READY."""
    queue(c, s, h)
    (_op,), _ = c.take_checkpoint_ops()
    c.complete_previous_batch()
    assert c.store.contains(h)


@pytest.mark.parametrize("restored_are_anchors", [True, False])
def test_an_image_restored_from_the_tier(restored_are_anchors):
    """`adopt_units` publishes a loaded image READY without a store. Where the
    tier holds only anchors it is an earlier turn's anchor, and a deeper
    landing releases it; where it may hold rungs it is kept."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain, restored_are_anchors)
    assert c.reserve_transfer_units("load-1") is not None
    assert c.adopt_transfer_units("load-1", 11)
    assert c.store.contains(11)
    land(c, seq(), 13)
    assert c.store.contains(13)
    assert c.store.contains(11) is not restored_are_anchors
    assert c.checkpoint_fates()["checkpoints_superseded"] == int(restored_are_anchors)


def test_the_block_manager_counts_restored_images_as_anchors_only_without_rungs(
    monkeypatch,
):
    from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config

    monkeypatch.setenv("ATOM_SCHED_DROP_SUPERSEDED_CKPT", "1")
    for interval, demand, expected in ((-1, False, True), (-1, True, False)):
        monkeypatch.setenv("ATOM_STATE_CHECKPOINT_DEMAND", "1" if demand else "0")
        config = ckpt_config()
        config.state_checkpoint_interval_tokens = interval
        bm = BlockManager(config, state_runtime=PAGED_COPY_RUNTIME)
        policy = bm.paged_state_checkpoints.store.policy
        assert policy.restored_are_anchors is expected


def test_off_keeps_every_image():
    c = coordinator()
    land(c, seq(), 11)
    land(c, seq(), 13)
    assert c.store.contains(11) and c.store.contains(13)
    assert c.checkpoint_fates().get("checkpoints_superseded", 0) == 0


def test_a_deeper_image_on_the_same_chain_releases_the_interior_one():
    c = coordinator()
    chain = [10, 11, 12, 13, 14]
    drop_superseded(c, lambda s: chain)
    free0 = c.store.pool.num_free
    land(c, seq(), 11)  # turn 1's anchor at block 2
    land(c, seq(), 13)  # turn 2's anchor at block 4: 11 is interior
    assert not c.store.contains(11)
    assert c.store.contains(13)
    assert c.checkpoint_fates()["checkpoints_superseded"] == 1
    assert c.store.pool.num_free == free0 - c.store.units_per_checkpoint


def test_a_post_forward_late_anchor_supersedes_and_is_superseded():
    """A late anchor copied right after its forward (`checkpoint_after_forward`,
    a P/D producer's last prefill) is filed as the request's anchor: it
    releases the earlier turn's interior anchor and a deeper one releases it."""
    c = coordinator()
    chain = [10, 11, 12, 13, 14, 15]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)  # turn 1's anchor at block 2
    late = seq(slot=6)
    late.checkpoint_end_pos = blocks(13) * BS
    c.checkpoint_after_forward(late, 13, late.checkpoint_end_pos)
    (_op,) = c.take_post_forward_ops()
    c.complete_previous_batch()
    assert c.store.contains(13) and not c.store.contains(11)
    land(c, seq(), 15)  # turn 3's anchor: 13 is interior now
    assert not c.store.contains(13)
    assert c.checkpoint_fates()["checkpoints_superseded"] == 2


def test_a_superseded_image_is_released_through_unindex(monkeypatch):
    """The policy releases through the store's own `unindex`, the path every
    other release takes, rather than a copy of it."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    unindexed = []
    unindex = c.store.unindex
    monkeypatch.setattr(c.store, "unindex", lambda h: unindexed.append(h) or unindex(h))
    land(c, seq(), 11)
    land(c, seq(), 13)
    assert unindexed == [11]
    assert not c.store.contains(11)


def test_another_branch_keeps_its_image():
    c = coordinator()
    chains = {"a": [10, 11, 12, 13], "b": [10, 21, 22, 23]}
    sa, sb = seq(5), seq(6)
    drop_superseded(c, lambda s: chains["a" if s is sa else "b"])
    land(c, sa, 11)
    land(c, sb, 23)  # b's chain does not contain 11
    assert c.store.contains(11) and c.store.contains(23)


def test_rungs_and_decode_images_release_no_anchor_and_rungs_stay():
    """Only earlier prompt-end anchors go: a rung (demand, ladder) at a shared
    header serves every session forking there, and a decode image past the
    prompt supersedes nothing (the next turn may fall back to the anchor)."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    rung = seq()
    rung.checkpoint_end_pos = blocks(13) * BS  # this request's anchor is elsewhere
    land(c, rung, 11)
    land(c, seq(), 13)
    assert c.store.contains(11)  # a rung is kept
    land(c, seq(), 12)  # an anchor under 13's chain ...
    decode = seq()
    decode.checkpoint_end_pos = blocks(12) * BS
    land(c, decode, 99)  # ... and a decode image of the same request
    assert c.store.contains(12) and c.store.contains(99)
    assert c.checkpoint_fates()["checkpoints_superseded"] == 0


def test_a_rung_past_its_own_anchor_keeps_that_anchor():
    """A ladder rung in the tail the next turn re-renders lands after the
    request's own anchor: the anchor is what that next turn resumes from."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    s = seq()
    land(c, s, 11)  # its prompt-end anchor
    land(c, s, 13)  # a rung of the same request past it
    assert c.store.contains(11) and c.store.contains(13)


def test_a_refused_anchor_store_still_keeps_that_anchor():
    """B's anchor hash is already stored (A's), so B's own store of it never
    begins; B resumes from A's image all the same, and a rung of B past it
    must keep it."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(5), 11)  # A's anchor
    b = seq(6)
    queue(c, b, 11)  # B's anchor at the same hash: refused
    assert c.take_checkpoint_ops()[0] == ()
    c.complete_previous_batch()
    land(c, b, 13)  # a rung of B past its anchor
    assert c.store.contains(11) and c.store.contains(13)


def test_a_rung_past_a_snapped_midstep_anchor_keeps_that_anchor():
    """A midstep anchor is filed where the forward's grid snapped it (block 2,
    hash 11), not at the unsnapped `checkpoint_end_pos` (block 3, hash 12): a
    deeper rung of the same request keeps the anchor that was actually
    stored."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    c._scratch = type("Scratch", (), {"release": lambda self, slot: None})()
    s = seq()
    s.checkpoint_end_pos = blocks(12) * BS  # the unsnapped anchor's block
    s.midstep_anchor_pos = blocks(11) * BS  # where this forward's grid put it
    c.publish_midstep([(3, s.midstep_anchor_pos, 11)], s)
    c._take_scratch_stores(4)
    c.take_checkpoint_ops()
    c.complete_previous_batch()
    s.midstep_anchor_pos = 0  # `commit_midstep` clears it after the publish
    land(c, s, 13)  # a rung of the same request past it
    assert c.store.contains(11) and c.store.contains(13)


def test_stores_begun_after_the_free_keep_the_anchor():
    """The final forward queues the anchor and a rung past it; the request
    finishes (or is preempted) before they begin, which clears
    `checkpoint_end_pos`: the rung still keeps the anchor it filed."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    c._scratch = type("Scratch", (), {"release": lambda self, slot: None})()
    s = seq()
    s.midstep_anchor_pos = blocks(11) * BS
    c.publish_midstep([(3, s.midstep_anchor_pos, 11), (4, blocks(13) * BS, 13)], s)
    s.midstep_anchor_pos = s.checkpoint_end_pos = 0  # the free cleared both
    c._take_scratch_stores(4)
    c.take_checkpoint_ops()
    c.complete_previous_batch()
    assert c.store.contains(11) and c.store.contains(13)


def test_the_filed_anchor_hash_outlives_the_free(monkeypatch, seq_factory):
    """A request re-admitted at its snapped anchor resumes from it and does not
    queue it again: without the filed hash the guard would name the unsnapped
    block, and a rung past it would release the anchor."""
    from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config

    monkeypatch.setenv("ATOM_SCHED_DROP_SUPERSEDED_CKPT", "1")
    bm = BlockManager(ckpt_config(), state_runtime=PAGED_COPY_RUNTIME)
    s = seq_factory(list(range(1, 22)))
    policy = bm.paged_state_checkpoints.store.policy
    s.midstep_anchor_pos = 3 * bm.hash_block_size
    anchor = bm.full_prompt_chain(s)[2]
    bm.paged_state_checkpoints.publish_midstep([(3, s.midstep_anchor_pos, anchor)], s)
    bm.deallocate(s)
    assert policy._anchor_hash[s] == anchor


def test_a_store_filed_as_its_chunk_is_scheduled_at_the_prompt_end_is_the_anchor(
    monkeypatch,
):
    """`BlockManager.checkpoint_when_scheduled` hands the policy the store's
    position: a chunk ending at `checkpoint_end_pos` files the prompt-end
    anchor."""
    from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config, stateful_seq

    monkeypatch.setenv("ATOM_SCHED_DROP_SUPERSEDED_CKPT", "1")
    bm = BlockManager(ckpt_config(), state_runtime=PAGED_COPY_RUNTIME)
    paged = bm.paged_state_checkpoints
    monkeypatch.setattr(bm, "checkpointers_at", lambda seq, pos: [paged])
    s = stateful_seq(list(range(1, 22)))
    s.state_slot = 0
    s.checkpoint_end_pos = 3 * bm.hash_block_size
    assert bm.checkpoint_when_scheduled(s, s.checkpoint_end_pos)
    assert paged.store.policy._anchor_hash[s] == bm.full_prompt_chain(s)[2]


def test_the_kind_is_decided_when_the_store_is_queued():
    """A boundary store is filed as the prompt-end anchor when it is queued: a
    free that clears `checkpoint_end_pos` before the drain begins it does not
    turn it into a rung, so a deeper landing still releases it."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    s = seq()
    queue(c, s, 11)
    s.checkpoint_end_pos = 0  # freed before the drain
    c.take_checkpoint_ops()
    c.complete_previous_batch()
    assert c.store.contains(11)
    land(c, seq(), 13)
    assert not c.store.contains(11)


def test_off_a_queued_scratch_store_carries_no_request():
    c = coordinator()
    s = seq()
    s.midstep_anchor_pos = blocks(11) * BS
    c.publish_midstep([(3, s.midstep_anchor_pos, 11)], s)
    assert c._scratch_queued == [(11, 3, None)]


def test_a_scratch_published_anchor_is_released_too():
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    c._scratch = type("Scratch", (), {"release": lambda self, slot: None})()
    first = seq()
    first.midstep_anchor_pos = blocks(11) * BS  # this forward's anchor position
    c.publish_midstep(
        [(3, first.midstep_anchor_pos, 11)], first
    )  # the anchor, written mid-forward
    c._take_scratch_stores(4)
    (_op,), _ = c.take_checkpoint_ops()  # carries the scratch store
    c.complete_previous_batch()
    assert c.store.contains(11)
    land(c, seq(), 13)
    assert not c.store.contains(11)


def test_a_pinned_image_is_unindexed_and_released_when_the_pin_drops():
    """The previous turn's image is typically still pinned (its restore or its
    offload store) when the next one lands: it must still go, just later."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)
    free_one = c.store.pool.num_free
    assert c.begin_restore(11, seq(7))  # pins it
    queue(c, seq(), 13)
    (_op,), _restores = c.take_checkpoint_ops()
    c.complete_previous_batch()  # 13 READY (11 still pinned), then the restore pin drops
    assert c.store.contains(13) and not c.store.contains(11)
    fates = c.checkpoint_fates()
    assert fates["checkpoints_superseded"] == 1
    assert fates["checkpoints_superseded_deferred"] == 1
    assert fates["supersede_landings"] == 1
    # 11's units are back once its pin dropped: only 13's image is held
    assert c.store.pool.num_free == free_one
    assert all(r.prefix_hash != 11 for r in c.store.records.values())


def test_the_midstep_scratch_path_supersedes_too():
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)
    c._scratch = type("Scratch", (), {"release": lambda self, slot: None})()
    c.publish_midstep([(3, 52, 13)], seq())
    c._take_scratch_stores(4)
    c.complete_previous_batch()
    assert c.store.contains(13) and not c.store.contains(11)


def test_an_image_released_before_it_lands_supersedes_nothing():
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)
    queue(c, seq(), 13)
    c.take_checkpoint_ops()
    c.store.unindex(13)  # its boundary evicted while still COPYING
    c.complete_previous_batch()
    assert c.store.contains(11)
    assert c.store.policy._supersedes == {}


def test_the_block_manager_wires_the_full_chain(monkeypatch, seq_factory):
    from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config

    monkeypatch.setenv("ATOM_SCHED_DROP_SUPERSEDED_CKPT", "1")
    bm = BlockManager(ckpt_config(), state_runtime=PAGED_COPY_RUNTIME)
    assert bm.paged_state_checkpoints is not None
    s = seq_factory(list(range(1, 22)))  # 5 full blocks of 4
    policy = bm.paged_state_checkpoints.store.policy
    assert policy.chain_of(s) == bm.full_prompt_chain(s)
    assert len(bm.full_prompt_chain(s)) == 5
    assert bm.paged_state_checkpoints.hash_block_size == bm.hash_block_size


def test_off_the_store_carries_no_policy(monkeypatch):
    """Off, the store and coordinator run main's path: no policy object, and
    no supersede counters in the fates."""
    from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config

    monkeypatch.setenv("ATOM_SCHED_DROP_SUPERSEDED_CKPT", "0")
    off = BlockManager(ckpt_config(), state_runtime=PAGED_COPY_RUNTIME)
    assert off.paged_state_checkpoints.store.policy is None
    assert (
        "checkpoints_superseded" not in off.paged_state_checkpoints.checkpoint_fates()
    )


def test_an_image_with_an_offload_store_in_flight_is_left_alone_until_it_settles():
    """v3 (11-27, after the AFF6 daily's stuck save): a store dispatched against
    an image must see that image READY, indexed and holding its units until the
    store's report; only then is it superseded."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)
    op, units = c.store.acquire_checkpoint_source(11)  # a native save leases it
    land(c, seq(), 13)
    rec = next(r for r in c.store.records.values() if r.prefix_hash == 11)
    assert c.store.contains(11) and rec.unit_ids == units  # untouched
    assert c.checkpoint_fates()["checkpoints_superseded"] == 0
    c.store.release_offload_store_source(op)  # the gather drained
    assert c.store.contains(11)  # still: the report has not landed
    c.store.settle_offload_store(op)  # the report
    assert not c.store.contains(11) and c.store.contains(13)
    fates = c.checkpoint_fates()
    assert fates["checkpoints_superseded"] == 1
    assert fates["checkpoints_superseded_after_offload"] == 1
    assert all(r.prefix_hash != 11 for r in c.store.records.values())


def test_a_settle_waits_for_every_dispatched_store_of_the_image():
    """`_hash_in_flight` dispatches one store of an image at a time. Should two
    ever be dispatched, the first one's report must not supersede the image
    the second is still reading."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)
    cid = c.store.lookup(11)
    first, _ = c.store._pin_offload_source(cid, timeout_reclaimable=False)
    second, _ = c.store._pin_offload_source(cid, timeout_reclaimable=False)
    land(c, seq(), 13)  # 11 is held back for its stores
    c.store.release_offload_store_source(first)
    c.store.settle_offload_store(first)
    assert c.store.contains(11)  # the second store still reads it
    c.store.release_offload_store_source(second)
    c.store.settle_offload_store(second)
    assert not c.store.contains(11)
    assert c.checkpoint_fates()["checkpoints_superseded_after_offload"] == 1


def test_a_settle_leaves_an_image_its_hash_no_longer_names():
    """The settle supersedes the held-back image only while the index still
    files it under its hash, so it never drops an entry naming another image."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)
    op, _ = c.store.acquire_checkpoint_source(11)
    land(c, seq(), 13)  # 11 is held back for its store
    newer = c.store.lookup(13)
    c.store.hash_to_checkpoint[11] = newer  # the index moved on under the policy
    c.store.release_offload_store_source(op)
    c.store.settle_offload_store(op)
    assert c.store.hash_to_checkpoint[11] == newer
    assert c.checkpoint_fates()["checkpoints_superseded_after_offload"] == 0


def test_a_store_of_the_same_hash_in_flight_holds_the_image_back():
    """`_hash_in_flight` answers by hash: an older image of the same boundary,
    unindexed while its offload store runs, holds the newer one back until
    that store settles."""
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)
    op, _ = c.store.acquire_checkpoint_source(11)
    c.store.unindex(11)  # its boundary block evicted while the store runs
    land(c, seq(), 11)  # stored again
    land(c, seq(), 13)
    assert c.store.contains(11)
    c.store.release_offload_store_source(op)
    c.store.settle_offload_store(op)
    assert not c.store.contains(11)
    assert c.checkpoint_fates()["checkpoints_superseded_after_offload"] == 1


def test_a_reclaimed_offload_pin_drops_the_pending_supersede():
    c = coordinator()
    chain = [10, 11, 12, 13]
    drop_superseded(c, lambda s: chain)
    land(c, seq(), 11)
    c.store._offload_sink = True
    c.store._offload_ready.clear()
    cid = c.store.lookup(11)
    c.store._offload_ready.append(cid)
    ((op, _units),) = c.store.take_offload_stores(4)
    land(c, seq(), 13)
    assert c.store.contains(11)
    c.store._offload_pins[op].pinned_at -= 10_000
    c.store.reclaim_stale_offload_pins(1.0)
    assert cid not in c.store.policy._supersede_after_offload
    # the next landing on the chain supersedes it normally
    queue(c, seq(), 12)
    c.take_checkpoint_ops()
    c.complete_previous_batch()
    assert not c.store.contains(11)
