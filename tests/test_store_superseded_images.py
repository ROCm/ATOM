# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_STORE_STATE_DROP_SUPERSEDED`: the Mooncake Store tier's retention
policy (`SupersededImages`) on the engine's `StateOffloadIndex`. CPU only."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload import muse_swa as mswa
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import superseded_images
from atom.model_engine import state_offload
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    PagedStateCheckpointSpec,
)
from atom.model_engine.state_offload import StateOffloadIndex

REMOVE_DELAY_S = superseded_images._REMOVE_DELAY_S


@pytest.fixture(autouse=True)
def _due_at_once(monkeypatch):
    """`take_removes` then answers what is retired; how long a removal is held
    has tests of its own (`held`)."""
    monkeypatch.setattr(superseded_images, "_REMOVE_DELAY_S", 0.0)


@pytest.fixture
def clock(monkeypatch):
    """The policy's and the index's monotonic clock, advanced by hand."""
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        superseded_images, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    monkeypatch.setattr(state_offload, "monotonic", lambda: clock.now)
    return clock


@pytest.fixture
def held(clock, monkeypatch):
    """`clock`, with the real delay."""
    monkeypatch.setattr(superseded_images, "_REMOVE_DELAY_S", REMOVE_DELAY_S)
    return clock


def _shared(*hashes):
    return lambda h: h in hashes


def _prompt():
    """A prompt whose chain holds every image a test stores."""
    return range(200)


def _index(verified_for_s=5.0):
    index = StateOffloadIndex(verified_for_s=verified_for_s)
    policy = index.retention = superseded_images.SupersededImages()
    return index, policy


def _resumed_from_tier(index, h=3, req_id="r1"):
    index.note_stored(h)
    assert index.request_load(req_id, h)
    index.complete_load(req_id)


def test_an_index_without_a_policy_is_unchanged():
    index = StateOffloadIndex()
    _resumed_from_tier(index)
    index.note_stored(9)
    index.on_release("r1", -1, (9,), _shared(), _prompt)
    assert index.could_serve(3) and index.could_serve(9)


def test_a_tier_resume_retires_the_old_image_once_the_newer_is_stored():
    index, policy = _index()
    _resumed_from_tier(index)
    index.on_release("r1", -1, (9,), _shared(), _prompt)
    # The newer image is in HBM only: the old one stays the tier's fallback.
    assert index.could_serve(3) and policy.take_removes() == []
    index.note_stored(9)
    assert not index.could_serve(3)
    assert policy.take_removes() == [3] and policy.take_removes() == []


def test_a_freshly_verified_successor_retires_the_old_image_at_once():
    index, policy = _index(verified_for_s=5.0)
    index.note_stored(4)
    index.note_stored(9)  # a store landing is fresh residency evidence
    index.on_release("r1", 4, (4, 9), _shared(), _prompt)
    assert not index.could_serve(4) and index.could_serve(9)
    assert policy.take_removes() == [4]


def test_a_successor_dropped_from_the_index_is_no_evidence():
    index, policy = _index()
    index.note_stored(4)
    index.note_stored(9)
    assert index.request_load("r0", 9)
    index.fail_load("r0")  # 9 is gone from the Store after all
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    assert index.could_serve(4) and policy.take_removes() == []


def test_a_successor_known_only_by_membership_waits_for_its_store(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(superseded_images.time, "monotonic", lambda: clock[0])
    index, policy = _index(verified_for_s=5.0)
    index.note_stored(4)
    index.note_stored(9)
    clock[0] += 60.0  # N may have been evicted since: membership is optimistic
    index.on_release("r1", 4, (4, 9), _shared(), _prompt)
    assert index.could_serve(4) and policy.take_removes() == []
    index.note_stored(9)
    assert policy.take_removes() == [4]


def test_a_release_after_a_long_answer_asks_for_the_newest_image_that_landed(clock):
    """A prompt-end image lands before its request decodes, and may never be
    stored or loaded again: the Store's answer retires the old one."""
    index, policy = _index()
    for h in (4, 7, 9):
        index.note_stored(h)
    clock.now += 60.0
    index.on_release("r1", 4, (9, 7, 12), _shared(), _prompt)  # 12 has not landed
    assert index.could_serve(4) and not policy.retired
    [probe] = policy.take_probes()
    assert probe.prefix_hash == 9 and policy.take_probes() == []
    policy.apply_probe_verdict(index, probe, True)
    assert policy.take_removes() == [4] and index.could_serve(9)


def test_one_question_answers_for_every_image_waiting_on_the_successor(clock):
    index, policy = _index()
    for h in (4, 5, 9):
        index.note_stored(h)
    clock.now += 60.0
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.on_release("r2", 5, (9,), _shared(), _prompt)
    [probe] = policy.take_probes()
    policy.apply_probe_verdict(index, probe, True)
    assert policy.take_removes() == [4, 5]


@pytest.mark.parametrize("why", ["shared", "not_landed", "fresh", "no_policy"])
def test_no_question_where_its_answer_would_retire_nothing(clock, why):
    index, policy = _index()
    index.note_stored(4)
    if why != "not_landed":
        index.note_stored(9)
    clock.now += 60.0
    if why == "fresh":
        index.note_stored(9)
    if why == "no_policy":
        index.retention = None
    is_shared = _shared(4) if why == "shared" else _shared()
    index.on_release("r1", 4, (9,), is_shared, _prompt)
    assert policy.take_probes() == []
    assert list(policy.retired) == ([4] if why == "fresh" else [])


def test_questions_and_the_touches_of_admissions_do_not_replace_each_other(clock):
    """`take_touches` sends none for a hash touched within 0.5 s: a question is
    asked all the same, and puts off no admission's touch."""
    index, policy = _index()
    index.note_stored(4)
    index.note_stored(9)
    clock.now += 60.0
    index.want_touch(9)  # another request's admission voted for it
    assert index.take_touches() == [9]
    clock.now += 0.1
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    assert [probe.prefix_hash for probe in policy.take_probes()] == [9]
    assert index.take_touches() == []  # the release wants none
    clock.now += 0.45  # 0.55 s after the touch, 0.45 s after the question
    index.want_touch(9)
    assert index.take_touches() == [9]


@pytest.mark.parametrize("age, retired", [(4.9, [4]), (5.1, [])])
def test_an_answer_counts_for_the_releases_within_the_window(clock, age, retired):
    index, policy = _index()
    for h in (3, 4, 9):
        index.note_stored(h)
    clock.now += 60.0
    index.on_release("r0", 3, (9,), _shared(), _prompt)
    [probe] = policy.take_probes()
    policy.apply_probe_verdict(index, probe, True)
    assert policy.take_removes() == [3]
    clock.now += age
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    assert policy.take_removes() == retired
    assert len(policy.take_probes()) == (not retired)


@pytest.mark.parametrize("stored_again", [False, True])
def test_a_successor_found_gone_leaves_the_old_image_in_place(clock, stored_again):
    index, policy = _index()
    index.note_stored(4)
    index.note_stored(9)
    clock.now += 60.0
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    [probe] = policy.take_probes()
    clock.now += 0.1
    if stored_again:  # after the Store was asked: the answer is out of date
        index.note_stored(9)
    policy.apply_probe_verdict(index, probe, False)
    assert index.could_serve(9) is stored_again
    assert index.could_serve(4) is not stored_again
    # A second answer: the image is counted once, and not as a touch's miss.
    policy.apply_probe_verdict(index, probe, False)
    stats = index.stats()
    assert stats["successors_gone"] == (0 if stored_again else 1)
    assert stats["touch_misses"] == stats["probes_unanswered"] == 0
    index.note_stored(9)
    assert policy.take_removes() == [4]


def test_sharing_is_checked_again_when_a_deferred_retirement_comes_due():
    index, policy = _index()
    index.note_stored(4)
    shared = set()
    index.on_release("r1", 4, (9,), lambda h: h in shared, _prompt)
    shared.add(4)  # another request restored 4 before 9's store landed
    index.note_stored(9)
    assert index.could_serve(4) and policy.take_removes() == []


def test_one_release_with_two_successors_retires_once():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.on_release("r1", 4, (8, 9), _shared(), _prompt)
    index.note_stored(8)
    index.note_stored(9)
    assert policy.take_removes() == [4] and policy.images_retired == 1


def test_an_image_two_requests_loaded_from_the_store_is_shared():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    for req in ("r1", "r2"):  # HBM had evicted it: both load it from the Store
        assert index.request_load(req, 4)
        index.complete_load(req)
    index.on_release("r1", -1, (9,), _shared(), _prompt)
    index.note_stored(9)
    assert index.could_serve(4) and policy.take_removes() == []


def test_an_hbm_restore_and_a_store_load_together_make_an_image_shared():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.on_restore(4)  # request A resumes 4 from HBM; HBM then evicts it
    assert index.request_load("rB", 4)  # request B loads 4 from the Store
    index.complete_load("rB")
    # HBM's own record is gone (is_shared answers False): the counts decide.
    index.on_release("rA", 4, (9,), _shared(), _prompt)
    index.note_stored(9)
    assert index.could_serve(4) and policy.take_removes() == []


def test_two_predecessors_of_one_successor_are_both_retired():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.note_stored(5)
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.on_release("r2", 5, (9,), _shared(), _prompt)
    index.note_stored(9)
    assert sorted(policy.take_removes()) == [4, 5]


def test_a_landed_load_of_the_successor_resolves_a_deferred_retirement():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.hashes.add(9)  # known, not freshly stored
    assert index.request_load("r2", 9)
    index.complete_load("r2")
    assert policy.take_removes() == [4]


def test_a_touch_verdict_is_no_residency_evidence():
    index, policy = _index()
    index.note_stored(4)
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.apply_touch_verdict(9, True)  # an unanswered touch reads as present
    assert index.could_serve(4) and policy.take_removes() == []


def test_a_stale_pending_retirement_never_hits_a_restored_image():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.note_stored(4)  # stored again before 9 landed: live
    index.note_stored(9)
    assert index.could_serve(4) and policy.take_removes() == []


def test_a_restore_cancels_an_unsent_removal():
    index, policy = _index()
    index.note_stored(4)
    index.note_stored(9)
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.note_stored(4)  # stored again before the removal was sent
    assert policy.take_removes() == [] and index.could_serve(4)


def _retire(index, *olds, by=9):
    for old in olds:
        index.note_stored(old)
        index.on_release(f"r{old}", old, (by,), _shared(), _prompt)
    index.note_stored(by)


def test_a_removal_is_handed_over_once_and_only_when_it_is_due(held):
    index, policy = _index()
    _retire(index, 4)
    held.now += 1.0
    _retire(index, 5)
    assert list(policy.retired) == [4, 5]
    # The read lease may just be over: not yet, and nothing for a loop to poll.
    held.now = 1000.0 + store_client.READ_LEASE_S
    assert not policy.has_removes() and policy.take_removes() == []
    held.now = 1000.0 + REMOVE_DELAY_S
    assert policy.has_removes() and policy.take_removes() == [4]
    assert not policy.has_removes() and policy.take_removes() == []
    held.now += 1.0
    assert policy.has_removes() and policy.take_removes() == [5]
    held.now += 3600.0
    assert not policy.has_removes() and policy.take_removes() == []


@pytest.mark.parametrize("how", ["landed", "enqueued"])
def test_an_image_stored_again_while_held_is_never_handed_over(held, how):
    index, policy = _index()
    _retire(index, 4, 5)
    held.now += 1.0
    if how == "landed":
        index.note_stored(4)
    else:
        policy.store_enqueued([4, 7])
    held.now += REMOVE_DELAY_S
    assert policy.take_removes() == [5] and not policy.has_removes()


def test_an_image_retired_again_is_held_anew(held):
    index, policy = _index()
    _retire(index, 4, 5)
    held.now += 6.0
    index.note_stored(4)  # stored again, resumed from again, superseded again
    _retire(index, 4)
    held.now = 1000.0 + REMOVE_DELAY_S
    assert policy.take_removes() == [5]
    held.now += 6.0 - 0.5
    assert not policy.has_removes()
    held.now += 0.5
    assert policy.take_removes() == [4]


def test_a_retired_image_no_longer_remembered_is_not_removed(held, monkeypatch):
    """Past the cap a lookup may find it again; the removals held are bounded."""
    monkeypatch.setattr(superseded_images, "RETENTION_CAP", 2)
    index, policy = _index()
    for old in (4, 5, 6):
        _retire(index, old)
    assert len(policy._pending) == 2
    held.now += REMOVE_DELAY_S
    assert policy.take_removes() == list(policy.retired) == [5, 6]


def test_a_lookup_finding_images_is_no_store_event():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.note_stored(9, found=True)  # a cached lookup answer, not a store
    index.note_stored(4, found=True)  # nor does finding 4 cancel its retirement
    assert policy.take_removes() == []
    index.note_stored(9)  # 9's store lands
    assert policy.take_removes() == [4]


def test_a_forgotten_successor_rediscovered_is_no_evidence():
    index, policy = _index()
    index.note_stored(4)
    index.note_stored(9)  # fresh
    assert index.request_load("r0", 9)
    index.fail_load("r0")  # forgotten: gone from the Store
    index.note_stored(9, found=True)  # a cached lookup answer re-adds it
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    assert index.could_serve(4) and policy.take_removes() == []


def test_a_retired_image_is_live_again_once_stored_again():
    index, policy = _index()
    index.note_stored(4)
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.note_stored(9)
    assert 4 in policy.retired and not index.could_serve(4)
    index.note_stored(4)  # a new store of the same prefix
    assert 4 not in policy.retired and index.could_serve(4)


@pytest.mark.parametrize(
    "resumed, stored, shared",
    [
        (-1, (9,), ()),  # resumed from nothing
        (4, (), ()),  # left no newer image
        (4, (4,), ()),  # left only the image it resumed from
        (4, (9,), (4,)),  # a shared prefix HBM saw restored twice
    ],
)
def test_nothing_is_retired_without_a_superseding_image(resumed, stored, shared):
    index, policy = _index()
    index.note_stored(4)
    index.on_release("r1", resumed, stored, _shared(*shared), _prompt)
    index.note_stored(9)
    assert index.could_serve(4) and policy.take_removes() == []


def test_only_an_image_of_the_requests_own_prompt_supersedes():
    index, policy = _index()
    for h in (4, 9, 300):
        index.note_stored(h)
    index.on_release("r1", 4, (300,), _shared(), _prompt)  # past the prompt
    index.note_stored(300)
    assert index.could_serve(4) and not policy.retired
    index.on_release("r2", 4, (9, 300), _shared(), _prompt)
    assert policy.take_removes() == [4]


@pytest.mark.parametrize(
    "resumed, stored, shared",
    [(-1, (9,), ()), (4, (), ()), (4, (4,), ()), (4, (9,), (4,))],
)
def test_the_prompt_chain_is_read_only_for_a_candidate(resumed, stored, shared):
    index, _policy = _index()
    index.on_release(
        "r1", resumed, stored, _shared(*shared), lambda: pytest.fail("read")
    )


def test_the_policy_maps_are_bounded(monkeypatch):
    monkeypatch.setattr(superseded_images, "RETENTION_CAP", 2)
    index, policy = _index()
    for i in range(3):
        index.note_stored(i)
        index.on_release(f"r{i}", i, (100 + i,), _shared(), _prompt)
    index.note_stored(100)  # its entry was the oldest, trimmed
    index.note_stored(102)
    assert policy.take_removes() == [2]


def test_every_policy_map_is_bounded(monkeypatch):
    monkeypatch.setattr(superseded_images, "RETENTION_CAP", 2)
    index, policy = _index()
    for i in range(3):
        index.on_restore(10 + i)  # HBM restores: _uses
        index.note_stored(20 + i)  # landed stores: _fresh
        assert index.request_load(f"r{i}", 20 + i)
        index.complete_load(f"r{i}")  # landed loads, never released
    assert len(policy._fresh) == 2
    for i in range(3):  # three retirements of distinct images
        index.note_stored(30 + i)
        index.on_release(f"x{i}", 30 + i, (40 + i,), _shared(), _prompt)
        index.note_stored(40 + i)
    assert len(policy._uses) == 2
    assert len(policy._resumed_from) == 2
    assert len(policy.retired) == 2


def test_a_retired_image_is_no_evidence_for_the_images_waiting_on_it():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.note_stored(9)
    index.on_release("r1", 4, (9,), _shared(), _prompt)  # 4 waits on 9
    index.on_restore(9)
    assert index.request_load("r3", 9)  # a Store load of 9, still in flight
    index.on_release("r4", 9, (12,), _shared(), _prompt)
    index.note_stored(12)  # 9 is retired
    index.complete_load("r3")  # the load of the retired 9 lands
    assert index.could_serve(4)
    assert policy.take_removes() == [9]


def test_a_landed_load_of_a_successor_forgotten_meanwhile_is_no_evidence():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.note_stored(9)
    index.on_release("r1", 4, (9,), _shared(), _prompt)  # 4 waits on 9
    assert index.request_load("a", 9) and index.request_load("b", 9)
    index.fail_load("a")  # forgets 9
    index.complete_load("b")  # the overlapping load lands
    assert index.could_serve(4) and policy.take_removes() == []


def test_a_retired_successor_stored_again_retires_the_images_waiting_on_it():
    index, policy = _index(verified_for_s=None)
    index.note_stored(4)
    index.note_stored(9)
    index.on_release("r1", 4, (9,), _shared(), _prompt)  # 4 waits on 9
    index.on_release("r2", 9, (12,), _shared(), _prompt)
    index.note_stored(12)
    assert policy.take_removes() == [9]  # 9 retired; 4 still waits
    index.note_stored(9)  # 9 stored again: live, a fallback for 4's turn
    assert not index.could_serve(4) and policy.take_removes() == [4]


@pytest.mark.parametrize("why", ["two_uses", "hbm_shared"])
def test_a_shared_image_is_kept_when_its_successor_is_already_fresh(why):
    index, policy = _index()  # a 5 s verified window
    index.note_stored(4)
    index.note_stored(9)  # the successor is fresh before the release
    if why == "two_uses":
        index.on_restore(4)
        index.on_restore(4)
        shared = _shared()
    else:
        shared = _shared(4)
    index.on_release("r1", 4, (9,), shared, _prompt)
    assert index.could_serve(4) and policy.take_removes() == []


def test_a_coordinator_record_restored_twice_is_shared():
    c = PagedStateCheckpointCoordinator(
        BlockPool(9),
        PagedStateCheckpointSpec(10, 50, "drop-layout", image_bytes=25),
        enabled=True,
    )
    assert c.store.begin_store(101, src_slot=7) is not None
    c.complete_previous_batch()
    assert not c.restored_more_than_once(101)
    assert c.store.begin_restore(101, dst_slot=1) is not None
    assert not c.restored_more_than_once(101)
    assert c.store.begin_restore(101, dst_slot=2) is not None
    assert c.restored_more_than_once(101)
    assert not c.restored_more_than_once(202)  # not in HBM


# --- the 360 s grace window (Muse's state images / SWA tails) ----------------


def _grace_index(clock, grace=mswa.SUPERSEDED_GRACE_S):
    index = StateOffloadIndex(verified_for_s=5.0)
    policy = index.retention = superseded_images.SupersededImages(
        grace_seconds=grace, clock=lambda: clock.now
    )
    return index, policy


def _grace_queued(clock):
    index, policy = _grace_index(clock)
    index.note_stored(4)
    index.on_release("r1", 4, (9,), _shared(), _prompt)
    index.note_stored(9)  # 9's store landed: 4 waits out its grace
    assert index.could_serve(4) and 4 in policy._grace and not policy.retired
    return index, policy


def test_a_grace_window_waits_360s_then_retires_and_removes_at_once(held, clock):
    index, policy = _grace_queued(clock)
    assert not policy.has_removes() and policy.take_removes() == []
    clock.now += mswa.SUPERSEDED_GRACE_S - 1.0
    assert policy.drain_due(index) == 0 and index.could_serve(4)
    clock.now += 1.0
    assert policy.drain_due(index) == 1
    assert not index.could_serve(4) and 4 in policy.retired
    # Under the grace (longer than the 11 s read-lease margin) the retirement
    # has already waited out the lease: removal is due at once.
    assert policy.has_removes() and policy.take_removes() == [4]


@pytest.mark.parametrize("touch", ["load_started", "load_landed", "stored", "restored"])
def test_a_touch_cancels_the_state_image_grace(held, clock, touch):
    index, policy = _grace_queued(clock)
    if touch == "load_started":
        policy.load_started(index, 4)
    elif touch == "load_landed":
        assert index.request_load("r2", 4)
        index.complete_load("r2")
    elif touch == "stored":
        index.note_stored(4)
    else:
        index.on_restore(4)
    assert policy.images_grace_cancelled == 1
    assert 4 not in policy._grace and policy._uses[4] >= 2
    clock.now += 10 * mswa.SUPERSEDED_GRACE_S
    assert policy.drain_due(index) == 0
    assert index.could_serve(4) and not policy.retired and not policy.has_removes()


def test_a_grace_window_without_a_retire_delay_removes_when_due(clock, monkeypatch):
    # The delay is the real `_REMOVE_DELAY_S` (11 s) when there is no grace;
    # with the 360 s grace it is 0.
    monkeypatch.setattr(superseded_images, "_REMOVE_DELAY_S", REMOVE_DELAY_S)
    index, policy = _grace_queued(clock)
    clock.now += mswa.SUPERSEDED_GRACE_S
    assert policy.drain_due(index) == 1
    assert policy._pending[4] == clock.now
    assert policy.take_removes() == [4]
