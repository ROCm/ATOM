# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`StateImageLineage`: which checkpoint images a newer anchor on the same
chain of block hashes has made redundant."""

from atom.model_engine.state_lineage import StateImageLineage

# A session's turns: each prompt extends the last one by two blocks; the
# anchor sits at the prompt end (the chain's last hash).
TURN1, TURN2, TURN3 = [1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 7]


def _lineage(held):
    return StateImageLineage(lambda h: h in held)


def test_a_linear_session_supersedes_its_older_anchors_once_the_latest_is_held():
    held = set()
    lineage = _lineage(held)
    lineage.note_anchor(TURN1)
    held.add(3)
    lineage.note_anchor(TURN2)
    held.add(5)
    assert lineage.superseded(3) and not lineage.superseded(5)
    # Turn 3's anchor is filed but its image not READY yet: nothing older is
    # given up for an image that may never exist.
    lineage.note_anchor(TURN3)
    assert not lineage.superseded(3) and not lineage.superseded(5)
    held.add(7)
    assert lineage.superseded(3) and lineage.superseded(5)
    assert not lineage.superseded(7)  # the latest is what the session needs


def test_a_shared_prefix_with_two_branches_keeps_both_tips_and_itself():
    held = {3}
    lineage = _lineage(held)
    lineage.note_anchor(TURN1)
    lineage.note_anchor(TURN2)
    held.add(5)
    assert lineage.superseded(3)
    # A second conversation forks off the same prefix.
    lineage.note_anchor([1, 2, 3, 8, 9])
    held.add(9)
    assert lineage.shared(3) and not lineage.superseded(3)
    assert not lineage.superseded(5) and not lineage.superseded(9)
    # Later turns of either branch keep the fork point shared.
    lineage.note_anchor([1, 2, 3, 4, 5, 6, 7])
    held.add(7)
    assert not lineage.superseded(3) and lineage.superseded(5)


def test_an_older_image_is_wanted_again_when_the_newest_is_gone():
    held = {3}
    lineage = _lineage(held)
    lineage.note_anchor(TURN1)
    lineage.note_anchor(TURN2)
    held.add(5)
    assert lineage.superseded(3)
    held.discard(5)  # evicted from HBM unsaved, or the tier lost it
    assert not lineage.superseded(3)


def test_boundaries_without_an_image_are_not_recorded_and_the_record_is_bounded():
    lineage = StateImageLineage(lambda h: False, cap=4)
    lineage.note_anchor([1, 2, 3])
    assert len(lineage) == 1  # only the anchor: 1 and 2 hold no image
    for i in range(10):
        lineage.note_anchor([100 + i, 200 + i])
    assert len(lineage) == 4 and lineage.anchors_noted == 11
    assert not lineage.superseded(3)  # dropped: looks unsuperseded (stored)
