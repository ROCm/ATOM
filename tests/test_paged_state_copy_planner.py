# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Cutting one segmented byte stream against another, and issuing the result.

The plan is addressless on purpose (`SegmentedCopyPlan`), so these tests are in
two halves: that the cut lands where it should, and that feeding it a pair of
base-address vectors reconstitutes the copy those cuts describe — including
backwards, which is what a restore is. The descriptor kernel issuing a plan
is tested in ``tests/gpu/test_paged_state_copy_planner.py``.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_engine.page_unit_checkpoint import checkpoint_step_buffers
from atom.model_ops.attentions.pool_layout.paged_state_copy import (
    DescriptorStaging,
    plan_segmented_copy,
)


def describe(plan, src_bases, dst_bases, forward=True):
    """The plan at concrete addresses, as `(src, dst, length)` triples."""
    out = np.empty((plan.num_spans, 3), dtype=np.int64)
    plan.write_descriptor(
        out,
        np.array([src_bases], dtype=np.int64),
        np.array([dst_bases], dtype=np.int64),
        forward=forward,
    )
    return [tuple(int(x) for x in row) for row in out]


def test_segmented_stream_intersection_preserves_wire_order():
    plan = plan_segmented_copy([5, 7], [3, 4, 5], total_bytes=12)

    assert describe(plan, [1000, 2000], [3000, 4000, 5000]) == [
        (1000, 3000, 3),
        (1003, 4000, 2),
        (2000, 4002, 2),
        (2002, 5000, 5),
    ]


def test_a_reversed_descriptor_is_the_same_cut_the_other_way():
    """A restore reuses its store's plan, so the two must mirror exactly."""
    plan = plan_segmented_copy([5, 7], [3, 4, 5], total_bytes=12)

    forward = describe(plan, [1000, 2000], [3000, 4000, 5000])
    backward = describe(plan, [1000, 2000], [3000, 4000, 5000], forward=False)

    assert backward == [(dst, src, n) for src, dst, n in forward]


def test_the_plan_does_not_depend_on_the_addresses():
    """The same cut at two sets of bases differs by exactly the bases.

    Asserting only that the *unchanged* columns stayed put would pass for a
    `write_descriptor` that ignored `src_bases` altogether, so the moved
    column is checked against the delta rather than merely for inequality.
    """
    plan = plan_segmented_copy([5, 7], [3, 4, 5], total_bytes=12)
    delta = 999_000

    here = describe(plan, [1000, 2000], [3000, 4000, 5000])
    moved = describe(plan, [1000 + delta, 2000], [3000, 4000, 5000])

    assert [n for _, _, n in here] == [n for _, _, n in moved]
    assert [d for _, d, _ in here] == [d for _, d, _ in moved]
    # Only spans out of source segment 0 move, and each by exactly `delta`.
    assert [s for s, _, _ in moved] == [
        src + (delta if seg == 0 else 0)
        for (src, _, _), seg in zip(here, plan.src_seg, strict=True)
    ]


def test_partial_tail_stops_before_unused_unit_capacity():
    plan = plan_segmented_copy([13], [5, 5, 5], total_bytes=13)
    spans = describe(plan, [1000], [2000, 3000, 4000])

    assert sum(n for _, _, n in spans) == 13
    assert spans[-1][1] == 4000
    assert spans[-1][2] == 3


def test_the_tiling_covers_every_span_exactly_once():
    """The grid is one program per tile, so the tiling is the copy's extent."""
    plan = plan_segmented_copy([13], [5, 5, 5], total_bytes=13)

    assert plan.num_spans == 3
    # Each of the three spans is under one tile, so one tile each, all at
    # offset zero inside their span.
    assert plan.num_tiles == 3
    assert list(plan.span_of_tile) == [0, 1, 2]
    assert list(plan.tile_start) == [0, 0, 0]


def test_a_long_span_is_cut_into_consecutive_tiles():
    plan = plan_segmented_copy([10_000], [10_000], total_bytes=10_000)

    assert plan.num_spans == 1
    assert plan.num_tiles == 3  # 4096 + 4096 + 1808
    assert list(plan.span_of_tile) == [0, 0, 0]
    assert list(plan.tile_start) == [0, 4096, 8192]


def test_the_tiling_reaches_the_end_of_every_span():
    """Nothing is dropped off a span's tail, whatever the sizes are."""
    plan = plan_segmented_copy([9_000, 300, 20_000], [29_300], total_bytes=29_300)

    covered = {}
    for span, start in zip(plan.span_of_tile, plan.tile_start, strict=True):
        covered.setdefault(int(span), []).append(int(start))
    for span, starts in covered.items():
        assert starts == list(range(0, int(plan.length[span]), 4096))


@pytest.mark.parametrize(
    "src, dst, total, message",
    [
        ([5], [5], -1, "non-negative"),
        ([3], [5], 5, "source segmented stream is shorter"),
        ([5], [3], 5, "destination segmented stream is shorter"),
        ([5, 0], [5], 5, "cannot contain empty segments"),
    ],
)
def test_an_impossible_copy_is_refused(src, dst, total, message):
    with pytest.raises(ValueError, match=message):
        plan_segmented_copy(src, dst, total)


def test_a_batch_describes_each_copy_the_way_one_call_would():
    """The vectorised fill has to be indistinguishable from a loop.

    `write_descriptor` fills every copy in one pass because doing it per copy
    was a quarter of the whole copy path. That is only allowed to be faster,
    so the batch is checked against the copies written one at a time -- an
    axis dropped or an offset broadcast the wrong way would otherwise be a
    descriptor full of plausible addresses.
    """
    plan = plan_segmented_copy([5, 7], [3, 4, 5], total_bytes=12)
    src_bases = np.array([[1000, 2000], [1100, 2100], [1200, 2200]], dtype=np.int64)
    dst_bases = np.array(
        [[7000, 8000, 9000], [7100, 8100, 9100], [7200, 8200, 9200]], dtype=np.int64
    )

    for forward in (True, False):
        batched = np.empty((3 * plan.num_spans, 3), dtype=np.int64)
        plan.write_descriptor(batched, src_bases, dst_bases, forward=forward)

        one_at_a_time = np.empty_like(batched)
        for i in range(3):
            plan.write_descriptor(
                one_at_a_time[i * plan.num_spans : (i + 1) * plan.num_spans],
                src_bases[i : i + 1],
                dst_bases[i : i + 1],
                forward=forward,
            )

        assert np.array_equal(batched, one_at_a_time), f"forward={forward}"


def test_a_zero_byte_copy_is_an_empty_plan_not_a_broadcast_error():
    """0 is a legal `total_bytes` by this function's own contract.

    It validates negatives and empty segments, so a caller reads 0 as allowed
    -- and the tiling used to build its exclusive prefix sum by prepending a
    zero, which has no answer when there are no spans and failed to broadcast
    instead. An empty plan is the answer; `launch_copy_descriptor` returns on
    a zero-row descriptor before it can divide by `num_spans`.
    """
    plan = plan_segmented_copy([5], [5], total_bytes=0)

    assert plan.num_spans == 0
    assert plan.num_tiles == 0


def test_bases_that_do_not_cover_every_copy_are_refused():
    """Numpy would broadcast them, and every copy would go to image zero.

    Verified before the guard: a one-row `dst_bases` against three copies
    produced three identical destination rows -- three GPU copies into the
    same image, no exception, two images left holding stale bytes their
    checkpoint records still claim. This is where host arithmetic becomes a
    raw pointer, so it is where the shape is checked.
    """
    plan = plan_segmented_copy([5, 7], [3, 4, 5], total_bytes=12)
    out = np.empty((3 * plan.num_spans, 3), dtype=np.int64)
    three = np.zeros((3, 2), dtype=np.int64)

    with pytest.raises(ValueError, match="one row of bases per copy"):
        plan.write_descriptor(out, three, np.zeros((1, 3), dtype=np.int64))

    with pytest.raises(ValueError, match="must be"):
        plan.write_descriptor(
            np.empty((2, 3), dtype=np.int64), three, np.zeros((3, 3), dtype=np.int64)
        )


def test_a_flat_dst_bases_is_refused_by_this_guard_not_by_numpy():
    """Both sides are asked the same way, down to the rank.

    A guard that checked only the leading axis of `dst_bases` accepted a 1-D
    one -- three entries, three copies, the shapes agree -- and it then failed
    two lines later inside `dst_bases[:, dst_seg]`, raising an index error
    about an array the caller never passed. Same rejection, unreadable reason.
    """
    plan = plan_segmented_copy([5, 7], [3, 4, 5], total_bytes=12)
    out = np.empty((3 * plan.num_spans, 3), dtype=np.int64)
    three = np.zeros((3, 2), dtype=np.int64)

    with pytest.raises(ValueError, match="one row of bases per copy"):
        plan.write_descriptor(out, three, np.zeros(3, dtype=np.int64))


def test_descriptor_slots_have_independent_staging():
    """Slot 0 is the step's; an out-of-band restore's slot never shares it."""
    staging = DescriptorStaging(3, "cpu")
    staging.rows(0)[0, 0] = 7
    assert staging.rows(0)[0, 0] == 7
    assert staging.rows(1)[0, 0] == 0
    assert staging.rows(1).shape == (3, 3)
    staging.rows(1)[:2] = 5
    assert staging.upload(1, 2).tolist() == [[5, 5, 5], [5, 5, 5]]
    with pytest.raises(ValueError, match="non-negative"):
        staging.rows(-1)


def _fenced_staging(step_buffers):
    """A staging on the CPU whose uploads leave a trace: (what, buffer)."""
    log = []

    class Event:
        def __init__(self, key):
            self.key = key

        def record(self):
            log.append(("record", self.key))

        def synchronize(self):
            log.append(("synchronize", self.key))

    staging = DescriptorStaging(2, "cpu", step_buffers=step_buffers)
    staging.reserve((0, 1))
    for key, (host, device, _) in staging._slots.items():
        staging._slots[key] = (host, device, Event(key))
    return staging, log


def test_steps_take_their_buffers_in_turn():
    """With two buffers a step's rows wait for the step before the last, not for
    the last one, whose descriptor stays as it was; other slots keep their own."""
    staging, log = _fenced_staging(2)
    assert sorted(staging._slots) == [-1, 0, 1]
    staging.rows()[:] = 1
    first = staging.upload(0, 2)
    staging.rows()[:] = 2
    second = staging.upload(0, 2)
    staging.rows(1)[:] = 9
    staging.upload(1, 1)
    assert log == [("record", 0), ("record", -1), ("record", 1)]
    assert first.tolist() == [[1] * 3] * 2 and second.tolist() == [[2] * 3] * 2
    staging.rows()[:] = 3
    assert staging.rows()[0, 0] == 3  # the same buffer until it is uploaded
    assert log[3:] == [("synchronize", 0)]
    staging.upload(0, 1)
    staging.rows()
    assert log[4:] == [("record", 0), ("synchronize", -1)]


def test_one_step_buffer_waits_for_the_step_before():
    staging, log = _fenced_staging(1)
    for _ in range(2):
        staging.rows()
        staging.upload(0, 1)
    assert log == [("record", 0), ("synchronize", 0), ("record", 0)]
    with pytest.raises(ValueError, match="step_buffers"):
        DescriptorStaging(2, "cpu", step_buffers=0)


@pytest.mark.parametrize(
    ("stages", "value", "buffers"),
    [(8, None, 1), (8, "2", 2), (1, "2", 1)],
)
def test_step_buffers_are_for_pipeline_stages(monkeypatch, stages, value, buffers):
    if value is None:
        monkeypatch.delenv("ATOM_PP_STATE_COPY_BUFFERS", raising=False)
    else:
        monkeypatch.setenv("ATOM_PP_STATE_COPY_BUFFERS", value)
    config = SimpleNamespace(pipeline_parallel_size=stages)
    assert checkpoint_step_buffers(config) == buffers


def test_descriptor_staging_waits_for_its_last_upload_before_reuse(monkeypatch):
    """A pinned host buffer is rewritten only after the H2D that read it ran."""
    events = []

    class Event:
        def __init__(self):
            self.log = []
            events.append(self)

        def record(self):
            self.log.append("record")

        def synchronize(self):
            self.log.append("synchronize")

    staging = DescriptorStaging(2, "cpu")
    host = torch.zeros(2, 3, dtype=torch.int64)
    staging._slots[4] = (host, torch.zeros_like(host), Event())
    staging.rows(4)
    staging.upload(4, 1)
    staging.rows(4)
    staging.rows(4)
    assert events[0].log == ["record", "synchronize"]
