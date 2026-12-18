# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The host's count of a scratch's filtered launches (`FilteredLaunchCount`):
each launch counts in the sync set of its count's parity and zeroes the
other, so the set flips once a launch, and claims its coarse units with its
count plus one, so no two launches share a tag and none is zero (an
unclaimed word's at first); a launch captured into a CUDA graph would replay
one set and tag forever, so a capture is refused and takes neither."""

import pytest
import torch

from atom.model_ops.spec_sampling.verify import pending_floor_queue


def test_each_launch_takes_the_set_the_last_one_zeroed_and_a_tag_of_its_own(
    monkeypatch,
):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    count = pending_floor_queue.FilteredLaunchCount()
    taken = [count.take() for _ in range(4)]
    assert [launch.sync_set for launch in taken] == [0, 1, 0, 1]
    assert [launch.launch_tag for launch in taken] == [1, 2, 3, 4]


def test_a_launch_under_graph_capture_is_refused(monkeypatch):
    count = pending_floor_queue.FilteredLaunchCount()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph"):
        count.take()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert count.take() == pending_floor_queue.FilteredLaunch(0, 1)
