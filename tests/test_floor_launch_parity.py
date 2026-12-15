# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The host's sync-set parity of the filtered renorm launch (`LaunchParity`):
each launch counts in the set it takes and zeroes the other, so the bit flips
once a launch, and a launch captured into a CUDA graph would replay one set
forever, so a capture is refused."""

import pytest
import torch

hand_off = pytest.importorskip(
    "atom.model_ops.spec_sampling.verify.pending_floor_queue"
)


def test_each_launch_takes_the_set_the_last_one_zeroed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    parity = hand_off.LaunchParity()
    taken = []
    for _ in range(4):
        assert parity.next == (taken[-1] ^ 1 if taken else 0)
        taken.append(parity.take())
    assert taken == [0, 1, 0, 1]


def test_a_launch_under_graph_capture_is_refused(monkeypatch):
    parity = hand_off.LaunchParity()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph"):
        parity.take()
    assert parity.next == 0
