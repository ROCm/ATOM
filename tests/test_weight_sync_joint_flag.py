# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The joint-publication flag must reach every policy bucket the engine sees."""

from contextlib import nullcontext

import pytest
import torch

from atom.rollout.weight_sync import load_weights_via_shm


class _CoreManager:
    def __init__(self):
        self.calls = []

    def broadcast_utility_command_sync(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        return [{"cmd": cmd, "result": True}]

    def broadcast_utility_command(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))

    def weight_sync_session(self):
        return nullcontext()

    def claim_weight_sync_abort(self):
        return True


def _weights():
    # Two 1 MiB buckets.
    yield "a", torch.zeros(700_000, dtype=torch.uint8)
    yield "b", torch.zeros(700_000, dtype=torch.uint8)


def _update_calls(mgr):
    return [kwargs for cmd, kwargs in mgr.calls if cmd == "update_weights_shm"]


def test_every_policy_bucket_carries_the_joint_flag_when_requested():
    mgr = _CoreManager()

    load_weights_via_shm(mgr, _weights(), bucket_size_mb=1, joint_draft_pending=True)

    buckets = _update_calls(mgr)
    assert len(buckets) >= 2
    assert all(bucket["joint_draft_pending"] is True for bucket in buckets)


@pytest.mark.parametrize("kwargs", [{}, {"joint_draft_pending": False}])
def test_buckets_carry_no_joint_flag_by_default(kwargs):
    mgr = _CoreManager()

    load_weights_via_shm(mgr, _weights(), bucket_size_mb=1, **kwargs)

    assert all("joint_draft_pending" not in bucket for bucket in _update_calls(mgr))
