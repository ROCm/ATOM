# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A bucket sender owns the sync it starts and aborts it if iteration fails."""

from contextlib import nullcontext

import pytest
import torch

from atom.rollout.weight_sync import load_weights_via_ipc_tensors, load_weights_via_shm


class _CoreManager:
    def __init__(self):
        self.calls = []
        self.abort_claimed = False

    def broadcast_utility_command_sync(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        return [{"cmd": cmd, "result": True}]

    def broadcast_utility_command(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))

    def weight_sync_session(self):
        return nullcontext()

    def claim_weight_sync_abort(self):
        if self.abort_claimed:
            return False
        self.abort_claimed = True
        return True


def test_a_sender_that_stops_after_a_nonfinal_bucket_aborts_the_sync():
    mgr = _CoreManager()

    def weights():
        # The second tensor flushes the first 1 MiB bucket; the failure then
        # abandons a sync workers have already started.
        yield "a", torch.zeros(700_000, dtype=torch.uint8)
        yield "b", torch.zeros(700_000, dtype=torch.uint8)
        raise RuntimeError("trainer stopped")

    with pytest.raises(RuntimeError, match="trainer stopped"):
        load_weights_via_shm(mgr, weights(), bucket_size_mb=1)

    assert [cmd for cmd, _ in mgr.calls] == [
        "update_weights_shm",
        "discard_failed_weight_sync",
    ]
    assert mgr.calls[0][1]["is_last"] is False
    assert "abandoned" in mgr.calls[1][1]["error"]


def test_a_sender_that_never_sent_a_bucket_has_nothing_to_abort():
    mgr = _CoreManager()

    def weights():
        raise RuntimeError("trainer stopped before first tensor")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="before first tensor"):
        load_weights_via_shm(mgr, weights(), bucket_size_mb=1)

    assert mgr.calls == []


class _CountingCoreManager(_CoreManager):
    """Each runner writes the tensors its GPU was sent."""

    def broadcast_utility_command_sync(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        handles = kwargs.get("handles") or {}
        return [{"cmd": cmd, "result": len(next(iter(handles.values()), ()))}]


def test_each_round_of_tensors_is_applied_before_the_next_is_taken():
    """The sender frees or reuses a round's tensors once it is asked for the
    next; a final empty round completes the sync."""
    mgr = _CountingCoreManager()

    def rounds():
        for i in range(2):
            assert len(mgr.calls) == i
            yield {"gpu0": [(f"w{i}", "h0")], "gpu1": [(f"w{i}", "h1")]}

    assert load_weights_via_ipc_tensors(mgr, rounds()) == 2
    assert [(cmd, kw["is_last"], kw["handles"]) for cmd, kw in mgr.calls] == [
        (
            "update_weights_ipc_tensors",
            False,
            {"gpu0": [("w0", "h0")], "gpu1": [("w0", "h1")]},
        ),
        (
            "update_weights_ipc_tensors",
            False,
            {"gpu0": [("w1", "h0")], "gpu1": [("w1", "h1")]},
        ),
        ("update_weights_ipc_tensors", True, {}),
    ]


def test_an_ipc_tensor_sender_that_stops_after_a_round_aborts_the_sync():
    mgr = _CountingCoreManager()

    def rounds():
        yield {"gpu0": [("w", "h")]}
        raise RuntimeError("trainer stopped")

    with pytest.raises(RuntimeError, match="trainer stopped"):
        load_weights_via_ipc_tensors(mgr, rounds())

    assert [cmd for cmd, _ in mgr.calls] == [
        "update_weights_ipc_tensors",
        "discard_failed_weight_sync",
    ]
    assert "abandoned" in mgr.calls[1][1]["error"]
