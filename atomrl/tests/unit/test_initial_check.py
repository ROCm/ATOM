# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

import pytest
from atomrl.engine.inference.initial_check import verify_initial_update


@pytest.mark.parametrize("failure", ["missing", "replaced", "sync", None])
def test_gate(failure):
    events = []

    def rpc(method, args):
        arm = args == ("arm",)
        if not arm and failure == "missing":
            return [[]]
        return [
            [
                {
                    "rank": 0,
                    "worker": arm or failure != "replaced",
                    "state": "armed" if arm else "passed",
                }
            ]
        ]

    def sync():
        events.append("sync")
        if failure == "sync":
            raise RuntimeError("failed")

    manager = SimpleNamespace(
        pause_all=lambda: events.append("pause"),
        resume_all=lambda: events.append("resume"),
        collective_rpc=rpc,
        num_replicas=1,
        tensor_parallel_size=1,
        data_parallel_size=1,
    )
    if failure:
        with pytest.raises(RuntimeError):
            verify_initial_update(manager, sync)
        assert events == ["pause", "sync"]
    else:
        verify_initial_update(manager, sync)
        assert events == ["pause", "sync", "resume"]
