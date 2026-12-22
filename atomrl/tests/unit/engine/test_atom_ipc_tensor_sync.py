# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Feeding ATOM's round-by-round IPC weight load from one call per round."""

import pytest
from atomrl.engine.inference.atom_ipc_tensor_sync import IpcTensorSync


class CoreMgr:
    def __init__(self):
        self.sessions = 0

    def weight_sync_session(self):
        mgr = self

        class Session:
            def __enter__(self):
                mgr.sessions += 1

            def __exit__(self, *exc):
                return False

        return Session()


def test_each_push_returns_once_its_round_is_written_and_finish_completes_the_sync():
    written = []

    def load(core_mgr, rounds):
        written.extend(rounds)  # ATOM writes each round before it asks for the next
        written.append("final empty round")
        return 3 * len(written)

    mgr = CoreMgr()
    sync = IpcTensorSync(mgr, load=load)
    sync.push({"gpu0": ["a"]})
    assert written == [{"gpu0": ["a"]}]
    sync.push({"gpu1": ["b"]})
    assert written == [{"gpu0": ["a"]}, {"gpu1": ["b"]}]
    assert sync.finish() == 9
    assert written[-1] == "final empty round" and mgr.sessions == 1


def test_a_round_that_fails_raises_in_push():
    def load(core_mgr, rounds):
        for handles in rounds:
            if handles == "bad":
                raise ValueError("runner refused")
        return 0

    sync = IpcTensorSync(CoreMgr(), load=load)
    sync.push("ok")
    with pytest.raises(RuntimeError, match="weight sync failed") as err:
        sync.push("bad")
    assert isinstance(err.value.__cause__, ValueError)


def test_abort_stops_the_load_part_way():
    seen = []

    def load(core_mgr, rounds):
        try:
            seen.extend(rounds)
        except RuntimeError as e:
            seen.append(str(e))
            raise
        return 0

    sync = IpcTensorSync(CoreMgr(), load=load)
    sync.push("first")
    sync.abort()
    assert seen == ["first", "the trainer aborted this weight sync"]
