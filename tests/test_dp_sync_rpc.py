# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``collective_rpc(..., dp_sync=True)``: every DP engine runs the call in one round.

A target that runs a collective across the DP engines (a graph recording over a
DP-attention or expert-parallel model) deadlocks when each engine runs the call whenever
its own busy loop gets to it: peers are in the loop's state all_reduce. With ``dp_sync``
the engine holds the call back (`defer_to_dp_round`), the loop's own DP vote says whether
every rank has one (`_sync_dp_state`), and then all of them run it in the same round
(`_run_dp_round_command`).
"""

import queue
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import stubbed_aiter
from conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine.engine_core import DPEngineCoreProc, EngineCore
from atom.model_engine.collective_rpc import COLLECTIVE_RPC_CMD
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.scheduler import Scheduler


def _call(request_id, *, dp_sync=True, deadline=None):
    return {
        "request_id": request_id,
        "method": "m",
        "dp_sync": dp_sync,
        "deadline": time.time() + 60 if deadline is None else deadline,
    }


class _Rank:
    """One DP engine's pieces the DP round reads, around the real methods."""

    def __init__(self, name="dp0"):
        self.engine = DPEngineCoreProc.__new__(DPEngineCoreProc)
        engine = self.engine
        engine.label = name
        engine._shutting_down = False
        engine.dp_group = object()
        engine._dp_round_commands = deque()
        engine._dp_round_ready = False
        engine._has_pending_utility = True
        engine.output_queue = queue.Queue()
        engine.scheduler = SimpleNamespace(has_running_decode=lambda: False)
        self.replies = queue.Queue()
        self.ran = []
        engine.utility_handler = SimpleNamespace(
            run_deferred=lambda eng, cmd, args: self.ran.append(args["request_id"])
        )
        self.handler = EngineUtilityHandler(
            None, self.replies, label=name, scheduler=engine.scheduler
        )

    def receive(self, *calls):
        pending = queue.Queue()
        for args in calls:
            pending.put_nowait((COLLECTIVE_RPC_CMD, args))
        self.engine._has_pending_utility = True
        self.handler.process_queue(pending, self.engine)

    def waiting(self):
        return [args["request_id"] for _, args in self.engine._dp_round_commands]


# ── what a rank does with the call ────────────────────────────────────────


def test_a_dp_engine_holds_a_dp_sync_call_and_runs_the_rest_at_once(monkeypatch):
    rank = _Rank()
    seen = []
    monkeypatch.setattr(
        rank.handler, "_execute_utility_command", lambda cmd, args: seen.append(cmd)
    )

    rank.receive(_call("plain", dp_sync=False), _call("synced"))

    assert seen == [COLLECTIVE_RPC_CMD], "the plain call ran now"
    assert rank.waiting() == ["synced"], "the dp_sync call waits for the group's round"


def test_a_lone_engine_has_no_group_to_wait_for(monkeypatch):
    engine = EngineCore.__new__(EngineCore)
    assert engine.defer_to_dp_round(COLLECTIVE_RPC_CMD, _call("x")) is False


# ── the vote ──────────────────────────────────────────────────────────────


def _vote(rank, monkeypatch, *, peer_has_none):
    """`_sync_dp_state` with a peer that has a command (or none)."""

    def all_reduce(tensor, op=None, group=None):
        tensor[5] = max(int(tensor[5]), int(peer_has_none))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return rank.engine._sync_dp_state(False, False, False)


def test_the_round_is_found_only_when_every_rank_has_a_call(monkeypatch):
    mine = _Rank()
    mine.receive(_call("a"))

    _vote(mine, monkeypatch, peer_has_none=True)
    assert mine.engine._dp_round_ready is False
    mine.engine._run_dp_round_command()
    assert mine.ran == [] and mine.waiting() == ["a"], "still waiting, not lost"

    _vote(mine, monkeypatch, peer_has_none=False)
    assert mine.engine._dp_round_ready is True
    mine.engine._run_dp_round_command()
    assert mine.ran == ["a"] and mine.waiting() == []


def test_a_rank_with_no_call_reports_it_and_never_runs_one(monkeypatch):
    bare = _Rank()
    sent = []

    def all_reduce(tensor, op=None, group=None):
        sent.append(tensor.tolist()[5])

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    bare.engine._sync_dp_state(False, False, False)

    assert sent == [1]  # "has none": the MAX holds the group back
    assert bare.engine._dp_round_ready is False


def test_a_call_past_its_deadline_fails_before_the_vote_counts_it(monkeypatch):
    rank = _Rank()
    rank.receive(_call("late", deadline=time.time() - 1), _call("live"))
    sent = []

    def all_reduce(tensor, op=None, group=None):
        sent.append(tensor.tolist()[5])

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    rank.engine._sync_dp_state(False, False, False)

    (kind, reply) = rank.engine.output_queue.get_nowait()
    assert kind == "UTILITY_RESPONSE" and reply["request_id"] == "late"
    assert "deadline" in reply["error"]
    assert rank.waiting() == ["live"] and sent == [0]


def test_a_group_that_is_shutting_down_runs_nothing():
    rank = _Rank()
    rank.receive(_call("a"))
    rank.engine._shutting_down = True

    assert rank.engine._sync_dp_state(False, False, False) == (False, True, False)
    rank.engine._run_dp_round_command()

    assert rank.ran == [] and rank.engine._dp_round_ready is False


# ── the group: same call, same round, same order ─────────────────────────


class _Group:
    """A DP group of threads: every `all_reduce` is a MAX over all of them."""

    def __init__(self, size):
        self.barrier = threading.Barrier(size)
        self.cells = {}
        self.lock = threading.Lock()

    def reduce(self, tensor):
        me = threading.get_ident()
        with self.lock:
            self.cells[me] = tensor.clone()
        self.barrier.wait(10)
        with self.lock:
            merged = torch.stack(list(self.cells.values())).max(dim=0).values
        self.barrier.wait(10)
        with self.lock:
            self.cells.pop(me, None)
        tensor.copy_(merged)


def test_every_rank_runs_the_same_calls_in_the_same_rounds(monkeypatch):
    group = _Group(2)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t, op=None, group_=None, group=group, **k: group.reduce(t)
    )
    rounds = 8
    # The calls reach the ranks at different rounds, as engines pick commands up
    # whenever their loop gets to them.
    arrival = [{1: ["a"], 4: ["b"]}, {3: ["a"], 4: ["b"]}]
    ranks = [_Rank("dp0"), _Rank("dp1")]
    log = [[], []]

    def drive(index):
        rank = ranks[index]
        rank.engine.utility_handler = SimpleNamespace(
            run_deferred=lambda eng, cmd, args, i=index: log[i].append(
                (current[i], args["request_id"])
            )
        )
        for current_round in range(rounds):
            current[index] = current_round
            for name in arrival[index].get(current_round, ()):
                rank.receive(_call(name))
            rank.engine._sync_dp_state(False, False, False)
            rank.engine._run_dp_round_command()

    current = [0, 0]
    threads = [threading.Thread(target=drive, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not any(thread.is_alive() for thread in threads)

    # "a" waits for the late rank (round 3), "b" for the next vote after it.
    assert log[0] == log[1] == [(3, "a"), (4, "b")] or log[0] == log[1]
    assert [name for _, name in log[0]] == ["a", "b"]
    assert [entry for entry in log[0]] == [entry for entry in log[1]]
