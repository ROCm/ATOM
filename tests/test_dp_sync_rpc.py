# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``dp_sync`` utility commands: every DP engine runs one in the same round.

A command that runs a collective across the DP engines (a graph recording over the
model's collectives) deadlocks when each engine runs it whenever its own busy loop gets to
it: peers are in the loop's DP state all-reduce. With ``dp_sync`` the engine holds the
command in its one slot (`EngineUtilityHandler.process_queue`), the loop's own vote
carries ``(lacks, id, -id, expired)`` (`DPEngineCoreProc._sync_dp_state`), and when every
rank holds the same command all of them run it in that round. `CoreManager` sends one
such command at a time (``test_collective_rpc_dp.py``). The loop wiring is tested in
``test_dp_sync_interval.py``.
"""

import queue
import threading
from types import SimpleNamespace

import torch
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.model_engine.engine_core import DPEngineCoreProc
from atom.model_engine.engine_utility import EngineUtilityHandler

NONE = (1, 0, 0, 0)  # the vote of a rank that holds no command


def _args(n, deadline=1e18):
    return {
        "dp_sync": True,
        "request_id": f"{n:x}".ljust(32, "0"),  # a uuid4 hex
        "deadline": deadline,
    }


def _id(n):
    """What the engines derive from the request id (`process_queue`)."""
    return int(_args(n)["request_id"][:15], 16)


def _has(n, expired=False):
    return (0, _id(n), -_id(n), _id(n) if expired else 0)


class _Rank:
    """One DP engine: the real `process_queue` and `_sync_dp_state`."""

    def __init__(self):
        engine = DPEngineCoreProc.__new__(DPEngineCoreProc)
        engine.label = "dp0"
        engine._shutting_down = False
        engine.dp_group = object()
        engine._dp_slot = None
        engine._dp_command_due = False
        engine._dp_expired_id = 0
        engine._has_pending_utility = True
        engine.output_queue = queue.Queue()
        engine.scheduler = SimpleNamespace(has_running_decode=lambda: False)
        self.engine = engine
        self.ran = []
        self.handler = EngineUtilityHandler(None, queue.Queue(), label="dp0")
        self.handler._execute_utility_command = lambda cmd, args: self.ran.append(
            (cmd, args["request_id"])
        )
        engine.utility_handler = self.handler

    def receive(self, *commands):
        pending = queue.Queue()
        for command in commands:
            pending.put_nowait(command)
        self.engine._has_pending_utility = True
        self.handler.process_queue(pending, self.engine)

    def slot(self):
        slot = self.engine._dp_slot
        return slot and slot[0]

    def replies(self):
        out = []
        while not self.engine.output_queue.empty():
            out.append(self.engine.output_queue.get_nowait()[1])
        return out


def _vote(rank, monkeypatch, peers=(NONE,)):
    """`_sync_dp_state` against peers that vote ``peers`` (a MAX over everyone)."""
    sent = []

    def all_reduce(tensor, op=None, group=None):
        sent.append(tensor.tolist())
        for lacks, head, neg_head, expired in peers:
            tensor[5] = max(int(tensor[5]), lacks)
            tensor[6] = max(int(tensor[6]), head)
            tensor[7] = max(int(tensor[7]), neg_head)
            tensor[8] = max(int(tensor[8]), expired)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    rank.engine._sync_dp_state(False, False, False)
    return sent[0][5:], rank.engine._dp_command_due


# ── what a rank does with the command ───────────────────────────────────────


def test_a_dp_sync_command_is_held_and_a_plain_one_runs_at_once():
    rank = _Rank()

    rank.receive(("get_weight_sync_status", {"request_id": "p"}), ("recapture", _args(1)))

    assert rank.ran == [("get_weight_sync_status", "p")]
    assert rank.slot() == _id(1)


def test_an_engine_without_a_dp_group_runs_a_dp_sync_command_at_once():
    rank = _Rank()
    rank.engine.dp_group = None

    rank.receive(("recapture", _args(1)))

    assert rank.ran == [("recapture", _args(1)["request_id"])]
    assert rank.slot() is None


def test_a_late_copy_of_a_command_the_group_expired_is_dropped():
    rank = _Rank()
    rank.engine._dp_expired_id = _id(1)

    rank.receive(("recapture", _args(1)))

    assert rank.slot() is None and rank.ran == [] and rank.replies() == []


def test_a_new_command_takes_the_slot_of_one_its_caller_gave_up():
    rank = _Rank()

    rank.receive(("recapture", _args(1)), ("recapture", _args(2)))

    assert rank.slot() == _id(2)


# ── the vote ──────────────────────────────────────────────────────────────


def test_a_rank_with_no_command_votes_that_it_lacks_one_and_the_group_waits(monkeypatch):
    rank = _Rank()

    vote, due = _vote(rank, monkeypatch, peers=(_has(1),))

    assert vote == [1, 0, 0, 0], "what this rank sent: it lacks a command"
    assert not due


def test_the_command_runs_only_where_every_rank_holds_the_same_one(monkeypatch):
    rank = _Rank()
    rank.receive(("recapture", _args(2)))

    # a peer holds none: wait
    assert _vote(rank, monkeypatch, peers=(NONE, _has(2)))[1] is False
    # a peer holds another command: not the same, wait
    assert _vote(rank, monkeypatch, peers=(_has(1), _has(2)))[1] is False
    assert rank.slot() == _id(2), "nothing is lost while waiting"
    # all hold it
    vote, due = _vote(rank, monkeypatch, peers=(_has(2), _has(2)))
    assert vote == [0, _id(2), -_id(2), 0] and due


def test_a_command_expired_on_one_rank_is_failed_on_every_rank(monkeypatch):
    rank = _Rank()  # this rank's clock has not reached the deadline
    monkeypatch.setattr("time.time", lambda: 10.0)
    rank.receive(("recapture", _args(1, deadline=100.0)))

    # a peer found it expired (its clock is ahead): nobody runs it
    _, due = _vote(rank, monkeypatch, peers=(_has(1, expired=True),))

    assert not due and rank.slot() is None and rank.ran == []
    ((reply),) = rank.replies()
    assert reply["request_id"] == _args(1)["request_id"] and "none of them ran it" in reply["error"]
    assert rank.engine._dp_expired_id == _id(1), "its late copy is dropped"


def test_this_ranks_own_clock_only_proposes_the_expiry(monkeypatch):
    rank = _Rank()
    rank.receive(("recapture", _args(1, deadline=5.0)))
    monkeypatch.setattr("time.time", lambda: 6.0)

    # alone in the vote it proposes, and the reduced value decides, here the same
    vote, due = _vote(rank, monkeypatch)

    assert vote[3] == _id(1) and not due
    assert rank.replies()


def test_an_expiry_of_another_command_leaves_this_ranks_command_alone(monkeypatch):
    # A peer still holds the previous command, past its deadline; this rank already
    # holds the next one.
    rank = _Rank()
    rank.receive(("recapture", _args(2)))
    monkeypatch.setattr("time.time", lambda: 1.0)

    _, due = _vote(rank, monkeypatch, peers=(_has(1, expired=True),))

    assert not due and rank.slot() == _id(2) and rank.replies() == []
    assert rank.engine._dp_expired_id == _id(1)


def test_a_group_that_is_shutting_down_runs_nothing():
    rank = _Rank()
    rank.receive(("recapture", _args(1)))
    rank.engine._shutting_down = True
    rank.engine._dp_command_due = True

    assert rank.engine._sync_dp_state(False, False, False) == (False, True, False)
    assert not rank.engine._dp_command_due


# ── the group: same command, same round ────────────────────────────────────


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


def test_every_rank_runs_each_command_in_the_same_round(monkeypatch):
    dp = _Group(2)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t, op=None, group=None: dp.reduce(t)
    )
    # One command after the other (the manager sends one at a time); a rank gets each
    # at its own time.
    arrival = [{1: 1, 7: 2}, {5: 1, 6: 2}]
    ranks = [_Rank(), _Rank()]
    log = [[], []]
    current = [0, 0]

    def drive(i):
        rank = ranks[i]
        rank.handler._execute_utility_command = lambda cmd, args: log[i].append(
            (current[i], args["request_id"])
        )
        for tick in range(12):
            current[i] = tick
            if tick in arrival[i]:
                rank.receive(("recapture", _args(arrival[i][tick])))
            rank.engine._sync_dp_state(False, False, False)
            if rank.engine._dp_command_due:
                _, cmd, args = rank.engine._dp_slot
                rank.engine._dp_slot = None
                rank.handler._execute_utility_command(cmd, args)

    threads = [threading.Thread(target=drive, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not any(thread.is_alive() for thread in threads)

    assert log[0] == log[1]
    assert [rid for _, rid in log[0]] == [_args(1)["request_id"], _args(2)["request_id"]]
    assert log[0][0][0] >= 5, "1 waits for rank 1's copy"
