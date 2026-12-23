# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``dp_sync`` utility commands: every DP engine runs one in the same round.

A command that runs a collective across the DP engines (a graph recording over the
model's collectives) deadlocks when each engine runs it whenever its own busy loop gets to
it: peers are in the loop's DP state all-reduce. With ``dp_sync`` the engine holds the
command in its one slot (`DPEngineCoreProc.hold_group_command`), the loop's own vote
carries ``(ready_id, -ready_id, expired)`` (`DPEngineCoreProc._sync_dp_state`), and when every
rank holds the same command all of them run it in that round. `CoreManager` sends one
such command at a time (``test_collective_rpc_dp.py``). The loop wiring is tested in
``test_dp_sync_interval.py``.
"""

import queue
import threading
from collections import deque
from types import SimpleNamespace

import torch
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.model_engine.engine_core import DPEngineCoreProc, EngineCore
from atom.model_engine.engine_utility import EngineUtilityHandler

NONE = (0, 0, 0)  # the vote of a rank that holds no command (ready_id = 0)


def _args(n, deadline=1e18):
    return {
        "dp_sync": True,
        "request_id": f"{n:x}".ljust(32, "0"),  # a uuid4 hex
        "deadline": deadline,
    }


def _id(n):
    """What the engines derive from the request id (`hold_group_command`)."""
    return int(_args(n)["request_id"][:15], 16)


def _has(n, expired=False):
    return (_id(n), -_id(n), _id(n) if expired else 0)


class _Rank:
    """One DP engine: the real `process_queue` and `_sync_dp_state`."""

    def __init__(self):
        engine = DPEngineCoreProc.__new__(DPEngineCoreProc)
        engine.label = "dp0"
        engine._shutting_down = False
        engine.dp_group = object()
        engine._dp_slot = None
        engine._dp_expired_ids = deque(maxlen=64)
        engine._has_pending_utility = True
        engine.output_queue = queue.Queue()
        engine.scheduler = SimpleNamespace(has_running_decode=lambda: False)
        self.engine = engine
        self.ran = []
        self.handler = EngineUtilityHandler(None, engine.output_queue, label="dp0")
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
        for head, neg_head, expired in peers:
            tensor[5] = max(int(tensor[5]), head)
            tensor[6] = max(int(tensor[6]), neg_head)
            tensor[7] = max(int(tensor[7]), expired)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    due = rank.engine._sync_dp_state(False, False, False)[3]
    return sent[0][5:], due


# ── what a rank does with the command ───────────────────────────────────────


def test_a_dp_sync_command_is_held_and_a_plain_one_runs_at_once():
    rank = _Rank()

    rank.receive(
        ("get_weight_sync_status", {"request_id": "p"}), ("recapture", _args(1))
    )

    assert rank.ran == [("get_weight_sync_status", "p")]
    assert rank.slot() == _id(1)


def test_an_engine_without_peers_runs_a_dp_sync_command_at_once():
    # Not a DP engine: the base class's hook takes no command out of the queue.
    rank = _Rank()
    rank.engine.hold_group_command = lambda cmd, args: EngineCore.hold_group_command(
        rank.engine, cmd, args
    )

    rank.receive(("recapture", _args(1)))

    assert rank.ran == [("recapture", _args(1)["request_id"])]
    assert rank.slot() is None


def test_a_late_copy_of_a_command_the_group_expired_is_answered_and_not_held():
    rank = _Rank()
    rank.engine._dp_expired_ids.append(_id(1))
    rank.engine._dp_expired_ids.append(_id(2))

    # Even when a later command (#2) has also expired, an earlier late copy (#1) is
    # still recognized: not held, not run, and answered as the ranks that held it did,
    # so the caller hears from every engine that nothing ran.
    rank.receive(("recapture", _args(1)))

    assert rank.slot() is None and rank.ran == []
    ((reply),) = rank.replies()
    assert (
        reply["request_id"] == _args(1)["request_id"]
        and "none of them ran it" in reply["error"]
    )


def test_a_new_command_takes_the_slot_of_one_its_caller_gave_up():
    rank = _Rank()

    rank.receive(("recapture", _args(1)), ("recapture", _args(2)))

    assert rank.slot() == _id(2)


# ── the vote ──────────────────────────────────────────────────────────────


def test_a_rank_with_no_command_votes_that_it_lacks_one_and_the_group_waits(
    monkeypatch,
):
    rank = _Rank()

    vote, due = _vote(rank, monkeypatch, peers=(_has(1),))

    assert vote == [0, 0, 0], "what this rank sent: ready_id = 0"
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
    assert vote == [_id(2), -_id(2), 0] and due


def test_a_command_expired_on_one_rank_is_failed_on_every_rank(monkeypatch):
    rank = _Rank()  # this rank's clock has not reached the deadline
    monkeypatch.setattr("time.time", lambda: 10.0)
    rank.receive(("recapture", _args(1, deadline=100.0)))

    # a peer found it expired (its clock is ahead): nobody runs it
    _, due = _vote(rank, monkeypatch, peers=(_has(1, expired=True),))

    assert not due and rank.slot() is None and rank.ran == []
    ((reply),) = rank.replies()
    assert (
        reply["request_id"] == _args(1)["request_id"]
        and "none of them ran it" in reply["error"]
    )
    assert _id(1) in rank.engine._dp_expired_ids, "its late copy is answered, not held"


def test_this_ranks_own_clock_only_proposes_the_expiry(monkeypatch):
    rank = _Rank()
    rank.receive(("recapture", _args(1, deadline=5.0)))
    monkeypatch.setattr("time.time", lambda: 6.0)

    # alone in the vote it proposes, and the reduced value decides, here the same
    vote, due = _vote(rank, monkeypatch)

    assert vote[2] == _id(1) and not due
    assert rank.replies()


def test_an_expiry_of_another_command_leaves_this_ranks_command_alone(monkeypatch):
    # A peer still holds the previous command, past its deadline; this rank already
    # holds the next one.
    rank = _Rank()
    rank.receive(("recapture", _args(2)))
    monkeypatch.setattr("time.time", lambda: 1.0)

    _, due = _vote(rank, monkeypatch, peers=(_has(1, expired=True),))

    assert not due and rank.slot() == _id(2) and rank.replies() == []
    assert _id(1) in rank.engine._dp_expired_ids


def test_a_group_that_is_shutting_down_runs_nothing():
    rank = _Rank()
    rank.receive(("recapture", _args(1)))
    rank.engine._shutting_down = True

    assert rank.engine._sync_dp_state(False, False, False) == (
        False,
        True,
        False,
        False,
    )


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
            if rank.engine._sync_dp_state(False, False, False)[3]:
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
    assert [rid for _, rid in log[0]] == [
        _args(1)["request_id"],
        _args(2)["request_id"],
    ]
    assert log[0][0][0] >= 5, "1 waits for rank 1's copy"


def test_hold_round_votes_not_ready_so_no_peer_starts_dp_sync_alone(monkeypatch):
    """Calling the real `DPEngineCoreProc.hold_round()` while a peer is in `busy_loop()`
    must vote `ready=False` (`ready_id=0`) so `command_due` stays False on every rank
    and the peer never enters cross-DP collectives alone."""
    dp = _Group(2)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t, op=None, group=None: dp.reduce(t)
    )
    monkeypatch.setattr(EngineCore, "hold_round", lambda self: None)
    r0, r1 = _Rank(), _Rank()
    r0.receive(("recapture", _args(1)))
    r1.receive(("recapture", _args(1)))
    due = {}

    def run_hold():
        r0.engine.hold_round()

    def run_loop():
        due[1] = r1.engine._sync_dp_state(False, False, False)[3]

    t0 = threading.Thread(target=run_hold)
    t1 = threading.Thread(target=run_loop)
    t0.start()
    t1.start()
    t0.join(10)
    t1.join(10)
    assert due == {1: False}
    assert r0.engine._dp_slot is not None and r1.engine._dp_slot is not None


def test_dp_sync_rejects_weight_updates_kv_changes_and_no_timeout():
    """`dp_sync=True` refuses weight updates and KV-changing commands, and needs a
    timeout to wait for the group within."""
    import pytest

    from atom.model_engine.engine_core_mgr import CoreManager

    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._weight_sync_context = SimpleNamespace(active=False)
    mgr._drain_lock = threading.Lock()
    mgr._group_command_lock = threading.Lock()

    with pytest.raises(ValueError, match="timeout above 0"):
        mgr.broadcast_utility_command_sync("recapture", timeout=0, dp_sync=True)
    with pytest.raises(ValueError, match="weight update"):
        mgr.broadcast_utility_command_sync("update_weights", dp_sync=True)
    with pytest.raises(ValueError, match="KV-changing"):
        mgr.broadcast_utility_command_sync("clear_kv_cache", dp_sync=True)
    with pytest.raises(ValueError, match="KV-changing"):
        mgr.broadcast_utility_command_sync(
            "release_memory", tags=["kv_cache"], dp_sync=True
        )


def test_dp_sync_lock_wait_honors_caller_timeout():
    """A second caller waiting on `_group_command_lock` fails with RuntimeError within its
    own timeout (distinct from an unanswered RPC TimeoutError) and async
    `broadcast_utility_command(..., dp_sync=True)` is refused even with crafted args."""
    import pytest

    from atom.model_engine.engine_core_mgr import CoreManager

    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._weight_sync_context = SimpleNamespace(active=False)
    mgr._weight_sync_dispatch_token = object()
    mgr._drain_lock = threading.Lock()
    mgr._group_command_lock = threading.Lock()
    with pytest.raises(ValueError, match="broadcast_utility_command_sync"):
        mgr.broadcast_utility_command(
            "recapture", dp_sync=True, request_id="1" * 32, deadline=1e18
        )
    mgr._group_command_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match="previous dp_sync"):
            mgr.broadcast_utility_command_sync("recapture", timeout=0.05, dp_sync=True)
    finally:
        mgr._group_command_lock.release()


def test_held_dp_sync_command_runs_through_dispatch_command_guards():
    """When `busy_loop` runs a held command via `dispatch_command`, per-command guards
    such as `_sync_refusal` still apply (none are bypassed by the slot)."""
    rank = _Rank()
    rank.receive(("recapture", _args(1)))
    _, cmd, args = rank.engine._dp_slot
    rank.engine._dp_slot = None
    rank.handler._sync_refusal = lambda c, a: "refused by guard"

    rank.handler.dispatch_command(cmd, args, rank.engine)

    assert rank.ran == []
    ((reply),) = rank.replies()
    assert reply["request_id"] == args["request_id"]
    assert "refused by guard" in reply["error"]


def test_a_lock_wait_that_used_up_the_timeout_sends_nothing(monkeypatch):
    """The lock is taken, but the wait for it spent the caller's timeout: a
    `RuntimeError` (nothing was sent), not the `TimeoutError` of an engine that was sent
    the command and did not answer."""
    import pytest

    from atom.model_engine import engine_core_mgr
    from atom.model_engine.engine_core_mgr import CoreManager

    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._weight_sync_context = SimpleNamespace(active=False)
    mgr._drain_lock = threading.Lock()
    mgr._group_command_lock = threading.Lock()
    sent = []
    mgr._broadcast_and_wait = lambda *a, **k: sent.append(a)
    # 100 s before the wait for the lock, 105 s from then on: the wait took the 5 s.
    # Not an iterator: `time.monotonic` is the process's, and whatever else reads it
    # during the test must not run out of values.
    before = [100.0]
    monkeypatch.setattr(
        engine_core_mgr.time, "monotonic", lambda: before.pop() if before else 105.0
    )

    with pytest.raises(RuntimeError, match="no timeout budget left"):
        mgr.broadcast_utility_command_sync("recapture", timeout=5.0, dp_sync=True)

    assert sent == [] and not mgr._group_command_lock.locked()
