# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``dp_sync`` utility commands: every DP engine runs one in the same round.

A command that runs a collective across the DP engines (the wake: a barrier over the
world, a graph recording over the model's collectives) deadlocks when each engine runs
it whenever its own busy loop gets to it: peers are in the loop's DP state all-reduce.
With ``dp_sync`` the engine holds the command back (`defer_to_dp_round`), the loop's
own vote carries each rank's oldest sequence number (`_dp_round_head_vote`), and when
every rank has the same one all of them run it in that round (`_settle_dp_round`,
`_run_dp_round`). The loop wiring is tested in ``test_dp_sync_interval.py``.
"""

import queue
import threading
from types import SimpleNamespace

import torch
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.model_engine.engine_core import DPEngineCoreProc, EngineCore
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.rollout.async_engine import AsyncLLMEngine

NEUTRAL = (1, 0, -(1 << 62), 0)  # the vote of a rank that has no command


def _args(seq, deadline=1e18):
    return {
        "dp_sync": True,
        "dp_seq": seq,
        "request_id": f"r{seq}",
        "deadline": deadline,
    }


class _Rank:
    """One DP engine around the real DP-round methods."""

    def __init__(self):
        engine = DPEngineCoreProc.__new__(DPEngineCoreProc)
        engine.label = "dp0"
        engine._shutting_down = False
        engine.dp_group = object()
        engine._dp_round_heap = []
        engine._dp_round_expired = set()
        engine._has_pending_utility = True
        engine.output_queue = queue.Queue()
        engine.scheduler = SimpleNamespace(has_running_decode=lambda: False)
        self.engine = engine
        self.ran = []
        engine.utility_handler = SimpleNamespace(
            run_deferred=lambda eng, cmd, args: self.ran.append((cmd, args["dp_seq"]))
        )

    def numbers(self):
        return sorted(seq for seq, _, _ in self.engine._dp_round_heap)

    def replies(self):
        out = []
        while not self.engine.output_queue.empty():
            out.append(self.engine.output_queue.get_nowait()[1])
        return out


def _vote(rank, monkeypatch, peers=(NEUTRAL,)):
    """`_sync_dp_state` against peers that vote ``peers`` (a MAX over everyone)."""

    def all_reduce(tensor, op=None, group=None):
        for none, head, neg_head, expired in peers:
            tensor[5] = max(int(tensor[5]), none)
            tensor[6] = max(int(tensor[6]), head)
            tensor[7] = max(int(tensor[7]), neg_head)
            tensor[8] = max(int(tensor[8]), expired)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return rank.engine._sync_dp_state(False, False, False)


def _has(seq):
    return (0, seq, -seq, 0)


# ── what a rank does with the command ───────────────────────────────────────


def test_a_lone_engine_has_no_group_to_wait_for():
    engine = EngineCore.__new__(EngineCore)
    assert engine.defer_to_dp_round("resume_memory", _args(1)) is False


def test_a_dp_sync_command_of_any_kind_waits_and_a_plain_one_runs_at_once():
    rank = _Rank()
    handler = EngineUtilityHandler(None, queue.Queue(), label="dp0")
    ran = []
    handler._execute_utility_command = lambda cmd, args: ran.append(cmd)
    pending = queue.Queue()
    pending.put_nowait(("get_weight_sync_status", {}))
    pending.put_nowait(("get_weight_sync_status", _args(1)))

    handler.process_queue(pending, rank.engine)

    assert ran == ["get_weight_sync_status"]
    assert rank.numbers() == [1]


def test_a_deferred_command_runs_through_the_whole_command_path_not_deferred_again():
    rank = _Rank()
    handler = EngineUtilityHandler(None, queue.Queue(), label="dp0")
    seen = []
    handler._execute_utility_command = lambda cmd, args: seen.append(
        (cmd, args["dp_sync"])
    )
    rank.engine._has_pending_utility = False
    rank.engine.defer_to_dp_round = lambda cmd, args: seen.append("deferred again")

    handler.run_deferred(rank.engine, "get_weight_sync_status", _args(1))

    assert seen == [("get_weight_sync_status", False)]
    assert (
        rank.engine._has_pending_utility is False
    ), "the flag of the real queue is kept"


def test_the_oldest_number_is_first_whatever_order_they_arrive_in():
    rank = _Rank()
    for seq in (3, 1, 2):
        rank.engine.defer_to_dp_round("resume_memory", _args(seq))

    assert rank.engine._dp_round_head_vote() == (0, 1, -1, 0)


# ── the vote ──────────────────────────────────────────────────────────────


def test_a_rank_with_no_command_votes_neutral_and_never_runs_one(monkeypatch):
    rank = _Rank()

    assert rank.engine._dp_round_head_vote() == NEUTRAL
    assert _vote(rank, monkeypatch, peers=(_has(1),))[3] is None


def test_the_command_runs_only_where_every_rank_has_the_same_one_first(monkeypatch):
    rank = _Rank()
    rank.engine.defer_to_dp_round("resume_memory", _args(2))

    # a peer has none: wait
    assert _vote(rank, monkeypatch, peers=(NEUTRAL, _has(2)))[3] is None
    # a peer's oldest is 1, this rank's is 2: not the same command, wait
    assert _vote(rank, monkeypatch, peers=(_has(1), _has(2)))[3] is None
    assert rank.numbers() == [2], "nothing is lost while waiting"
    # all name 2
    assert _vote(rank, monkeypatch, peers=(_has(2), _has(2)))[3] == 2
    rank.engine._run_dp_round(2)
    assert rank.ran == [("resume_memory", 2)] and rank.numbers() == []


def test_a_command_expired_on_one_rank_is_failed_on_every_rank(monkeypatch):
    rank = _Rank()  # this rank's clock has not reached the deadline
    monkeypatch.setattr("time.time", lambda: 10.0)
    rank.engine.defer_to_dp_round("resume_memory", _args(1, deadline=100.0))

    # a peer found it expired (its clock is ahead): nobody runs it
    result = _vote(rank, monkeypatch, peers=((0, 1, -1, 1),))

    assert result[3] is None
    ((reply),) = rank.replies()
    assert reply["request_id"] == "r1" and "none of them ran it" in reply["error"]
    assert rank.numbers() == [] and rank.ran == []
    # its copy that arrives later is failed on arrival
    late = _Rank()
    late.engine._dp_round_expired.add(1)
    late.engine.defer_to_dp_round("resume_memory", _args(1))
    assert late.numbers() == [] and late.replies()[0]["request_id"] == "r1"


def test_this_ranks_own_clock_only_proposes_the_expiry(monkeypatch):
    rank = _Rank()
    rank.engine.defer_to_dp_round("resume_memory", _args(1, deadline=5.0))
    monkeypatch.setattr("time.time", lambda: 6.0)

    assert rank.engine._dp_round_head_vote() == (0, 1, -1, 1)
    # alone in the vote it proposes, and the reduced value decides, here the same
    assert _vote(rank, monkeypatch)[3] is None
    assert rank.replies()


def test_a_command_a_peer_expires_before_this_rank_has_the_older_one_waits_then_runs(
    monkeypatch,
):
    # This rank has 1 and 2. A peer has not got 1 yet, so its oldest is 2, and 2 is past
    # its deadline on that peer's clock: nothing runs this round (the heads differ), 2 is
    # failed on this rank too, and once the peer has 1 the group runs it.
    rank = _Rank()
    rank.engine.defer_to_dp_round("resume_memory", _args(1))
    rank.engine.defer_to_dp_round("resume_memory", _args(2, deadline=5.0))
    monkeypatch.setattr("time.time", lambda: 1.0)  # not expired on this rank

    peer_expired_2 = (0, 2, -2, 2)  # what a rank whose oldest is 2 sends
    assert _vote(rank, monkeypatch, peers=(peer_expired_2,))[3] is None
    assert [r["request_id"] for r in rank.replies()] == ["r2"]
    assert rank.numbers() == [1], "1 is still waiting, 2 is gone"

    assert _vote(rank, monkeypatch, peers=(_has(1),))[3] == 1
    rank.engine._run_dp_round(1)
    assert rank.ran == [("resume_memory", 1)] and rank.numbers() == []


def test_a_group_that_is_shutting_down_runs_nothing():
    rank = _Rank()
    rank.engine.defer_to_dp_round("resume_memory", _args(1))
    rank.engine._shutting_down = True

    assert rank.engine._sync_dp_state(False, False, False) == (False, True, False, None)


# ── the group: same command, same round, same order ────────────────────────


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


def test_every_rank_runs_the_same_commands_in_the_same_rounds(monkeypatch):
    dp = _Group(2)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t, op=None, group=None: dp.reduce(t)
    )
    rounds = 10
    # Arrival differs per rank, in number order on one and not on the other.
    arrival = [{1: (1,), 4: (2,)}, {2: (2,), 6: (1,)}]
    ranks = [_Rank(), _Rank()]
    log = [[], []]
    current = [0, 0]

    def drive(i):
        rank = ranks[i]
        rank.engine.utility_handler = SimpleNamespace(
            run_deferred=lambda eng, cmd, args: log[i].append(
                (current[i], args["dp_seq"])
            )
        )
        for tick in range(rounds):
            current[i] = tick
            for seq in arrival[i].get(tick, ()):
                rank.engine.defer_to_dp_round("resume_memory", _args(seq))
            *_, dp_round = rank.engine._sync_dp_state(False, False, False)
            if dp_round is not None:
                rank.engine._run_dp_round(dp_round)

    threads = [threading.Thread(target=drive, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not any(thread.is_alive() for thread in threads)

    assert log[0] == log[1]
    assert [seq for _, seq in log[0]] == [1, 2]
    assert log[0][0][0] >= 6, "1 waits for rank 1's copy"


def test_the_wake_is_a_dp_sync_command():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.core_mgr = SimpleNamespace(
        broadcast_utility_command_sync=lambda cmd, **kw: sent.append((cmd, kw))
    )

    engine.wake_up(tags=["kv_cache"])
    engine.wake_up()

    assert sent == [
        ("resume_memory", {"tags": ["kv_cache"], "dp_sync": True}),
        ("resume_memory", {"tags": ["weights", "kv_cache"], "dp_sync": True}),
    ]
