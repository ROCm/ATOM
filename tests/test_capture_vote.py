# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The vote inside a capture (`atom.model_engine.capture_vote`): ranks agree before each step
that runs collectives, a rank that fails brings it to the next vote instead of leaving, and
every rank stops at the same vote with nothing after it run."""

import datetime
import threading

import pytest
import torch

from atom.model_engine.capture_vote import CaptureVote


class _World:
    """N ranks as threads; `all_reduce(MIN)` on a one-element tensor, as gloo does it: it
    returns once every rank has called it."""

    def __init__(self, n):
        self.n = n
        self.barrier = threading.Barrier(n, timeout=10)
        self.cells = [None] * n
        self.calls = [0] * n  # the votes each rank has cast
        self.local = threading.local()

    def all_reduce(self, tensor, op, group, async_op=False):
        assert op == torch.distributed.ReduceOp.MIN and async_op
        rank = self.local.rank
        self.calls[rank] += 1
        self.cells[rank] = int(tensor.item())
        self.barrier.wait()
        tensor.fill_(min(self.cells))
        self.barrier.wait()  # nobody overwrites a cell before every rank has read

        class _Work:
            def wait(self, timeout=None):
                return True

        return _Work()


@pytest.fixture
def world(monkeypatch):
    def make(n):
        w = _World(n)
        monkeypatch.setattr(torch.distributed, "all_reduce", w.all_reduce)
        return w

    return make


def _run(world, n, capture):
    """Every rank runs `capture(rank, vote, log)` in its own thread; returns the per-rank
    logs and outcomes."""
    logs = [[] for _ in range(n)]
    outcomes = [None] * n

    def body(rank):
        world.local.rank = rank
        vote = CaptureVote(group=object(), label=f"rank{rank}")
        try:
            capture(rank, vote, logs[rank])
            vote.proceed()  # the verdict, as the capture ends with it
            vote.finish()
            outcomes[rank] = "ok"
        except RuntimeError as exc:
            outcomes[rank] = str(exc)
        outcomes[rank] = (outcomes[rank], world.calls[rank])

    threads = [threading.Thread(target=body, args=(r,)) for r in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
        assert not t.is_alive(), "a rank hung"
    return logs, outcomes


def _buckets(fail_at=None, fail_rank=None, buckets=6):
    def capture(rank, vote, log):
        for k in range(buckets):
            if not vote.proceed():
                break
            with vote.guard():
                if k == fail_at and rank == fail_rank:
                    raise RuntimeError(f"op not legal under capture (bucket {k})")
                log.append(k)  # the warmup forward: it runs collectives

    return capture


def test_a_capture_where_nobody_fails_runs_every_bucket_and_votes_before_each(world):
    logs, outcomes = _run(world(4), 4, _buckets())

    assert all(log == list(range(6)) for log in logs)
    assert [o[0] for o in outcomes] == ["ok"] * 4
    assert {o[1] for o in outcomes} == {7}, "6 buckets and the verdict"


def test_a_rank_failing_at_bucket_k_makes_every_rank_stop_at_vote_k_plus_1(world):
    logs, outcomes = _run(world(4), 4, _buckets(fail_at=3, fail_rank=2))

    # Buckets 0..3 ran where they could (rank 2 raised inside 3); nothing after it ran.
    assert logs[0] == logs[1] == logs[3] == [0, 1, 2, 3]
    assert logs[2] == [0, 1, 2]
    assert all(4 not in log and 5 not in log for log in logs)
    # The votes stayed paired: every rank voted the same number of times.
    assert len({o[1] for o in outcomes}) == 1 and outcomes[0][1] == 5
    # Every rank raises; the failing one with its own reason, the others with a peer's.
    assert "op not legal under capture (bucket 3)" in outcomes[2][0]
    for rank in (0, 1, 3):
        assert "a peer rank failed" in outcomes[rank][0]


def test_a_failure_in_the_last_step_is_caught_by_the_verdict(world):
    logs, outcomes = _run(world(3), 3, _buckets(fail_at=5, fail_rank=0))

    assert all(o[0] != "ok" for o in outcomes)
    assert logs[1] == logs[2] == list(range(6)), "nothing is left to stop: it all ran"


def test_two_ranks_failing_at_different_buckets_stop_at_the_first_vote_that_hears(
    world,
):
    def capture(rank, vote, log):
        for k in range(8):
            if not vote.proceed():
                break
            with vote.guard():
                if (rank, k) in ((1, 2), (3, 4)):
                    raise RuntimeError(f"rank {rank} bucket {k}")
                log.append(k)

    logs, outcomes = _run(world(4), 4, capture)

    assert all(max(log, default=-1) <= 2 for log in logs), "stopped at vote 3"
    assert "rank 1 bucket 2" in outcomes[1][0]
    assert (
        "a peer rank failed" in outcomes[3][0]
    ), "rank 3 never got to its own bucket 4"


def test_a_lone_rank_votes_for_itself_and_runs_no_collective(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("a lone rank runs no collective")

    monkeypatch.setattr(torch.distributed, "all_reduce", forbidden)
    vote = CaptureVote(group=None)
    ran = []
    for k in range(4):
        if not vote.proceed():
            break
        with vote.guard():
            if k == 2:
                raise RuntimeError("boom")
            ran.append(k)

    assert ran == [0, 1]
    with pytest.raises(RuntimeError, match="boom"):
        vote.finish()


def test_once_stopped_no_further_vote_runs_a_collective(world):
    w = world(2)
    counts = [0, 0]

    def capture(rank, vote, log):
        for k in range(5):
            if not vote.proceed():
                break
            with vote.guard():
                if rank == 0 and k == 1:
                    raise RuntimeError("x")
        # Every later call on a stopped vote is a local no-op.
        for _ in range(3):
            assert vote.proceed() is False
        counts[rank] = w.calls[rank]

    _run(w, 2, capture)

    assert counts[0] == counts[1] == 3, "votes before bucket 0, 1 and 2 only"


def test_a_vote_that_cannot_complete_counts_as_a_failure_and_stops(monkeypatch):
    class _Work:
        def wait(self, timeout=None):
            return False  # the peer never came

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: _Work())
    vote = CaptureVote(group=object())

    assert vote.proceed() is False and vote.stopped
    assert vote.wedged, "a peer that does not vote has broken the group's collectives"
    with pytest.raises(RuntimeError, match="the vote did not complete"):
        vote.finish()


def test_the_vote_waits_for_a_peer_as_long_as_the_capture_timeout_says(monkeypatch):
    waited = []

    class _Work:
        def wait(self, timeout=None):
            waited.append(timeout)
            return True

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: _Work())

    assert CaptureVote(group=object(), timeout=45).proceed() is True
    assert waited == [datetime.timedelta(seconds=45)]
    assert not CaptureVote(group=object()).wedged


def test_a_rank_that_fails_before_its_first_step_announces_it_at_its_peers_first_vote(
    world,
):
    def capture(rank, vote, log):
        if rank == 3:
            vote.announce("RuntimeError('failed at entry')")  # before any step
            return
        for k in range(5):
            if not vote.proceed():
                break
            with vote.guard():
                log.append(k)

    logs, outcomes = _run(world(4), 4, capture)

    assert logs[:3] == [[], [], []], "nothing ran anywhere"
    assert all(o[1] == 1 for o in outcomes[:3]), "stopped at the first vote"
    assert all("a peer rank failed" in outcomes[r][0] for r in range(3))


def test_a_failure_after_the_last_vote_has_nobody_to_tell(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("no peer waits for another vote")

    monkeypatch.setattr(torch.distributed, "all_reduce", forbidden)
    vote = CaptureVote(group=object())
    vote.finished = True  # as `finish` leaves it

    vote.announce("late")

    assert vote.failure == "late"


def test_a_failure_in_the_host_part_of_a_bucket_is_voted_before_anyone_warms_up(world):
    """The vote sits between a bucket's host side (building and staging its step) and its
    warmup, which runs the collectives: a rank that fails in the host side must stop its
    peers before they enter the warmup, not after."""

    def capture(rank, vote, log):
        for k in range(6):
            with vote.guard():
                if k == 3 and rank == 2:
                    raise RuntimeError("building the step failed")
                log.append(("host", k))
            if not vote.proceed():
                break
            with vote.guard():
                log.append(("warmup", k))  # runs collectives

    logs, outcomes = _run(world(4), 4, capture)

    for rank in range(4):
        assert ("warmup", 3) not in logs[rank], "nobody warmed up bucket 3"
        assert ("warmup", 2) in logs[rank]
    assert ("host", 3) in logs[0] and ("host", 4) not in logs[0]
    assert "building the step failed" in outcomes[2][0]
    assert len({o[1] for o in outcomes}) == 1
