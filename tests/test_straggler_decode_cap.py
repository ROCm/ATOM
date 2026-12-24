# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The straggler decode cap (ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP).

A rapidserve pair shares one GPU between its prefill and decode halves, and
under DP attention the ranks step in lockstep -- so the group's step is only as
quick as the rank whose device is busiest with prefill. The cap backs that
rank's decode batch down to yield the device.

Every rank settles the verdict ALONE, off a row the delayer exchanged, so the
two properties worth pinning are that the choice is identical on every rank
(same row in, same answer out) and that a capped rank does not starve the
sequences it leaves behind.
"""

from collections import deque
from types import SimpleNamespace

import pytest

from atom.model_engine.scheduler import DecodeScheduler


def _settle(monkeypatch, tokens, rank, *, cap=1, margin=1.5, min_ranks=3):
    """`settle_decode_cap` on a stand-in holding only what it writes.

    The row and the rank are ARGUMENTS -- they arrive from the decode group's
    per-tick reduction, not from any state the scheduler keeps -- so a stub
    needs nothing but the fields the method touches.
    """
    from atom.utils import envs

    monkeypatch.setattr(envs, "ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP", cap)
    monkeypatch.setattr(envs, "ATOM_RS_PREFILL_STRAGGLER_MARGIN", margin)
    monkeypatch.setattr(envs, "ATOM_RS_PREFILL_STRAGGLER_MIN_RANKS", min_ranks)
    sched = SimpleNamespace(
        _decode_seq_cap=None,
        _decode_cap_ticks=0,
        _decode_cap_refused=False,
        _decode_cap_skips={"no_margin": 0, "few_active": 0},
    )
    # The REAL reporter, bound to the stub: it reads the skip counters and the
    # env, so stubbing it out would leave the "say why you declined" path
    # untested -- the path this feature twice needed and did not have.
    sched._maybe_report_cap_skip = lambda *a: DecodeScheduler._maybe_report_cap_skip(
        sched, *a
    )
    DecodeScheduler.settle_decode_cap(sched, tokens, rank)
    return sched._decode_seq_cap


# The measured row from an 8xMI355X rapidserve run, kept verbatim: eight
# ranks prefilling at once, the top two 0.1% apart. This is the shape the
# gates exist to reject.
MEASURED_ROW = (11958, 12958, 16246, 16349, 16355, 16302, 16369, 16296)


def test_the_measured_cluster_caps_nobody(monkeypatch):
    """The row that motivated the gates must not cap.

    Rapidserve locksteps prefill, so every rank chunks at the same ceiling and
    the argmax wins by 14 tokens. Capping that rank measured
    neutral-to-negative, which is the whole reason a bare argmax is not the
    policy.
    """
    for r in range(len(MEASURED_ROW)):
        assert _settle(monkeypatch, MEASURED_ROW, rank=r) is None


def test_a_real_outlier_still_caps(monkeypatch):
    """A rank genuinely ahead -- past the margin -- is what the cap is for."""
    row = (2000, 2000, 2000, 9000)
    assert _settle(monkeypatch, row, rank=3) == 1
    for r in (0, 1, 2):
        assert _settle(monkeypatch, row, rank=r) is None


def test_the_margin_is_a_multiple_of_the_runner_up(monkeypatch):
    """Not an absolute gap: the test scales with the chunk size."""
    row = (1000, 1000, 1000, 1400)  # 1.4x the runner-up
    assert _settle(monkeypatch, row, rank=3, margin=1.5) is None
    assert _settle(monkeypatch, row, rank=3, margin=1.3) == 1


def test_a_couple_of_active_ranks_is_not_enough(monkeypatch):
    """Ranks the decode half dispatched nothing for contribute 0 -- their
    prefill engines run dummies. With only a couple really prefilling, the
    step is set by those and shrinking one rank's decode only decodes less."""
    row = (0, 0, 0, 0, 0, 0, 1000, 9000)  # two active, a clear leader
    assert _settle(monkeypatch, row, rank=7) is None, "two active: skip"
    # The same leader, once enough ranks are genuinely prefilling.
    assert _settle(monkeypatch, (0, 0, 0, 0, 0, 900, 1000, 9000), rank=7) == 1


def test_min_ranks_counts_only_real_prefill(monkeypatch):
    """A 0 entry is a rank running a dummy, not a rank prefilling a little."""
    assert _settle(monkeypatch, (0, 0, 9000), rank=2, min_ranks=2) is None
    assert _settle(monkeypatch, (1, 1, 9000), rank=2, min_ranks=2) == 1


def test_the_busiest_rank_caps_and_only_it(monkeypatch):
    """One rank backs off, the rest keep their full batch."""
    tokens = [512, 8192, 700, 1024]
    assert _settle(monkeypatch, tokens, rank=1) == 1, "rank 1 holds the most"
    for other in (0, 2, 3):
        assert _settle(monkeypatch, tokens, rank=other) is None


def test_every_rank_agrees_on_who_caps(monkeypatch):
    """The whole point of exchanging the row: each rank decides alone, and the
    answers compose into exactly one capped rank."""
    # A tie only reaches the tie-break with the margin disabled: at the
    # default 1.5 a tie is not an outlier and nobody caps. Pinned at 1.0 here
    # so the determinism itself is what is under test.
    tokens = [7, 99, 99, 4, 5]
    capped = [
        r
        for r in range(len(tokens))
        if _settle(monkeypatch, tokens, rank=r, margin=1.0) is not None
    ]
    # A tie must not cap both, or two ranks shrink for one contended GPU.
    assert capped == [1], "ties break on the lowest rank index"

    # And with the margin in force that same tie caps nobody -- which is the
    # behaviour the measured cluster needs.
    assert all(_settle(monkeypatch, tokens, rank=r) is None for r in range(5))


def test_no_prefill_in_flight_caps_nobody(monkeypatch):
    """The cap yields a GPU to prefill; with no prefill there is nothing to
    yield to, and capping would only throttle decode."""
    assert _settle(monkeypatch, [0, 0, 0, 0], rank=0) is None


def test_the_cap_value_is_the_knob(monkeypatch):
    """The env carries the depth, so a sweep needs no code change."""
    assert _settle(monkeypatch, (100, 200, 300, 9000), rank=3, cap=4) == 4


def test_off_by_default_and_without_the_exchange(monkeypatch):
    # 0 = off, whatever the row says.
    assert _settle(monkeypatch, (100, 200, 300, 9000), rank=3, cap=0) is None
    # The row is empty unless the delayer was built to exchange it.
    assert _settle(monkeypatch, [], rank=0) is None
    # A row that never arrived (the cap off end to end) caps nobody.
    assert _settle(monkeypatch, (), rank=0) is None


def test_a_group_of_one_never_caps(monkeypatch):
    """At dp_size 1 there is no straggler to pick -- capping the only rank
    would throttle it against nobody."""
    assert _settle(monkeypatch, [8192], rank=0) is None


# --------------------------------------------------------------------------- #
# Starvation: the regression the round-robin restore exists for.               #
# --------------------------------------------------------------------------- #


def _rotate(running, *, capped, cap):
    """One tick of `DecodeScheduler._schedule`'s queue handling: take up to
    `cap` from the front, then restore through the method under test."""
    served = [running.popleft() for _ in range(min(cap, len(running)))]
    DecodeScheduler._restore_running(
        SimpleNamespace(running=running), served, capped=capped
    )
    return served


def test_a_capped_rank_rotates_through_its_sequences():
    """Capped, the sequences left behind MUST still get served.

    They are not dropped -- they stay queued -- but the front is where the next
    tick looks, so returning the served one to the front would decode it again
    every tick for as long as this rank has prefill in flight, and the rest of
    the rank's requests would never advance.
    """
    running = deque(["a", "b", "c"])
    served = [_rotate(running, capped=True, cap=1)[0] for _ in range(3)]
    assert served == ["a", "b", "c"], "three ticks must serve three sequences"
    assert set(running) == {"a", "b", "c"}, "and none may be lost on the way"


def test_an_uncapped_tick_keeps_the_queue_order_it_always_had():
    """Uncapped the queue is drained and restored at the front in order --
    unchanged behaviour, which is what keeps this off the normal path."""
    running = deque(["a", "b", "c"])
    served = _rotate(running, capped=False, cap=99)
    assert served == ["a", "b", "c"]
    assert list(running) == ["a", "b", "c"]


@pytest.mark.parametrize("ticks", [1, 2, 5, 7])
def test_rotation_serves_every_sequence_within_one_pass(ticks):
    """Over N ticks at cap=1, a queue of N sees each sequence exactly once."""
    n = 4
    running = deque(range(n))
    served = [_rotate(running, capped=True, cap=1)[0] for _ in range(ticks)]
    assert served == [i % n for i in range(ticks)]


# --------------------------------------------------------------------------- #
# Buffer layout: the gate's slice must not swallow what follows it.            #
# --------------------------------------------------------------------------- #
