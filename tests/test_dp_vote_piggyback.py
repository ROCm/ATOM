# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_DP_STATE_VOTE_PIGGYBACK and ATOM_DP_STATE_GLOO_TIMEOUT_S on the real
DP loop, CPU only.

The loop, its interval check, state vote and hold rounds are the repository's
code, run on threads by `test_dp_sync_interval`'s harness: every collective is
an exchange that asserts every rank came to the same one on the same round.
With the piggyback the step's exchange carries the vote rows as the metadata
gather does (`sync_dp_metadata`) and hands the group's flags back.

Checked: busy rounds take the last forward's vote and run no state collective;
idle, held, shutdown and utility rounds vote as before; busy/idle switches and
uneven work stay paired; a missing vote falls back to voting. The teeth: a
loop that decides from its own flags, or ignores a waiting utility command or
shutdown, is caught. Then the payload rows themselves, and the gloo timeout's
clean exit.
"""

import itertools
import random

import numpy as np
import pytest
import torch
from test_dp_sync_interval import _run

from atom.utils.tbo import ubatching as ub

HOLDS = ["_generation_paused", "_is_rl_weights_offloaded", "_weight_sync_fenced"]


def _kinds(engine, *kinds):
    return [t for kind, t in engine.events if kind in kinds]


def _steps(engine):
    return _kinds(engine, "forward", "dummy")


def _assert_paired(engines):
    """Every rank ran the same collectives on the same rounds (the exchange
    asserts it as it goes; this is the record of it)."""
    for kinds in (("state",), ("forward", "dummy"), ("prefill",), ("bounds",)):
        first = _kinds(engines[0], *kinds)
        assert all(_kinds(e, *kinds) == first for e in engines), kinds


# ---- the loop --------------------------------------------------------------


def test_busy_rounds_ride_the_forward_and_idle_rounds_vote():
    engines, failures = _run([1] * 4, lambda r, t: r == 0 and t < 20, piggyback=True)
    assert not failures
    _assert_paired(engines)
    for engine in engines:
        states = _kinds(engine, "state")
        # One vote opens the busy phase; the forwards carry it from there.
        assert 0 in states and not any(1 <= t <= 20 for t in states)
        # The round after the last work still pairs a forward (its vote is the
        # one that finds the group idle), then every idle round votes.
        assert _steps(engine) == list(range(21))
        assert states[1:] == list(range(21, states[-1] + 1))
        assert engine.drained and engine.cleaned
    assert any(kind == "dummy" for kind, _ in engines[1].events)


def test_with_the_piggyback_off_every_round_votes():
    engines, failures = _run([1] * 4, lambda r, t: r == 0 and t < 20)
    assert not failures
    for engine in engines:
        states = _kinds(engine, "state")
        assert states == list(range(states[-1] + 1))
        assert _steps(engine) == list(range(20))


@pytest.mark.parametrize(
    "work",
    [
        lambda r, t: 4 <= t < 10 or 20 <= t < 24,
        # Uneven windows: some rank busy while the others are idle.
        lambda r, t: 3 * r <= t < 3 * r + 5 or t in (25, 27, 29),
    ],
    ids=["together", "staggered"],
)
def test_busy_and_idle_phases_switch_paired(work):
    engines, failures = _run([1] * 4, work, piggyback=True, shutdown_at=40)
    assert not failures
    _assert_paired(engines)
    busy = sorted({t for t in range(40) if any(work(r, t) for r in range(4))})
    for engine in engines:
        states, steps = set(_kinds(engine, "state")), set(_steps(engine))
        for t in busy:
            assert t in steps
            # A busy round votes when the round before forwarded nothing, or
            # forwarded the group's last work (its vote found no work); the
            # rest ride.
            assert (t in states) == (t - 1 not in steps or t - 1 not in busy), t
        # A forward is either busy or the one after the last busy round.
        assert all(t in busy or t - 1 in busy for t in steps)


@pytest.mark.parametrize("attribute", HOLDS)
def test_a_hold_lands_on_the_round_after_it_arrives_and_stops_forwards(attribute):
    engines, failures = _run(
        [1] * 4,
        lambda r, t: t < 30,
        {(1, 5): (attribute, True), (1, 12): (attribute, False)},
        piggyback=True,
        shutdown_at=40,
    )
    assert not failures  # the stub step asserts no held rank forwards
    _assert_paired(engines)
    _check_hold(engines)


def _check_hold(engines):
    """The hold that arrived on round 5 (and its release on 12): read on the
    next round, which votes, and no forward until the release."""
    assert ("utility", 6) in engines[1].events
    assert ("utility", 13) in engines[1].events
    for engine in engines:
        states, steps = _kinds(engine, "state"), _steps(engine)
        assert [t for t in states if t <= 13] == [0, *range(6, 14)]
        assert not any(6 <= t < 13 for t in steps)
        assert 13 in steps and 14 in steps and 14 not in states


@pytest.mark.parametrize("attribute", HOLDS)
def test_a_command_landing_during_a_forward_waits_for_the_next_voting_round(
    attribute,
):
    """The utility queue fills from another thread: a hold can land after
    this round's flags went out with its forward. The next round rides on
    flags that did not see it, so it must not read the queue; the one after
    votes and applies it, before any held rank forwards."""

    def lands_mid_forward(engine):
        if engine.rank != 1:
            return
        step = engine._process_engine_step

        def wrapped():
            ran = step()
            if engine.tick == 5:
                engine.pending.append((attribute, True))
            if engine.tick == 12:
                engine.pending.append((attribute, False))
            return ran

        engine._process_engine_step = wrapped

    engines, failures = _run(
        [1] * 4,
        lambda r, t: t < 30,
        piggyback=True,
        shutdown_at=40,
        tweak=lands_mid_forward,
    )
    assert not failures  # the stub step asserts no held rank forwards
    _assert_paired(engines)
    assert ("utility", 7) in engines[1].events
    for engine in engines:
        states, steps = _kinds(engine, "state"), _steps(engine)
        assert 6 in steps and 6 not in states and 7 in states
        assert 7 not in steps


def test_a_utility_command_waits_one_forward_and_is_read_on_a_voting_round():
    seen = []
    engines, failures = _run(
        [1] * 4,
        lambda r, t: t < 20,
        {(2, 7): lambda e: seen.append(e.tick + 1)},
        piggyback=True,
    )
    assert not failures
    _assert_paired(engines)
    assert seen == [8]
    for engine in engines:
        states = _kinds(engine, "state")
        assert [t for t in states if t < 20] == [0, 8]
        assert _steps(engine) == list(range(21))


def test_shutdown_drains_with_a_vote_on_every_remaining_round():
    engines, failures = _run(
        [1] * 2, lambda r, t: t < 18 + r, shutdown_at=3, piggyback=True
    )
    assert not failures
    _assert_paired(engines)
    for engine in engines:
        states = _kinds(engine, "state")
        assert states[0] == 0 and not any(1 <= t <= 3 for t in states)
        assert states[1:] == list(range(4, states[-1] + 1))
        assert 18 in _steps(engine) and engine.drained


def test_a_shutdown_mid_busy_is_voted_on_the_next_round():
    engines, failures = _run(
        [1] * 4, lambda r, t: t < 15, shutdown_at=6, piggyback=True
    )
    assert not failures
    for engine in engines:
        states = _kinds(engine, "state")
        assert [t for t in states if t <= 7] == [0, 7]


@pytest.mark.parametrize("max_rounds,expected", [(4, [0, 5, 10, 15, 20, 25]), (0, [0])])
def test_max_rounds_bounds_the_rounds_between_votes(max_rounds, expected):
    engines, failures = _run(
        [1] * 2,
        lambda r, t: t < 30,
        piggyback=True,
        max_rounds=max_rounds,
        shutdown_at=40,
    )
    assert not failures
    for engine in engines:
        assert [t for t in _kinds(engine, "state") if t < 30] == expected


def test_a_step_without_every_ranks_vote_falls_back_to_voting():
    """A forward whose gather some rank sent without the vote rows (has_vote
    0) hands back no vote on any rank: the next round votes everywhere."""

    def drop_votes(engine):
        if engine.rank != 1:
            return
        step, dummy = engine._process_engine_step, engine._execute_dummy_batch

        def no_vote(run):
            def wrapped():
                engine._outgoing_dp_vote = None
                return run()

            return wrapped

        engine._process_engine_step = no_vote(step)
        engine._execute_dummy_batch = no_vote(dummy)

    engines, failures = _run(
        [1] * 4, lambda r, t: t < 20, piggyback=True, tweak=drop_votes
    )
    assert not failures
    _assert_paired(engines)
    for engine in engines:
        states = _kinds(engine, "state")
        assert states == list(range(states[-1] + 1))


def test_mismatched_piggyback_fails_on_all_ranks_before_state_or_forward():
    engines, failures = _run([1] * 3, lambda r, t: True, piggyback=[True, False, True])
    assert len(failures) == 3
    assert all("ATOM_DP_STATE_VOTE_PIGGYBACK must match" in str(x) for _, x in failures)
    assert all(e.events == [("bounds", -1)] for e in engines)


def test_piggyback_with_a_sync_interval_is_rejected_on_every_rank():
    engines, failures = _run([4] * 2, lambda r, t: True, piggyback=True)
    assert len(failures) == 2
    assert all("needs ATOM_DP_SYNC_INTERVAL=1" in str(x) for _, x in failures)
    assert all(e.events == [("bounds", -1)] for e in engines)


def _random_case(seed):
    rng = random.Random(seed)
    windows = {
        r: [(a, a + rng.randint(1, 8)) for a in sorted(rng.sample(range(40), 3))]
        for r in range(4)
    }
    commands = {}
    for _ in range(rng.randint(0, 3)):
        rank, at = rng.randrange(4), rng.randrange(1, 35)
        if rng.random() < 0.5:
            attribute = rng.choice(HOLDS)
            commands[rank, at] = (attribute, True)
            commands[rank, at + rng.randint(1, 6)] = (attribute, False)
        else:
            commands[rank, at] = ("_other_command", at)
    return (
        lambda r, t: any(a <= t < b for a, b in windows[r]),
        commands,
        rng.choice([5, 20, 45]),
        rng.choice([0, 1, 3, 256]),
    )


@pytest.mark.parametrize("seed", range(40))
def test_random_work_commands_and_shutdowns_stay_paired(seed):
    work, commands, shutdown_at, max_rounds = _random_case(seed)
    engines, failures = _run(
        [1] * 4,
        work,
        commands,
        shutdown_at=shutdown_at,
        piggyback=True,
        max_rounds=max_rounds,
    )
    assert not failures, failures
    _assert_paired(engines)
    # A round some rank has work either forwards on every rank or votes (a
    # held group's round); a forward without a vote is a ridden one, after a
    # forward.
    steps, states = set(_steps(engines[0])), set(_kinds(engines[0], "state"))
    last = max(t for e in engines for _, t in e.events)
    for t in range(last):
        if any(work(r, t) for r in range(4)):
            assert t in steps or t in states, t
    assert all(t in states or t - 1 in steps for t in steps)


# ---- the teeth: broken variants the checks above catch ----------------------


def test_a_loop_that_decides_from_its_own_flags_is_caught():
    """Each rank taking its own outgoing flags instead of the gathered ones:
    the busy rank rides while an idle one votes, and the exchange sees a step
    paired with a state collective."""

    def own_flags(engine):
        engine._take_forward_vote = lambda: engine._outgoing_dp_vote

    _, failures = _run(
        [1] * 4, lambda r, t: r == 0 and t < 20, piggyback=True, tweak=own_flags
    )
    assert failures
    assert any(isinstance(x, (AssertionError, RuntimeError)) for _, x in failures)


def _ignoring(index):
    """`_piggyback_round_ok` with one of its flags left out."""

    def tweak(engine):
        def ok(pb):
            keep = [f for i, f in enumerate(pb) if i in (1, 2, 5) and i != index]
            return pb[0] == 1 and not any(keep)

        engine._piggyback_round_ok = ok

    return tweak


def test_a_loop_that_ignores_a_waiting_utility_command_is_caught():
    engines, failures = _run(
        [1] * 4,
        lambda r, t: t < 30,
        {(1, 5): ("_generation_paused", True), (1, 12): ("_generation_paused", False)},
        piggyback=True,
        shutdown_at=40,
        tweak=_ignoring(5),
    )
    assert not failures
    # The hold lands only when the busy phase ends (or the round bound
    # forces a vote), not on the round after the command arrived.
    assert ("utility", 6) not in engines[1].events
    with pytest.raises(AssertionError):
        _check_hold(engines)


def test_a_loop_that_ignores_a_shutdown_vote_is_caught():
    engines, failures = _run(
        [1] * 2,
        lambda r, t: t < 18 + r,
        shutdown_at=3,
        piggyback=True,
        tweak=_ignoring(1),
    )
    assert not failures  # it still drains, only late
    states = _kinds(engines[0], "state")
    with pytest.raises(AssertionError):
        assert states[1:] == list(range(4, states[-1] + 1))


# ---- the payload ------------------------------------------------------------


def _gather(monkeypatch, *, peers, vote_on=True, vote=None, **kw):
    monkeypatch.setattr(ub, "_DP_VOTE_ON", [vote_on])
    monkeypatch.setattr(ub, "_LAST_DP_VOTE", [None])
    widths = []

    def fake_all_gather(out_list, local, group=None):
        widths.append(local.numel())
        out_list[0].copy_(local)
        for i, make in enumerate(peers, start=1):
            out_list[i].copy_(make(local))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    base = {"scheduled_tokens": 10, "scheduled_bs": 2, "is_prefill": False}
    base.update(kw)
    base.setdefault("tbo_on", False)
    result = ub.sync_dp_metadata(
        dp_group=object(),
        dp_size=1 + len(peers),
        running_tokens_per_dp_rank=np.zeros(1 + len(peers), dtype=np.int32),
        vote=vote,
        **base,
    )
    return result, widths[0]


def _same(local):
    return local.clone()


def _peer_vote(flags, has=1):
    def make(local):
        peer = local.clone()
        n = len(ub.DP_VOTE_FLAGS)
        peer[-n - 1] = has
        peer[-n:] = torch.tensor(flags, dtype=torch.int32)
        return peer

    return make


@pytest.mark.parametrize(
    "tbo_on,max_seqlen_q", [(False, None), (True, None), (True, 3)]
)
def test_the_vote_rows_come_last_and_reduce_by_max(monkeypatch, tbo_on, max_seqlen_q):
    ours = (1, 0, 0, 0, 0, 0)
    peers = [_peer_vote((0, 0, 1, 0, 1, 0)), _peer_vote((0, 1, 0, 0, 0, 1))]
    r, width = _gather(
        monkeypatch,
        peers=peers,
        vote=ours,
        tbo_on=tbo_on,
        max_seqlen_q=max_seqlen_q,
    )
    assert ub.take_last_dp_vote() == (1, 1, 1, 0, 1, 1)
    assert ub.take_last_dp_vote() is None
    _, off_width = _gather(
        monkeypatch,
        peers=[_same],
        vote_on=False,
        tbo_on=tbo_on,
        max_seqlen_q=max_seqlen_q,
    )
    assert width == off_width + 1 + len(ub.DP_VOTE_FLAGS)
    assert r.vote_across_dp == (1, 1, 1, 0, 1, 1)
    # The rows ahead of the vote still read as before.
    assert r.max_bs_across_dp == 2
    if max_seqlen_q is not None:
        assert r.max_seqlen_q_across_dp == 3


def test_one_rank_without_a_vote_gives_none_on_every_rank(monkeypatch):
    r, _ = _gather(
        monkeypatch, peers=[_peer_vote((1, 1, 1, 1, 1, 1), has=0)], vote=(1,) * 6
    )
    assert r.vote_across_dp is None and ub.take_last_dp_vote() is None


def test_with_the_piggyback_off_the_vote_is_not_sent(monkeypatch):
    _, on_width = _gather(monkeypatch, peers=[_same], vote=(1,) * 6)
    r, width = _gather(monkeypatch, peers=[_same], vote_on=False, vote=(1,) * 6)
    assert width == on_width - 1 - len(ub.DP_VOTE_FLAGS)
    assert r.vote_across_dp is None and ub.take_last_dp_vote() is None


def test_a_vote_of_the_wrong_width_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="DP vote has 6 flags"):
        _gather(monkeypatch, peers=[], vote=(1, 0, 0, 0, 0))


def _peer_vote_and_greedy(flags, greedy):
    """A peer whose vote rows are ``flags`` and whose greedy-verify row (past
    them, ATOM_DP_LM_HEAD_PICKS_EXCHANGE) is ``greedy``."""

    def make(local):
        peer = local.clone()
        n = len(ub.DP_VOTE_FLAGS)
        peer[-n - 2] = 1
        peer[-n - 1 : -1] = torch.tensor(flags, dtype=torch.int32)
        peer[-1] = greedy
        return peer

    return make


@pytest.mark.parametrize("vote_on", [False, True])
@pytest.mark.parametrize(
    "tbo_on,max_seqlen_q", [(False, None), (True, None), (True, 3)]
)
def test_the_greedy_verify_row_rides_past_the_vote_rows(
    monkeypatch, vote_on, tbo_on, max_seqlen_q
):
    """With both the piggybacked state vote and the picks exchange's vote, the
    greedy-verify row is the last one and AND-reduces, and the vote rows ahead
    of it still MAX-reduce: neither reads the other's rows."""
    ours = (1, 0, 0, 0, 0, 0)
    if vote_on:
        peers = [
            _peer_vote_and_greedy((0, 0, 1, 0, 1, 0), 1),
            _peer_vote_and_greedy((0, 1, 0, 0, 0, 1), 1),
        ]
    else:
        peers = [_same, _same]
    kw = {
        "tbo_on": tbo_on,
        "max_seqlen_q": max_seqlen_q,
        "vote_on": vote_on,
        "vote": ours,
    }
    r, width = _gather(monkeypatch, peers=peers, greedy_verify=True, **kw)
    _, off_width = _gather(monkeypatch, peers=[_same], **kw)
    assert width == off_width + 1
    assert r.greedy_verify_across_dp is True
    if vote_on:
        assert r.vote_across_dp == (1, 1, 1, 0, 1, 1)
    else:
        assert r.vote_across_dp is None
    assert r.max_bs_across_dp == 2
    if max_seqlen_q is not None:
        assert r.max_seqlen_q_across_dp == 3

    # One peer vetoes the exchange: the AND is False, the votes are unchanged.
    def veto(local):
        peer = local.clone()
        peer[-1] = 0
        return peer

    r, _ = _gather(monkeypatch, peers=[_same, veto], greedy_verify=True, **kw)
    assert r.greedy_verify_across_dp is False
    assert r.vote_across_dp == ((1, 0, 0, 0, 0, 0) if vote_on else None)


# ---- ATOM_DP_STATE_GLOO_TIMEOUT_S ---------------------------------------------


def _ticking_clock():
    counter = itertools.count()
    return lambda: float(next(counter))


def test_a_timed_out_vote_ends_every_rank_cleanly_without_the_kv_drain():
    engines, failures = _run(
        [1] * 4,
        lambda r, t: t < 30,
        gloo_timeout_s=1.0,
        state_error=lambda e: (
            RuntimeError("Timed out waiting") if e.tick >= 5 else None
        ),
        clock=_ticking_clock(),
        shutdown_at=40,
    )
    assert len(failures) == 4
    assert all(type(x).__name__ == "DPStateVoteTimeout" for _, x in failures)
    for engine in engines:
        assert engine._shutting_down and engine._state_vote_timed_out
        assert engine.cleaned and not engine.drained
        assert ("state failed", 5) in engine.events
        # Out on that vote: not one more forward on a wedged group.
        assert max(_steps(engine)) == 4
        # Logged with the rank and its flags.
        ((message, *args),) = engine.errors
        assert "timed out" in message and engine.rank in args


def test_a_fast_failure_still_shuts_down_as_before():
    """A peer gone (the error comes before the timeout) is not a wedge: the
    loop shuts down as without the timeout, KV drain included."""
    engines, failures = _run(
        [1] * 2,
        lambda r, t: False,
        gloo_timeout_s=600.0,
        state_error=lambda e: (
            RuntimeError("Connection closed by peer") if e.tick >= 3 else None
        ),
        shutdown_at=40,
    )
    assert not failures
    for engine in engines:
        assert engine._shutting_down and not engine._state_vote_timed_out
        assert engine.drained and engine.cleaned and not engine.errors


def test_a_timeout_in_a_commands_hold_round_ends_the_loop():
    """The utility handler swallows the command's error; the loop still exits
    on the timed-out vote instead of forwarding on."""

    def hold_then_swallow(engine):
        try:
            engine.hold_round()
        except RuntimeError:
            pass

    engines, failures = _run(
        [1] * 2,
        lambda r, t: t < 30,
        {(0, 4): hold_then_swallow},
        gloo_timeout_s=1.0,
        state_error=lambda e: RuntimeError("Timed out") if e.tick >= 4 else None,
        clock=_ticking_clock(),
        same_round=False,
    )
    assert len(failures) == 2
    assert all(type(x).__name__ == "DPStateVoteTimeout" for _, x in failures)
    assert not any(e.drained for e in engines)
    assert not any(t >= 5 for t in _steps(engines[0]))


def test_without_the_timeout_the_vote_stays_on_the_dp_group():
    engines, failures = _run([1] * 2, lambda r, t: t < 5)
    assert not failures
    assert all(e._state_gloo_group is None and not e.errors for e in engines)
