# SPDX-License-Identifier: MIT
"""ATOM_PD_DECODE_ADMIT_CAP: landed P/D receives wait for a free decode row."""

import pytest
from test_mixed_kv_owners import decode, receive, scheduler

from atom.model_engine.decode_admit_cap import DecodeAdmitCap
from atom.model_engine.sequence import SequenceStatus


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _capped(mixed, cap, soft_wait_ms=0.0, clock=None):
    sched = scheduler(mixed, pages=100)
    sched._decode_admit_cap = DecodeAdmitCap(cap, soft_wait_ms, clock=clock or _Clock())
    return sched


def _held(sched, seq):
    return (
        seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        and seq in sched.waiting
        and seq not in sched.running
        and sched._has_req_id(sched.finished_recving_kv_req_ids, seq.id)
    )


# ── the gate alone ──────────────────────────────────────────────────────────────


def test_off_by_default_and_from_env(monkeypatch):
    monkeypatch.delenv("ATOM_PD_DECODE_ADMIT_CAP", raising=False)
    monkeypatch.delenv("ATOM_PD_DECODE_ADMIT_SOFT_WAIT_MS", raising=False)
    gate = DecodeAdmitCap.from_env()
    assert not gate.enabled and gate.allow(1, 10_000)
    monkeypatch.setenv("ATOM_PD_DECODE_ADMIT_CAP", "85")
    monkeypatch.setenv("ATOM_PD_DECODE_ADMIT_SOFT_WAIT_MS", "500")
    gate = DecodeAdmitCap.from_env()
    assert gate.cap == 85 and gate.soft_wait_s == 0.5


def test_negative_values_are_refused():
    with pytest.raises(ValueError):
        DecodeAdmitCap(-1)
    with pytest.raises(ValueError):
        DecodeAdmitCap(85, -1.0)


def test_hard_cap_holds_at_the_cap_and_admits_below_it():
    clock = _Clock()
    gate = DecodeAdmitCap(85, clock=clock)
    assert gate.allow("a", 84)
    assert not gate.allow("b", 85) and gate.num_held == 1
    clock.t += 10.0
    assert not gate.allow("b", 85), "a hard cap never times out"
    assert gate.allow("b", 84) and gate.num_held == 0
    assert gate.admitted_after_hold == 1 and gate.max_wait_s == pytest.approx(10.0)


def test_soft_wait_admits_past_the_cap_after_the_wait():
    clock = _Clock()
    gate = DecodeAdmitCap(85, 500.0, clock=clock)
    assert not gate.allow("b", 90)
    clock.t += 0.499
    assert not gate.allow("b", 90)
    clock.t += 0.002
    assert gate.allow("b", 90) and gate.soft_admits == 1 and gate.num_held == 0


def test_prune_forgets_requests_that_left():
    gate = DecodeAdmitCap(1, clock=_Clock())
    assert not gate.allow(1, 1) and not gate.allow(2, 1)
    gate.prune([2])
    assert gate.num_held == 1
    gate.drop(2)
    assert gate.num_held == 0


# ── the real scheduler ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("mixed", [True, False])
def test_disabled_cap_starts_every_landed_receive(mixed):
    sched = _capped(mixed, 0)
    decode(sched)
    a, b = receive(sched), receive(sched, token=23)
    _, active = sched.schedule()
    assert a.id in active and b.id in active


@pytest.mark.parametrize("mixed", [True, False])
def test_a_landed_receive_waits_for_a_free_row(mixed):
    sched = _capped(mixed, 2)
    running = decode(sched)
    a, b = receive(sched), receive(sched, token=23)
    pages_b = list(b.block_table)

    _, active = sched.schedule()

    assert a.id in active and a in sched.running, "one row was free"
    assert b.id not in active and _held(sched, b)
    assert list(b.block_table) == pages_b, "a held receive keeps its pages"
    assert sched._num_parked_remote_kv == 1, "and its parked slot"

    # still full: held again, no matter how many ticks pass
    _, active = sched.schedule()
    assert b.id not in active and _held(sched, b)

    sched.running.remove(running)  # a row frees
    _, active = sched.schedule()
    assert b.id in active and b in sched.running
    assert b.status == SequenceStatus.RUNNING and sched._num_parked_remote_kv == 0
    assert sched._decode_admit_cap.num_held == 0
    assert sched._decode_admit_cap.admitted_after_hold == 1


@pytest.mark.parametrize("mixed", [True, False])
def test_soft_wait_lets_a_held_receive_pass_the_cap(mixed):
    clock = _Clock()
    sched = _capped(mixed, 1, soft_wait_ms=200.0, clock=clock)
    decode(sched)
    b = receive(sched)
    _, active = sched.schedule()
    assert b.id not in active and _held(sched, b)
    clock.t += 0.25
    _, active = sched.schedule()
    assert b.id in active and len(sched.running) == 2


@pytest.mark.parametrize("mixed", [True, False])
def test_a_receive_still_in_flight_is_not_counted_as_held(mixed):
    sched = _capped(mixed, 1)
    decode(sched)
    b = receive(sched, ready=False)
    sched.schedule()
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert sched._decode_admit_cap.num_held == 0 and sched._decode_admit_cap.holds == 0


def test_order_option_is_validated(monkeypatch):
    with pytest.raises(ValueError):
        DecodeAdmitCap(85, order="lifo")
    with pytest.raises(ValueError):
        DecodeAdmitCap(85, age_ms=-1)
    monkeypatch.setenv("ATOM_PD_DECODE_ADMIT_CAP", "85")
    monkeypatch.setenv("ATOM_PD_DECODE_ADMIT_ORDER", "Shortest")
    monkeypatch.setenv("ATOM_PD_DECODE_ADMIT_AGE_MS", "3000")
    gate = DecodeAdmitCap.from_env()
    assert gate.shortest_first and gate.age_s == 3.0


def _receive(sched, token, max_tokens):
    seq = receive(sched, token=token)
    seq.max_tokens = max_tokens
    return seq


@pytest.mark.parametrize("mixed", [True, False])
def test_shortest_first_gives_a_freed_row_to_the_fewest_remaining_tokens(mixed):
    sched = scheduler(mixed, pages=100)
    sched._decode_admit_cap = DecodeAdmitCap(2, order="shortest", clock=_Clock())
    running = decode(sched)
    long_, short, mid = (
        _receive(sched, 21, 300),
        _receive(sched, 22, 50),
        _receive(sched, 23, 100),
    )

    _, active = sched.schedule()
    assert short.id in active and long_.id not in active and mid.id not in active

    sched.running.remove(running)
    _, active = sched.schedule()
    assert mid.id in active and _held(sched, long_)


@pytest.mark.parametrize("mixed", [True, False])
def test_fifo_is_the_default_order(mixed):
    sched = _capped(mixed, 2)
    decode(sched)
    long_, short = _receive(sched, 21, 300), _receive(sched, 22, 50)
    _, active = sched.schedule()
    assert long_.id in active and _held(sched, short)


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("age_ms", [100.0, 0.0])
def test_an_aged_hold_goes_before_a_shorter_newcomer(mixed, age_ms):
    clock = _Clock()
    sched = scheduler(mixed, pages=100)
    sched._decode_admit_cap = DecodeAdmitCap(
        1, order="shortest", age_ms=age_ms, clock=clock
    )
    running = decode(sched)
    old = _receive(sched, 21, 300)
    sched.schedule()
    assert _held(sched, old)
    clock.t += 0.2
    new = _receive(sched, 22, 10)
    sched.schedule()
    assert _held(sched, old) and _held(sched, new)

    sched.running.remove(running)
    _, active = sched.schedule()
    if age_ms:
        assert old.id in active and _held(sched, new), "aged past AGE_MS: it goes first"
    else:
        assert new.id in active and _held(sched, old), "no aging: shortest first"


def test_a_failed_receive_is_not_gated():
    sched = _capped(False, 1)
    decode(sched)
    b = receive(sched, ready=False)
    sched.failed_recving_kv_req_ids.append(str(b.id))
    assert not sched._decode_admit_held(b)
