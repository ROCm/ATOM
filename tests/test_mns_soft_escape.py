# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MNS_SOFT: new requests take a seat only below the soft cap unless the
waiting queue escapes it (oldest wait, queue depth, or every running request
decoded far enough); off by default."""

import time

from conftest import MockConfig

from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence


def scheduler(**overrides):
    return Scheduler(MockConfig(**{"num_kvcache_blocks": 40, **overrides}))


def seq(n, first=10):
    return Sequence(list(range(first, first + n)), 4)


def admit(sched, *seqs):
    for s in seqs:
        sched.add(s)
    out = sched.schedule()
    return [] if out is None else list(out[1])


def _soft(monkeypatch, soft=3, wait_ms=800, depth=3, decoded=None):
    monkeypatch.setenv("ATOM_MNS_SOFT", str(soft))
    monkeypatch.setenv("ATOM_MNS_ESCAPE_WAIT_MS", str(wait_ms))
    monkeypatch.setenv("ATOM_MNS_ESCAPE_DEPTH", str(depth))
    if decoded is None:
        monkeypatch.delenv("ATOM_MNS_ESCAPE_DECODED_TOKENS", raising=False)
    else:
        monkeypatch.setenv("ATOM_MNS_ESCAPE_DECODED_TOKENS", str(decoded))


def _tier2(monkeypatch, soft2=4, wait2_ms=2000):
    monkeypatch.setenv("ATOM_MNS_SOFT2", str(soft2))
    monkeypatch.setenv("ATOM_MNS_ESCAPE2_WAIT_MS", str(wait2_ms))


def _fresh(*seqs):
    for s in seqs:
        s.arrive_time = time.time()
    return seqs


def _decode(s, n):
    for _ in range(n):
        s.append_token(7)


def _running_one(sched):
    """One request running under a soft cap of 1."""
    (first,) = _fresh(seq(4, 10))
    assert admit(sched, first) == [first.id]
    return first


def test_off_by_default_fills_every_seat(monkeypatch):
    monkeypatch.delenv("ATOM_MNS_SOFT", raising=False)
    sched = scheduler(max_num_seqs=4)
    four = _fresh(*(seq(4, 10 + 100 * i) for i in range(4)))
    assert len(admit(sched, *four)) == 4


def test_soft_cap_holds_a_young_fourth(monkeypatch):
    _soft(monkeypatch)
    sched = scheduler(max_num_seqs=4)
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    assert len(admit(sched, *three)) == 3
    (fourth,) = _fresh(seq(4, 900))
    assert fourth.id not in admit(sched, fourth)
    assert sched._mns_stats["blocks"] >= 1


def test_prefill_probe_stops_at_the_soft_cap(monkeypatch):
    """The prefill probes' admission walk reads the same seat cap as Phase 2,
    so a held rank does not report prefillable work."""
    _soft(monkeypatch)
    sched = scheduler(max_num_seqs=4)
    assert len(admit(sched, *_fresh(*(seq(4, 10 + 100 * i) for i in range(3))))) == 3
    sched.add(*_fresh(seq(4, 900)))
    assert not sched._can_admit_head_prefill(sched._prefill_limits())


def test_age_escape_opens_the_fourth_seat(monkeypatch):
    _soft(monkeypatch, wait_ms=800)
    sched = scheduler(max_num_seqs=4)
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    assert len(admit(sched, *three)) == 3
    fourth = seq(4, 900)
    fourth.arrive_time = time.time() - 1.0
    assert fourth.id in admit(sched, fourth)
    assert sched._mns_stats["escapes"] == 1


def test_depth_escape_opens_the_fourth_seat(monkeypatch):
    _soft(monkeypatch, wait_ms=0, depth=2)
    sched = scheduler(max_num_seqs=4)
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    assert len(admit(sched, *three)) == 3
    waiters = _fresh(seq(4, 900), seq(4, 1000))
    got = admit(sched, *waiters)
    assert waiters[0].id in got and waiters[1].id not in got  # 4 = max_num_seqs
    assert sched._mns_stats["escapes"] == 1


def test_soft_cap_at_or_above_max_is_off(monkeypatch):
    _soft(monkeypatch, soft=4)
    sched = scheduler(max_num_seqs=4)
    assert sched._mns_soft == 0
    four = _fresh(*(seq(4, 10 + 100 * i) for i in range(4)))
    assert len(admit(sched, *four)) == 4


def test_second_tier_off_by_default(monkeypatch):
    _soft(monkeypatch, soft=3, wait_ms=800, depth=0)
    monkeypatch.delenv("ATOM_MNS_SOFT2", raising=False)
    monkeypatch.delenv("ATOM_MNS_ESCAPE2_WAIT_MS", raising=False)
    sched = scheduler(max_num_seqs=6)
    assert sched._mns_soft2 == 0
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    assert len(admit(sched, *three)) == 3
    old = [seq(4, 900 + 100 * i) for i in range(3)]
    for s in old:
        s.arrive_time = time.time() - 1.0
    assert len(admit(sched, *old)) == 3  # one escape opens every seat


def test_second_tier_first_escape_stops_at_soft2(monkeypatch):
    _soft(monkeypatch, soft=3, wait_ms=800, depth=0)
    _tier2(monkeypatch, soft2=4, wait2_ms=2000)
    sched = scheduler(max_num_seqs=6)
    assert sched._mns_soft2 == 4
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    assert len(admit(sched, *three)) == 3
    old = [seq(4, 900 + 100 * i) for i in range(2)]
    for s in old:
        s.arrive_time = time.time() - 1.0  # past 800 ms, not past 2 s
    got = admit(sched, *old)
    assert old[0].id in got and old[1].id not in got
    assert sched._mns_stats["escapes"] == 1 and sched._mns_stats["escapes2"] == 0


def test_second_tier_age_opens_seats_past_soft2(monkeypatch):
    _soft(monkeypatch, soft=3, wait_ms=800, depth=0)
    _tier2(monkeypatch, soft2=4, wait2_ms=2000)
    sched = scheduler(max_num_seqs=6)
    four = _fresh(*(seq(4, 10 + 100 * i) for i in range(4)))
    assert len(admit(sched, *four)) == 3
    four[3].arrive_time = time.time() - 3.0
    late = seq(4, 2000)
    late.arrive_time = time.time() - 3.0
    got = admit(sched, late)
    assert four[3].id in got and late.id in got
    assert sched._mns_stats["escapes2"] == 1


def test_second_tier_out_of_range_is_off(monkeypatch):
    _soft(monkeypatch, soft=3)
    for bad in (3, 6, 2):
        _tier2(monkeypatch, soft2=bad)
        assert scheduler(max_num_seqs=6)._mns_soft2 == 0


def test_decoded_escape_off_by_default(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0)
    sched = scheduler(max_num_seqs=2)
    assert sched._mns_escape_decoded == 0
    first = _running_one(sched)
    _decode(first, 5000)
    (second,) = _fresh(seq(4, 500))
    assert second.id not in admit(sched, second)
    assert sched._mns_stats["decoded"] == 0


def test_decoded_escape_below_threshold_holds(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0, decoded=600)
    sched = scheduler(max_num_seqs=2)
    first = _running_one(sched)
    _decode(first, 599)
    assert not sched._decoded_escape()
    (second,) = _fresh(seq(4, 500))
    assert second.id not in admit(sched, second)
    assert sched._mns_stats["decoded"] == 0


def test_decoded_escape_at_threshold_opens_the_seat(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0, decoded=600)
    sched = scheduler(max_num_seqs=2)
    first = _running_one(sched)
    _decode(first, 600)
    assert sched._decoded_escape()
    (second,) = _fresh(seq(4, 500))
    assert second.id in admit(sched, second)
    assert sched._mns_stats["escapes"] == 1
    assert sched._mns_stats["decoded"] == 1


def test_decoded_escape_needs_every_running_request(monkeypatch):
    _soft(monkeypatch, soft=2, wait_ms=0, depth=0, decoded=50)
    sched = scheduler(max_num_seqs=3)
    a, b = _fresh(seq(4, 10), seq(4, 110))
    assert len(admit(sched, a, b)) == 2
    _decode(a, 80)
    _decode(b, 10)
    assert not sched._decoded_escape()
    (third,) = _fresh(seq(4, 900))
    assert third.id not in admit(sched, third)
    _decode(b, 40)
    assert third.id in admit(sched)


def test_decoded_escape_needs_a_waiter_and_a_runner(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0, decoded=10)
    sched = scheduler(max_num_seqs=2)
    assert not sched._decoded_escape()
    first = _running_one(sched)
    _decode(first, 20)
    assert sched._decoded_escape()
    assert sched._admission_seat_cap() == sched._mns_soft
    assert sched._mns_why is None


def test_age_escape_is_not_counted_as_decoded(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=800, depth=0, decoded=600)
    sched = scheduler(max_num_seqs=2)
    _running_one(sched)
    old = seq(4, 500)
    old.arrive_time = time.time() - 1.0
    assert old.id in admit(sched, old)
    assert sched._mns_why == "age"
    assert sched._mns_stats["decoded"] == 0
