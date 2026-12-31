# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_SCHED_SOFT_SEAT_CAP: new requests take a seat only below the soft cap unless the
waiting queue escapes it (oldest wait, queue depth, or every running request
decoded far enough); off by default."""

import time
from types import SimpleNamespace

import pytest
from conftest import MockConfig, _MockHFConfig

from atom.kv_transfer.offload.load_wait import load_wait_tradeoff
from atom.model_engine import soft_seat_cap as soft_seat_cap_module
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus


def scheduler(**overrides):
    return Scheduler(
        MockConfig(
            **{
                "num_kvcache_blocks": 40,
                "enable_rapidserve": False,
                "parallel_config": SimpleNamespace(data_parallel_size=1),
                **overrides,
            }
        )
    )


def seq(n, first=10):
    return Sequence(list(range(first, first + n)), 4)


def admit(sched, *seqs):
    for s in seqs:
        sched.add(s)
    out = sched.schedule()
    return [] if out is None else list(out[1])


def _soft(monkeypatch, soft=3, wait_ms=800, depth=3, decoded=None):
    monkeypatch.setenv("ATOM_SCHED_SOFT_SEAT_CAP", str(soft))
    monkeypatch.setenv("ATOM_SCHED_SOFT_SEAT_ESCAPE_WAIT_MS", str(wait_ms))
    monkeypatch.setenv("ATOM_SCHED_SOFT_SEAT_ESCAPE_DEPTH", str(depth))
    if decoded is None:
        monkeypatch.delenv("ATOM_SCHED_SOFT_SEAT_ESCAPE_DECODED_TOKENS", raising=False)
    else:
        monkeypatch.setenv("ATOM_SCHED_SOFT_SEAT_ESCAPE_DECODED_TOKENS", str(decoded))


def _tier2(monkeypatch, soft2=4, wait2_ms=2000):
    monkeypatch.setenv("ATOM_SCHED_SOFT_SEAT_TIER2", str(soft2))
    monkeypatch.setenv("ATOM_SCHED_SOFT_SEAT_TIER2_WAIT_MS", str(wait2_ms))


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
    monkeypatch.delenv("ATOM_SCHED_SOFT_SEAT_CAP", raising=False)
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
    assert sched.soft_seat_cap.stats.held_passes >= 1


def test_prefill_probe_stops_at_the_soft_cap(monkeypatch):
    """The prefill probes' admission walk reads the same seat cap as Phase 2,
    so a held rank does not report prefillable work."""
    _soft(monkeypatch)
    sched = scheduler(max_num_seqs=4)
    assert len(admit(sched, *_fresh(*(seq(4, 10 + 100 * i) for i in range(3))))) == 3
    sched.add(*_fresh(seq(4, 900)))
    sched.soft_seat_cap.start_step(sched)  # as `schedule()` does first
    assert not sched._can_admit_head_prefill(sched._prefill_limits())


def test_age_escape_opens_the_fourth_seat(monkeypatch):
    _soft(monkeypatch, wait_ms=800)
    sched = scheduler(max_num_seqs=4)
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    assert len(admit(sched, *three)) == 3
    fourth = seq(4, 900)
    fourth.arrive_time = time.time() - 1.0
    assert fourth.id in admit(sched, fourth)
    assert sched.soft_seat_cap.stats.seats_past_cap == 1


def test_depth_escape_opens_the_fourth_seat(monkeypatch):
    _soft(monkeypatch, wait_ms=0, depth=2)
    sched = scheduler(max_num_seqs=4)
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    assert len(admit(sched, *three)) == 3
    waiters = _fresh(seq(4, 900), seq(4, 1000))
    got = admit(sched, *waiters)
    assert waiters[0].id in got and waiters[1].id not in got  # 4 = max_num_seqs
    stats = sched.soft_seat_cap.stats
    assert stats.seats_past_cap == 1 and stats.passes_escaped == 2  # depth 3, 2
    assert stats.held_passes == 0  # stopped at --max-num-seqs, not the soft cap


@pytest.mark.parametrize("soft", [4, 5, -1])
def test_soft_cap_out_of_range_is_refused(monkeypatch, soft):
    _soft(monkeypatch, soft=soft)
    with pytest.raises(ValueError, match="ATOM_SCHED_SOFT_SEAT_CAP must be below"):
        scheduler(max_num_seqs=4)


@pytest.mark.parametrize(
    "name",
    [
        "ATOM_SCHED_SOFT_SEAT_ESCAPE_WAIT_MS",
        "ATOM_SCHED_SOFT_SEAT_ESCAPE_DEPTH",
        "ATOM_SCHED_SOFT_SEAT_ESCAPE_DECODED_TOKENS",
        "ATOM_SCHED_SOFT_SEAT_TIER2_WAIT_MS",
    ],
)
def test_a_negative_escape_value_is_refused(monkeypatch, name):
    _soft(monkeypatch)
    monkeypatch.setenv(name, "-1")
    with pytest.raises(ValueError, match=f"{name} must be 0"):
        scheduler(max_num_seqs=4)


def test_second_tier_off_by_default(monkeypatch):
    _soft(monkeypatch, soft=3, wait_ms=800, depth=0)
    monkeypatch.delenv("ATOM_SCHED_SOFT_SEAT_TIER2", raising=False)
    monkeypatch.delenv("ATOM_SCHED_SOFT_SEAT_TIER2_WAIT_MS", raising=False)
    sched = scheduler(max_num_seqs=6)
    assert sched.soft_seat_cap.tier2_cap == 0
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
    assert sched.soft_seat_cap.tier2_cap == 4
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    assert len(admit(sched, *three)) == 3
    old = [seq(4, 900 + 100 * i) for i in range(2)]
    for s in old:
        s.arrive_time = time.time() - 1.0  # past 800 ms, not past 2 s
    got = admit(sched, *old)
    assert old[0].id in got and old[1].id not in got
    assert (
        sched.soft_seat_cap.stats.seats_past_cap == 1
        and sched.soft_seat_cap.stats.seats_past_tier2 == 0
    )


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
    assert sched.soft_seat_cap.stats.seats_past_tier2 == 1


def test_second_tier_out_of_range_is_refused(monkeypatch):
    _soft(monkeypatch, soft=3)
    for bad in (3, 6, 2, -1):
        _tier2(monkeypatch, soft2=bad)
        with pytest.raises(ValueError, match="ATOM_SCHED_SOFT_SEAT_TIER2 must be"):
            scheduler(max_num_seqs=6)


def test_decoded_escape_off_by_default(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0)
    sched = scheduler(max_num_seqs=2)
    assert sched.soft_seat_cap.escape_decoded_tokens == 0
    first = _running_one(sched)
    _decode(first, 5000)
    (second,) = _fresh(seq(4, 500))
    assert second.id not in admit(sched, second)
    assert sched.soft_seat_cap.stats.seats_by_decoded == 0


def test_decoded_escape_below_threshold_holds(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0, decoded=600)
    sched = scheduler(max_num_seqs=2)
    first = _running_one(sched)
    _decode(first, 599)
    assert not sched.soft_seat_cap.decoded_escape(sched.running)
    (second,) = _fresh(seq(4, 500))
    assert second.id not in admit(sched, second)
    assert sched.soft_seat_cap.stats.seats_by_decoded == 0


def test_decoded_escape_at_threshold_opens_the_seat(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0, decoded=600)
    sched = scheduler(max_num_seqs=2)
    first = _running_one(sched)
    _decode(first, 600)
    assert sched.soft_seat_cap.decoded_escape(sched.running)
    (second,) = _fresh(seq(4, 500))
    assert second.id in admit(sched, second)
    assert sched.soft_seat_cap.stats.seats_past_cap == 1
    assert sched.soft_seat_cap.stats.seats_by_decoded == 1


def test_decoded_escape_needs_every_running_request(monkeypatch):
    _soft(monkeypatch, soft=2, wait_ms=0, depth=0, decoded=50)
    sched = scheduler(max_num_seqs=3)
    a, b = _fresh(seq(4, 10), seq(4, 110))
    assert len(admit(sched, a, b)) == 2
    _decode(a, 80)
    _decode(b, 10)
    assert not sched.soft_seat_cap.decoded_escape(sched.running)
    (third,) = _fresh(seq(4, 900))
    assert third.id not in admit(sched, third)
    _decode(b, 40)
    assert third.id in admit(sched)


def test_decoded_escape_needs_a_waiter_and_a_runner(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0, decoded=10)
    sched = scheduler(max_num_seqs=2)
    assert not sched.soft_seat_cap.decoded_escape(sched.running)
    first = _running_one(sched)
    _decode(first, 20)
    assert sched.soft_seat_cap.decoded_escape(sched.running)
    assert sched.soft_seat_cap.seat_cap(sched) == (1, None)


def test_age_escape_is_not_counted_as_decoded(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=800, depth=0, decoded=600)
    sched = scheduler(max_num_seqs=2)
    _running_one(sched)
    old = seq(4, 500)
    old.arrive_time = time.time() - 1.0
    sched.add(old)
    assert sched.soft_seat_cap.seat_cap(sched) == (2, "age")
    assert old.id in admit(sched)
    assert sched.soft_seat_cap.stats.seats_by_decoded == 0


def test_placeholders_do_not_count_as_decoded(monkeypatch):
    """Speculative placeholders trail the committed tokens until verified; the
    decoded escape counts only committed ones."""
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0, decoded=3)
    sched = scheduler(max_num_seqs=2)
    first = _running_one(sched)
    _decode(first, 3)  # one committed token, two placeholders (as postprocess)
    first.num_placeholder_tokens = 2
    (second,) = _fresh(seq(4, 500))
    assert second.id not in admit(sched, second)
    first.num_placeholder_tokens = 0  # verified: three committed
    assert second.id in admit(sched)
    assert sched.soft_seat_cap.stats.seats_by_decoded == 1


def test_a_refused_admission_is_not_counted(monkeypatch):
    """A seat past the cap counts once, when the request joins `running`, not
    on every admission attempt an allocation refusal sends back."""
    _soft(monkeypatch, soft=1, wait_ms=800, depth=0)
    sched = scheduler(max_num_seqs=2)
    _running_one(sched)
    # The pool's own refusal after the probe said it fits (a small pool makes
    # the probe refuse instead, so the request would never be admitted).
    real, refusals = sched.block_manager.allocate, [False, False]
    sched.block_manager.allocate = lambda *a: (refusals.pop() if refusals else real(*a))
    old = seq(4, 500)
    old.arrive_time = time.time() - 1.0
    assert old.id not in admit(sched, old)
    assert old.id not in admit(sched)
    assert old.id in admit(sched)
    assert sched.soft_seat_cap.stats.seats_past_cap == 1


def test_a_tier2_age_pass_after_a_decoded_one_is_not_decoded(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0, decoded=10)
    _tier2(monkeypatch, soft2=2, wait2_ms=1000)
    sched = scheduler(max_num_seqs=3)
    first = _running_one(sched)
    _decode(first, 10)
    (second,) = _fresh(seq(4, 500))
    assert second.id in admit(sched, second)  # decoded escape, up to tier 2
    stats = sched.soft_seat_cap.stats
    assert stats.seats_by_decoded == 1
    old = seq(4, 900)
    old.arrive_time = time.time() - 2.0  # past the tier-2 wait
    assert old.id in admit(sched, old)
    assert (
        stats.seats_by_decoded == 1
        and stats.seats_past_cap == 2
        and stats.seats_past_tier2 == 1
    )


def test_second_tier_wait_zero_never_opens_past_soft2(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=800, depth=0)
    _tier2(monkeypatch, soft2=2, wait2_ms=0)
    sched = scheduler(max_num_seqs=3)
    _running_one(sched)
    old = [seq(4, 500), seq(4, 900)]
    for s in old:
        s.arrive_time = time.time() - 3600.0
    got = admit(sched, *old)
    assert old[0].id in got and old[1].id not in got
    assert old[1].id not in admit(sched)  # still held: 0 = never past tier 2


def test_held_seconds_add_up_and_reach_the_minute_line(monkeypatch, caplog):
    _soft(monkeypatch, soft=1)
    clock = [1000.0]
    monkeypatch.setattr(
        soft_seat_cap_module, "time", SimpleNamespace(time=lambda: clock[0])
    )
    cap = soft_seat_cap_module.SoftSeatCap(4, 1, 0, 0, 0, 0, 0)
    waiter = seq(4, 500)
    # One request runs; a held step has another waiting at the cap.
    sched = SimpleNamespace(running=[seq(4, 10)], _waiting_prefills=None)

    def at(t, held):
        clock[0] = t
        sched._waiting_prefills = lambda: iter([waiter] if held else [])
        cap.start_step(sched)
        cap.end_step(sched)

    at(1000.0, True)  # the hold opens
    at(1007.0, True)
    at(1012.0, False)  # and closes: 12 s
    at(1020.0, False)  # an unheld pass adds nothing
    assert cap.stats.held_s == 12.0 and cap.stats.held_since is None
    with caplog.at_level("INFO", logger="atom"):
        at(1061.0, False)  # a minute on: the line, hold closed
    assert "held 12.0 s over 2 passes" in caplog.text
    caplog.clear()
    at(1100.0, True)
    with caplog.at_level("INFO", logger="atom"):
        at(1125.0, True)  # a minute on again, hold still open since 1100
    assert "held 37.0 s over 4 passes" in caplog.text
    assert cap.stats.held_s == 12.0


def test_startup_line_says_never_past_tier2_at_wait_zero(monkeypatch, caplog):
    _soft(monkeypatch, soft=1)
    _tier2(monkeypatch, soft2=2, wait2_ms=0)
    with caplog.at_level("INFO", logger="atom"):
        scheduler(max_num_seqs=3)
    assert "up to 2, the rest never" in caplog.text
    caplog.clear()
    monkeypatch.delenv("ATOM_SCHED_SOFT_SEAT_TIER2")
    with caplog.at_level("INFO", logger="atom"):
        scheduler(max_num_seqs=3)
    assert "Soft seat cap" in caplog.text and "the rest" not in caplog.text


@pytest.mark.parametrize(
    "config, what",
    [
        ({"enable_rapidserve": True}, "--enable-rapidserve"),
        (
            {"parallel_config": SimpleNamespace(data_parallel_size=2)},
            "data parallelism",
        ),
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        (
            {"kv_transfer_config": {"kv_connector": "mooncake", "kv_role": "kv_both"}},
            "prefill/decode disaggregation",
        ),
    ],
)
def test_refuses_a_server_it_does_not_apply_to(monkeypatch, config, what):
    _soft(monkeypatch, soft=1)
    with pytest.raises(
        ValueError, match=f"ATOM_SCHED_SOFT_SEAT_CAP does not apply with {what}"
    ):
        scheduler(max_num_seqs=2, **config)


@pytest.mark.parametrize(
    "config, env",
    [
        ({"enable_mixed_prefill_decode": True}, {}),
        (
            {},
            {
                "ATOM_PREFILL_SHORT_FIRST_ROWS": "8",
                "ATOM_PREFILL_SHORT_FIRST_LONG_ROWS": "16",
            },
        ),
        ({}, {"ATOM_SCHED_SHORTEST_FIRST_AGE_S": "30"}),
        ({"scheduler_delay_factor": 0.5}, {}),
    ],
)
def test_soft_cap_holds_beside_the_other_admission_switches(monkeypatch, config, env):
    _soft(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    sched = scheduler(max_num_seqs=4, **config)
    three = _fresh(*(seq(4, 10 + 100 * i) for i in range(3)))
    for s in three:
        sched.add(s)
    for _ in range(4):  # the delay factor may hold a pass
        sched.schedule()
    assert len(sched.running) == 3
    (fourth,) = _fresh(seq(4, 900))
    sched.add(fourth)
    for _ in range(4):
        sched.schedule()
    assert fourth in sched.waiting and len(sched.running) == 3


def test_the_seat_cap_is_read_once_per_step(monkeypatch):
    """The admit policy's free slots, its probe and Phase 2 share one reading."""
    _soft(monkeypatch)
    sched = scheduler(max_num_seqs=4)
    sched.prefill_delayer = SimpleNamespace(
        protects_decode=lambda count: False,
        max_queue_ms=None,
        should_allow_prefill=lambda **kw: PrefillDecision(
            allow=True, prefillable_ranks=1
        ),
    )
    calls = []
    real = sched.soft_seat_cap.seat_cap
    sched.soft_seat_cap.seat_cap = lambda *a: calls.append(1) or real(*a)
    assert len(admit(sched, *_fresh(*(seq(4, 10 + 100 * i) for i in range(3))))) == 3
    assert len(calls) == 1
    admit(sched, *_fresh(seq(4, 900)))
    assert len(calls) == 2


def test_the_depth_escape_reads_only_depth_entries(monkeypatch):
    _soft(monkeypatch, wait_ms=0, depth=3)
    sched = scheduler(max_num_seqs=4)

    class Unread:
        @property
        def status(self):
            raise AssertionError("read past the depth")

    sched.waiting.extend([*_fresh(*(seq(4, 10 + 100 * i) for i in range(3))), Unread()])
    assert sched.soft_seat_cap.seat_cap(sched) == (4, "depth")


def test_the_admit_policy_is_told_the_seats_the_soft_cap_leaves(monkeypatch):
    _soft(monkeypatch, soft=2, wait_ms=0, depth=0)
    sched = scheduler(max_num_seqs=4)
    _running_one(sched)
    seen = []
    sched.prefill_delayer = SimpleNamespace(
        protects_decode=lambda count: False,
        max_queue_ms=None,
        should_allow_prefill=lambda **kw: seen.append(kw)
        or PrefillDecision(allow=False, prefillable_ranks=0),
    )
    for s in _fresh(seq(4, 500), seq(4, 900)):
        sched.add(s)
    sched.schedule()
    assert seen[0]["free_slots"] == 1  # 2 - 1 running, not 4 - 1
    assert seen[0]["admittable_requests"] == 1


def test_a_tier_load_wait_counts_no_seat_while_the_soft_cap_holds(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0)
    sched = scheduler(max_num_seqs=2)
    _running_one(sched)
    (loading,) = _fresh(seq(4, 500))
    sched.add(loading)
    loading.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert sched._still_loading(loading)
    assert load_wait_tradeoff(sched, [loading]) == (0, 1)  # no seat: no gain


def test_a_preempted_request_takes_its_seat_back_by_age(monkeypatch):
    """A preempted request keeps its arrival time, so once it has waited past
    the age bound since it arrived it escapes the cap as soon as it is back."""
    _soft(monkeypatch, soft=1, wait_ms=800, depth=0)
    sched = scheduler(max_num_seqs=2)
    _running_one(sched)
    old = seq(4, 500)
    old.arrive_time = time.time() - 1.0
    assert old.id in admit(sched, old)
    sched.preempt(old)
    assert old in sched.waiting
    assert sched.soft_seat_cap.seat_cap(sched) == (2, "age")
    assert old.id in admit(sched)


def _shortest_first_scheduler(**overrides):
    """A scheduler whose config selects the shortest-first admission policy."""
    return scheduler(
        hf_config=_MockHFConfig(
            model_type="muse_spark_text",
            architectures=["MuseSparkForConditionalGeneration"],
        ),
        **overrides,
    )


def test_a_held_step_keeps_the_waiting_order_under_shortest_first(monkeypatch):
    # The shortest-first admission must stop at the soft cap before it takes a
    # request out of the middle of `waiting`, or a held step would still move
    # the shortest request to the head.
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0)
    sched = _shortest_first_scheduler(max_num_seqs=4)
    _running_one(sched)
    long, short = _fresh(seq(40, 500), seq(4, 900))
    scheduled = admit(sched, long, short)
    assert long.id not in scheduled and short.id not in scheduled
    assert [s.id for s in sched.waiting] == [long.id, short.id]
    assert sched.soft_seat_cap.stats.held_passes == 1  # held by the soft cap


def test_parked_tier_loads_open_no_seat(monkeypatch):
    # Requests parked for a tier load are not ready to take a seat: neither the
    # depth escape nor the age escape counts them.
    _soft(monkeypatch, soft=1, wait_ms=800, depth=2)
    sched = scheduler(max_num_seqs=4)
    _running_one(sched)
    parked = [seq(4, 500 + 100 * i) for i in range(3)]
    for s in parked:
        s.arrive_time = time.time() - 1.0
        s.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting.append(s)
    assert sched.soft_seat_cap.seat_cap(sched) == (1, None)


def test_a_kv_stop_below_the_soft_cap_is_not_counted_as_held(monkeypatch):
    # Only the seat-cap stop counts as held: a head the KV pool cannot hold
    # yet stops the pass with seats still free under the soft cap.
    _soft(monkeypatch, soft=3, wait_ms=0, depth=0)
    sched = scheduler(max_num_seqs=4, num_kvcache_blocks=10)
    (big,) = _fresh(seq(24, 10))
    assert admit(sched, big) == [big.id]  # 6 of 10 blocks
    (head,) = _fresh(seq(20, 500))  # 5 blocks: fits only once `big` is done
    assert head.id not in admit(sched, head)
    assert sched.soft_seat_cap.stats.held_passes == 0


def test_a_full_house_under_shortest_first_is_not_counted_as_held(monkeypatch):
    # The escape opened every seat, so a stop at --max-num-seqs is not the
    # soft cap's doing.
    _soft(monkeypatch, soft=1, wait_ms=0, depth=2)
    sched = _shortest_first_scheduler(max_num_seqs=2)
    _running_one(sched)
    long, short = _fresh(seq(40, 500), seq(4, 900))
    assert admit(sched, long, short) == [short.id]  # shortest first, last seat
    (third,) = _fresh(seq(4, 1000))
    assert third.id not in admit(sched, third)
    assert sched.soft_seat_cap.seat_cap(sched) == (2, "depth")
    assert sched.soft_seat_cap.stats.held_passes == 0


def _holding_delayer(sched):
    sched.prefill_delayer = SimpleNamespace(
        protects_decode=lambda count: False,
        max_queue_ms=None,
        should_allow_prefill=lambda **kw: PrefillDecision(
            allow=False, prefillable_ranks=0
        ),
    )


def test_a_pass_the_admit_policy_holds_at_the_cap_counts_as_held(monkeypatch):
    # The seats are full at the cap and a request waits: the cap holds it
    # whether or not the admit policy also holds the pass, so the held time
    # keeps running.
    _soft(monkeypatch, soft=1, wait_ms=0, depth=0)
    sched = scheduler(max_num_seqs=2)
    _running_one(sched)
    (second,) = _fresh(seq(4, 500))
    assert second.id not in admit(sched, second)
    stats = sched.soft_seat_cap.stats
    assert stats.held_passes == 1 and stats.held_since is not None
    _holding_delayer(sched)
    assert second.id not in admit(sched)
    assert stats.held_passes == 2 and stats.held_since is not None
    assert stats.passes_escaped == 0  # a held pass is not an escaped one


def test_a_pass_the_admit_policy_holds_below_the_cap_is_not_held(monkeypatch):
    _soft(monkeypatch, soft=2, wait_ms=0, depth=0)
    sched = scheduler(max_num_seqs=3)
    _running_one(sched)
    _holding_delayer(sched)
    (second,) = _fresh(seq(4, 500))
    assert second.id not in admit(sched, second)
    assert sched.soft_seat_cap.stats.held_passes == 0


def test_no_tier2_seats_are_counted_without_a_second_tier(monkeypatch):
    _soft(monkeypatch, soft=1, wait_ms=800, depth=0)
    sched = scheduler(max_num_seqs=3)
    _running_one(sched)
    old = seq(4, 500)
    old.arrive_time = time.time() - 1.0
    assert old.id in admit(sched, old)
    stats = sched.soft_seat_cap.stats
    assert stats.seats_past_cap == 1 and stats.seats_past_tier2 == 0


def test_an_aborted_runner_does_not_hold_the_decoded_escape(monkeypatch):
    # An aborted request stays in `running` until reclaimed: its few tokens do
    # not keep the decoded escape shut for the ones that did decode.
    _soft(monkeypatch, soft=2, wait_ms=0, depth=0, decoded=10)
    sched = scheduler(max_num_seqs=3)
    a, b = _fresh(seq(4, 10), seq(4, 110))
    assert len(admit(sched, a, b)) == 2
    _decode(a, 10)
    sched.add(*_fresh(seq(4, 900)))
    assert sched.soft_seat_cap.seat_cap(sched) == (2, None)
    assert sched.abort_request(b.id)
    assert sched.soft_seat_cap.seat_cap(sched) == (3, "decoded")


def test_requests_held_by_a_drain_trip_no_escape(monkeypatch):
    # The escapes read the requests admission could take now
    # (`_waiting_prefills`): a drain holds these back, so neither the depth
    # nor the age escape opens a seat for them.
    _soft(monkeypatch, soft=1, wait_ms=800, depth=2)
    sched = scheduler(max_num_seqs=4)
    _running_one(sched)
    old = [seq(4, 500 + 100 * i) for i in range(3)]
    for s in old:
        s.arrive_time = time.time() - 1.0
        sched.add(s)
    assert sched.soft_seat_cap.seat_cap(sched) == (4, "depth")
    sched.admission_closed = True
    assert sched.soft_seat_cap.seat_cap(sched) == (1, None)


def test_a_tier_load_wait_does_not_fix_the_next_steps_limit(monkeypatch):
    # The load wait runs before `schedule()` and reads the seats the cap would
    # leave then; a request that comes due during the wait takes its seat on
    # the step right after it, not one later.
    _soft(monkeypatch, soft=1, wait_ms=800, depth=0)
    sched = scheduler(max_num_seqs=3)
    _running_one(sched)
    (loading,) = _fresh(seq(4, 500))
    sched.add(loading)
    loading.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert load_wait_tradeoff(sched, [loading])[0] == 0  # no seat: no gain
    sched.waiting.remove(loading)
    due = seq(4, 900)
    due.arrive_time = time.time() - 1.0
    assert due.id in admit(sched, due)
