# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests for the ATOM-owned Muse admission policy.

The policy only decides which step a waiting prefill enters; these tests pin
(a) the stock per-concurrency limits, (b) the interval/debt state machine and
the low-decode-seat bypass, (c) take_shortest / note_fresh_admission ordering
and bypass bookkeeping, and (d) the Scheduler picking its policy from
max_num_seqs.
"""

from __future__ import annotations

import random
from collections import deque
from types import SimpleNamespace

import pytest
from conftest import MockConfig, _MockHFConfig

from atom.config import is_muse_spark_hf
from atom.model_engine.scheduler import Scheduler
from atom.models.muse_spark.admission_policy import (
    ADMISSION_LIMIT_TIERS,
    MAX_BYPASSES,
    MAX_CONSECUTIVE,
    STOCK_INTERVAL,
    STOCK_MIN_DECODING,
    STREAM_INTERVAL,
    TINY_RESUME_TOKENS,
    MuseAdmissionPolicy,
    admission_limits,
)


def test_constants_are_the_stock_admission_point():
    assert (STOCK_INTERVAL, STOCK_MIN_DECODING, MAX_CONSECUTIVE) == (96, 7, 1)
    assert MAX_BYPASSES == 8
    assert TINY_RESUME_TOKENS == 512
    assert STREAM_INTERVAL == 60


def test_concurrency_tiers_scale_the_admission_limits():
    # The tiers match the serving concurrency points: <= 12 uses 104/6, 13 uses
    # 108/7, <= 16 keeps 96/7, <= 30 uses 76/10, <= 36 uses 68/10, <= 48 uses
    # 48/14, and > 48 uses 36/16.
    expected = {
        1: (104, 6),
        4: (104, 6),
        12: (104, 6),
        13: (108, 7),
        14: (96, 7),
        16: (96, 7),
        17: (76, 10),
        22: (76, 10),
        28: (76, 10),
        30: (76, 10),
        32: (68, 10),
        36: (68, 10),
        37: (48, 14),
        40: (48, 14),
        44: (48, 14),
        48: (48, 14),
        49: (36, 16),
        56: (36, 16),
        512: (36, 16),
    }
    for max_num_seqs, limits in expected.items():
        assert admission_limits(max_num_seqs) == limits
        assert MuseAdmissionPolicy.for_max_num_seqs(max_num_seqs).limits == (
            *limits,
            MAX_CONSECUTIVE,
        )
    assert [upper for upper, _ in ADMISSION_LIMIT_TIERS] == [
        12,
        13,
        16,
        30,
        36,
        48,
        None,
    ]


def test_initial_policy_allows_a_waiting_prefill():
    policy = MuseAdmissionPolicy()
    assert policy.debt == 0 and policy.consecutive == 0
    assert policy.allow(available=0, waiting_ids=[]) is True
    assert policy.allow(available=10, waiting_ids=[1]) is True


@pytest.mark.parametrize(
    "hf_config, expected",
    [
        (SimpleNamespace(model_type="muse_spark", architectures=None), True),
        (
            SimpleNamespace(
                model_type="", architectures=["MuseSparkForConditionalGeneration"]
            ),
            True,
        ),
        (
            SimpleNamespace(
                model_type="wrapper",
                text_config=SimpleNamespace(model_type="muse_spark_text"),
            ),
            True,
        ),
        (SimpleNamespace(model_type="deepseek_v4", architectures=["X"]), False),
        (None, False),
    ],
)
def test_muse_spark_is_told_by_architecture_or_model_type(hf_config, expected):
    assert is_muse_spark_hf(hf_config) is expected


def test_a_prefill_charges_the_interval_and_holds_the_next_one():
    policy = MuseAdmissionPolicy()
    policy.note_prefill({1}, available=10)
    assert policy.debt == STOCK_INTERVAL
    assert policy.consecutive == 1
    assert policy.force_interval is False
    assert policy.allow(available=10, waiting_ids=[2]) is False
    for step in range(STOCK_INTERVAL - 1):
        policy.note_decode([2], blocked=True)
        assert policy.debt == STOCK_INTERVAL - 1 - step
        assert policy.allow(available=10, waiting_ids=[2]) is False
    assert policy.held[2] == STOCK_INTERVAL - 1
    policy.note_decode([2], blocked=True)
    assert policy.debt == 0
    assert policy.held[2] == STOCK_INTERVAL
    assert policy.allow(available=10, waiting_ids=[2]) is True


def test_a_held_waiter_at_the_interval_forces_the_next_interval():
    policy = MuseAdmissionPolicy()
    policy.note_prefill({1}, available=10)
    for _ in range(STOCK_INTERVAL):
        policy.note_decode([2], blocked=True)
    assert policy.held[2] == STOCK_INTERVAL and policy.debt == 0

    policy.note_prefill({3}, available=10)
    assert policy.debt == STOCK_INTERVAL
    assert policy.force_interval is True
    assert policy.allow(available=10, waiting_ids=[2]) is False

    policy.note_decode([2], blocked=False)
    assert policy.force_interval is True and policy.debt == STOCK_INTERVAL - 1
    for _ in range(STOCK_INTERVAL - 1):
        policy.note_decode([2], blocked=False)
    assert policy.debt == 0 and policy.force_interval is False
    assert policy.allow(available=10, waiting_ids=[2]) is True


def test_low_decode_seats_allow_a_bypass_bounded_by_max_consecutive():
    policy = MuseAdmissionPolicy()
    policy.note_prefill({1}, available=0)  # no seats: consecutive stays 0
    assert policy.debt == STOCK_INTERVAL and policy.consecutive == 0
    assert policy.allow(available=STOCK_MIN_DECODING - 1, waiting_ids=[2]) is True
    policy.note_decode([], blocked=False)
    assert policy.debt == STOCK_INTERVAL - 1 and policy.consecutive == 0
    assert policy.allow(available=STOCK_MIN_DECODING - 1, waiting_ids=[2]) is True

    policy.note_prefill({3}, available=STOCK_MIN_DECODING - 1)
    assert policy.consecutive == 1
    assert policy.allow(available=STOCK_MIN_DECODING - 1, waiting_ids=[2]) is False
    assert policy.allow(available=STOCK_MIN_DECODING, waiting_ids=[2]) is False


def test_allow_drops_the_state_of_requests_no_longer_waiting():
    policy = MuseAdmissionPolicy()
    policy.held = {1: 3, 2: 4}
    policy.bypassed = {1: 2, 3: 5}
    assert policy.allow(available=10, waiting_ids=[2]) is True
    assert policy.held == {2: 4}
    assert policy.bypassed == {}


def test_blocked_decodes_clamp_held_at_the_interval():
    policy = MuseAdmissionPolicy()
    for _ in range(STOCK_INTERVAL + 20):
        policy.note_decode([4], blocked=True)
    assert policy.held[4] == STOCK_INTERVAL
    assert policy.debt == 0
    policy.note_decode([4], blocked=False)
    assert policy.held[4] == STOCK_INTERVAL
    assert policy.allow(available=10, waiting_ids=[4]) is True


def test_note_prefill_resets_consecutive_without_available_seats():
    policy = MuseAdmissionPolicy()
    policy.note_prefill({1}, available=10)
    assert policy.consecutive == 1
    policy.note_prefill({2}, available=0)
    assert policy.consecutive == 0


class _BlockStub:
    hash_block_size = 64

    def __init__(self, hbm):
        self._hbm = hbm

    def can_allocate_memoized(self, seq):
        return self._hbm[seq.id]


class _ConnectorStub:
    def __init__(self, tier):
        self._tier = tier

    def peek_prefix_for_order(self, seq):
        return self._tier[seq.id]


class _SchedStub:
    def __init__(self, seqs, hbm=None, tier=None, resume=None):
        self.waiting = deque(seqs)
        self.block_manager = _BlockStub(hbm or {})
        self.kv_connector = _ConnectorStub(tier or {})
        self._resume = resume or {}

    def _is_admittable_prefill(self, seq):
        return getattr(seq, "admittable", True)

    def _tier_waiter_resume(self, seq):
        return self._resume.get(seq.id)


def _seq(seq_id, num_tokens=100, admittable=True):
    return SimpleNamespace(id=seq_id, num_tokens=num_tokens, admittable=admittable)


def test_take_shortest_pops_the_only_waiter_even_if_not_admittable():
    seq = _seq(1, admittable=False)
    scheduler = _SchedStub([seq])
    policy = MuseAdmissionPolicy()
    assert policy.take_shortest(scheduler) is seq
    assert not scheduler.waiting and policy.oldest is None


def test_take_shortest_pops_an_inadmissible_head():
    head, other = _seq(1, admittable=False), _seq(2)
    scheduler = _SchedStub([head, other])
    policy = MuseAdmissionPolicy()
    assert policy.take_shortest(scheduler) is head
    assert list(scheduler.waiting) == [other]
    assert policy.oldest is None


def test_take_shortest_prefers_a_resumed_tier_waiter():
    ordinary = _seq(10, num_tokens=10)
    resumed = _seq(11, num_tokens=4096)
    scheduler = _SchedStub(
        [ordinary, resumed],
        hbm={10: 1, 11: 1},
        tier={10: 0, 11: 0},
        resume={11: object()},
    )
    policy = MuseAdmissionPolicy()
    assert policy.take_shortest(scheduler) is resumed
    assert policy.oldest == 10
    assert list(scheduler.waiting) == [ordinary]


def test_take_shortest_skips_negative_hbm_and_falls_back_to_the_head():
    head, second = _seq(1), _seq(2)
    scheduler = _SchedStub([head, second], hbm={1: -1, 2: -1}, tier={1: 0, 2: 0})
    policy = MuseAdmissionPolicy()
    assert policy.take_shortest(scheduler) is head
    assert policy.oldest is None
    assert list(scheduler.waiting) == [second]


def test_take_shortest_orders_ordinary_waiters_by_remaining_tokens():
    first = _seq(1, num_tokens=500)
    second = _seq(2, num_tokens=300)
    third = _seq(3, num_tokens=200)
    scheduler = _SchedStub(
        [first, second, third],
        hbm={1: 2, 2: 1, 3: 0},  # blocks of 64 tokens
        tier={1: 0, 2: 256, 3: 0},
    )
    policy = MuseAdmissionPolicy()
    assert policy.take_shortest(scheduler) is second
    assert policy.oldest == 1  # first eligible non-resumed candidate
    assert list(scheduler.waiting) == [first, third]


def test_take_shortest_protects_a_waiter_after_max_bypasses():
    old = _seq(1, num_tokens=1000)
    short = _seq(2, num_tokens=10)
    hbm = {1: 0, 2: 0}
    tier = {1: 0, 2: 0}
    policy = MuseAdmissionPolicy()
    policy.bypassed = {1: MAX_BYPASSES - 1}
    scheduler = _SchedStub([old, short], hbm=hbm, tier=tier)
    assert policy.take_shortest(scheduler) is short

    policy = MuseAdmissionPolicy()
    policy.bypassed = {1: MAX_BYPASSES}
    scheduler = _SchedStub([old, short], hbm=hbm, tier=tier)
    assert policy.take_shortest(scheduler) is old
    policy.note_fresh_admission(old.id)
    assert policy.oldest is None and 1 not in policy.bypassed


def test_note_fresh_admission_charges_only_the_passed_over_oldest():
    policy = MuseAdmissionPolicy()
    policy.oldest = 5
    policy.bypassed = {5: MAX_BYPASSES - 1, 7: 1}
    policy.note_fresh_admission(7)
    assert policy.bypassed == {5: MAX_BYPASSES}
    assert policy.oldest is None
    policy.oldest = 5
    policy.note_fresh_admission(8)
    assert policy.bypassed[5] == MAX_BYPASSES


def test_scheduler_picks_the_policy_from_max_num_seqs():
    for max_num_seqs, limits in (
        (4, (104, 6, 1)),
        (12, (104, 6, 1)),
        (13, (108, 7, 1)),
        (14, (96, 7, 1)),
        (28, (76, 10, 1)),
        (36, (68, 10, 1)),
        (40, (48, 14, 1)),
        (48, (48, 14, 1)),
        (56, (36, 16, 1)),
    ):
        scheduler = Scheduler(MockConfig(max_num_seqs=max_num_seqs))
        assert isinstance(scheduler.admission_policy, MuseAdmissionPolicy)
        assert scheduler.admission_policy.limits == limits


def test_scheduler_applies_the_policy_to_muse_models_only():
    muse = Scheduler(
        MockConfig(
            hf_config=_MockHFConfig(
                model_type="muse_spark_text",
                architectures=["MuseSparkForConditionalGeneration"],
            )
        )
    )
    other = Scheduler(MockConfig())
    assert muse._muse_admission is True
    assert other._muse_admission is False


def test_random_event_stream_keeps_policy_invariants():
    rng = random.Random(20261216)
    policy = MuseAdmissionPolicy()
    waiting = set()
    next_id = 0
    for _ in range(600):
        op = rng.choices(
            ("arrive", "gone", "allow", "prefill", "decode"),
            weights=(2, 1, 4, 1, 4),
        )[0]
        if op == "arrive":
            waiting.add(next_id)
            next_id += 1
        elif op == "gone" and waiting:
            waiting.discard(rng.choice(sorted(waiting)))
        elif op == "allow":
            ids = sorted(waiting)
            assert isinstance(policy.allow(rng.randint(0, 14), ids), bool)
            assert set(policy.held) <= set(ids)
            assert set(policy.bypassed) <= set(ids)
        elif op == "prefill":
            available = rng.randint(0, 14)
            admitted = {i for i in sorted(waiting) if rng.random() < 0.4}
            before_consecutive = policy.consecutive
            overdue = max(policy.held.values(), default=0) >= STOCK_INTERVAL
            policy.note_prefill(admitted, available)
            waiting.difference_update(admitted)
            assert policy.debt == STOCK_INTERVAL
            assert policy.consecutive == (before_consecutive + 1 if available else 0)
            assert policy.force_interval is (
                overdue and policy.consecutive >= MAX_CONSECUTIVE
            )
        else:
            debt_before = policy.debt
            ids = sorted(waiting)
            blocked = rng.random() < 0.5
            policy.note_decode(ids, blocked=blocked)
            assert policy.debt == max(0, debt_before - 1)
            assert policy.consecutive == 0
            if not policy.debt:
                assert policy.force_interval is False
        assert 0 <= policy.debt <= STOCK_INTERVAL
        assert all(0 < n <= STOCK_INTERVAL for n in policy.held.values())
        assert all(0 <= n <= MAX_BYPASSES for n in policy.bypassed.values())
        assert policy.force_interval in (True, False)
