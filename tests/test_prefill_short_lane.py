# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_PREFILL_SHORT_LANE: `Scheduler._short_lane_reserve` and what a pass
does with the reserve.

A running prefill's next chunk leaves part of the pass's prefill budget to the
short requests at the head of the waiting queue; what admission leaves of it
goes to running prefills that got no chunk in the pass.
"""

import itertools
import pathlib
import time
from types import SimpleNamespace

import pytest
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.utils import envs

# A pass's prefill budget, and the grid a chunk the budget cuts short lands on.
BUDGET = 1024
GRID = 64
SHARE = BUDGET // 2
_token = itertools.count(1000)


def _sched(monkeypatch, lane=None, order="cached_first", **config):
    monkeypatch.setenv("ATOM_PREFILL_ORDER", order)
    if lane is not None:
        monkeypatch.setenv("ATOM_PREFILL_SHORT_LANE", str(lane))
    return Scheduler(
        MockConfig(
            **{
                "max_num_seqs": 8,
                "max_num_batched_tokens": BUDGET,
                "num_kvcache_blocks": 8000,
                "max_model_len": 8192,
                **config,
            }
        )
    )


def _request(sched, seq_factory, tokens, waited=0.0):
    """A waiting request of `tokens` prompt tokens no other request shares."""
    seq = seq_factory([next(_token) for _ in range(tokens)])
    sched.add(seq)
    seq.arrive_time = time.time() - waited
    return seq


def _run_pass(sched):
    """One pass as the engine runs it: `{request id: tokens it prefills}` in
    batch order, with every chunk counted as forwarded."""
    batch, seqs = sched.schedule()
    chunks = dict(zip(seqs, (int(n) for n in batch.num_scheduled_tokens)))
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[],
            token_ids=[],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
        batch=batch,
    )
    return chunks


def _schedule(sched):
    """The pass under test: `{request id: tokens it prefills}` in batch order."""
    batch, seqs = sched.schedule()
    return dict(zip(seqs, (int(n) for n in batch.num_scheduled_tokens)))


def _with_long_partial(monkeypatch, seq_factory, lane=None, **kw):
    """A scheduler whose one running request is mid-prefill with more left
    than a pass's whole budget."""
    sched = _sched(monkeypatch, lane, **kw)
    long = _request(sched, seq_factory, 5000)
    assert _run_pass(sched) == {long.id: BUDGET}
    assert long.is_partial_prefill
    return sched, long


def test_off_by_default_the_running_prefill_takes_the_whole_budget(
    monkeypatch, seq_factory
):
    monkeypatch.delenv("ATOM_PREFILL_SHORT_LANE", raising=False)
    sched, long = _with_long_partial(monkeypatch, seq_factory)
    short = _request(sched, seq_factory, 128)

    assert sched._short_lane == 0
    assert _schedule(sched) == {long.id: BUDGET}
    assert list(sched.waiting) == [short]
    assert sched.short_lane_reserved_tokens == 0


def test_short_ready_head_is_admitted_in_the_pass_of_the_long_prefills_chunk(
    monkeypatch, seq_factory
):
    sched, long = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    short = _request(sched, seq_factory, 128)

    # The running prefill leaves exactly what the short one has left.
    assert _schedule(sched) == {long.id: BUDGET - 128, short.id: 128}
    assert not sched.waiting
    assert sched.short_lane_reserved_tokens == 128
    assert sched.short_lane_unused_tokens == 0


def test_running_prefills_shortened_chunk_lands_on_the_chunk_grid(
    monkeypatch, seq_factory
):
    sched, long = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    short = _request(sched, seq_factory, 100)

    # 924 are left to the running prefill, which takes 14 whole grid units.
    assert _schedule(sched) == {long.id: 14 * GRID, short.id: 100}
    assert sched.short_lane_reserved_tokens == 100
    assert sched.short_lane_unused_tokens == BUDGET - 14 * GRID - 100


def test_reserve_sums_the_short_heads_up_to_the_share(monkeypatch, seq_factory):
    sched, long = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    first = _request(sched, seq_factory, 128)
    second = _request(sched, seq_factory, 192)
    third = _request(sched, seq_factory, 256)  # 128 + 192 + 256 > 512: left out

    assert sched._short_lane_reserve(BUDGET) == 320
    assert _schedule(sched) == {long.id: BUDGET - 320, first.id: 128, second.id: 192}
    assert list(sched.waiting) == [third]


def test_head_with_more_left_than_the_share_reserves_nothing(monkeypatch, seq_factory):
    sched, long = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    _request(sched, seq_factory, SHARE + GRID)

    assert sched._short_lane_reserve(BUDGET) == 0
    assert _schedule(sched) == {long.id: BUDGET}
    assert sched.short_lane_reserved_tokens == 0


def test_head_that_does_not_fit_the_pool_reserves_nothing(monkeypatch, seq_factory):
    sched, long = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    short = _request(sched, seq_factory, 128)
    monkeypatch.setattr(sched.block_manager, "can_allocate_memoized", lambda seq: -1)

    assert sched._short_lane_reserve(BUDGET) == 0
    assert _schedule(sched) == {long.id: BUDGET}
    assert list(sched.waiting) == [short]


def test_head_whose_copy_is_in_flight_is_passed_over(monkeypatch, seq_factory):
    sched, _ = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    copying = _request(sched, seq_factory, 128)
    monkeypatch.setattr(
        BlockManager, "copies_shared_prefixes", property(lambda self: True)
    )
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_in_flight", lambda seq: seq is copying
    )

    assert sched._short_lane_reserve(BUDGET) == 0

    # It reserves nothing itself, and the ready request behind it still does.
    _request(sched, seq_factory, 192)
    assert sched._short_lane_reserve(BUDGET) == 192


def test_head_held_at_the_admission_gate_is_passed_over(monkeypatch, seq_factory):
    sched, _ = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    held = _request(sched, seq_factory, 128)
    monkeypatch.setattr(
        sched,
        "kv_connector",
        SimpleNamespace(admission_ready=lambda seq: seq is not held),
    )

    assert sched._short_lane_reserve(BUDGET) == 0

    _request(sched, seq_factory, 192)
    assert sched._short_lane_reserve(BUDGET) == 192


def test_head_past_the_orders_max_wait_reserves_the_whole_share(
    monkeypatch, seq_factory
):
    sched, long = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    aged = _request(sched, seq_factory, 3000, waited=120.0)

    assert sched._short_lane_reserve(BUDGET) == SHARE
    # Its first chunk takes the share: the running prefill no longer holds it
    # off pass after pass.
    assert _schedule(sched) == {long.id: SHARE, aged.id: SHARE}
    assert sched.short_lane_unused_tokens == 0


def test_head_past_the_max_wait_that_does_not_fit_the_pool_reserves_nothing(
    monkeypatch, seq_factory
):
    # 1500 blocks of 4 tokens: the running prefill holds 1250 of them, and
    # the 750 the aged request needs are not there until it has finished.
    sched, long = _with_long_partial(
        monkeypatch, seq_factory, lane=0.5, num_kvcache_blocks=1500
    )
    aged = _request(sched, seq_factory, 3000, waited=120.0)
    assert sched.block_manager.can_allocate_memoized(aged) < 0

    assert sched._short_lane_reserve(BUDGET) == 0
    # Pass after pass the running prefill keeps the whole budget.
    for _ in range(3):
        assert _run_pass(sched) == {long.id: BUDGET}
    assert list(sched.waiting) == [aged]
    assert sched.short_lane_reserved_tokens == 0


def test_reserve_admission_leaves_goes_to_a_running_prefill_without_a_chunk(
    monkeypatch, seq_factory
):
    sched = _sched(monkeypatch, lane=0.5, long_prefill_token_threshold=640)
    first = _request(sched, seq_factory, 5000)
    second = _request(sched, seq_factory, 5000)
    assert _run_pass(sched) == {first.id: 640, second.id: 384}
    assert first.is_partial_prefill and second.is_partial_prefill
    aged = _request(sched, seq_factory, 128, waited=120.0)

    # 512 kept back: `first` takes the other 512 and `second` gets none, the
    # aged request needs only 128, and the 384 it leaves go to `second` after it.
    assert _schedule(sched) == {first.id: 512, aged.id: 128, second.id: 384}
    assert sched.short_lane_reserved_tokens == SHARE
    assert sched.short_lane_unused_tokens == 0


def test_unspent_counts_only_what_no_request_took_in_the_pass(monkeypatch, seq_factory):
    sched, long = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    aged = _request(sched, seq_factory, 128, waited=120.0)

    # The one running prefill has its chunk already and is not extended.
    assert _schedule(sched) == {long.id: SHARE, aged.id: 128}
    assert sched.short_lane_reserved_tokens == SHARE
    assert sched.short_lane_unused_tokens == SHARE - 128


def test_fcfs_order_ignores_the_switch(monkeypatch, seq_factory):
    sched, long = _with_long_partial(monkeypatch, seq_factory, lane=0.5, order="fcfs")
    short = _request(sched, seq_factory, 128)

    assert sched._short_lane == 0
    assert _schedule(sched) == {long.id: BUDGET}
    assert list(sched.waiting) == [short]


def test_prefill_delayer_turns_the_reserve_off(monkeypatch, seq_factory):
    sched, _ = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    _request(sched, seq_factory, 128)
    assert sched._short_lane_reserve(BUDGET) == 128

    monkeypatch.setattr(sched, "prefill_delayer", object())

    assert sched._short_lane_reserve(BUDGET) == 0


def test_scheduling_delay_factor_turns_the_reserve_off(monkeypatch, seq_factory):
    sched, _ = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    _request(sched, seq_factory, 128)
    assert sched._short_lane_reserve(BUDGET) == 128

    # Phase 2 may then not run at all in a pass.
    monkeypatch.setattr(sched, "delay_factor", 0.5)

    assert sched._short_lane_reserve(BUDGET) == 0


def test_no_free_slot_reserves_nothing(monkeypatch, seq_factory):
    sched, _ = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    _request(sched, seq_factory, 128)

    monkeypatch.setattr(sched, "max_num_seqs", len(sched.running))

    assert sched._short_lane_reserve(BUDGET) == 0


@pytest.mark.parametrize(
    ("threshold", "long_chunk"),
    [
        (640, 640),  # the long-prefill cap is the smaller limit
        (960, BUDGET - 128),  # what the lane leaves is
    ],
)
def test_running_prefills_chunk_takes_the_smaller_of_the_cap_and_the_lanes_rest(
    monkeypatch, seq_factory, threshold, long_chunk
):
    sched = _sched(monkeypatch, lane=0.5, long_prefill_token_threshold=threshold)
    long = _request(sched, seq_factory, 5000)
    assert _run_pass(sched) == {long.id: threshold}
    short = _request(sched, seq_factory, 128)

    chunks = _schedule(sched)

    assert chunks == {long.id: long_chunk, short.id: 128}
    assert sum(chunks.values()) <= BUDGET


@pytest.mark.parametrize(
    ("value", "share"), [("0.9", 0.75), ("0.75", 0.75), ("0.25", 0.25), ("0", 0.0)]
)
def test_share_is_capped_at_three_quarters(monkeypatch, value, share):
    assert _sched(monkeypatch, lane=value)._short_lane == share


def test_env_defaults_to_off_rejects_a_negative_share_and_is_documented(monkeypatch):
    monkeypatch.delenv("ATOM_PREFILL_SHORT_LANE", raising=False)
    assert envs.ATOM_PREFILL_SHORT_LANE == 0.0

    monkeypatch.setenv("ATOM_PREFILL_SHORT_LANE", "-0.1")
    with pytest.raises(ValueError, match="ATOM_PREFILL_SHORT_LANE"):
        _ = envs.ATOM_PREFILL_SHORT_LANE

    doc = (
        pathlib.Path(__file__).parents[1] / "docs" / "environment_variables.md"
    ).read_text()
    assert "| **ATOM_PREFILL_SHORT_LANE** | float | 0 |" in doc


def test_status_line_reports_the_windows_kept_and_unspent_tokens(
    monkeypatch, seq_factory, caplog
):
    sched, _ = _with_long_partial(monkeypatch, seq_factory, lane=0.5)
    _request(sched, seq_factory, 128, waited=120.0)
    sched._log_pass_times(busy=True)  # closes the window of the setup pass
    _schedule(sched)

    with caplog.at_level("INFO"):
        sched._log_pass_times(busy=True)

    assert "| short lane: 512 tokens kept, 384 unspent, reserve " in caplog.text

    # The next window starts from zero.
    sched._pass_times.passes = 1
    caplog.clear()
    with caplog.at_level("INFO"):
        sched._log_pass_times(busy=True)
    assert "| short lane: 0 tokens kept, 0 unspent, reserve " in caplog.text
