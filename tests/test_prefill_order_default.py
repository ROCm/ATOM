# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The default prefill order (`prefill_order.ARRIVAL_ORDER`) step by step.

`Scheduler._schedule` hands Phase 1 to its prefill order. With
ATOM_PREFILL_SHORT_FIRST_ROWS, ATOM_SCHED_SHORTEST_FIRST_AGE_S and
ATOM_SCHED_PARTIAL_RESERVE_TOKENS unset or 0, and ATOM_PREFILL_SHORTEST_FIRST_CREDIT
unset, that is arrival order, and every step of the scenario below has to be the one
recorded for it: the partial prefills in the order they run in, then `waiting` as it
stands.
"""

from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_prefill_short_first import SWITCHES, _Delayer, _prompt

from atom.model_engine import prefill_order
from atom.model_engine.prefill_order import ARRIVAL_ORDER
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceType


def _scheduler(seq_factory, prefix, balance):
    """Four prompts in arrival order, with `prefix` behind a cached prefix of
    the second one and with `balance` under a DP cost exchange."""
    sched = Scheduler(
        MockConfig(
            max_num_seqs=64,
            num_kvcache_blocks=400,
            kv_cache_block_size=4,
            max_model_len=256,
            max_num_batched_tokens=16,
            long_prefill_token_threshold=8,
            enable_prefix_caching=prefix,
            enable_dp_attention=balance,
            parallel_config=SimpleNamespace(data_parallel_size=2),
        )
    )
    if balance:
        sched.set_prefill_delayer(_Delayer([100.0]))
    if prefix:
        seed = seq_factory(list(range(1000, 1036)))
        sched.block_manager.allocate(seed, 0)
        sched.block_manager.hash_blocks(seed, 36)
        sched.block_manager.deallocate(seed)
    seqs = [
        _prompt(seq_factory, first, length)
        for first, length in [(2000, 40), (1000, 40), (3000, 4), (4000, 28)]
    ]
    for seq in seqs:
        sched.add(seq)
    return sched, seqs


def _step(sched, seqs, tick, balance):
    """One step with the forward's bookkeeping applied: its (request, tokens,
    type) in batch order. With `balance` the delayer holds steps 2 and 5."""
    if balance:
        sched.prefill_delayer.allow = tick not in (2, 5)
    batch, selected = sched.schedule()
    by_id = {s.id: i for i, s in enumerate(seqs)}
    order = [
        (by_id[s.id], int(k), s.type.name)
        for s, k in zip(selected.values(), batch.num_scheduled_tokens)
    ]
    for s, k in zip(selected.values(), batch.num_scheduled_tokens):
        if s.type == SequenceType.PREFILL:
            s.num_cached_tokens += int(k)
            partial = s.num_cached_tokens < s.num_prompt_tokens
            if not partial:
                s.append_token(99)
            if partial != s.is_partial_prefill:
                sched._partial_prefill_count += 1 if partial else -1
                s.is_partial_prefill = partial
    assert sched._partial_prefill_count == sum(
        s.is_partial_prefill for s in sched.running
    )
    return order


# Each step's (request, tokens, type) in batch order, by (prefix, balance).
P, D = "PREFILL", "DECODE"
STEPS = {
    (False, False): [
        [(0, 8, P), (1, 8, P)],
        [(0, 8, P), (1, 8, P)],
        [(0, 8, P), (1, 8, P)],
        [(0, 8, P), (1, 8, P)],
        [(0, 8, P), (1, 8, P)],
        [(2, 4, P), (3, 8, P)],
        [(3, 8, P)],
        [(3, 8, P)],
        [(3, 4, P)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
    ],
    (False, True): [
        [(0, 8, P), (1, 8, P)],
        [(0, 8, P), (1, 8, P)],
        [],
        [(0, 8, P), (1, 8, P)],
        [(0, 8, P), (1, 8, P)],
        [],
        [(0, 8, P), (1, 8, P)],
        [(2, 4, P), (3, 8, P)],
        [(3, 8, P)],
        [(3, 8, P)],
        [(3, 4, P)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
    ],
    (True, False): [
        [(0, 8, P), (1, 4, P), (2, 4, P)],
        [(0, 8, P), (3, 8, P)],
        [(0, 8, P), (3, 8, P)],
        [(0, 8, P), (3, 8, P)],
        [(0, 8, P), (3, 4, P)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
        [(0, 1, D), (1, 1, D), (2, 1, D), (3, 1, D)],
    ],
    # The DP cost estimate counts what admission takes (`_admission_walk`).
    # It used to add the 4-row sliver of request 3 that admission never runs
    # (the aligned chunk is 0), which raised `_balance_prefill_step`'s target
    # enough to let request 2 in at step 1. Without the sliver request 2 waits
    # to step 7 and request 3 prefills at steps 7-10 instead of 3-7.
    (True, True): [
        [(0, 8, P), (1, 4, P)],
        [(0, 8, P)],
        [(1, 1, D)],
        [(0, 8, P)],
        [(0, 8, P)],
        [(1, 1, D)],
        [(0, 8, P)],
        [(2, 4, P), (3, 8, P)],
        [(3, 8, P)],
        [(3, 8, P)],
        [(3, 4, P)],
        [(1, 1, D), (0, 1, D), (2, 1, D), (3, 1, D)],
    ],
}


@pytest.mark.parametrize("explicit_zero", [False, True])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("balance", [False, True])
def test_arrival_order_takes_the_recorded_steps(
    monkeypatch, seq_factory, explicit_zero, prefix, balance
):
    """The switch unset or 0: the scheduler is bound to `ARRIVAL_ORDER`, no
    short-first order is ever built, and each step is the recorded one."""
    for name in (
        *SWITCHES,
        "ATOM_SCHED_SHORTEST_FIRST_AGE_S",
        "ATOM_SCHED_PARTIAL_RESERVE_TOKENS",
        "ATOM_PREFILL_SHORTEST_FIRST_CREDIT",
    ):
        monkeypatch.delenv(name, raising=False)
    if explicit_zero:
        monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_ROWS", "0")
    monkeypatch.setattr(
        prefill_order,
        "ShortFirstOrder",
        lambda *args: pytest.fail("the switch is off"),
    )
    sched, seqs = _scheduler(seq_factory, prefix, balance)
    assert sched.prefill_order is ARRIVAL_ORDER
    for tick, expected in enumerate(STEPS[prefix, balance]):
        assert _step(sched, seqs, tick, balance) == expected, tick


def test_a_scheduler_assembled_without_init_orders_by_arrival():
    """Test stand-ins that never run `Scheduler.__init__` schedule as before."""
    assert Scheduler.__new__(Scheduler).prefill_order is ARRIVAL_ORDER
