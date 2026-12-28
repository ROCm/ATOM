# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A prefill rank whose passes leave the grants to the forward they send
(`PoolMidForward`, `poll_fetches(hold_asks=True)`): the real scheduler over the
UMBP pool model, a forward or a dummy after every pass. Every request finishes,
whatever an abort drops, and no block stays held."""

import random
import time

import pytest
from test_umbp_l1_pool import settle
from test_umbp_pool_scheduler import (  # noqa: F401 (a fixture)
    _config,
    _landed,
    _output,
    _scheduler,
    ranks,
)

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.sequence import SequenceStatus


@pytest.mark.parametrize("other", [False, True])
def test_a_pass_with_nothing_else_to_run_takes_the_answers(
    ranks,  # noqa: F811
    monkeypatch,
    seq_factory,
    other,
):
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    monkeypatch.setenv("ATOM_POOL_ASK_PROBE_ONLY", "1")
    monkeypatch.setenv("ATOM_POOL_COPY_INPASS_WAIT_MS", "0")
    peer = BlockManager(_config(), kv_connector=ranks())
    seq = seq_factory(list(range(20)))
    peer.allocate(seq, 0)
    peer.hash_blocks(seq, 20)
    settle(peer.kv.umbp)

    sched = _scheduler(monkeypatch, ranks())
    sched.asks_midforward = True
    pool = sched.block_manager.kv
    sched.add(seq_factory([*range(20), 500]))
    assert not sched._can_admit_head_prefill()  # asks
    [ask] = pool.umbp._asks.values()
    ask.future.result(10)
    if other:
        sched.add(seq_factory([900, 901]))
    sched.schedule()
    # Beside other work the answer waits for the forward that work sends.
    assert bool(pool.umbp._asks) is other


@pytest.mark.parametrize("seed", range(12))
def test_every_request_finishes(ranks, monkeypatch, seq_factory, seed):  # noqa: F811
    for name, value in {
        "ATOM_POOL_ASK_ASYNC": "1",
        "ATOM_POOL_ASK_PROBE_ONLY": "1",
        "ATOM_POOL_EARLY_COPY": "1",
        "ATOM_POOL_COPY_BUDGET": "0.15",
    }.items():
        monkeypatch.setenv(name, value)
    rng = random.Random(seed)
    peer = BlockManager(_config(), kv_connector=ranks())
    prompts = [[1000 * k + i for i in range(20)] for k in range(1, 4)]
    for prompt in prompts:
        seq = seq_factory(prompt)
        peer.allocate(seq, 0)
        peer.hash_blocks(seq, len(prompt))
        peer.deallocate(seq)
    settle(peer.kv.umbp)

    sched = _scheduler(monkeypatch, ranks())
    sched.asks_midforward = True
    pool = sched.block_manager.kv
    todo = [
        seq_factory((rng.choice(prompts) if rng.random() < 0.7 else []) + tail)
        for tail in ([9000 + 50 * n + i for i in range(6)] for n in range(10))
    ]
    left = {seq.id for seq in todo}
    held = 0
    for _ in range(400):
        if todo and rng.random() < 0.6:
            for _ in range(min(len(todo), rng.randint(3, 6))):
                sched.add(todo.pop())
        if sched.waiting and rng.random() < 0.05:
            victim = rng.choice(list(sched.waiting))
            victim.status = SequenceStatus.ABORTED
            left.discard(victim.id)
        held += len(sched.waiting) > pool.copies_in_flight() > 0
        result = sched.schedule()
        # The forward, or a DP dummy, is out: `PoolMidForward._pass`.
        pool.poll_fetches(new_pass=False)
        pool.flush()
        if rng.random() < 0.7:
            _landed(pool)
        for seq in list(result[1].values()) if result else []:
            left.discard(seq.id)
            sched.postprocess(list(sched.running), _output(seq))
            if seq in sched.running:
                sched.running.remove(seq)
                sched.block_manager.deallocate(seq)
        if not left and not todo and not sched.waiting:
            break
    assert not left and not sched.waiting and held
    # Asks and copies of aborted requests end on their own.
    deadline = time.monotonic() + 10
    while pool.copies_in_flight() and time.monotonic() < deadline:
        pool.poll_fetches()
        time.sleep(1e-3)
    assert pool.copies_in_flight() == 0
    assert not pool.umbp._used
