# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The warm-up after a parallel switch: recent prompts and bounded replay."""

import asyncio

from atom.parallel_switch.prefetch import KEY_TOKENS, RecentPrompts, warm_up


def _prompt(conv, turn):
    return [conv] * KEY_TOKENS + list(range(turn * 10))


def test_recent_prompts_keep_each_conversations_latest_turn():
    r = RecentPrompts(capacity=2)
    r.record(_prompt(1, 1))
    r.record(_prompt(2, 1))
    r.record(_prompt(1, 3))  # conversation 1 again: its latest, now newest
    assert r.latest(5) == [_prompt(1, 3), _prompt(2, 1)]
    r.record(_prompt(3, 1))  # capacity 2: the oldest conversation goes
    assert r.latest(5) == [_prompt(3, 1), _prompt(1, 3)]
    r.record([7] * (KEY_TOKENS - 1))  # too short to key a conversation
    assert len(r) == 2


def test_warm_up_runs_a_few_at_a_time_and_survives_failures():
    running, peak, seen = 0, 0, []

    async def run_one(p, i):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        if i == 2:
            raise RuntimeError("no KV")
        seen.append(i)

    out = asyncio.run(warm_up([[i] for i in range(9)], run_one, concurrency=3))
    assert out == {"warmed": 8, "failed": 1}
    assert peak == 3 and sorted(seen) == [0, 1, 3, 4, 5, 6, 7, 8]


def test_recent_prompts_stay_within_their_token_budget():
    def prompt(conv):  # 100 tokens
        return [conv] * KEY_TOKENS + list(range(100 - KEY_TOKENS))

    r = RecentPrompts(capacity=10, budget_tokens=3 * 100)
    for conv in range(5):
        r.record(prompt(conv))
    assert len(r) == 3 and r._tokens == 300  # the two oldest went
    assert r.latest(5) == [prompt(4), prompt(3), prompt(2)]
