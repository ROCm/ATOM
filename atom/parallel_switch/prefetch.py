# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""KV warm-up of a server that starts serving after a parallel switch.

Nothing new loads KV here: a warm-up is an ordinary one-token request for a
conversation's last prompt. Its Store hit loads through the connector's load
path as any request's does (``WAITING_FOR_REMOTE_KVS``: not scheduled until
its blocks landed, blocks it owns not evicted), its few uncached tail tokens
prefill, and its blocks stay in the prefix cache for the conversation's next
turn. The server serves from its start; warm-ups run beside, a few at a
time.

``RecentPrompts`` keeps the last prompt of each recent conversation this
server saw (keyed by its first tokens), so a server switched back in warms
up what it was serving; a router may send its own list instead.
"""

from __future__ import annotations

import array
import asyncio
import collections
import logging
from collections.abc import Awaitable, Callable, Sequence

logger = logging.getLogger("atom")

KEY_TOKENS = 64


class RecentPrompts:
    """The latest prompt of the ``capacity`` most recent conversations, at
    most ``budget_tokens`` tokens in all (the oldest go first). A prompt is
    kept as 4-byte ids, not a list of Python ints: recorded for every request
    a server admits, long agentic prompts would otherwise hold GiBs here."""

    def __init__(
        self,
        capacity: int = 512,
        max_tokens: int = 1 << 20,
        budget_tokens: int = 1 << 25,
    ):
        self.capacity = capacity
        self.max_tokens = max_tokens
        self.budget_tokens = budget_tokens
        self._tokens = 0
        self._prompts: collections.OrderedDict[tuple, array.array] = (
            collections.OrderedDict()
        )

    def record(self, token_ids: Sequence[int]) -> None:
        if len(token_ids) < KEY_TOKENS or len(token_ids) > self.max_tokens:
            return
        key = tuple(token_ids[:KEY_TOKENS])
        old = self._prompts.pop(key, None)
        if old is not None:
            self._tokens -= len(old)
        self._prompts[key] = array.array("I", token_ids)
        self._tokens += len(token_ids)
        while self._prompts and (
            len(self._prompts) > self.capacity or self._tokens > self.budget_tokens
        ):
            self._tokens -= len(self._prompts.popitem(last=False)[1])

    def latest(self, n: int) -> list[list[int]]:
        """The ``n`` most recent conversations' prompts, newest first."""
        return [p.tolist() for _, p in zip(range(n), reversed(self._prompts.values()))]

    def __len__(self) -> int:
        return len(self._prompts)


async def warm_up(
    prompts: list[list[int]],
    run_one: Callable[[list[int], int], Awaitable[None]],
    concurrency: int = 4,
) -> dict:
    """Run ``run_one(prompt, i)`` (a one-token request) for each prompt, at
    most ``concurrency`` at a time, in order. Returns counts."""
    sem = asyncio.Semaphore(max(concurrency, 1))
    done = failed = 0

    async def one(i: int, p: list[int]) -> None:
        nonlocal done, failed
        async with sem:
            try:
                await run_one(p, i)
                done += 1
            except Exception as e:  # noqa: BLE001 - a warm-up is best effort
                failed += 1
                logger.debug(f"parallel switch warm-up {i} failed: {e!r}")

    await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))
    return {"warmed": done, "failed": failed}
