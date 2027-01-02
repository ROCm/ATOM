# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How much prefill a pass of a pipeline takes (ATOM_PP_ADAPTIVE_BUDGET)."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from atom.utils import envs

if TYPE_CHECKING:
    from atom.config import Config
    from atom.model_engine.scheduler import Scheduler


class AdaptivePassBudget:
    """1/div of the new tokens expected of the requests without a first token, rounded
    up to a power of two and kept within [lo, the step's own budget]. A short queue
    then still makes enough passes to keep every stage busy, and a deep one gets full
    passes.

    Expected is their number, held up for about a second after it falls, times a moving
    average of the new tokens seen at admission: what a waiting request finds cached is
    not known yet (a full pass each before the first admission)."""

    def __init__(self, lo: int, div: int) -> None:
        self.lo, self.div = lo, div
        self.count = self.counted_at = 0.0
        self.new_tokens: float | None = None

    def tokens(self, sched: Scheduler, budget: int) -> int:
        """What the next pass may take of `budget`."""
        count = sum(seq.num_tokens == seq.num_prompt_tokens for seq in sched.running)
        for seq in sched._waiting_prefills():
            if sched._requires_atomic_prefill(seq):
                return budget  # it prefills whole or not at all
            count += 1
        now = time.monotonic()
        self.count = max(count, self.count * math.exp(self.counted_at - now))
        self.counted_at = now
        each = budget if self.new_tokens is None else self.new_tokens
        share = math.ceil(self.count * each / self.div)
        return min(budget, max(self.lo, 1 << max(share - 1, 0).bit_length()))

    def admitted(self, new_tokens: int) -> None:
        seen = self.new_tokens
        self.new_tokens = new_tokens if seen is None else 0.8 * seen + 0.2 * new_tokens


def choose_pass_budget(sched: Scheduler, config: Config) -> AdaptivePassBudget | None:
    """None: a pass may take the step's whole budget."""
    spec = envs.ATOM_PP_ADAPTIVE_BUDGET
    if (
        not spec
        or config.pipeline_parallel_size == 1
        or not config.enable_chunked_prefill
    ):
        return None
    lo, _, div = spec.partition(",")
    if not (lo.isdigit() and div.isdigit() and int(div) > 0):
        raise ValueError(f"ATOM_PP_ADAPTIVE_BUDGET={spec!r} is not 'lo,div'")
    # A resumed prompt may recompute rows below where it was (`replay_start`): a pass
    # no wider than those would never move it on.
    bm = sched.block_manager
    recomputed = bm.min_final_prefill_rows + 2 * bm.hash_block_size
    least = sched._chunk_alignment() + recomputed
    return AdaptivePassBudget(max(int(lo), least), int(div))
