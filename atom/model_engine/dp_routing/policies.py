# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DP placement policies and their request-lifecycle hooks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from atom.model_engine.dp_routing.route import Route


class LoadPolicy:
    stateful = False
    router = None

    def __init__(self, lightest: Callable[[], int]) -> None:
        self.lightest = lightest

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        if explicit_rank is not None:
            return Route(explicit_rank, "explicit_total")
        return Route(self.lightest(), "load_balanced_total")

    def charge(self, seq: Any, credit: int) -> int:
        return credit

    def prefilling(self, seq_id: Any) -> bool:
        return False

    def prefill_complete(self, seq_id: Any) -> None:
        pass

    def release(self, seq_id: Any) -> dict:
        return {}

    def reset(self) -> None:
        pass


class SessionPolicy(LoadPolicy):
    """A session stays on the rank that holds its conversation.

    With `rank_reqs` -- given only when the ranks share their KV pools, so a
    session's history follows it -- a session whose rank is crowded moves to
    the emptiest one: its owner runs at least `margin` (a fraction of the mean)
    more requests than the mean while that one runs at least as many fewer.
    Under DP-attention every rank waits for the busiest one's step, and the
    move costs only the copy of its history from the old rank's pool.
    """

    stateful = True

    def __init__(
        self,
        lightest: Callable[[], int],
        select_session: Callable[[str], int],
        owners: dict,
        prompts: dict,
        rank_count: int,
        parent_ignored: Callable[[], None],
        rank_reqs: Callable[[], list[int]] | None = None,
        margin: float = 0.1,
        balance_move: Callable[[str, int], int | None] | None = None,
    ) -> None:
        super().__init__(lightest)
        self.select_session = select_session
        self.owners = owners
        self.prompts = prompts
        self.rank_count = rank_count
        self.parent_ignored = parent_ignored
        self.rank_reqs = rank_reqs
        self.margin = margin
        # P/D decode: the rank a session moves to past the `dp_balance` margin
        # or ATOM_DP_HINT_LOAD_SLACK, its prompt pushed whole by the producer.
        self.balance_move = balance_move

    def _relieve(self, owner: int) -> int | None:
        """The rank a session on crowded `owner` moves to, or None."""
        reqs = self.rank_reqs()[: self.rank_count]
        mean = sum(reqs) / len(reqs)
        slack = max(1.0, self.margin * mean)
        if reqs[owner] < mean + slack:
            return None
        target = min(range(len(reqs)), key=lambda r: (reqs[r], r))
        if reqs[target] > mean - slack:
            return None
        return target

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        session = getattr(seq, "dp_session_id", None)
        if not session:
            return super().select(seq, explicit_rank)
        owner = self.owners.get(session)
        if explicit_rank is not None:
            if owner is not None and owner != explicit_rank:
                self.prompts.pop(session, None)
            owner = explicit_rank
            decision = "explicit_total"
        elif owner is None or not 0 <= owner < self.rank_count:
            owner = self.select_session(session)
            decision = "affinity_new_total"
            if getattr(seq, "dp_parent_session_id", None):
                self.parent_ignored()
        else:
            decision = "affinity_owner_hit_total"
            target = None if self.rank_reqs is None else self._relieve(owner)
            if target is not None:
                owner = target
                decision = "affinity_spill_total"
            elif self.balance_move is not None:
                target = self.balance_move(session, owner)
                if target is not None:
                    owner = target
                    decision = "affinity_moved_total"
                    self.prompts.pop(session, None)
        self.owners[session] = owner
        return Route(owner, decision, self.prompts.get(session, 0))

    def charge(self, seq: Any, credit: int) -> int:
        session = getattr(seq, "dp_session_id", None)
        if session:
            self.prompts[session] = int(getattr(seq, "num_prompt_tokens", 0) or 0)
        return credit

    def reset(self) -> None:
        self.owners.clear()
        self.prompts.clear()


class DecodeCostPolicy(LoadPolicy):
    """P/D decode placement by attention load (``ATOM_DP_DECODE_PLACEMENT=cost``).

    Under DP attention the ranks step in lockstep and every MoE layer waits for
    the rank whose attention finished last, so a decode rank's cost is its
    requests plus its in-flight context (`dp_balance.DpRankBalance.load`).
    Every request goes to the lightest rank. A router's ``data_parallel_rank``
    or the session's previous rank is only a preference: kept while its load
    is within ``margin`` request-equivalents of the lightest. On a P/D decode
    the producer pushes the prompt's KV either way, so a moved turn loses at
    most the push its decode prefix would have saved.
    """

    stateful = True

    DECISIONS = (
        "decode_cost_total",
        "decode_hint_kept_total",
        "decode_hint_overridden_total",
    )

    def __init__(
        self,
        lightest: Callable[[Any], int],
        load: Callable[[int], float],
        owners: dict,
        rank_count: int,
        margin: float = 0.0,
    ) -> None:
        super().__init__(lightest)
        self.load = load
        self.owners = owners
        self.rank_count = rank_count
        self.margin = margin

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        session = getattr(seq, "dp_session_id", None)
        hint = explicit_rank
        if hint is None and session:
            hint = self.owners.get(session)
        if hint is not None and not 0 <= hint < self.rank_count:
            hint = None
        rank = self.lightest(seq)
        if hint is None:
            decision = "decode_cost_total"
        elif hint == rank or self.load(hint) - self.load(rank) <= self.margin:
            rank, decision = hint, "decode_hint_kept_total"
        else:
            decision = "decode_hint_overridden_total"
        if session:
            self.owners[session] = rank
        return Route(rank, decision)

    def reset(self) -> None:
        self.owners.clear()


class PrefixPolicy(LoadPolicy):
    stateful = True

    def __init__(self, router, rank_tokens, rank_reqs, rank_load, lightest) -> None:
        super().__init__(lightest)
        self.router = router
        self.rank_tokens = rank_tokens
        self.rank_reqs = rank_reqs
        self.rank_load = rank_load

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        rank_tokens = self.rank_tokens()
        rank_reqs = self.rank_reqs()
        if explicit_rank is not None:
            placed = self.router.place(seq, explicit_rank, len(rank_tokens))
            return Route(
                explicit_rank, "explicit_total", placed.credit, placed.moved_tokens
            )
        return self.router.select(
            seq, rank_tokens, rank_reqs, self.rank_load, self.lightest
        )

    def charge(self, seq: Any, credit: int) -> int:
        return self.router.charge(seq.id, credit)

    def prefilling(self, seq_id: Any) -> bool:
        return self.router.prefilling(seq_id)

    def prefill_complete(self, seq_id: Any) -> None:
        self.router.prefill_complete(seq_id)

    def release(self, seq_id: Any) -> dict:
        return self.router.release(seq_id)

    def reset(self) -> None:
        self.router.reset()


class ShareCachePolicy(PrefixPolicy):
    """Shared-tier placement; `rank_tokens` is each rank's reported prefill
    backlog, which the router's placement rule scores together with the
    request's work and the in-flight requests (`dp_routing/share_cache.py`)."""

    def charge(self, seq: Any, credit: int) -> int:
        seq.dp_est_cached_tokens = hit = super().charge(seq, credit)
        return hit
