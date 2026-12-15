# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DP placement policies and their request-lifecycle hooks."""

from __future__ import annotations

import functools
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


def tier_move_credit(tier: Any) -> Callable[[int, int], int]:
    """`SessionPolicy.moved_credit` for a history an offload tier loads: its
    load floor and chunk, as shared-prefix routing counts them."""
    # A compacted history can outrun the new prompt.
    return lambda history, prompt: tier.loadable_tokens(0, min(history, prompt), prompt)


def session_move_credit(
    config: Any, margin: float | None
) -> Callable[[int, int], int] | None:
    """`SessionPolicy.moved_credit` for a manager whose sessions may move
    (`margin` set), or None to credit the whole history. A pool copied
    between ranks (umbp_pool) moves all of it; an offload Store that set the
    margin loads what its tier serves. A Store offers a margin only for a role
    that loads, so its tier loads (`mooncake_store.config.pool_sharing`)."""
    if margin is None:
        return None
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    source = KVConnectorFactory.pool_sharing_source(config)
    if not KVConnectorFactory.is_offload_backend(source):
        return None
    return tier_move_credit(KVConnectorFactory.offload_tier(config))


def with_move_credit(
    factory: Callable[..., Any], config: Any, margin: float | None
) -> Callable[..., Any]:
    """`factory` (what a manager builds its session policy with) with
    `moved_credit` bound from `session_move_credit`, or `factory` itself when a
    moved session is credited its whole history."""
    credit = session_move_credit(config, margin)
    if credit is None:
        return factory
    return functools.partial(factory, moved_credit=credit)


class SessionPolicy(LoadPolicy):
    """A session stays on the rank that holds its conversation.

    With `rank_reqs` -- given only when the ranks share their KV pools, so a
    session's history follows it -- a session whose rank is crowded moves to
    the emptiest one: its owner runs at least `margin` (a fraction of the mean)
    more requests than the mean while that one runs at least as many fewer.
    Under DP-attention every rank waits for the busiest one's step, and the
    move costs only obtaining its history from the shared pool: a copy from
    the old rank's pool (umbp_pool), or a load of the saved chunks a Store
    tier serves, the rest recomputed (mooncake_store).

    `moved_credit(history, prompt)`: the tokens of a moved session's history
    the new rank loads (a tier's load floor and chunk); None credits it all.
    It assumes a cold new rank: the rank's own cached prefix is not counted,
    and the floor is taken on the whole history, not on what lies past that
    prefix. On a partly warm rank it can be off by up to a floor or a chunk.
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
        moved_credit: Callable[[int, int], int] | None = None,
    ) -> None:
        super().__init__(lightest)
        self.select_session = select_session
        self.owners = owners
        self.prompts = prompts
        self.rank_count = rank_count
        self.parent_ignored = parent_ignored
        self.rank_reqs = rank_reqs
        self.margin = margin
        self.moved_credit = moved_credit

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
        credit = None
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
                if self.moved_credit is not None:
                    prompt = int(getattr(seq, "num_prompt_tokens", 0) or 0)
                    credit = self.moved_credit(self.prompts.get(session, 0), prompt)
        self.owners[session] = owner
        if credit is None:
            credit = self.prompts.get(session, 0)
        return Route(owner, decision, credit)

    def charge(self, seq: Any, credit: int) -> int:
        session = getattr(seq, "dp_session_id", None)
        if session:
            self.prompts[session] = int(getattr(seq, "num_prompt_tokens", 0) or 0)
        return credit

    def reset(self) -> None:
        self.owners.clear()
        self.prompts.clear()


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
