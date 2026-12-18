# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DP placement policies and their request-lifecycle hooks."""

from __future__ import annotations

import functools
from collections import OrderedDict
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


def tier_move_credit(tier: Any) -> Callable[[int, int, int], int]:
    """`SessionPolicy.moved_credit` for a history an offload tier loads: the
    new rank's `local` prefix, plus what the tier loads past it (its load
    floor and chunk, as shared-prefix routing counts them)."""

    def credit(local: int, history: int, prompt: int) -> int:
        loaded = tier.loadable_tokens(local, min(history, prompt), prompt)
        return tier.credited_tokens(local, loaded)

    return credit


def chain_overlap_tokens(old: Any, new: Any) -> int | None:
    """Tokens two prompts' hash chains share from their start, or None when
    either has no chain or they were hashed differently. A chained hash covers
    its whole prefix, so the shared blocks are a prefix and bisect."""
    if old is None or new is None:
        return None
    a, b = old.hashes, new.hashes
    if (old.hash_block_size, old.cache_seed) != (new.hash_block_size, new.cache_seed):
        return None
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[mid - 1] == b[mid - 1]:
            lo = mid
        else:
            hi = mid - 1
    return lo * int(new.hash_block_size)


def session_move_credit(
    config: Any, margin: float | None
) -> Callable[[int, int, int], int] | None:
    """`SessionPolicy.moved_credit` for a manager whose sessions may move
    (`margin` set), or None to credit the whole matched history. A pool copied
    between ranks (umbp_pool) is credited all of it, a routing estimate: only
    blocks in the pool's shared part copy; an offload Store that set the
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

    A later turn is credited the history it reuses (`_history`): the part of
    the previous prompt the new one still starts with, by the prompts' hash
    chains, kept for the most recent sessions up to `CHAIN_BUDGET` hashes;
    without one, a prompt shorter than the last was compacted and is credited
    no history. On its owner that is the credit. A moved session is credited
    the prefill its new rank skips (`_moved_credit`): the rank's own cached
    prefix where the policy knows it (`_local_prefix`) and that history;
    `moved_credit(local, history, prompt)` is that credit where a tier loads
    the history past `local` (its load floor and chunk); None credits all of
    it, an estimate for a copied pool (umbp_pool), whose blocks still in the
    old owner's private part are recomputed.
    """

    stateful = True
    # Hashes of the sessions' last prompt chains, ~8 B each.
    CHAIN_BUDGET = 1 << 22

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
        moved_credit: Callable[[int, int, int], int] | None = None,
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
        # Each session's last prompt hash chain, least recently charged
        # first, `chain_hashes` in all.
        self.chains: OrderedDict[str, Any] = OrderedDict()
        self.chain_hashes = 0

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

    def _local_prefix(self, seq: Any, rank: int) -> int:
        """`seq`'s prompt prefix `rank` already holds; unknown here, so 0."""
        return 0

    def _history(self, session: str, seq: Any, prompt: int) -> int:
        """The previous prompt's tokens `seq`'s prompt reuses (class docstring)."""
        history = self.prompts.get(session, 0)
        old = self.chains.get(session)
        shared = chain_overlap_tokens(old, seq.prompt_hash_chain)
        if shared is None:
            return 0 if prompt < history else history
        if shared < len(old.hashes) * old.hash_block_size:
            # Diverged inside the old prompt's full blocks.
            return min(history, shared)
        return min(history, prompt)

    def _moved_credit(self, session: str, seq: Any, rank: int) -> int:
        """The prefill a session moved to `rank` skips (class docstring)."""
        prompt = int(getattr(seq, "num_prompt_tokens", 0) or 0)
        history = self._history(session, seq, prompt)
        local = self._local_prefix(seq, rank)
        if self.moved_credit is None:
            return max(local, history)
        return self.moved_credit(local, history, prompt)

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        session = getattr(seq, "dp_session_id", None)
        if not session:
            return super().select(seq, explicit_rank)
        owner = self.owners.get(session)
        credit = None
        if explicit_rank is not None:
            if owner is not None and owner != explicit_rank:
                self.prompts.pop(session, None)
                self._keep_chain(session, None)
            elif owner is not None:
                prompt = int(getattr(seq, "num_prompt_tokens", 0) or 0)
                credit = self._history(session, seq, prompt)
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
                credit = self._moved_credit(session, seq, owner)
            else:
                prompt = int(getattr(seq, "num_prompt_tokens", 0) or 0)
                credit = self._history(session, seq, prompt)
        self.owners[session] = owner
        if credit is None:
            credit = self.prompts.get(session, 0)
        return Route(owner, decision, credit)

    def charge(self, seq: Any, credit: int) -> int:
        session = getattr(seq, "dp_session_id", None)
        if session:
            self.prompts[session] = int(getattr(seq, "num_prompt_tokens", 0) or 0)
            self._keep_chain(session, seq.prompt_hash_chain)
        return credit

    def _keep_chain(self, session: str, chain: Any) -> None:
        """`session`'s chain for its next turn (None forgets it), the oldest
        dropped past `CHAIN_BUDGET`."""
        old = self.chains.pop(session, None)
        if old is not None:
            self.chain_hashes -= len(old.hashes)
        if chain is None:
            return
        self.chains[session] = chain
        self.chain_hashes += len(chain.hashes)
        while self.chain_hashes > self.CHAIN_BUDGET:
            _, dropped = self.chains.popitem(last=False)
            self.chain_hashes -= len(dropped.hashes)

    def reset(self) -> None:
        self.owners.clear()
        self.prompts.clear()
        self.chains.clear()
        self.chain_hashes = 0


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
