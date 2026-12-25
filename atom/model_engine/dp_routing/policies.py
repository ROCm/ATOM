# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DP placement policies and their request-lifecycle hooks, and the prefix
credit they give once the engines' READY says what a resume can restore
(`PrefixCredit`)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from atom.kv_transfer.offload.tier import OffloadTierProfile, PrefixResume
from atom.model_engine.dp_routing.route import Route

logger = logging.getLogger("atom")


class LoadPolicy:
    stateful = False
    router = None

    def __init__(self, lightest: Callable[[], int]) -> None:
        self.lightest = lightest

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        if explicit_rank is not None:
            return Route(explicit_rank, "explicit_total")
        return Route(self.lightest(), "load_balanced_total")

    def charge(self, seq: Any, credit: int, rank: int) -> int:
        return credit

    def uncharge(self, seq_id: Any) -> None:
        """Undo `charge` when the request's load is released."""

    def prefilling(self, seq_id: Any) -> bool:
        return False

    def prefill_complete(self, seq_id: Any) -> None:
        pass

    def release(self, seq_id: Any) -> dict:
        return {}

    def reset(self) -> None:
        pass


class KvLoadPolicy(LoadPolicy):
    """The "least_kv" placement: the rank least full after taking the request.

    A rank's fill is the fuller of its request slots (in-flight requests /
    `max_num_seqs`) and its KV pool (its in-flight requests' prompt +
    max_tokens over `pool_tokens()`); ties go to the fewest requests, then the
    least KV. A DP rank's slots and pool are its own: least_requests can pile
    a rank's waiting requests past its pool while its peers run full, and
    placing by KV alone piles small requests on one rank's slots.

    `pool_tokens()` is the smallest pool any rank reported
    (`CoreManager.max_pool_tokens`), so every rank is scored against it and a
    rank with a larger pool reads fuller than it is. Until a rank reports one,
    the slots alone decide.

    shortcut: the KV term is an upper bound -- it charges a request's whole
    max_tokens (the server default when the client sends none) while a rank
    admits by current length, and counts no prefix sharing or retained cache;
    switch to the ranks' reported free blocks if the bound turns out too loose.
    """

    def __init__(
        self,
        rank_reqs: Callable[[], list[int]],
        rank_count: int,
        max_num_seqs: int,
        pool_tokens: Callable[[], int | None],
    ) -> None:
        self.rank_reqs = rank_reqs
        self.rank_count = rank_count
        self.max_num_seqs = max_num_seqs
        self.pool_tokens = pool_tokens
        # Each rank's in-flight requests' KV at their end; seq_id -> (rank, kv).
        self.rank_kv = [0] * len(rank_reqs())
        self.seq_kv: dict = {}
        self.turn = 0  # rotates the scan start so tied ranks take turns

    @staticmethod
    def _kv(seq: Any) -> int:
        prompt = int(getattr(seq, "num_prompt_tokens", 0) or 0)
        return prompt + int(getattr(seq, "max_tokens", 0) or 0)

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        if explicit_rank is not None:
            return Route(explicit_rank, "explicit_total")
        reqs, need, cap = self.rank_reqs(), self._kv(seq), self.pool_tokens() or 0
        n = self.rank_count
        offset = self.turn % n
        self.turn += 1

        def load(r: int):
            kv = self.rank_kv[r]
            fill = max(
                (reqs[r] + 1) / self.max_num_seqs, (kv + need) / cap if cap else 0.0
            )
            return (fill, reqs[r], kv)

        rank = min(((offset + i) % n for i in range(n)), key=load)
        return Route(rank, "load_balanced_total")

    def charge(self, seq: Any, credit: int, rank: int) -> int:
        kv = self._kv(seq)
        self.rank_kv[rank] += kv
        self.seq_kv[seq.id] = (rank, kv)
        return credit

    def uncharge(self, seq_id: Any) -> None:
        entry = self.seq_kv.pop(seq_id, None)
        if entry is not None:
            self.rank_kv[entry[0]] -= entry[1]

    def reset(self) -> None:
        self.rank_kv[:] = [0] * len(self.rank_kv)
        self.seq_kv.clear()
        self.turn = 0


class SessionPolicy(LoadPolicy):
    """A session stays on the rank that holds its conversation.

    With `rank_reqs` -- given only when the ranks share their KV pools, so a
    session's history follows it -- a session whose rank is crowded moves to
    the emptiest one: its owner runs at least `margin` (a fraction of the mean)
    more requests than the mean while that one runs at least as many fewer.
    Under DP-attention every rank waits for the busiest one's step, and the
    move costs only the copy of its history from the old rank's pool.

    `resumable_local` turns the history a session's rank holds into the part
    a resume can restore its per-request state at (`OffloadTierProfile.
    resumable_local`, narrowed by the engines' READY), which is what the
    session is credited.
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
        resumable_local: Callable[[int], int] = int,
    ) -> None:
        super().__init__(lightest)
        self.select_session = select_session
        self.owners = owners
        self.prompts = prompts
        self.rank_count = rank_count
        self.parent_ignored = parent_ignored
        self.rank_reqs = rank_reqs
        self.margin = margin
        self.resumable_local = resumable_local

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
        self.owners[session] = owner
        return Route(
            owner, decision, self.resumable_local(self.prompts.get(session, 0))
        )

    def charge(self, seq: Any, credit: int, rank: int) -> int:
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

    def charge(self, seq: Any, credit: int, rank: int) -> int:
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

    def charge(self, seq: Any, credit: int, rank: int) -> int:
        seq.dp_est_cached_tokens = hit = super().charge(seq, credit, rank)
        return hit


@dataclass(frozen=True)
class PrefixCredit:
    """The engines' `PrefixResume` and a tier-less profile narrowed by it, which
    a session's history is credited through (`resumable_local`). The prefix
    router credits through its own tier, narrowed by `narrowed` too."""

    resume: PrefixResume | None = None
    profile: OffloadTierProfile = field(default_factory=OffloadTierProfile)

    def resumable_local(self, tokens: int) -> int:
        """The part of `tokens` of a rank's own history a resume restores."""
        return self.profile.resumable_local(tokens)

    def narrowed(
        self,
        resume: PrefixResume,
        router: Any,
        *,
        session_affinity: bool,
        prefix_owner: bool,
    ) -> PrefixCredit:
        """This credit under the engines' `resume`, applied once; narrows
        `router`'s tier in place when there is a prefix router, and says at
        startup what the narrowing turns off, and what the router's placement
        still does (`KEEPS_PREFIX_RANK`)."""
        credit = PrefixCredit(resume, self.profile.with_prefix_resume(resume))
        if router is None:
            if session_affinity and not credit.profile.credits_local:
                owner = (
                    ", and ATOM_DP_SESSION_PREFIX_OWNER_TOKENS moves no new session"
                    if prefix_owner
                    else ""
                )
                logger.warning(
                    "Session affinity credits no session history%s: the "
                    "model's per-request state is resumed only from a "
                    "checkpoint, and state checkpointing is off "
                    "(--state-checkpoint-interval-tokens resolves to 0)",
                    owner,
                )
            return credit
        before = router.tier
        router.tier = tier = before.with_prefix_resume(resume)
        if tier.rebuild_tail_tokens:
            if before.credits_local and not tier.credits_local:
                logger.warning(
                    "Shared-prefix DP routing credits no prefix a rank holds "
                    "itself: state checkpointing is off "
                    "(--state-checkpoint-interval-tokens resolves to 0). A tier "
                    "load is still credited up to where the state is rebuilt "
                    "on the load"
                )
        elif before.credits_local and not tier.credits_local:
            placement = (
                " Placement still keeps a request on its prefix's rank, for no "
                "reuse: use --dp-load-balance least_tokens, or turn "
                "checkpointing on"
                if router.KEEPS_PREFIX_RANK
                else " Placement balances on backlog and requests in flight"
            )
            logger.warning(
                "Shared-prefix DP routing credits no cached prefix: the "
                "model's per-request state is resumed only from a checkpoint, "
                "and state checkpointing is off "
                "(--state-checkpoint-interval-tokens resolves to 0).%s",
                placement,
            )
        elif before.restores_state and not tier.restores_state:
            logger.warning(
                "Shared-prefix DP routing credits no offload tier load: the "
                "tier keeps state images on its chunk grid only, and no "
                "checkpoint interval places one there"
            )
        return credit
