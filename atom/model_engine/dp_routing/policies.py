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


class SeqLoadPolicy(LoadPolicy):
    """A load policy whose pick reads the request (`lightest(seq)`):
    "least_kv" places by the request's own KV."""

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        if explicit_rank is not None:
            return Route(explicit_rank, "explicit_total")
        return Route(self.lightest(seq), "load_balanced_total")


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
