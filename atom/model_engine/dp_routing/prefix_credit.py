# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How much of a cached prefix DP routing credits, once the engines' READY
says what a resume can restore (`PrefixResume`)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from atom.kv_transfer.offload.tier import OffloadTierProfile, PrefixResume

logger = logging.getLogger("atom")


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
        startup what the narrowing turns off."""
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
            logger.warning(
                "Shared-prefix DP routing credits no cached prefix: the "
                "model's per-request state is resumed only from a checkpoint, "
                "and state checkpointing is off "
                "(--state-checkpoint-interval-tokens resolves to 0). Placement "
                "still keeps a request on its prefix's rank, for no reuse: use "
                "--dp-load-balance least_tokens, or turn checkpointing on"
            )
        elif before.restores_state and not tier.restores_state:
            logger.warning(
                "Shared-prefix DP routing credits no offload tier load: the "
                "tier keeps state images on its chunk grid only, and no "
                "checkpoint interval places one there"
            )
        return credit
