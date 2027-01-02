# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Session affinity that places a new session by its prompt's prefix
(ATOM_DP_SESSION_PREFIX_OWNER_TOKENS).

`SessionPolicy` places a new session by load alone. Sessions that start from a
shared prompt -- a system prompt, a tool list, a forked conversation -- then
prefill the same prefix on every rank they land on. `PrefixOwnerSessionPolicy`
records every request in a prefix index and sends a new session to the rank
whose completed prefills cover the longest prefix of its prompt, when that is
worth more than the load it adds. Later turns stay on the session's rank, or
move off a crowded one, as in `SessionPolicy`.

The index, the thresholds, the counters and the log line are all here; the
manager chooses the class once (`session_policy`).
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from typing import Any

from atom.model_engine.dp_routing.policies import SessionPolicy
from atom.model_engine.dp_routing.prefix_spread import PrefixSpreadRouter
from atom.model_engine.dp_routing.route import Route
from atom.model_engine.dp_routing.topology import routes_between_ranks
from atom.utils import envs

logger = logging.getLogger(__name__)

_SWITCH = "ATOM_DP_SESSION_PREFIX_OWNER_TOKENS"


class PrefixOwnerSessionPolicy(SessionPolicy):
    """`SessionPolicy` whose new sessions follow their prompt's prefix.

    A new session goes to the rank holding the longest completed prefix of its
    prompt instead of to the lightest rank when that rank holds at least
    `owner_tokens` more of it than the lightest one, counting of each rank's
    prefix only what a resume restores (`resumable_local`), and has at most
    `owner_extra_reqs` more requests in flight than the least loaded rank.
    Where sessions may move (`rank_reqs` given), it must also not be a rank
    the move rule (`SessionPolicy._relieve`) finds crowded: the session's next
    turn would move it off again.

    `counters`: the new sessions placed, how many of them followed a prefix
    (`follows`), how many a prefix on another rank did not move (`refused_
    threshold`, `refused_guard`: either load guard above), and the prefix
    tokens the followers found beyond what the lightest rank held
    (`gained_tokens`: an estimate of the
    prefill saved, not completed cache hits). A follow is a new session to the
    manager like any other (`affinity_new_total`).
    """

    # A log line of the counters this often: seconds, or new sessions if that
    # comes first.
    LOG_S = 60.0
    LOG_SESSIONS = 256

    def __init__(
        self,
        *args: Any,
        index: PrefixSpreadRouter,
        owner_tokens: int,
        owner_extra_reqs: int,
        load_reqs: Callable[[], list[int]],
        label: str = "",
        clock: Callable[[], float] = time.monotonic,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # A `PrefixSpreadRouter` used for its index alone (`record`,
        # `confirmed_hits`): it places nothing.
        self.index = index
        self.owner_tokens = owner_tokens
        self.owner_extra_reqs = owner_extra_reqs
        # Requests in flight per rank. Not `rank_reqs`: that one is given only
        # where sessions may spill, and enables the spill.
        self.load_reqs = load_reqs
        self.label = label
        self.counters = dict.fromkeys(
            (
                "new_sessions",
                "follows",
                "refused_threshold",
                "refused_guard",
                "gained_tokens",
            ),
            0,
        )
        self._clock = clock
        self._logged_at = 0.0
        self._unlogged_sessions = 0

    def select(self, seq: Any, explicit_rank: int | None) -> Route:
        route = super().select(seq, explicit_rank)
        new_session = route.decision == "affinity_new_total"
        if new_session:
            route = self._place_new_session(seq, route)
        # Every request, with or without a session: its prefix becomes its
        # rank's once its prefill completes (`prefill_complete`).
        self.index.record(seq, route.rank)
        if new_session:
            self._log()
        return route

    def _place_new_session(self, seq: Any, route: Route) -> Route:
        """`route` put a new session on the lightest rank: move it to the rank
        that holds its prompt's prefix where the rule says so, charged its
        prompt less the prefix it moves for."""
        counters = self.counters
        counters["new_sessions"] += 1
        lightest = route.rank
        held = self.index.confirmed_hits(seq, self.rank_count)
        if held:
            # Weighed by what a resume restores of each rank's prefix, the
            # credit below; ties on it go to the longer prefix.
            hits = {r: self.resumable_local(tokens) for r, tokens in held.items()}
            reqs = self.load_reqs()
            rank = max(hits, key=lambda r: (hits[r], held[r], -reqs[r], -r))
            gained = hits[rank] - hits.get(lightest, 0)
            if rank != lightest and held[rank] > held.get(lightest, 0):
                if gained < self.owner_tokens:
                    counters["refused_threshold"] += 1
                elif self._too_crowded(rank, reqs):
                    counters["refused_guard"] += 1
                else:
                    counters["follows"] += 1
                    counters["gained_tokens"] += gained
                    self.owners[seq.dp_session_id] = rank
                    route = Route(rank, route.decision, hits[rank])
        return route

    def _local_prefix(self, seq: Any, rank: int) -> int:
        """The index's completed prefix of `seq`'s prompt on `rank`."""
        return self.index.confirmed_hits(seq, self.rank_count).get(rank, 0)

    def _too_crowded(self, rank: int, reqs: list[int]) -> bool:
        """Whether a new session must not follow its prefix to `rank`."""
        if reqs[rank] - min(reqs[: self.rank_count]) > self.owner_extra_reqs:
            return True
        # Where sessions may move, the next turn would leave a rank the move
        # rule finds crowded (`SessionPolicy._relieve`).
        return self.rank_reqs is not None and self._relieve(rank) is not None

    def _log(self) -> None:
        """The counters since start, one line every `LOG_S` seconds or
        `LOG_SESSIONS` new sessions (and at the first one): the server log
        alone says what the rule did. Called per new session, so a server that
        places none logs none."""
        self._unlogged_sessions += 1
        now = self._clock()
        if (
            self._unlogged_sessions < self.LOG_SESSIONS
            and now - self._logged_at < self.LOG_S
        ):
            return
        self._unlogged_sessions = 0
        self._logged_at = now
        counters = self.counters
        logger.info(
            "%s: dp prefix owner: new_sessions=%d follows=%d refused_threshold=%d "
            "refused_guard=%d gained_tokens=%d index_tokens=%d",
            self.label,
            counters["new_sessions"],
            counters["follows"],
            counters["refused_threshold"],
            counters["refused_guard"],
            counters["gained_tokens"],
            self.index.indexed_tokens,
        )

    def charge(self, seq: Any, credit: int, rank: int) -> int:
        credit = super().charge(seq, credit, rank)
        # In flight until its prefill completes; no credit rides on it.
        self.index.charge(seq.id, 0)
        return credit

    def prefilling(self, seq_id: Any) -> bool:
        return self.index.prefilling(seq_id)

    def prefill_complete(self, seq_id: Any) -> None:
        self.index.prefill_complete(seq_id)

    def release(self, seq_id: Any) -> dict:
        return self.index.release(seq_id)

    def reset(self) -> None:
        super().reset()
        self.index.reset()


def session_policy(
    config: Any,
    *,
    session_affinity: bool,
    routable_engines: int,
    load_reqs: Callable[[], list[int]],
    label: str = "",
) -> Callable[..., SessionPolicy]:
    """What a manager builds its session policy with: `SessionPolicy`, or with
    ATOM_DP_SESSION_PREFIX_OWNER_TOKENS set `PrefixOwnerSessionPolicy` over a
    prefix index of its own.

    Called once at startup, and refuses the switch there wherever it could not
    apply rather than run without it."""
    owner_tokens = envs.ATOM_DP_SESSION_PREFIX_OWNER_TOKENS
    if not owner_tokens:
        return SessionPolicy
    if not session_affinity:
        raise ValueError(
            f"{_SWITCH} places new sessions: it needs ATOM_DP_SESSION_AFFINITY=1"
        )
    if not routes_between_ranks(config, routable_engines=routable_engines):
        raise ValueError(
            f"{_SWITCH} needs DP ranks to place a session on: more than one "
            "routable engine, no pipeline parallelism and no RapidServe"
        )
    if not (config.enable_prefix_caching and envs.ATOM_FRONTEND_PREFIX_HASH):
        # No prompt hash chain reaches the router: the rule would never find
        # a prefix.
        raise ValueError(
            f"{_SWITCH} needs --enable_prefix_caching and "
            "ATOM_FRONTEND_PREFIX_HASH=1 (the frontend prompt hash chain)"
        )
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    # Index only: it never reads a tier.
    index = PrefixSpreadRouter(
        envs.ATOM_DP_PREFIX_IDLE_TOKENS, OffloadTierProfile(), config.max_num_seqs
    )
    return functools.partial(
        PrefixOwnerSessionPolicy,
        index=index,
        owner_tokens=owner_tokens,
        owner_extra_reqs=envs.ATOM_DP_SESSION_PREFIX_OWNER_MAX_EXTRA_REQS,
        load_reqs=load_reqs,
        label=label,
    )
