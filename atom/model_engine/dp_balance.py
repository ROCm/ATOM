# SPDX-License-Identifier: MIT
"""Decode-side DP rank balance for P/D (`CoreManager`'s session placement).

Under DP attention the ranks step in lockstep, and each MoE layer waits at its
dispatch barrier for the rank whose attention half finished last. A decode
rank's attention half costs a fixed amount per request (its rows' PA, MoE
rows, activations) plus an amount per context token (the indexer reads every
context token's index key on every layer). So a rank's load is

    load = requests + sum(context tokens) / CTX_TOKENS_PER_REQUEST

with a request's context term equal to its fixed term at
``CTX_TOKENS_PER_REQUEST`` tokens. The indexer's HBM floor is ~0.25 us per 1K
context tokens against ~17 us of per-request PA + activations, which crosses
at ~68K tokens (`mono_c4/pd/d_cost_model.md`, §1 / §3).

Strict session affinity keeps each session on the rank that holds its prefix
KV. On a P/D decode that prefix is only a push saving: a turn that lands on a
rank without it gets the whole prompt pushed by the producer (the producer
has just prefilled it), the same as a session's first turn. So a session may
move to the lightest rank when its owner is more than ``MOVE_MARGIN``
request-equivalents heavier, at most once per ``MOVE_COOLDOWN_S``. Where the
prefix would have to be recomputed (no producer pushes it), sessions never
move: `CoreManager` builds this only for a P/D consumer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# A request's context term equals its fixed term at this many context tokens.
CTX_TOKENS_PER_REQUEST = 65536
# Request-equivalents by which the owner must out-weigh the lightest rank
# before a turn moves: one move then closes a gap the next turns cannot
# immediately reopen in the other direction.
MOVE_MARGIN = 2.0
# Seconds a moved session stays on its new rank before it may move again.
MOVE_COOLDOWN_S = 60.0


@dataclass
class DpRankBalance:
    """Per-rank in-flight context, and the move rule. Not thread-safe: the
    caller holds its routing lock (`CoreManager._lb_lock`)."""

    num_ranks: int
    # Context tokens of each rank's in-flight requests.
    ctx: list[int] = field(default_factory=list)
    # seq id -> (rank, context tokens) charged, released exactly once.
    charged: dict = field(default_factory=dict)
    # session id -> time of its last move.
    moved_at: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.ctx:
            self.ctx = [0] * self.num_ranks

    def load(self, reqs: list[int], rank: int) -> float:
        return reqs[rank] + self.ctx[rank] / CTX_TOKENS_PER_REQUEST

    def lightest(self, reqs: list[int], tie_key=None) -> int:
        """The rank with the least load; ``tie_key(rank)`` (larger wins)
        breaks exact ties deterministically."""
        best, best_key = 0, None
        for rank in range(self.num_ranks):
            key = (self.load(reqs, rank), -(tie_key(rank) if tie_key else rank))
            if best_key is None or key < best_key:
                best, best_key = rank, key
        return best

    def should_move(
        self, reqs: list[int], owner: int, target: int, session_id, now: float
    ) -> bool:
        if target == owner:
            return False
        if now - self.moved_at.get(session_id, float("-inf")) < MOVE_COOLDOWN_S:
            return False
        return self.load(reqs, owner) - self.load(reqs, target) > MOVE_MARGIN

    def note_move(self, session_id, now: float) -> None:
        self.moved_at[session_id] = now

    def charge(self, seq_id, rank: int, ctx_tokens: int) -> None:
        if seq_id in self.charged:
            return
        self.ctx[rank] += ctx_tokens
        self.charged[seq_id] = (rank, ctx_tokens)

    def release(self, seq_id) -> None:
        entry = self.charged.pop(seq_id, None)
        if entry is not None:
            rank, ctx_tokens = entry
            self.ctx[rank] -= ctx_tokens


def for_engine(config, num_ranks: int) -> DpRankBalance | None:
    """The balance a P/D consumer's DP router uses, or None: one rank has
    nothing to balance, and an engine that prefills locally would recompute a
    moved session's prefix, so its sessions stay strict."""
    from atom.kv_transfer.disaggregation.pd_producer import disaggregated_kv_role

    if num_ranks > 1 and disaggregated_kv_role(config) == "kv_consumer":
        return DpRankBalance(num_ranks)
    return None
