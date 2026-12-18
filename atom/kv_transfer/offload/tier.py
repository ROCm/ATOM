# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The offload load contract used by both routing and admission."""

from dataclasses import dataclass, replace

from atom.kv_transfer.offload.load_math import (
    chunk_floor,
    loadable_hit,
    tier_load_tokens,
)


@dataclass(frozen=True)
class PrefixResume:
    """What resuming a request at a cached prefix needs, as one engine's
    `BlockManager` built it (`BlockManager.prefix_resume`, sent in READY).

    `needs_checkpoint`: a resume needs a state checkpoint at its boundary
    (`_gated_hit`). False with no per-request state, or one a bounded replay
    rebuilds (`StateTransfer.replay`, `state_replay_tokens`).
    `checkpoint_interval`: the snapped `state_checkpoint_interval_tokens`; 0
    also when some state class can keep no checkpoint at all.
    `rebuild_tail_tokens`: a joint tier load can instead rebuild the state on
    a fresh slot at a boundary this far before the prompt's end
    (`_rebuild_boundary`); 0 when it cannot.
    `anchor_backoff_tokens`: the furthest a prompt-end anchor
    (`_record_checkpoint_end`) sits below its prompt's last full hash block,
    before its grid floor.
    `anchor_grid_tokens`: the grid anchors are floored to.
    """

    needs_checkpoint: bool
    checkpoint_interval: int
    rebuild_tail_tokens: int
    anchor_backoff_tokens: int
    anchor_grid_tokens: int


@dataclass(frozen=True)
class OffloadTierProfile:
    """What the configured offload tier offers DP routing, read off the registry
    once at startup (`KVConnectorFactory.offload_tier`), then narrowed by the
    engines' READY report (`with_prefix_resume`).

    `loads`: a rank can load a prefix another DP rank computed from the tier
    (some configured transport, ``multi`` expanded, is an offload backend
    whose role both saves and loads and whose tier the DP ranks share).

    `min_load_tokens`: the shortest tier hit, beyond the HBM prefix, that the
    connector loads rather than recomputes.

    `limits_state`: the fields below bound a credit, because a resume needs a
    state checkpoint. `credits_local` / `restores_state`: a resume from a
    rank's own HBM hit / from a tier hit at a checkpoint is possible at all.
    `local_*` and `state_*`: such a hit is credited at most `hit - backoff`
    floored to the grid. `rebuild_tail_tokens`: a tier hit may instead be
    credited up to that far before the prompt's end.

    KNOWN GAP: the bounds assume the hit ends where its producer's prompt
    ended. A hit that ends where two prompts diverge (a shared system prompt
    fanned out) has no anchor there, and resumes at the interval rung or a
    demand rung below it, or at 0: such a hit is still over-credited.
    """

    loads: bool = False
    min_load_tokens: int = 0
    # The tier's transfer granularity in tokens (`register(chunk_tokens=...)`).
    load_chunk_tokens: int = 1
    # Only tiers whose admission can reload the unaligned HBM tail opt in.
    lowers_hbm_hit_to_chunk: bool = False
    # Canonical names of the offload backends the ranks load from (kv_role
    # offload or kv_both, ``multi`` expanded).
    loading_tiers: frozenset[str] = frozenset()
    limits_state: bool = False
    credits_local: bool = True
    local_backoff_tokens: int = 0
    local_grid_tokens: int = 1
    restores_state: bool = True
    state_backoff_tokens: int = 0
    state_grid_tokens: int = 1
    rebuild_tail_tokens: int = 0

    def with_prefix_resume(self, resume: PrefixResume) -> "OffloadTierProfile":
        """This profile under the engines' `PrefixResume`, applied once.

        Checkpointing off: no checkpoint to resume at, locally or from the
        tier; only a rebuild on a tier load remains.

        Otherwise a continuation that resends its producer's whole prompt
        resumes at that producer's prompt-end anchor. The router's hit is the
        producer's last full hash block and the anchor is at least
        `hit - anchor_backoff_tokens` floored to its grid, so that is credited
        (but see KNOWN GAP). A tier whose chunk grid the anchors are off keeps
        no state there (LMCache MP saves an image only at a chunk boundary
        holding a checkpoint; the rule is the grids', not the backend's): the
        tier bound is then the interval rung, which `checkpoint_limit` places
        at least as high, or nothing without an interval on that grid.
        """
        if not resume.needs_checkpoint:
            return self
        fields = {
            "limits_state": True,
            "rebuild_tail_tokens": resume.rebuild_tail_tokens,
        }
        interval = resume.checkpoint_interval
        if interval == 0:
            return replace(self, credits_local=False, restores_state=False, **fields)
        fields.update(
            local_backoff_tokens=resume.anchor_backoff_tokens,
            local_grid_tokens=resume.anchor_grid_tokens,
            state_backoff_tokens=resume.anchor_backoff_tokens,
        )
        grid = resume.anchor_grid_tokens
        if grid % self.load_chunk_tokens:
            if interval < 0 or interval % self.load_chunk_tokens:
                return replace(self, restores_state=False, **fields)
            grid = interval
        return replace(self, state_grid_tokens=grid, **fields)

    def resumable_local(self, local: int) -> int:
        """The part of a rank's `local` HBM hit a resume can restore."""
        if not self.limits_state:
            return local
        if not self.credits_local:
            return 0
        return chunk_floor(local - self.local_backoff_tokens, self.local_grid_tokens)

    def loadable_tokens(
        self, local: int, hit: int, num_prompt: int | None = None
    ) -> int:
        """Tokens a rank with `local` cached tokens loads from a tier hit of
        `hit` tokens: what the offload scheduler will load (`load_math`), so the
        router charges the rest as prefill. 0 when the load is under the
        minimum, or when the hit cannot restore the request's state."""
        if not self.loads:
            return 0
        chunk = self.load_chunk_tokens
        if self.lowers_hbm_hit_to_chunk:
            local = chunk_floor(local, chunk)
        loadable = loadable_hit(hit, num_prompt, chunk)
        if self.limits_state:
            loadable = min(loadable, self._resumable_load(hit, num_prompt))
        return tier_load_tokens(local, loadable, chunk, self.min_load_tokens)

    def _resumable_load(self, hit: int, num_prompt: int | None) -> int:
        """How far a tier load can resume the state (`with_prefix_resume`)."""
        resumable = 0
        if self.restores_state:
            resumable = chunk_floor(
                hit - self.state_backoff_tokens, self.state_grid_tokens
            )
        if self.rebuild_tail_tokens and num_prompt is not None:
            resumable = max(resumable, num_prompt - self.rebuild_tail_tokens)
        return chunk_floor(resumable, self.load_chunk_tokens)

    def credited_tokens(self, local: int, loaded: int) -> int:
        """Reusable extent, without counting a reloaded HBM tail twice."""
        if loaded and self.lowers_hbm_hit_to_chunk:
            return max(local, chunk_floor(local, self.load_chunk_tokens) + loaded)
        return local + loaded
