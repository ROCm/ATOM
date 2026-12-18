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
    also when no state class can keep a checkpoint at all.
    `rebuilds_on_load`: a joint tier load can rebuild the state on a fresh
    slot without a checkpoint (`_rebuild_boundary`).
    `anchor_backoff_tokens`: the furthest a prompt-end anchor
    (`_record_checkpoint_end`) sits below its prompt's last full hash block,
    before its grid floor.
    `anchor_grid_tokens`: the grid anchors are floored to.
    """

    needs_checkpoint: bool
    checkpoint_interval: int
    rebuilds_on_load: bool
    anchor_backoff_tokens: int
    anchor_grid_tokens: int


@dataclass(frozen=True)
class OffloadTierProfile:
    """What the configured offload tier offers DP routing, read off the registry
    once at startup (`KVConnectorFactory.offload_tier`), then narrowed by the
    engines' READY reports (`with_prefix_resume`).

    `loads`: a rank can load a prefix another DP rank computed from the tier
    (some configured transport, ``multi`` expanded, is an offload backend
    whose role both saves and loads and whose tier the DP ranks share).

    `min_load_tokens`: the shortest tier hit, beyond the HBM prefix, that the
    connector loads rather than recomputes.

    `credits_local`, `restores_state`: a resume from a rank's own HBM hit, or
    from a tier hit, can bring the request's per-request state back. False
    when that needs a checkpoint none is there to give: admission recomputes.

    `state_backoff_tokens`, `state_grid_tokens`: a tier hit is credited at
    most `hit - state_backoff_tokens` floored to `state_grid_tokens`, the
    furthest the checkpoint it resumes at can sit (`with_prefix_resume`).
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
    credits_local: bool = True
    restores_state: bool = True
    state_backoff_tokens: int = 0
    state_grid_tokens: int = 1

    def with_prefix_resume(self, resume: PrefixResume) -> "OffloadTierProfile":
        """This profile under one engine's `PrefixResume`. Only ever narrows,
        so folding every rank's report gives one profile in any order.

        Checkpointing off: nothing to resume at, locally or from the tier.

        Otherwise a continuation that resends its producer's whole prompt
        resumes at that producer's prompt-end anchor. The router's hit is the
        producer's last full hash block, the anchor is at least
        `hit - anchor_backoff_tokens` floored to its grid, so crediting that is
        never above it. A tier that keeps state on its own chunk grid only
        (LMCache MP saves an image only at a chunk boundary holding a
        checkpoint) holds no off-grid anchor; there the bound is the interval
        rung, which `checkpoint_limit` places at least as high, or nothing
        without an interval on that grid.
        """
        if not resume.needs_checkpoint or resume.rebuilds_on_load:
            return self
        interval = resume.checkpoint_interval
        if interval == 0:
            return replace(self, credits_local=False, restores_state=False)
        grid = resume.anchor_grid_tokens
        if grid % self.load_chunk_tokens:
            if interval < 0 or interval % self.load_chunk_tokens:
                return replace(self, restores_state=False)
            grid = interval
        return replace(
            self,
            state_backoff_tokens=max(
                self.state_backoff_tokens, resume.anchor_backoff_tokens
            ),
            state_grid_tokens=max(self.state_grid_tokens, grid),
        )

    def loadable_tokens(
        self, local: int, hit: int, num_prompt: int | None = None
    ) -> int:
        """Tokens a rank with `local` cached tokens loads from a tier hit of
        `hit` tokens: what the offload scheduler will load (`load_math`), so the
        router charges the rest as prefill. 0 when the load is under the
        minimum, or when the hit cannot restore the request's state."""
        if not (self.loads and self.restores_state):
            return 0
        chunk = self.load_chunk_tokens
        if self.lowers_hbm_hit_to_chunk:
            local = chunk_floor(local, chunk)
        loadable = loadable_hit(hit, num_prompt, chunk)
        if self.state_backoff_tokens:
            resumable = chunk_floor(
                hit - self.state_backoff_tokens, self.state_grid_tokens
            )
            loadable = min(loadable, chunk_floor(resumable, chunk))
        return tier_load_tokens(local, loadable, chunk, self.min_load_tokens)

    def credited_tokens(self, local: int, loaded: int) -> int:
        """Reusable extent, without counting a reloaded HBM tail twice."""
        if loaded and self.lowers_hbm_hit_to_chunk:
            return max(local, chunk_floor(local, self.load_chunk_tokens) + loaded)
        return local + loaded
