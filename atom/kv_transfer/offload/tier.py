# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The offload load contract used by both routing and admission."""

from dataclasses import dataclass, replace

from atom.kv_transfer.offload.load_math import (
    anchor_floor,
    chunk_floor,
    load_start,
    loadable_hit,
    rebuild_boundary,
    tier_load_tokens,
)


@dataclass(frozen=True)
class PrefixResume:
    """What resuming a request at a cached prefix needs, as one engine's
    `BlockManager` built it (`BlockManager.prefix_resume`, sent in READY).

    `needs_checkpoint`: a resume needs a state checkpoint at its boundary
    (`_gated_hit`). False with no per-request state, or one a bounded replay
    rebuilds (`StateTransfer.replay`, `state_replay_tokens`).
    `replay_backoff_tokens`: how far below a hit such a replay starts
    (`replay_start`): a hash block, or `state_replay_tokens`; 0 for none.
    `kv_only_replay`: the replay is DeepSeek-V4's bounded one, whose tier load
    brings KV alone (`replay_kv_load`) and is refused at an HBM hit off the
    chunk grid (`replay_unaligned_hbm`).
    `checkpoint_interval`: the snapped `state_checkpoint_interval_tokens`; 0
    also when some state class can keep no checkpoint at all, -1 also when some
    prompts leave no rung (`ATOM_STATE_CHECKPOINT_LADDER_MIN_NEW_TOKENS`).
    `rebuild_tail_tokens`: a joint tier load can instead rebuild the state on
    a fresh slot at a boundary this far before the prompt's end
    (`_rebuild_boundary`); 0 when it cannot.
    `anchor_backoff_tokens`: the furthest a prompt-end anchor
    (`_record_checkpoint_end`) sits below its prompt's last full hash block,
    before its grid floor.
    `anchor_grid_tokens`: the grid anchors reaching one step of it are
    floored to; one below stays on the hash block (`hash_block_tokens`).
    """

    needs_checkpoint: bool
    checkpoint_interval: int
    rebuild_tail_tokens: int
    anchor_backoff_tokens: int
    anchor_grid_tokens: int
    hash_block_tokens: int
    replay_backoff_tokens: int
    kv_only_replay: bool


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
    state checkpoint or replays below its hit. `replay_backoff_tokens`: the
    replay, taken off a local or loaded hit. `credits_local` /
    `restores_state`: a resume from a rank's own HBM hit / from a tier hit at
    a checkpoint is possible at all. `local_*` and `state_*`: such a hit is
    credited at most `hit - backoff` floored to the grid (a local one only
    once it reaches a grid step, else to `local_floor_tokens`).
    `rebuild_tail_tokens`: a tier hit may instead be credited up to that far
    before the prompt's end, where that lies past the rank's own HBM hit.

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
    local_floor_tokens: int = 1
    replay_backoff_tokens: int = 0
    kv_only_replay: bool = False
    restores_state: bool = True
    state_backoff_tokens: int = 0
    state_grid_tokens: int = 1
    rebuild_tail_tokens: int = 0

    def with_prefix_resume(self, resume: PrefixResume) -> "OffloadTierProfile":
        """This profile under the engines' `PrefixResume`, applied once.

        A replayed state needs no checkpoint, but the prefill starts its replay
        below the hit: that much is taken off every hit.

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
            if not resume.replay_backoff_tokens:
                return self
            return replace(
                self,
                limits_state=True,
                replay_backoff_tokens=resume.replay_backoff_tokens,
                kv_only_replay=resume.kv_only_replay,
            )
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
            local_floor_tokens=resume.hash_block_tokens,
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
        if self.replay_backoff_tokens:
            return max(0, local - self.replay_backoff_tokens)
        if not self.credits_local:
            return 0
        # Where `_record_checkpoint_end` puts the producer's anchor.
        return anchor_floor(
            local - self.local_backoff_tokens,
            self.local_grid_tokens,
            self.local_floor_tokens,
        )

    def loadable_tokens(
        self,
        local: int,
        hit: int,
        num_prompt: int | None = None,
        resident: int = 0,
    ) -> int:
        """Tokens a rank with `local` cached tokens loads from a tier hit of
        `hit` tokens: what the offload scheduler will load (`load_math`), so the
        router charges the rest as prefill. 0 when the load is under the
        minimum, or when the hit cannot restore the request's state.
        `resident`: the rank's HBM hit before `resumable_local`. A replayed
        state loads from there, decided as the scheduler decides it; the
        replay is taken off the credit (`credited_tokens`), not the load."""
        if not self.loads:
            return 0
        chunk = self.load_chunk_tokens
        if self.replay_backoff_tokens:
            if (
                self.kv_only_replay
                and not self.lowers_hbm_hit_to_chunk
                and resident % chunk
            ):
                # `replay_unaligned_hbm`: no load, the replay is from the HBM hit.
                return 0
            local = resident
        if self.lowers_hbm_hit_to_chunk:
            local = chunk_floor(local, chunk)
        loadable = loadable_hit(hit, num_prompt, chunk)
        if self.limits_state and not self.replay_backoff_tokens:
            loadable = min(loadable, self._resumable_load(hit, num_prompt, resident))
        return tier_load_tokens(local, loadable, chunk, self.min_load_tokens)

    def _resumable_load(self, hit: int, num_prompt: int | None, resident: int) -> int:
        """How far a tier load can resume the state (`with_prefix_resume`)."""
        resumable = 0
        if self.restores_state:
            resumable = chunk_floor(
                hit - self.state_backoff_tokens, self.state_grid_tokens
            )
        if self.rebuild_tail_tokens and num_prompt is not None:
            # `_rebuild_boundary`, within the tier's hit.
            rebuilt = rebuild_boundary(
                hit,
                num_prompt,
                self.rebuild_tail_tokens,
                self.load_chunk_tokens,
                resident,
            )
            resumable = max(resumable, rebuilt)
        return chunk_floor(resumable, self.load_chunk_tokens)

    def credited_tokens(self, local: int, loaded: int, resident: int = 0) -> int:
        """Reusable extent, without counting a reloaded HBM tail twice. A
        replayed state's load runs from `resident` (`loadable_tokens`) and its
        prefill starts the replay below where the load ends."""
        chunk = self.load_chunk_tokens
        if loaded and self.replay_backoff_tokens:
            # Where `tier_load_tokens` starts the load.
            start = resident
            if self.lowers_hbm_hit_to_chunk:
                start = chunk_floor(start, chunk)
            start = load_start(start, chunk)
            return max(local, start + loaded - self.replay_backoff_tokens)
        if loaded and self.lowers_hbm_hit_to_chunk:
            return max(local, chunk_floor(local, chunk) + loaded)
        return local + loaded


@dataclass(frozen=True)
class PoolSharing:
    """What a KV connector whose DP ranks share their KV offers DP routing
    (`KVConnectorFactory.pool_sharing`), read once at startup from the leaf
    that answers.

    `session_migrate_margin`: how crowded a session's owner may get before the
    session moves (`SessionPolicy._relieve`); None keeps sessions pinned.
    `margin_key`: that setting's name, for messages. `copies`: a rank copies a
    prefix it lacks from another rank's pool (umbp_pool), which shared-prefix
    routing credits like a tier load. `tier`: the offload tier a moved
    session's history loads from, for an offload Store that set the margin;
    None where it is copied.
    """

    session_migrate_margin: float | None
    margin_key: str
    copies: bool = False
    tier: OffloadTierProfile | None = None
