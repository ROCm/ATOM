# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import array
import functools
import logging
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice
from math import inf, isinf
from time import monotonic
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from atom.config import Config, DCPConfig
from atom.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from atom.kv_transfer.offload.load_math import (
    anchor_backoff,
    anchor_end,
    anchor_floor,
    anchor_grid,
    anchor_room,
    chunk_floor,
    midstep_snap_bound,
    rebuild_boundary,
    replay_backoff,
    tier_load_tokens,
)
from atom.kv_transfer.offload.tier import PrefixResume
from atom.model_engine.kv_block import STATE_SLOT_CLASS, TOKEN_ITEMSIZE
from atom.model_engine.kv_block_pool import KVBlockPool, make_block_pool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    checkpoint_copy_ops_per_batch,
)
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.prefix_hash import (
    block_hash,
    chained_block_hashes,
    full_prompt_blocks,
    hash_block_size_for,
    prompt_fingerprint,
)
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_cache import KEEP_NONE, StateCache, StateCheckpointCache
from atom.model_engine.state_pool import StateSlotPool
from atom.model_engine.state_runtime import (
    DEFAULT_STATE_RUNTIME,
    StateMaintenanceOps,
    StateRuntime,
    StateTransfer,
    midstep_target_ok,
    snap_midstep_position,
    snapped_checkpoint_interval,
)
from atom.model_engine.swa_window import (
    ADMIT_MULTIPLE,
    SWA_POOL_CLASS,
    TAIL_SLACK,
    SwaWindowManager,
    pack_assign,
    swa_hybrid_enabled,
    swa_window_of,
    window_checkpoint_floor,
)
from atom.model_engine.swa_window_checkpoint import SwaWindowCheckpoints
from atom.utils import envs

logger = logging.getLogger("atom")


def _make_block_stored(
    hashes: list[int],
    tokens: list[int] | array.array,
    parent: int | None,
    block_size: int,
    medium: str = MEDIUM_GPU,
    token_offset: int | None = None,
    cache_seed: int = -1,
) -> BlockStored:
    """Construct a BlockStored event from a coalesced run of new blocks.

    `token_offset` is the sequence position of the first token of the run's
    first block, so consumers can map block i to
    `[token_offset + i*block_size, token_offset + (i+1)*block_size)`.
    `block_size` here is the hash block size (block_size * dcp_world_size),
    the span of one block-table entry in global tokens, so the offset must be
    computed in the same unit.

    `cache_seed` is the seq's. A multimodal seq's (anything but -1) seeds its
    whole hash chain, so no block of it can be named from its tokens alone.
    Every block of such a seq, text-only ones included, then carries
    `extra_keys` `((seed, 0),)`, the seed in 16 hex digits at a fixed offset 0:
    an ATOM marker that the hash is seeded by media and the block must not be
    matched by tokens. It borrows the shape of vLLM's `(mm_identifier, offset)`
    pair, but not its meaning (vLLM's offset is the media's position).
    """
    # `tokens` is a list or an `array("i")`: the publisher's encoder
    # (`kv_events.event_encoder`) writes either as the same msgpack array.
    extra_keys = None
    if cache_seed != -1:
        extra_keys = [((format(cache_seed & (2**64 - 1), "016x"), 0),)] * len(hashes)
    return BlockStored(
        block_hashes=hashes,
        parent_block_hash=parent,
        token_ids=tokens,
        block_size=block_size,
        lora_id=None,
        medium=medium,
        lora_name=None,
        extra_keys=extra_keys,
        token_offset=token_offset,
    )


def _make_block_removed(hashes: list[int], medium: str = MEDIUM_GPU) -> BlockRemoved:
    return BlockRemoved(block_hashes=hashes, medium=medium)


def _make_all_cleared() -> AllBlocksCleared:
    return AllBlocksCleared()


@dataclass(frozen=True)
class JointBoundaryDecision:
    """The outcome of the joint-boundary computation, as a value.

    `_joint_kv_boundary` is a pure function of the prompt and the current pool
    state: it reads the seq's KV-leg inputs and the caches, computes where (if
    anywhere) both legs can jointly resume, and returns this object WITHOUT
    touching the seq or any funnel counter. The caller decides whether to
    commit it -- a fit probe discards it, a real admission applies it via
    `_commit_joint_boundary`. That is what removed the `record` flag that used
    to thread down into the boundary computation: computing and recording are
    now two separate steps in two different places.

    `skip_reason is None` marks a real boundary and the four token/hash fields
    carry it; otherwise `skip_reason` names why no joint boundary was found and
    the other fields are unset. `state_from_hbm` tells the commit which tier the
    STATE leg came from (HBM image vs. an image-sized H2D), decided here because
    it is a read of the same cache state the boundary was computed against.
    A non-zero `state_floor` means there is no image at all: the forward from
    the boundary rebuilds the state, whole by the prompt's end and for a resume
    from `state_floor` on (`OffloadJointRecord.state_floor`).
    """

    boundary_tokens: int = 0
    boundary_hash: int = -1
    kv_tokens: int = 0
    claim_tokens: int = 0
    state_from_hbm: bool = False
    state_floor: int = 0
    skip_reason: str | None = None

    @property
    def rebuilds_state(self) -> bool:
        return self.state_floor > 0


@dataclass
class AdmissionProbe:
    """One `can_allocate` answer, carried to the `record_allocation` that
    commits it.

    `num_cached_blocks` is the hit (-1 if the seq did not fit) and
    `block_hashes` the chain the probe walked. `num_new_blocks` is the
    free-pool demand the probe's fit check passed, `None` when the probe
    returned before that check. `_fit_joint` re-checks a joint against it and
    skips the joint without it.
    """

    num_cached_blocks: int = -1
    block_hashes: list[int] = field(default_factory=list)
    num_new_blocks: int | None = None


# Evicted or remapped hashes kept for `_CachedWalk` revalidation; a memo
# older than this many is re-walked.
_RECENT_INDEX_CHANGES = 8192


def draft_kv_lookahead(
    num_speculative_tokens: int, *, block_drafter: bool = False
) -> int:
    """KV positions past `len(seq)` that one forward's draft round writes.

    Serial MTP (`EagleProposer._propose`) runs the draft `k = num_speculative_tokens`
    times per forward. Step 0 writes the target's own slots; each of the `k - 1`
    mid-steps after it bumps `context_lens` and writes one token at
    `context_lens - 1`. So a forward whose target context ends at `C` writes
    draft KV through position `C + k - 2`, and `C <= len(seq)` at schedule time
    (prefill: `C` is the chunk end; decode: `C = len(seq) - num_rejected`, the
    placeholders the scheduler appended assume full acceptance). The draft
    therefore needs `k - 1` positions past `len(seq)`.

    A block drafter (DSpark) instead writes its whole block in one pass: the
    `T = k` positions `anchor + 1 .. anchor + k` after the last verified token
    (`DSparkProposer._build_paged_block_metadata`). The anchor is at most
    `C - 1`, so it writes through `C + k - 1` and needs `k` positions past
    `len(seq)` -- one more than the serial count.

    A position past the row's allocated blocks resolves to physical block 0
    through the zeroed block-table tail. PAGE-capable pools keep that block
    reserved for padding; other pools may use it for live KV. Neither is a
    valid destination for this row's draft writes, so its whole reach must
    have allocated blocks even when a padding block is reserved.
    """
    k = max(0, int(num_speculative_tokens or 0))
    return k if block_drafter else max(0, k - 1)


# Blocks `_hit_walk` hashes per round past the cached prompt chain, doubling
# from MIN to MAX; bounds the hashing wasted past the first miss.
_WALK_HASH_ROUND_MIN = 64
_WALK_HASH_ROUND_MAX = 1024
# Blocks `_hit_walk` looks up per round on the cached chain: the first block
# alone, then 16, growing 4x; bounds the lookups past the first miss to ~4x
# the hit.
_WALK_LOOKUP_ROUND_MIN = 16
# Hash blocks `publish_loaded_prefix` hashes per call past the first block
# (which goes alone) where the prompt chain does not name them: bounds the
# hashes computed past a conflict to 31 and the token-bytes buffer per call.
_LOADED_PREFIX_HASH_BATCH = 32


@dataclass(slots=True)
class _PrefixWalk:
    """`_walk_prefix`'s contiguous HBM hit (`ids[i]` holds `hashes[i]`): what
    `_evaluate` reads, the delayer memoises and, on the fast walk, `allocate`
    claims (`_take_admission_walk` revalidates the claimed ids)."""

    num_tokens: int
    cache_seed: int
    index_version: int
    hashes: list[int]
    ids: list[int]


@dataclass(slots=True)
class _CachedWalk:
    """A walk memoised for `can_allocate_memoized`. `watched`: every hash
    whose index entry it read (the hit and the first miss, `boundary_hash`,
    None if the hit reaches the last reusable block)."""

    walk: _PrefixWalk
    index_clears: int
    index_changes_seen: int
    watched: set[int]
    boundary_hash: int | None
    boundary_id: int


class BlockManager:
    # Residue classes blocks are placed by (`ResidueClassBlockManager`); one
    # here: any block for any table position.
    residue_classes = 1

    def __init__(
        self,
        config: Config,
        *,
        state_runtime: StateRuntime = DEFAULT_STATE_RUNTIME,
        kv_connector: Any = None,
        retain_waiting_prefix: bool = False,
    ):
        self._min_load_tokens = config.offload_min_load_tokens
        # Asked whether a P/D receive brings a request's state whole.
        self._kv_connector = kv_connector
        block_size = config.kv_cache_block_size
        num_blocks = config.num_kvcache_blocks
        assert num_blocks > 0
        self.block_size = block_size
        self.dcp_world_size = config.decode_context_parallel_size
        # DCP KV-cache interleave granularity S (1 = token-level round-robin).
        self.cp_kv_cache_interleave_size = getattr(
            config, "dcp_config", DCPConfig()
        ).interleave_size
        # dcp_rank is always 0 here: BlockManager runs only on the scheduler
        # (rank 0). DCP rank is used only to compute local token counts for
        # memory reservation; the actual per-rank routing is done in the workers.
        self.dcp_rank = 0
        # Prefix-cache hashing / reuse granularity: under DCP one block_table
        # entry maps to a virtual block of `block_size * dcp_world_size` global
        # tokens (see _hash_block_size). == block_size when DCP is off.
        self.hash_block_size = hash_block_size_for(self.block_size, self.dcp_world_size)
        # `draft_kv_lookahead`: positions past `len(seq)` a forward's draft
        # round writes. Set by the scheduler, which knows whether this engine
        # drafts; admission charges for it and `may_append` allocates it.
        self.draft_lookahead = 0
        # Admission protects the mixed tick's decodes. The scheduler updates
        # this after P/D promotion and clears it before selecting decodes.
        self.reserved_decode_blocks = 0
        # What an admission walk has virtually admitted ahead of the request
        # it asks about (`admission_walk`): the blocks they take, the
        # cached-free hit blocks among them and the state slots. Empty outside
        # a walk.
        self._num_walk_blocks = 0
        self._walk_claimed_block_ids: set[int] = set()
        self._num_walk_state_slots = 0
        self.min_final_prefill_rows = getattr(config, "min_final_prefill_rows", 0)
        self.state_replay_tokens = getattr(config, "state_replay_tokens", 0)
        self.state_rebuild: StateRebuild | None = config.state_rebuild
        # How far past the prompt-end anchor a forward may run and still file
        # it (`StateRebuild.late_anchor_tokens`, `_late_anchor`): set only on a
        # P/D producer (`draft_window.state_rebuild`); 0: the prefill is cut
        # onto the anchor.
        self.late_anchor_tokens = (
            0 if self.state_rebuild is None else self.state_rebuild.late_anchor_tokens
        )
        # Whether `file_late_anchor` can ever file anything: the scheduler
        # skips its per-row call otherwise.
        self.files_late_anchors = self.late_anchor_tokens > 0
        self.enable_prefix_caching = config.enable_prefix_caching
        # Each seq's prompt-block hash chain, as `(cache_seed, chain)`
        # (`_prompt_hashes`). Content hashes only: pool hits and resource fit
        # are always rechecked. Weak keys keep this scheduler-side cache out of
        # request serialization.
        self._prompt_hash_chains: WeakKeyDictionary[Sequence, tuple[int, list[int]]] = (
            WeakKeyDictionary()
        )
        # `_adopt_shipped_chain` outcomes; rejections should stay at 0.
        self.shipped_chains_adopted: int = 0
        self.shipped_chains_rejected: int = 0
        self.total_evicted_blocks: int = 0
        # `can_allocate_memoized`'s memo, validated against the hashes
        # evicted or remapped since (`_note_index_change`) and `clear_cache`.
        self._cached_walks: WeakKeyDictionary[Sequence, _CachedWalk] = (
            WeakKeyDictionary()
        )
        self._recent_index_changes: deque[int] = deque(maxlen=_RECENT_INDEX_CHANGES)
        self._index_changes = 0
        self._index_clears = 0
        self.walk_memo: bool = envs.ATOM_PREFIX_WALK_MEMO
        # `_hit_walk`, whose ids `allocate` claims; off = per-block walks.
        self.fast_prefix_walk: bool = envs.ATOM_PREFIX_FAST_WALK
        # Each seq's last fast walk, for its `allocate` to claim.
        self._admission_walks: WeakKeyDictionary[Sequence, _PrefixWalk] = (
            WeakKeyDictionary()
        )

        kv_events = getattr(config, "kv_events_config", None)
        self._events_enabled: bool = bool(kv_events and kv_events.enable)
        self._event_log: list[KVCacheEvent] | None = (
            [] if self._events_enabled else None
        )
        # The compressed KV blocks. Same class the sliding window uses for its
        # own index space — hash eviction has to happen at the same moment in
        # both or a prefix hit could be honoured by one pool and not the other.
        self.kv: KVBlockPool = make_block_pool(
            config,
            num_blocks,
            on_evict=self._record_evicted,
            cache_policy=envs.ATOM_PREFIX_CACHE_POLICY,
            protected_ratio=envs.ATOM_PREFIX_CACHE_PROTECTED_RATIO,
            on_remap=self._note_index_change,
            # a block table padded with zeros must never read a raw checkpoint image: PAGE units hold the state images and the SWA windows
            reserve_null_block=state_runtime.checkpoint_spec is not None
            or getattr(config, "swa_window_checkpoint_spec", None) is not None,
            kv_connector=kv_connector,
            # Decided by the scheduler (`Scheduler.__init__`).
            retain_waiting_prefix=retain_waiting_prefix,
            residue_classes=self.residue_classes,
        )
        # Hybrid KV (Muse Spark): the sliding-window layers live in a small second pool, addressed through the runner's swa_map
        # (atom/model_engine/swa_window.py). None when the engine runs the single-pool layout.
        self.swa: SwaWindowManager | None = None
        # The windows of finished requests, kept as PAGE units (model_engine/swa_window_checkpoint.py); None when the pool retains tails
        self.swa_checkpoints: SwaWindowCheckpoints | None = None
        # `(seq, boundary tokens) -> bool`, set by a KV connector that keeps the SWA tails beside its chunks: whether the tier holds the tail at
        # that boundary, which a joint (KV and state) load from the tier needs as much as it needs the state's image
        self.host_window_ok: Callable[[Sequence, int], bool] | None = None
        # `(seq, [(boundary blocks, hash)]) -> None`, set by a KV connector that reads its SWA tails out of the window images: called when a finishing
        # request has filed (or found already filed) the images of its windows, with the boundaries and the hashes they are held under
        self.swa_tail_hook: Callable[[Sequence, list[tuple[int, int]]], None] | None = (
            None
        )
        swa_pages = int(
            (getattr(config, "pool_entries", None) or {}).get(SWA_POOL_CLASS, 0)
        )
        if swa_pages and swa_hybrid_enabled(config):
            self.swa = SwaWindowManager(swa_pages, swa_window_of(config), block_size)
            logger.info(
                "[SWA-HYBRID] block manager: %d SWA pages, window %d tokens = %d blocks behind a boundary",
                swa_pages,
                self.swa.window,
                self.swa.back_blocks,
            )
            self.swa_checkpoints = self._make_swa_checkpoints(config)
            self.swa.checkpoints = self.swa_checkpoints
            if self.swa_checkpoints is not None and hasattr(self.kv, "dedupe"):
                # the images are filed under content hashes, not block ids: a second copy of a block's content is of no use to a hit and holds a unit
                self.kv.dedupe = True
        # Sequences whose prompt chain a content-sharing pool was already asked
        # for (`_fetch_shared_prefix`), by the seed it was asked under.
        self._shared_prefix_asked: WeakKeyDictionary[Sequence, int] = (
            WeakKeyDictionary()
        )
        # The background copies to tell the event stream of once they land:
        # by owner, the sequence, the first block it asked for and its chain.
        self._shared_fetches: dict[Any, tuple[Sequence, int, list[int]]] = {}
        # Per-request cache slot pool. Used by attention types with a
        # stateful per-request buffer (GDN recurrent state, V4 compressor
        # state). The backing tensor is pre-allocated by ModelRunner and
        # excluded from `num_kvcache_blocks` at sizing time, so admission only
        # needs free slot indices from this list.
        #
        # Slots are counted raw, not divided into per-request groups. What one
        # request occupies is a property of the request — `1 + num_spec` while
        # it speculates, 1 otherwise — and a checkpoint occupies exactly one
        # whatever the model does, so there is no single width to divide by.
        # `state_slots_per_req` is what a live request asks for.
        pool_entries: dict = getattr(config, "pool_entries", None) or {}
        pool_per_req: dict = getattr(config, "pool_entries_per_req", None) or {}
        # Slots live requests can take (transfer slots are carved off below), kept
        # so callers can tell "all slots busy" from "no slots were ever created".
        self.num_state_slots = int(pool_entries.get(STATE_SLOT_CLASS, 0))
        self.state_slots_per_req = int(pool_per_req.get(STATE_SLOT_CLASS, 1)) or 1
        # A P/D producer's transfer slots, sized by the runner past the live ones:
        # the top of the pool, where a finished request's state waits for its push.
        self.num_state_transfer_slots = config.state_transfer_slots
        if self.num_state_transfer_slots:
            self.num_state_slots -= self.num_state_transfer_slots
            logger.info(
                "State pool: %d slots for live requests, %d P/D transfer slots",
                self.num_state_slots,
                self.num_state_transfer_slots,
            )
        self._free_transfer_slots: deque[int] = deque(
            range(
                self.num_state_slots,
                self.num_state_slots + self.num_state_transfer_slots,
            )
        )
        # Finished requests moved to a transfer slot, and those that kept
        # their live slot because every transfer slot was taken.
        self.transfer_slot_moves = 0
        self.transfer_slots_full = 0
        # Finished requests whose state slots went back before their KV save ended.
        self.state_slots_released_early = 0
        # Tokens between rungs of the checkpoint ladder, shared by every
        # Pool.STATE class (--state-checkpoint-interval-tokens).
        #
        # Three regimes, and the sign carries the distinction:
        #   >0  ladder on, a rung every N tokens.
        #    0  state checkpointing off entirely. Nothing is kept, anywhere.
        #   -1  ladder off, checkpointing on: the demand rung and the prompt-end
        #       anchor still place checkpoints, the interval grid does not.
        #
        # -1 rather than reusing 0 for this, even though "no interval" reads
        # like zero: 0 is the documented off switch and it is also *reachable
        # by accident* — the snap below rounds an off-grid interval down and
        # can land on 0, so a `--block-size` typo currently fails safe. Giving 0
        # a second meaning would make that typo silently enable a caching policy
        # instead of disabling one.
        self.state_checkpoint_interval_tokens = max(
            -1, int(getattr(config, "state_checkpoint_interval_tokens", 0) or 0)
        )
        # See ATOM_STATE_CHECKPOINT_END_MARGIN and `_record_checkpoint_end`.
        self.state_checkpoint_end_margin = envs.ATOM_STATE_CHECKPOINT_END_MARGIN
        # Independent of the interval, because the demand rung is not part of
        # the grid: it is the one placement a *refused* hit makes for itself.
        # See `_record_checkpoint_demand` for what turning it off is testing.
        #
        # ATOM_STATE_CHECKPOINT_DEMAND wins over the config field when it is
        # exported, so the policy can be flipped for one run without editing a
        # launch script: =0 forces the rung off, =1 forces it on. Unset leaves
        # --state-checkpoint-demand in charge, so an unexported variable costs
        # nothing.
        self.state_checkpoint_demand = bool(
            getattr(config, "state_checkpoint_demand", True)
        )
        if envs.is_set("ATOM_STATE_CHECKPOINT_DEMAND"):
            self.state_checkpoint_demand = envs.ATOM_STATE_CHECKPOINT_DEMAND
        if not self.state_checkpoint_demand:
            logger.info(
                "[State Cache] demand rung disabled: the prompt-end anchor is "
                "the only checkpoint placement."
            )
        checkpoint_spec = state_runtime.checkpoint_spec
        # Read here rather than beside `state_offload` below, because the
        # coordinator has to know at construction whether anything can carry a
        # store: without a sink it must nominate nothing, since a pin nobody
        # releases holds a whole image out of the pool forever.
        from atom.model_engine.state_offload import (
            state_tier_capability,
            state_tier_chunk_tokens,
            state_tier_index_cap,
            state_tier_verified_for_s,
        )

        # A capability derived from the whole config, not the connector's name.
        # The name only says which class is constructed; whether that class
        # builds a `StateOffloadTier` also depends on the layout it resolves,
        # the pipeline depth, and its role. Installing an index against a
        # worker that will refuse the tier is what left stores emitted with
        # nowhere to go.
        self.state_tier_capability = state_tier_capability(config)
        kv_offload_enabled = self.state_tier_capability.hosts_state_tier
        # Only worth saying for a model that has state to offload. Every dense
        # engine would otherwise announce at startup that a tier it could never
        # use is off, which is true and useless.
        if (
            not kv_offload_enabled
            and checkpoint_spec is not None
            and self.state_tier_capability.reason
        ):
            logger.info(
                "[State Cache] CPU state tier off: %s.",
                self.state_tier_capability.reason,
            )
        self.paged_state_checkpoints: PagedStateCheckpointCoordinator | None = None
        if checkpoint_spec is not None:
            enabled = self.enable_prefix_caching and self.num_state_slots > 0
            self.paged_state_checkpoints = PagedStateCheckpointCoordinator(
                self.kv,
                checkpoint_spec,
                enabled=enabled,
                readable_midstep=state_runtime.transfer.readable_midstep,
                decode_keep=state_runtime.transfer.decode_keep,
            )
            if self.swa_checkpoints is not None:
                # The draft's ring checkpoints and the SWA window checkpoints are both made of this pool's units: either may be spent for
                # the other, and for a cached block, by one LRU
                self.paged_state_checkpoints.store.share_pool(
                    self.swa_checkpoints.store
                )
        # The rolling state class: per-request slots plus a content index over
        # the free ones. A checkpoint IS a free slot whose content is still
        # valid, so it holds no capacity of its own and never blocks admission.
        self.state = StateSlotPool(
            self.num_state_slots,
            transfer=(
                StateTransfer.none()
                if self.paged_state_checkpoints is not None
                else state_runtime.transfer
            ),
            hash_block_size=self.hash_block_size,
            enabled=self.enable_prefix_caching,
        )
        self._state_checkpoint_cache: StateCheckpointCache = (
            self.paged_state_checkpoints or self.state
        )
        if self.num_state_transfer_slots:
            # `deallocate` then hands a transfer slot back to its own list.
            self.state.release_many = self._release_live_or_transfer_slots
        # Where a readable backend can snapshot inside a forward; see
        # `midstep_target_ok`. Zero for a backend that cannot.
        self.midstep_grid = state_runtime.transfer.midstep_grid
        self.midstep_min_offset = state_runtime.transfer.midstep_min_offset
        if self.paged_state_checkpoints is not None:
            # A PAGE midstep checkpoint or decode image is built in a scratch
            # slot from this pool, then stored from there, within the copy
            # budget the runner's descriptor staging is sized to: one
            # definition for both.
            self.paged_state_checkpoints.attach_midstep_scratch(
                self.state,
                checkpoint_copy_ops_per_batch(getattr(config, "max_num_seqs", 0)),
            )
        # A checkpoint is filed under the content hash of the last block it
        # covers, so a rung that isn't a hash-block boundary can never be looked
        # up — the ladder would checkpoint into a void. The interval defaults to
        # 8192 while `hash_block_size` follows `--block-size` and
        # `--decode-context-parallel-size`, so ordinary flag combinations
        # (`--block-size 100`, dcp 3) land off the grid through no choice of the
        # user's. Snap down to the grid and say so, rather than refusing to
        # start — and rather than asserting, which `python -O` would drop and
        # leave the ladder cutting prefill chunks onto rungs nothing can reach.
        # `> 0` rather than truthy: -1 is not an interval to snap onto the grid,
        # it is the absence of one. Snapping it would give -4 and a warning
        # about a flag the user set deliberately.
        if (
            self.state.enabled
            and self.state_checkpoint_interval_tokens > 0
            and self.state_checkpoint_interval_tokens % self.hash_block_size
        ):
            snapped = snapped_checkpoint_interval(
                self.state_checkpoint_interval_tokens, self.hash_block_size
            )
            logger.warning(
                f"--state-checkpoint-interval-tokens="
                f"{self.state_checkpoint_interval_tokens} is not a multiple of "
                f"the prefix-cache hash block size {self.hash_block_size}; "
                f"snapping to {snapped or 'off (0)'}."
            )
            self.state_checkpoint_interval_tokens = snapped

        # Every Pool.STATE class. A tuple of one today — the sliding window
        # used to be the second member, back when it was a content-addressed
        # block pool that could gate a hit. It is now a per-request ring carried
        # by the state checkpoint, so it has nothing to say about hit length.
        # Kept plural because GDN's recurrent state is a second member the
        # moment it stops forking (see the state-cache protocol).
        self.state_caches: tuple[StateCache, ...] = (self._state_checkpoint_cache,)

        # Class names already warned about in `state_checkpoint_fates`. See
        # there for why the warning latches.
        self._warned_no_checkpoint_fates: set[str] = set()
        from atom.model_engine.state_offload import StateOffloadIndex

        # Joint boundaries, split by what the state leg cost: `hbm` forked a
        # resident checkpoint, `tier` paid an entry-sized H2D and a park. Almost
        # all `tier` means the state pool is too small for the concurrency.
        self.joint_boundaries = 0
        self.state_hbm_boundaries = 0
        # The number that says the tier is doing anything at all. Every other
        # counter here can be non-zero with the CPU tier switched off; this one
        # cannot, which makes it the only honest test of "did this feature run".
        # Suffixed `_boundaries` so an int counter no longer shares the bare name
        # `state_tier` with the state-tier object/module used across this PR
        # (`kimi_k3.state_tier`, `_JointPark`, `_state_tier`). The exported funnel
        # key and the log label keep the short `state_tier` string.
        self.state_tier_boundaries = 0
        # Joint boundaries with no image behind them: the forward rebuilds the
        # state (`JointBoundaryDecision.rebuilds_state`). Counted in
        # `joint_boundaries`, in neither of the two above.
        self.state_rebuilt_boundaries = 0
        # Admissions whose gated boundary neither tier could produce by the time
        # `allocate` ran. Non-zero is expected under pressure (the CPU index is
        # optimistic, and an HBM checkpoint can be unindexed inside the same
        # pass); a large fraction of `joint_boundaries` means the gate is
        # accepting boundaries that do not survive to attach.
        self.state_gate_lost_boundary = 0
        # Why the rest got none, keyed by the gate that stopped them.
        self.joint_skips: dict[str, int] = {}
        # The LMCache chunk size in tokens, read where the config is rather than
        # off the connector object.
        self._joint_chunk_tokens = 0
        # Only when a joint KV load is possible at all. Reading it reaches into
        # LMCache, an optional dependency: probing on an engine that hosts no
        # state tier logged a full `ModuleNotFoundError` traceback at WARNING
        # on every start, for a number that engine has no use for. The
        # capability above is the same gate the tier itself uses.
        if kv_offload_enabled:
            self._joint_chunk_tokens = state_tier_chunk_tokens(config)
        # The prompt-end anchor's grid when no joint load sets one: the LMCache
        # MP server's chunk, set when the native-state scheduler binds
        # (`align_anchor_to_tier_chunk`, `ATOM_SCHED_ANCHOR_TIER_CHUNK`).
        self._anchor_chunk_tokens = 0
        self.state_offload: StateOffloadIndex | None = None
        # (req_id, hash, target_group) admitted this pass and not yet handed to
        # the connector. Kept here rather than in the index because the slot
        # is this object's fact.
        self._state_loads: list[tuple] = []
        # req_id -> [(slot, monotonic stamp), ...], for loads whose request was
        # deallocated before the bytes landed. The slot is off the free list
        # until the report comes back; see `deallocate`. A *list* per id, not a
        # single tuple: `seq.id` is per-request not per-admission, so a
        # preempt/re-admit can park the same id twice while the first load is
        # still in flight. A single-value entry would overwrite -- silently
        # dropping the first slot (leaked forever) and, worse, releasing the
        # wrong slot when the first report arrives (a slot still being written).
        # Append instead and release oldest-first: the worker submits and reports
        # a request's loads in admission order, so the FIFO pop in
        # `settle_state_load`/`abandon_state_load` matches slot to report. The
        # stamp trusts `settle_state_load` to "always come": it does not, if the
        # worker that owed the report crashed or its completion was dropped. Then
        # the slot would sit off the free list forever and the state gate in
        # `can_allocate` would wedge the pool once every slot is stranded, so
        # `reconcile_orphan_load_slots` reclaims it after the same abandon
        # window the store pins use -- the load-side twin of
        # `reclaim_stale_state_store_pins`.
        self._orphan_load_slots: dict[object, list[tuple[int, float]]] = {}
        self._orphan_load_slots_reclaimed: int = 0
        # `kv_offload_enabled` is the whole switch: without a connector to
        # carry a transfer there is nothing beneath the pool, and a hash whose
        # KV left HBM could not be resumed from anyway.
        #
        # The index no longer reaches into `StateSlotPool`. A K3 checkpoint is
        # a PAGE image in the KV pool (#2045), so the spill source is a set of
        # units the coordinator owns, not a slot the pool is about to hand
        # away -- which is what the staging ring existed to rescue.
        if kv_offload_enabled:
            self.state_offload = StateOffloadIndex(
                can_store=self.state_tier_capability.can_store_state,
                can_load=self.state_tier_capability.can_load_state,
                # The codec stores one `image_bytes` image per entry (the
                # worker turns the tier off unless its entry is exactly that).
                # Not `slot_bytes`: under MTP a slot holds more than an image
                # (DSpark3: 42.45 vs 29.51 MiB), and dividing by it would cap
                # this index a third below the codec, hiding images it holds.
                max_cpu_entries=state_tier_index_cap(checkpoint_spec, config),
                verified_for_s=state_tier_verified_for_s(config),
            )
            # Attached rather than passed at construction: the coordinator is
            # built before the switch is read (it needs `checkpoint_spec`,
            # which comes off `state_runtime`). One object, two uses -- the
            # coordinator votes off `hashes` and drains stores into it.
            if self.paged_state_checkpoints is not None:
                self.paged_state_checkpoints.attach_offload(
                    self.state_offload,
                    sink=self.state_tier_capability.can_store_state,
                )
        # The demand funnel: recorded at admission, cut for when a prefill
        # chunk is shortened to land on it, kept when the state pool files it.
        # Counted at all three because a gap between any two is a different
        # bug, and they are indistinguishable in the hit rate alone.
        self.demands_recorded: int = 0
        self.chunks_cut_for_demand: int = 0
        self.demands_declined_no_room: int = 0
        # Dropped because the demand's chunk floor is a nonzero hit: the shape a
        # floored anchor leaves the next turn, and also a real fork under one
        # chunk above a grid rung (`_record_checkpoint_demand`).
        self.demands_dropped_at_grid_hit: int = 0
        # The anchor's own cut counter, kept separate from the demand's: the
        # anchor fires on nearly every prompt and would drown the convergence
        # signal `chunks_cut_for_demand` exists to expose.
        self.chunks_cut_for_end: int = 0
        # Ladder, demand or anchor positions a forward covered but could not
        # snapshot even after moving back onto its grid: too close to the
        # forward's start for the conv window, or the forward started off the
        # block grid. Each is a checkpoint the cutting ladder would have kept.
        self.midstep_positions_unreadable: int = 0

    @classmethod
    def compute_hash(cls, token_ids: array.array, prefix: int = -1):
        return block_hash(token_ids, prefix)

    def complete_previous_state_batch(self) -> None:
        """Complete state reads and copies issued by the previous batch."""
        self.state.release_pins()
        self.complete_previous_checkpoint_batch()

    def complete_previous_checkpoint_batch(self) -> None:
        """Complete the PAGE checkpoint copies and restores the previous batch
        issued: stores turn READY (and are nominated for the CPU tier), restore
        pins and scratch slots go back.

        Idempotent, and safe with no pass in between: every op it completes
        was begun by `take_checkpoint_ops` for a batch that has since been
        issued. An idle DP pass, which builds no batch, calls this alone.
        Not `state.release_pins`: that is a per-pass clock (a pin for the next
        batch survives exactly one call), so only a scheduling pass may tick it.
        """
        if self.paged_state_checkpoints is not None:
            self.paged_state_checkpoints.complete_previous_batch()
        if self.swa_checkpoints is not None:
            self.swa_checkpoints.complete_previous_batch()

    def take_state_maintenance_ops(self) -> StateMaintenanceOps:
        """Drain state maintenance for the batch being built."""
        relocations = self.state.take_relocations()
        stores = restores = post_forward = window_stores = window_restores = ()
        if self.paged_state_checkpoints is not None:
            stores, restores = self.paged_state_checkpoints.take_checkpoint_ops()
            post_forward = self.paged_state_checkpoints.take_post_forward_ops()
        if self.swa_checkpoints is not None:
            window_stores, window_restores = self.swa_checkpoints.take_ops()
            self.swa.restores_drained()
        return StateMaintenanceOps(
            relocations=relocations,
            checkpoint_stores=stores,
            checkpoint_restores=restores,
            block_copies=self.kv.take_block_copies(),
            window_stores=window_stores,
            window_restores=window_restores,
            post_forward_stores=post_forward,
        )

    def state_checkpoint_fates(self) -> dict[str, int]:
        """Summed fates across every state class, for the periodic stats line.

        Accumulates whatever each class's ``checkpoint_fates()`` returns, so a
        new counter appears here with no change to this method. A class without
        the method is skipped with a warning, latched per class: the caller is a
        periodic stats line and the omission is a static property of the build.
        """
        totals: dict[str, int] = {}
        for cache in self.state_caches:
            fates_fn = getattr(cache, "checkpoint_fates", None)
            if fates_fn is None:
                name = type(cache).__name__
                if name not in self._warned_no_checkpoint_fates:
                    self._warned_no_checkpoint_fates.add(name)
                    logger.warning(
                        "state_checkpoint_fates: %s does not implement "
                        "checkpoint_fates(); its counters are excluded from "
                        "totals",
                        name,
                    )
                continue
            for k, v in fates_fn().items():
                totals[k] = totals.get(k, 0) + v
        return totals

    def _make_swa_checkpoints(self, config) -> SwaWindowCheckpoints | None:
        """The window checkpoint store over the paged pool, if the runner sized the engine for it (`Config.swa_window_checkpoint_spec`).

        Not on when the pool could not keep a window per lane: the checkpoints compete with the prefix cache for units, and at less than
        `window_checkpoint_floor` images in a quarter of the pool they would only push the cache out and be pushed out in turn.
        """
        spec = getattr(config, "swa_window_checkpoint_spec", None)
        if spec is None:
            return None
        floor = window_checkpoint_floor(config.max_num_seqs)
        units = spec.units_per_checkpoint
        if floor * units > self.kv.num_usable_blocks // 4:
            logger.warning(
                "[SWA-HYBRID] window checkpoints off: %d images of %d units (a window for each of %d requests and 4 more) do not fit in a quarter "
                "of the %d paged blocks",
                floor,
                units,
                config.max_num_seqs,
                self.kv.num_usable_blocks,
            )
            return None
        logger.info(
            "[SWA-HYBRID] window checkpoints: a %d-block window is %d B = %d units of %d B in the paged pool, filed from a boundary %d tokens deep; the "
            "images and the cached blocks share one LRU (no quota, no reserved share)",
            self.swa.back_blocks,
            spec.image_bytes,
            units,
            spec.page_unit_bytes,
            int(ADMIT_MULTIPLE * units * self.hash_block_size),
        )
        return SwaWindowCheckpoints(
            self.kv, spec, self.swa.back_blocks, enabled=self.enable_prefix_caching
        )

    def _note_index_change(self, h: int) -> None:
        """`h` left the KV index or moved to another block id."""
        self._index_changes += 1
        self._recent_index_changes.append(h)

    def _record_evicted(self, h: int) -> None:
        """A hash the block pool just dropped: report it, and settle the state.

        The crossing belongs here rather than in either pool — the two are
        addressed by one chained content hash and a prefix hit claims both, so
        neither can be left holding a boundary the other can no longer honour.
        Without this the state pool keeps handing slots to checkpoints nothing
        can reach and spends live ones to make room for them.
        """
        self.total_evicted_blocks += 1
        self._note_index_change(h)
        if self._event_log is not None:
            # Evictions in a row report as one event: a load evicts a block for
            # each it brings in, a thousand at a time.
            last = self._event_log[-1] if self._event_log else None
            if (
                type(last) is BlockRemoved
                and last.medium == MEDIUM_GPU
                and last.group_idx is None
            ):
                last.block_hashes.append(h)
            else:
                self._event_log.append(_make_block_removed([h]))
        self._state_checkpoint_cache.unindex(h)
        if self.swa_checkpoints is not None:
            self.swa_checkpoints.unindex(h)

    def _fresh_block(self, position: int | None = None) -> int:
        """Take a block for content this step is about to compute, at table
        `position`, which only a pool placing blocks by position reads
        (`ResidueClassBlockManager`).

        The raise is unreachable through `Scheduler` and the checkpoint cache
        cannot make it reachable: a READY unpinned checkpoint counts as
        available, and each caller sits right behind a pin-aware check that
        counts the same set. `allocate` protects the checkpoint it is about to
        pin -- the joint boundary when that image is in HBM, otherwise the
        HBM-hit checkpoint -- and sees the pin taken before the fresh blocks,
        and the draft lookahead an admission allocates right after its
        `allocate` included: `can_allocate` charged those blocks
        (`draft_lookahead_blocks`) against the HBM-hit checkpoint, and when a
        joint needs more, `_fit_joint` charges that same demand plus the private
        tail against the checkpoint `allocate` will pin. `may_append` follows
        `can_append`. Both ask about the same
        eligible set (`_is_evictable`:
        READY, unpinned): pins this pass's prefill admissions took -- a mixed
        step's -- are outside it for both, and nothing is consumed between the
        two (the scheduler's decode loop may preempt in between, which only
        frees). Under contention the reachable outcome is a refused admission
        or a skipped decode, not this.
        """
        if not self._ensure_page_units(1):
            raise AssertionError("No PAGE unit available for a fresh KV block")
        block_id = self.kv.pop()
        self.kv.allocate(block_id)
        if self.swa is not None:
            self.swa.invalidate(block_id)
        return block_id

    def disown_claimed_prefix(self, seq: Sequence, keep_blocks: int = 0) -> bool:
        """Make this seq's claimed canonical prefix private, in place.

        A disown sets ``num_cached_tokens = 0`` so the forward recomputes from
        token 0, but ``block_table`` still points at the hash-indexed blocks
        this seq took with ``kv.claim`` -- blocks another sequence may be
        decoding out of. Recomputing writes KV in place into those shared
        blocks and tears the other holder's values (non-reproducible
        corruption -- this is review finding #2). This hands each claimed
        prefix block in ``block_table[keep_blocks:]`` back (``kv.free``) and
        drops a fresh private block (``_fresh_block``) into the same slot, so
        the table length and every other position's mapping are unchanged. The
        fresh tail (``hash == -1``) is already private and is left untouched;
        so is a still-shared block below ``keep_blocks``.

        Returns ``False`` when the pool cannot back the private copies -- the
        caller must then abandon this admission (deallocate + requeue) rather
        than run a forward over shared blocks. Only blocks still shared at
        ``ref_count > 1`` cost a net PAGE unit here (``free`` releases nothing
        while another holder remains), and ``can_allocate`` never reserved them
        (it subtracts already-used hit blocks from ``num_new_blocks``); those
        are reserved up front. ``ref_count == 1`` blocks recycle their own unit
        and never fail.
        """
        if not self.enable_prefix_caching:
            return True
        table = seq.block_table
        n_shared = sum(
            1
            for i in range(keep_blocks, len(table))
            if self.kv.block(table[i]).hash != -1
            and self.kv.block(table[i]).ref_count > 1
        )
        if n_shared and not self._ensure_page_units(
            n_shared, span=(keep_blocks, len(table))
        ):
            return False
        for i in range(keep_blocks, len(table)):
            if self.kv.block(table[i]).hash == -1:
                continue  # already-private fresh tail (or a prior disown)
            self.kv.free(table[i])
            table[i] = self._fresh_block(i)
        return True

    def _checkpoint_has_room(
        self, live_blocks: int = 0, protected_hash: int | None = None
    ) -> bool:
        """Whether an image still fits once `live_blocks` have been taken.

        `live_blocks` is what the admission asking this is about to allocate.
        Counting it is the difference between "there is room for an image" and
        "there is room for this request and an image", and only the second is
        the question: the request's blocks are taken first.

        `protected_hash` is the checkpoint the same admission is about to pin,
        excluded from what eviction could reclaim — the same argument
        `can_allocate` passes to `_has_page_units` on the next line, so the
        two gates in one pass agree on what is spendable.

        `True` when no PAGE-backed checkpoints exist at all: a fork checkpoint
        costs the pool nothing, so there is nothing to gate.
        """
        if self.paged_state_checkpoints is None:
            return True
        return self.paged_state_checkpoints.has_available_units(
            live_blocks
            + self._num_walk_blocks
            + self.paged_state_checkpoints.store.units_per_checkpoint,
            protected_hash=protected_hash,
        )

    def _has_page_units(
        self,
        count: int,
        protected_checkpoint_hash: int | None = None,
        seq: Sequence | None = None,
        *,
        span: tuple[int, int] | None = None,
    ) -> bool:
        """Whether `count` PAGE units can be had. `seq` (the sequence admitted)
        and `span` (table positions) are for a pool placing blocks by position
        (`ResidueClassBlockManager`); any unit serves here."""
        if self.paged_state_checkpoints is None:
            if self.swa_checkpoints is not None:
                return self.swa_checkpoints.has_available_units(count)
            return self.kv.has_free(count)
        return self.paged_state_checkpoints.has_available_units(
            count, protected_hash=protected_checkpoint_hash
        )

    def _ensure_page_units(
        self, count: int, *, span: tuple[int, int] | None = None
    ) -> bool:
        if self.paged_state_checkpoints is None:
            if self.swa_checkpoints is not None:
                return self.swa_checkpoints.ensure_free_units(count)
            return self.kv.has_free(count)
        return self.paged_state_checkpoints.ensure_free_units(count)

    def num_pool_blocks(self, seq_len: int) -> int:
        """KV pool blocks a `seq_len`-token sequence occupies on this rank.

        Under DCP a rank stores only its interleaved shard, so this is a factor
        of `dcp_world_size` below the global `ceil(seq_len / block_size)`. The
        pool is sized in these same per-rank units, so this is the only count
        that may be compared against `kv.num_usable_blocks` — whether to draw from the
        pool (`can_allocate`/`allocate`) or to reject a prompt as too large for
        it (`Scheduler._unschedulable_reason`).
        """
        if self.dcp_world_size <= 1:
            return (seq_len + self.block_size - 1) // self.block_size
        from atom.distributed.dcp_layout import get_dcp_local_seq_lens

        local_len = get_dcp_local_seq_lens(
            np.array([seq_len]),
            self.dcp_world_size,
            self.dcp_rank,
            self.cp_kv_cache_interleave_size,
        )[0]
        return int((local_len + self.block_size - 1) // self.block_size)

    def draft_lookahead_blocks(self, seq_len: int) -> int:
        """Blocks past `num_pool_blocks(seq_len)` that `draft_lookahead` adds.

        What admission charges on top of the prompt, so the block `may_append`
        takes for a forward ending at `seq_len` was paid for in the same pass.
        """
        if not self.draft_lookahead:
            return 0
        return self.num_pool_blocks(
            seq_len + self.draft_lookahead
        ) - self.num_pool_blocks(seq_len)

    @property
    def prefix_resume(self) -> PrefixResume:
        """What resuming at a cached prefix needs, for DP routing credit
        (`OffloadTierProfile.with_prefix_resume`): the gates `_evaluate` and
        `_joint_kv_boundary` apply, and where `_record_checkpoint_end` puts
        an anchor. Sent in READY: the router's process builds no BlockManager.
        """
        hbs = self.hash_block_size
        stateful = self.enable_prefix_caching and self.num_state_slots > 0
        needs_checkpoint = (
            stateful
            and not self.state_replay_tokens
            and (
                self.paged_state_checkpoints is not None
                or not self.state.transfer.replays
            )
        )
        # Where `replay_start` begins a replayed state's prefill below a hit.
        replays = self.state.transfer.replays
        replay = 0
        if stateful:
            replay = replay_backoff(replays, self.state_replay_tokens, hbs)
        # `_replay_hit`: a load under a bounded replay is KV-only
        # (`replay_kv_load`).
        kv_only_replay = bool(replay) and not replays
        # The room `_record_checkpoint_end` and `checkpoint_limit` leave behind a
        # checkpoint. A resume needs every class's, so the widest room bounds
        # the anchor; `inf`: some class keeps none at all.
        room = max((c.successor_room for c in self.state_caches), default=inf)
        interval = self.state_checkpoint_interval_tokens
        if isinf(room):
            interval, room = 0, 0
        room = anchor_room(
            room, self.min_final_prefill_rows, self.state_checkpoint_end_margin
        )
        backoff = anchor_backoff(room, hbs)
        if self.plans_midstep:
            # A readable forward files the anchor at its own grid position at
            # or below it (`midstep_positions`).
            backoff += midstep_snap_bound(self.midstep_grid, hbs)
        rebuild_tail = 0
        if self.state_rebuild is not None and self.state_offload is not None:
            rebuild_tail = self.state_rebuild.tokens
        # The floor `_record_checkpoint_end` applies: the joint load's chunk,
        # or the one an LMCache MP scheduler set when it bound.
        grid = anchor_grid(self._anchor_grid_tokens(), hbs)
        return PrefixResume(
            needs_checkpoint=bool(needs_checkpoint),
            checkpoint_interval=interval,
            rebuild_tail_tokens=rebuild_tail if self._joint_chunk_tokens > 0 else 0,
            anchor_backoff_tokens=backoff,
            anchor_grid_tokens=grid,
            hash_block_tokens=hbs,
            replay_backoff_tokens=replay,
            kv_only_replay=kv_only_replay,
        )

    @property
    def max_prompt_blocks(self) -> int:
        """Most blocks one sequence can hold of an otherwise empty pool: the
        ceiling of `Scheduler._unschedulable_reason` and `max_pool_tokens`."""
        return self.kv.num_usable_blocks

    @property
    def max_pool_tokens(self) -> int:
        """Longest prompt, in global tokens, whose KV fits an entirely empty pool.

        Bisects `num_pool_blocks`, which is monotone in `seq_len`, rather than
        inverting it in closed form: under block-level interleaving
        (`cp_kv_cache_interleave_size > 1`) a rank's share is not a plain
        `seq_len / dcp_world_size`, and an inverse derived by hand would drift
        from the allocator as soon as that arithmetic moved. Runs once, at
        startup.

        Mirrors the ceiling `Scheduler._unschedulable_reason` enforces, so the
        frontend can predict that verdict and refuse an oversized prompt with an
        error while it is still answering the client, instead of leaving the
        scheduler to discover it once the client is already waiting. The API
        server needs it published because the engine measures the physical
        `num_kvcache_blocks`, while this limit uses `max_prompt_blocks`
        after reserving padding; the frontend's Config knows neither value.
        """
        capacity = self.max_prompt_blocks
        # A prompt this long needs more than `capacity` blocks on some rank, so
        # it bounds the search from above: each rank holds at least
        # `1 / dcp_world_size` of it, i.e. over `capacity` blocks' worth.
        hi = (capacity + 1) * self.block_size * max(1, self.dcp_world_size)
        lo = 0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.num_pool_blocks(mid) + self.draft_lookahead_blocks(mid) <= capacity:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _effective_block_size(self):
        return self.block_size * self.dcp_world_size

    def _hash_block_size(self) -> int:
        return self.hash_block_size

    def _n_hash_blocks(self, seq: Sequence) -> int:
        hbs = self.hash_block_size
        return (len(seq) + hbs - 1) // hbs

    def _hash_block_tokens(self, seq: Sequence, i: int) -> array.array:
        hbs = self.hash_block_size
        return seq.token_ids[i * hbs : (i + 1) * hbs]

    def _hash_run(
        self, seq: Sequence, start: int, end: int, parent: int, known=()
    ) -> tuple[list[int], list[bytes]]:
        """`(hashes, token bytes)` of hash blocks `[start, end)` of `seq`,
        chained from `parent` (block `start - 1`'s hash, or the seed).

        Hashes `known` (the seq's prompt chain) names are taken from it; the
        rest are hashed here, a run in one pass (`chained_block_hashes`, the
        same digests as `compute_hash` block by block). The bytes are what each
        block keeps (`Block.token_bytes`), sliced off one copy of the run: an
        untracked object per block where an `array` slice was a tracked one.
        """
        if end <= start:
            return [], []
        hbs = self.hash_block_size
        tokens = seq.token_ids
        if end - start == 1:  # a decode step's block: one slice serves both
            block = tokens[start * hbs : end * hbs]
            if start < len(known):
                return [known[start]], [block.tobytes()]
            return [self.compute_hash(block, parent)], [block.tobytes()]
        named = min(max(len(known), start), end)
        hashes = list(known[start:named])
        if named < end:
            prev = hashes[-1] if hashes else parent
            hashes += chained_block_hashes(tokens, hbs, named, end, prev)
        step = hbs * TOKEN_ITEMSIZE
        raw = tokens[start * hbs : end * hbs].tobytes()
        return hashes, [raw[o : o + step] for o in range(0, len(hashes) * step, step)]

    def _replay_hit(self, seq: Sequence, compressed_hit: int, hit: int) -> int:
        """`hit` widened to `compressed_hit` when replaying is cheaper.

        Without a replay the forward resumes at the checkpoint `hit`, or at the
        LMCache MP hit (`kv_prefix_tokens`) if that is further, which brings its
        state image along. A replay resumes `state_replay_tokens` below the
        furthest full-attention KV: the HBM `compressed_hit`, or LMCache's
        KV-only reach (`kv_only_tokens`) when that is further, in which case
        the connector loads the KV past the HBM hit first (`replay_kv_load`).
        Records on `seq` whether the hit it returns replays (`replay_start`).
        """
        hbs = self.hash_block_size
        seq.replays_hit = seq.replay_kv_load = False
        if not self.state_replay_tokens or not seq.has_per_req_cache:
            return hit
        # The connector skips a load under OFFLOAD_MIN_LOAD_TOKENS, so neither
        # LMCache figure counts unless it clears that above where it starts.
        min_load = self._min_load_tokens
        resume = hit * hbs
        tier_hit = int(seq.offload_joint.kv_prefix_tokens or 0)
        if tier_hit - resume >= min_load:
            resume = tier_hit
        in_hbm = compressed_hit * hbs
        end = in_hbm
        tier_kv = int(seq.offload_joint.kv_only_tokens or 0)
        if tier_kv - in_hbm >= min_load:
            end = tier_kv
        if end - resume <= self.state_replay_tokens:
            return hit
        seq.replays_hit = True
        seq.replay_kv_load = end > in_hbm
        return compressed_hit

    def fall_back_to_hbm_replay(self, seq: Sequence) -> None:
        """A replay's KV-only load will not run: replay below the HBM hit.

        The state slot is fresh (`allocate` restored no checkpoint), so the HBM
        hit is no place to resume; the forward replays below it instead, and
        rewrites the blocks past it the load would have filled.
        """
        seq.replay_kv_load = False

    def _prompt_hashes(self, seq: Sequence) -> list[int]:
        """`seq`'s prompt-block hash chain, computed once per `cache_seed`;
        starts from the frontend's when it checks out (`_adopt_shipped_chain`)."""
        seed = seq.cache_seed
        cached = self._prompt_hash_chains.get(seq)
        if cached is None or cached[0] != seed:
            cached = (seed, self._adopt_shipped_chain(seq))
            self._prompt_hash_chains[seq] = cached
        return cached[1]

    def full_prompt_chain(self, seq: Sequence) -> list[int]:
        """`seq`'s prompt-block hash chain over every full prompt block: the
        chain admission walks (`_prompt_hashes`), completed where no walk has
        reached yet. Hashed once per block either way."""
        chain = self._prompt_hashes(seq)
        n = full_prompt_blocks(seq, self.hash_block_size)
        if len(chain) < n:
            h = chain[-1] if chain else seq.cache_seed
            for i in range(len(chain), n):
                h = self._block_hash(seq, chain, i, h)
        return chain

    def _adopt_shipped_chain(self, seq: Sequence) -> list[int]:
        """The frontend's chain for `seq` (consumed), or `[]` to hash here.
        Adopted only if it was minted for this block size and seed from these
        prompt tokens (`prompt_fingerprint`), and its first, middle and last
        links rehash equal here (the same hash function). Then trusted whole:
        walks, `allocate`, `hash_blocks` and `publish_loaded_prefix` read it."""
        shipped = getattr(seq, "prompt_hash_chain", None)
        if shipped is None:
            return []
        seq.prompt_hash_chain = None
        hbs, seed = self.hash_block_size, seq.cache_seed
        n = full_prompt_blocks(seq, hbs)
        packed = shipped.hashes
        if (shipped.hash_block_size, shipped.cache_seed, len(packed)) != (hbs, seed, n):
            return self._reject_shipped_chain(
                f"minted for hash block {shipped.hash_block_size}, seed "
                f"{shipped.cache_seed}, {len(packed)} blocks; this engine wants "
                f"{hbs}, {seed}, {n}"
            )
        if (shipped.num_prompt_tokens, shipped.fingerprint) != (
            seq.num_prompt_tokens,
            prompt_fingerprint(seq),
        ):
            return self._reject_shipped_chain("it was minted from other tokens")
        chain = packed.tolist()

        def link_holds(i: int) -> bool:
            prev = chain[i - 1] if i else seed
            return chain[i] == self.compute_hash(self._hash_block_tokens(seq, i), prev)

        if n and not all(map(link_holds, {0, n // 2, n - 1})):
            return self._reject_shipped_chain("its hashes differ from this engine's")
        self.shipped_chains_adopted += 1
        return chain

    def _reject_shipped_chain(self, why: str) -> list[int]:
        # Warn once: a frontend/engine mismatch repeats on every request.
        if not self.shipped_chains_rejected:
            logger.warning(
                "Prefix cache: rehashing a prompt chain the frontend shipped, "
                "%s. Prefix hits are unaffected; the scheduler thread pays "
                "the hashing.",
                why,
            )
        self.shipped_chains_rejected += 1
        return []

    def _block_hash(self, seq: Sequence, chain: list[int], i: int, prev: int) -> int:
        """Chained hash of block `i` given block `i - 1`'s hash `prev`, read
        from or appended to `chain` (`_prompt_hashes`, full prompt blocks)."""
        if i < len(chain):
            return chain[i]
        h = self.compute_hash(self._hash_block_tokens(seq, i), prev)
        if i == len(chain) and i < full_prompt_blocks(seq, self.hash_block_size):
            chain.append(h)
        return h

    def _gated_hit(
        self,
        seq: Sequence,
        compressed_hit: int,
        block_hashes: list[int],
        assume_checkpointed: bool = False,
    ) -> int:
        """Rightmost boundary every Pool.STATE class can resume from.

        Each class answers "the rightmost boundary <= X that I accept", and no
        class is monotone in another's answer, so they cannot be applied in
        series: the largest SWA-complete boundary need not carry a state
        checkpoint, and walking back to one that does can land on a boundary
        whose trailing SWA window is gone. `allocate` then calls
        `swa.claim_cached` for a hash the SWA pool never promised — which is
        exactly the guarantee that method's docstring asks the caller for.

        So run to a fixpoint: keep passing the candidate around the classes
        until a full round changes nothing. Every answer is <= its input, so
        each round either terminates or strictly decreases; 0 is absorbing.
        Classes that do not apply are the identity, so a build with one class
        settles on the first round.

        `assume_checkpointed` passes straight through to every class, giving the
        joint counterfactual: not "the answer minus one class's gate" but "the
        answer if every ladder were dense". A boundary the other classes decline
        anyway is one no checkpoint would rescue.
        """
        boundary = compressed_hit
        while boundary > 0:
            settled = True
            for cache in self.state_caches:
                accepted = cache.resumable_hit(
                    seq,
                    boundary,
                    block_hashes,
                    assume_checkpointed=assume_checkpointed,
                )
                if accepted != boundary:
                    boundary = accepted
                    settled = False
                    if boundary == 0:
                        return 0
            if settled:
                break
        return boundary

    def pool_occupancy(self) -> dict[str, int]:
        used = self.kv.num_used
        free = self.kv.num_free
        hashed = self.kv.num_indexed
        return {
            "used": used,
            "free": free,
            "total": self.kv.num_usable_blocks,
            "hashed": hashed,
            "retained": max(0, hashed - used),
            "evicted_total": self.total_evicted_blocks,
        }

    def _joint_kv_boundary(
        self,
        seq: Sequence,
        hbm_boundary: int,
        block_hashes: list[int],
    ) -> JointBoundaryDecision:
        """The boundary above the HBM hit that BOTH legs can reach, as a value.

        A pure computation: it reads the seq's KV-leg inputs and the caches and
        returns a `JointBoundaryDecision`, but writes nothing on the seq and
        moves no funnel counter. `can_allocate` decides whether to commit the
        result -- a real admission calls `_commit_joint_boundary`, a fit probe
        discards it. Separating the two is what let the `record` flag that used
        to thread down through here disappear.

        `can_allocate` walks the HBM prefix cache and nothing else, so an
        evicted prefix stops at the first miss even when LMCache holds every
        block. This looks past that: the KV leg fetches `[hbm, B)` from LMCache
        while the state leg fetches B's checkpoint from the tier, and the two
        land on one boundary or neither runs.

        The grids do not line up -- a state rung is a hash-block boundary, the
        KV leg moves whole chunks. Rather than discard every unaligned rung, the
        KV leg is aimed at the chunk *covering* B while the request claims only
        B: overshooting costs one chunk into blocks the forward is about to
        rewrite, undershooting would be silent wrong output.
        """
        if self.state_offload is None:
            return self._no_joint("off")
        # PAGE is now the served class, not the excluded one. This used to
        # read `is not None` and refuse -- correct while a K3 checkpoint was an
        # Active Slot the tier spilled out of `StateSlotPool`. #2045 moved the
        # image into the KV pool, and with it the whole reason the joint path
        # exists: HBM's `state ⊆ KV` (`_record_evicted` unindexes a checkpoint
        # the instant its boundary block is spent) means a checkpoint can no
        # longer outlive its KV in HBM -- so when LMCache hands the KV back,
        # nothing hands the state back unless the two are fetched together.
        if not seq.has_per_req_cache or self.paged_state_checkpoints is None:
            return self._no_joint("no_paged_checkpoints")
        # A receive's producer writes the state whole: no boundary needs ours.
        if self.receives_state_whole(seq):
            return self._no_joint("state_supplied")
        hbs = self._hash_block_size()
        # Resolved once from config at construction (`state_tier_chunk_tokens`),
        # not off the connector object: the scheduler holds whatever
        # `get_kvconnector` returned, and one without `chunk_size` would zero
        # this and disable the feature silently.
        chunk = self._joint_chunk_tokens
        lmc_tokens = int(seq.offload_joint.kv_prefix_tokens or 0)
        if chunk <= 0:
            return self._no_joint("no_chunk_size")
        # Floored to the grid everything below compares against, so the
        # covering-chunk check becomes true by construction rather than by
        # luck. (`get_num_new_matched_tokens` withholds one token on a
        # full-prompt hit, which takes the lookup off the grid.)
        lmc_tokens = (lmc_tokens // chunk) * chunk
        hbm_tokens = hbm_boundary * hbs
        if lmc_tokens <= hbm_tokens:
            return self._no_joint("lmcache_within_hbm")
        # The KV leg moves whole chunks. A legal start is the compressed hit's
        # chunk floor when that floor is already at or above the gated hit, and
        # the gated hit itself when the hit is on the grid. An unaligned hit
        # cannot be rounded down onto shared blocks, and rounding the start
        # *up* would leave a hole the forward then skips. The start then stays
        # on the hit's own chunk floor; `allocate` reloads that partial chunk
        # into private blocks and keeps the rung above the real HBM hit.
        cap = min(lmc_tokens // hbs, self._n_hash_blocks(seq) - 1)
        if cap <= hbm_boundary:
            return self._no_joint("no_room_above_hbm")
        chain = self._chain_to(seq, block_hashes, cap)
        # One scan: `_gated_hit` already returns the rightmost rung
        # `_resumable_from` accepts, so a decrement-and-rescan walk would spend
        # a fixpoint pass per rung to reach the same answer.
        candidate = self._gated_hit(seq, cap, chain)
        # A state that holds only trailing positions needs no rung, when the
        # forward from the boundary writes all of them.
        rebuilt = self._rebuild_boundary(seq, cap, len(block_hashes))
        state_rebuilt = rebuilt > candidate
        if state_rebuilt:
            candidate = rebuilt
        # The KV leg brings the SWA tail of Muse Spark's hybrid layout with it (a Store that holds the tails as objects of their own):
        # a rung is a boundary only where the tier has the tail too
        has_window = self.host_window_ok
        while (
            has_window is not None
            and candidate > hbm_boundary
            and not has_window(seq, candidate * hbs)
        ):
            candidate = self._gated_hit(seq, candidate - 1, chain)
            state_rebuilt = state_rebuilt and candidate == rebuilt
        if candidate <= hbm_boundary:
            return self._no_joint("no_rung_above_hbm")
        tokens = candidate * hbs
        h = chain[candidate - 1]
        # Cannot fail given the two premises above; kept as their assertion.
        kv_tokens = -(-tokens // chunk) * chunk
        if kv_tokens > lmc_tokens:
            return self._no_joint("covering_chunk_beyond_lookup")
        # Everything up to the compressed hit is this prompt's KV and is still
        # in the pool -- what `_gated_hit` cut was resumability, not residency.
        # Below the joint boundary those blocks are read-only for this request
        # (the forward starts at the boundary), so claiming them is free, and
        # it is the difference between the KV leg fetching `[hit, B)` and
        # fetching `[0, B)` with the front half already sitting in HBM.
        #
        # `candidate > hbm_boundary` and `hbm_boundary` is the RIGHTMOST rung
        # `<= compressed_hit`, so the boundary is always past the compressed
        # hit and this min is always the compressed hit. Written as a min
        # anyway: the invariant belongs to `_gated_hit`, not here.
        claim_blocks = min(len(block_hashes), candidate)
        # Chunk floor of the compressed hit. `claim_blocks >= hbm_boundary`,
        # so this is already >= the chunk floor of the gated hit: when it
        # sits below `hbm_tokens` it equals `(hbm_tokens // chunk) * chunk`,
        # and an aligned hit never needs lifting. Not `max(..., hbm_tokens)`:
        # that would pull an unaligned hit up off the grid and either refuse
        # the joint or refetch KV the pool still holds. A floor still below
        # the hit is the partial chunk `allocate` refills privately.
        claim_tokens = ((claim_blocks * hbs) // chunk) * chunk
        # The invariant above holds where `_gated_hit` is the only gate. With the SWA window pool the window gate (`_swa_gated_hit`) also cuts
        # the hit: a request whose whole KV chain is resident can have no window page in HBM at any rung with a state, so the hit gates to 0
        # while the Store holds the state image and the tail window of a boundary that is *inside* the resident chain. Then the claim reaches
        # the boundary, the KV leg is empty (`joint_kv_already_resident`), the joint is disowned and the whole prompt is recomputed (the 300k
        # token "cold" requests of a long multi-turn workload). The leg still has to exist, because it is what brings the window tail (and the
        # state image) along. With the window pool it spans the window itself: the tail load binds fresh SWA pages to the blocks of
        # `[boundary - window, boundary)` and fills them, so those blocks have to be this request's own (private, refilled by the leg), not
        # resident blocks another request may be reading through their old pages. Without it, the boundary's last chunk.
        leg = chunk
        if self.swa is not None:
            leg = max(leg, -(-(self.swa.back_blocks * hbs) // chunk) * chunk)
        claim_tokens = min(claim_tokens, max(0, ((kv_tokens - leg) // chunk) * chunk))
        # `allocate` claims the boundary in whole hash blocks --
        # `claim_tokens // hbs` -- but the value above is floored to
        # the *chunk* grid, not the hash-block grid. When `hbs` does not divide
        # `chunk`, a chunk-aligned claim is not hash-block-aligned: the floor
        # drops the `[floor(claim_tokens/hbs)*hbs, claim_tokens)` tail into a
        # fresh, unfilled block that `num_cached_tokens` (raised to the boundary
        # once the KV leg lands) then counts as computed -- silent wrong output,
        # with no exception. It is invisible whenever `hbs | chunk`, which is the
        # shipping case (`block_size * dcp_world_size == LMCACHE_CHUNK_SIZE`), so
        # it only surfaces at DCP world sizes that take `hbs` off the chunk grid.
        # Refuse the joint and recompute the tail rather than resume over a gap.
        if claim_tokens % hbs != 0:
            return self._no_joint("claim_off_hash_grid")
        # Which tier the STATE leg came from. The KV leg's own tier is decided
        # separately by `_decide_load_after_alloc`, which is why this is not
        # named for the boundary as a whole. Read here, off the same cache the
        # boundary was computed against, and carried on the decision so the
        # commit does not have to look it up again.
        return JointBoundaryDecision(
            boundary_tokens=tokens,
            boundary_hash=h,
            kv_tokens=kv_tokens,
            claim_tokens=claim_tokens,
            state_from_hbm=(
                not state_rebuilt and self.paged_state_checkpoints.contains(h)
            ),
            state_floor=(
                tokens + self.state_rebuild.resume_read_tokens if state_rebuilt else 0
            ),
        )

    def _rebuild_boundary(self, seq: Sequence, cap: int, resident: int) -> int:
        """The furthest boundary, in hash blocks and at most `cap`, that a
        prefill can resume at on a fresh state slot, or 0 when there is none.

        On the joint chunk grid, `StateRebuild.tokens` or more before the
        sequence's end, so the forward writes every position the state holds;
        and past the `resident` blocks the HBM hit still holds, so every block
        that forward writes is this request's own rather than a shared one.
        """
        if self.state_rebuild is None:
            return 0
        hbs = self.hash_block_size
        tokens = rebuild_boundary(
            cap * hbs,
            len(seq),
            self.state_rebuild.tokens,
            self._joint_chunk_tokens,
            resident * hbs,
        )
        return 0 if tokens % hbs else tokens // hbs

    @staticmethod
    def _no_joint(reason: str) -> JointBoundaryDecision:
        """The empty decision, naming why no joint boundary was found.
        Every reason is counted at commit time, including "this build is not
        even trying", because a silent zero is indistinguishable from a feature
        that ran and found nothing.
        """
        return JointBoundaryDecision(skip_reason=reason)

    def _commit_joint_boundary(
        self, seq: Sequence, decision: JointBoundaryDecision
    ) -> None:
        """Apply a `JointBoundaryDecision` to the seq and the funnel counters.

        The recording half of what `_joint_kv_boundary` used to do inline under
        `record=True`: a real admission calls this, a fit probe does not, so the
        counters move once per admission and never for a seq that only probed.
        `reset_joint` first so a boundary that resolved to a skip this pass
        leaves no stale span from a prior one -- the same clean-slate the old
        code got from resetting at the top of every boundary walk.
        """
        seq.offload_joint.reset_joint()
        if decision.skip_reason is not None:
            self.joint_skips[decision.skip_reason] = (
                self.joint_skips.get(decision.skip_reason, 0) + 1
            )
            return
        seq.offload_joint.boundary_tokens = decision.boundary_tokens
        seq.offload_joint.boundary_hash = decision.boundary_hash
        seq.offload_joint.state_floor = decision.state_floor
        seq.offload_joint.kv_tokens = decision.kv_tokens
        seq.offload_joint.claim_tokens = decision.claim_tokens
        self.joint_boundaries += 1
        if decision.rebuilds_state:
            self.state_rebuilt_boundaries += 1
        elif decision.state_from_hbm:
            self.state_hbm_boundaries += 1
        else:
            self.state_tier_boundaries += 1

    def _chain_to(
        self, seq: Sequence, block_hashes: list[int], blocks: int
    ) -> list[int]:
        """`block_hashes` continued to `blocks` entries, hashes only.
        A chained hash is a function of the prompt alone, so it is computable
        past where the HBM cache stops -- which is what makes an LMCache-only
        boundary addressable. Resumes from the last APPENDED hash: on a miss the
        caller's loop variable holds a hash that is not in the chain.
        """
        prompt = self._prompt_hashes(seq)
        chain = list(block_hashes)
        k = min(len(chain), len(prompt))
        if k and (chain[0], chain[k - 1]) != (prompt[0], prompt[k - 1]):
            prompt = []  # Not a prefix of the prompt chain: hash past it.
        chain += prompt[len(chain) : blocks]
        h = chain[-1] if chain else seq.cache_seed
        for i in range(len(chain), blocks):
            h = self._block_hash(seq, prompt, i, h)
            chain.append(h)
        return chain

    def prefix_hash_chain(
        self, seq: Sequence, block_hashes: list[int], blocks: int
    ) -> list[int]:
        """`block_hashes` continued to `blocks` entries, for callers outside
        the manager. Seeded from `seq.cache_seed` like every chain it mints."""
        return self._chain_to(seq, block_hashes, blocks)

    def can_allocate(
        self,
        seq: Sequence,
        record: bool = True,
        *,
        block_hashes: list[int] | None = None,
        probe: AdmissionProbe | None = None,
    ) -> int:
        """Return number of cache-hit blocks (>=0) if seq fits, else -1.

        `record=False` returns the same fit and HBM hit without committing
        joint-load fields or joint-boundary counters. Checkpoint demand/end,
        hit instrumentation and `Sequence.replays_hit` (whether the hit it
        returns replays, which `replay_start` reads for it) still refresh;
        demand counters deduplicate per request. An optional `block_hashes`
        output receives the chain this probe walked. An optional `probe` output
        receives the hit, the chain and the fit's demand, so the scheduler can
        defer `record_allocation(seq, probe)` until after its wait and
        token-budget checks without another walk.
        `_admission_walk` then `_evaluate`; `can_allocate_memoized` evaluates a
        memoised walk the same way.

        The hit count is the contiguous run of cache hits starting at the
        prompt's first block. On the first miss we break: subsequent blocks
        cannot match either (hash is chained, so a divergent token breaks the
        chain for the rest of the prompt). The last block is never considered
        for reuse — prefill must forward at least one block to produce
        sampler logits, so it always comes from the free pool.

        Caller (scheduler) passes the returned hit count to `allocate()`,
        avoiding a second hash pass.
        """
        if probe is None:
            return self._evaluate(
                seq,
                self._admission_walk,
                record,
                block_hashes,
            )
        assert block_hashes is None, "the probe carries its own chain"
        probe.num_new_blocks = None
        probe.num_cached_blocks = self._evaluate(
            seq,
            self._admission_walk,
            record,
            probe.block_hashes,
            probe,
        )
        return probe.num_cached_blocks

    def _evaluate(
        self,
        seq: Sequence,
        walk_of: Callable[[Sequence], _PrefixWalk],
        record: bool,
        block_hashes: list[int] | None,
        probe: AdmissionProbe | None = None,
    ) -> int:
        """`can_allocate` over the walk `walk_of(seq)` returns; everything but
        the walk is asked afresh on every call. `probe.num_new_blocks` is set
        once the fit passes."""
        # Active Slots are preallocated; PAGE checkpoints share the KV pool.
        #
        # The full per-request width, because that is what `allocate` will take:
        # gating on one slot would admit a request the pool cannot give a
        # rollback set to.
        if block_hashes is not None:
            block_hashes.clear()
        if seq.has_per_req_cache and not self.state.has_free(
            self._num_walk_state_slots + self.state_slots_per_req
        ):
            return -1
        reserved = self.reserved_decode_blocks + self._num_walk_blocks
        if not self.enable_prefix_caching:
            num_new_blocks = self.num_pool_blocks(
                len(seq)
            ) + self.draft_lookahead_blocks(len(seq))
            if not self._has_page_units(num_new_blocks + reserved, None, seq):
                return -1
            if probe is not None:
                probe.num_new_blocks = num_new_blocks
            return 0
        # Step 1: compressed prefix (CSA/HCA/indexer share the block hash and
        # read the WHOLE history, so this stays a full front-to-back chained
        # match). Record each block's hash for the SWA scan below.
        walk = walk_of(seq)
        if block_hashes is None:
            block_hashes = walk.hashes  # read, never extended, below
        else:
            block_hashes += walk.hashes
        compressed_hit = len(walk.hashes)
        # Step 2: SWA only needs the trailing window before the boundary to be
        # present (SWA is local). Scan right-to-left within the compressed prefix
        # for the largest boundary whose window is SWA-cached (vLLM
        # SlidingWindowManager; simple-hybrid one pass). Reduces compressed_hit
        # → num_cached_blocks so we never reuse a block whose in-window SWA is
        # gone (#1417), while out-of-window front blocks (SWA-freed) don't block
        # the hit —
        # plus step 3, the per-request state: neither the SSM recurrent state nor
        # the V4 compressor ring can be rebuilt from cached blocks — the cache
        # holds the compressor's output, the state is its rolling input window —
        # so a boundary is only resumable where somebody checkpointed the state.
        # `_gated_hit` settles the two gates jointly; neither can be applied to
        # the other's answer.
        resumable = (
            compressed_hit
            if self.receives_state_whole(seq)
            else self._gated_hit(seq, compressed_hit, block_hashes)
        )
        if self.swa is not None:
            # A reusable full-attention prefix is only resumable where the trailing window of SWA pages is resident too.
            resumable = self._swa_gated_hit(
                seq,
                walk.ids,
                resumable,
                block_hashes,
                state_gated=not self.receives_state_whole(seq),
            )
        # A checkpoint far below the compressed hit loses to a bounded replay,
        # which keeps the whole hit and rebuilds the state at its end.
        num_cached_blocks = self._replay_hit(seq, compressed_hit, resumable)
        # Instrumentation: the pre-gate hit, so EngineStats can separate reuse
        # the gates declined (compressed_hit - num_cached_blocks) from reuse
        # lost to compressed eviction (everything above compressed_hit).
        seq.num_compressed_hit_blocks = compressed_hit
        # Free-pool demand: blocks we actually reuse minus those already used
        # (shared ref); blocks we drop from the hit become fresh → counted.
        # Plus the draft round's lookahead past the prompt, which the scheduler
        # allocates right after `allocate` (`may_append(..., lookahead=)`).
        num_new_blocks = (
            self._n_hash_blocks(seq)
            - self.kv.count_used(walk.ids, num_cached_blocks)
            + self.draft_lookahead_blocks(len(seq))
        )
        if self._walk_claimed_block_ids:
            num_new_blocks -= len(
                self._walk_claimed_block_ids.intersection(walk.ids[:num_cached_blocks])
            )
        protected_hash = (
            block_hashes[num_cached_blocks - 1] if num_cached_blocks else None
        )
        # After `num_new_blocks`, not before: the demand's room check has to
        # account for what this very admission is about to take, or it reads a
        # pool it then drains itself.
        #
        # `resumable`, not the replayed hit: the counterfactual is asked of the
        # gates, whose answer a replay does not change.
        self._record_checkpoint_demand(
            seq,
            hit=resumable,
            compressed_hit=compressed_hit,
            block_hashes=block_hashes,
            live_blocks=num_new_blocks,
            protected_hash=protected_hash,
        )
        self._record_checkpoint_end(seq)
        if not self._has_page_units(num_new_blocks + reserved, protected_hash, seq):
            return -1
        # `record_allocation` re-checks a joint against this demand instead of
        # walking the hit again.
        if probe is not None:
            probe.num_new_blocks = num_new_blocks
        # A direct admission commits its joint boundary here. The scheduler
        # probes first and calls record_allocation only after dependency and
        # budget checks; refused probes avoid the extra LMCache hash walk.
        if record:
            self.record_allocation(
                seq,
                AdmissionProbe(num_cached_blocks, block_hashes, num_new_blocks),
            )
        # After the refusal, not before it. The chain is O(prompt) xxhash plus
        # two temporaries per block, and a refused admission discards it — a
        # 128k prompt queued behind a full pool paid ~2000 rounds per waiting
        # request per scheduling pass for a list nobody read. Nothing above
        # consumes it: `_record_checkpoint_demand` takes `block_hashes` as an
        # argument, and `_record_checkpoint_end` derives its position from
        # `num_prompt_tokens` alone. Its one reader is `midstep_positions`.
        #
        # Free unless a backend declares `readable_midstep`: the call returns
        # at its first line otherwise. Enabled Kimi PAGE checkpoints pay it
        # by default; Qwen GDN opts in with `ATOM_GDN_STATE_MIDSTEP=1`.
        self._extend_hash_chain(seq, block_hashes)
        return num_cached_blocks

    def _fit_joint(
        self,
        decision: JointBoundaryDecision,
        probe: AdmissionProbe,
        seq: Sequence | None = None,
    ) -> JointBoundaryDecision:
        """Drop a joint `allocate` cannot back without spending the state it pins.

        `can_allocate` protected the HBM-hit checkpoint and subtracted every
        in-use block in `[0, hbm)`. Two ways that under-counts what `allocate`
        then does:

        * A partial chunk `[claim, hbm)` is refilled privately, so each in-use
          block there is one more unit. A cached-free tail block is not:
          claiming it and allocating a fresh one cost the same unit.
        * When the boundary image is in HBM, `allocate` pins that image
          (`begin_restore`) before `_fresh_block`. The hit checkpoint is not
          the one pinned, and a tier load pins nothing in HBM at all.

        Demand is the probe's `num_new_blocks` plus the in-use tail, which is
        `n - used[0, min(claim, hbm))`. The protected hash is the boundary
        when `state_from_hbm`, and none otherwise: the hit image can be spent
        to fund a tier joint. A miss skips the joint before it is counted, so
        the request keeps the HBM hit. The check does not evict.

        A probe without demand never passed that fit, so its joint is skipped
        too (`no_probe_demand`).
        """
        if decision.skip_reason is not None:
            return decision
        num_new_blocks = probe.num_new_blocks
        if num_new_blocks is None:
            return self._no_joint("no_probe_demand")
        num_cached_blocks = probe.num_cached_blocks
        block_hashes = probe.block_hashes
        hbs = self._hash_block_size()
        hbm_tokens = num_cached_blocks * hbs
        claim_tokens = decision.claim_tokens
        extra = 0
        if claim_tokens < hbm_tokens:
            claim_blocks = claim_tokens // hbs
            for i in range(claim_blocks, num_cached_blocks):
                block_id = self.kv.lookup(block_hashes[i])
                if block_id != -1 and self.kv.is_used(block_id):
                    extra += 1
        # Same demand as `can_allocate`, and that check already passed with a
        # protected hit image. A tier joint that does not add a private tail
        # has nothing new to reject.
        if not decision.state_from_hbm and extra == 0:
            return decision
        protected = decision.boundary_hash if decision.state_from_hbm else None
        if self._has_page_units(
            num_new_blocks
            + extra
            + self.reserved_decode_blocks
            + self._num_walk_blocks,
            protected,
            seq,
        ):
            return decision
        reason = (
            "partial_chunk_no_room"
            if claim_tokens < hbm_tokens
            else "state_hbm_no_room"
        )
        return self._no_joint(reason)

    def _walk_prefix(self, seq: Sequence) -> _PrefixWalk:
        """`seq`'s contiguous HBM prefix hit, the costly half of `can_allocate`."""
        if self.kv.shares_content and self.enable_prefix_caching:
            self._fetch_shared_prefix(seq)
        prompt = self._prompt_hashes(seq)
        if self.fast_prefix_walk:
            hashes, ids = self._hit_walk(seq, prompt)
        else:
            hashes, ids, h = [], [], seq.cache_seed
            for i in range(self._n_hash_blocks(seq) - 1):
                h = self._block_hash(seq, prompt, i, h)
                block_id = self.kv.lookup(h)
                if block_id == -1 or self.kv.block(block_id).token_bytes != (
                    self._hash_block_tokens(seq, i).tobytes()
                ):
                    break
                hashes.append(h)
                ids.append(block_id)
        return _PrefixWalk(
            seq.num_tokens, seq.cache_seed, self.kv.index_version, hashes, ids
        )

    def _fetch_shared_prefix(self, seq: Sequence) -> None:
        """Have the pool bring in `seq`'s prompt from the group's pools or the
        store under them.

        Once per sequence and cache seed, before its first walk: the blocks
        arrive free and indexed, so the walk that follows hits them like any
        local prefix and `allocate` claims them. Only the part of the chain
        past the local hit is asked for, and never the last hash block, which
        the walk does not match either.
        """
        if self._shared_prefix_asked.get(seq) == seq.cache_seed:
            return
        self._shared_prefix_asked[seq] = seq.cache_seed
        n = self._n_hash_blocks(seq) - 1
        if n <= 0:
            return
        chain = chained_block_hashes(
            seq.token_ids, self.hash_block_size, 0, n, seq.cache_seed
        )
        get = self.kv.index_get
        local = 0
        while local < n and get(chain[local]) is not None:
            local += 1
        if local == n:
            return
        tokens_of = lambda i: self._hash_block_tokens(seq, local + i)
        if self.kv.async_fetch:
            # Copied in the background; the scheduler holds the sequence back
            # while it is in flight (`shared_prefix_pending`).
            started = self.kv.fetch_async(seq.id, chain[local:], tokens_of)
            if started and self._events_enabled:
                self._shared_fetches[seq.id] = (seq, local, chain)
            self._record_pool_removals(seq.cache_seed)
            return
        self.kv.fetch(chain[local:], tokens_of)

    def _record_pool_removals(self, cache_seed: int) -> None:
        """Publish what the pool found gone from a tier it does not evict
        itself (`KVBlockPool.take_removals`): one BlockRemoved for each, on
        the medium the pool names. Such a tier tells nobody what it drops, so
        a consumer that counted a block there learns here that it is gone.
        The pool's record is taken either way; nothing is published with
        events off, or for a media-seeded chain: no consumer can name its
        blocks from tokens."""
        removals = self.kv.take_removals()
        if self._event_log is None or cache_seed != -1:
            return
        for medium, hashes in removals:
            self._event_log.append(_make_block_removed(hashes, medium))

    def poll_shared_fetches(self) -> None:
        """Index what finished background copies brought in, and report those
        blocks to the event stream. A consumer of the events otherwise never
        learns that this rank holds them, and cannot place the blocks the rank
        then computes after them, whose parent it has not seen stored here."""
        for owner, indexed in self.kv.poll_fetches():
            entry = self._shared_fetches.pop(owner, None)
            if entry is not None and indexed:
                self._record_fetched(*entry, indexed)

    def _record_fetched(
        self, seq: Sequence, first: int, chain: list[int], indexed
    ) -> None:
        """One BlockStored for each run of blocks a copy from the group's
        pools or the store under them indexed in a row, as `hash_blocks`
        reports a forward's: `indexed` are their positions past block `first`
        of `seq`'s `chain`, in order."""
        hbs = self.hash_block_size
        run: list[int] = []
        for i in (*indexed, None):
            if run and (i is None or i != run[-1] + 1):
                start = first + run[0]
                self.record_remote_store(
                    block_hashes=[chain[first + j] for j in run],
                    token_ids=list(
                        seq.token_ids[start * hbs : (start + len(run)) * hbs]
                    ),
                    parent_block_hash=chain[start - 1] if start else None,
                    token_offset=start * hbs,
                    cache_seed=seq.cache_seed,
                )
                run = []
            if i is not None:
                run.append(i)

    def shared_prefix_pending(self, seq: Sequence) -> bool:
        """Whether `seq` should wait for its prefix to arrive from the group's
        pools or the store under them.

        Starts the copy on the first ask (`_fetch_shared_prefix`, which a
        walk would otherwise start), so the scheduler can ask before probing.
        """
        if not self.fetches_shared_prefix:
            return False
        self._fetch_shared_prefix(seq)
        return self.kv.fetch_pending(seq.id)

    def _admission_walk(self, seq: Sequence) -> _PrefixWalk:
        """The exact probe's walk, kept on the fast walk for `seq`'s `allocate`
        (`_take_admission_walk`)."""
        walk = self._walk_prefix(seq)
        if self.fast_prefix_walk:
            self._admission_walks[seq] = walk
        return walk

    def _hit_walk(self, seq: Sequence, prompt: list[int]) -> tuple[list, list]:
        """`(hashes, block ids)` of `seq`'s contiguous HBM prefix hit.

        Looks the cached prompt chain up with `map` in rounds growing from the
        first block alone (`_WALK_LOOKUP_ROUND_MIN`), so a cold prompt costs
        one lookup, and hashes ahead in rounds past it. Tokens are compared on
        the last hit block only: indexed contents cannot change (`publish`
        revokes a block's old hash, `allocate` unindexes first), so a mismatch
        is a 64-bit hash collision,
        and then every block is compared as the per-block walk did. A collision
        on an interior block alone goes undetected (vLLM compares none).
        """
        n = self._n_hash_blocks(seq) - 1
        get = self.kv.index_get
        hashes: list[int] = []
        ids: list = []
        hash_round = _WALK_HASH_ROUND_MIN
        look = 1
        while len(hashes) < n:
            k = len(hashes)
            if k < len(prompt):
                new = prompt[k : min(n, k + look)]
                look = max(4 * look, _WALK_LOOKUP_ROUND_MIN)
            else:
                end = min(n, k + hash_round)
                new = chained_block_hashes(
                    seq.token_ids,
                    self.hash_block_size,
                    k,
                    end,
                    hashes[-1] if k else seq.cache_seed,
                )
                if k == len(prompt):
                    # Prompt blocks only: those past it can still change.
                    full = full_prompt_blocks(seq, self.hash_block_size)
                    prompt += new[: max(0, full - k)]
                hash_round = min(2 * hash_round, _WALK_HASH_ROUND_MAX)
            new_ids = list(map(get, new))
            try:
                miss = new_ids.index(None)
            except ValueError:
                hashes += new
                ids += new_ids
                continue
            hashes += new[:miss]
            ids += new_ids[:miss]
            break
        last = len(ids) - 1
        if last >= 0 and self.kv.block(ids[last]).token_bytes != (
            self._hash_block_tokens(seq, last).tobytes()
        ):
            for i, block_id in enumerate(ids):
                if (
                    self.kv.block(block_id).token_bytes
                    != self._hash_block_tokens(seq, i).tobytes()
                ):
                    del hashes[i:], ids[i:]
                    break
        return hashes, ids

    def _take_admission_walk(self, seq: Sequence, blocks: int) -> _PrefixWalk | None:
        """`seq`'s last fast walk if its first `blocks` ids, all `allocate`
        claims, still hold (consumed either way). Past its `index_version` they
        hold while their hashes still resolve to the same ids."""
        walk = self._admission_walks.pop(seq, None)
        if (
            walk is None
            or walk.num_tokens != seq.num_tokens
            or walk.cache_seed != seq.cache_seed
        ):
            return None
        k = min(blocks, len(walk.ids))
        if walk.index_version != self.kv.index_version and (
            list(map(self.kv.index_get, walk.hashes[:k])) != walk.ids[:k]
        ):
            return None
        return walk

    def can_allocate_memoized(
        self, seq: Sequence, probe: AdmissionProbe | None = None
    ) -> int:
        """`can_allocate(seq, record=False)` for the delayer and the DP chunk
        cost, with the walk memoised per seq. The same `_evaluate`, so state
        room, the gates, the replay, checkpoint demand/end, the used hit blocks
        and the fit are re-asked on every call, and the answer is the exact
        probe's.

        The walk is reused while nothing it read moved: no `watched` hash was
        evicted or remapped to another block (`_note_index_change`; more than
        `_RECENT_INDEX_CHANGES` since the last check re-walks), no
        `clear_cache`, the first miss still resolves the same (a hit only grows
        by a publish of that hash), and token count and seed are unchanged.
        `probe`: filled with the fit, as `can_allocate`'s.
        """
        return self._evaluate(seq, self._memoised_walk_of(), False, None, probe)

    @property
    def fetches_shared_prefix(self) -> bool:
        """Whether `shared_prefix_pending` can hold a request: a prefix copied
        in asynchronously from other pools."""
        return bool(
            self.kv.shares_content
            and self.enable_prefix_caching
            and self.kv.async_fetch
        )

    @contextmanager
    def admission_walk(self) -> Iterator[None]:
        """Within it, `can_allocate` and `can_allocate_memoized` answer as if
        the requests passed to `take_for_walk` were admitted."""
        try:
            yield
        finally:
            self._num_walk_blocks = 0
            self._walk_claimed_block_ids = set()
            self._num_walk_state_slots = 0

    def take_for_walk(
        self,
        seq: Sequence,
        probe: AdmissionProbe | None = None,
        *,
        is_lookahead_now: bool = True,
    ) -> None:
        """Take what `allocate` would for `seq`: its new blocks, the
        cached-free blocks of its hit (once, whoever shares them) and its state
        slots. `probe`: its fit where the caller lowered its hit. `is_lookahead_now`
        False: the draft lookahead `can_allocate` charged waits for a later
        allocation (a receive's first decode), so this pass leaves it free."""
        if probe is None:
            probe = AdmissionProbe()
            probe.num_cached_blocks = self._evaluate(
                seq, self._memoised_walk_of(), False, None, probe
            )
        if probe.num_new_blocks is None:
            return
        num_new_blocks = probe.num_new_blocks
        if not is_lookahead_now:
            num_new_blocks -= self.draft_lookahead_blocks(len(seq))
        self._num_walk_blocks += num_new_blocks
        if seq.has_per_req_cache:
            self._num_walk_state_slots += self.state_slots_per_req
        if probe.num_cached_blocks > 0:
            ids = self._memoised_walk_of()(seq).ids[: probe.num_cached_blocks]
            self._walk_claimed_block_ids.update(
                block_id for block_id in ids if not self.kv.is_used(block_id)
            )

    def _memoised_walk_of(self) -> Callable[[Sequence], _PrefixWalk]:
        return self._memoised_walk if self.walk_memo else self._walk_prefix

    def _memoised_walk(self, seq: Sequence) -> _PrefixWalk:
        memo = self._cached_walks.get(seq)
        if memo is not None and self._walk_still_valid(seq, memo):
            return memo.walk
        walk = self._walk_prefix(seq)
        hit = len(walk.hashes)
        boundary_hash = None
        boundary_id = -1
        if hit < self._n_hash_blocks(seq) - 1:
            # Read back from the prompt chain, where the walk left it.
            prev = walk.hashes[-1] if hit else seq.cache_seed
            boundary_hash = self._block_hash(seq, self._prompt_hashes(seq), hit, prev)
            boundary_id = self.kv.lookup(boundary_hash)
        watched = set(walk.hashes)
        if boundary_hash is not None:
            watched.add(boundary_hash)
        self._cached_walks[seq] = _CachedWalk(
            walk=walk,
            index_clears=self._index_clears,
            index_changes_seen=self._index_changes,
            watched=watched,
            boundary_hash=boundary_hash,
            boundary_id=boundary_id,
        )
        return walk

    def _walk_still_valid(self, seq: Sequence, memo: _CachedWalk) -> bool:
        """Whether the KV index still answers `memo`'s walk the same way. Costs
        the index changes since the last check, not the prompt length."""
        if (
            memo.walk.num_tokens != seq.num_tokens
            or memo.walk.cache_seed != seq.cache_seed
            or memo.index_clears != self._index_clears
        ):
            return False
        new = self._index_changes - memo.index_changes_seen
        if new:
            if new > len(self._recent_index_changes):
                return False
            watched = memo.watched
            for h in islice(reversed(self._recent_index_changes), new):
                if h in watched:
                    return False
            memo.index_changes_seen = self._index_changes
        return (
            memo.boundary_hash is None
            or self.kv.lookup(memo.boundary_hash) == memo.boundary_id
        )

    def record_allocation(
        self,
        seq: Sequence,
        probe: AdmissionProbe,
        *,
        defer_unverified: bool = False,
    ) -> bool:
        """Commit the fit probe before any allocation changes the pool.

        With `defer_unverified`, returns False and commits nothing when the
        state offload asks to hold the admission over the state it would
        restore from outside HBM (`StateOffloadIndex.hold_admission`). The
        caller retries the request a pass later.
        """
        if self.enable_prefix_caching:
            decision = self._joint_kv_boundary(
                seq, probe.num_cached_blocks, probe.block_hashes
            )
            decision = self._fit_joint(decision, probe, seq)
            if (
                defer_unverified
                and self.state_offload is not None
                and self.state_offload.hold_admission(
                    self._resume_hash_off_hbm(
                        seq, probe.num_cached_blocks, probe.block_hashes, decision
                    )
                )
            ):
                return False
            self._commit_joint_boundary(seq, decision)
        return True

    def _resume_hash_off_hbm(
        self,
        seq: Sequence,
        num_cached_blocks: int,
        block_hashes: list[int],
        decision: JointBoundaryDecision,
    ) -> int:
        """The `_state_resume_hash` `allocate` would restore from, when HBM
        does not hold it; -1 for no state, an HBM-held one, a rebuilt one, or a
        replay. Asked before `decision` is committed, so its own
        `rebuilds_state` is the one that counts, not the seq's."""
        if not seq.has_per_req_cache:
            return -1
        joint = decision.skip_reason is None
        if joint and (decision.state_from_hbm or decision.rebuilds_state):
            return -1
        hit_hash = (
            block_hashes[num_cached_blocks - 1]
            if 0 < num_cached_blocks <= len(block_hashes)
            else -1
        )
        h = self._state_resume_hash(
            seq, decision.boundary_hash if joint else -1, hit_hash
        )
        if h != -1 and not joint:
            in_hbm = (
                self.paged_state_checkpoints.contains(h)
                if self.paged_state_checkpoints is not None
                else self.state.lookup(h) >= 0
            )
            if in_hbm:
                return -1
        return h

    def receives_state_whole(self, seq: Sequence) -> bool:
        """A connector writes `seq`'s per-request state whole (a P/D receive),
        so the hit here is KV-only and no state of this node's is resumed."""
        conn = self._kv_connector
        return conn is not None and conn.supplies_state(seq)

    def _state_resume_hash(self, seq: Sequence, joint_hash: int, hit_hash: int) -> int:
        """The hash whose state `seq` resumes from, or -1 for none.

        The joint boundary when there is one (above the HBM hit by
        construction), else the HBM hit's last block. A replay rebuilds the
        state instead of restoring it, so it resumes from none, as does a
        boundary whose forward writes the whole state; and a P/D receive takes
        it from its producer.
        """
        if self.receives_state_whole(seq):
            return -1
        if joint_hash != -1:
            return -1 if seq.offload_joint.rebuilds_state else joint_hash
        return -1 if self.tier_resume_replays(seq) else hit_hash

    def lower_hit_to_chunk(
        self,
        seq: Sequence,
        probe: AdmissionProbe,
        chunk: int,
        tier_hit: int,
    ) -> bool:
        """Lower an unaligned HBM hit to the tier's chunk floor, so a load can
        start there.

        A tier moves whole `chunk`-token chunks, so a load starts only on a
        chunk boundary. Without lowering, an HBM hit that ends inside a chunk
        needs a hand-off prefill up to the next boundary, then the load, then
        the rest: two prefill releases. Lowering treats the part of the hit
        past the floor as a miss. `allocate` then claims only the blocks below the floor
        and fills the rest with fresh ones, which the load writes whole; the
        shared blocks past the floor are left alone. The tier re-supplies at
        most `chunk - hash_block` tokens that HBM already held.

        Lowers `probe` in place and returns True when:
          - the hit is a chunk multiple off, and the tier's hit reaches past
            the HBM hit and, from the floor, clears `min_load`;
          - the hit can be lowered at all: no joint boundary, and a request
            state that is rebuilt by replay (or none);
          - every cache class still accepts the lowered boundary -- the same
            SWA-window and state gates `can_allocate` applied to the original,
            so a lowered hit never claims a block whose window is gone;
          - the pool can give the extra fresh blocks.
        Otherwise leaves `probe` untouched and returns False.
        """
        hbs = self.hash_block_size
        hit_blocks = probe.num_cached_blocks
        if hit_blocks <= 0 or probe.num_new_blocks is None:
            return False
        if chunk <= 0 or chunk % hbs:
            return False
        hit = hit_blocks * hbs
        floor = chunk_floor(hit, chunk)
        if (
            floor == hit
            or tier_hit <= hit
            or not tier_load_tokens(floor, tier_hit, chunk, self._min_load_tokens)
        ):
            return False
        if seq.offload_joint.boundary_tokens:
            return False
        if seq.has_per_req_cache and not self.state.transfer.replays:
            # A checkpointed state cannot be rebuilt below the hit it was
            # taken at.
            return False
        lowered = floor // hbs
        chain = probe.block_hashes
        if lowered > len(chain):
            return False
        if lowered and self._gated_hit(seq, lowered, chain) != lowered:
            return False
        return self._lower_probe_hit(probe, lowered, seq)

    def lower_hit_to_receive(
        self, probe: AdmissionProbe, keep_blocks: int, seq: Sequence | None = None
    ) -> bool:
        """Lower `probe`'s hit to the `keep_blocks` a P/D receive keeps.

        The receive writes every block past them, so `allocate` must give it
        private ones there, not claim the hit's. Lowers `probe` in place and
        returns True, or returns False, leaving it alone, when the lowered
        demand does not fit beside the decode reserve (`_lower_probe_hit`).
        True with nothing to lower otherwise. `seq`: the request, for a pool
        placing blocks by position (`_has_page_units`).
        """
        if keep_blocks >= probe.num_cached_blocks or probe.num_new_blocks is None:
            return True
        return self._lower_probe_hit(probe, keep_blocks, seq)

    def _lower_probe_hit(
        self, probe: AdmissionProbe, lowered: int, seq: Sequence | None = None
    ) -> bool:
        """Lower `probe`'s hit to its first `lowered` blocks if the pool can
        back the blocks past them beside the decode reserve.

        `probe.num_new_blocks` already counts a cached-free block of the hit
        as one to allocate: claiming it or taking a fresh one costs the same
        unit. Only a dropped block some request still holds is a new unit.
        Lowers `probe` in place and returns True, or returns False, leaving it
        alone.
        """
        chain = probe.block_hashes
        if lowered and self.swa is not None:
            # hybrid KV: the lowered boundary must still have its whole trailing window of SWA pages (the gate answered for the unlowered hit)
            ids = [-1] * lowered
            for i in range(max(0, lowered - self.swa.back_blocks), lowered):
                ids[i] = self.kv.lookup(chain[i])
            if not self.swa.window_complete(ids, lowered, chain):
                return False
        in_use = 0
        for i in range(lowered, probe.num_cached_blocks):
            block_id = self.kv.lookup(chain[i])
            if block_id != -1 and (
                self.kv.is_used(block_id) or block_id in self._walk_claimed_block_ids
            ):
                in_use += 1
        demand = probe.num_new_blocks + in_use
        protected = chain[lowered - 1] if lowered else None
        reserved = self.reserved_decode_blocks + self._num_walk_blocks
        if not self._has_page_units(demand + reserved, protected, seq):
            return False
        probe.num_cached_blocks = lowered
        probe.num_new_blocks = demand
        return True

    def retreat_joint_to_hbm(self, seq: Sequence) -> bool:
        """Drop a failed unaligned joint and resume at the HBM hit it lowered.

        `allocate` refilled `[floor, hbm)` with private blocks so the KV leg
        could write them. A failure of either leg used to disown the whole
        prefix. The blocks and the state of the gated hit are usually still
        there: put those shared blocks back, bind that hit's state into the
        slot this admission already holds, and clear the joint.

        ``False`` when there was no lowered hit, or a shared block or the
        hit's state can no longer be recovered. The caller then disowns to
        token 0.
        """
        hbm_tokens = int(seq.offload_joint.hbm_hit_tokens or 0)
        hbs = self._hash_block_size()
        if hbm_tokens <= 0 or hbm_tokens % hbs != 0:
            return False
        hbm_blocks = hbm_tokens // hbs
        if seq.state_slot < 0 and seq.has_per_req_cache:
            return False
        # The chain `can_allocate` walked, which may be the frontend's
        # (`_adopt_shipped_chain`). Tokens are compared as the collision check.
        prompt = self._prompt_hashes(seq)
        wanted: list[int] = []
        h = seq.cache_seed
        for i in range(hbm_blocks):
            h = self._block_hash(seq, prompt, i, h)
            block_id = self.kv.lookup(h)
            if block_id < 0 or self.kv.block(block_id).token_bytes != (
                self._hash_block_tokens(seq, i).tobytes()
            ):
                logger.debug(
                    "[JOINT-RETREAT] seq %s: HBM hit block %d of %d is gone",
                    seq.id,
                    i,
                    hbm_blocks,
                )
                return False
            wanted.append(block_id)
        hit_hash = h
        # Bind before swapping blocks. A miss leaves the table alone; the
        # caller disowns. The boundary restore has to be dropped first or a
        # second `begin_restore` would queue two writers into one slot.
        self._drop_boundary_state(seq)
        if seq.has_per_req_cache and not self._bind_existing_slot(seq, hit_hash):
            return False
        table = seq.block_table
        for i, block_id in enumerate(wanted):
            if i < len(table) and table[i] == block_id:
                continue
            if i < len(table):
                self.kv.free(table[i])
                self.kv.claim(block_id)
                table[i] = block_id
            else:
                self.kv.claim(block_id)
                table.append(block_id)
        seq.num_cached_tokens = hbm_tokens
        seq.offload_joint.reset_joint()
        return True

    def _drop_boundary_state(self, seq: Sequence) -> None:
        """Release a joint's state restore or load without touching KV."""
        if seq.offload_joint.load_hash != -1:
            self._state_loads = [e for e in self._state_loads if e[0] != seq.id]
            if self.state_offload is not None:
                self.state_offload.abandon_load(seq.id)
            seq.offload_joint.load_hash = -1
        if (
            self.paged_state_checkpoints is not None
            and getattr(seq, "state_slot", -1) >= 0
        ):
            self.paged_state_checkpoints.store.cancel_queued_restore(seq.state_slot)

    def _bind_existing_slot(self, seq: Sequence, hit_hash: int) -> bool:
        """Point the slot `allocate` already took at `hit_hash`'s state."""
        if hit_hash == -1:
            return True
        if self.paged_state_checkpoints is not None:
            if self.paged_state_checkpoints.begin_restore(hit_hash, seq):
                self._note_hbm_restore(hit_hash)
                return True
            return self._request_state_load(seq, hit_hash)
        return self._request_state_load(seq, hit_hash)

    def _note_hbm_restore(self, h: int) -> None:
        """Tell the state tier index a request resumed from HBM image `h`."""
        if self.state_offload is not None:
            self.state_offload.on_restore(h)

    def allocate(self, seq: Sequence, num_cached_blocks: int = 0) -> bool:
        """Allocate blocks for `seq`. `num_cached_blocks` is the hit count
        returned by `can_allocate` (0 if caller didn't call it).

        Hash registration is deferred to hash_blocks(), called from
        scheduler.postprocess() once the forward has computed each block's
        KV. This keeps the manager correct under future chunked-prefill
        scheduling: a block spanning multiple steps must not be published as
        a hash until fully filled.

        Returns ``True`` on success. Returns ``False`` only when a state-less
        joint boundary had to be disowned (finding #2) and the pool could not
        back the private prefix copies; the caller must then deallocate and
        requeue the seq rather than run a forward over shared blocks.
        """
        assert not seq.block_table
        # Admitted: the delayer no longer probes this seq.
        self._cached_walks.pop(seq, None)
        # Two extents, and they are not the same number. `num_cached_blocks` is
        # what the request may call cached -- it needs a resumable state behind
        # it. `claim_blocks` is what it may point its block table at: every
        # block the prefix walk matched, whether or not a checkpoint sits there.
        # The gap between them is real reuse that the state gate declined, and
        # taking it costs nothing: those blocks are below the joint boundary the
        # forward will start from, so nobody writes them.
        #
        # Only a joint boundary widens it -- without one there is nothing above
        # `num_cached_blocks` this request will ever treat as computed, and
        # claiming further would pin blocks the forward is about to overwrite.
        hbs = self._hash_block_size()
        hbm_tokens = num_cached_blocks * hbs
        claim_tokens = int(seq.offload_joint.claim_tokens or 0)
        # Unaligned HBM hit whose private tail already cleared `_fit_joint`.
        # Stop the shared claim at the chunk floor. The tail is filled with
        # fresh blocks only after the restore is pinned. `hbm_hit_tokens`
        # is where a failed leg resumes. `claim_tokens % hbs == 0` holds
        # because `_joint_kv_boundary` returns `claim_off_hash_grid`
        # otherwise; the assert states that precondition.
        if (
            int(seq.offload_joint.boundary_tokens or 0) > hbm_tokens
            and claim_tokens < hbm_tokens
        ):
            assert (
                claim_tokens % hbs == 0
            ), "a joint claim below the HBM hit is hash-block aligned"
            seq.offload_joint.hbm_hit_tokens = hbm_tokens
            num_cached_blocks = claim_tokens // hbs
        # After the partial-chunk reload above, which lowers the hit on
        # purpose: what follows compares against this to catch only the claim
        # loop's own eviction clamp.
        requested_blocks = num_cached_blocks
        claim_blocks = max(
            num_cached_blocks,
            claim_tokens // hbs,
        )
        h = seq.cache_seed
        hit_hash = -1
        # Claim the probe's ids as one run; the loop walks only the rest (a
        # joint tail past the HBM hit, or everything if the walk is stale).
        claimed = 0
        walk = self._take_admission_walk(seq, claim_blocks)
        if walk is not None and (claimed := min(claim_blocks, len(walk.ids))):
            ids = walk.ids[:claimed]
            self.kv.claim_many(ids)
            seq.block_table.extend(ids)
            h = walk.hashes[claimed - 1]
            if cached := min(claimed, num_cached_blocks):
                hit_hash = walk.hashes[cached - 1]
        prompt = self._prompt_hashes(seq)
        for i in range(claimed, claim_blocks):
            h = self._block_hash(seq, prompt, i, h)
            block_id = self.kv.lookup(h)
            if block_id == -1:
                # Evicted between `can_allocate` and here. For the widened joint
                # tail this is expected -- LMCache or the state tier still holds
                # it and the forward refetches. For the cached range it should be
                # unreachable (nothing evicts inside one admission), but an
                # `assert i >= num_cached_blocks` vanishes under `python -O`, and
                # the old fall-through then recorded `num_cached_blocks * hbs` as
                # cached over a prefix it could not claim, left `hit_hash`
                # unassigned (cold-start state exit), and clamped only
                # `claim_tokens` while `boundary`/`kv` stayed above
                # the claimed region -- silent wrong output on both counts. Use
                # real control flow instead: never treat more than the `i` blocks
                # actually claimed as cached, and drop any joint boundary that
                # sits above them so the KV leg cannot resume over a gap.
                claimed_tokens = i * hbs
                num_cached_blocks = min(num_cached_blocks, i)
                # Partial reset by design: the claim is clamped, not zeroed,
                # so this cannot go through `reset_joint`.
                if int(seq.offload_joint.boundary_tokens or 0) > claimed_tokens:
                    seq.offload_joint.drop_boundary()
                    seq.offload_joint.kv_tokens = 0
                seq.offload_joint.claim_tokens = min(
                    int(seq.offload_joint.claim_tokens or 0),
                    claimed_tokens,
                )
                break
            self.kv.claim(block_id)
            seq.block_table.append(block_id)
            # Track the hash of the last claimed *cached* block as we go, not
            # only when the loop reaches num_cached_blocks-1. If the block_id==-1
            # branch above clamps num_cached_blocks to an earlier `i` (an
            # eviction inside the cached range), the `i + 1 == num_cached_blocks`
            # test never fired, leaving hit_hash == -1 while num_cached_tokens
            # stayed > 0 -- a cold-start state restore over a prefix that is in
            # fact cached. Assigning on every cached block leaves hit_hash on the
            # last one actually claimed, whichever way the loop exits.
            if i < num_cached_blocks:
                hit_hash = h
        if (
            self.swa is not None
            and num_cached_blocks
            and not self.swa.attach_hit(
                seq.id, seq.block_table, num_cached_blocks, hit_hash
            )
        ):
            # The window pages were reclaimed between the probe and here (nothing in one scheduling pass should do that):
            # give the claim back and prefill from scratch rather than read a window that is gone.
            logger.warning(
                "[SWA-HYBRID] window pages of a claimed %d-block hit vanished; recomputing request %s",
                num_cached_blocks,
                seq.id,
            )
            for block_id in reversed(seq.block_table):
                self.kv.free(block_id)
            del seq.block_table[:]
            num_cached_blocks = 0
            hit_hash = -1
        # A replay starts from a fresh state slot, never a checkpoint: it
        # rebuilds the state below whatever the claim above reached
        # (`_state_resume_hash` gives it none). A KV-only load past the hit
        # would start above a gap.
        if (
            self.state_replay_tokens
            and seq.replays_hit
            and num_cached_blocks < requested_blocks
        ):
            seq.replay_kv_load = False
        # Pin the restore before fresh blocks can evict its checkpoint.
        state_holds = True
        if seq.has_per_req_cache and self.paged_state_checkpoints is not None:
            # The joint boundary, when there is one -- the same rule the fork
            # branch below already used, and the PAGE branch did not.
            #
            # `hit_hash` is the hash at the HBM hit, and a joint boundary sits
            # strictly above it by construction. Two ways that went wrong here:
            # with `num_cached_blocks == 0` the loop never assigned `hit_hash`
            # at all, so this took the `-1` cold-start exit and requested no
            # state whatsoever; with a non-zero hit it restored the checkpoint
            # covering `[0, hbm)`. Either way the KV leg then loaded to the
            # joint boundary and `_claim_after_load` raised `num_cached_tokens`
            # to it, so the forward resumed over a prefix the state does not
            # cover. Silent wrong output, no exception.
            state_holds = self._attach_state_slots(
                seq,
                self._state_resume_hash(seq, seq.offload_joint.boundary_hash, hit_hash),
            )
        self.kv.prepare(self.num_pool_blocks(len(seq)) - len(seq.block_table))
        self._extend_table(seq.block_table, self.num_pool_blocks(len(seq)))
        seq.num_cached_tokens = num_cached_blocks * hbs

        # Per-request cache: claim this seq's slot indices from the
        # pre-allocated state tensor (e.g. GDN mamba_k_cache, the V4 compressor
        # ring). The state class took its bytes before the paged class was sized
        # in ModelRunner.get_num_blocks(), so admitting a seq adds no further
        # paged-block cost. The state pool's free list is the sole admission
        # bound for state cache.
        if seq.has_per_req_cache and self.paged_state_checkpoints is None:
            # A joint load aims the state leg at its own boundary, which is
            # above the HBM hit by construction. `num_cached_tokens` stays at
            # the HBM prefix until the KV leg lands, so the forward covers
            # `[hbm, num_prompt)` if anything goes wrong from here.
            state_holds = self._attach_state_slots(
                seq,
                self._state_resume_hash(seq, seq.offload_joint.boundary_hash, hit_hash),
            )
        if seq.has_per_req_cache:
            seq._state_initialized_after_alloc = False
        # A claimed joint boundary must have a state leg behind it. The two
        # decisions are made in different places -- `can_allocate` picks the
        # boundary, `_attach_state_slots` secures the state -- and every way
        # they have disagreed so far ends the same way: the KV leg loads to the
        # boundary, `_claim_after_load` claims it, and the forward runs over a
        # prefix no state covers. This is the backstop that turns any such
        # disagreement into a recompute instead, and it is deliberately a
        # separate check from `state_holds` rather than folded into it: it
        # holds even if the code above stops asking the right question.
        if (
            state_holds
            and seq.has_per_req_cache
            and seq.offload_joint.boundary_hash != -1
            and not self._state_leg_secured(seq)
        ):
            self.state_gate_lost_boundary += 1
            logger.warning(
                "state offload: a joint boundary was admitted for request %s "
                "with no state restore or load behind it; disowning it. This "
                "is a bug in the joint gate, not a cache miss.",
                seq.id,
            )
            state_holds = False
        if not state_holds:
            # No state behind the boundary means it is not this request's
            # history. An unaligned joint can still resume at the HBM hit it
            # lowered away from. Otherwise disown -- the forward recomputes
            # from 0. Privatise the claimed prefix first (finding #2):
            # recomputing over the shared canonical blocks would tear another
            # sequence's decode. Keeping the boundary is silent wrong output
            # too, since `has_initial_state` (`gdn_attn.py`) is
            # `num_cached_tokens > 0`.
            if self.retreat_joint_to_hbm(seq):
                return True
            if not self.disown_claimed_prefix(seq):
                # Pool cannot back the private copies; signal the caller to
                # deallocate and requeue for a clean recompute next pass.
                return False
            seq.num_cached_tokens = 0
            # Clears only the boundary here, as the pre-record code did -- a
            # partial reset, not a full `reset_joint`.
            seq.offload_joint.drop_boundary()
            seq.offload_joint.hbm_hit_tokens = 0
        return True

    def tier_resume_replays(self, seq: Sequence) -> bool:
        """Whether a prefill resuming after an offload load replays below it.

        A DeepSeek-V4 bounded replay records it per hit (`replays_hit`). Under
        a `replay` state transfer (DeepSeek-V4.1 encoder bounded replay) no
        state is ever restored, so every resume rebuilds it, the tier's as
        well as the HBM's: the load brings PAGE KV alone, and the forward
        replays the hash block below where it ends.
        """
        return bool(seq.replays_hit or self.state.transfer.replays)

    def replay_start(self, seq: Sequence, start: int, *, hit: bool) -> int:
        """Where a prefill resuming at `start` begins, early enough to rebuild
        what its forward reads below `start`: under a `replay` state transfer
        and at a `hit`, the state (one hash block); and in a forward finishing
        the prompt, `min_final_prefill_rows` rows before its end (decoder
        bounded replay), on the hash-block grid. `start` itself everywhere
        else. And at a hit `can_allocate` admitted with no checkpoint behind
        its state (`_replay_hit`, DeepSeek-V4), the state's receptive field,
        `state_replay_tokens`."""
        if not (seq.has_per_req_cache and start):
            return start
        hbs = self.hash_block_size
        replays = self.state.transfer.replays
        if hit and (replays or (self.state_replay_tokens and seq.replays_hit)):
            start -= replay_backoff(replays, self.state_replay_tokens, hbs)
        short = self.min_final_prefill_rows - (seq.num_tokens - start)
        if short > 0:
            start = (start - short) // hbs * hbs
        return max(0, start)

    def _state_leg_secured(self, seq: Sequence) -> bool:
        """Whether something will really put state behind this seq's boundary.

        Three of the ways that can be true are the three exits
        `_attach_state_slots` takes when it returns True with a boundary
        claimed: a PAGE restore was queued, a fork source was adopted or read,
        or a CPU load was requested. A cold start is not one of them -- it
        returns True as well, which is correct with no boundary and wrong with
        one -- except under a boundary whose own forward writes the state.
        """
        if seq.offload_joint.rebuilds_state:
            return True  # the prefill from the boundary writes all of it
        if seq.offload_joint.load_hash != -1:
            return True  # a CPU load is in flight for it
        if getattr(seq, "state_fork_src", -1) != -1:
            return True  # a fork checkpoint is its source
        if self.paged_state_checkpoints is None:
            return False
        return self.paged_state_checkpoints.restore_queued_for(seq.state_slot)

    def _attach_state_slots(self, seq: Sequence, hit_hash: int) -> bool:
        """Give `seq` its state slots, resuming from a checkpoint when one exists.

        Returns whether `hit_hash`'s state is really the one `seq` now holds.
        False means the caller must drop the boundary; see `allocate`.
        `hit_hash` is the content hash of the last reused block (-1 for a cold
        start). `can_allocate` already shrank the hit to a boundary that
        `_resumable_from` accepted, and that is not the same as "in HBM": the
        tier votes too. So a hash whose slot went to LMCache arrives as a miss
        and becomes a load (`_request_state_load`), and so does one whose bytes
        LMCache's own LRU has since dropped — which the tier cannot know until
        the fetch misses. The two are told apart by whether the tier still
        holds the hash, because only one of them may keep the boundary.

        A seq takes `state_slots_per_req` slots — one committed state plus a
        rollback slot per speculated token — however it starts. The checkpoint
        it resumes from is one slot wide, because speculation scratch is not
        state anybody resumes into, so a resume costs the pool exactly what a
        cold start does.

        Resuming shares: the checkpoint stays indexed and the request gets slots
        of its own, so a second request hitting the same prefix still finds it.
        How the state reaches the committed slot is the backend's
        `StateTransfer` — a fork reads the checkpoint for one forward, a copy is
        handed the bytes — and the two differ by one line here. When the pool
        cannot give a full set the request adopts the checkpoint as its
        committed slot instead: still correct, the state is exactly the one it
        wanted, it just spends the checkpoint rather than sharing it.

        A checkpoint is read-only, so several requests in one step may resume
        off the same one. The first takes it off the free list and the pin
        covers every reader until `release_state_pins`; a later one in that same
        step finds it already pinned and only needs slots to write into.
        Adopting is then off the table — the pin means someone else's forward
        still has to read it, or copy out of it.

        PAGE checkpoints gather into a fresh committed slot rather than being
        adopted: the bytes live in the KV pool, not in a state slot, so there is
        nothing here to hand over. Only fork checkpoints can be adopted.
        """
        width = self.state_slots_per_req
        if self.paged_state_checkpoints is not None:
            seq.state_slots = self.state.pop_many(width)
            seq.state_fork_src = -1
            if hit_hash == -1:
                return True  # cold start: nothing claimed, nothing to restore
            if self.paged_state_checkpoints.begin_restore(hit_hash, seq):
                # Queued for the next batch, which gathers the image out of its
                # PAGE units into the committed slot. What the caller holds is
                # what it asked for.
                self._note_hbm_restore(hit_hash)
                return True
            # HBM does not have it. That used to be an invariant violation and
            # this used to raise -- `can_allocate` had shrunk the hit to a
            # boundary the HBM index carried, so a miss here meant the gate and
            # the store disagreed.
            #
            # It is a normal path now, and it has to be: the gate consults the
            # CPU tier too, so a hash it accepted may live only there. Leaving
            # the raise in would take the engine down on the first request that
            # actually used the tier.
            if self._request_state_load(seq, hit_hash):
                return True
            # Neither tier can produce it. Reachable rather than defensive:
            # the tier's index is optimistic (`hashes` means "was stored once"),
            # and an HBM checkpoint can be unindexed between `can_allocate` and
            # here by another seq's `_fresh_block` in the same pass. Disown the
            # boundary -- blocks stay claimed and the forward recomputes.
            self.state_gate_lost_boundary += 1
            return False

        if self.state.transfer.replays:
            # Nothing to resume or load: a fresh slot, as for a cold start; the
            # forward rebuilds the state (`replay_start`).
            hit_hash = -1
        src = self.state.lookup(hit_hash) if hit_hash != -1 else -1
        if src < 0:
            wants_load = self._tier_can_serve(hit_hash)
            seq.state_slots = self.state.pop_many(width)
            seq.state_fork_src = -1
            if wants_load and self._request_state_load(seq, hit_hash):
                return True
            # A fresh slot holds the previous occupant's bytes. That is fine
            # for a cold start (nothing claims otherwise) and wrong for a hit,
            # so the hit only survives if there was none to begin with.
            return hit_hash == -1
        # Being resumed from is the evidence a guessed position was right, so a
        # checkpoint that pays off stops being spent first — see
        # `StateSlotPool.mark_speculative`. Here rather than in `claim`, which
        # `_set_hash` also calls to re-file a slot that nobody read.
        self.state.promote(src)
        shared = self.state.is_pinned(src)
        if not shared:
            self.state.claim(src)
        if self.state.has_free(width):
            seq.state_slots = self.state.pop_many(width)
            seq.state_fork_src = src
            # Held off the free list until the forward that reads it is issued.
            self.state.pin(src)
            return True
        # `can_allocate` admitted this seq against a free list holding at least
        # `width`, and nothing else has run since, so the list can only be short
        # here if this seq's own `claim` above took the slot that made up the
        # count — which is `src`, unshared. Adopting it hands that slot straight
        # back to this seq, so the width is met.
        assert not shared, "no slot to resume into and the source is being read"
        self.state.invalidate(src)
        seq.state_slots = [src] + self.state.pop_many(width - 1)
        seq.state_fork_src = -1
        return True

    def _tier_can_serve(self, hit_hash: int) -> bool:
        """Whether the tier could actually serve a load for `hit_hash`.

        Asked twice per admission -- once by `_attach_state_slots` to decide
        whether to try a load at all, and again inside `_request_state_load`.
        Both, and `request_load` itself, go through `StateOffloadIndex.
        could_serve`, so all three test the same capability+membership predicate
        and cannot drift. A bare `hit_hash in hashes` here dropped the `can_load`
        half: a store-only role (`kv_producer`) voted a hit it would then refuse,
        the resumable scan stopped at the tier rung and skipped a still-resident
        HBM rung, and the boundary was disowned into a full recompute.
        """
        return (
            hit_hash != -1
            and self.state_offload is not None
            and self.state_offload.could_serve(hit_hash)
        )

    def _request_state_load(self, seq: Sequence, hit_hash: int) -> bool:
        """Ask the tier to fetch `hit_hash` into the slot `seq` just took.

        Only reached when the HBM index missed -- the case the tier exists for.
        The bytes land in the committed slot, where the resuming forward reads
        them.

        `state_fork_src` stays -1. The loaded slot *is* the incoming state, and
        naming a source would send the forward to a different slot than the one
        being filled.

        False means the tier cannot serve it. `request_load` refuses an unknown
        hash because a load is resolved only by a report, so offering one for
        bytes no `get` can produce would park the request forever. The caller
        then disowns the boundary -- the pre-tier answer.
        """
        if not self._tier_can_serve(hit_hash):
            return False
        if not self.state_offload.request_load(seq.id, hit_hash):
            return False
        seq.offload_joint.load_hash = hit_hash
        self._state_loads.append((seq.id, hit_hash, seq.state_slot))
        return True

    def cancel_state_load(self, seq: Sequence) -> bool:
        """Withdraw a load requested this pass, before anything was issued.
        Only legal before `take_state_loads` handed it over; afterwards the
        bytes are on their way and the slot must be held. The boundary is
        disowned exactly as `allocate` would have -- including privatising the
        claimed prefix (finding #2) so the recompute cannot tear a shared
        decode.

        Returns ``False`` when the pool cannot back the private copies; the
        caller must abandon this admission rather than resume over the shared
        prefix. ``True`` when there was nothing to cancel or the disown held.
        """
        if seq.offload_joint.load_hash == -1:
            return True
        self._state_loads = [e for e in self._state_loads if e[0] != seq.id]
        if self.state_offload is not None:
            self.state_offload.abandon_load(seq.id)
        seq.offload_joint.load_hash = -1
        disowned = self.disown_claimed_prefix(seq)
        seq.num_cached_tokens = 0
        return disowned

    def abandon_state_load(self, req_id) -> None:
        """Give up on a load without blaming the bytes for it.
        For a load nothing could carry. `settle_state_load(ok=False)` would
        `forget` the hash on a miss that never happened, erasing the index one
        request at a time and inflating its false-positive counter.
        """
        if self.state_offload is None:
            return
        self.state_offload.abandon_load(req_id)
        self._release_oldest_orphan_slot(req_id)

    def _release_oldest_orphan_slot(self, req_id) -> None:
        """Hand back the oldest orphan-parked slot for `req_id`, if any.

        FIFO: a preempt/re-admit can park a request's slot more than once, and
        the worker reports its loads in admission order, so the oldest park is
        the one this report settles. Releasing newest-first would free a slot a
        later load is still writing.
        """
        parked = self._orphan_load_slots.get(req_id)
        if not parked:
            return
        slot, _at = parked.pop(0)
        if not parked:
            del self._orphan_load_slots[req_id]
        self.state.release(slot)

    def settle_state_load(self, req_id, ok: bool) -> None:
        """Apply one worker load report. Keyed by request, like the KV load.

        Called for every `finished_loading`/`failed_loading` id, including the
        many that are plain KV loads -- a no-op for those, which keeps the
        scheduler from having to know which leg a report belongs to. An
        abandoned load is already out of the index, but its slot is still being
        written and comes back here, and only here.
        """
        if self.state_offload is None:
            return
        if ok:
            self.state_offload.complete_load(req_id)
        else:
            self.state_offload.fail_load(req_id)
        self._release_oldest_orphan_slot(req_id)

    def take_state_stores(self, max_inflight: int) -> list[tuple]:
        """`(operation, unit_ids)` for checkpoints to hand the CPU tier.

        Pins each as it hands it over; `settle_state_store` releases. Empty
        without a coordinator (the fork backends), which is correct rather than
        a gap: a fork checkpoint is a state slot, and #2045 is what moved K3's
        into the KV pool where a set of units can be read without being
        rescued first.
        """
        if self.paged_state_checkpoints is None or self.state_offload is None:
            return []
        if not self.state_offload.can_store:
            # A load-only role. Handing over a store pins units against a
            # report the worker's save half will never produce.
            return []
        out = self.paged_state_checkpoints.take_offload_stores(max_inflight)
        self.state_offload.stores_attempted += len(out)
        return out

    def settle_state_store(self, op, ok: bool, attempted: bool = True) -> None:
        """One store reported. Release the units, and index the hash if it landed.

        Success and failure release the pin identically -- it existed to keep
        the bytes still during the copy, and the copy is over either way.
        Only the indexing differs, because only a hash whose bytes are really
        there may be voted for.

        `attempted` is `False` for a store a connector *refused* to carry: the
        pin still has to be released here, but the copy never reached a worker,
        so it is not a `stores_failed` -- the caller counts the refusal once as
        `stores_refused`, and bumping `stores_failed` too would double-count the
        same event under two names. For the same reason it backs the optimistic
        `stores_attempted` bump `take_state_stores` made at hand-out back out, so
        a refusal does not linger in `attempted - completed - failed`.

        `op` is a `StateStoreOperationId`: the pin is released for that exact
        generation, so a late report from a superseded attempt settles nothing.
        The index is keyed by hash, because what a resume asks is whether the
        prefix is in LMCache -- not which attempt put it there.
        """
        reclaimed = False
        if self.paged_state_checkpoints is not None:
            reclaimed = self.paged_state_checkpoints.was_reclaimed(op)
            # Idempotent: normally the source release already returned these
            # units, and this is the backstop for a store that failed before
            # it ever read them.
            self.paged_state_checkpoints.settle_offload_store(op)
        if self.state_offload is None:
            return
        if ok and reclaimed:
            # The stale reclaimer took this store's units back before it
            # reported, and nothing can say whether the worker had stopped
            # reading them. If it had not, the pool may have handed them to
            # another request whose writes the gather picked up, making the CPU
            # image a mix of two prefixes filed under the first one's hash --
            # and a resume onto that is silent wrong output. The bytes may well
            # be fine; there is no way to know, so they are forfeited.
            self.state_offload.stores_untrusted += 1
            logger.warning(
                "state offload: %s reported stored, but its units were "
                "reclaimed while it ran; refusing to index it.",
                op,
            )
            return
        if ok:
            self.state_offload.stores_completed += 1
            self.state_offload.note_stored(int(op.prefix_hash))
        elif attempted:
            self.state_offload.stores_failed += 1
        else:
            # A refusal. `take_state_stores` bumped `stores_attempted` when it
            # handed this op over, but it never reached a worker, so back that
            # out: the event is counted once as `stores_refused`, and leaving it
            # in `stores_attempted` would read as permanently in-flight in the
            # `attempted - completed - failed` funnel.
            self.state_offload.stores_attempted -= 1

    def release_state_store_source(self, op) -> None:
        """The GPU has finished reading this store's PAGE units; hand them back.

        Separate from `settle_state_store` because the two answer different
        questions: the units are the KV pool's and are free as soon as the D2H
        drains, while whether the CPU put succeeded is decided afterwards and
        cannot touch them. Holding an image out of the pool across that would
        cost reuse for nothing.

        Phase one of the two-phase pin: it releases the units but leaves the
        operation pinned as dispatched-but-unreported, so `has_offload_pins`
        (and the liveness gate that ORs it in) keeps the engine polling until
        the index report actually lands. Retiring the pin here -- as it once
        did -- let liveness read idle while the store's report still sat
        undrained in the worker, so `note_stored` never ran and the checkpoint
        was never votable.
        """
        if self.paged_state_checkpoints is not None:
            self.paged_state_checkpoints.release_offload_store_source(op)

    def has_pending_state_store_pins(self) -> bool:
        """Whether a dispatched state store is still awaiting its report.

        The engine's liveness gate (`EngineCore.has_pending_kv_work`) ORs this
        in so a step whose only outstanding work is a state store already handed
        to the worker does not read as idle. Without it the store's PAGE units
        stay pinned out of the KV pool until they age out, because the report
        that would release them -- and the reclaim that is the report's only
        backstop -- are both drained by `_poll_kv_transfer_progress`, which the
        idle loop stops calling the moment liveness goes False. This is the
        unit-store twin of the `deferred_free_blocks` condition the gate already
        checks for the KV save leg.
        """
        if self.paged_state_checkpoints is None:
            return False
        return self.paged_state_checkpoints.has_offload_pins()

    def reclaim_stale_state_store_pins(self, timeout_s: float) -> int:
        """Release store pins whose report never came. See the store."""
        if self.paged_state_checkpoints is None:
            return 0
        return self.paged_state_checkpoints.reclaim_stale_offload_pins(timeout_s)

    def reconcile_orphan_load_slots(self, timeout_s: float) -> int:
        """Free load slots whose `settle_state_load` never came, after `timeout_s`.

        The load-side twin of `reclaim_stale_state_store_pins`. `deallocate`
        parks a slot in `_orphan_load_slots` when it tears down a request whose
        state load is still in flight, on the promise that the worker reports
        every load and `settle_state_load` will hand it back. A crashed worker
        or a dropped completion breaks that promise, and the slot then sits off
        the free list forever -- `can_allocate`'s state gate refuses new
        per-request work once enough slots are stranded, wedging the pool with
        no fault to point at.

        **This is a last resort and cannot tell a lost report from a slow
        worker still writing the slot** -- the same limitation the store-pin
        twin documents. Reclaiming under a live H2D hands the next request a
        buffer someone else is filling, with `has_initial_state` already true
        over it. So the window must be the abandon timeout, not a tight one:
        long enough that a report still in flight has already arrived. The
        index leg was abandoned back in `deallocate`, so nothing here touches
        it; a late report finds the slot already popped and releases nothing.
        """
        if timeout_s <= 0 or not self._orphan_load_slots:
            return 0
        cutoff = monotonic() - timeout_s
        reclaimed = 0
        for req_id in list(self._orphan_load_slots):
            parked = self._orphan_load_slots[req_id]
            # Each admission is stamped and expires on its own age -- a stale
            # park is dropped even when a newer one for the same id is still
            # inside the window (kept in place).
            fresh = []
            for slot, at in parked:
                if at <= cutoff:
                    # The index leg was already abandoned in `deallocate` when the
                    # slot was parked; only the slot itself outlived the report.
                    # Do not touch the index again here -- a second `abandon_load`
                    # would double-count the miss. A late report that still calls
                    # in finds this slot gone and releases the next parked one.
                    self.state.release(slot)
                    reclaimed += 1
                else:
                    fresh.append((slot, at))
            if fresh:
                self._orphan_load_slots[req_id] = fresh
            else:
                del self._orphan_load_slots[req_id]
        self._orphan_load_slots_reclaimed += reclaimed
        return reclaimed

    def take_state_loads(self) -> list[tuple]:
        """`(req_id, hash, target_slot)` for loads admitted since the last call.
        Drained once per pass by the scheduler, which hands them to the
        connector. Draining rather than reading is what keeps a load from being
        submitted twice into a slot the first transfer is already filling.
        """
        if self.state_offload is None:
            return []
        out, self._state_loads = self._state_loads, []
        return out

    def _chain_parent_hash(self, seq: Sequence, start: int) -> int | None:
        """Return the chained hash of block ``start - 1``, or ``None`` on a gap.

        All source paths (register_prefill_hashes, postprocess, offload wake)
        are expected to hash blocks before this is called. A gap means a
        source-level bug; callers skip the range rather than mint false hashes.
        """
        if start <= 0:
            return seq.cache_seed
        h = self.kv.block(seq.block_table[start - 1]).hash
        if h != -1:
            return h
        logger.error(
            "Unhashed parent block %d for seq %s — skipping hash "
            "registration for blocks %d onward",
            start - 1,
            seq.id,
            start,
        )
        return None

    def _known_chain(
        self, seq: Sequence, start: int, parent: int
    ) -> list[int] | tuple[()]:
        """The prompt chain (`_prompt_hashes`) `_hash_run` may name blocks from
        when hashing from block `start` on, chained from `parent`; `()` when it
        was cached for another seed or its block `start - 1` is not `parent`."""
        known = self._prompt_hash_chains.get(seq)
        known = known[1] if known and known[0] == seq.cache_seed else ()
        if 0 < start <= len(known) and known[start - 1] != parent:
            return ()
        return known

    def hash_blocks(
        self,
        seq: Sequence,
        num_new_tokens: int,
        start_tokens: int | None = None,
        next_forward_tokens: int | None = None,
        aimed: bool = True,
        replay_until: int | None = None,
        snapshot_step: int = -1,
    ) -> None:
        """Register hashes for blocks finalized by the most recent step.

        Called from scheduler.postprocess() after the forward completes, so a
        block's hash is only published once its KV is actually computed. The
        `[start, end)` range covers blocks fully filled by this step:
          start = first block whose first token was at num_cached_tokens
          end   = first block not yet fully filled (excludes the partial one)
        Caller passes `num_new_tokens` = tokens forwarded in this step. For
        single-shot prefill that's `seq.num_tokens - seq.num_cached_tokens`;
        chunked prefill will pass the per-chunk count.

        `start_tokens` overrides the token offset the range starts at. Pipeline-
        parallel schedule-time advancement already bumped seq.num_cached_tokens
        past this chunk, so the head passes the chunk's pre-advance offset here.

        `next_forward_tokens` reaches `checkpointers_at`; see there. Left
        unset it reads the prompt's remainder, which is the prefill answer.

        `replay_until`: where the forward resumed if it started below that
        point, as the batch was scheduled (`ScheduledBatch.replaying`). Nothing
        below it is published or checkpointed: those blocks are the hit's, and
        a forward ending below it leaves a replay's state still inexact. One
        ending right at it publishes nothing either, but a DeepSeek-V4 bounded
        replay has rebuilt the state whole there, so that may be checkpointed.
        Left unset it reads `seq.replay_until`, which under pipeline
        parallelism a later chunk's scheduling may already have moved.

        `snapshot_step` reaches `StateCache.checkpoint`; see `hash_decode_blocks`.
        """
        if not self.enable_prefix_caching:
            return
        hbs = self._hash_block_size()
        base = seq.num_cached_tokens if start_tokens is None else start_tokens
        # A replaying forward's rows below where it resumed are published.
        until = seq.replay_until if replay_until is None else replay_until
        start = max(base, until) // hbs
        end = (base + num_new_tokens) // hbs
        # A finished or preempted seq has had its block table released; the
        # deferred publish paths can still reach it with a stale token count.
        end = min(end, len(seq.block_table))
        if start >= end and not (
            seq.replays_hit and until and base + num_new_tokens == until
        ):
            return
        h = self._chain_parent_hash(seq, start)
        if h is None:
            return
        # Watermark for the decode-side continuation, maintained here so every
        # prefill path feeds it without knowing about it.
        seq.num_hashed_tokens = max(seq.num_hashed_tokens, end * hbs)
        record = self._event_log is not None
        store_run_parent: int | None = h if h != -1 else None
        store_run_hashes: list[int] = []
        # A completion block: never in the prompt chain (it ends at
        # `full_prompt_blocks`), so no chain lookup on the per-step path.
        if end - start == 1 and start >= seq.num_prompt_tokens // hbs:
            # A decode step's block, inline: one slice hashed and kept.
            block = seq.token_ids[start * hbs : end * hbs]
            h = self.compute_hash(block, h)
            self.kv.publish(seq.block_table[start], h, block.tobytes())
            store_run_hashes.append(h)
        elif end > start:
            # Prompt blocks the seq's chain covers (`_prompt_hashes`) are
            # named from it; only the rest are hashed here.
            known = self._known_chain(seq, start, h)
            hashes, tokens = self._hash_run(seq, start, end, h, known)
            table, publish = seq.block_table, self.kv.publish
            for i, run_hash, token_bytes in zip(range(start, end), hashes, tokens):
                publish(table[i], run_hash, token_bytes)
            h = hashes[-1]
            store_run_hashes = hashes
        if record and store_run_hashes:
            self._event_log.append(
                _make_block_stored(
                    store_run_hashes,
                    # The run's blocks are consecutive in the seq: one slice
                    # of its token array, which `event_encoder` writes (packed
                    # from `_PACK_MIN_TOKENS` tokens on).
                    seq.token_ids[start * hbs : end * hbs],
                    store_run_parent,
                    hbs,
                    token_offset=start * hbs,
                    cache_seed=seq.cache_seed,
                )
            )
        pos = base + num_new_tokens
        kept = (
            self.checkpointers_at(seq, pos, next_forward_tokens, aimed, snapshot_step)
            if pos > seq.scheduled_checkpoint_pos
            else []
        )
        for cache in kept:
            cache.checkpoint(seq, end, h, snapshot_step)
        if kept:
            seq.last_checkpoint_pos = pos
        # The midstep half of the same moment. Here rather than at each of the
        # three prefill call sites because this is what they have in common:
        # the forward for `[base, base + num_new_tokens)` has completed, which
        # is precisely when the reserved bytes exist. A no-op with nothing
        # reserved, so decode and unreadable backends pay a branch.
        self.commit_midstep(seq)

    def checkpoint_when_scheduled(self, seq: Sequence, pos: int) -> bool:
        """Decide the checkpoint a prefill chunk ending at `pos` lands on, as
        the chunk is scheduled rather than when it retires.

        With several forwards in flight, the chunk after the rung is issued
        before this one retires and writes the slot retire would file from.
        A PAGE image is a copy the runner makes out of the slot, so filing it
        now, to be carried by the next batch, puts the copy between the two
        forwards. A fork hands the slot itself over at filing time, which only
        retire can do: False when any class kept here is of that kind, and the
        caller holds the next chunk back instead.

        True also covers keeping nothing; either way retire files nothing up
        to `pos`.
        """
        kept = self.checkpointers_at(seq, pos)
        if any(c is not self.paged_state_checkpoints for c in kept):
            return False
        seq.scheduled_checkpoint_pos = max(seq.scheduled_checkpoint_pos, pos)
        if kept:
            chain = self._chain_to(seq, [], pos // self.hash_block_size)
            h = chain[-1] if chain else seq.cache_seed
            self.paged_state_checkpoints.checkpoint_when_scheduled(seq, h)
            seq.last_checkpoint_pos = pos
        return True

    def file_late_anchor(self, seq: Sequence, start: int, end: int) -> None:
        """As a prefill chunk over `[start, end)` is scheduled: file the
        prompt-end anchor it runs past (`_late_anchor`), copied right after
        this batch's forward (`checkpoint_after_forward`). Not the next batch
        and not retire: the chunk may end the request, and on a P/D producer
        the decode can pull its KV and release the slot before anything else
        is scheduled."""
        anchor = self._late_anchor(seq, start, end)
        if not anchor:
            return
        chain = self._chain_to(seq, [], anchor // self.hash_block_size)
        h = chain[-1] if chain else seq.cache_seed
        self.paged_state_checkpoints.checkpoint_after_forward(seq, h)
        seq.last_checkpoint_pos = anchor

    def _late_anchor_covers(
        self, seq: Sequence, anchor: int, start: int, end: int
    ) -> bool:
        """Whether a forward over `[start, end)` can file the prompt-end
        anchor `anchor` it ran past (`LATE_ANCHOR_BLOCKS`): the
        only class that applies is the PAGE copy class, whose image of the slot
        still holds every row a resume from `anchor` reads, within
        `late_anchor_tokens` (`DraftWindow.late_anchor_tokens`).

        Decided per prompt, not per chunk: the whole tail past the anchor must
        fit the bound. Without the cut at the anchor, the forward that runs
        past it may end anywhere up to the prompt's end (its chunk follows
        the step budget), and the image is copied right after that forward,
        so the rows it wrote past the anchor must not have overwritten the
        ones a resume reads. The forward must also start at or before the
        anchor, so the slot holds the rows below it.
        A prompt with a checkpoint of its own anywhere past the anchor (the
        interval grid or a demand point, up to and at its end) keeps the cut at
        the anchor: that checkpoint would supersede the late one, and an
        identical resend needs the anchor. And only a P/D producer takes the
        late anchor (`late_anchor_tokens` is 0 elsewhere,
        `draft_window.state_rebuild`): the ring holds the 2 extra blocks that
        make room for it only on a P/D pair (`draft_window`), where both sides
        must agree on the geometry, and the cut it saves is a forward of the
        prefill server's pipeline. Its image is copied right after the
        forward that runs past it (`file_late_anchor`), so it holds wherever
        the request ends."""
        prompt_end = seq.num_prompt_tokens
        if not (
            self.late_anchor_tokens
            and anchor
            and start <= anchor < end <= prompt_end
            and prompt_end - anchor <= self.late_anchor_tokens
            and anchor == seq.checkpoint_end_pos
        ):
            return False
        applicable = [c for c in self.state_caches if c.applies(seq)]
        if applicable != [self.paged_state_checkpoints] or (
            self.paged_state_checkpoints.readable_midstep
        ):
            return False
        hbs = self.hash_block_size
        tail = range((anchor // hbs + 1) * hbs, prompt_end, hbs)
        return not any(self.checkpointers_at(seq, pos) for pos in (*tail, prompt_end))

    def _late_anchor(self, seq: Sequence, start: int, pos: int) -> int:
        """The prompt-end anchor a forward over `[start, pos)` files, or 0:
        one it ran past within `late_anchor_tokens` and has not filed yet."""
        anchor = seq.checkpoint_end_pos
        if anchor <= seq.last_checkpoint_pos:
            return 0
        return anchor if self._late_anchor_covers(seq, anchor, start, pos) else 0

    def hash_decode_blocks(
        self,
        seq: Sequence,
        committed_kv_len: int,
        next_forward_tokens: int = 0,
        *,
        snapshot_step: int,
    ) -> None:
        """Register hashes for generated blocks filled up to `committed_kv_len`.

        `may_append` allocates decode blocks without hashing them: at allocation
        time their tokens have not been sampled, and under speculative decoding
        part of what the forward writes is about to be rejected.

        `committed_kv_len` counts the tokens for which neither still applies —
        id final, KV computed — and is a hard line, not a hint. It stops short
        of any token no forward has read yet: that token's KV slot is written
        by the next forward, and a block published over an unwritten slot hands
        a later request KV that may never arrive at all (the seq can finish
        first). Prefill's `hash_blocks` draws the same line from its own side,
        at `num_cached_tokens + chunk`.

        Without this the prefix cache indexes prompt blocks only, and a
        follow-up turn — previous prompt plus previous answer — matches nothing
        beyond the original prompt.

        `next_forward_tokens` reaches `checkpointers_at`; see there. It
        defaults to "no next forward", i.e. hash but never checkpoint, so a
        caller opts into decode-point checkpointing rather than out of it.

        `snapshot_step` is the step of the slot's last verify window that
        `committed_kv_len` ends on, as the slot stands when the store runs.
        """
        if not self.enable_prefix_caching:
            return
        base = seq.num_hashed_tokens
        if committed_kv_len > base:
            self.hash_blocks(
                seq,
                committed_kv_len - base,
                start_tokens=base,
                next_forward_tokens=next_forward_tokens,
                # Generation cannot choose where a step ends, least of all a
                # speculative one, so it is held to spacing rather than to the
                # grid.
                aimed=False,
                snapshot_step=snapshot_step,
            )

    def cancel_state_fork(self, seq: Sequence) -> bool:
        """Undo a pending fork by adopting its source slot.

        Called when the forward that was going to carry the fork turns out too
        short to fill a fresh slot (`min_fork_tokens`). Both flavours collapse
        to the same move — take the source over as this seq's committed slot and
        spend its checkpoint: a resume becomes the non-sharing hit, a checkpoint
        becomes no checkpoint at all. Only the committed slot changes hands; the
        speculation scratch stays where it is, since the source never carried
        any.

        Returns False when the source cannot be taken over because another
        request in this same step forks off it too: adopting means writing into
        a slot that request's forward still has to read. The caller keeps the
        fork instead and must not shorten the forward below `min_fork_tokens`.
        """
        src = seq.state_fork_src
        if src < 0:
            return True
        if self.state.pin_count(src) > 1:
            return False
        self.state.release(seq.state_slot)
        self.state.invalidate(src)
        # Both flavours of source are pinned — held off the free list for the
        # forward that has to read them — so taking one over is just dropping
        # this request's claim on it. It used to matter which flavour it was:
        # `checkpoint` handed its source straight back, so adopting it meant
        # claiming it off the free list, and `pin_count` then undercounted the
        # readers this refuses to overwrite.
        self.state.unpin(src)
        seq.state_slot = src
        seq.state_fork_src = -1
        return True

    def checkpoint_limit(self, seq: Sequence) -> int:
        """Rightmost prompt position any state class may checkpoint at, 0 none.

        `checkpointers_at` solved for prefill: the last rung of the ladder that
        still leaves the widest-reaching class its `successor_room` of prompt to
        forward. Kept as its own method because the scheduler needs the bound up
        front, to cut prefill chunks so they land on the ladder.

        0 means the grid places no rung on this prompt — every prompt shorter
        than one interval, among others. It does not mean the seq keeps
        nothing: a demand rung sits outside the grid and `checkpoint_cut`
        takes it either way.
        """
        interval = self.state_checkpoint_interval_tokens
        if interval <= 0:
            return 0
        # The smallest room reaches furthest right, and `inf` — no class can
        # checkpoint this seq at all — falls out as 0 without a special case.
        room = min(
            (c.successor_room for c in self.state_caches if c.applies(seq)),
            default=inf,
        )
        if isinf(room):
            return 0
        return max(int((seq.num_prompt_tokens - room) // interval) * interval, 0)

    def _record_checkpoint_demand(
        self,
        seq: Sequence,
        hit: int,
        compressed_hit: int,
        block_hashes: list[int],
        live_blocks: int,
        protected_hash: int | None,
    ) -> None:
        """Ask the hit counterfactually, and turn the gap into a rung.

        Whenever the gates cut a hit short, the same question is worth asking a
        second time with every ladder dense: how far would it have reached? What
        that recovers is reuse being declined only because nobody checkpointed
        there. What it does not recover is gone whatever anybody stores. The two
        land in `num_wanted_hit_blocks` (which `EngineStats` splits the declined
        reuse by) and `checkpoint_demand_pos` (which the ladder acts on).

        The demand is a rung of this seq's own, off the interval grid, and the
        seq that found the gap is the one best placed to fill it: it collects
        none of that reuse and has to compute the prefix regardless.

        Decided here, with both numbers in hand, rather than by the readers:
        `hit` survives only as `seq.num_cached_tokens`, which the scheduler
        advances as chunks land — under pipeline parallelism it is already past
        this chunk by the time `hash_blocks` runs, so a reader comparing against
        it would drop the demand on exactly the forward that was cut for it.

        A demand is not measured against the interval. The grid guesses
        where reuse will resume; a demand is reuse that was asked for and
        refused, and the granularity of the guess is no reason to discard it —
        gating one by the other left every prompt shorter than an interval
        declining all the reuse it had. The position comes from the same
        forkable test as the hit, so it always satisfies
        `num_prompt_tokens - pos >= successor_room`: somebody can really keep it.

        The shape that pays for this is a template header whose checkpoint is
        invalidated before anyone reaches it — there each request cuts a chunk
        and none collects. What bounds that is convergence rather than a
        threshold: found once, filled once, gone. On the LMCache chunk grid
        the rung can settle at the header's chunk floor rather than at the
        header, and every fork then recomputes the gap (below).
        `chunks_cut_for_demand` against `demands_recorded` is where it would
        show if it did not converge.

        `--no-state-checkpoint-demand` drops the rung and leaves the prompt-end
        anchor alone. Worth measuring: the rung is most of the write traffic
        and little of the read-back (`StateSlotPool.mark_speculative` has the
        numbers), and each write evicts something. Whether *removing* those
        writes beats merely demoting them is the open question — the CPU replay
        scores the two identically, which is the signature of a harness that
        models eviction order but not the cost of the write.
        """
        wanted = (
            self._gated_hit(seq, compressed_hit, block_hashes, assume_checkpointed=True)
            if hit < compressed_hit
            else hit
        )
        seq.num_wanted_hit_blocks = wanted
        # Zero switches checkpointing off entirely — `checkpointers_at` keeps
        # nothing then, so a cut for a demand would buy nothing either. -1 is
        # the other thing: the interval grid is off but checkpointing is on, and
        # the demand rung is one of the two placements that then carries it.
        interval_on = self.state_checkpoint_interval_tokens != 0
        demand = (
            wanted * self.hash_block_size
            if interval_on and self.state_checkpoint_demand and wanted > hit
            else 0
        )
        # A replayed hit (`_replay_hit`) reaches `wanted` already, and the
        # replay bounds what the missing checkpoint costs. A demand would cut
        # every replay admission's forward at the hit and write a checkpoint
        # there, for a branch at that exact hit that may never come:
        # conversations resume at prompt ends, which the anchor covers, the
        # hit included (`scheduler._cut_floor` lets it land there).
        if seq.replays_hit:
            demand = 0
        # Onto the LMCache chunk grid when the joint load serves this tier (or
        # the anchor floor, `ATOM_SCHED_ANCHOR_TIER_CHUNK`), as the prompt-end
        # anchor is (`_record_checkpoint_end`), and for the same missing chunk.
        # A demand sits where prompts fork, so the chunk covering
        # it also holds tokens past the fork, and LMCache keys a chunk by all of
        # its tokens: the next fork's lookup stops at the chunk floor. Once the
        # prefix leaves HBM, `_joint_kv_boundary` takes rungs only up to that
        # lookup, so an off-grid demand is never reached and the fork recomputes
        # from its HBM hit (`no_rung_above_hbm`). An unaligned HBM hit is not
        # the problem; the joint load reloads its partial chunk. Flooring costs
        # each fork under one chunk while the prefix is still in HBM.
        #
        # A floor below an unaligned hit would be no rung at all, so the demand
        # stays where it was and serves HBM alone. A floor right at a nonzero
        # hit is what a floored prompt-end anchor leaves the next turn: the hit
        # stops at the anchor while the KV runs on to the unfloored end. The
        # demand is dropped there and this forward recomputes the gap, instead
        # of cutting a second chunk and storing a second image every turn. A
        # real fork that close above a grid rung is dropped too: later requests
        # through it recompute at least that gap while the prefix is in HBM,
        # and past HBM its off-grid demand is out of reach anyway. The rung can
        # be the fork's own floor: a shared header S at least a chunk long and
        # off the grid has its first demand floored to G, every later fork
        # then hits G and drops its demand, and each request recomputes S - G
        # for as long as the prefix stays in HBM, where one more cut would
        # have let them resume at S. A hit at 0 is no floored anchor (one under
        # a chunk never is), so a short shared header keeps its rung.
        chunk = anchor_grid(self._anchor_grid_tokens(), self.hash_block_size)
        hit_tokens = hit * self.hash_block_size
        if demand and chunk > self.hash_block_size:
            floor = demand - demand % chunk
            if floor > hit_tokens:
                demand = floor
            elif floor == hit_tokens > 0:
                self.demands_dropped_at_grid_hit += not seq.checkpoint_demand_dropped
                seq.checkpoint_demand_dropped = True
                demand = 0
        # A demand is an instruction to cut a prefill chunk onto a rung, and
        # that cut costs the request a forward. Buying one for a store
        # `begin_store` is about to refuse is the only part of this funnel
        # that is pure loss — the attribution above stays either way, because
        # the reuse really was declined for want of a checkpoint.
        #
        # Asked afresh on every attempt, because that is the question: a
        # demand recorded while the pool had room is not still affordable once
        # it does not, and letting the earlier answer stand is exactly the cut
        # this gate exists to withhold. What must not repeat is the *counting*,
        # which is why the seq carries its own marker rather than the gate
        # reading the position it is about to overwrite.
        #
        # Asked with this admission's own blocks included, because they are
        # taken first: a pool with room for an image but not for the request
        # *and* the image would answer yes here and refuse at `begin_store`,
        # with the cut already bought and the funnel showing nothing.
        #
        # It is still a sample. The store happens many forwards later, at the
        # rung this cut creates, against a pool that has moved since — no
        # question asked here can be the one `begin_store` asks. What this
        # gate removes is the loss that was knowable at admission;
        # `checkpoints_dropped` is what counts the rest, and the two are meant
        # to be read together.
        if demand and not self._checkpoint_has_room(live_blocks, protected_hash):
            self.demands_declined_no_room += not seq.checkpoint_demand_declined
            seq.checkpoint_demand_declined = True
            demand = 0
        seq.checkpoint_demand_pos = demand
        # Counted when the demand first appears rather than once per attempt —
        # otherwise one deferred request inflates the denominator the
        # convergence check above is read against. A separate marker from the
        # decline above: a decline zeroes the position, so the position alone
        # would let a recorded demand be counted twice the next time the pool
        # has room.
        if demand:
            self.demands_recorded += not seq.checkpoint_demand_counted
            seq.checkpoint_demand_counted = True

    def _record_checkpoint_end(self, seq: Sequence) -> None:
        """Reserve this prompt's own end as a resume point.

        The ladder guesses where reuse will resume and the demand learns it one
        refusal late. Neither covers the case that dominates agentic traffic: a
        conversation whose next turn resends this whole prompt and continues
        past it. That resumes at *this* prompt's end, and the only request in a
        position to leave a checkpoint there is this one.

        Measured on the SemiAnalysis cc-traces (4,808 resumes with a nonzero KV
        hit): 93.5% land on a previous prompt end, 0.0% on the 8192 ladder.

        Off the grid by construction, like a demand: `checkpoint_limit` bounds
        the *ladder*, and a prompt shorter than one interval places no rung at
        all while still being a perfectly good thing to resume from. The
        `successor_room` test cannot be skipped though — it is what makes the
        position keepable, and `checkpointers_at` re-checks it against the
        forward that actually lands. Applying it here as well keeps the cut and
        the keep from disagreeing, which is the standing contract between them.
        """
        seq.checkpoint_end_pos = 0
        seq.swa_tail_anchor = 0
        if not self.state.enabled:
            return
        # 0 is the off switch for checkpointing as a whole, not just the grid,
        # and `checkpointers_at` enforces it by refusing every position. An
        # anchor recorded here anyway would still be cut for — a shortened
        # prefill chunk on every prompt, storing nothing, with no error to
        # show for it. Pinned by `test_interval_zero_anchors_nothing`.
        if self.state_checkpoint_interval_tokens == 0:
            return
        room = min(
            (c.successor_room for c in self.state_caches if c.applies(seq)),
            default=inf,
        )
        if isinf(room):
            return
        # A forward resuming there and finishing the prompt with fewer rows
        # than the model's final forward runs would back off below it
        # (`replay_start`), recomputing what the checkpoint saves.
        #
        # The next turn re-renders this prompt's last few tokens (the chat
        # template's generation prompt), so an anchor must sit before them too.
        # Measured on Qwen3.5 AgentX: with no margin, prompts of length
        # 16k + 1 put the divergence inside the anchor's block, and their
        # follow-ups resumed from the anchor 1 time in 282 (95.6% otherwise).
        #
        # The larger of the room and the margin, not their sum. Against no
        # margin the anchor moves back by up to `ceil((margin - room) / block)`
        # blocks -- one for Qwen3.5's 5 over a PAGE room of 0 -- so a margin
        # wider than a block costs a verbatim resend several blocks, and a
        # prompt shorter than `margin + block` keeps no anchor (`end` below is
        # 0). Pinned by `TestPromptEndAnchorTemplateMargin`.
        room = anchor_room(
            room, self.min_final_prefill_rows, self.state_checkpoint_end_margin
        )
        # The rightmost grid position that still leaves `room` behind it.
        #
        # Not simply `num_prompt_tokens` floored: a checkpoint at P binds the
        # forward after it to carry `room` tokens, and the floored end leaves
        # at most `hash_block_size - 1`. So for any class whose room reaches a
        # block or more — MIN_FORK 8 against block 4 in the tests, V4's 131
        # against 256 — the exact end is never keepable and an anchor placed
        # there would be cut for and then refused by `checkpointers_at`.
        #
        # Stepping back to the last keepable boundary costs at most one block
        # of the next turn's reuse and is what makes the anchor exist at all.
        # Measured on the cc-traces, the step-back anchor is worth +0.3 to +0.7
        # points over insisting on the exact end, and is never worse.
        #
        # And never past the last block anybody can match on. `can_allocate`
        # stops one block short of the prompt (prefill must forward a block to
        # produce logits), so a checkpoint filed under the final block's hash is
        # one no scan ever looks up. For the continuation this anchor is aimed
        # at — the next turn resends this prompt and keeps going — that block is
        # interior and would match, which is why the ceiling is not obvious. But
        # a *re-sent identical* prompt caps at `n - 1`, and there the uncapped
        # anchor is not merely useless: it is stored, so it evicts the ladder
        # rung that would have served the resume, and the hit goes to 0 rather
        # than merely getting no better. Capping costs the continuation at most
        # one block of reuse — the same trade `room` above already takes.
        end = anchor_end(seq.num_prompt_tokens, room, self.hash_block_size, len(seq))
        # Onto the LMCache chunk grid when the joint load serves this tier and
        # its chunk is a multiple of the hash block, coarser than it. HBM
        # keeps a checkpoint only as long as its KV (`_record_evicted`), so past
        # an eviction the anchor resumes only through `_joint_kv_boundary`,
        # whose KV leg needs the whole chunk covering it -- and for an off-grid
        # anchor that chunk runs past this prompt, so no store ever holds it.
        # A hash block finer than the chunk (block 128 against chunk 1024
        # without DCP) otherwise loses 7 anchors in 8 once the prompt leaves
        # HBM. While it is still there, the next turn resumes from the floored
        # anchor, under one chunk below the stepped-back end, and the demand its
        # KV would ask for just above is dropped (`_record_checkpoint_demand`).
        # If the step-back above (`room`, the last-block cap) crosses a chunk
        # boundary, the demand is kept and cut, as it would be without the
        # floor. Either way the floor costs no extra cut. An anchor below one
        # chunk stays put: the joint load has no whole chunk to restore it from,
        # so flooring it to 0 would only take away its HBM reuse.
        #
        # The LMCache MP native-state tier has the same constraint without the
        # joint load (`_joint_chunk_tokens` is 0 there): its saves walk the
        # prompt in whole chunks and store a boundary only where an HBM
        # checkpoint sits on the chunk grid, so an off-grid anchor is never
        # stored and the next turn recomputes everything once its HBM copy is
        # gone. `_anchor_chunk_tokens` applies the same floor for that tier.
        end = anchor_floor(end, self._anchor_grid_tokens(), self.hash_block_size)
        if end > 0:
            seq.checkpoint_end_pos = end
            # Kept past the request's teardown (`deallocate` resets `checkpoint_end_pos`): the offload tier saves the SWA tail of the hybrid layout at
            # this boundary, so that the state image and the tail of a conversation's next-turn resume point are at one boundary (a joint load needs both)
            seq.swa_tail_anchor = end

    def _anchor_grid_tokens(self) -> int:
        """The chunk grid prompt-end anchors and demand rungs are floored to:
        the joint load's chunk, else the anchor floor's; 0 for none."""
        return self._joint_chunk_tokens or self._anchor_chunk_tokens

    def align_anchor_to_tier_chunk(self, chunk_tokens: int) -> bool:
        """Floor each prompt-end anchor to `chunk_tokens` (the CPU tier's chunk),
        as the joint load already does with its own chunk. Only a chunk that is
        a coarser multiple of the hash block changes anything; returns whether
        the floor is in force."""
        chunk = anchor_grid(chunk_tokens, self.hash_block_size)
        if chunk == self.hash_block_size:
            return False
        self._anchor_chunk_tokens = chunk
        return True

    def _extend_hash_chain(self, seq: Sequence, block_hashes: list[int]) -> None:
        """Cache the chained hash of *every* block of the prompt on `seq`.

        `block_hashes` stops at the first cache miss — it is the *hit*, and the
        gates read it as one. A midstep reservation names a position the forward
        has not reached yet, which is past that miss for every reservation worth
        making, so the chain it is named by has to run further.

        A separate list rather than an extension of `block_hashes` in place.
        Nothing downstream would misread a longer list today — `_gated_hit` and
        the free-pool loop both index it under `compressed_hit` — but "the
        blocks that hit" and "the blocks of the prompt" are two facts, and one
        list holding both means the next reader of either has to know which. It
        is also cheap: this runs after the gates, so the copy is of a list the
        callers are already done with.

        Only for a backend that reserves midstep. Everywhere else the hash a
        checkpoint is filed under is computed by `hash_blocks` walking the
        blocks the forward just finished, and this would be a hash pass over the
        whole prompt on every admission, spent on nothing.
        """
        if not self._midstep_applies(seq):
            seq.block_hashes = []
            return
        # The continuation itself -- resume from the last APPENDED hash (on a
        # miss the loop's `h` holds the hash of the block that failed to match,
        # which was never appended and is not part of this chain) -- is exactly
        # `_chain_to`, run to the full prompt width. Delegate rather than
        # duplicate the loop; the only thing local to this path is the midstep
        # gate above and writing the result to `seq`.
        seq.block_hashes = self._chain_to(seq, block_hashes, self._n_hash_blocks(seq))

    def midstep_positions(self, seq: Sequence, start: int, end: int) -> list[tuple]:
        """`(position, hash)` for every checkpoint a forward over `(start, end]`
        can take without being cut short.

        The midstep twin of `checkpoint_cut`. Same candidate positions — the
        grid rung, the demand, the prompt-end anchor — but where `checkpoint_cut`
        must pick *one* and shorten the chunk onto it, this returns all of them:
        a backend that obtains interior states takes a snapshot at each
        without the main forward ending there.

        `checkpointers_at` is not consulted. That function answers "the forward
        ended here, keep or not", and its `successor_room` test is about a fork's
        successor forward — which a midstep snapshot does not have, because
        nothing is handed over and the owner keeps writing where it is. Applying
        it here would refuse exactly the block-aligned prompt end the anchor
        exists to reserve.

        Every candidate is a multiple of `hash_block_size` by construction: the
        interval is snapped onto that grid at construction and the rung is a
        multiple of the interval, the demand is `blocks * hash_block_size`, and
        the anchor is floored to it. The assertion below states that rather than
        trusting it, because a position off the grid indexes the wrong block's
        hash — a checkpoint filed under a name no resumer will ever compute, and
        nothing downstream that could notice.

        No `interval == 0` early-out, unlike the three placements this reads.
        Each already carries the off switch — `checkpoint_limit` returns 0 for
        any non-positive interval, `_record_checkpoint_demand` gates on
        `interval_on`, `_record_checkpoint_end` returns before setting the
        anchor — so under 0 all three candidates are 0 and the loop has nothing
        to walk. A fourth check would read as the one enforcing it, and be the
        one nobody dared remove. `test_interval_zero_reserves_nothing` pins the
        behavior end to end rather than the check.
        """
        if not self._midstep_applies(seq):
            return []
        interval = self.state_checkpoint_interval_tokens
        hbs = self.hash_block_size
        grid, min_offset = self.midstep_grid, self.midstep_min_offset
        hashes = seq.block_hashes
        rung = 0
        if limit := self.checkpoint_limit(seq):
            rung = min(end, limit)
            rung -= rung % interval
        out = {}
        for pos in sorted(
            {p for p in (rung, seq.checkpoint_demand_pos, seq.checkpoint_end_pos) if p}
        ):
            if not start < pos <= end:
                continue
            assert not pos % hbs, f"checkpoint position {pos} is off the {hbs} grid"
            # The state the kernel materialized at or before `pos`. It must
            # still be a block boundary to have a hash, which holds exactly
            # when this forward starts on one -- the scheduler keeps non-final
            # chunk ends on the block grid (`align_midstep_chunk`) for that.
            snapped = snap_midstep_position(pos, start, end, grid)
            if snapped % hbs or not midstep_target_ok(
                snapped, start, end, grid, min_offset
            ):
                self.midstep_positions_unreadable += 1
                continue
            nblocks = snapped // hbs
            # A position past the chain is one `_extend_hash_chain` could not
            # name — nothing to file it under, so it cannot be found again.
            if nblocks > len(hashes):
                continue
            out[snapped] = hashes[nblocks - 1]
        return sorted(out.items())

    def midstep_anchor(self, seq: Sequence, start: int, end: int) -> int:
        """Where this forward files the prompt-end anchor, or 0.

        `checkpoint_end_pos` moved onto the forward's grid, as
        `midstep_positions` moves it. The class that ranks checkpoints by
        whether they are the anchor compares against this, not the unsnapped
        position, or the anchor it actually filed is ranked as a guess.
        """
        anchor = seq.checkpoint_end_pos
        if not (anchor and start < anchor <= end):
            return 0
        return snap_midstep_position(anchor, start, end, self.midstep_grid)

    @property
    def plans_midstep(self) -> bool:
        return self._state_checkpoint_cache.readable_midstep

    def _midstep_applies(self, seq: Sequence) -> bool:
        cache = self._state_checkpoint_cache
        return cache.readable_midstep and cache.applies(seq)

    def align_midstep_chunk(self, seq: Sequence, start: int, chunk: int) -> int:
        """`chunk` shortened so a non-final prefill chunk ends on a block boundary.

        A readable class normally needs no rung cut, so the budget alone ends
        a chunk -- anywhere. The next chunk would then start off the block
        grid, every position on *its* grid would be off it too, and
        `midstep_positions` would have to drop them all: for a prompt longer
        than one batch, the anchor along with them. Giving back under one
        block of this forward's budget keeps the next start on the grid.

        Unchanged when the chunk finishes the prompt, or when it is shorter
        than reaching the next boundary.
        """
        if not self._midstep_applies(seq) or start + chunk >= seq.num_tokens:
            return chunk
        hbs = self.hash_block_size
        aligned = (start + chunk) // hbs * hbs - start
        return aligned if aligned > 0 else chunk

    def plan_midstep(
        self, seq: Sequence, start: int, end: int, *, cut_floor: int = 0
    ) -> int:
        """Reserve destinations and return the forward's end after any anchor cut.

        Called after admission and before the batch is built: `(start, end]`
        gives the proposed positions and reservations cannot race a later
        admission. `cut_floor` protects indivisible or replayed token spans.

        Overwrites rather than accumulates. A reservation is good for exactly
        one forward, so a second plan for the same seq means the first forward
        never ran — hand its slots back rather than leak them.
        """
        cache = self._state_checkpoint_cache
        if not cache.readable_midstep:
            return end
        if seq.midstep_reservations:
            self.cancel_midstep(seq)
        seq.midstep_anchor_pos = self.midstep_anchor(seq, start, end)
        positions = self.midstep_positions(seq, start, end)
        anchor = seq.checkpoint_end_pos
        if (
            cache is self.paged_state_checkpoints
            and max(start, cut_floor) < anchor <= end
            and cache.needs_anchor_cut(seq, positions)
        ):
            # No borrowed slot: the next batch copies the runtime slot before
            # the suffix forward writes it. Keep the exact hash-block anchor.
            seq.midstep_anchor_pos = anchor
            self.chunks_cut_for_end += int(anchor < end)
            return anchor
        seq.midstep_reservations = cache.reserve_midstep(seq, positions)
        return end

    def commit_midstep(self, seq: Sequence) -> None:
        """File this forward's reservations, now that its bytes exist.

        Drains the list: whatever is not committed here is not a checkpoint,
        and leaving it in place would let the next `plan_midstep` publish a
        position this seq has already moved past.
        """
        if not seq.midstep_reservations:
            seq.midstep_anchor_pos = 0
            return
        self._state_checkpoint_cache.publish_midstep(seq.midstep_reservations, seq)
        # The rightmost published position, for the decode-side spacing rule in
        # `checkpointers_at`. Generation is never midstep-readable — its
        # forwards end where acceptance puts them — so it still measures from
        # here, and would otherwise re-checkpoint immediately after a prompt
        # that just filed one.
        seq.last_checkpoint_pos = max(
            seq.last_checkpoint_pos, max(p for _g, p, _h in seq.midstep_reservations)
        )
        seq.midstep_reservations = []
        seq.midstep_anchor_pos = 0

    def cancel_midstep(self, seq: Sequence) -> None:
        """Hand back reservations whose forward is not going to run."""
        if not seq.midstep_reservations:
            seq.midstep_anchor_pos = 0
            return
        self._state_checkpoint_cache.cancel_midstep(seq.midstep_reservations)
        seq.midstep_reservations = []
        seq.midstep_anchor_pos = 0

    def state_floor(self, seq: Sequence) -> int:
        """The first position `seq`'s state is whole at for a resume, 0 where
        that is everywhere: past a rebuilt boundary
        (`OffloadJointRecord.state_floor`), no checkpoint is cut or kept
        below it (`checkpoint_cut`, `checkpointers_at`)."""
        return seq.offload_joint.state_floor

    def checkpoint_cut(
        self, seq: Sequence, start: int, end: int, *, record: bool = True
    ) -> int:
        """Earliest ladder position in `(start, end]`, or 0 if there is none.

        What a prefill chunk is cut at so its forward lands exactly on a rung.
        The counterpart of `checkpointers_at`, which decides what a forward
        ending there keeps: the two have to agree position for position, so the
        grid arithmetic lives here rather than at the scheduler's call site.

        Earliest, not latest, because a prompt can now want two positions and
        the chunk loop reaches the second one only by being handed the first.
        Within the grid a later rung still dominates an earlier one — one class,
        one resume point, take the rightmost — so the grid collapses to a single
        candidate before the choice is made. The prompt-end anchor is the
        exception that forces the loop: it does not dominate the rung and the
        rung does not dominate it. See `_record_checkpoint_end`.

        0 once every class that applies reads its checkpoints midstep. The cut
        exists only to put a forward's *end* on a rung, and a readable class
        does not need the end — `midstep_positions` hands it the same positions
        to snapshot inside a full-length chunk. Every, not any: one unreadable
        class still needs the forward to land there, and the readable ones lose
        nothing by being handed a position they would have taken anyway.

        PAGE scratch exhaustion is settled later, after admission, by
        `plan_midstep`: it can return an anchor cut backed by the runtime slot.

        This gate and the one in `checkpointers_at` are a pair and change
        together. Suppressing the cut alone leaves `checkpointers_at` refusing
        every off-grid position it is then handed — zero checkpoints kept, no
        error, no warning, and a hit rate that quietly collapses. Their
        `state_floor` too: a cut may land on it, never below.
        """
        forward_start = start
        start = max(start, self.state_floor(seq) - 1)
        applicable = [c for c in self.state_caches if c.applies(seq)]
        if all(c.readable_midstep for c in applicable):
            return 0
        rung = 0
        if limit := self.checkpoint_limit(seq):
            # `limit` is itself a multiple of the interval, so a chunk cut at
            # it needs no special case.
            rung = min(end, limit)
            rung -= rung % self.state_checkpoint_interval_tokens
        # A demand is capped by neither the grid nor `limit`. `limit` is the
        # last position on the *grid* that leaves the widest class its room; a
        # demand carries that room by construction, so it may sit to the right
        # of the last rung — or, on a prompt too short for the grid to place a
        # rung at all, be the only position either side has.
        demand = seq.checkpoint_demand_pos
        # The prompt-end anchor sits outside the grid for the same reason and
        # on the same terms — see `_record_checkpoint_end`, which applies the
        # `successor_room` test that makes it keepable.
        anchor = seq.checkpoint_end_pos
        if self._late_anchor_covers(seq, anchor, forward_start, end):
            # Filed from this forward's end (`_late_anchor`): no cut, so the
            # prompt's tail runs in the same forward.
            anchor = 0
        # The earliest candidate strictly inside the chunk. Taking the latest
        # instead is what a single-position ladder could afford and this one
        # cannot: with the anchor at 36 and a rung at 32, `max` cuts at 36 and
        # the forward never ends at 32, so the rung is not merely deferred —
        # it is never kept at all. A class the anchor is out of reach for then
        # loses the rung it used to resume from, permanently, and the demand
        # that fires in its place loses the same comparison on every following
        # request: reuse falls to zero and stays there while the demand counter
        # climbs. Pinned by
        # `test_reuse_another_class_declines_is_not_charged_to_the_ladder`.
        candidates = [p for p in (rung, demand, anchor) if p and start < p <= end]
        if not candidates:
            return 0
        target = min(candidates)
        # Beating the grid means an off-grid position chose this cut and the
        # grid would not have. `target < end` is the other half: at `end` the
        # chunk is not shortened and the cut cost nothing, and counting those
        # made the funnel report cuts that never happened — which is the one
        # number meant to expose a shape that pays per request and never
        # converges.
        #
        # Attributed to whichever off-grid position actually chose `target`:
        # the anchor fires on nearly every prompt, so folding its cuts into
        # `chunks_cut_for_demand` would swamp the convergence signal that
        # counter exists to expose. The demand is checked first because when
        # the two coincide it is the demand that evidenced the position.
        if record and target != rung and target < end:
            if target == demand:
                self.chunks_cut_for_demand += 1
            else:
                self.chunks_cut_for_end += 1
        return target

    def checkpoint_funnel(self) -> dict[str, int]:
        """Every stage a wanted checkpoint passes through, in order.

        Assembled here because the stages live in two objects — the ladder
        decides what to ask for, the pool decides what survives — and a reader
        needs them side by side to tell which stage lost it.
        Pool-level fates are collected via ``state_checkpoint_fates()`` so that
        a second state class is automatically included — calling
        ``self.state.checkpoint_fates()`` directly would miss it.
        """
        return {
            "demands_recorded": self.demands_recorded,
            "demands_declined_no_room": self.demands_declined_no_room,
            "demands_dropped_at_grid_hit": self.demands_dropped_at_grid_hit,
            "chunks_cut_for_demand": self.chunks_cut_for_demand,
            "chunks_cut_for_end": self.chunks_cut_for_end,
            "midstep_positions_unreadable": self.midstep_positions_unreadable,
            "joint_boundaries": self.joint_boundaries,
            "state_hbm": self.state_hbm_boundaries,
            "state_tier": self.state_tier_boundaries,
            "state_rebuilt": self.state_rebuilt_boundaries,
            "state_gate_lost_boundary": self.state_gate_lost_boundary,
            "orphan_load_slots_reclaimed": self._orphan_load_slots_reclaimed,
            "state_slots_released_early": self.state_slots_released_early,
        } | self.state_checkpoint_fates()

    def pool_pressure(self) -> dict[str, int]:
        """Both pools' eviction counts and occupancy, side by side.

        The pair is the point. A hit rate says reuse was lost but not which
        pool lost it, and the two are sized against each other out of one
        budget (`plan_pools`) — so the actionable reading is always a
        comparison: paged evicting while state sits mostly vacant means the
        split is wrong, both evicting means the budget is.

        The fates come from `state_checkpoint_fates()`, the aggregator, not
        from `self.state` and not from a single `_state_checkpoint_cache`.
        Under PAGE `self.state` is built with `StateTransfer.none()` and never
        sees a `checkpoint()`, so reading it here printed four zeros for the
        life of the server; and reading `_state_checkpoint_cache` alone omits
        any second state class the aggregator folds in. Either way the number
        disagreed with the `checkpoint_funnel` line -- which already goes
        through the aggregator -- and two outputs with the same metric names
        disagreeing is how a tuning session concludes checkpointing never
        fires. Occupancy stays on `self.state`: that is the slot pool either
        way, and the coordinator has none.
        """
        # `state_checkpoint_fates()`, matching `checkpoint_funnel`: it sums
        # every state class, so a build with a second class is not silently
        # undercounted here while the funnel line reports the full total.
        # `occupancy()` stays on the pool, which is the thing that has slots.
        return (
            self.kv.eviction_stats()
            | self.state.occupancy()
            | self.state_checkpoint_fates()
        )

    def checkpointers_at(
        self,
        seq: Sequence,
        pos: int,
        next_forward_tokens: int | None = None,
        aimed: bool = True,
        snapshot_step: int = -1,
    ) -> list[StateCache]:
        """State classes that should keep a checkpoint at `pos`, in class order.

        A ladder of resume points, one every `state_checkpoint_interval_tokens`
        of context, shared by every class. Keeping one is capacity-neutral for a
        rolling class (the slot handed away is replaced from the free list) and
        capacity-bounded for an immutable one (an LRU-capped pin), but either
        way it costs the *keeper* an extra forward — its prompt gets cut at the
        rung — so the interval is what keeps that cost amortized instead of
        per-request.

        `next_forward_tokens` is how many tokens the forward right after this
        one carries, and is what each class's `successor_room` is compared
        against. Unset means the prompt's remainder, the prefill answer; decode
        passes 1 or 0. Everything else follows from that one number — a class
        needing a long hand-over (V4's ring, 131) simply never qualifies
        mid-generation, one that hands nothing over (a retaining SWA pool, 0)
        always does, one that cannot keep a checkpoint at all (`inf`) never
        does, and a request stopping on this step passes 0 and keeps nothing
        that nothing will ever resume from. A decode boundary (`snapshot_step`
        >= 0) is kept only by a class whose `decode_keep` is not `KEEP_NONE`.

        Nothing below `state_floor`: there a resume would read rows the prefill
        from a rebuilt boundary has not written.

        The position must be exact. A checkpoint holds state as of the forward's
        last token, so a forward that overshoots a rung is ahead of the hash it
        would be filed under; the scheduler cuts prefill chunks to land here,
        and a path that doesn't simply keeps nothing.

        On top of the grid sit two rungs of this seq's own.
        `checkpoint_demand_pos` is a boundary this seq was denied for want of a
        checkpoint (`_record_checkpoint_demand`); `checkpoint_end_pos` is this
        prompt's own end, which is the position agentic traffic actually resumes
        at (see `_record_checkpoint_end`). Both
        are admitted on the same terms: off the grid, and still subject to the
        `successor_room` test below — which `_record_checkpoint_end` pre-checks,
        so the cut and the keep cannot disagree. `checkpoint_cut` reads the same
        two fields, so the cut and the keep cannot drift apart.

        `aimed` says whether the caller could place the forward's end. Prefill
        can — `checkpoint_cut` shortens the chunk — so it is held to the exact
        grid and the two agree position for position. A speculative decode step
        cannot: it commits `1 + accepted`, so it steps over most rungs, and
        holding it to the grid made a decode checkpoint a one-in-`toks/fwd`
        chance. Bounding the drafts would land it there, at the price of
        throwing away speculation and under-reporting the acceptance rate,
        which counts drafts offered as `mtp_k` regardless.

        Nothing needs that price. The grid exists to space checkpoints out, and
        a step that lands on any hash-block boundary far enough past the last
        one serves the purpose exactly as well — the position only has to be
        *findable*, and a resumer finds it by hash, never by arithmetic. So an
        unaimed caller is held to the spacing rather than the grid.

        What that buys scales with how many boundaries a rung spans. A step
        lands on any given boundary with probability `1 / toks_per_forward`, so
        the chance of keeping a checkpoint per rung is
        `1 - (1 - 1/toks_per_forward) ** (interval / hash_block_size)`: at
        DeepSeek-V4's 256-token block and 4.3 tokens a forward, 23% when the
        interval is one block and effectively certain at the 8192 default. The
        two rules coincide exactly when the interval *is* the block, which is
        also the finest grid V4 admits — so a test at that setting measures
        nothing, and `demand_config` exists to avoid it.

        The demand rung is absent from that branch by construction, not by
        omission: a demand is at most the prompt's own hit ceiling, and every
        unaimed position is at or past the end of the prompt, so generation
        cannot reach one. `checkpoint_end_pos` is absent for a near-identical
        reason: it is the prompt's end stepped back to the grid, and an unaimed
        position at or past the prompt end is past it too.
        """
        interval = self.state_checkpoint_interval_tokens
        if interval == 0 or pos <= 0 or pos < self.state_floor(seq):
            return []
        # -1: no grid, so `pos % interval` has nothing to say and asking it
        # would be a ZeroDivisionError's less honest cousin — -1 divides
        # everything, admitting every position as a rung. The demand and the
        # anchor are then the only two placements, which is the whole point.
        on_grid = interval > 0 and not pos % interval
        if aimed:
            if (
                not on_grid
                and pos != seq.checkpoint_demand_pos
                and pos != seq.checkpoint_end_pos
            ):
                return []
        elif interval < 0:
            # Decode-side spacing has no grid to fall back on either. The two
            # aimed placements are both prompt positions, so nothing here is
            # reachable and generation keeps no checkpoints under -1.
            return []
        elif (
            # A finishing step: the slot is freed, and a stop may have cut the
            # end inside the window `snapshot_step` names.
            next_forward_tokens == 0
            or pos % self.hash_block_size
            or pos - seq.last_checkpoint_pos < interval
        ):
            return []
        if next_forward_tokens is None:
            next_forward_tokens = seq.num_prompt_tokens - pos
        return [
            c
            for c in self.state_caches
            # A readable class checkpoints its prompt through
            # `plan_midstep`/`commit_midstep` instead, so keeping it here as
            # well would keep the same boundary twice. Both halves of that are
            # damage: two slots spent on one hash, the loser orphaned free but
            # unindexed — and, under `fork`, the seq hands its live slot away
            # and takes a fresh one, binding the next forward to refill a
            # replacement it had no reason to need.
            #
            # Only on the aimed path. Midstep positions are all prompt
            # positions, so generation is where `aimed=False` puts every class
            # back on this one. PAGE also uses this path when `plan_midstep`
            # cut at an anchor without a scratch reservation.
            if (
                not (aimed and c.readable_midstep)
                or (
                    c is self.paged_state_checkpoints
                    and pos == seq.midstep_anchor_pos
                    and not any(p == pos for _s, p, _h in seq.midstep_reservations)
                )
            )
            and c.applies(seq)
            and next_forward_tokens >= c.successor_room
            and (snapshot_step < 0 or c.decode_keep != KEEP_NONE)
        ]

    def publish_loaded_prefix(
        self,
        seq: Sequence,
        start_token: int,
        end_token: int,
    ) -> int:
        """Publish a successfully loaded offload prefix into the GPU cache index.

        LMCache restores KV directly into already allocated physical blocks, so
        those blocks do not pass through ``hash_blocks()``. Without explicitly
        publishing them here, the current request can consume the restored KV,
        but later requests cannot discover it through ``can_allocate()`` and
        repeatedly load the same prefix from CPU.

        Only complete, hash-block-aligned loaded blocks are published. Existing
        canonical mappings win: concurrent requests may load the same prefix
        into different physical blocks, and replacing the canonical mapping
        would make its eventual eviction remove the wrong cache entry.
        """
        if not self.enable_prefix_caching:
            return 0

        start_token = max(0, int(start_token))
        end_token = min(int(end_token), int(seq.num_prompt_tokens))
        if end_token <= start_token:
            return 0
        hbs = self._hash_block_size()
        if start_token % hbs != 0:
            logger.warning(
                "Cannot publish offload prefix with unaligned start: "
                "seq=%s start=%d hash_block_size=%d",
                seq.id,
                start_token,
                hbs,
            )
            return 0

        start_block = start_token // hbs
        end_block = end_token // hbs
        if end_block <= start_block:
            return 0
        if end_block > len(seq.block_table):
            logger.warning(
                "Cannot publish offload prefix beyond block table: "
                "seq=%s end_block=%d blocks=%d",
                seq.id,
                end_block,
                len(seq.block_table),
            )
            return 0

        parent_hash = self._chain_parent_hash(seq, start_block)
        if parent_hash is None:
            return 0

        indexed_tokens = 0
        log = self._event_log
        # The BlockStored the blocks indexed in a row join, as `hash_blocks`
        # reports a forward's as one run: a load indexes a thousand blocks at
        # a time, and an event for each, its tokens boxed into a list, more
        # than doubled what the load costs the scheduler thread. A block
        # already indexed reports nothing, and the next one starts a run.
        run: BlockStored | None = None
        # Blocks the seq's prompt chain covers are named from it, as in
        # `hash_blocks`; only the rest are hashed. Check the first block alone
        # so a conflict there costs at most one hash, then batches bound the
        # speculative hashes and temporary buffers on long loads. A batch
        # boundary does not break the event run or reset the parent hash.
        known = self._known_chain(seq, start_block, parent_hash)
        stop = start_block
        for i in range(start_block, end_block):
            if i == stop:
                first = i
                stop = min(
                    end_block,
                    i + (1 if i == start_block else _LOADED_PREFIX_HASH_BATCH),
                )
                hashes, tokens = self._hash_run(seq, i, stop, parent_hash, known)
            block_hash = hashes[i - first]
            token_bytes = tokens[i - first]
            block_id = seq.block_table[i]
            block = self.kv.block(block_id)
            canonical_id = self.kv.lookup(block_hash)

            if block.hash not in (-1, block_hash):
                logger.warning(
                    "Refusing to overwrite indexed block during offload "
                    "promotion: seq=%s block=%d",
                    seq.id,
                    block_id,
                )
                break

            if canonical_id != -1:
                canonical = self.kv.block(canonical_id)
                if canonical.token_bytes != token_bytes:
                    logger.warning(
                        "Hash collision while publishing offload prefix: "
                        "seq=%s block=%d canonical=%d",
                        seq.id,
                        block_id,
                        canonical_id,
                    )
                    break
                # Keep the canonical index entry, but annotate this request's
                # duplicate physical block as well: `hash_blocks()` needs the
                # final loaded block's hash as the parent when it publishes the
                # newly computed suffix. Annotating without indexing is what
                # separates `Block.update` from `BlockPool.publish` here, and it
                # is safe because `_unindex` only drops an entry that still
                # points at the block being reused.
                block.update(block_hash, token_bytes)
                run = None
            else:
                self.kv.publish(block_id, block_hash, token_bytes)
                if log is not None:
                    if run is not None and log[-1] is run:
                        run.block_hashes.append(block_hash)
                        run.token_ids.frombytes(token_bytes)
                        if run.extra_keys is not None:
                            run.extra_keys.append(run.extra_keys[0])
                    else:
                        run = _make_block_stored(
                            [block_hash],
                            # Keep event tokens separate from the prompt.
                            self._hash_block_tokens(seq, i),
                            parent_hash if parent_hash != -1 else None,
                            hbs,
                            token_offset=i * hbs,
                            cache_seed=seq.cache_seed,
                        )
                        log.append(run)

            indexed_tokens += hbs
            parent_hash = block_hash

        return indexed_tokens

    def register_received_prefix(self, seq: Sequence) -> int:
        """Hash received prompt blocks into the prefix cache so subsequent
        turns can match them locally and transfer only the delta.

        Under DCP, one block-table entry represents ``dcp_world_size`` physical
        blocks and therefore ``hash_block_size`` global tokens. Hashing at the
        physical ``block_size`` would attach several incompatible token ranges
        to the same virtual block.

        Blocks before ``num_cached_tokens`` are already indexed locally; only
        the received suffix needs registration. The trailing partial hash block
        remains unpublished, matching ``hash_blocks``.

        Returns the number of complete received suffix blocks processed for
        this sequence. This includes blocks annotated from an existing canonical
        hash, so it is neither the total number of hashed prompt blocks nor
        necessarily the number of newly inserted hash-index entries.
        """
        if not self.enable_prefix_caching:
            return 0

        hbs = self._hash_block_size()
        num_full = seq.num_prompt_tokens // hbs
        num_full = min(num_full, len(seq.block_table))
        start = min(seq.num_cached_tokens // hbs, num_full)
        h = self._chain_parent_hash(seq, start)
        if h is None:
            return 0

        hashes, tokens = self._hash_run(seq, start, num_full, h)
        for i, h, token_bytes in zip(range(start, num_full), hashes, tokens):
            block_id = seq.block_table[i]
            block = self.kv.block(block_id)
            indexed_block_id = self.kv.lookup(h)
            if indexed_block_id == -1:
                self.kv.publish(block_id, h, token_bytes)
            else:
                indexed_block = self.kv.block(indexed_block_id)
                if indexed_block.token_bytes != token_bytes:
                    raise RuntimeError(
                        "Hash collision while registering received prefix: "
                        f"seq={seq.id} block={block_id} indexed={indexed_block_id}"
                    )
                block.update(h, token_bytes)

        seq.num_hashed_tokens = max(seq.num_hashed_tokens, num_full * hbs)
        # The decode consumer has no local prefill postprocess to publish these
        # prompt blocks. Mark that one-shot work complete so its first decode
        # output does not publish the same physical blocks again.
        seq.prefix_hashes_published = True
        return num_full - start

    def deallocate_partial(
        self,
        seq: Sequence,
        protected_block_ids: frozenset[int],
        *,
        per_request_state_safe: bool = False,
    ) -> None:
        """Deallocate `seq` now, except block IDs a pending offload save reads.

        Used by the offload early-block-release path (see
        `DenseOffloadScheduler.protected_block_ids`) instead of deferring the
        whole request behind `deferred_free_blocks`: everything in
        `seq.block_table` that is *not* in `protected_block_ids` -- decode
        blocks, an unaligned prompt tail, already-saved ranges, or any other
        block the in-flight save never reads -- is returned to `BlockPool`
        immediately, same as `deallocate`. `protected_block_ids` must already
        be frozen by the caller (from the connector's exact block-range for the
        in-flight `SaveOperationId`) before this clears `seq.block_table`.

        Each protected block is first ``claim``ed for the save lease, then the
        request is deallocated normally. This makes ownership explicit: shared
        prefix blocks retain their other owners, while the save owns exactly
        one refcount share until ``free_leased_blocks`` releases it.

        Per-request recurrent state is fail-closed: its active slots may be
        released here only when the connector explicitly confirms that every
        state source needed after request teardown has an independent lease.
        """
        if seq.has_per_req_cache and not per_request_state_safe:
            raise RuntimeError(
                "partial PAGE deallocation is unsupported for per-request "
                "state without an explicit connector safety capability"
            )
        table = set(seq.block_table)
        unknown = set(protected_block_ids) - table
        if unknown:
            raise ValueError(
                f"cannot lease blocks not owned by seq {seq.id}: {sorted(unknown)}"
            )
        for block_id in protected_block_ids:
            self.kv.claim(block_id)
        self.deallocate(seq)

    def acquire_offload_prefix(
        self,
        seq: Sequence,
        start_tokens: int,
        end_tokens: int,
    ) -> tuple[list[int], int, tuple[int, ...]]:
        """Claim the still-resident contiguous prefix used by a late save.

        A finished request no longer owns its old physical block table. Each
        block is therefore resolved again through the content hash index and
        token-checked before it is claimed. The scan stops at the first gap so
        the returned range can never describe a cache object with a hole.
        """
        hbs = self._hash_block_size()
        if (
            start_tokens < 0
            or end_tokens < start_tokens
            or start_tokens % hbs
            or end_tokens % hbs
        ):
            raise ValueError(
                f"offload source range [{start_tokens}, {end_tokens}) must "
                f"align to hash block size {hbs}"
            )
        end_block = end_tokens // hbs
        start_block = start_tokens // hbs
        block_ids = [-1] * end_block
        claimed: list[int] = []
        parent_hash = seq.cache_seed
        available_end = start_tokens
        # Hybrid KV layout: the tail window an offload save carries reaches back from its boundary, below the range being saved (an earlier save
        # took those blocks), and its SWA pages are found through the blocks' ids. Those blocks are resolved the same way, token-checked and NOT
        # claimed (the save reads the window from the SWA pages it pins, not from these blocks); without them a finished request's tail was
        # never found and the conversation's next turn could not resume from the host.
        window_from = (
            max(0, start_block - self.swa.back_blocks - TAIL_SLACK)
            if self.swa is not None
            else start_block
        )
        for index in range(end_block):
            token_ids = self._hash_block_tokens(seq, index)
            block_hash = self.compute_hash(token_ids, parent_hash)
            parent_hash = block_hash
            if index < start_block:
                if index >= window_from:
                    below = self.kv.lookup(block_hash)
                    if below >= 0:
                        blk = self.kv.block(below)
                        if blk.hash == block_hash and blk.token_ids == token_ids:
                            block_ids[index] = below
                continue
            block_id = self.kv.lookup(block_hash)
            if block_id < 0:
                break
            block = self.kv.block(block_id)
            if block.hash != block_hash or block.token_bytes != token_ids.tobytes():
                break
            self.kv.claim(block_id)
            claimed.append(block_id)
            block_ids[index] = block_id
            available_end = (index + 1) * hbs
        # The caller may have to trim a partial LMCache chunk from the tail.
        # Preserve token order until that trim is complete; a set is suitable
        # only after the exact ordered prefix has been selected.
        return block_ids, available_end, tuple(claimed)

    def free_leased_blocks(self, block_ids) -> None:
        """Return block IDs a `deallocate_partial` lease held back, to the pool.

        Called once the offload connector reports the exact save generation
        that read `block_ids` as source-safe (`take_source_safe_releases`) or
        reclaims it after a stall (`reclaim_stale_leases`). Idempotent only in
        the sense that the connector guarantees each block ID is surfaced by
        exactly one of `take_source_safe_releases` / `reclaim_stale_leases` for
        one lease -- calling this twice for the same ID double-frees the block,
        same as calling `BlockPool.free` twice would.
        """
        self.kv.free_many(block_ids)

    def _swa_gated_hit(
        self,
        seq: Sequence,
        ids: list[int],
        hit: int,
        block_hashes: list[int],
        *,
        state_gated: bool = True,
    ) -> int:
        """`hit` (already settled by `_gated_hit`) lowered to the rightmost boundary whose trailing window of sliding-layer pages is resident.

        The SWA pool is not one of `state_caches`: it answers from pages that are still resident, for the block ids of this hit. With a state
        class (Muse Spark's draft ring) the two cannot be applied in series for the reason `_gated_hit` gives, so the pair runs to a fixpoint:
        the state classes are asked again at the window's boundary, and the window again at theirs, until neither lowers it. Every answer is
        <= its input, so this terminates; 0 is absorbing.
        """
        swa = self.swa
        while True:
            gated = swa.gate(ids, hit, block_hashes)
            if gated == hit or not (
                state_gated and any(c.applies(seq) for c in self.state_caches)
            ):
                return gated
            hit = self._gated_hit(seq, gated, block_hashes)
            if hit == gated or hit == 0:
                return hit

    def swa_published_blocks(self, seq: Sequence) -> int:
        """Leading blocks of `seq` indexed under a content hash (what a later prefix hit can reach)."""
        n = 0
        block = self.kv.block
        for block_id in seq.block_table:
            if block(block_id).hash == -1:
                break
            n += 1
        return n

    def _swa_prompt_blocks(self, seq: Sequence) -> int:
        """Blocks of `seq`'s prompt that the SWA pool keeps a window behind while the request decodes and retains when it finishes: where the
        conversation's next turn resumes.

        The end of the prompt, but where a state class checkpoints the prompt it does so at the prompt-end anchor (`_record_checkpoint_end`),
        which sits a block short of a prompt that ends on a block (and a chunk short of it where a joint load from a tier resumes). A hit
        needs the state and the window at one boundary, so the window is kept for the anchor: without it the state's checkpoint has no
        window beside it once the pool has given the window's pages up, and the hit is lost.
        """
        end = seq.num_prompt_tokens // self.block_size
        if seq.has_per_req_cache:
            anchor = seq.checkpoint_end_pos // self.block_size
            if 0 < anchor < end:
                return anchor
        return end

    def swa_prepare(self, items) -> tuple | None:
        """`[(seq, start, end)]` of one step -> the runner's swa_map entries (ids, pages); None without the hybrid layout."""
        if self.swa is None:
            return None
        pairs: list = []
        for seq, start, end in items:
            pairs += self.swa.prepare_step(
                seq.id,
                seq.block_table,
                start,
                end,
                prompt_blocks=self._swa_prompt_blocks(seq),
            )
        return pack_assign(pairs)

    def _swa_window_keep(self, seq: Sequence, prompt_blocks: int):
        """`keep(boundary blocks, hash)` for `SwaWindowManager.finish`: whether the window behind that boundary is worth a checkpoint.

        Two questions.  Can the hit be resumed there?  A request with per-request state (the draft ring) is resumed only where the state has a
        checkpoint: the one at its prompt's end (the anchor), and wherever else the state class filed one; a window nobody has a state for
        would never be taken.  And is it worth the units?  The window's image takes `units_per_checkpoint` of the paged pool, which is that
        many blocks of history the prefix cache cannot hold; what it buys is the prompt the next turn skips, so a boundary too shallow for
        the image's own capacity, by a multiple that grows with the pool's share the images already take, is refused
        (`SwaWindowCheckpoints.admit`); an image already held or on its way is only refreshed.
        """
        ckpt = self.swa_checkpoints
        ring = self.paged_state_checkpoints if seq.has_per_req_cache else None
        hbs = self.hash_block_size

        def keep(k: int, h: int) -> bool:
            if ckpt.store.contains_or_pending(h):
                return True
            if (
                ring is not None
                and k != prompt_blocks
                and not ring.store.contains_or_pending(h)
            ):
                return False
            return ckpt.admit(k * hbs, hbs)

        return keep

    def deallocate(self, seq: Sequence):
        if self.swa is not None:
            table = seq.block_table
            prompt_blocks = self._swa_prompt_blocks(seq)
            if self.swa_checkpoints is None:
                self.swa.finish(
                    seq.id, table, self.swa_published_blocks(seq), prompt_blocks
                )
            else:
                block = self.kv.block
                filed = self.swa.finish(
                    seq.id,
                    table,
                    self.swa_published_blocks(seq),
                    prompt_blocks,
                    lambda i: block(table[i]).hash,
                    keep=self._swa_window_keep(seq, prompt_blocks),
                )
                if filed and self.swa_tail_hook is not None:
                    try:
                        self.swa_tail_hook(seq, filed)
                    except (
                        Exception
                    ):  # the tier's tail is lost for this request; the request's blocks must still be freed
                        logger.exception(
                            "[SWA-HYBRID] the tail hook failed for %s", seq.id
                        )
        self.kv.free_many(reversed(seq.block_table))
        seq.num_cached_tokens = 0
        # The block table is gone, so nothing of this seq is hashed any more.
        # Covers preemption too, which frees through here and re-prefills.
        seq.num_hashed_tokens = 0
        seq.replay = None
        seq.replays_hit = seq.replay_kv_load = False
        # Likewise the demand: it describes one admission against one cache
        # state, and a re-admitted seq gets a fresh answer from `can_allocate`
        # — including a fresh place in each funnel counter.
        seq.checkpoint_demand_pos = 0
        seq.checkpoint_demand_counted = False
        seq.checkpoint_demand_declined = False
        seq.checkpoint_demand_dropped = False
        # The anchor is derived from `num_prompt_tokens` alone, so it would
        # still be correct on re-admission — but `_record_checkpoint_end` runs
        # unconditionally in `can_allocate`, and leaving a stale value here
        # would let a seq that never reaches that path keep a position nothing
        # re-validated against the current `state_caches`.
        seq.checkpoint_end_pos = 0
        seq.last_checkpoint_pos = 0
        seq.scheduled_checkpoint_pos = 0
        # State first: `cancel_midstep` reads the block table.
        self._release_request_state(seq)
        del seq.block_table[:]  # main's `array("i")` has no `.clear()`
        seq.offload_joint.load_hash = -1
        seq.offload_joint.reset_joint()

    def _release_request_state(self, seq: Sequence) -> None:
        """Hand back everything `seq` holds of per-request state: pending
        checkpoint intents, midstep reservations and its state slots. Safe to
        repeat -- a seq that no longer holds a slot has nothing left to give.
        Reads the block table (`cancel_midstep`), so it runs before the table
        is cleared."""
        # An uncommitted checkpoint describes state in a slot that is about to
        # go back on the free list, so the intent dies with it.
        if self.paged_state_checkpoints is not None:
            self.paged_state_checkpoints.forget_pending(seq)
            resumed, stored = self.paged_state_checkpoints.rerank_checkpoints(seq)
            if self.state_offload is not None:
                self.state_offload.on_release(
                    seq.id,
                    resumed,
                    stored,
                    self.paged_state_checkpoints.restored_more_than_once,
                    functools.partial(self.full_prompt_chain, seq),
                )
        # A midstep reservation is the same intent one step earlier: a slot
        # held for a forward that is now not going to run. Handed back vacant —
        # publishing it would file a hash over bytes nobody wrote. Before the
        # block table is cleared, because a preempted seq re-prefills through
        # `can_allocate` and would otherwise re-plan on top of a live list.
        self.cancel_midstep(seq)
        if seq.has_per_req_cache and seq.state_slots:
            # Every slot the seq held — the committed one and its speculation
            # scratch, which is this request's alone and has no meaning to the
            # next one. A checkpoint it took is already back on the free list
            # under the state index; the source it was going to fork off is
            # dropped here rather than left to `release_state_pins`, because the
            # forward that owed the read is not going to happen and the slot
            # should not sit out a pass for a reader that no longer exists.
            # Unless a state load is in flight into the committed slot -- a
            # worker is writing it, so handing it back now would give the next
            # request a buffer someone else is filling, with `has_initial_state`
            # already true over it. Held until `settle_state_load`, which always
            # comes: the worker reports every load either way. The rollback
            # scratch is nobody's destination and goes back regardless.
            if seq.offload_joint.load_hash != -1 and self.state_offload is not None:
                self._orphan_load_slots.setdefault(seq.id, []).append(
                    (seq.state_slot, monotonic())
                )
                # Abandoned, not failed: an abort says nothing about the bytes,
                # and forgetting the hash would cost the next request over this
                # prefix a full recompute.
                self.state_offload.abandon_load(seq.id)
                # Drop any not-yet-taken load queued for this request, exactly as
                # `cancel_state_load` does (finding #3). Without this, a requeued
                # or preempted admission leaves its entry in `_state_loads`, and
                # `_publish_state_loads` later hands the connector a load for a
                # request no longer in `metadata.requests` -- the tier writes into
                # a released or orphaned slot, and the completion can settle this
                # request's NEXT-generation park, attributing a state restore to
                # the wrong generation silently. A no-op once the load was taken
                # (in flight): the entry is already gone and the orphan-slot path
                # above holds the slot until `settle_state_load`.
                self._state_loads = [e for e in self._state_loads if e[0] != seq.id]
                self.state.release_many(seq.state_slots[1:])
            else:
                self.state.release_many(seq.state_slots)
            # No next forward will read a pending fork source after deallocation.
            self.state.drop_reader(seq.state_fork_src)
            seq.state_slots = []
            seq.state_fork_src = -1

    def deallocate_state(self, seq: Sequence) -> bool:
        """Give back a finished seq's per-request state now, keeping its blocks.

        For a request parked in `deferred_free_blocks` behind an offload save
        whose state sources are the checkpoint coordinator's, never the seq's
        own slot (`can_partially_deallocate_state`): the save reads the KV
        blocks, which stay, while the slot goes back to the pool instead of
        waiting out a save queue that can be as long as the backend is slow.
        `deallocate` later finds no slot and frees the blocks as usual.

        False -- nothing released, ask again -- while a checkpoint of this seq
        is yet to be drained into a batch (its copy reads the slot there), or
        while a state load may still be writing the slot.
        """
        if not seq.has_per_req_cache or not seq.state_slots:
            return False
        if seq.offload_joint.load_hash != -1:
            return False
        coordinator = self.paged_state_checkpoints
        if coordinator is None or coordinator.has_pending(seq):
            return False
        self._release_request_state(seq)
        self.state_slots_released_early += 1
        return True

    def _release_live_or_transfer_slots(self, slots) -> None:
        """Hand back live slots to the pool, transfer slots to their own list."""
        for slot in slots or ():
            if slot >= self.num_state_slots:
                self._free_transfer_slots.append(slot)
            elif slot >= 0:
                self.state.release(slot)

    def move_state_to_transfer_slot(self, seq: Sequence) -> tuple[int, int] | None:
        """Re-home a finished P/D request's state in a transfer slot.

        Returns ``(src, dst)``: the caller must copy slot ``src`` into ``dst``
        before the next forward, which may reuse ``src``. None when every
        transfer slot is taken: the request keeps its live slot.
        """
        if not self._free_transfer_slots:
            self.transfer_slots_full += 1
            return None
        src = seq.state_slot
        dst = self._free_transfer_slots.popleft()
        self.state.release_many(seq.state_slots)
        seq.state_slots = [dst]
        self.transfer_slot_moves += 1
        return src, dst

    def transfer_slot_occupancy(self) -> dict[str, int]:
        """Transfer slots in use and in total, and the moves made or missed."""
        total = self.num_state_transfer_slots
        return {
            "transfer_slots_total": total,
            "transfer_slots_used": total - len(self._free_transfer_slots),
            "transfer_slot_moves": self.transfer_slot_moves,
            "transfer_slots_full": self.transfer_slots_full,
        }

    def append_blocks_needed(
        self, seq: Sequence, num_new_tokens: int = 1, lookahead: int = 0
    ) -> int:
        """Free pages needed by the decode admission check, before allocating."""
        seq_len = len(seq)
        current_blocks = len(seq.block_table)
        ebs = self._effective_block_size()
        reach = seq_len + max(num_new_tokens, lookahead)
        needed_blocks = (reach + ebs - 1) // ebs
        new_blocks_needed = max(0, needed_blocks - current_blocks)
        return new_blocks_needed

    def can_append(
        self, seq: Sequence, num_new_tokens: int = 1, lookahead: int = 0
    ) -> bool:
        """Whether the pool can back what `may_append` takes for this step:
        `_has_page_units(append_blocks_needed(...))`, inline (asked per running
        sequence per step)."""
        needed = self.append_blocks_needed(seq, num_new_tokens, lookahead)
        if self.paged_state_checkpoints is None:
            if self.swa_checkpoints is not None:
                return self.swa_checkpoints.has_available_units(needed)
            return self.kv.has_free(needed)
        return self.paged_state_checkpoints.has_available_units(needed)

    def may_append(self, seq: Sequence, num_new_tokens: int = 1, lookahead: int = 0):
        """Allocate every block this step's KV writes land in.

        The target writes up to `len(seq) - 1`; the draft round writes
        `lookahead` positions past that (`draft_kv_lookahead`). Checking that
        the pool has room (`can_append`) is not
        the same as allocating it: a
        position past the last allocated block reads block id 0 from the zeroed
        block-table tail, overwriting the padding block or unrelated live KV.
        """
        # Note: in disaggregated (P/D) mode the scheduler skips the
        # `num_new_tokens` half on the first decode step after remote prefill,
        # because those blocks were already allocated during the KV transfer.
        block_table = seq.block_table
        seq_len = len(seq)
        # Check if we need to allocate a new block
        # When len(seq) % block_size == 1, we need a new block for the next token
        # When block_size == 1, every token needs a new block
        ebs = self._effective_block_size()
        needed_blocks = 0
        if 0 < seq_len % ebs <= num_new_tokens or ebs == 1:
            needed_blocks = (seq_len + ebs - 1) // ebs
        if lookahead:
            needed_blocks = max(needed_blocks, (seq_len + lookahead + ebs - 1) // ebs)
        if len(block_table) < needed_blocks:
            # Decode-generated blocks: token not finalized yet (depends on
            # sampling / speculative verification), so we cannot compute a
            # correct hash here.  Just allocate the block without hashing.
            self._extend_table(block_table, needed_blocks)

    def _extend_table(self, table, length: int) -> None:
        """Append fresh blocks to `table` until it holds `length`."""
        for _ in range(len(table), length):
            table.append(self._fresh_block())

    def draft_writes_allocated(self, seq: Sequence) -> bool:
        """Whether `seq`'s blocks reach the end of this forward's draft round.

        `len(seq) + draft_lookahead` positions, the bound `draft_kv_lookahead`
        derives. The scheduler checks it on every sequence it schedules.
        """
        ebs = self._effective_block_size()
        reach = len(seq) + self.draft_lookahead
        return len(seq.block_table) * ebs >= reach

    # ---------------- KV event API ---------------- #

    def take_events(self) -> list[KVCacheEvent]:
        """Drain and return events accumulated since the last call."""
        if self._event_log is None or not self._event_log:
            return []
        self._event_log, events = [], self._event_log
        return events

    def clear_cache(self) -> None:
        """Drop every prefix-cache entry. Used by `/reset_prefix_cache`-style
        admin APIs. Does NOT touch blocks currently held by live sequences —
        they remain valid via their block_table refs, just unhashable for
        future requests."""
        self.kv.clear_index()
        self._state_checkpoint_cache.clear_index()
        if self.swa is not None:
            self.swa.reset_retained()
        if self.swa_checkpoints is not None:
            self.swa_checkpoints.clear_index()
        self._index_clears += 1
        if self._event_log is not None:
            self._event_log.append(_make_all_cleared())

    @property
    def kv_events_enabled(self) -> bool:
        """True iff KV events are being recorded."""
        return self._event_log is not None

    def record_remote_store(
        self,
        block_hashes: list[int],
        token_ids: list[int] | array.array,
        parent_block_hash: int | None = None,
        token_offset: int | None = None,
        cache_seed: int = -1,
    ) -> None:
        """Emit a BlockStored for blocks received from a remote KV transfer
        producer (Mooncake/MoriIO decode side). Called by the KVConnector
        worker once the transfer completes so external KV-cache consumers
        (LMCache, etc.) can track them, and for each run of blocks a copy from
        the pools of this rank's share group or the store under them indexed
        (`_record_fetched`). The KV now sits in this engine's HBM, so the
        medium is GPU like any block computed here.

        `token_offset` is the sequence position of the first remote block;
        `cache_seed` is the seq's (see `_make_block_stored`)."""
        if self._event_log is None or not block_hashes:
            return
        self._event_log.append(
            _make_block_stored(
                block_hashes,
                token_ids,
                parent_block_hash,
                self.hash_block_size,
                token_offset=token_offset,
                cache_seed=cache_seed,
            )
        )


class ResidueClassBlockManager(BlockManager):
    """A `BlockManager` placing blocks by residue class
    (`Config.kv_block_residue_classes` > 1, a split index cache).

    The block for table position `b` comes from class `b % P` of a
    `ResidueClassBlockPool` (`_fresh_block`), and every room check asks each
    class for its share of the positions it is for (`_class_need`,
    `_classes_have_room`). `Scheduler` builds it only for more than one class,
    so `BlockManager` keeps main's per-block and per-step path.
    """

    def __init__(self, config: Config, **kwargs):
        self.residue_classes = config.kv_block_residue_classes
        if self.residue_classes < 2:
            raise ValueError(
                "a residue-class block manager needs at least 2 classes, got "
                f"{self.residue_classes}"
            )
        super().__init__(config, **kwargs)

    @property
    def max_prompt_blocks(self) -> int:
        """`BlockManager.max_prompt_blocks`, where a class can run out first: a
        table of `n` blocks takes those at positions `r`, `r + P`, ... from
        class `r`, so a class of `c` blocks holds `n` to `P * c + r`. Fewer than
        the pool has when block 0 is reserved, one of class 0's."""
        splits = self.residue_classes
        return min(
            splits * self.kv.num_usable_in_class(residue) + residue
            for residue in range(splits)
        )

    def _fresh_block(self, position: int | None = None) -> int:
        """`BlockManager._fresh_block`, of the class of table `position`."""
        if position is None:
            raise AssertionError("a split index cache places a block by position")
        if not self._ensure_page_units(1, span=(position, position + 1)):
            raise AssertionError("No PAGE unit available for a fresh KV block")
        block_id = self.kv.pop(position)
        self.kv.allocate(block_id)
        return block_id

    def _extend_table(self, table, length: int) -> None:
        # each block of its position's class
        for position in range(len(table), length):
            table.append(self._fresh_block(position))

    def _has_page_units(
        self,
        count: int,
        protected_checkpoint_hash: int | None = None,
        seq: Sequence | None = None,
        *,
        span: tuple[int, int] | None = None,
    ) -> bool:
        """Whether `count` PAGE units can be had, each class its share of the
        table positions they are for: `span`, else what an admission of `seq`
        draws (`_admission_span`), else every class the whole count."""
        if span is None and seq is not None:
            span = self._admission_span(seq)
        need = self._class_need(count, span)
        if self.paged_state_checkpoints is None:
            return self.kv.has_free(count) and self._classes_have_room(need)
        # PAGE checkpoints: evicting one frees its units in their own classes
        return self.paged_state_checkpoints.has_available_units(
            count, protected_hash=protected_checkpoint_hash, class_need=need
        )

    def _ensure_page_units(
        self, count: int, *, span: tuple[int, int] | None = None
    ) -> bool:
        need = self._class_need(count, span)
        if self.paged_state_checkpoints is None:
            return self.kv.has_free(count) and self._classes_have_room(need)
        return self.paged_state_checkpoints.ensure_free_units(count, class_need=need)

    def can_append(
        self, seq: Sequence, num_new_tokens: int = 1, lookahead: int = 0
    ) -> bool:
        """`BlockManager.can_append`, each class its share of the positions
        `may_append` fills."""
        needed = self.append_blocks_needed(seq, num_new_tokens, lookahead)
        current = len(seq.block_table)
        return self._has_page_units(needed, span=(current, current + needed))

    def _class_need(self, count: int, span: tuple[int, int] | None) -> list[int] | None:
        """Free blocks each residue class must give `count` blocks for table
        positions `span`; None when there are none to give.

        A block at position `b` comes from class `b % P` (`_fresh_block`), and a
        prefix hit claims a cached block that is already of its position's
        class, so class `r` gives at most `min(count, positions of class r in
        span)`: enough to know the allocation cannot fail, exact when the span
        is the `count` positions themselves. Without a span every class must
        hold `count`, the most any allocation of `count` blocks could ask of one.
        """
        splits = self.residue_classes
        if count <= 0:
            return None
        if span is None:
            return [count] * splits
        lo, hi = span
        # positions q in [lo, hi) with q % splits == residue
        return [
            min(
                count,
                max(0, (hi - residue + splits - 1) // splits)
                - max(0, (lo - residue + splits - 1) // splits),
            )
            for residue in range(splits)
        ]

    def _classes_have_room(self, need: list[int] | None) -> bool:
        """Whether every residue class holds its `_class_need` free now."""
        return need is None or all(
            self.kv.num_free_in_class(residue) >= n for residue, n in enumerate(need)
        )

    def classes_hold(self, demands) -> bool:
        """Whether every residue class holds what `demands` ask of it together:
        `(count, span)` pairs, each counted as `_class_need` counts it."""
        totals = [0] * self.residue_classes
        for count, span in demands:
            need = self._class_need(count, span)
            if need is not None:
                totals = [t + n for t, n in zip(totals, need)]
        return self._classes_have_room(totals)

    def _admission_span(self, seq: Sequence) -> tuple[int, int]:
        """The table positions an admission of `seq` may draw blocks for: its
        prompt and the draft lookahead `allocate` takes right after it."""
        return (
            0,
            self.num_pool_blocks(len(seq)) + self.draft_lookahead_blocks(len(seq)),
        )
