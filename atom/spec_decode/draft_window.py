# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A sliding-window draft's KV kept as per-request state: a ring of blocks a slot,
logical block j of slot s at entry `1 + s * ring_blocks + j % ring_blocks`
(entry 0 is the null page), read through a table shaped like the target's."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from math import ceil
from typing import Any, Protocol, runtime_checkable

import numpy as np

from atom.model_engine.per_request_state import StateRebuild

# Draft architectures whose block pass reads its window from a known page:
# the MiniMax-M3.1 draft starts a row's keys on a 16-token ASM page, the
# Kimi-K3.1 draft on a 64-token `unified_attention` page of its ring
# (`dspark_window_ring`, which a Kimi target keeps in its KDA state slot);
# Muse Spark's DFlash2 reads from the row itself (0), in the scheduler's blocks.
_WINDOW_READ_PAGES = {
    "DSparkMiniMaxDraftModel": 16,
    "K3DSparkGQASWAModel": 64,
    "DFlash2DraftModel": 0,
}

# Of those, the ones that keep the window as per-request state unless
# `DSparkConfig.draft_window_state` says otherwise, when nothing refuses it.
_WINDOW_STATE_DEFAULT = frozenset({"DFlash2DraftModel"})

# Those whose KV connectors (offload tier, P/D) have been taught to move the ring.
_WINDOW_CONNECTORS = frozenset({"DSparkMiniMaxDraftModel"})

# Those whose ring only an offload tier's state tier moves (the Mooncake Store's):
# P/D transports have not been taught Muse Spark's, and a pipeline's stages have not
# been run with it.
_WINDOW_OFFLOAD_ONLY = frozenset({"DFlash2DraftModel"})


logger = logging.getLogger("atom")


@runtime_checkable
class DraftAuxWindowTarget(Protocol):
    """A model target whose aux-tap writes filter rows by the draft's window
    ring (`DSparkProposer._bind_kv_writers`): at draft load it is handed the
    runner's ``draft_ring_slots`` buffer, one ring slot per target row (-1
    outside the draft's window)."""

    def bind_draft_window_aux(self, ring_slots: Any) -> None: ...


#: How many tokens past the prompt-end anchor a late anchor must cover: the
#: chunk grid (the Store's 256-token chunk, or the hash block) leaves a tail
#: of at most that many tokens behind the anchor.
LATE_ANCHOR_TOKENS = 256

#: Largest ring entry count past what a reader takes for the M3.1 P/D pair
#: (128-token blocks, 2 extra entries -> 370 tokens); kept as the floor for
#: the computed extra blocks.
LATE_ANCHOR_BLOCKS = 2


def late_anchor_blocks(window: DraftWindow) -> int:
    """Ring entries past what a reader takes so `late_anchor_tokens` covers
    `LATE_ANCHOR_TOKENS` at this window's block size and geometry."""
    need = (
        LATE_ANCHOR_TOKENS
        + window.read_back_tokens
        + window.lookahead
        - window.ring_tokens
    )
    return max(LATE_ANCHOR_BLOCKS, -(-need // window.block_size))


@dataclass(frozen=True)
class DraftWindow:
    """The ring a sliding-window draft keeps per request."""

    window: int  # rows a block-pass row reads back, its own included
    read_page: int  # a row's read starts on this page, up to page - 1 earlier
    lookahead: int  # rows past the anchor a step writes (block, verify)
    block_size: int  # tokens per ring entry, the scheduler's block
    by_default: bool = False  # kept as state unless `draft_window_state` is False
    # Entries past what a reader takes (`late_anchor_blocks`), so a forward
    # ending past a prompt-end anchor still leaves the rows a resume reads
    # whole in the ring (`BlockManager.late_anchor_tokens`).
    extra_blocks: int = 0

    @property
    def read_pages(self) -> int:
        """Tokens of the page the draft's cache is read in."""
        return self.read_page or self.block_size

    @property
    def read_tokens(self) -> int:
        """Rows a reader takes at a position: its window, up to a page earlier,
        and the rows a step writes past it."""
        return self.window + self.read_page + self.lookahead

    @property
    def ring_blocks(self) -> int:
        """Entries a request's ring holds: what a reader takes, plus
        `extra_blocks`."""
        return ceil(self.read_tokens / self.block_size) + self.extra_blocks

    @property
    def read_back_tokens(self) -> int:
        """Rows before a checkpoint position A that a resume from A reads: its
        first row's window starts at `A - window + 1`, and its read starts on
        the `read_page` holding that key. A checkpoint sits on a block
        boundary, on the page grid where the block is a whole number of
        pages, so the read goes back `window - 1` rounded up to a page; else
        up to a page further."""
        if self.read_page == 0:
            return self.window - 1
        if self.block_size % self.read_page == 0:
            return ceil((self.window - 1) / self.read_page) * self.read_page
        return self.window + self.read_page - 1

    @property
    def late_anchor_tokens(self) -> int:
        """How far past a checkpoint position A a forward may run with the ring
        still holding every row a resume from A reads. A resume reads
        `read_back_tokens` rows back from A; a forward ending at E has written
        rows up to E + `lookahead` (its block and verify rows), each over the
        row `ring_tokens` earlier. So the ring at E holds
        `[A - read_back_tokens, A)` whole while
        `E - A <= ring_tokens - read_back_tokens - lookahead`; the rows it
        holds past A are rewritten by the resume before any read reaches them.
        0 without extra blocks: only a forward ending on A takes it."""
        if not self.extra_blocks:
            return 0
        return max(0, self.ring_tokens - self.read_back_tokens - self.lookahead)

    @property
    def ring_tokens(self) -> int:
        return self.ring_blocks * self.block_size

    def first_entry(self, slot):
        """Slot `slot`'s first ring entry (an int or an array of slots): entry 0
        is the null page, and slot s holds `ring_blocks` entries from here."""
        return 1 + slot * self.ring_blocks

    def entry_offset(self, block):
        """Logical block `block`'s entry past its slot's first (numpy or torch)."""
        return block % self.ring_blocks

    def ring_starts(self, slots: np.ndarray) -> np.ndarray:
        """Each slot's first ring entry, 0 (the null entry) for slot -1: logical
        block j of a slot is entry `start + entry_offset(j)`."""
        slots = np.asarray(slots, dtype=np.int64)
        return np.where(slots >= 0, self.first_entry(slots), 0)

    @staticmethod
    def request_slots(batch, rows: int) -> np.ndarray:
        """Each of the first `rows` batch rows' committed state slot, -1 for a
        row holding none (`state_rows` maps the state-holding seqs to rows)."""
        slots = np.full(rows, -1, dtype=np.int64)
        held = np.asarray(batch.state_rows, dtype=np.int64)
        keep = held < rows
        slots[held[keep]] = np.asarray(batch.state_slots_committed)[keep]
        return slots

    def context_rows(
        self,
        positions: np.ndarray,
        row_seq: np.ndarray,
        seq_ends: np.ndarray,
        slots: np.ndarray,
    ) -> np.ndarray:
        """Whether each target row's context K/V goes to its request's ring: a
        request without a slot (-1) keeps none, and a row below its request's
        last `ring_tokens` would share a slot with a later one. `row_seq`
        is each row's request: `slots[row_seq]` its state slot, `seq_ends[row_seq]`
        its end. It is -1 on an idle rank's padding, where no slot is held.
        The ring's own layout places the kept rows (`context_slots`)."""
        positions = np.asarray(positions, dtype=np.int64)
        held = np.asarray(slots, dtype=np.int64)[row_seq] >= 0
        ends = np.asarray(seq_ends, dtype=np.int64)[row_seq]
        return held & (positions >= ends - self.ring_tokens)

    def context_slots(
        self,
        positions: np.ndarray,
        row_seq: np.ndarray,
        seq_ends: np.ndarray,
        slots: np.ndarray,
    ) -> np.ndarray:
        """The ring slot of each target row's context K/V, -1 for none
        (`context_rows`), in this ring's entry layout."""
        positions = np.asarray(positions, dtype=np.int64)
        starts = self.ring_starts(slots)[row_seq]
        keep = self.context_rows(positions, row_seq, seq_ends, slots)
        entries = starts + self.entry_offset(positions // self.block_size)
        slots = entries * self.block_size + positions % self.block_size
        return np.where(keep, slots, -1)


def windowed_draft(config: Any) -> DraftWindow | None:
    """`config`'s draft window when its draft reads a sliding window, whether or
    not it is kept as per-request state (`draft_window`); None otherwise."""
    from atom.plugin import is_plugin_mode

    spec = config.speculative_config
    if is_plugin_mode() or spec is None:
        return None
    # The draft's architecture is the gate: every one in the table is DSpark.
    draft = spec.draft_model_hf_config
    if draft is None:
        return None
    architectures = draft.architectures or ()
    arch = architectures[0] if architectures else None
    page = _WINDOW_READ_PAGES.get(arch)
    if page is None:
        return None
    # HF draft configs declare `sliding_window` only when their model has one.
    window = int(getattr(draft, "sliding_window", None) or 0)
    if window <= 0:
        return None
    return DraftWindow(
        window=window,
        read_page=page,
        lookahead=2 * int(spec.num_speculative_tokens),
        block_size=int(config.kv_cache_block_size),
        by_default=arch in _WINDOW_STATE_DEFAULT,
    )


def prefill_ring_filter_ok(fc: Any, config: Any) -> bool:
    """Whether a pure-prefill step may filter its rows to the draft's ring
    slots: not a graph, draft, dummy or mixed step, and outside DP attention,
    data/pipeline/context parallel and TBO, where every TP rank stages the same
    ``draft_ring_slots`` batch mirror."""
    ctx = fc.context
    if ctx is None or not ctx.is_prefill:
        return False
    if ctx.is_draft or ctx.is_dummy_run:
        return False
    if fc.in_hipgraph or fc.tr_graph is not None:
        return False
    meta = fc.attn_metadata
    if meta is None or isinstance(meta, dict) or meta.is_mixed:
        return False
    if config.enable_dp_attention:
        return False
    if config.parallel_config.data_parallel_size > 1:
        return False
    return not (
        config.pipeline_parallel_size != 1
        or config.prefill_context_parallel_size != 1
        or config.decode_context_parallel_size != 1
        or config.enable_tbo
        or config.enable_tbo_decode
    )


def _draft_arch(config: Any) -> str:
    return config.speculative_config.draft_model_hf_config.architectures[0]


def _late_anchor_tokens_of(window: DraftWindow, config: Any) -> int:
    """A kept ring's late window where the server files the anchor: every
    server for an offload-only ring (Muse Spark's DFlash2), only a P/D
    producer for the other windowed drafts."""
    if _draft_arch(config) in _WINDOW_OFFLOAD_ONLY:
        return window.late_anchor_tokens
    from atom.kv_transfer.disaggregation.pd_producer import pd_roles

    return window.late_anchor_tokens if pd_roles(config).producer else 0


def draft_window(config: Any) -> DraftWindow | None:
    """`config`'s draft window when `DSparkConfig.draft_window_state` keeps it as
    per-request state; None where the draft keeps its pages. Config only, so the
    API process can ask before any runner exists; `draft_window_refusal` turned
    away at startup what cannot keep it. Unset, a draft that keeps its window by
    default does so where nothing refuses it."""
    window = windowed_draft(config)
    if window is None:
        return None
    state = config.dspark.draft_window_state
    if state is None:
        # Not under data-parallel attention: each rank would keep rings for its own
        # requests, which no run has covered, so it keeps pages unless asked.
        state = (
            window.by_default
            and not config.enable_dp_attention
            and draft_window_refusal(config) is None
        )
    if not state:
        return None
    arch = _draft_arch(config)
    # The offload-only drafts (Muse Spark's DFlash2) file their late prompt-end
    # anchor on every server whose offload tier (or local cache) keeps their
    # ring, standalone included, so their extra blocks scale with the block
    # size to cover `LATE_ANCHOR_TOKENS`. The other windowed drafts (MiniMax-
    # M3.1's) keep `LATE_ANCHOR_BLOCKS` on both sides of a P/D pair (any P/D
    # transport, whatever its role), so their ring geometry agrees with main;
    # only a producer files the anchor (`Config.late_anchor_tokens`).
    if arch in _WINDOW_OFFLOAD_ONLY:
        return replace(window, extra_blocks=late_anchor_blocks(window))
    from atom.kv_transfer.disaggregation.pd_producer import pd_roles

    roles = pd_roles(config)
    if not (roles.producer or roles.consumer):
        return window
    return replace(window, extra_blocks=LATE_ANCHOR_BLOCKS)


def late_anchor_tokens(config: Any) -> int:
    """How far past a prompt-end anchor a forward may run with the ring still
    holding every row a resume from the anchor reads: the one value
    `Config.late_anchor_tokens` stores for `BlockManager` and the runner.

    0 where the draft window is not kept, and for a P/D pair's consumer (only
    the producer files the anchor). A draft whose ring is only the offload
    tier's (Muse Spark's DFlash2) files the anchor on every kept ring,
    standalone or offload-only.
    """
    window = draft_window(config)
    if window is None:
        return 0
    return _late_anchor_tokens_of(window, config)


def state_rebuild(config: Any) -> StateRebuild | None:
    """How a prefill rebuilds the ring on a fresh slot, for a config that keeps
    it (`per_request_state.state_rebuild`): it holds the last `ring_tokens`
    positions, and a resume from a checkpoint needs the draft's `window` rows
    back (`resume_read_tokens`); its reads reach `read_back_tokens` back, the
    window less one rounded up to the read page.

    None for a draft in `_WINDOW_OFFLOAD_ONLY`: its ring keeps the
    checkpoint-image resume path rather than the joint-boundary rebuild."""
    window = draft_window(config)
    if window is None or _draft_arch(config) in _WINDOW_OFFLOAD_ONLY:
        return None
    return StateRebuild(
        tokens=window.ring_tokens,
        resume_read_tokens=window.window,
    )


# `Config.state_checkpoint_interval_tokens` and `--state-checkpoint-interval-tokens` default to this: a rung every 8192 tokens of context.
_DEFAULT_CHECKPOINT_INTERVAL = 8192


def ring_checkpoint_interval(config: Any, interval: int) -> int:
    """`interval` (`Config.state_checkpoint_interval_tokens`), or -1 where it is still the default and the draft keeps its window as rings.

    A ring's checkpoint is its whole window in the target's PAGE units (21 units, 11 MB, for Muse Spark at block 64 fp8), and the default ladder files one
    every 8192 tokens of every prompt and cuts the prompt's prefill chunks to those positions: a 110k-token turn of a long conversation spends 13 of
    them, each also a Store image. -1 keeps the two placements that are where such traffic resumes, the prompt's own end (its anchor) and the rung a
    refused hit asks for. A value other than the default is the user's and stays (an explicit 8192 cannot be told from the default: ask for 8000 or 16384).
    """
    if interval == _DEFAULT_CHECKPOINT_INTERVAL and draft_window(config) is not None:
        logger.info(
            "draft window kept as rings: state checkpoints at prompts' ends and where a hit asks "
            "(--state-checkpoint-interval-tokens -1), not every %d tokens",
            interval,
        )
        return -1
    return interval


def draft_window_refusal(config: Any) -> str | None:
    """Why `config` cannot keep its draft's window as per-request state, or None."""
    if windowed_draft(config) is None:
        return "needs a sliding-window DSpark draft (MiniMax-M3.1's, Muse Spark's)"
    from atom.spec_decode.dspark_window_ring import RING_HOST_MODEL_TYPES
    from atom.utils import get_hf_text_config

    if get_hf_text_config(config.hf_config).model_type in RING_HOST_MODEL_TYPES:
        # The runner holds one state owner, the target's KDA state here, and a
        # resume cannot rebuild the window: it travels in the KDA state slot.
        return (
            "a Kimi target keeps the draft's window in its KDA state slot "
            "(dspark_window_ring); leave draft_window_state off"
        )
    if config.enable_rapidserve:
        return "RapidServe takes no copy checkpoint of per-request state"
    from atom.kv_transfer.disaggregation.factory import (
        PD_TRANSFER_BACKENDS,
        KVConnectorFactory,
    )

    arch = _draft_arch(config)
    leaves = KVConnectorFactory.leaf_connectors(config)
    if arch in _WINDOW_OFFLOAD_ONLY:
        if leaves is None:
            return f"{arch}'s ring cannot be moved by a transport whose topology is unparsed"
        moved = [
            name
            for name, _ in leaves
            if not KVConnectorFactory.is_offload_backend(name)
        ]
        if moved:
            return (
                f"{arch}'s ring moves through an offload tier's state tier (the "
                f"Mooncake Store), not P/D over {moved[0]}; run without it"
            )
        if leaves and int(getattr(config, "pipeline_parallel_size", 1) or 1) > 1:
            return (
                f"{arch}'s ring is moved with its KV by one pipeline stage only; "
                "run the offload tier without pipeline parallelism"
            )
    elif arch not in _WINDOW_CONNECTORS and (leaves is None or leaves):
        return (
            f"{arch}'s KV connectors do not move the ring; run without an "
            "offload tier or P/D"
        )
    if not KVConnectorFactory.topology_keeps_draft_window_state(config):
        unmoved = [
            name
            for name, _ in KVConnectorFactory.leaf_connectors(config) or ()
            if name in PD_TRANSFER_BACKENDS
            and name not in KVConnectorFactory.draft_window_state_connectors()
        ]
        if unmoved:
            return (
                f"P/D over {unmoved[0]} does not move the ring; use the mooncake "
                "connector on both sides"
            )
        return (
            "an offload tier that cannot keep the window (LMCache) would load "
            "a hit without it; use the Mooncake Store or no offload tier"
        )
    heads = config.speculative_config.draft_model_hf_config.num_key_value_heads
    transfers = any(
        not KVConnectorFactory.is_offload_backend(name)
        for name, _ in KVConnectorFactory.leaf_connectors(config) or ()
    )
    # DP attention (DEP) runs every engine at TP1 (`engine_core_mgr` rewrites
    # `tensor_parallel_size` after this check): each rank holds every draft head
    # and takes the producer's ring whole.
    tp = 1 if config.enable_dp_attention else config.tensor_parallel_size
    if transfers and tp > heads:
        return (
            f"TP {tp} replicates the draft's {heads} KV "
            "heads, which the ring's P/D slot transfer does not describe"
        )
    return None


__all__ = [
    "DraftAuxWindowTarget",
    "DraftWindow",
    "draft_window",
    "draft_window_refusal",
    "late_anchor_blocks",
    "late_anchor_tokens",
    "prefill_ring_filter_ok",
    "ring_checkpoint_interval",
    "state_rebuild",
    "windowed_draft",
]
