# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A sliding-window draft's KV kept as per-request state: a ring of blocks a slot,
logical block j of slot s at entry `1 + s * ring_blocks + j % ring_blocks`
(entry 0 is the null page), read through a table shaped like the target's."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np

from atom.model_engine.per_request_state import StateRebuild

# Draft architectures whose block pass reads its window from a known page:
# the MiniMax-M3.1 draft starts a row's keys on a 16-token ASM page, the
# Kimi-K3.1 draft on a 64-token `unified_attention` page of its ring
# (`dspark_window_ring`, which a Kimi target keeps in its KDA state slot).
_WINDOW_READ_PAGES = {"DSparkMiniMaxDraftModel": 16, "K3DSparkGQASWAModel": 64}


@dataclass(frozen=True)
class DraftWindow:
    """The ring a sliding-window draft keeps per request."""

    window: int  # rows a block-pass row reads back, its own included
    read_page: int  # a row's read starts on this page, up to page - 1 earlier
    lookahead: int  # rows past the anchor a step writes (block, verify)
    block_size: int  # tokens per ring entry, the scheduler's block

    @property
    def read_tokens(self) -> int:
        """Rows a reader takes at a position: its window, up to a page earlier,
        and the rows a step writes past it."""
        return self.window + self.read_page + self.lookahead

    @property
    def ring_blocks(self) -> int:
        """Entries a request's ring holds: what a reader takes."""
        return ceil(self.read_tokens / self.block_size)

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
        last `ring_tokens` would share a slot with a later one. Every row names
        a request: `slots[row_seq]` its state slot, `seq_ends[row_seq]` its end.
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
    architectures = getattr(draft, "architectures", None) or ()
    page = _WINDOW_READ_PAGES.get(architectures[0] if architectures else None)
    window = int(getattr(draft, "sliding_window", None) or 0)
    if page is None or window <= 0:
        return None
    return DraftWindow(
        window=window,
        read_page=page,
        lookahead=2 * int(spec.num_speculative_tokens),
        block_size=int(config.kv_cache_block_size),
    )


def draft_window(config: Any) -> DraftWindow | None:
    """`config`'s draft window when `DSparkConfig.draft_window_state` keeps it as
    per-request state; None where the draft keeps its pages. Config only, so the
    API process can ask before any runner exists; `draft_window_refusal` turned
    away at startup what cannot keep it."""
    window = windowed_draft(config)
    if window is None or not config.dspark.draft_window_state:
        return None
    return window


def state_rebuild(config: Any) -> StateRebuild:
    """How a prefill rebuilds the ring on a fresh slot, for a config that keeps
    it (`per_request_state.state_rebuild`): it holds the last `ring_tokens`
    positions, and a resume from a checkpoint reads exactly the draft's
    `window` rows back, a checkpoint sitting on a block boundary, which is on
    the `read_page` grid."""
    window = draft_window(config)
    return StateRebuild(tokens=window.ring_tokens, resume_read_tokens=window.window)


def draft_window_refusal(config: Any) -> str | None:
    """Why `config` cannot keep its draft's window as per-request state, or None."""
    if windowed_draft(config) is None:
        return "needs a sliding-window DSpark draft (`_WINDOW_READ_PAGES`)"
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
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    unkept = _topology_refusal(config)
    if unkept is not None:
        return unkept
    heads = config.speculative_config.draft_model_hf_config.num_key_value_heads
    transfers = any(
        not KVConnectorFactory.is_offload_backend(name)
        for name, _ in KVConnectorFactory.leaf_connectors(config) or ()
    )
    if transfers and config.tensor_parallel_size > heads:
        return (
            f"TP {config.tensor_parallel_size} replicates the draft's {heads} KV "
            "heads, which the ring's P/D slot transfer does not describe"
        )
    return None


def _topology_refusal(config: Any) -> str | None:
    """Why a P/D transport, pool or offload tier `config` runs would lose the
    window, naming it (`KVConnectorFactory.draft_window_state_blockers`), or
    None when every one keeps it. A P/D transport is named before a pool, and
    a pool before an offload tier."""
    from atom.kv_transfer.disaggregation.factory import (
        PD_TRANSFER_BACKENDS,
        KVConnectorFactory,
    )

    blockers = KVConnectorFactory.draft_window_state_blockers(config)
    if blockers is None:
        return "the KV transfer topology cannot be parsed"
    transports = [name for name in blockers if name in PD_TRANSFER_BACKENDS]
    tiers = [name for name in blockers if KVConnectorFactory.is_offload_backend(name)]
    pools = [name for name in blockers if name not in transports + tiers]
    if transports and transports[0] == "moriio":
        # Only its fabric push carries the ring (`moves_draft_window_state`).
        return (
            "P/D over moriio does not move the ring: it needs protocol fabric and "
            "moriio_mode write on both sides (ATOM_MORIIO_MODE, when set, wins "
            "over moriio_mode); or use the mooncake connector on both sides"
        )
    if transports:
        return (
            f"P/D over {transports[0]} does not move the ring; use the mooncake "
            "connector on both sides"
        )
    if pools:
        # A pool shares PAGE blocks across ranks, and the ring is none: a prefix
        # another rank's pool hands over would come back without its window.
        return (
            f"the pool {pools[0]} does not keep the window yet: a prefix it "
            "shares across ranks would come back without its ring; run "
            f"without {pools[0]} or leave draft_window_state off"
        )
    if tiers:
        return (
            "an offload tier that cannot keep the window (LMCache) would load a "
            "hit without it; use the Mooncake Store or no offload tier, not "
            f"{tiers[0]}"
        )
    return None


__all__ = [
    "DraftWindow",
    "draft_window",
    "draft_window_refusal",
    "state_rebuild",
    "windowed_draft",
]
