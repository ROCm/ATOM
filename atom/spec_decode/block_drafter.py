# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Registered capabilities shared by every block-drafter consumer.

A drafter's kind is its profile's identity (`profile is DFLASH2_BLOCK_DRAFTER`):
`SpeculativeConfig` registers one of the instances below, never a copy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BlockDrafterProfile:
    """Static geometry and behavior of one block-drafter flavor."""

    query_row_bonus: int
    text_only: bool
    proposer_class: str
    # The block's first row is the anchor itself (Muse-Spark-Open's DFlash2):
    # the block drafts every speculative token after it, uncapped by a window.
    draft_block_has_anchor: bool = False

    def __reduce__(self) -> str:
        """Pickled by its module-level name, so a spawned worker's config holds
        the registered instance itself and identity still tells its kind."""
        for name, value in globals().items():
            if value is self:
                return name
        raise TypeError("only a registered BlockDrafterProfile is pickled")

    def query_rows(self, draft_tokens: int) -> int:
        return max(0, int(draft_tokens)) + self.query_row_bonus

    def lookahead(self, num_speculative_tokens: int) -> int:
        """KV positions past `len(seq)` one forward's block writes
        (`block_manager.draft_kv_lookahead`): the block's query rows, the
        anchor row among them where the block has one; none without a
        speculative token."""
        num_speculative_tokens = max(0, int(num_speculative_tokens))
        if not num_speculative_tokens:
            return 0
        return self.query_rows(
            num_speculative_tokens + int(self.draft_block_has_anchor)
        )


DSPARK_BLOCK_DRAFTER = BlockDrafterProfile(
    query_row_bonus=0,
    text_only=False,
    proposer_class="atom.spec_decode.dspark_proposer.DSparkProposer",
)

# Muse-Spark-Open's DFlash2 draft (--method dspark): a DSpark block drafter whose
# architecture name is native DFlash2's (`DFLASH2_BLOCK_DRAFTER`).
MUSE_DFLASH2_BLOCK_DRAFTER = BlockDrafterProfile(
    query_row_bonus=0,
    text_only=False,
    proposer_class="atom.spec_decode.dspark_proposer.DSparkProposer",
    draft_block_has_anchor=True,
)

DFLASH2_BLOCK_DRAFTER = BlockDrafterProfile(
    query_row_bonus=1,
    text_only=True,
    proposer_class="atom.spec_decode.dspark_proposer.DFlash2Proposer",
)
