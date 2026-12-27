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

    def query_rows(self, draft_tokens: int) -> int:
        return max(0, int(draft_tokens)) + self.query_row_bonus

    def lookahead(self, draft_tokens: int) -> int:
        draft_tokens = max(0, int(draft_tokens))
        return self.query_rows(draft_tokens) if draft_tokens else 0


DSPARK_BLOCK_DRAFTER = BlockDrafterProfile(
    query_row_bonus=0,
    text_only=False,
    proposer_class="atom.spec_decode.dspark_proposer.DSparkProposer",
)

DFLASH2_BLOCK_DRAFTER = BlockDrafterProfile(
    query_row_bonus=1,
    text_only=True,
    proposer_class="atom.spec_decode.dspark_proposer.DFlash2Proposer",
)
