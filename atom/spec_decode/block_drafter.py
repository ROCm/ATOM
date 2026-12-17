# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Registered capabilities shared by every block-drafter consumer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BlockDrafterProfile:
    """Static geometry and behavior of one block-drafter flavor."""

    query_row_bonus: int
    starts_at_bonus: bool
    needs_next_token: bool
    text_only: bool
    needs_tp_verdict_sync: bool
    lossless_flavor: str
    proposer_class: str

    def query_rows(self, draft_tokens: int) -> int:
        return max(0, int(draft_tokens)) + self.query_row_bonus

    def lookahead(self, draft_tokens: int) -> int:
        draft_tokens = max(0, int(draft_tokens))
        return self.query_rows(draft_tokens) if draft_tokens else 0


DSPARK_BLOCK_DRAFTER = BlockDrafterProfile(
    query_row_bonus=0,
    starts_at_bonus=False,
    needs_next_token=False,
    text_only=False,
    needs_tp_verdict_sync=False,
    lossless_flavor="dspark",
    proposer_class="atom.spec_decode.dspark_proposer.DSparkProposer",
)

DFLASH2_BLOCK_DRAFTER = BlockDrafterProfile(
    query_row_bonus=1,
    starts_at_bonus=True,
    needs_next_token=False,
    text_only=True,
    needs_tp_verdict_sync=True,
    lossless_flavor="dflash2",
    proposer_class="atom.spec_decode.dspark_proposer.DFlash2Proposer",
)
