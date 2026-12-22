# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prompt-end anchor on the offload tier's chunk grid (`ATOM_SCHED_ANCHOR_TIER_CHUNK`).

The LMCache MP native-state tier stores a boundary only on its chunk grid, so
an anchor between grid points never reaches the CPU tier. These tests pin the
floor in `BlockManager` and main's grid contract with the floor in place of the
joint load's; where the native-state scheduler engages it is tested in
test_lmcache_mp_native_scheduler.py.
"""

from test_state_checkpoint import TestPromptEndAnchorTemplateMargin as _GridBase


class TestAnchorOnTierChunk:
    """`ATOM_SCHED_ANCHOR_TIER_CHUNK`: the prompt-end anchor on the tier's grid.

    The LMCache MP native-state tier stores a boundary only on its chunk grid,
    so an anchor between grid points never reaches the CPU tier.
    """

    def test_the_anchor_floors_to_the_tier_chunk(self):
        from test_state_checkpoint import (
            PROMPT,
            demand_config,
            make_block_manager,
            run_prompt_on_the_ladder,
        )
        from test_state_checkpoint import stateful_seq as sseq

        plain = make_block_manager(demand_config())
        first = sseq(PROMPT)
        run_prompt_on_the_ladder(plain, first)
        assert first.checkpoint_end_pos == 36  # 9 hash blocks of 4

        aligned = make_block_manager(demand_config())
        assert aligned.align_anchor_to_tier_chunk(8)
        second = sseq(PROMPT)
        run_prompt_on_the_ladder(aligned, second)
        assert second.checkpoint_end_pos == 32
        # and the next turn resumes from it
        third = sseq(PROMPT)
        assert aligned.can_allocate(third) == 8

    def test_an_anchor_under_one_chunk_stays_on_its_hash_block(self):
        """The tier has no whole chunk to restore it from, so flooring it to 0
        would only take away its HBM reuse."""
        from test_state_checkpoint import (
            PROMPT,
            demand_config,
            make_block_manager,
            run_prompt_on_the_ladder,
        )
        from test_state_checkpoint import stateful_seq as sseq

        bm = make_block_manager(demand_config())
        assert bm.align_anchor_to_tier_chunk(40)
        seq = sseq(PROMPT)
        run_prompt_on_the_ladder(bm, seq)
        assert seq.checkpoint_end_pos == 36

    def test_only_a_coarser_multiple_of_the_hash_block_counts(self):
        from test_state_checkpoint import demand_config, make_block_manager

        bm = make_block_manager(demand_config())
        for chunk in (0, 4, 6, 2):
            assert not bm.align_anchor_to_tier_chunk(chunk)
        assert bm._anchor_chunk_tokens == 0


class TestTierChunkFloorsTheDemandToo(_GridBase):
    """Main's grid contract (two forwards a turn, no demand cut above a
    floored anchor) with the floor from `ATOM_SCHED_ANCHOR_TIER_CHUNK`
    instead of the joint load."""

    def _grid_bm(self, interval=-1):
        self._monkeypatch.setenv("ATOM_STATE_CHECKPOINT_DEMAND", "1")
        bm = self._bm(interval=interval)
        assert bm._joint_chunk_tokens == 0
        assert bm.align_anchor_to_tier_chunk(self.CHUNK)
        return bm


for _name in [n for n in vars(_GridBase) if n.startswith("test_")]:
    if _name not in (
        "test_the_next_turn_cuts_no_demand_above_the_floored_anchor",
        "test_a_conversation_takes_two_forwards_a_turn",
        "test_the_next_turn_resumes_under_one_chunk_below_the_prompt_end",
    ):
        setattr(TestTierChunkFloorsTheDemandToo, _name, None)
