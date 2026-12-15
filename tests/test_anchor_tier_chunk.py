# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prompt-end anchor on the offload tier's chunk grid (`ATOM_SCHED_ANCHOR_TIER_CHUNK`).

The LMCache MP native-state tier stores a boundary only on its chunk grid, so
an anchor between grid points never reaches the CPU tier. These tests pin the
floor, where the scheduler reads the tier's chunk, and main's grid contract
with the floor in place of the joint load's.
"""

from conftest import MockConfig
from test_state_checkpoint import TestPromptEndAnchorTemplateMargin as _GridBase

from atom.model_engine.scheduler import Scheduler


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

    def test_only_a_coarser_multiple_of_the_hash_block_counts(self):
        from test_state_checkpoint import demand_config, make_block_manager

        bm = make_block_manager(demand_config())
        for chunk in (0, 4, 6, 2):
            assert not bm.align_anchor_to_tier_chunk(chunk)
        assert bm._anchor_chunk_tokens == 0

    def test_the_scheduler_takes_the_offload_connectors_chunk(self, monkeypatch):
        import types

        import atom.utils.forward_context as fc

        stub = types.SimpleNamespace(
            is_offload=True, chunk_size=8, make_block_pool=lambda *a, **k: None
        )
        monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: stub)
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        on = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert on.block_manager._anchor_chunk_tokens == 8
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "0")
        off = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert off.block_manager._anchor_chunk_tokens == 0


def test_the_scheduler_reads_the_chunk_behind_the_offload_shell(monkeypatch):
    """The offload shells report the base's `chunk_size = 0`; the tier's chunk
    is on the implementation behind `_impl` (an 11-26 run had the switch on
    and no anchor floored because of it)."""
    import types

    import atom.utils.forward_context as fc
    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
    from atom.kv_transfer.offload.mp.connector import LMCacheMPConnectorScheduler

    for cls in (LMCacheOffloadConnectorScheduler, LMCacheMPConnectorScheduler):

        def shell(config, cls=cls):  # the real shell, its implementation stubbed
            obj = cls.__new__(cls)
            obj._impl = types.SimpleNamespace(
                chunk_size=8, make_block_pool=lambda *a, **k: None
            )
            obj.bind_block_manager = lambda bm: None  # `_impl` is already set
            return obj

        assert shell(None).chunk_size == 0
        monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: shell(config))
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        on = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert on.block_manager._anchor_chunk_tokens == 8, cls.__name__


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


def test_behind_a_multi_connector_the_chunk_comes_from_config(monkeypatch):
    """A MultiConnector carries no `chunk_size` and no `_impl`: the tier's
    chunk is read from config, as the joint load reads it."""
    import types

    import atom.utils.forward_context as fc
    from atom.model_engine import state_offload

    multi = types.SimpleNamespace(is_offload=True, make_block_pool=lambda *a, **k: None)
    monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: multi)
    monkeypatch.setattr(state_offload, "state_tier_chunk_tokens", lambda config: 8)
    monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
    sched = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
    assert sched.block_manager._anchor_chunk_tokens == 8
