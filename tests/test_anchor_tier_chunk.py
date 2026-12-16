# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prompt-end anchor on the offload tier's chunk grid (`ATOM_SCHED_ANCHOR_TIER_CHUNK`).

The LMCache MP native-state tier stores a boundary only on its chunk grid, so
an anchor between grid points never reaches the CPU tier. These tests pin the
floor, where the scheduler reads the tier's chunk, and main's grid contract
with the floor in place of the joint load's.
"""

import pytest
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

    def test_the_scheduler_floors_to_the_tier_chunk_from_config(self, monkeypatch):
        """Read from config (`state_tier_chunk_tokens`), as the joint load reads
        it: an offload shell or a MultiConnector carries no chunk of its own."""
        import types

        import atom.utils.forward_context as fc
        from atom.model_engine import state_offload

        stub = types.SimpleNamespace(
            is_offload=True, chunk_size=0, make_block_pool=lambda *a, **k: None
        )
        monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: stub)
        monkeypatch.setattr(state_offload, "state_tier_chunk_tokens", lambda c: 8)
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        on = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert on.block_manager._anchor_chunk_tokens == 8
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "0")
        off = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert off.block_manager._anchor_chunk_tokens == 0

    @pytest.mark.parametrize("pd", [True, False])
    def test_no_floor_without_an_offload_connector(self, monkeypatch, pd):
        """A P/D connector (`is_offload` False), or none at all, keeps the
        anchors where they are, even with a tier chunk in config."""
        import types

        import atom.utils.forward_context as fc
        from atom.model_engine import state_offload

        stub = types.SimpleNamespace(
            is_offload=False, make_block_pool=lambda *a, **k: None
        )
        stub = stub if pd else None
        monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: stub)
        monkeypatch.setattr(state_offload, "state_tier_chunk_tokens", lambda c: 8)
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        sched = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert sched.block_manager._anchor_chunk_tokens == 0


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


def test_an_unread_tier_chunk_is_logged_as_such(monkeypatch, caplog):
    """A chunk that could not be read (0) is not a grid mismatch."""
    import types

    import atom.utils.forward_context as fc
    from atom.model_engine import state_offload

    stub = types.SimpleNamespace(is_offload=True, make_block_pool=lambda *a, **k: None)
    monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: stub)
    monkeypatch.setattr(state_offload, "state_tier_chunk_tokens", lambda c: 0)
    monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
    sched = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
    assert sched.block_manager._anchor_chunk_tokens == 0
    assert "could not be read" in caplog.text


@pytest.mark.parametrize("chunk_from", ["extra", "env"])
def test_the_scheduler_floors_to_the_runbook_lmcache_mp_chunk(monkeypatch, chunk_from):
    """The runbook's LMCache MP config (`lmcache.mp.*` client options beside the
    chunk), read through LMCache's config with no `state_tier_chunk_tokens`
    stand-in: the floor engages. LMCache refused those options as overrides
    before the reader dropped them, and the floor stayed off."""
    import types

    from test_lmcache_offload_config import stub_lmcache_engine_config

    import atom.utils.forward_context as fc

    stub_lmcache_engine_config(monkeypatch)
    extra = {"lmcache.mp.host": "tcp://127.0.0.1", "lmcache.mp.port": 5585}
    if chunk_from == "extra":
        extra["lmcache.chunk_size"] = 8
    else:
        monkeypatch.setenv("LMCACHE_CHUNK_SIZE", "8")
    stub = types.SimpleNamespace(is_offload=True, make_block_pool=lambda *a, **k: None)
    monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: stub)
    monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
    sched = Scheduler(
        MockConfig(
            enable_prefix_caching=True,
            kv_cache_block_size=4,
            kv_transfer_config={
                "kv_connector": "lmcache_mp",
                "kv_role": "offload",
                "kv_connector_extra_config": extra,
            },
        )
    )
    assert sched.block_manager._anchor_chunk_tokens == 8
