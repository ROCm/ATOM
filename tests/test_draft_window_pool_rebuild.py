# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared prefixes with no checkpoint at a new subagent's fork boundary.

Admission runs against the Python UMBP service model; ring writes use the
production DraftWindow mapping on CPU. No model forward is simulated here.
"""

from itertools import count

import numpy as np
import pytest
from test_state_checkpoint import (
    PAGED_COPY_RUNTIME,
    RECEIVING_CONNECTOR,
    paged_copy_config,
    stateful_seq,
)
from test_umbp_l1_pool import FakeL1, land, make_pool, settle
from test_umbp_pool_connector import config_with, transfer

from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.connector import UmbpPoolConnectorScheduler
from atom.model_engine.block_manager import AdmissionProbe, BlockManager
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.spec_decode.draft_window import DraftWindow

BLOCK = 4
WINDOW = DraftWindow(window=12, read_page=4, lookahead=0, block_size=BLOCK)
REBUILD = StateRebuild(WINDOW.ring_tokens, WINDOW.read_back_tokens)
TOKENS = list(range(2000, 2080))


@pytest.fixture
def managers(monkeypatch):
    model, ids = FakeL1(), count()
    monkeypatch.delenv("ATOM_POOL_REBUILD_HELD", raising=False)

    def l1_pool(config, settings, num_blocks, **kwargs):
        return make_pool(model, f"rank{next(ids)}", num_blocks, **kwargs)

    monkeypatch.setattr(umbp_pool, "make_umbp_l1_pool", l1_pool)

    def make(*, enabled=True, shared=True, share_ratio=0.75, **overrides):
        monkeypatch.setenv("ATOM_POOL_REBUILD_HELD", "1" if enabled else "0")
        connector = (
            UmbpPoolConnectorScheduler(config_with(transfer(share_ratio=share_ratio)))
            if shared
            else None
        )
        config = {
            "num_kvcache_blocks": 64,
            "state_checkpoint_interval_tokens": -1,
            "state_checkpoint_demand": False,
            "state_rebuild": REBUILD,
        }
        config.update(overrides)
        return BlockManager(
            paged_copy_config(**config),
            state_runtime=PAGED_COPY_RUNTIME,
            kv_connector=connector,
        )

    return make


def _admit(bm, seq):
    bm.shared_prefix_pending(seq)
    if bm.kv.shares_content:
        settle(bm.kv.umbp)
        land(bm, seq)
    hit = bm.can_allocate(seq)
    assert hit >= 0 and bm.allocate(seq, hit)
    return hit


def _prefill(bm, seq):
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        start = seq.num_cached_tokens
        end = bm.checkpoint_cut(seq, start, seq.num_prompt_tokens)
        end = end or seq.num_prompt_tokens
        assert end > start
        bm.hash_blocks(seq, end - start, start_tokens=start)
        seq.num_cached_tokens = end
        bm.take_state_maintenance_ops()
        bm.complete_previous_state_batch()


def _parent(bm):
    seq = stateful_seq(TOKENS[:40])
    _admit(bm, seq)
    _prefill(bm, seq)
    anchor = seq.last_checkpoint_pos
    bm.deallocate(seq)
    if bm.kv.shares_content:
        settle(bm.kv.umbp)
    return anchor


@pytest.mark.parametrize("enabled, expected", [(False, 0), (True, 6)])
def test_subagent_reuses_a_local_prefix_below_the_parent_checkpoint(
    managers, enabled, expected
):
    bm = managers(enabled=enabled)
    assert _parent(bm) == 36
    child = stateful_seq(TOKENS[:24] + [9] * 24)
    assert _admit(bm, child) == expected
    assert child.num_cached_tokens == expected * BLOCK
    assert child.offload_joint.state_floor == (36 if enabled else 0)
    assert child.offload_joint.boundary_hash == -1
    assert not bm.take_state_maintenance_ops().checkpoint_restores
    _prefill(bm, child)
    assert child.num_cached_tokens == 48
    assert child.last_checkpoint_pos == 44
    assert bm.checkpoint_funnel()["state_pool_rebuilt"] == int(enabled)
    bm.deallocate(child)


@pytest.mark.parametrize("suffix, expected", [(4, 3), (7, 3), (8, 4), (9, 4), (24, 6)])
def test_short_suffix_recomputes_enough_of_the_shared_tail(managers, suffix, expected):
    bm = managers()
    _parent(bm)
    child = stateful_seq(TOKENS[:24] + [9] * suffix)
    assert _admit(bm, child) == expected
    assert len(child) - child.num_cached_tokens >= REBUILD.tokens
    assert (
        child.offload_joint.state_floor == expected * BLOCK + REBUILD.resume_read_tokens
    )
    _prefill(bm, child)
    bm.deallocate(child)


@pytest.mark.parametrize("prompt", [8, 15, 16])
def test_prompt_no_longer_than_the_ring_starts_fresh(managers, prompt):
    bm = managers()
    _parent(bm)
    child = stateful_seq(TOKENS[:8] + [9] * (prompt - 8))
    assert _admit(bm, child) == 0
    assert child.offload_joint.state_floor == 0
    _prefill(bm, child)
    bm.deallocate(child)


def test_parent_next_turn_prefers_its_later_checkpoint(managers):
    bm = managers()
    _parent(bm)
    nxt = stateful_seq(TOKENS[:40] + [7] * 8)
    assert _admit(bm, nxt) == 9
    assert nxt.offload_joint.state_floor == 0
    (restore,) = bm.take_state_maintenance_ops().checkpoint_restores
    assert restore.dst_slot == nxt.state_slot
    assert bm.checkpoint_funnel()["state_pool_rebuilt"] == 0
    _prefill(bm, nxt)
    bm.deallocate(nxt)


def test_rebuild_floor_is_committed_only_after_a_successful_probe(managers):
    bm = managers()
    _parent(bm)
    child = stateful_seq(TOKENS[:24] + [9] * 24)
    probe = AdmissionProbe()
    assert bm.can_allocate(child, record=False, probe=probe) == 6
    assert probe.rebuild_floor == 36
    assert child.offload_joint.state_floor == 0
    assert bm.state_pool_rebuilt == 0
    assert bm.record_allocation(child, probe)
    assert child.offload_joint.state_floor == 36
    assert bm.state_pool_rebuilt == 1
    assert bm.allocate(child, probe.num_cached_blocks)
    assert not bm.take_state_maintenance_ops().checkpoint_restores
    _prefill(bm, child)
    bm.deallocate(child)


def test_no_checkpoint_is_kept_below_the_rebuilt_state_read_floor(managers):
    bm = managers(state_checkpoint_interval_tokens=BLOCK)
    parent = stateful_seq(TOKENS[:40])
    assert bm.allocate(parent, 0)
    bm.hash_blocks(parent, 40)
    parent.num_cached_tokens = 40
    bm.deallocate(parent)  # Plain local KV, without a completed state image.
    child = stateful_seq(TOKENS[:24] + [9] * 24)
    assert _admit(bm, child) == 6
    assert bm.checkpoint_cut(child, 24, 48) >= child.offload_joint.state_floor == 36
    _prefill(bm, child)
    chain = chained_block_hashes(child.token_ids, BLOCK, 0, 12, child.cache_seed)
    for boundary in range(1, 9):
        assert not bm.paged_state_checkpoints.contains(chain[boundary - 1])
    bm.deallocate(child)


def test_copied_prefix_also_resumes_without_a_checkpoint(managers):
    # Only the null block is private on the peer, so its KV is all shared.
    peer, bm = managers(share_ratio=63 / 64), managers()
    _parent(peer)
    child = stateful_seq(TOKENS[:24] + [9] * 24)
    assert _admit(bm, child) == 6
    assert bm.kv.umbp.blocks_fetched == 6
    assert child.offload_joint.state_floor == 36
    _prefill(bm, child)
    bm.deallocate(child)


@pytest.mark.parametrize(
    "overrides",
    [{"shared": False}, {"state_rebuild": None}, {"enable_prefix_caching": False}],
)
def test_ineligible_configuration_keeps_the_existing_gate(managers, overrides):
    bm = managers(**overrides)
    _parent(bm)
    child = stateful_seq(TOKENS[:24] + [9] * 24)
    assert _admit(bm, child) == 0
    assert child.offload_joint.state_floor == 0
    _prefill(bm, child)
    bm.deallocate(child)


def test_whole_pd_receive_keeps_its_kv_only_hit(managers):
    bm = managers()
    _parent(bm)
    bm._kv_connector = RECEIVING_CONNECTOR
    child = stateful_seq(TOKENS[:24] + [9] * 24)
    child.kv_transfer_params = {"do_remote_prefill": True}
    assert _admit(bm, child) == 6
    assert child.offload_joint.state_floor == 0
    assert bm.state_pool_rebuilt == 0
    bm.deallocate(child)


@pytest.mark.parametrize("suffix", [4, 7, 8, 9, 24])
@pytest.mark.parametrize("chunk", [3, 64])
def test_rebuilt_ring_bytes_match_full_prefill_with_production_slot_mapping(
    managers, suffix, chunk
):
    bm = managers()
    _parent(bm)
    child = stateful_seq(TOKENS[:24] + [9] * suffix)
    _admit(bm, child)
    size = WINDOW.first_entry(1) * BLOCK

    def write(start, step, initial):
        ring = np.full((size, 2), initial, dtype=np.int64)
        for begin in range(start, len(child), step):
            end = min(len(child), begin + step)
            positions = np.arange(begin, end)
            slots = WINDOW.context_slots(
                positions,
                np.zeros(end - begin, dtype=np.int64),
                np.array([end]),
                np.array([0]),
            )
            keep = slots >= 0
            # Deterministic row payloads; this checks physical ring writes,
            # not numerical model equivalence.
            values = np.column_stack((positions, child.token_ids[begin:end]))
            ring[slots[keep]] = values[keep]
        return ring[WINDOW.first_entry(0) * BLOCK :]

    expected = write(0, len(child), -1)
    rebuilt = write(child.num_cached_tokens, chunk, -7)
    np.testing.assert_array_equal(rebuilt, expected)
    _prefill(bm, child)
    bm.deallocate(child)
