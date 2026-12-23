# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A prefix another pool copies in, for a DSpark draft window kept as state.

A copied block carries no ring, so the state gate keeps a hit only up to an
image this rank holds. The ring holds a request's trailing positions alone,
so a prefill from a fresh slot `StateRebuild.tokens` before the prompt's end
writes all of it: past the last image, a copied prefix resumes on a rebuilt
state, as the Mooncake Store's joint load resumes tier KV
(`BlockManager._pool_rebuild`, the counterpart of `_joint_kv_boundary`'s
rebuild). The same rule bounds both: the rebuild rung lies past the blocks
held here before the copy, as the joint one past the HBM hit. And the ask of
other pools stops where a hit can resume (`_pool_ask_bounds`), so a linear
conversation does not copy the decode tail D published, and the demand rung
counts only the blocks held before the copy.

On the Python model of the UMBP L1 service, two engine ranks: P, which keeps
the window over a pool that fetches, and another rank that publishes.
"""

# Pytest discovers the imported fixture by its original name.
# ruff: noqa: F811

from __future__ import annotations

from conftest import MockConfig
from test_draft_window_umbp import _block_manager, umbp_pools  # noqa: F401
from test_umbp_l1_pool import count_fetches, land, settle

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.sequence import Sequence

BLOCK = 4
# Three units an image; the window's ring rebuilt in 16 tokens, read back 12.
SPEC = PagedStateCheckpointSpec(10, 25, "dspark-window-v1:w12r4", image_bytes=25)
TOKENS = list(range(1000, 1080))  # 20 blocks of a conversation's text


def _ranks(umbp_pools):
    """P keeps the window; the other rank publishes plain KV."""
    umbp_pools(fetch=True, parts=1)
    p = _block_manager(spec=SPEC)
    other = BlockManager(
        MockConfig(
            kv_cache_block_size=BLOCK, num_kvcache_blocks=64, enable_prefix_caching=True
        )
    )
    return p, other


def _publish(bm: BlockManager, tokens: list[int]) -> None:
    """Compute `tokens` on `bm`'s rank, copying nothing in from other pools,
    and leave them cached and readable."""
    seq = Sequence(tokens, BLOCK)
    bm.copies_suppressed = True
    try:
        bm.allocate(seq, bm.can_allocate(seq))
    finally:
        bm.copies_suppressed = False
    bm.hash_blocks(seq, len(tokens))
    bm.deallocate(seq)
    settle(bm.kv.umbp)


def _window_seq(tokens: list[int]) -> Sequence:
    return Sequence(tokens, BLOCK, has_per_req_cache=True)


def _admit(bm: BlockManager, seq: Sequence) -> int:
    """Ask other pools as admission does, wait for the copy, admit."""
    bm.shared_prefix_pending(seq)
    land(bm, seq)
    hit = bm.can_allocate(seq)
    assert hit >= 0 and bm.allocate(seq, hit)
    return hit


def _prefill(bm: BlockManager, seq: Sequence) -> None:
    """Forward an admitted prompt, cut where checkpoints are kept, and let
    each forward's checkpoint copy ride the next batch."""
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        start = seq.num_cached_tokens
        end = bm.checkpoint_cut(seq, start, seq.num_prompt_tokens)
        end = end or seq.num_prompt_tokens
        bm.hash_blocks(seq, end - start, start_tokens=start)
        seq.num_cached_tokens = end
        bm.take_state_maintenance_ops()
        bm.complete_previous_state_batch()


def test_a_prefix_copied_past_the_last_image_resumes_on_a_rebuilt_state(
    umbp_pools,
):
    p, other = _ranks(umbp_pools)
    _publish(other, TOKENS[:48])
    asked = []
    count_fetches(p, asked)
    seq = _window_seq(TOKENS[:48] + [7] * 8)  # 14 blocks; P holds none of it
    hit = _admit(p, seq)
    # Asked as far as the rebuild rung, 16 tokens before the end: 10 blocks
    # of the 13 a hit could reach.
    assert asked == [10] and p.pool_ask_capped_blocks == 3
    assert p.kv.umbp.blocks_fetched == 10
    # No image anywhere: the hit resumes there on a fresh slot.
    assert hit == 10 and seq.num_cached_tokens == 40
    assert seq.offload_joint.state_floor == 40 + 12
    assert seq.offload_joint.boundary_hash == -1
    assert not p.take_state_maintenance_ops().checkpoint_restores
    funnel = p.checkpoint_funnel()
    assert funnel["state_pool_rebuilt"] == 1
    assert funnel["joint_boundaries"] == 0 and funnel["state_rebuilt"] == 0
    assert funnel["pool_copy_blocks_unclaimed"] == 0
    # Its own prompt end is kept: at the floor, never below it.
    _prefill(p, seq)
    assert seq.last_checkpoint_pos == 52
    assert p.paged_state_checkpoints.checkpoints_kept == 1


def test_the_rebuild_stays_past_the_blocks_held_before_the_copy(
    umbp_pools,
):
    p, other = _ranks(umbp_pools)
    _publish(other, TOKENS[:48])
    _publish(p, TOKENS[:40])  # P holds 10 blocks, no image among them
    asked = []
    count_fetches(p, asked)
    seq = _window_seq(TOKENS[:48] + [7] * 8)
    # The rebuild rung (10) is within what P holds: nothing past it could
    # resume, so nothing is asked, and the hit is the gate's, an HBM hit's.
    assert _admit(p, seq) == 0
    assert asked == [] and p.pool_ask_capped_blocks == 3
    assert seq.offload_joint.state_floor == 0
    assert p.checkpoint_funnel()["state_pool_rebuilt"] == 0


def test_a_rebuild_rung_past_the_blocks_held_here_takes_the_copy(
    umbp_pools,
):
    p, other = _ranks(umbp_pools)
    _publish(other, TOKENS[:48])
    _publish(p, TOKENS[:32])  # 8 blocks here
    asked = []
    count_fetches(p, asked)
    seq = _window_seq(TOKENS[:48] + [7] * 8)
    assert _admit(p, seq) == 10
    assert asked == [2] and p.kv.umbp.blocks_fetched == 2


def test_an_image_past_the_rebuild_rung_is_restored_instead(umbp_pools):
    p, other = _ranks(umbp_pools)
    _publish(other, TOKENS[:48])
    first = _window_seq(TOKENS[:48])
    _admit(p, first)
    _prefill(p, first)  # its prompt-end image: 44 tokens, block 11
    p.deallocate(first)
    image = chained_block_hashes(TOKENS, BLOCK, 0, 11, -1)[-1]
    assert p.paged_state_checkpoints.contains(image)
    # P loses the head of the prompt but not the image's block.
    pool = p.kv
    chain = chained_block_hashes(TOKENS, BLOCK, 0, 12, -1)
    held = [pool.lookup(h) for h in chain[1:11]]
    pool.claim_many(held)
    taken = []
    while pool.lookup(chain[0]) != -1:
        taken.append(pool.pop())
        pool.allocate(taken[-1])
    for block_id in held + taken:
        pool.free(block_id)
    assert p.paged_state_checkpoints.contains(image)

    asked = []
    count_fetches(p, asked)
    seq = _window_seq(TOKENS[:48] + [7] * 8)
    # The image rung (11) lies past the rebuild rung (10): asked that far.
    assert _admit(p, seq) == 11
    assert asked == [11]
    assert seq.offload_joint.state_floor == 0
    (restore,) = p.take_state_maintenance_ops().checkpoint_restores
    assert restore.dst_slot == seq.state_slot


def test_a_linear_turn_after_d_published_its_decode_copies_no_tail_and_cuts_no_demand(
    umbp_pools,
):
    """Turn 1 is prefilled on P (its prompt-end image) and decoded on D, which
    publishes the prompt and its answer. Turn 2 resends both and a short user
    turn: P asks only up to the rebuild rung, resumes there, and cuts no
    chunk for a demand."""
    p, d = _ranks(umbp_pools)
    prompt, answer, user = TOKENS[:40], TOKENS[40:60], [7] * 8
    first = _window_seq(prompt)
    _admit(p, first)
    _prefill(p, first)
    p.deallocate(first)
    _publish(d, prompt + answer)  # D's receive, then its decode

    asked = []
    count_fetches(p, asked)
    seq = _window_seq(prompt + answer + user)  # 68 tokens: n = 16
    # P holds the prompt's 10 blocks; the rebuild rung is (68 - 16) / 4 = 13.
    hit = _admit(p, seq)
    assert asked == [3] and p.kv.umbp.blocks_fetched == 3
    assert hit == 13 and seq.offload_joint.state_floor == 52 + 12
    _prefill(p, seq)
    funnel = p.checkpoint_funnel()
    assert funnel["demands_recorded"] == 0 and funnel["chunks_cut_for_demand"] == 0
    assert funnel["pool_copy_blocks_unclaimed"] == 0
    assert funnel["pool_ask_capped_blocks"] == 3 + 3  # both turns' asks


def test_the_demand_counts_only_blocks_held_before_the_copy(umbp_pools):
    p, other = _ranks(umbp_pools)
    _publish(other, TOKENS[:60])
    head = _window_seq(TOKENS[:24])
    _admit(p, head)
    _prefill(p, head)  # an image at 20 tokens, block 5
    p.deallocate(head)
    _publish(p, TOKENS[:40])  # 10 blocks held here

    short = _window_seq(TOKENS[:52] + [7] * 4)  # rebuild rung 10: nothing asked
    assert p.shared_prefix_pending(short) is False
    longer = _window_seq(TOKENS[:60] + [7] * 8)  # rebuild rung 13: 3 copied
    _admit(p, longer)
    # `short` now walks into the three blocks `longer` copied in, past the 10
    # it held when it asked; its hit stays at the image, and its demand at
    # what it held: the copied blocks are no reuse a checkpoint here buys.
    assert p.can_allocate(short) == 5
    assert short.num_compressed_hit_blocks == 13
    assert short.num_wanted_hit_blocks == 10
    assert short.checkpoint_demand_pos == 40


def test_without_the_window_the_ask_and_hit_are_unchanged(umbp_pools):
    umbp_pools(fetch=True, parts=1)
    config = MockConfig(
        kv_cache_block_size=BLOCK, num_kvcache_blocks=64, enable_prefix_caching=True
    )
    p, other = BlockManager(config), BlockManager(config)
    _publish(other, TOKENS[:48])
    asked = []
    count_fetches(p, asked)
    seq = Sequence(TOKENS[:48] + [7] * 8, BLOCK)
    assert _admit(p, seq) == 12
    assert asked == [13]
    funnel = p.checkpoint_funnel()
    assert "state_pool_rebuilt" not in funnel and "pool_ask_capped_blocks" not in funnel
