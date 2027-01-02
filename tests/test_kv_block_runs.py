# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An admission's fresh blocks in one call (`KVBlockPool.take_fresh`): the blocks,
evictions and events of taking them one by one. Two managers under the same random
work (`churn`), one over a pool that hands out no runs, have to stay equal."""

from types import SimpleNamespace

import pytest
from test_admission_host_overhead import BLOCK, admit, churn, prefix_config, published
from test_muse_swa_window import make_bm as make_window_manager
from test_state_checkpoint import (
    PAGED_COPY_RUNTIME,
    ckpt_config,
    make_block_manager,
    stateful_seq,
)
from test_umbp_l1_pool import FakeL1, cache, make_pool, toks
from test_umbp_pool_connector import config_with, transfer

from atom.distributed.kv_events import BlockRemoved
from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.connector import UmbpPoolConnectorScheduler
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.sequence import Sequence


def _manager(shape, **config):
    size = {"num_kvcache_blocks": 64, "kv_events_config": SimpleNamespace(enable=True)}
    if shape == "slot checkpoints":
        return make_block_manager(ckpt_config(**size, pool_entries={"state": 16}))
    if shape == "page checkpoints":
        config = ckpt_config(**size, **config)
        return make_block_manager(config, state_runtime=PAGED_COPY_RUNTIME)
    connector = None
    if shape.startswith("umbp"):
        ratio = 0.5 if shape == "umbp split" else 1.0
        connector = UmbpPoolConnectorScheduler(config_with(transfer(share_ratio=ratio)))
    return BlockManager(
        prefix_config(**size),
        retain_waiting_prefix=shape == "retained",
        kv_connector=connector,
    )


@pytest.mark.parametrize(
    "shape, runs",
    [
        ("own", True),
        ("slot checkpoints", True),
        ("page checkpoints", True),
        ("umbp", True),
        ("slru", False),
        ("retained", False),
        ("umbp split", False),
    ],
)
def test_the_same_requests_leave_the_same_pool(monkeypatch, shape, runs):
    def l1_pool(config, settings, num_blocks, **kwargs):
        return make_pool(FakeL1(), "rank", num_blocks, **kwargs)

    monkeypatch.setattr(umbp_pool, "make_umbp_l1_pool", l1_pool)
    monkeypatch.setenv("ATOM_PREFIX_CACHE_POLICY", "slru" if shape == "slru" else "lru")
    stateful = shape.endswith("checkpoints")
    for seed in range(3):
        (bm, _), (run_log, loop_log) = churn(
            lambda: _manager(shape),
            stateful_seq if stateful else lambda tokens: Sequence(tokens, BLOCK),
            seed,
        )
        assert run_log == loop_log
        assert bm.total_evicted_blocks > 50
        orphaned = bm.state_checkpoint_fates()["checkpoints_orphaned"]
        assert (orphaned > 0) is stateful
        assert (bm.kv.take_fresh(1000) is not None) is runs  # more than are free


def test_a_pool_that_gives_no_run_hears_the_demand_at_once(monkeypatch):
    """A UMBP pool then asks the server once for all three blocks."""
    bm, asked = _manager("own"), []
    monkeypatch.setattr(bm.kv, "take_fresh", lambda count: None)
    monkeypatch.setattr(bm.kv, "prepare", asked.append)
    bm.allocate(Sequence(list(range(3 * BLOCK)), BLOCK), 0)
    assert asked == [3]


@pytest.mark.parametrize("filed", ["pending", "staged", "copying"])
def test_an_image_that_is_not_ready_goes_with_its_hash(filed):
    """Its block is evicted before the image is stored: nothing could resume
    from it, so it is given up."""
    bm = _manager("page checkpoints", state_checkpoint_interval_tokens=-1)
    images = bm.paged_state_checkpoints
    tokens = list(range(40 * BLOCK))
    published(tokens, bm)
    h = bm.prefix_hash_chain(Sequence(tokens, BLOCK), [], 40)[-1]  # evicted first
    keeper = stateful_seq([900] * BLOCK)
    admit(bm, keeper)
    if filed == "staged":
        images.checkpoint_when_scheduled(keeper, h, BLOCK)
    else:
        images.checkpoint(keeper, 1, h)
    if filed == "copying":
        bm.take_state_maintenance_ops()
    assert bm.allocate(stateful_seq(list(range(1000, 1000 + 56 * BLOCK))), 0)
    assert bm.kv.lookup(h) == -1 and images.checkpoints_orphaned == 1


def test_a_run_without_an_image_is_in_the_change_log():
    """A memoised walk reads there which hashes went since it was made."""
    images = _manager("page checkpoints").paged_state_checkpoints
    images.unindex_many((11, 12))
    assert images.store.changed_since(0) == {11, 12}
    assert images.store.changed_since(1) == {12}


def test_the_evictions_of_two_admissions_are_one_event():
    bm = published(range(64 * BLOCK), _manager("own"))
    bm.take_events()
    bm._fresh_block = None  # no block is taken by itself
    for start, blocks in ((1000, 6), (2000, 7)):
        tokens = list(range(start, start + blocks * BLOCK))
        assert bm.allocate(Sequence(tokens, BLOCK), 0)
    (event,) = bm.take_events()
    assert type(event) is BlockRemoved and len(set(event.block_hashes)) == 13


def test_a_block_with_a_window_page_drops_it():
    """Hybrid sliding-window KV: the prompt that takes an evicted block gets a
    page of its own, not the one that describes the block's old content."""
    bm = make_window_manager(20)
    pages = set()
    for start in (0, 1000):
        seq = Sequence(list(range(start, start + 20 * BLOCK)), BLOCK)
        assert bm.allocate(seq, 0)
        _, assigned = bm.swa_prepare([(seq, 0, 20 * BLOCK)])
        pages.update(map(int, assigned))
        bm.hash_blocks(seq, 20 * BLOCK)
        bm.deallocate(seq)
    assert len(pages) == 40


def test_a_block_filled_since_it_was_listed_vacant_waits_its_turn():
    pool = BlockPool(num_blocks=4)
    pool.claim(2)
    pool.free(2)  # empty still, and listed twice now: handed out once
    pool.claim(1)
    pool.publish(1, 7, toks(7))
    pool.free(1)
    assert pool.take_fresh(9) == ([0, 2, 3, 1], [7])
    assert pool.num_free == 0


@pytest.mark.parametrize(
    "grant, error",
    [(([3], []), AssertionError), (([0], [b"\7" * 8]), RuntimeError)],
    ids=["a block held here", "other content evicted"],
)
def test_a_umbp_grant_that_contradicts_this_view_is_an_error(grant, error):
    """Served on, the block would hold another prompt's KV."""
    pool = make_pool(FakeL1(), "view", 4)
    cache(pool, [1, 2, 3])
    assert pool.take_fresh(1) == ([3], [])
    pool._client.allocate = lambda *args: grant
    with pytest.raises(error):
        pool.take_fresh(1)
