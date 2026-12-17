# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1's draft window kept as per-request state over the UMBP pool,
in the UALink P/D deployment that runs it with the Mooncake Store today
(`test_draft_window_moriio_store`): P is a PP2 x TP1 kv_producer over MoRI-IO's
fabric in write mode, D a DP4 x TP1 kv_consumer, and beside MoRI-IO each runs
the `umbp_pool` connector (fabric, canonical, a share ratio of 1; P fetches, D
does not).

What the pool's side of that composition does: neither side refuses the
window; the runner takes it over a pool other ranks read; P hosts no state
tier, so its stage without the draft joins the checkpoints at no bytes; P's
checkpoint images are raw units in UMBP's part and a local hit restores from
them; and D keeps no image of what it receives, asks other pools for nothing
and holds block 0 as the null page.

CPU only, over the Python model of the UMBP L1 service.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_draft_window_state import _builder
from test_draft_window_state import _config as _window_config
from test_umbp_l1_pool import FakeL1, make_pool

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.pool import UmbpBlockPool, make_umbp_block_pool
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine import block_manager as bm_module
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.kv_block_pool import shared_pool_state_refusal
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_offload import state_tier_capability
from atom.model_engine.state_runtime import StateRuntime, StateTransfer
from atom.spec_decode import draft_window as dw

# The kit's kv-transfer-config of each side, with the pool beside MoRI-IO.
MORIIO = {
    "kv_connector": "moriio",
    "moriio_backend": "fabric",
    "moriio_mode": "write",
    "handshake_port": 6301,
}
POOL = {
    "kv_connector": "umbp_pool",
    "address": "unix:///tmp/umbp-l1/server.sock",
    "transport": "fabric",
    "layout": "canonical",
    "share_ratio": 1.0,
    "group": "m31",
}
BLOCK = 4
# Stage 0's view of the image the two stages agreed on: stage 1 holds the
# ring, in 9 units of its own size; stage 0 holds none of it.
JOINT = PagedStateCheckpointSpec(
    page_unit_bytes=10,
    slot_bytes=0,
    image_bytes=0,
    layout_id="pp2-joint:m31-window",
    pipeline_units=9,
    pipeline_op_bytes=85,
    pipeline_holders=(1,),
)
# The ring's rebuild, scaled to four-token blocks.
REBUILD = StateRebuild(tokens=16, resume_read_tokens=12)


def _multi(*connectors):
    return {"kv_connector": "multi", "connectors": list(connectors)}


def _p_config():
    config = _window_config()
    config.kv_transfer_config = _multi(
        {**MORIIO, "kv_role": "kv_producer"}, {**POOL, "node_id": "p", "fetch": True}
    )
    config.pipeline_parallel_size = 2
    return config


def _d_config():
    config = _window_config()
    config.kv_transfer_config = _multi(
        {**MORIIO, "kv_role": "kv_consumer"}, {**POOL, "node_id": "d", "fetch": False}
    )
    # -tp 4 before DP attention makes it four DP ranks of TP1.
    config.tensor_parallel_size = 4
    return config


@pytest.fixture
def no_mode_env(monkeypatch):
    monkeypatch.delenv("ATOM_MORIIO_MODE", raising=False)


def test_neither_side_refuses_the_window(no_mode_env):
    for config in (_p_config(), _d_config()):
        assert [name for name, _ in KVConnectorFactory.leaf_connectors(config)] == [
            "moriio",
            "umbp_pool",
        ]
        assert KVConnectorFactory.draft_window_state_blockers(config) == []
        assert dw.draft_window_refusal(config) is None


def test_the_runner_takes_the_window_over_a_shared_pool_and_no_other_copy():
    shared = SimpleNamespace(shares_blocks=True)
    window = StateTransfer.copy("dspark-window-v1:w4096r33")
    assert shared_pool_state_refusal(shared, window, _builder()) is None
    # A state whose checkpoint is the request's history (Kimi-K3's KDA).
    other = SimpleNamespace()
    assert "bounded replay" in shared_pool_state_refusal(shared, window, other)
    assert shared_pool_state_refusal(shared, StateTransfer.replay(), other) is None
    assert shared_pool_state_refusal(shared, StateTransfer.none(), other) is None
    local = SimpleNamespace(shares_blocks=False)
    assert shared_pool_state_refusal(local, window, other) is None


def test_p_hosts_no_state_tier_so_its_stage_without_the_draft_joins():
    """`ModelRunner._agree_pipeline_checkpoint_spec` refuses a stage holding no
    state only beside a state tier that keeps no empty image; P has none."""
    tier = state_tier_capability(_p_config())
    assert not tier.hosts_state_tier
    assert "multi lists no offload connector" in tier.reason


@pytest.fixture
def umbp_pools(monkeypatch):
    """`BlockManager` gets a `UmbpBlockPool` at a share ratio of 1 over one
    model of the L1 service; `fetch` and `parts` as the side runs it."""
    model = FakeL1()
    made = iter(range(16))

    def use(*, fetch, parts):
        def l1_pool(config, settings, num_blocks, **kwargs):
            return make_pool(
                model, f"rank{next(made)}", num_blocks, parts=parts, **kwargs
            )

        def make(config, num_blocks, *, on_evict=None, on_remap=None, **kwargs):
            pool = make_umbp_block_pool(
                config,
                UmbpPoolSettings(address="unix:///unused", fetch=fetch),
                num_blocks,
                on_evict=on_evict,
                on_remap=on_remap,
                reserve_null_block=kwargs.get("reserve_null_block", False),
            )
            pool.umbp.shares_content = fetch
            return pool

        monkeypatch.setattr(umbp_pool, "make_umbp_l1_pool", l1_pool)
        monkeypatch.setattr(bm_module, "make_block_pool", make)
        return model

    return use


def _block_manager(*, kv_connector=None, spec=JOINT, num_blocks=64):
    return BlockManager(
        MockConfig(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=num_blocks,
            enable_prefix_caching=True,
            pool_entries={"state": 4},
            state_checkpoint_interval_tokens=-1,
            state_rebuild=REBUILD,
        ),
        state_runtime=StateRuntime(
            transfer=StateTransfer.copy(spec.layout_id), checkpoint_spec=spec
        ),
        kv_connector=kv_connector,
    )


def _prefill(bm: BlockManager, seq: Sequence) -> list:
    """Admit `seq` and forward its prompt, cut where the checkpoints say;
    returns the maintenance ops of each forward's next batch, issued."""
    bm.allocate(seq, bm.can_allocate(seq))
    ops = [bm.take_state_maintenance_ops()]
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        start = seq.num_cached_tokens
        end = bm.checkpoint_cut(seq, start, seq.num_prompt_tokens) or (
            seq.num_prompt_tokens
        )
        bm.hash_blocks(seq, end - start, start_tokens=start)
        seq.num_cached_tokens = end
        bm.complete_previous_state_batch()
        ops.append(bm.take_state_maintenance_ops())
    bm.complete_previous_state_batch()
    return ops


def test_p_restores_a_local_image_from_raw_units_in_the_umbp_part(umbp_pools):
    model = umbp_pools(fetch=True, parts=2)
    bm = _block_manager()
    pool = bm.kv
    assert isinstance(pool, UmbpBlockPool) and pool.offset == 0
    assert pool.umbp._null_slot and pool.fences_pipeline_progress
    turn = list(range(100, 140))
    first = Sequence(turn, BLOCK, has_per_req_cache=True)
    stores = [op for ops in _prefill(bm, first) for op in ops.checkpoint_stores]
    # The prompt-end anchor, in the joint image's 9 units, none the null page.
    (store,) = stores
    assert len(store.unit_ids) == 9 and 0 not in store.unit_ids
    assert store.layout_id == JOINT.layout_id and store.total_bytes == 85
    assert all(pool.umbp._raw_unit_owner.get(u) for u in store.unit_ids)
    pool.flush()
    assert model.pools[pool.umbp.pool_id]["state"][0] == "H"
    bm.deallocate(first)

    second = Sequence(turn + [7] * 8, BLOCK, has_per_req_cache=True)
    hit = bm.can_allocate(second)
    assert hit * BLOCK == 36  # the anchor: the last block of the prompt it ended
    assert bm.allocate(second, hit)
    (restore,) = bm.take_state_maintenance_ops().checkpoint_restores
    assert restore.unit_ids == store.unit_ids
    assert restore.dst_slot == second.state_slot


class _Consumer(KVConnectorSchedulerBase):
    """D's P/D consumer: a receive writes the prompt's blocks and the ring."""

    def receive_rewrites_prefix(self, seq):
        return bool((seq.kv_transfer_params or {}).get("do_remote_prefill"))

    supplies_state = receive_rewrites_prefix


_Consumer.__abstractmethods__ = frozenset()


def test_d_keeps_no_image_asks_nothing_and_holds_the_null_block(umbp_pools):
    model = umbp_pools(fetch=False, parts=1)
    bm = _block_manager(
        kv_connector=_Consumer(),
        spec=PagedStateCheckpointSpec(10, 25, "dspark-window-v1:w12r4", image_bytes=25),
    )
    pool = bm.kv
    assert pool.umbp._null_slot and not pool.shares_content
    assert not pool.fences_pipeline_progress  # one part a rank
    for turn in range(2):
        seq = Sequence(list(range(48)), BLOCK, has_per_req_cache=True)
        seq.kv_transfer_params = {"do_remote_prefill": True}
        assert bm.receives_state_whole(seq)
        hit = bm.can_allocate(seq)
        assert hit == 0  # a receive rewrites every block it takes
        assert bm.allocate(seq, hit)
        bm.register_received_prefix(seq)
        seq.num_cached_tokens = seq.num_prompt_tokens
        while seq.num_tokens < 64:
            seq.append_token(500 + seq.num_tokens)
            bm.may_append(seq)
            bm.hash_decode_blocks(
                seq, seq.num_tokens, next_forward_tokens=1, snapshot_step=0
            )
        ops = bm.take_state_maintenance_ops()
        assert not ops.checkpoint_stores and not ops.checkpoint_restores
        bm.deallocate(seq)
    assert pool.umbp.copy_asks == 0 and pool.umbp.num_used == 0
    pool.flush()
    assert model.pools[pool.umbp.pool_id]["state"][0] == "H"
