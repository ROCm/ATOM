# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which connector hosts the KDA state tier, and what it answers
(`state_offload._STATE_TIER_PROFILES`).

LMCache's ``lmcache_offload`` and UMBP's ``umbp_store`` both host it; the
engine reads the joint KV leg's chunk grid, the touch-verification window and
the index's image budget from the backend that does, and nominates a READY
checkpoint only to a tier that stores at READY (UMBP's eager save policy, not
its lazy one).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from conftest import MockConfig

from atom.kv_transfer.offload.umbp_store.config import parse_umbp_store_config
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.state_offload import (
    state_tier_capability,
    state_tier_chunk_tokens,
    state_tier_cpu_entries,
    state_tier_verified_for_s,
)
from atom.model_engine.state_runtime import StateRuntime, StateTransfer

K3 = SimpleNamespace(
    model_type="kimi_linear", architectures=["KimiLinearForCausalLM"], sliding_window=0
)


def _umbp(policy="lazy", role="offload", **settings):
    extra = {
        "umbp_store.address": "unix:///tmp/umbp-test/server.sock",
        "umbp_store.chunk_tokens": 128,
        "umbp_store.save_policy": policy,
    }
    extra.update({f"umbp_store.{k}": v for k, v in settings.items()})
    return {
        "kv_connector": "umbp_store",
        "kv_role": role,
        "kv_connector_extra_config": extra,
    }


def _multi(*subs):
    return {
        "kv_connector": "multi",
        "connectors": [{"kv_connector": "moriio", "kv_role": "kv_producer"}, *subs],
    }


def _config(kvc, *, pp=1, hf=K3, **fields):
    return MockConfig(
        kv_transfer_config=kvc,
        hf_config=hf,
        pipeline_parallel_size=pp,
        **fields,
    )


@pytest.mark.parametrize("composite", [False, True], ids=["alone", "multi"])
@pytest.mark.parametrize("policy", ["lazy", "eager"])
def test_umbp_hosts_kimi_k3s_state_tier(composite, policy):
    kvc = _umbp(policy)
    cap = state_tier_capability(_config(_multi(kvc) if composite else kvc, pp=8))
    assert cap.can_store_state and cap.can_load_state and cap.reason == ""
    assert cap.backend == "umbp_store"
    # A lazy tier leases the images it wants as their KV leaves HBM.
    assert cap.nominate_at_ready is (policy == "eager")


def test_the_joint_grid_and_the_trust_window_are_umbps():
    assert state_tier_chunk_tokens(_config(_multi(_umbp()))) == 128
    # The trust window is its own setting: sizing the index leaves it alone.
    for budget in (8, 128, 375, 1000):
        config = _config(_multi(_umbp(state_budget_gib=budget)))
        assert state_tier_verified_for_s(config) == 32.0
    config = _config(_multi(_umbp(state_budget_gib=375, state_verified_for_s=12.5)))
    assert state_tier_verified_for_s(config) == 12.5


def test_a_bad_umbp_trust_window_is_refused():
    with pytest.raises(ValueError, match="state_verified_for_s"):
        parse_umbp_store_config(
            _umbp(state_verified_for_s=0)["kv_connector_extra_config"]
        )
    parsed = parse_umbp_store_config(_umbp()["kv_connector_extra_config"])
    assert parsed.state_verified_for_s == 32.0 and parsed.state_budget_gib == 128.0


def test_the_index_counts_the_umbp_state_budget_across_the_stages():
    spec = PagedStateCheckpointSpec(
        3 << 20, 3 << 20, "img", image_bytes=3 << 20
    ).for_pipeline("pp8-joint:test", 1, 16 << 20)
    config = _config(_umbp(state_budget_gib=4), pp=8)
    # 4 GiB per worker, eight stages, 16 MiB a joint image.
    assert state_tier_cpu_entries(spec, config) == (4 << 30) * 8 // (16 << 20)


def test_umbp_hosts_no_state_tier_for_other_layouts():
    plain = SimpleNamespace(model_type="x")
    qwen = state_tier_capability(
        _config({**_umbp(), "offload_layout": "qwen"}, hf=plain)
    )
    assert not qwen.hosts_state_tier
    assert "'qwen' offloads no state on 'umbp_store'" in qwen.reason
    dense = state_tier_capability(_config(_umbp(), hf=plain))
    assert not dense.hosts_state_tier and "'dense'" in dense.reason


def test_two_offload_backends_in_one_multi_are_refused():
    lmcache = {"kv_connector": "lmcache_offload", "kv_role": "offload"}
    with pytest.raises(ValueError, match="at most one"):
        state_tier_capability(_config(_multi(lmcache, _umbp())))


def test_lmcache_still_nominates_at_ready():
    cap = state_tier_capability(
        _config({"kv_connector": "lmcache_offload", "kv_role": "offload"})
    )
    assert cap.hosts_state_tier and cap.nominate_at_ready
    assert cap.backend == "lmcache_offload"


def _bm(policy):
    spec = PagedStateCheckpointSpec(32, 32, "store", image_bytes=25)
    spec = spec.for_pipeline("pp2-joint:store", 1, 40)
    cfg = _config(
        _multi(_umbp(policy)),
        enable_prefix_caching=True,
        num_kvcache_blocks=64,
        kv_cache_block_size=4,
        pool_entries={"state": 4, "state_checkpoint": 4},
        pool_entries_per_req={"state": 1},
    )
    return BlockManager(
        cfg,
        state_runtime=StateRuntime(
            transfer=StateTransfer.copy(spec.layout_id), checkpoint_spec=spec
        ),
    )


@pytest.mark.parametrize("policy", ["lazy", "eager"])
def test_a_ready_checkpoint_is_nominated_only_to_an_eager_umbp_tier(policy):
    bm = _bm(policy)
    assert bm.state_offload is not None
    assert bm._joint_chunk_tokens == 128
    store = bm.paged_state_checkpoints.store
    assert store.begin_store(11, src_slot=0) is not None
    store.complete_inflight()
    assert store.contains(11)
    stores = bm.take_state_stores(4)
    if policy == "lazy":
        assert stores == [] and not store._offload_sink
    else:
        assert [op.prefix_hash for op, _units in stores] == [11]


def test_a_lazy_tier_leases_a_ready_image_and_a_reclaimed_lease_is_forfeited():
    bm = _bm("lazy")
    store = bm.paged_state_checkpoints.store
    assert store.begin_store(11, src_slot=0) is not None
    store.complete_inflight()
    op, _units = bm.lease_state_store(11, 4)
    assert op.prefix_hash == 11 and bm.state_offload.stores_attempted == 1
    assert bm.lease_state_store(11, 4) is None  # one store of an image at a time
    bm.release_state_store_source(op)
    bm.settle_state_store(op, ok=True)
    assert 11 in bm.state_offload.hashes
    # Past the abandon window the lease is taken back like a nomination, and
    # a late success is not trusted.
    op, _units = bm.lease_state_store(11, 4)
    assert bm.reclaim_stale_state_store_pins(1e-9) == 1
    bm.settle_state_store(op, ok=True)
    assert bm.state_offload.stores_untrusted == 1
    assert bm.lease_state_store(12, 4) is None  # no such image
