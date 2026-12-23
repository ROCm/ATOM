# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The `umbp_pool` connector provides the KV pool; the engine asks connectors
for it before falling back to its own (atom/kv_transfer/pool)."""

import logging
import types

import pytest
import test_umbp_l1_pool as umbp_tests
from conftest import MockConfig, _MockHFConfig
from test_umbp_l1_pool import make_pool

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload.tier import PoolSharing
from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.connector import UmbpPoolConnectorScheduler
from atom.kv_transfer.pool.umbp.pool import UmbpBlockPool
from atom.kv_transfer.pool.umbp.report import kv_pool_report
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.kv_block_pool import LocalPoolMemory, make_pool_memory

ADDRESS = "unix:///tmp/umbp-l1/server.sock"
# The L1 service fixture, the Python model and then the real one.
l1 = umbp_tests.l1


def transfer(**extra):
    return {
        "kv_connector": "umbp_pool",
        "kv_connector_extra_config": {"address": ADDRESS, **extra},
    }


def config_with(kv_transfer_config, architectures=("DeepseekV41ForCausalLM",), tp=1):
    """A config the connector accepts unless told otherwise: DeepSeek-V4.1
    under data-parallel attention."""
    return MockConfig(
        kv_transfer_config=kv_transfer_config,
        hf_config=_MockHFConfig(list(architectures)),
        tensor_parallel_size=tp,
    )


class TestSettings:
    def test_defaults(self):
        s = UmbpPoolSettings.from_transfer_config(transfer())
        assert (s.address, s.namespace, s.group, s.fetch, s.share_ratio) == (
            ADDRESS,
            "atom",
            "",
            True,
            1.0,
        )
        assert s.session_migrate_margin is None

    def test_the_address_is_required(self):
        with pytest.raises(ValueError, match="address"):
            UmbpPoolSettings.from_transfer_config({"kv_connector": "umbp_pool"})

    @pytest.mark.parametrize("ratio", [-0.1, 1.5, "x"])
    def test_the_share_ratio_is_a_share(self, ratio):
        with pytest.raises(ValueError, match="share_ratio"):
            UmbpPoolSettings.from_transfer_config(transfer(share_ratio=ratio))

    def test_no_share_is_the_offload_not_the_pool(self):
        with pytest.raises(ValueError, match="host-memory offload"):
            UmbpPoolSettings.from_transfer_config(transfer(share_ratio=0))

    def test_fetch_accepts_text(self):
        assert not UmbpPoolSettings.from_transfer_config(transfer(fetch="false")).fetch


class TestRegistry:
    def test_registered_under_its_name(self):
        assert KVConnectorFactory.canonical_name("umbp_pool") == "umbp_pool"

    def test_routing_learns_that_ranks_load_from_each_other(self):
        sharing = KVConnectorFactory.pool_sharing(
            config_with(transfer(session_migrate_margin=0.1))
        )
        assert sharing == PoolSharing(0.1, "session_migrate_margin", copies=True)

    def test_no_fetching_means_no_loads_and_no_moves(self, caplog):
        from atom.kv_transfer.pool.umbp import connector

        connector._warn_unused_margin.cache_clear()
        with caplog.at_level(logging.WARNING, logger="atom"):
            sharing = KVConnectorFactory.pool_sharing(
                config_with(transfer(fetch=False, session_migrate_margin=0.1))
            )
        assert sharing == PoolSharing(None, "session_migrate_margin", copies=False)
        # The margin set is ignored, and says so.
        assert any(
            "session_migrate_margin is ignored" in r.getMessage()
            for r in caplog.records
        )

    def test_found_inside_multi(self):
        cfg = {
            "kv_connector": "multi",
            "connectors": [
                {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                transfer(),
            ],
        }
        assert KVConnectorFactory.pool_sharing(config_with(cfg)).copies

    def test_a_store_without_a_margin_leaves_routing_to_the_pool(self):
        """A Store's hook answers None with no margin; the pool beside it in
        a multi still sets the margin, and routing knows it came from the pool
        (credited the whole history as a routing estimate, not a Store load)."""
        store = {
            "kv_connector": "mooncake_store",
            "kv_role": "offload",
            "mooncake_store.master": "10.0.0.1:50051",
            "mooncake_store.metadata": "http://10.0.0.1:8080/metadata",
            "mooncake_store.local_hostname": "10.0.0.2",
        }
        pool = transfer(session_migrate_margin=0.1)
        config = config_with({"kv_connector": "multi", "connectors": [store, pool]})
        # Copied between ranks: no tier to load the history from.
        assert KVConnectorFactory.pool_sharing(config) == PoolSharing(
            0.1, "session_migrate_margin", copies=True
        )
        # The margin may sit on the Store instead: the pool's own answer
        # (no margin) does not compete with it, and the history loads from
        # the Store's offload tier.
        moving_store = {**store, "mooncake_store.session_migrate_margin": 0.2}
        config = config_with(
            {"kv_connector": "multi", "connectors": [transfer(), moving_store]}
        )
        sharing = KVConnectorFactory.pool_sharing(config)
        assert sharing == PoolSharing(
            0.2,
            "mooncake_store.session_migrate_margin",
            tier=KVConnectorFactory.offload_tier(config),
        )
        both = {"kv_connector": "multi", "connectors": [moving_store, pool]}
        with pytest.raises(ValueError, match="both set session_migrate_margin"):
            KVConnectorFactory.pool_sharing(config_with(both))

    def test_no_share_provides_and_shares_no_pool(self):
        config = config_with(transfer(share_ratio=0))
        assert KVConnectorFactory.pool_sharing(config) is None
        assert KVConnectorFactory.connector_name(config.kv_transfer_config) == (
            "umbp_offload"
        )

    def test_other_connectors_share_no_pool(self):
        cfg = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
        assert KVConnectorFactory.pool_sharing(config_with(cfg)) is None


class TestRouterReport:
    """What `/kv_event_sources` tells a router of the pool a rank's blocks live
    in: its backend, address, share group and transport, and the rank's
    `share_ratio` and `fetch` (`report.kv_pool_report`)."""

    @staticmethod
    def keyed(kv_transfer_config, **facts):
        """A config with the plain values a pool derives its group from."""
        return MockConfig(
            kv_transfer_config=kv_transfer_config,
            hf_config=_MockHFConfig(["DeepseekV41ForCausalLM"]),
            **{
                "model": "/models/v41",
                "kv_cache_dtype": "fp8",
                "index_cache_dtype": "fp8",
                "quant_config": types.SimpleNamespace(online_quant_config_raw=None),
                **facts,
            },
        )

    def test_reports_what_makes_a_share_group(self):
        config = config_with(transfer(group="g", share_ratio=0.5, fetch="false"))
        assert kv_pool_report(config) == {
            "backend": "umbp_pool",
            "address": ADDRESS,
            "group": "g",
            "transport": "ipc",
            "share_ratio": 0.5,
            "fetch": False,
        }

    def test_reports_the_group_the_pools_derive(self):
        config = self.keyed(transfer())
        report = kv_pool_report(config)
        settings = UmbpPoolSettings.from_transfer_config(transfer())
        assert report["group"] == umbp_pool.share_group_for(config, settings)
        assert report["group"].startswith("atom-")
        assert (report["share_ratio"], report["fetch"]) == (1.0, True)
        # Another engine of the same model and KV format on the server reports
        # the same group, whatever it names its pools; another format, another.
        peer = self.keyed(transfer(namespace="p1"))
        assert kv_pool_report(peer)["group"] == report["group"]
        other = self.keyed(transfer(), kv_cache_dtype="bf16")
        assert kv_pool_report(other)["group"] != report["group"]

    def test_a_fabric_group_is_reported_alike_by_every_tray(self):
        """Trays whose L1 services peer report one group, derived from the
        setting and the KV format, each with its own address and node."""
        trays = [
            self.keyed(
                transfer(
                    address=address, transport="fabric", node_id=node, group="v41"
                ),
                index_cache_layout="split",
            )
            for address, node in (("10.0.0.10:29620", "a"), ("10.0.0.11:29620", "b"))
        ]
        a, b = (kv_pool_report(tray) for tray in trays)
        assert (a["transport"], b["transport"]) == ("fabric", "fabric")
        assert a["group"] == b["group"] and a["group"].startswith("v41:atom-")
        assert (a["address"], b["address"]) == ("10.0.0.10:29620", "10.0.0.11:29620")

    def test_found_inside_multi(self):
        cfg = {
            "kv_connector": "multi",
            "connectors": [
                {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                transfer(group="g"),
            ],
        }
        assert kv_pool_report(config_with(cfg))["group"] == "g"

    def test_other_connectors_report_no_pool(self):
        cfg = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
        assert kv_pool_report(config_with(cfg)) is None
        assert kv_pool_report(config_with({})) is None


class TestProvidesThePool:
    @pytest.fixture
    def shared_pools(self, l1, monkeypatch):
        made = []

        def make(config, settings, num_blocks, **kwargs):
            made.append(num_blocks)
            return make_pool(l1, f"conn{len(made)}", num_blocks, **kwargs)

        monkeypatch.setattr(umbp_pool, "make_umbp_l1_pool", make)
        return made

    def test_whole_pool_by_default(self, shared_pools):
        # The same pool at every ratio: at 1 its private part is empty.
        conn = UmbpPoolConnectorScheduler(config_with(transfer()))
        pool = conn.make_block_pool(None, 8)
        assert isinstance(pool, UmbpBlockPool)
        assert pool.offset == 0 and pool.private.num_blocks == 0
        assert shared_pools == [8]

    def test_a_share_ratio_splits_the_pool(self, shared_pools):
        conn = UmbpPoolConnectorScheduler(config_with(transfer(share_ratio=0.25)))
        pool = conn.make_block_pool(None, 8)
        assert isinstance(pool, UmbpBlockPool)
        assert pool.offset == 6 and shared_pools == [2]

    def test_block_manager_takes_the_connectors_pool(self, shared_pools):
        cfg = MockConfig(
            num_kvcache_blocks=16, kv_cache_block_size=4, enable_prefix_caching=True
        )
        conn = UmbpPoolConnectorScheduler(config_with(transfer(share_ratio=0.5)))
        bm = BlockManager(cfg, kv_connector=conn)
        assert isinstance(bm.kv, UmbpBlockPool)

    def test_without_a_providing_connector_the_pool_is_atoms(self):
        cfg = MockConfig(
            num_kvcache_blocks=16, kv_cache_block_size=4, enable_prefix_caching=True
        )
        # A connector that moves KV but provides no pool (the base class's answer).
        mover = types.SimpleNamespace(make_block_pool=lambda *a, **k: None)
        assert isinstance(BlockManager(cfg, kv_connector=mover).kv, BlockPool)
        assert isinstance(BlockManager(cfg).kv, BlockPool)

    def test_runner_memory_falls_back_to_its_own(self):
        assert isinstance(make_pool_memory(None, 0, kv_connector=None), LocalPoolMemory)

        class Provider:
            def kv_pool_memory(self, config, rank):
                return "theirs"

        assert make_pool_memory(None, 0, kv_connector=Provider()) == "theirs"


class TestRefusedAtStartup:
    def config(self, architectures, tp=1):
        return config_with(transfer(), architectures, tp)

    def test_a_model_without_the_pool_layout(self):
        with pytest.raises(ValueError, match="supports"):
            UmbpPoolConnectorScheduler(self.config(["LlamaForCausalLM"]))

    def test_tensor_parallel_attention(self):
        with pytest.raises(ValueError, match="data-parallel attention"):
            UmbpPoolConnectorScheduler(self.config(["DeepseekV41ForCausalLM"], tp=2))

    def test_deepseek_v41_under_dp_attention(self):
        UmbpPoolConnectorScheduler(self.config(["DeepseekV41ForCausalLM"]))


class TestShareCacheRouting:
    """`--dp-load-balance share_cache` over a pool the ranks share: no offload
    tier, but a rank loads a prefix another rank holds from its pool."""

    def build(self, kv_transfer_config):
        from threading import Lock

        from atom.model_engine.dp_routing.backlog import BacklogLedger
        from atom.model_engine.engine_core_mgr import CoreManager

        mgr = CoreManager.__new__(CoreManager)
        mgr.local_engine_count = mgr.global_engine_count = 2
        mgr._rank_tokens = [0, 0]
        mgr._seq_load = {}
        mgr._lb_lock = Lock()
        mgr._backlog = BacklogLedger(2)
        mgr._dp_session_affinity_enabled = False
        mgr._dp_lb_strategy = "share_cache"
        mgr._dp_lb_req_equiv = 512
        cfg = config_with(kv_transfer_config)
        cfg.dp_load_balance = "share_cache"
        cfg.enable_prefix_caching = True
        return mgr._build_prefix_router(cfg)

    def test_the_router_counts_on_other_ranks_pools(self):
        from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

        router = self.build(transfer())
        assert isinstance(router, ShareCacheRouter)
        assert router.tier.loads and router.tier.min_load_tokens == 0

    def test_a_shared_pool_keeps_the_backlog_rule(self):
        """The lockstep constants were fitted on a Mooncake Store, not here."""
        from atom.model_engine.dp_routing.share_cache import SharedWorkPlacement

        placement = self.build(transfer()).placement
        assert isinstance(placement, SharedWorkPlacement)
        assert placement.req_equiv == 512

    def test_without_fetching_there_is_nothing_to_route_on(self):
        with pytest.raises(ValueError, match="shares and loads from"):
            self.build(transfer(fetch=False))


@pytest.mark.parametrize("ratio", [0, 0.5])
def test_umbp_store_prefixed_keys_are_refused(ratio):
    cfg = {
        "kv_connector": "umbp_pool",
        "kv_connector_extra_config": {
            "address": "unix:///tmp/s.sock",
            "share_ratio": ratio,
            "umbp_store.chunk_tokens": 512,
        },
    }
    with pytest.raises(ValueError, match="plain keys"):
        KVConnectorFactory.backend_name(cfg)
