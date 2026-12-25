# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The `umbp_pool` connector provides the KV pool; the engine asks connectors
for it before falling back to its own (atom/kv_transfer/pool)."""

import logging
import time
import types

import pytest
import test_umbp_l1_pool as umbp_tests
from conftest import MockConfig, _MockHFConfig
from test_umbp_l1_pool import make_pool

from atom.distributed.kv_events import BlockRemoved, BlockStored
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload.tier import PoolSharing
from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.connector import UmbpPoolConnectorScheduler
from atom.kv_transfer.pool.umbp.pool import UmbpBlockPool
from atom.kv_transfer.pool.umbp.report import kv_pool_report
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine.block_manager import BlockManager, chained_block_hashes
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

    def test_a_store_is_refused_with_fabric(self):
        """The miss report reads a probe's count against one UMBP server. A
        fabric group names no store, and so reports none and no miss."""
        fabric = {"transport": "fabric", "node_id": "a", "group": "v41"}
        with pytest.raises(ValueError, match="store='dram' is refused with transport"):
            UmbpPoolSettings.from_transfer_config(transfer(store="DRAM", **fabric))
        # Unset or empty, no store is named: fabric stands.
        for extra in ({}, {"store": ""}):
            settings = UmbpPoolSettings.from_transfer_config(
                transfer(**fabric, **extra)
            )
            assert (settings.transport, settings.store) == ("fabric", "")
        # One server: the store stands.
        ipc = UmbpPoolSettings.from_transfer_config(transfer(store="dram"))
        assert (ipc.transport, ipc.store) == ("ipc", "dram")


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

    def test_reports_the_store_under_the_pools_when_the_connector_names_one(self):
        """The server's backing store is the connector's `store` setting: the
        report carries it only then, and nothing else is a store."""
        assert "store" not in kv_pool_report(config_with(transfer(group="g")))
        unnamed = config_with(transfer(group="g", store=""))
        assert "store" not in kv_pool_report(unnamed)
        report = kv_pool_report(config_with(transfer(group="g", store="DRAM")))
        assert report["store"] == "dram"
        settings = UmbpPoolSettings.from_transfer_config(transfer(store="dram"))
        assert settings.store == "dram"
        # Any other value is refused, "none" too: empty is what names no store.
        for unknown in ("ssd", "none"):
            with pytest.raises(ValueError, match="store"):
                UmbpPoolSettings.from_transfer_config(transfer(store=unknown))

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


class TestStoreMissesOnTheConnectorsPool:
    """The miss report on the pool an engine runs: `BlockManager` over the
    `UmbpBlockPool` the connector builds, whose L1 part `make_umbp_l1_pool`
    sets up from the `store` setting. Only the connection to the UMBP server
    is replaced (`_connect`), by the Python model of the service; the model
    keeps no store, so what no pool of the group holds is a miss."""

    NUM_BLOCKS = 32

    @pytest.fixture
    def rank(self, monkeypatch):
        """`rank(dp_rank, kv_events=True, **extra)`: one engine rank's block
        manager, its pool built by the connector, on one server model."""
        client = umbp_tests.FakeL1()
        hold, release, publish = umbp_tests.OPS
        module = types.SimpleNamespace(
            OP_HOLD=hold, OP_RELEASE=release, OP_PUBLISH=publish
        )
        monkeypatch.setattr(umbp_pool, "_connect", lambda settings: (module, client))

        def build(dp_rank, kv_events=True, **extra):
            config = MockConfig(
                num_kvcache_blocks=self.NUM_BLOCKS,
                kv_cache_block_size=4,
                enable_prefix_caching=True,
                kv_transfer_config=transfer(group="g", **extra),
                hf_config=_MockHFConfig(["DeepseekV41ForCausalLM"]),
                tensor_parallel_size=1,
                parallel_config=types.SimpleNamespace(data_parallel_rank=dp_rank),
                kv_events_config=types.SimpleNamespace(enable=kv_events),
            )
            connector = UmbpPoolConnectorScheduler(config)
            # What the rank's runner does before its scheduler builds the
            # pool (`UmbpPoolMemory.bind_layout`): attach the memory, bind it.
            pool_id = umbp_pool.pool_id_for(config, connector.settings)
            client.attach(
                pool_id,
                umbp_pool.share_group_for(config, connector.settings),
                next(umbp_tests._next_device),
                self.NUM_BLOCKS * umbp_tests.UNIT,
            )
            client.bind_layout(pool_id, self.NUM_BLOCKS, [(0, umbp_tests.UNIT)])
            manager = BlockManager(config, kv_connector=connector)
            assert isinstance(manager.kv, UmbpBlockPool)
            return manager

        return build

    @staticmethod
    def copy_in(manager, seq):
        """Probe the group for `seq` on `manager`'s rank, wait out the copy."""
        assert manager.shared_prefix_pending(seq)
        deadline = time.monotonic() + 10
        while manager.kv.fetch_pending(seq.id):
            assert time.monotonic() < deadline, "background fetch never landed"
            time.sleep(0.001)
            manager.poll_shared_fetches()

    def test_a_short_probe_is_one_cpu_removal_taken_off_the_pool(
        self, rank, seq_factory
    ):
        """With `store: dram` and a prompt without media, the first block of a
        probe that the group could not supply goes out as one `BlockRemoved`
        on `CPU`, and the pool keeps no record of it. Without the setting the
        same probe reports no miss."""
        holder = rank(0, store="dram")
        with_store, without = rank(1, store="dram"), rank(2)
        assert with_store.kv.umbp.reports_misses
        assert not without.kv.umbp.reports_misses
        tokens = list(range(20))
        computed = seq_factory(tokens)
        holder.allocate(computed, 0)
        holder.hash_blocks(computed, len(tokens))
        umbp_tests.settle(holder.kv.umbp)

        # Two more blocks than rank 0 holds: the probe stops at the sixth, and
        # the seventh, the prompt's last, is never asked for.
        longer = tokens + list(range(100, 108))
        seq = seq_factory(longer)
        self.copy_in(with_store, seq)
        missed, copied = with_store._event_log
        assert isinstance(missed, BlockRemoved) and isinstance(copied, BlockStored)
        chain = chained_block_hashes(
            seq.token_ids, with_store.hash_block_size, 0, 6, seq.cache_seed
        )
        assert (missed.medium, missed.block_hashes) == ("CPU", [chain[5]])
        assert copied.block_hashes == chain[:5]
        # Taken off the pool the connector built, both through it and inside.
        assert with_store.kv.take_removals() == []
        assert with_store.kv.umbp.take_removals() == []

        self.copy_in(without, seq_factory(longer))
        (only,) = without._event_log
        assert isinstance(only, BlockStored) and only.block_hashes == chain[:5]

    def test_with_kv_events_off_a_short_probe_is_dropped(self, rank, seq_factory):
        """A store named while KV events are off: the miss has no stream to go
        to. The probe does not raise, and the miss is not left on the pool."""
        quiet = rank(0, kv_events=False, store="dram")
        assert quiet._event_log is None and quiet.kv.umbp.reports_misses
        # No pool holds anything: each probe stops at its first block.
        for first_token in (0, 1000):
            seq = seq_factory(list(range(first_token, first_token + 20)))
            assert not quiet.shared_prefix_pending(seq)
            assert quiet.kv.umbp.take_removals() == []
        assert quiet.kv.take_removals() == []
        assert quiet._event_log is None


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

    def test_a_store_under_a_fabric_group(self):
        fabric = transfer(store="dram", transport="fabric", node_id="a", group="v41")
        with pytest.raises(ValueError, match="refused with transport 'fabric'"):
            UmbpPoolConnectorScheduler(config_with(fabric))
        with pytest.raises(ValueError, match="refused with transport 'fabric'"):
            kv_pool_report(config_with(fabric))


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
