# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""How `KVConnectorFactory` reads a transfer topology.

`leaf_connectors` is the one walk over `multi`; the region-map predicates the
attention backends gate on are answered from it and from the registration.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from atom.kv_transfer.disaggregation.base import KVConnectorBase
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory


def _config(kv_transfer_config, *, hf_config=None):
    # `hf_config` reaches `select_offload_layout`; None is the dense layout.
    return SimpleNamespace(kv_transfer_config=kv_transfer_config, hf_config=hf_config)


def _names(config):
    leaves = KVConnectorFactory.leaf_connectors(config)
    return None if leaves is None else [name for name, _ in leaves]


class _PoolBackend(KVConnectorBase):
    """A transport whose `register_kv_caches` would allocate `pool_bytes`."""

    @classmethod
    def kv_budget_reserve_bytes(cls, config):
        return config.kv_transfer_config["pool_bytes"]


@pytest.fixture
def pool_backend(monkeypatch):
    """Register `_PoolBackend` as "pool_probe" for one test."""
    entry = {
        "worker_module": __name__,
        "worker_class": "_PoolBackend",
        "scheduler_module": __name__,
        "scheduler_class": "_PoolBackend",
    }
    monkeypatch.setitem(KVConnectorFactory._registry, "pool_probe", entry)
    monkeypatch.setitem(KVConnectorFactory._aliases, "pool_probe", "pool_probe")


@pytest.mark.parametrize("kv_transfer_config", [None, {}])
def test_no_transfer_config_runs_no_transport(kv_transfer_config):
    config = _config(kv_transfer_config)

    assert KVConnectorFactory.connector_name(kv_transfer_config) is None
    assert _names(config) == []
    assert not KVConnectorFactory.topology_reads_block_regions(config)
    assert not KVConnectorFactory.topology_region_readers_copy_whole_blocks(config)
    assert KVConnectorFactory.kv_budget_reserve_bytes(config) == 0


def test_names_resolve_through_aliases():
    assert KVConnectorFactory.connector_name(
        {"kv_connector": "LMCacheMPConnector"}
    ) == ("lmcache_mp")
    assert _names(_config({"kv_connector": "LMCacheConnectorV1"})) == [
        "lmcache_offload"
    ]


def test_the_lmcache_tiers_alone_read_page_images(pool_backend):
    for spelling in ("LMCacheConnectorV1", " LMCache_MP", "LMCacheMPConnector"):
        name = KVConnectorFactory.canonical_name(spelling)
        assert KVConnectorFactory.reads_page_images(name)
    # An offload tier, but not one that carries the image.
    assert KVConnectorFactory.is_offload_backend("mooncake_store")
    assert not KVConnectorFactory.reads_page_images("mooncake_store")
    assert not KVConnectorFactory.reads_page_images("pool_probe")  # undeclared


def test_multi_expands_into_its_subs_each_seeing_its_own_config():
    mp = {"kv_connector": "lmcache_mp", "kv_role": "offload"}
    pd = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    config = _config({"kv_connector": "multi", "connectors": [mp, pd]})

    leaves = KVConnectorFactory.leaf_connectors(config)

    assert [name for name, _ in leaves] == ["lmcache_mp", "mooncake"]
    assert [leaf.kv_transfer_config for _, leaf in leaves] == [mp, pd]
    # Model fields still come from the real config; the original is untouched.
    assert all(leaf.hf_config is config.hf_config for _, leaf in leaves)
    assert config.kv_transfer_config["kv_connector"] == "multi"


@pytest.mark.parametrize(
    "connectors",
    [
        pytest.param([], id="empty"),
        pytest.param(["lmcache_mp"], id="not-a-dict"),
    ],
)
def test_unparsable_multi_is_not_read_as_no_transport(connectors):
    """`_build_subconnectors` raises on these; the predicates must not serve them."""
    config = _config({"kv_connector": "multi", "connectors": connectors})

    assert KVConnectorFactory.leaf_connectors(config) is None
    assert KVConnectorFactory.topology_reads_block_regions(config)
    assert not KVConnectorFactory.topology_region_readers_copy_whole_blocks(config)
    # Nothing to hold back: the build raises before any buffer exists.
    assert KVConnectorFactory.kv_budget_reserve_bytes(config) == 0


def test_kv_budget_reserve_is_what_each_transport_allocates(pool_backend):
    """The KV cache is sized before any connector exists, so each transport's
    worker class answers for its own config and a `multi` sums them."""
    pool = {"kv_connector": "pool_probe", "pool_bytes": 3 << 20}
    offload = {"kv_connector": "lmcache_mp", "kv_role": "offload"}

    assert KVConnectorFactory.kv_budget_reserve_bytes(_config(pool)) == 3 << 20
    # A backend that allocates nothing after the KV cache keeps the default.
    assert KVConnectorFactory.kv_budget_reserve_bytes(_config(offload)) == 0
    multi = {
        "kv_connector": "multi",
        "connectors": [pool, offload, {**pool, "pool_bytes": 5 << 20}],
    }
    assert KVConnectorFactory.kv_budget_reserve_bytes(_config(multi)) == 8 << 20


@pytest.mark.parametrize(
    ("kv_transfer_config", "reads", "whole_blocks"),
    [
        pytest.param({"kv_connector": "lmcache_mp"}, True, True, id="lmcache_mp"),
        pytest.param({"kv_connector": "mooncake"}, True, False, id="mooncake"),
        pytest.param({"kv_connector": "lmcache_offload"}, False, False, id="dense"),
        pytest.param(
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "lmcache_offload"},
                    {"kv_connector": "lmcache_mp"},
                ],
            },
            True,
            True,
            id="multi-dense-and-mp",
        ),
        pytest.param(
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "lmcache_mp"},
                    {"kv_connector": "moriio"},
                ],
            },
            True,
            False,
            id="multi-mp-and-pd",
        ),
    ],
)
def test_region_map_predicates(kv_transfer_config, reads, whole_blocks):
    config = _config(kv_transfer_config)

    assert KVConnectorFactory.topology_reads_block_regions(config) is reads
    assert (
        KVConnectorFactory.topology_region_readers_copy_whole_blocks(config)
        is whole_blocks
    )


def test_offload_layout_that_reads_regions_is_not_a_whole_block_copier():
    """Same connector name as dense offload, opposite answer: the layout decides."""
    config = _config(
        {"kv_connector": "lmcache_offload"},
        hf_config=SimpleNamespace(compress_ratios=[1, 2], architectures=[]),
    )

    assert KVConnectorFactory.topology_reads_block_regions(config)
    assert not KVConnectorFactory.topology_region_readers_copy_whole_blocks(config)


def test_mooncake_store_m3_reads_regions_dense_does_not():
    """M3 Mooncake packs PAGE regions; its dense codec still ignores the map.

    The Store copies whole blocks of every region it packs, so a PAGE layout may
    publish extra planes (`copies_whole_block_regions=True`).
    """
    dense = _config({"kv_connector": "mooncake_store"})
    m3 = _config(
        {"kv_connector": "mooncake_store"},
        hf_config=SimpleNamespace(model_type="minimax_m3", architectures=[]),
    )

    assert not KVConnectorFactory.topology_reads_block_regions(dense)
    assert not KVConnectorFactory.topology_region_readers_copy_whole_blocks(dense)
    assert KVConnectorFactory.topology_reads_block_regions(m3)
    assert KVConnectorFactory.topology_region_readers_copy_whole_blocks(m3)


def test_nvfp4_pages_move_only_where_every_transport_declares_it():
    """Declared NVFP4 transports compose; an incompatible leg refuses it."""
    pd, store = {"kv_connector": "mooncake"}, {"kv_connector": "mooncake_store"}
    lmcache = {"kv_connector": "lmcache_offload"}
    pool = {"kv_connector": "umbp_pool"}

    def moves(kv_transfer_config):
        return KVConnectorFactory.topology_moves_nvfp4_pages(
            _config(kv_transfer_config)
        )

    def multi(*subs):
        return {"kv_connector": "multi", "connectors": list(subs)}

    assert KVConnectorFactory.nvfp4_page_connectors() == (
        "lmcache_offload",
        "mooncake",
        "mooncake_store",
        "umbp_pool",
    )
    assert moves(pd) and moves(store) and moves(lmcache) and moves(pool)
    assert moves(multi(pd, store)) and moves(multi(pd, lmcache))
    assert moves(multi(pd, pool))
    assert not moves(multi(pd, {"kv_connector": "lmcache_mp"}))
    assert not moves({"kv_connector": "moriio"}) and not moves({})
    assert not moves(multi())  # unparsable: `_build_subconnectors` raises on it


def _keeps_window_when_asked(config):
    """A `keeps_draft_window_state` predicate: asked with the leaf's own config."""
    return config.kv_transfer_config.get("keeps_window") is True


def test_keeps_draft_window_state_may_be_a_predicate_of_the_leaf(monkeypatch):
    """A backend whose answer depends on how it is configured registers
    "module:function"; it is resolved when asked, per leaf, and still counts as
    declaring the flag. Anything else is refused at registration."""
    # Register into copies of the registries, which the teardown puts back.
    for attr, value in list(vars(KVConnectorFactory).items()):
        if attr.startswith("_") and isinstance(value, dict):
            monkeypatch.setattr(KVConnectorFactory, attr, dict(value))
    classes = {
        "worker_module": __name__,
        "worker_class": "_PoolBackend",
        "scheduler_module": __name__,
        "scheduler_class": "_PoolBackend",
    }
    KVConnectorFactory.register(
        "window_probe",
        offload=True,
        keeps_draft_window_state=f"{__name__}:_keeps_window_when_asked",
        **classes,
    )
    probe = {"kv_connector": "window_probe"}
    kept = {**probe, "keeps_window": True}

    def blockers(kv_transfer_config):
        return KVConnectorFactory.draft_window_state_blockers(
            _config(kv_transfer_config)
        )

    assert blockers(kept) == [] and blockers(probe) == ["window_probe"]
    multi = {
        "kv_connector": "multi",
        "connectors": [kept, {"kv_connector": "mooncake"}],
    }
    assert KVConnectorFactory.topology_keeps_draft_window_state(_config(multi))
    assert "window_probe" in KVConnectorFactory.draft_window_state_connectors()
    for declared in (1, "no_function", None):
        with pytest.raises(TypeError, match="keeps_draft_window_state"):
            KVConnectorFactory.register(
                "window_probe_bad", keeps_draft_window_state=declared, **classes
            )


def test_the_draft_window_verdict_names_each_leaf_that_would_lose_it(monkeypatch):
    """MoRIIO keeps the window with protocol fabric in write mode only, and a
    pool provider counts beside the transports and the tiers: each leaf that
    would lose the window is named, in the order the topology runs it. The
    UMBP pool keeps it, as the Mooncake Store's state tier does; a pool that
    declares nothing is named."""
    monkeypatch.delenv("ATOM_MORIIO_MODE", raising=False)
    # Register into copies of the registries, which the teardown puts back.
    for attr, value in list(vars(KVConnectorFactory).items()):
        if attr.startswith("_") and isinstance(value, dict):
            monkeypatch.setattr(KVConnectorFactory, attr, dict(value))
    KVConnectorFactory.register(
        "pool_window_probe",
        worker_module=__name__,
        worker_class="_PoolBackend",
        scheduler_module=__name__,
        scheduler_class="_PoolBackend",
        shares_pool="atom.kv_transfer.pool.umbp.connector:pool_sharing",
    )
    silent_pool = {"kv_connector": "pool_window_probe"}
    push = {"kv_connector": "moriio", "protocol": "fabric", "moriio_mode": "write"}
    pull = {"kv_connector": "moriio", "protocol": "fabric"}  # read by default
    pool, lmcache = {"kv_connector": "umbp_pool"}, {"kv_connector": "lmcache_offload"}

    def multi(*subs):
        return {"kv_connector": "multi", "connectors": list(subs)}

    def blockers(kv_transfer_config):
        return KVConnectorFactory.draft_window_state_blockers(
            _config(kv_transfer_config)
        )

    assert blockers({}) == [] and blockers(push) == []
    assert blockers({"kv_connector": "moriio"}) == ["moriio"]  # RDMA
    assert blockers(pull) == ["moriio"]
    assert blockers(multi(push, {"kv_connector": "mooncake_store"})) == []
    assert blockers(multi(push, pool)) == []
    assert blockers(multi(push, silent_pool)) == ["pool_window_probe"]
    assert blockers(multi(lmcache, pull)) == ["lmcache_offload", "moriio"]
    assert blockers(multi()) is None
    assert KVConnectorFactory.topology_keeps_draft_window_state(_config({}))
    assert not KVConnectorFactory.topology_keeps_draft_window_state(_config(multi()))
    # MoRIIO declares it by a predicate: listed, though it keeps it in some
    # configs only. The UMBP pool declares it outright.
    assert KVConnectorFactory.draft_window_state_connectors() == (
        "mooncake",
        "mooncake_store",
        "moriio",
        "umbp_pool",
    )
    monkeypatch.setenv("ATOM_MORIIO_MODE", "read")
    assert blockers(push) == ["moriio"]
