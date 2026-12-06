# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of what turns the SWA window pool on beside the Mooncake Store offload: the decision (which connectors keep the pool), the
window geometry the pool and the connector agree on, the Store namespace and the connector classes, and the report the router reads.
"""

from types import SimpleNamespace

from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_swa_window_pool_scheduler import BS, W, make_bm

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.kv_store.layouts import (
    DENSE_CODEC_ID,
    DENSE_WINDOW_CODEC_ID,
)
from atom.kv_transfer.offload.mooncake_store import config as store_config
from atom.kv_transfer.offload.mooncake_store.layouts import mooncake_codec_id
from atom.kv_transfer.offload.mooncake_store.swa_window import (
    MooncakeStoreWindowConnector,
    MooncakeStoreWindowScheduler,
)
from atom.model_engine.swa_window_pool import (
    HOLD_SLOTS,
    SWA_POOL_CLASS,
    connector_window_geometry,
    swa_pool_pages,
    swa_pool_refusal,
)

STORE = {
    "kv_connector": "mooncake_store",
    "kv_role": "offload",
    "kv_connector_extra_config": {
        "mooncake_store.master": "127.0.0.1:50051",
        "mooncake_store.metadata": "http://127.0.0.1:8080/metadata",
        "mooncake_store.chunk_tokens": 16,
    },
}

CHUNK = 16  # tokens: 4 blocks of the fake device


def _engine(**kw):
    base = {
        "swa_window_kv_pool": True,
        "kv_cache_dtype": "fp8",
        "kv_transfer_config": dict(STORE),
        "enable_rapidserve": False,
        "enable_mixed_prefill_decode": False,
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "sequence_parallel_size": 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "speculative_config": None,
        "hf_config": None,
    }
    base.update(kw)
    return SimpleNamespace(**base)


# ------------------------------------------------------------------------------------------------------------------------ the decision
def test_the_store_offload_keeps_the_pool_and_every_other_connector_still_refuses_it():
    assert swa_pool_refusal(_engine()) is None
    for kvc in (
        {"kv_connector": "lmcache_offload", "kv_role": "offload"},
        {"kv_connector": "moriio", "kv_role": "kv_producer"},
        {"kv_connector": "multi", "connectors": [dict(STORE)]},
        {**STORE, "kv_role": "kv_both"},
    ):
        why = swa_pool_refusal(_engine(kv_transfer_config=kvc))
        assert why and "does not move the window pool" in why, kvc
    # the rest of the decision is as it was
    assert "two-batch" in swa_pool_refusal(_engine(enable_tbo=True))


def test_only_the_dense_layout_has_a_window_codec(monkeypatch):
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda config: "m3")
    assert "not 'm3'" in swa_pool_refusal(_engine())


def test_the_pool_and_the_connector_agree_on_the_window_geometry():
    cfg = _engine()
    assert connector_window_geometry(cfg, 16) == (CHUNK // 16 - 1, HOLD_SLOTS)
    assert connector_window_geometry(cfg, 4) == (CHUNK // 4 - 1, HOLD_SLOTS)
    assert connector_window_geometry(_engine(kv_transfer_config={}), 16) == (0, 0)
    # the default chunk is 256 tokens
    bare = {k: v for k, v in STORE.items() if k != "kv_connector_extra_config"}
    assert connector_window_geometry(_engine(kv_transfer_config=bare), 16) == (
        15,
        HOLD_SLOTS,
    )


def test_the_block_manager_builds_its_pool_for_the_connector():
    plain = make_bm()
    assert (plain.swa.tail_slack, plain.swa.hold_slots) == (0, 0)
    cfg = MockConfig(
        num_kvcache_blocks=200,
        kv_cache_block_size=BS,
        enable_prefix_caching=True,
        max_model_len=4096,
        pool_entries={SWA_POOL_CLASS: 64},
        swa_window_tokens=W,
        kv_transfer_config=dict(STORE),
    )
    from atom.model_engine.block_manager import BlockManager

    swa = BlockManager(cfg).swa
    assert (swa.tail_slack, swa.hold_slots) == (CHUNK // BS - 1, HOLD_SLOTS)


def test_the_namespace_follows_the_pool_and_the_classes_the_config(monkeypatch):
    monkeypatch.setattr(store_config, "store_state_tier", lambda config: False)
    off = MockConfig(kv_transfer_config=dict(STORE))
    on = MockConfig(kv_transfer_config=dict(STORE), pool_entries={SWA_POOL_CLASS: 64})
    assert swa_pool_pages(off) == 0 and swa_pool_pages(on) == 64
    assert mooncake_codec_id(off) == DENSE_CODEC_ID
    assert mooncake_codec_id(on) == DENSE_WINDOW_CODEC_ID != DENSE_CODEC_ID
    # an engine whose pool sizing found no window class is not told about a pool
    assert swa_pool_pages(MockConfig(pool_entries={"other": 5})) == 0
    # the worker's connector is built at the first forward, before the pools are sized: the class cannot wait for the pool
    assert store_config.store_worker_class(_engine()) is MooncakeStoreWindowConnector
    assert store_config.store_scheduler_class(_engine()) is MooncakeStoreWindowScheduler
    for kw in (
        {"enable_tbo": True},
        {"swa_window_kv_pool": False},
        {"kv_transfer_config": {**STORE, "kv_role": "kv_both"}},
    ):
        assert (
            store_config.store_worker_class(_engine(**kw))
            is not MooncakeStoreWindowConnector
        ), kw
        assert (
            store_config.store_scheduler_class(_engine(**kw))
            is not MooncakeStoreWindowScheduler
        ), kw


# ------------------------------------------------------------------------------------------------------------------------ the router's report
def test_the_namespace_the_router_reads_is_the_one_the_engine_runs_with(monkeypatch):
    """The frontend builds `/kv_event_sources` before the pools are sized, so its Store namespace does not name the window pool; the engine
    reports the one it runs with when it is ready, and the frontend replaces its own with it.
    """
    with stubbed_aiter():
        from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.engine_core_mgr import CoreManager

    seen = []
    monkeypatch.setattr(
        "atom.kv_transfer.offload.report.offload_report",
        lambda config: seen.append(config)
        or {"backend": "mooncake_store", "namespace": "with-window-pool"},
    )
    cfg = SimpleNamespace(kv_transfer_config=dict(STORE))
    core = object.__new__(EngineCore)
    core._weight_syncs_unavailable = {}
    core.scheduler = SimpleNamespace(
        block_manager=SimpleNamespace(max_pool_tokens=7), config=cfg
    )
    payload = core._ready_payload()
    assert payload["offload_report"]["namespace"] == "with-window-pool" and seen == [
        cfg
    ]
    # an engine without a transfer config says nothing about one
    core.scheduler = SimpleNamespace(
        block_manager=SimpleNamespace(max_pool_tokens=7),
        config=SimpleNamespace(kv_transfer_config={}),
    )
    assert core._ready_payload() == {"max_pool_tokens": 7}

    mgr = object.__new__(CoreManager)
    mgr._weight_syncs_unavailable, mgr.max_pool_tokens = {}, None
    mgr.kv_event_sources = {
        "0": {"offload": {"namespace": "frontend"}},
        "1": {"offload": {"namespace": "frontend"}},
        "2": {"topic": "t"},
    }
    mgr._record_ready_payload(payload, 1)
    assert [
        s.get("offload", {}).get("namespace") for s in mgr.kv_event_sources.values()
    ] == ["frontend", "with-window-pool", None]
    mgr._record_ready_payload(
        payload, 2
    )  # a source that reports no offload tier is left alone
    assert "offload" not in mgr.kv_event_sources["2"]
    mgr._record_ready_payload(
        payload
    )  # and a report with no engine to name changes nothing
    assert mgr.kv_event_sources["0"]["offload"]["namespace"] == "frontend"
