# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for Mooncake Store master capacity polling and host KV Prometheus gauges."""

from __future__ import annotations

import http.server
import threading
import time
import types

import pytest
from prometheus_client import Gauge
from prometheus_client.parser import text_string_to_metric_families

from atom.kv_transfer.offload.mooncake_store.config import (
    StorePool,
    parse_mooncake_store_config,
)
from atom.kv_transfer.offload.mooncake_store.master_metrics import (
    MasterCapacityPoller,
    build_host_kv_metrics_poller,
    candidate_metrics_ports,
    parse_master_capacity,
)
from atom.metrics.exporter import AtomMetricsExporter


def _samples(exposition: bytes) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(exposition.decode("utf-8"))
        for sample in family.samples
    }


def _serve_metrics(bodies: list[str]) -> tuple[http.server.ThreadingHTTPServer, int]:
    state = {"index": 0, "calls": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state["calls"] += 1
            if self.path != "/metrics":
                self.send_response(404)
                self.end_headers()
                return
            idx = min(state["index"], len(bodies) - 1)
            payload = bodies[idx].encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def test_parse_master_capacity_handles_prometheus_text_and_zero_omission():
    body = """
# HELP master_allocated_bytes Total memory bytes currently allocated across all segments
# TYPE master_allocated_bytes gauge
master_allocated_bytes 1.073741824e+09
# HELP master_total_capacity_bytes Total memory capacity across all mounted segments
# TYPE master_total_capacity_bytes gauge
master_total_capacity_bytes 4294967296
segment_allocated_bytes{segment="owner0"} 536870912
segment_total_capacity_bytes{segment="owner0"} 2147483648
"""
    assert parse_master_capacity(body) == (1073741824, 4294967296)

    # Untouched zero-valued master_allocated_bytes omitted by Mooncake.
    assert parse_master_capacity("master_total_capacity_bytes 8388608\n") == (
        0,
        8388608,
    )

    assert parse_master_capacity("master_total_capacity_bytes 0\n") is None
    assert parse_master_capacity("unrelated_metric 42\n") is None
    assert parse_master_capacity("master_total_capacity_bytes NaN\n") is None


def test_candidate_metrics_ports_and_config_validation():
    sa_pool = StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata")
    assert candidate_metrics_ports(sa_pool) == (26090, 9003)

    shifted = StorePool("10.0.0.1:26151", "http://10.0.0.1:26180/metadata")
    assert candidate_metrics_ports(shifted) == (26190, 9003)

    p2p_pool = StorePool("10.0.0.1:26051", "P2PHANDSHAKE")
    assert candidate_metrics_ports(p2p_pool) == (26090, 9003)

    custom_pool = StorePool("10.0.0.1:50051", "http://10.0.0.1:8080/metadata")
    assert candidate_metrics_ports(custom_pool) == (9003,)
    assert candidate_metrics_ports(custom_pool, explicit_port=31963) == (31963,)

    cfg = parse_mooncake_store_config(
        {
            "kv_connector_extra_config": {
                "mooncake_store.master": "127.0.0.1:26051",
                "mooncake_store.metadata": "http://127.0.0.1:26080/metadata",
                "mooncake_store.master_metrics_port": 31963,
            }
        }
    )
    assert cfg.master_metrics_port == 31963
    assert cfg.store_masters() == [
        StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata", 31963)
    ]

    # Per-NIC pools with mixed explicit/None metrics_port sort cleanly.
    multi_cfg = parse_mooncake_store_config(
        {
            "kv_connector_extra_config": {
                "mooncake_store.pools": {
                    "rdma0": {
                        "master": "127.0.0.1:26051",
                        "metadata": "http://127.0.0.1:26080/metadata",
                        "metrics_port": 26090,
                    },
                    "rdma1": {
                        "master": "127.0.0.1:26061",
                        "metadata": "http://127.0.0.1:26081/metadata",
                    },
                }
            }
        }
    )
    assert len(multi_cfg.store_masters()) == 2

    with pytest.raises(ValueError, match="<= 65535"):
        parse_mooncake_store_config(
            {
                "kv_connector_extra_config": {
                    "mooncake_store.master": "127.0.0.1:26051",
                    "mooncake_store.metadata": "http://127.0.0.1:26080/metadata",
                    "mooncake_store.master_metrics_port": 70000,
                }
            }
        )

    with pytest.raises(ValueError, match="mooncake_store.pools"):
        parse_mooncake_store_config(
            {
                "kv_connector_extra_config": {
                    "mooncake_store.pools": {
                        "rdma0": {
                            "master": "127.0.0.1:26051",
                            "metadata": "http://127.0.0.1:26080/metadata",
                        }
                    },
                    "mooncake_store.master_metrics_port": 26090,
                }
            }
        )


def test_poller_reads_real_http_endpoint_deduplicates_and_clears_on_failure():
    srv1, port1 = _serve_metrics(
        [
            "master_allocated_bytes 1000\nmaster_total_capacity_bytes 4000\n",
            "master_allocated_bytes 3000\nmaster_total_capacity_bytes 4000\n",
        ]
    )
    srv2, port2 = _serve_metrics(
        ["master_allocated_bytes 2000\nmaster_total_capacity_bytes 6000\n"]
    )
    try:
        # Pool 0 and Pool 1 point to the same master (must not double-count);
        # Pool 2 is a second distinct master (must sum).
        pools = [
            StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata", port1),
            StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata", port1),
            StorePool("127.0.0.1:26061", "http://127.0.0.1:26081/metadata", port2),
        ]
        poller = MasterCapacityPoller(pools, poll_interval_s=0.05, auto_start=True)
        try:
            deadline = time.monotonic() + 2.0
            while poller.snapshot() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert poller.snapshot() == (3000, 10000)

            srv1.state["index"] = 1  # type: ignore[attr-defined]
            deadline = time.monotonic() + 2.0
            while poller.snapshot() != (5000, 10000) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert poller.snapshot() == (5000, 10000)
        finally:
            poller.close()
    finally:
        srv1.shutdown()
        srv1.server_close()
        srv2.shutdown()
        srv2.server_close()

    # Transient errors retain last good snapshot, then clear after 3 failures.
    responses = iter(
        [
            "master_allocated_bytes 500\nmaster_total_capacity_bytes 1000\n",
            None,
            None,
            None,
        ]
    )
    poller = MasterCapacityPoller(
        [StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata", 26090)],
        fetch=lambda _url, _t: next(responses),
        auto_start=False,
    )
    assert poller.poll_once() is True
    assert poller.snapshot() == (500, 1000)
    assert poller.poll_once() is False
    assert poller.snapshot() == (500, 1000)
    assert poller.poll_once() is False
    assert poller.snapshot() == (500, 1000)
    assert poller.poll_once() is False
    assert poller.snapshot() is None


def test_build_host_kv_metrics_poller_matches_standalone_and_multi_configs():
    # No offload / P/D decode only -> None
    assert (
        build_host_kv_metrics_poller(types.SimpleNamespace(kv_transfer_config={}))
        is None
    )
    pd_decode = types.SimpleNamespace(
        kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_consumer"}
    )
    assert build_host_kv_metrics_poller(pd_decode) is None

    # P/D prefill with multi(mooncake + mooncake_store) -> poller created
    srv, port = _serve_metrics(
        ["master_allocated_bytes 256\nmaster_total_capacity_bytes 1024\n"]
    )
    try:
        pd_prefill = types.SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                    {
                        "kv_connector": "mooncake_store",
                        "kv_role": "offload",
                        "kv_connector_extra_config": {
                            "mooncake_store.master": "127.0.0.1:26051",
                            "mooncake_store.metadata": "http://127.0.0.1:26080/metadata",
                            "mooncake_store.master_metrics_port": port,
                        },
                    },
                ],
            }
        )
        poller = build_host_kv_metrics_poller(pd_prefill)
        assert poller is not None
        try:
            deadline = time.monotonic() + 2.0
            while poller.snapshot() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert poller.snapshot() == (256, 1024)
        finally:
            poller.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_exporter_reserves_and_emits_host_kv_cache_gauges_only_when_present():
    exporter = AtomMetricsExporter()
    for name in (
        "atom:host_kv_cache_usage_ratio",
        "atom:host_kv_cache_used_bytes",
        "atom:host_kv_cache_total_bytes",
    ):
        with pytest.raises(ValueError, match="Duplicated timeseries"):
            Gauge(name, "Duplicate", registry=exporter.registry)

    # Without host KV readings, gauges stay absent from live scrapes.
    exporter.update({"enabled": True, "offload": {"loads_pending": 1}})
    samples = _samples(exporter.render())
    assert ("atom:host_kv_cache_usage_ratio", ()) not in samples
    assert ("atom:host_kv_cache_used_bytes", ()) not in samples
    assert ("atom:host_kv_cache_total_bytes", ()) not in samples

    # With host KV readings, all three gauges are emitted accurately.
    exporter.update(
        {
            "enabled": True,
            "offload": {
                "loads_pending": 2,
                "host_kv_cache_used_bytes": 1073741824,
                "host_kv_cache_total_bytes": 4294967296,
                "host_kv_cache_usage_ratio": 0.25,
            },
        }
    )
    samples = _samples(exporter.render())
    assert samples[("atom:host_kv_cache_usage_ratio", ())] == pytest.approx(0.25)
    assert samples[("atom:host_kv_cache_used_bytes", ())] == 1073741824
    assert samples[("atom:host_kv_cache_total_bytes", ())] == 4294967296


def test_llm_engine_get_metrics_statistics_computes_and_clamps_host_kv_ratio():
    from atom.model_engine.llm_engine import LLMEngine

    def make_engine(rank_offload: dict, poller_snapshot: tuple[int, int] | None):
        eng = object.__new__(LLMEngine)
        eng.core_mgr = types.SimpleNamespace(
            latest_metrics={
                0: {
                    "enabled": True,
                    "kv_blocks_used": 10,
                    "kv_blocks_total": 100,
                    "offload": rank_offload,
                },
                1: {
                    "enabled": True,
                    "kv_blocks_used": 20,
                    "kv_blocks_total": 100,
                    "offload": rank_offload,
                },
            },
            get_dp_router_statistics=dict,
        )
        eng._recapture = types.SimpleNamespace(faults=lambda _self: [])
        eng._host_kv_poller = (
            None
            if poller_snapshot is None
            else types.SimpleNamespace(snapshot=lambda: poller_snapshot)
        )
        return eng

    # Poller supplies whole-pool bytes once regardless of DP rank count.
    stats = make_engine({"loads_pending": 1}, (250, 1000)).get_metrics_statistics()
    assert stats["offload"]["loads_pending"] == 2
    assert stats["offload"]["host_kv_cache_used_bytes"] == 250
    assert stats["offload"]["host_kv_cache_total_bytes"] == 1000
    assert stats["offload"]["host_kv_cache_usage_ratio"] == pytest.approx(0.25)

    # Ratio is clamped to 1.0 if allocator overhead transiently exceeds capacity.
    clamped = make_engine({}, (1100, 1000)).get_metrics_statistics()
    assert clamped["offload"]["host_kv_cache_usage_ratio"] == pytest.approx(1.0)

    # Without poller or rank capacity stats, host_kv keys stay absent.
    no_host = make_engine({"loads_pending": 1}, None).get_metrics_statistics()
    assert "host_kv_cache_usage_ratio" not in no_host["offload"]
