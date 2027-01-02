# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Tests for Mooncake Store master capacity polling and host KV Prometheus gauges."""

from __future__ import annotations

import http.server
import threading
import time
import types

import pytest
from prometheus_client import Gauge
from prometheus_client.parser import text_string_to_metric_families

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload.mooncake_store.config import (
    StorePool,
    parse_mooncake_store_config,
)
from atom.kv_transfer.offload.mooncake_store.master_metrics import (
    MasterCapacityPoller,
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


def _serve_metrics(
    bodies: list[str],
) -> tuple[http.server.ThreadingHTTPServer, int, dict[str, int]]:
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
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1], state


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

    malformed_meta = StorePool("10.0.0.1:50051", "http://10.0.0.1:badport/metadata")
    assert candidate_metrics_ports(malformed_meta) == (9003,)

    malformed_bracket = StorePool("10.0.0.1:50051", "http://[bad/metadata")
    assert candidate_metrics_ports(malformed_bracket) == (9003,)

    # Malformed metadata URL must not crash poller creation during startup.
    poller = KVConnectorFactory.create_host_metrics_poller(
        types.SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "mooncake_store",
                "kv_role": "offload",
                "kv_connector_extra_config": {
                    "mooncake_store.master": "127.0.0.1:50051",
                    "mooncake_store.metadata": "http://[bad/metadata",
                },
            }
        )
    )
    assert poller is not None
    poller.close()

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
    assert cfg.metrics_port_for("127.0.0.1:26051") == 31963
    # StorePool stays a 2-tuple (master, metadata).
    assert cfg.store_masters() == [
        StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata")
    ]

    # Two NICs sharing one (master, metadata) deduplicate to one StorePool even
    # when only one entry specifies metrics_port.
    shared_pool_cfg = parse_mooncake_store_config(
        {
            "kv_connector_extra_config": {
                "mooncake_store.pools": {
                    "rdma0": {
                        "master": "127.0.0.1:26051",
                        "metadata": "http://127.0.0.1:26080/metadata",
                        "metrics_port": 26090,
                    },
                    "rdma1": {
                        "master": "127.0.0.1:26051",
                        "metadata": "http://127.0.0.1:26080/metadata",
                    },
                }
            }
        }
    )
    assert len(shared_pool_cfg.store_masters()) == 1
    assert shared_pool_cfg.metrics_port_for("127.0.0.1:26051") == 26090

    # Conflicting metrics_port for the same master is refused.
    with pytest.raises(ValueError, match="conflicts"):
        parse_mooncake_store_config(
            {
                "kv_connector_extra_config": {
                    "mooncake_store.pools": {
                        "rdma0": {
                            "master": "127.0.0.1:26051",
                            "metadata": "http://127.0.0.1:26080/metadata",
                            "metrics_port": 26090,
                        },
                        "rdma1": {
                            "master": "127.0.0.1:26051",
                            "metadata": "http://127.0.0.1:26080/metadata",
                            "metrics_port": 26091,
                        },
                    }
                }
            }
        )

    # Derived field `pool_metrics_ports` is not accepted as a top-level setting.
    with pytest.raises(ValueError, match="unknown Mooncake Store offload setting"):
        parse_mooncake_store_config(
            {
                "kv_connector_extra_config": {
                    "mooncake_store.master": "127.0.0.1:26051",
                    "mooncake_store.metadata": "http://127.0.0.1:26080/metadata",
                    "mooncake_store.pool_metrics_ports": {},
                }
            }
        )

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


def test_poller_reads_real_http_endpoint_and_retains_multi_master_on_transient_miss():
    srv1, port1, state1 = _serve_metrics(
        [
            "master_allocated_bytes 1000\nmaster_total_capacity_bytes 4000\n",
            "master_allocated_bytes 3000\nmaster_total_capacity_bytes 4000\n",
        ]
    )
    srv2, port2, _ = _serve_metrics(
        ["master_allocated_bytes 2000\nmaster_total_capacity_bytes 6000\n"]
    )
    try:
        # Pool 0 and Pool 1 point to the same master (must not double-count);
        # Pool 2 is a second distinct master (must sum).
        pools = [
            StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata"),
            StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata"),
            StorePool("127.0.0.1:26061", "http://127.0.0.1:26081/metadata"),
        ]
        poller = MasterCapacityPoller(
            pools,
            metrics_ports={"127.0.0.1:26051": port1, "127.0.0.1:26061": port2},
            poll_interval_s=0.05,
            auto_start=True,
        )
        try:
            deadline = time.monotonic() + 2.0
            while poller.snapshot() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert poller.snapshot() == (3000, 10000)

            state1["index"] = 1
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

    # On a 2-master pool, a transient miss on master 2 keeps master 2's last
    # reading instead of halving total capacity, and drops it after 3 misses.
    m1_body = "master_allocated_bytes 1000\nmaster_total_capacity_bytes 4000\n"
    m2_seq = iter(
        [
            "master_allocated_bytes 2000\nmaster_total_capacity_bytes 6000\n",
            None,
            None,
            None,
        ]
    )

    def fake_fetch(url: str, _timeout: float) -> str | None:
        if ":26090/" in url:
            return m1_body
        return next(m2_seq)

    poller = MasterCapacityPoller(
        [
            StorePool("127.0.0.1:26051", "http://127.0.0.1:26080/metadata"),
            StorePool("127.0.0.1:26061", "http://127.0.0.1:26081/metadata"),
        ],
        metrics_ports={"127.0.0.1:26051": 26090, "127.0.0.1:26061": 26091},
        fetch=fake_fetch,
        auto_start=False,
    )
    assert poller.poll_once() is True
    assert poller.snapshot() == (3000, 10000)
    # 1st and 2nd transient failures keep master 2's last reading intact.
    assert poller.poll_once() is False
    assert poller.snapshot() == (3000, 10000)
    assert poller.poll_once() is False
    assert poller.snapshot() == (3000, 10000)
    # 3rd consecutive failure drops stale master 2 while master 1 stays live.
    assert poller.poll_once() is False
    assert poller.snapshot() == (1000, 4000)


def test_factory_host_metrics_poller_hook_matches_standalone_and_multi_configs():
    # No offload / P/D decode only -> None
    assert (
        KVConnectorFactory.create_host_metrics_poller(
            types.SimpleNamespace(kv_transfer_config={})
        )
        is None
    )
    pd_decode = types.SimpleNamespace(
        kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_consumer"}
    )
    assert KVConnectorFactory.create_host_metrics_poller(pd_decode) is None

    # P/D prefill with multi(mooncake + mooncake_store) -> poller created via hook
    srv, port, _ = _serve_metrics(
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
        poller = KVConnectorFactory.create_host_metrics_poller(pd_prefill)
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


def test_exporter_reserves_without_reading_and_emits_clamped_host_kv_gauges():
    calls = 0

    def counting_reader():
        nonlocal calls
        calls += 1
        return (1073741824, 4294967296)

    exporter = AtomMetricsExporter()
    # Registration/describe must reserve families without invoking live readers.
    for name in (
        "atom:host_kv_cache_usage_ratio",
        "atom:host_kv_cache_used_bytes",
        "atom:host_kv_cache_total_bytes",
    ):
        with pytest.raises(ValueError, match="Duplicated timeseries"):
            Gauge(name, "Duplicate", registry=exporter.registry)
    assert calls == 0

    # Without an attached reader, gauges stay absent from live scrapes.
    exporter.update({"enabled": True, "offload": {"loads_pending": 1}})
    samples = _samples(exporter.render())
    assert ("atom:host_kv_cache_usage_ratio", ()) not in samples
    assert ("atom:host_kv_cache_used_bytes", ()) not in samples
    assert ("atom:host_kv_cache_total_bytes", ()) not in samples

    # With a live reader attached, all three gauges are emitted.
    exporter.attach_host_kv_usage(counting_reader)
    samples = _samples(exporter.render())
    assert calls == 1
    assert samples[("atom:host_kv_cache_usage_ratio", ())] == pytest.approx(0.25)
    assert samples[("atom:host_kv_cache_used_bytes", ())] == 1073741824
    assert samples[("atom:host_kv_cache_total_bytes", ())] == 4294967296

    # Ratio is clamped to 1.0 if allocator overhead transiently exceeds capacity.
    exporter.attach_host_kv_usage(lambda: (1100, 1000))
    samples = _samples(exporter.render())
    assert samples[("atom:host_kv_cache_usage_ratio", ())] == pytest.approx(1.0)

    # Detaching removes the gauges again.
    exporter.attach_host_kv_usage(None)
    samples = _samples(exporter.render())
    assert ("atom:host_kv_cache_usage_ratio", ()) not in samples
