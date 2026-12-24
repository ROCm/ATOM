# SPDX-License-Identifier: MIT
"""Opt-in native client metrics use a separate HTTP port for every worker."""

import sys
from types import SimpleNamespace

import pytest
from test_mooncake_store_offload import (
    MASTER,
    METADATA,
    _local_segment_config,
    store_client,
    worker_mod,
)

from atom.kv_transfer.offload.mooncake_store.config import (
    StorePool,
    client_metrics_port,
)


def topology(dp=0, pp=0, *, dp_size=2, pp_size=2, tp_size=4):
    return SimpleNamespace(
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_rank=dp,
            pipeline_parallel_rank=pp,
        ),
    )


def test_native_metrics_are_opt_in_and_all_global_worker_ports_differ():
    assert _local_segment_config().client_metrics_port_base is None
    cfg = _local_segment_config(**{"mooncake_store.client_metrics_port_base": 19300})
    ports = [
        client_metrics_port(cfg.client_metrics_port_base, topology(dp, pp), tp)
        for dp in range(2)
        for pp in range(2)
        for tp in range(4)
    ]
    assert ports == list(range(19300, 19316))


@pytest.mark.parametrize("base", [True, False, 0, -1, 65536, 19300.0, "19300"])
def test_port_base_requires_a_valid_integer(base):
    with pytest.raises(ValueError, match="integer port"):
        _local_segment_config(**{"mooncake_store.client_metrics_port_base": base})


def test_complete_topology_range_is_validated_on_every_rank():
    with pytest.raises(ValueError, match="range exceeds"):
        client_metrics_port(65530, topology(), 0)
    assert client_metrics_port(65520, topology(1, 1), 3) == 65535
    with pytest.raises(ValueError, match="worker ranks"):
        client_metrics_port(19300, topology(), 4)


class NativeStore:
    def __init__(self):
        self.calls = []

    def setup(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return 0

    def close(self):
        pass


@pytest.mark.parametrize("port", [None, 19304])
def test_client_preserves_legacy_call_or_passes_native_http_options(monkeypatch, port):
    store = NativeStore()
    monkeypatch.setattr(store_client, "_new_distributed_store", lambda: store)
    client = store_client.MooncakeStoreClient(
        local_hostname="10.0.0.2",
        metadata_server=METADATA,
        master_server_addr=MASTER,
        protocol="tcp",
        rdma_devices="",
        metrics_port=port,
    )
    assert store.calls == [
        (
            ("10.0.0.2", METADATA, 0, 0, "tcp", "", MASTER),
            {}
            if port is None
            else {"enable_client_http_server": True, "client_http_port": port},
        )
    ]
    client.close()


@pytest.mark.parametrize("port", [True, 0, -1, 65536, 19300.0])
def test_client_rejects_invalid_port_before_creating_native_store(monkeypatch, port):
    monkeypatch.setattr(
        store_client, "_new_distributed_store", lambda: pytest.fail("not reached")
    )
    with pytest.raises(ValueError, match="metrics_port"):
        store_client.MooncakeStoreClient(
            local_hostname="10.0.0.2",
            metadata_server=METADATA,
            master_server_addr=MASTER,
            protocol="tcp",
            rdma_devices="",
            metrics_port=port,
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_worker_uses_dp_pp_and_live_tp_rank_for_http_only(monkeypatch, enabled):
    conn = object.__new__(worker_mod.MooncakeStoreOffloadConnector)
    conn._config = topology(1, 1)
    conn._rank = 0  # Store object rank is independent of HTTP listener identity.
    conn._get_destination_ready_requested = False
    extra = {"mooncake_store.client_metrics_port_base": 19300} if enabled else {}
    conn._store_cfg = _local_segment_config(**extra)
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(get_tp_group=lambda: SimpleNamespace(rank_in_group=3)),
    )
    calls = []
    monkeypatch.setattr(
        store_client, "MooncakeStoreClient", lambda **kwargs: calls.append(kwargs)
    )
    conn._open_client((None, StorePool(MASTER, METADATA)))
    assert len(calls) == 1
    if enabled:
        assert calls[0]["metrics_port"] == 19315
    else:
        assert "metrics_port" not in calls[0]
