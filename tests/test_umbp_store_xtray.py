# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The UMBP offload under a pipeline across nodes, one server per node, on CPU.

Every stage puts to its own node's standalone server, so the PP head asks
each node's server for that node's ranks' objects (``umbp_store.
lookup_addresses``): the routing of keys to servers and the merging of their
answers, the startup check of those settings, and the endpoint beacons that
show at run time the head asks the server each rank put to. The servers are
``test_umbp_store_offload``'s fake, one dict per address.
"""

from __future__ import annotations

import logging
import time

import pytest
from kv_store_test_support import CHUNK, engine_config, install_fake_aiter, use_one_rank
from kv_store_test_support import chunk_hashes as _hashes
from kv_store_test_support import chunk_key as _chunk_key
from kv_store_test_support import kv_caches as _kv_caches
from kv_store_test_support import seq as _seq
from test_umbp_store_offload import ADDRESS, FakeServer, _registering_config

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.umbp_store import client as umbp_client
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store.config import (
    check_engine_compatibility,
    check_multinode_pp,
    endpoint_key,
    parse_umbp_store_config,
    pp_nodes,
    rank_lookup_addresses,
    rank_nodes,
    store_namespace,
)
from atom.kv_transfer.offload.umbp_store.scheduler import UMBPStoreOffloadScheduler
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector

REMOTE = "10.0.0.2:50070"  # node 1's server, its lookup listener


@pytest.fixture(autouse=True)
def aiter_arch(monkeypatch):
    return install_fake_aiter(monkeypatch)


@pytest.fixture(autouse=True)
def fresh_process_state(monkeypatch):
    monkeypatch.setattr(taint, "_TAINTED", {})
    monkeypatch.setattr(umbp_client, "_RETAINED_CLIENTS", [])
    monkeypatch.setattr(pool_mod, "_UNSETTLED_ALLOCATIONS", [])


@pytest.fixture
def server(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    return server


def _extra(**overrides):
    extra = {
        "umbp_store.address": ADDRESS,
        "umbp_store.chunk_tokens": CHUNK,
        "umbp_store.lookup_threads": 0,
    }
    for name, value in overrides.items():
        if value is None:
            extra.pop(f"umbp_store.{name}", None)
        else:
            extra[f"umbp_store.{name}"] = value
    return extra


def _config(*, pp=2, tp=1, local=1, extra=None, layers=4):
    """An engine whose ``pp`` stages run ``local`` to a node."""
    config = engine_config(
        "umbp_store", _extra() if extra is None else extra, pp=pp, tp=tp, layers=layers
    )
    config.pp_size_local = local
    return config


def _two_nodes(**overrides):
    """PP2, a stage a node, each node's server asked for its own rank."""
    return _config(extra=_extra(lookup_addresses=[ADDRESS, REMOTE], **overrides))


def _hold(server, config, hashes, chunks_by_rank, *, world=2, beacons=True):
    """Put each rank's ``chunks`` on its node's server, as its stage would,
    and every rank's endpoint beacon, as its worker does at startup."""
    namespace = store_namespace(config, CHUNK)
    cfg = parse_umbp_store_config(config.kv_transfer_config)
    addresses = rank_lookup_addresses(cfg, config, world)
    for rank in range(world) if beacons else ():
        server.at(addresses[rank])[endpoint_key(namespace, rank)] = b""
    for rank, chunks in chunks_by_rank.items():
        for index in chunks:
            key = _chunk_key(namespace, hashes, index, rank=rank, world=world)
            server.at(addresses[rank])[key] = b""


def _asked(server, address, *, beacons=False):
    """The keys asked of the server at ``address``: chunks, or beacons."""
    return [
        key
        for client in server.clients
        if client.address == address
        for call, *args in client.calls
        if call == "exists"
        for key in args[0]
        if ("/probe/" in key) == beacons
    ]


# --- settings ------------------------------------------------------------------


def test_lookup_addresses_default_to_none_and_parse_as_a_tuple():
    cfg = parse_umbp_store_config(_extra())
    assert cfg.lookup_addresses == ()
    cfg = parse_umbp_store_config(_extra(lookup_addresses=[ADDRESS, REMOTE]))
    assert cfg.lookup_addresses == (ADDRESS, REMOTE)


@pytest.mark.parametrize(
    "value", [REMOTE, {"0": ADDRESS}, 7, [ADDRESS, ""], [ADDRESS, " x:1"], [None]]
)
def test_lookup_addresses_must_be_a_list_of_addresses(value):
    with pytest.raises(ValueError, match="lookup_addresses"):
        parse_umbp_store_config(_extra(lookup_addresses=value))


@pytest.mark.parametrize(
    ("pp", "tp", "local", "nodes"),
    [
        (8, 1, 4, [0] * 4 + [1] * 4),
        (8, 2, 4, [0] * 8 + [1] * 8),
        (4, 1, 1, [0, 1, 2, 3]),
    ],
)
def test_each_rank_is_on_its_stages_node(pp, tp, local, nodes):
    config = _config(pp=pp, tp=tp, local=local)
    assert pp_nodes(config) == (pp // local, local)
    assert rank_nodes(config, pp * tp) == nodes


def test_one_node_asks_its_own_server_for_every_rank():
    config = _config(pp=8, local=8)
    cfg = parse_umbp_store_config(config.kv_transfer_config)
    assert rank_lookup_addresses(cfg, config, 8) == [ADDRESS] * 8
    # A config without the multi-node fields is one node too.
    del config.pp_size_local
    assert pp_nodes(config) == (1, 8)


def test_each_rank_is_asked_of_its_nodes_server():
    config = _config(pp=8, tp=2, local=4, extra=_extra(lookup_addresses=["a", "b"]))
    cfg = parse_umbp_store_config(config.kv_transfer_config)
    assert rank_lookup_addresses(cfg, config, 16) == ["a"] * 8 + ["b"] * 8


@pytest.mark.parametrize("addresses", [[ADDRESS], [ADDRESS, REMOTE, "c:1"]])
def test_a_server_per_node_or_the_scheduler_refuses(addresses):
    with pytest.raises(ValueError, match="per node"):
        UMBPStoreOffloadScheduler(_config(extra=_extra(lookup_addresses=addresses)))


# --- lookups --------------------------------------------------------------------


def test_each_nodes_server_is_asked_for_its_own_ranks_only(server):
    config = _two_nodes()
    scheduler = UMBPStoreOffloadScheduler(config)
    hashes = _hashes(48)
    _hold(server, config, hashes, {0: range(6), 1: [0, 1, 3, 4, 5]})
    assert scheduler._lookup_client.lookup(_seq(0, 48)) == 2 * CHUNK
    namespace = store_namespace(config, CHUNK)
    local, remote = _asked(server, ADDRESS), _asked(server, REMOTE)
    assert len(local) == len(remote) == 6
    assert all("/w0of2/" in key and key.startswith(namespace) for key in local)
    assert all("/w1of2/" in key for key in remote)
    # Nothing registered on either: lookups only.
    assert all(client.regions == {} for client in server.clients)


def test_a_chunk_held_on_one_node_only_is_a_miss(server):
    config = _two_nodes()
    scheduler = UMBPStoreOffloadScheduler(config)
    hashes = _hashes(48)
    # Node 0's server holds every chunk; node 1's (rank 1) none: as when a
    # single server is asked for every rank's keys.
    _hold(server, config, hashes, {0: range(6)})
    assert scheduler._lookup_client.lookup(_seq(0, 48)) == 0
    _hold(server, config, hashes, {1: range(4)})
    assert scheduler._lookup_client.lookup(_seq(0, 48)) == 4 * CHUNK


def test_ranks_are_merged_in_place_with_several_ranks_a_node(server):
    # pp=4, 2 to a node, tp=2: ranks 0-3 on node 0, 4-7 on node 1.
    third = "10.0.0.3:50070"
    config = _config(
        pp=4, tp=2, local=2, extra=_extra(lookup_addresses=[REMOTE, third])
    )
    scheduler = UMBPStoreOffloadScheduler(config)
    hashes = _hashes(32)
    held = {rank: range(4) for rank in range(8)}
    held[6] = range(1)  # one rank of node 1 is short
    _hold(server, config, hashes, held, world=8)
    assert scheduler._lookup_client.lookup(_seq(0, 32)) == 1 * CHUNK
    for address, ranks in ((REMOTE, range(4)), (third, range(4, 8))):
        assert {key.split("/")[1] for key in _asked(server, address)} == {
            f"w{rank}of8" for rank in ranks
        }


@pytest.mark.parametrize("failure", ["raises", "slow", "unreachable"])
def test_a_server_without_an_answer_leaves_the_lookup_unanswered(
    server, monkeypatch, failure
):
    config = _two_nodes(lookup_timeout_ms=5)
    scheduler = UMBPStoreOffloadScheduler(config)
    lookup = scheduler._lookup_client
    hashes = _hashes(16)
    _hold(server, config, hashes, {0: range(2), 1: range(2)})
    connect = server.connect

    def remote_fails(address, startup_timeout_ms, lookup_timeout_ms):
        client = connect(address, startup_timeout_ms, lookup_timeout_ms)
        if address != REMOTE:
            return client
        if failure == "unreachable":
            raise RuntimeError("no route to host")

        def exists(keys):
            if failure == "raises":
                raise RuntimeError("connection reset")
            time.sleep(0.02)
            return [True] * len(keys)

        client.batch_exists = exists
        return client

    monkeypatch.setattr(umbp_client, "_new_umbp_client", remote_fails)
    assert lookup.lookup(_seq(0, 16)) is None
    assert lookup.paused_until > 0  # no server is asked for a while
    monkeypatch.setattr(umbp_client, "_new_umbp_client", connect)
    lookup.paused_until = 0.0
    lookup.clients.pop(REMOTE, None)
    assert lookup.lookup(_seq(0, 16)) == 2 * CHUNK


def test_lookup_threads_keep_a_client_per_server(server):
    config = _two_nodes(lookup_threads=1)
    scheduler = UMBPStoreOffloadScheduler(config)
    hashes = _hashes(16)
    _hold(server, config, hashes, {0: range(2), 1: range(2)})
    for _ in range(3):
        assert scheduler._lookup_client.lookup(_seq(0, 16)) == 2 * CHUNK
    assert sorted(client.address for client in server.clients) == [REMOTE, ADDRESS]
    scheduler._lookup_client.close()


def test_a_marked_server_empties_every_lookup(server):
    config = _two_nodes()
    scheduler = UMBPStoreOffloadScheduler(config)
    hashes = _hashes(16)
    _hold(server, config, hashes, {0: range(2), 1: range(2)})
    assert scheduler._lookup_client.lookup(_seq(0, 16)) == 2 * CHUNK
    taint.mark(REMOTE, "a put raised")
    assert scheduler._lookup_client.lookup(_seq(0, 16)) == 0


# --- the startup check -----------------------------------------------------------


@pytest.mark.parametrize(
    ("addresses", "match"),
    [
        (None, "needs umbp_store.lookup_addresses: one server address per node"),
        ([ADDRESS], "per node"),
        ([ADDRESS, REMOTE, "10.0.0.3:1"], "per node"),
        ([ADDRESS, ADDRESS], "Unix socket"),
        ([ADDRESS, "/tmp/umbp/server.sock"], "Unix socket"),
        ([ADDRESS, "127.0.0.1:50070"], "not an address the PP head"),
        ([ADDRESS, "localhost:50070"], "not an address the PP head"),
        ([ADDRESS, "0.0.0.0:50070"], "not an address the PP head"),
    ],
)
def test_a_pipeline_across_nodes_needs_a_reachable_server_per_node(addresses, match):
    config = _config(extra=_extra(lookup_addresses=addresses))
    cfg = parse_umbp_store_config(config.kv_transfer_config)
    with pytest.raises(ValueError, match=match):
        check_multinode_pp(config)
    # The connector's own check refuses it too, scheduler and workers alike.
    with pytest.raises(ValueError, match=match):
        check_engine_compatibility(cfg, config)


@pytest.mark.parametrize(
    "addresses",
    [
        [ADDRESS, REMOTE],
        ["127.0.0.1:50070", "dns:///tray2:50070"],  # node 0: any address of its own
        [ADDRESS, "[fd00::2]:50070"],
    ],
)
def test_a_server_per_node_is_accepted(addresses):
    config = _config(extra=_extra(lookup_addresses=addresses))
    check_multinode_pp(config)
    check_engine_compatibility(
        parse_umbp_store_config(config.kv_transfer_config), config
    )


def test_one_node_takes_one_lookup_address_or_none():
    for addresses in (None, [ADDRESS], [REMOTE]):
        check_multinode_pp(_config(local=2, extra=_extra(lookup_addresses=addresses)))
    with pytest.raises(ValueError, match="runs on one node"):
        check_multinode_pp(
            _config(local=2, extra=_extra(lookup_addresses=[ADDRESS, REMOTE]))
        )


def test_a_server_off_its_nodes_pipeline_address_is_only_warned_of(caplog):
    config = _two_nodes()
    config.pp_stage_ips = ["10.0.0.1", "10.0.0.9"]
    with caplog.at_level(logging.WARNING, logger="atom"):
        check_multinode_pp(config)
    warning = "is not on node 1's --pipeline-parallel-node-ips address 10.0.0.9"
    assert warning in caplog.text


def _pipeline(start, extra, *, multi=False):
    """A node's real `Config` of PP8 over two nodes (`test_pp_multinode`)."""
    from test_pp_multinode import _config as node_config

    offload = {
        "kv_connector": "umbp_store",
        "kv_role": "offload",
        "kv_connector_extra_config": extra,
    }
    producer = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    transfer = (
        {"kv_connector": "multi", "connectors": [producer, offload]}
        if multi
        else offload
    )
    return node_config(4, start, kv_transfer_config=transfer)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("start", [0, 4])
def test_the_engine_takes_umbp_across_nodes_with_a_server_per_node(start, multi):
    extra = _extra(lookup_addresses=[ADDRESS, REMOTE])
    _pipeline(start, extra, multi=multi)._check_multinode_pp_offload()
    with pytest.raises(ValueError, match="needs umbp_store.lookup_addresses"):
        _pipeline(start, _extra(), multi=multi)._check_multinode_pp_offload()


def test_the_other_tiers_stay_refused_across_nodes():
    from test_pp_multinode import _config as node_config

    for tier in ("mooncake_store", "lmcache_offload", "lmcache_mp"):
        assert KVConnectorFactory.multinode_pp_check(tier) is None
        config = node_config(
            4, 4, kv_transfer_config={"kv_connector": tier, "kv_role": "offload"}
        )
        with pytest.raises(ValueError, match=rf"KV offload tier \({tier}\)"):
            config._check_multinode_pp_offload()
    assert KVConnectorFactory.multinode_pp_check("umbp_store") is check_multinode_pp


# --- the endpoint check ------------------------------------------------------------


def test_a_worker_puts_its_endpoint_beacon_when_the_head_asks_per_node(
    server, monkeypatch, caplog
):
    use_one_rank(monkeypatch)
    worker = UMBPStoreOffloadConnector(_registering_config(lookup_addresses=[ADDRESS]))
    try:
        with caplog.at_level(logging.INFO, logger="atom"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [fake] = server.clients
        assert [call[0] for call in fake.calls] == [
            "register",
            *["put", "exists", "get"],
            "put",
        ]
        beacon = endpoint_key(worker._namespace, 0)
        assert beacon in server.at()
        assert f"rank 0 (node 0) stores to the server at {ADDRESS}" in caplog.text
        assert worker._pool.quarantined("save") == 0
    finally:
        worker.close()


def test_a_beacon_the_server_will_not_take_stops_startup(server, monkeypatch):
    use_one_rank(monkeypatch)
    server.fail_puts = _EndpointKeys()
    worker = UMBPStoreOffloadConnector(_registering_config(lookup_addresses=[ADDRESS]))
    with pytest.raises(RuntimeError, match="endpoint beacon"):
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
    assert worker._client is None


class _EndpointKeys:
    def __contains__(self, key):
        return key.endswith("/endpoint")


def test_the_head_checks_each_servers_beacons_once(server):
    config = _two_nodes()
    scheduler = UMBPStoreOffloadScheduler(config)
    hashes = _hashes(16)
    _hold(server, config, hashes, {0: range(2), 1: range(2)})
    for _ in range(3):
        assert scheduler._lookup_client.lookup(_seq(0, 16)) == 2 * CHUNK
    namespace = store_namespace(config, CHUNK)
    assert _asked(server, ADDRESS, beacons=True) == [endpoint_key(namespace, 0)]
    assert _asked(server, REMOTE, beacons=True) == [endpoint_key(namespace, 1)]
    assert scheduler.get_statistics()["umbp_endpoint_mismatch"] == 0


@pytest.mark.parametrize("why", ["wrong server", "other namespace"])
def test_ranks_whose_beacons_are_elsewhere_miss_loudly_until_found(server, caplog, why):
    config = _two_nodes()
    scheduler = UMBPStoreOffloadScheduler(config)
    lookup = scheduler._lookup_client
    hashes = _hashes(16)
    _hold(server, config, hashes, {0: range(2), 1: range(2)}, beacons=False)
    namespace = store_namespace(config, CHUNK)
    server.at(ADDRESS)[endpoint_key(namespace, 0)] = b""
    if why == "wrong server":  # rank 1 put to node 0's server
        server.at(ADDRESS)[endpoint_key(namespace, 1)] = b""
    else:  # node 1 computed another namespace
        server.at(REMOTE)[endpoint_key(namespace + "-other", 1)] = b""
    with caplog.at_level(logging.ERROR, logger="atom"):
        assert lookup.lookup(_seq(0, 16)) == 0
        assert lookup.lookup(_seq(0, 16)) == 0
    assert caplog.text.count("did not put their endpoint beacons") == 1
    assert (
        f"rank(s) [1] did not put their endpoint beacons on the server at {REMOTE}"
        in caplog.text
    )
    assert len(_asked(server, REMOTE, beacons=True)) == 1  # not again for a while
    assert _asked(server, REMOTE) == []  # and no chunk asked of it
    assert scheduler.get_statistics()["umbp_endpoint_mismatch"] == 1
    # Once it is there, at the next look, lookups find the chunks again.
    server.at(REMOTE)[endpoint_key(namespace, 1)] = b""
    lookup._endpoints_recheck_at[REMOTE] = 0.0
    assert lookup.lookup(_seq(0, 16)) == 2 * CHUNK
    assert scheduler.get_statistics()["umbp_endpoint_mismatch"] == 0


def test_one_node_without_lookup_addresses_checks_no_beacon(server):
    config = _config(local=2)
    scheduler = UMBPStoreOffloadScheduler(config)
    hashes = _hashes(16)
    _hold(server, config, hashes, {0: range(2), 1: range(2)}, beacons=False)
    assert scheduler._lookup_client.lookup(_seq(0, 16)) == 2 * CHUNK
    assert _asked(server, ADDRESS, beacons=True) == []


# --- uneven nodes ------------------------------------------------------------------


def test_runs_that_differ_between_nodes_are_counted_per_node(server, caplog):
    config = _two_nodes()
    scheduler = UMBPStoreOffloadScheduler(config)
    lookup = scheduler._lookup_client
    hashes = _hashes(48)
    # Node 1's server evicted chunks 2-3 of rank 1; node 0's holds four.
    _hold(server, config, hashes, {0: range(4), 1: range(2)})
    assert lookup.lookup(_seq(0, 48)) == 2 * CHUNK
    assert (lookup.xnode_uneven_lookups, lookup.xnode_lost_chunks) == (1, 2)
    assert lookup.xnode_short_by_node == {1: 1}
    # Both even: nothing more.
    _hold(server, config, hashes, {1: range(4)})
    assert lookup.lookup(_seq(0, 48)) == 4 * CHUNK
    assert lookup.xnode_uneven_lookups == 1
    # Now node 0 is the short one.
    _hold(server, config, hashes, {1: range(6)})
    assert lookup.lookup(_seq(0, 48)) == 4 * CHUNK
    assert (lookup.xnode_uneven_lookups, lookup.xnode_lost_chunks) == (2, 4)
    assert lookup.xnode_short_by_node == {0: 1, 1: 1}
    statistics = scheduler.get_statistics()
    assert statistics["umbp_xnode_uneven_lookups"] == 2
    assert statistics["umbp_xnode_lost_chunks"] == 4
    assert (
        statistics["umbp_xnode_short_node0"]
        == statistics["umbp_xnode_short_node1"]
        == 1
    )
    lookup._next_stats_at = 0.0
    with caplog.at_level(logging.INFO, logger="atom"):
        lookup.lookup(_seq(0, 48))
    assert (
        "xnode_uneven_lookups=3 xnode_lost_chunks=6 short_by_node={0: 2, 1: 1}"
        in caplog.text
    )


def test_ranks_uneven_inside_a_node_are_not_counted_across_nodes(server):
    # pp=4, 2 to a node: ranks 0-1 on node 0, 2-3 on node 1.
    config = _config(pp=4, local=2, extra=_extra(lookup_addresses=[ADDRESS, REMOTE]))
    scheduler = UMBPStoreOffloadScheduler(config)
    lookup = scheduler._lookup_client
    hashes = _hashes(32)
    _hold(
        server,
        config,
        hashes,
        {0: range(4), 1: range(3), 2: range(3), 3: range(3)},
        world=4,
    )
    assert lookup.lookup(_seq(0, 32)) == 3 * CHUNK
    assert (lookup.uneven_lookups, lookup.stranded_objects) == (1, 1)
    assert lookup.xnode_uneven_lookups == lookup.xnode_lost_chunks == 0


def test_one_node_logs_no_cross_node_counts(server, caplog):
    config = _config(local=2)
    scheduler = UMBPStoreOffloadScheduler(config)
    lookup = scheduler._lookup_client
    hashes = _hashes(16)
    _hold(server, config, hashes, {0: range(2), 1: range(1)}, beacons=False)
    lookup._next_stats_at = 0.0
    with caplog.at_level(logging.INFO, logger="atom"):
        assert lookup.lookup(_seq(0, 16)) == 1 * CHUNK
    assert "[OFFLOAD-LOOKUP-STATS] lookups=1 uneven_lookups=1" in caplog.text
    assert "xnode" not in caplog.text
    assert "umbp_xnode_short_node0" not in scheduler.get_statistics()
