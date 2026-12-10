# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3 on UMBP with its PP8 prefill node over two trays, on CPU.

Stages 0-3 run on tray 0 and 4-7 on tray 1, each tray with its own UMBP
standalone server. Both trays take one transfer config: ``umbp_store.address``
is the socket path of each tray's own server, and ``umbp_store.lookup_addresses``
names tray 0's server and tray 1's lookup listener, which only the PP head asks.

- The settings: such an engine passes the check of a pipeline across nodes
  and K3's own; K3's refusals hold across trays as on one; one tray is as
  before.
- End to end (`test_umbp_store_k3_e2e`'s node, its stages split over two
  fake servers): each stage's MLA rows and KDA images go to, and come back
  from, its own tray's server only; the PP head asks each server for its own
  stages' chunks only; a joint tier hit resumes every stage from both
  servers; a chunk tray 1's server lost caps the joint and is counted against
  node 1.
- The clock: tray 1 runs on another boot. Its KV saves read the head's
  dispatch stamp for its clock (`save_dispatch_fields`); its image stores
  time their source read from their own receipt, so they need no stamp.
"""

from __future__ import annotations

import logging
import re
import time

import pytest
import test_umbp_store_k3_e2e as e2e
import test_umbp_store_xtray as xtray
from kv_store_test_support import CHUNK, chunk_hashes, chunk_key, engine_config, seq
from test_umbp_store_offload import ADDRESS, FakeServer
from test_umbp_store_xtray import REMOTE, _pipeline
from umbp_k3_test_support import LAYERS, PP, image_bytes

from atom.distributed import pp_clock
from atom.kv_transfer.offload.kv_store import worker as store_worker
from atom.kv_transfer.offload.umbp_store import client as umbp_client
from atom.kv_transfer.offload.umbp_store.config import (
    check_engine_compatibility,
    check_multinode_pp,
    parse_umbp_store_config,
    store_namespace,
)
from atom.kv_transfer.offload.umbp_store.scheduler import (
    UMBPK3LazyStoreScheduler,
    UMBPK3StoreScheduler,
    UMBPStoreOffloadScheduler,
    make_umbp_store_scheduler,
)

LOCAL = 4  # stages a tray
TRAYS = {ADDRESS: range(LOCAL), REMOTE: range(LOCAL, PP)}
TRAY1_BOOT = "tray1-boot"
BLOCK = 4  # the settings tests' KV block and chunk

# The e2e module's process state (taint marks, fences, the K3 PP split).
_process_state = e2e._process_state


# --------------------------------------------------------------------- settings
def _k3(
    policy="lazy", *, local=LOCAL, lookup=(ADDRESS, REMOTE), role="offload", chunk=BLOCK
):
    extra = {
        "umbp_store.address": ADDRESS,
        "umbp_store.chunk_tokens": chunk,
        "umbp_store.save_policy": policy,
        "umbp_store.lookup_threads": 0,
    }
    if lookup is not None:
        extra["umbp_store.lookup_addresses"] = list(lookup)
    config = engine_config(
        "umbp_store",
        extra,
        role,
        pp=PP,
        layers=LAYERS,
        kv_cache_block_size=BLOCK,
        max_num_batched_tokens=8 * BLOCK,
    )
    config.hf_config.model_type = "kimi_linear"
    config.pp_size_local = local
    return config


def _check(config):
    check_engine_compatibility(
        parse_umbp_store_config(config.kv_transfer_config), config
    )


@pytest.mark.parametrize("policy", ["lazy", "eager"])
def test_k3_over_two_trays_passes_the_pipeline_and_k3_checks(policy):
    config = _k3(policy)
    check_multinode_pp(config)
    _check(config)
    sched = make_umbp_store_scheduler(config)
    try:
        expected = (
            UMBPK3LazyStoreScheduler if policy == "lazy" else UMBPK3StoreScheduler
        )
        assert type(sched) is expected
        # The head asks each tray's server for that tray's four stages.
        assert sched._lookup_client._servers == {
            ADDRESS: [0, 1, 2, 3],
            REMOTE: [4, 5, 6, 7],
        }
    finally:
        sched.close()


@pytest.mark.parametrize(
    ("lookup", "match"),
    [
        (None, "needs umbp_store.lookup_addresses"),
        ((ADDRESS,), "per node"),
        ((ADDRESS, ADDRESS), "Unix socket"),
    ],
)
def test_k3_over_two_trays_needs_a_reachable_server_per_tray(lookup, match):
    with pytest.raises(ValueError, match=match):
        _check(_k3(lookup=lookup))


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (lambda: _k3(role="kv_producer"), "both store and load"),
        (lambda: _k3("eager", chunk=2 * BLOCK), "one chunk"),
        (lambda: _k3_with("enable_prefix_caching", False), "prefix cache"),
        (lambda: _k3_with("state_checkpoint_interval_tokens", 0), "state checkpoints"),
    ],
    ids=["store-only role", "chunk not a block", "no prefix cache", "no checkpoints"],
)
def test_k3s_own_refusals_hold_over_two_trays(config, match):
    with pytest.raises(ValueError, match=match):
        _check(config())


def _k3_with(field, value):
    config = _k3("eager")
    setattr(config, field, value)
    return config


def test_k3_on_one_tray_is_as_before():
    for lookup in (None, (ADDRESS,)):
        config = _k3(local=PP, lookup=lookup)
        _check(config)
        sched = make_umbp_store_scheduler(config)
        try:
            assert sched._lookup_client._servers == {ADDRESS: list(range(PP))}
            # Beacons are checked only where lookup addresses are named.
            assert sched._lookup_client._endpoint_check == bool(lookup)
        finally:
            sched.close()


@pytest.mark.parametrize("start", [0, 4])
def test_the_engine_takes_the_k3_prefill_node_over_two_trays(start):
    """Each tray's real `Config` of P's ``multi[P/D producer, umbp_store]``,
    with K3's settings: the engine's own check of a pipeline across nodes
    asks the backend's, which names what is missing."""
    extra = {
        "umbp_store.address": ADDRESS,
        "umbp_store.chunk_tokens": 128,
        "umbp_store.save_policy": "lazy",
        "umbp_store.state_staging_mib": 80,
        "umbp_store.state_budget_gib": 128,
        "umbp_store.lookup_addresses": [ADDRESS, REMOTE],
    }
    _pipeline(start, extra, multi=True)._check_multinode_pp_offload()
    del extra["umbp_store.lookup_addresses"]
    with pytest.raises(ValueError, match="needs umbp_store.lookup_addresses"):
        _pipeline(start, extra, multi=True)._check_multinode_pp_offload()


# --------------------------------------------------------------------- lookups
def test_each_trays_server_is_asked_tail_first_for_its_own_stages(monkeypatch):
    """The head names each server's keys the way one server's are: the
    highest chunk first, a chunk's ranks side by side -- only that server's
    ranks -- and puts every answer back at its rank and chunk."""
    server = FakeServer()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    config = xtray._config(
        pp=PP,
        local=LOCAL,
        layers=LAYERS,
        extra=xtray._extra(lookup_addresses=[ADDRESS, REMOTE]),
    )
    sched = UMBPStoreOffloadScheduler(config)
    hashes = chunk_hashes(3 * CHUNK)
    held = {rank: range(3) for rank in range(PP)}
    held[5] = range(1)  # a tray 1 stage holds chunk 0 only
    xtray._hold(server, config, hashes, held, world=PP)
    try:
        assert sched._lookup_client.lookup(seq(0, 3 * CHUNK)) == 1 * CHUNK
        namespace = store_namespace(config, CHUNK)
        for address, stages in TRAYS.items():
            assert xtray._asked(server, address) == [
                chunk_key(namespace, hashes, chunk, rank=rank, world=PP)
                for chunk in (2, 1, 0)
                for rank in stages
            ]
        lookup = sched._lookup_client
        # The seven other stages each hold two chunks past stage 5's run.
        assert (lookup.uneven_lookups, lookup.stranded_objects) == (1, 2 * 7)
        assert lookup.xnode_short_by_node == {1: 1}
    finally:
        sched.close()


# --------------------------------------------------------------------- two trays
class _TwoTrays(FakeServer):
    """Each tray's standalone server. A stage reaches its own tray's by the
    socket path both trays' configs name; the PP head reaches tray 1's by its
    lookup listener. Tray 1's objects are kept under that address (REMOTE)."""

    def __init__(self) -> None:
        super().__init__()
        self.tray = 0  # the tray of the process that connects next

    def connect(self, address, startup_timeout_ms, lookup_timeout_ms):
        if self.tray == 1 and address == ADDRESS:
            address = REMOTE
        return super().connect(address, startup_timeout_ms, lookup_timeout_ms)


@pytest.fixture
def two_trays(monkeypatch):
    """`test_umbp_store_k3_e2e`'s node with stages 4-7 on tray 1: its own
    server, its own boot (CLOCK_MONOTONIC), and the head's bound on that
    clock, as its stages' kv_status beacons give it (`pp_clock`)."""
    server = _TwoTrays()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    bounds = pp_clock.HeadClockBounds()
    now = time.monotonic()
    bounds.observe(TRAY1_BOOT, sent_at=now, received_at=now, source="tray 1")
    monkeypatch.setattr(pp_clock, "BOUNDS", bounds)
    # The boot a worker reads its clock on: tray 1's while one of its stages
    # takes a step's metadata.
    clock: dict[str, str | None] = {"boot": None}
    host_boot = store_worker.monotonic_clock_id
    monkeypatch.setattr(
        store_worker, "monotonic_clock_id", lambda: clock["boot"] or host_boot()
    )
    stage_class, stage_config, stage_extra = e2e._K3Stage, e2e._stage_config, e2e._extra

    class _TrayStage(stage_class):
        def __init__(self, stage, *args):
            self.tray = stage // LOCAL
            server.tray = self.tray
            try:
                super().__init__(stage, *args)
            finally:
                server.tray = 0
            if self.tray == 1:
                start = self.worker.start_load_kv

                def start_on_tray1(metadata):
                    clock["boot"] = TRAY1_BOOT
                    try:
                        start(metadata)
                    finally:
                        clock["boot"] = None

                self.worker.start_load_kv = start_on_tray1

    def tray_config(stage, extra):
        config = stage_config(stage, extra)
        config.pp_size_local = LOCAL
        return config

    def tray_extra(policy, lookup_threads):
        return {
            **stage_extra(policy, lookup_threads),
            "umbp_store.lookup_addresses": [ADDRESS, REMOTE],
        }

    monkeypatch.setattr(e2e, "_K3Stage", _TrayStage)
    monkeypatch.setattr(e2e, "_stage_config", tray_config)
    monkeypatch.setattr(e2e, "_extra", tray_extra)
    nodes = []

    def build(**kwargs):
        node = e2e._K3Node(monkeypatch, **kwargs)
        nodes.append(node)
        return node

    yield server, build
    for node in nodes:
        node.close()


def _rank(key: str) -> int:
    """The worker (stage) a chunk, image, probe or beacon key belongs to."""
    return int(re.search(r"/w(\d+)(?:of\d+)?/", key).group(1))


def _tray_of(stage: int) -> str:
    """The address its tray's server keeps its objects under."""
    return ADDRESS if stage < LOCAL else REMOTE


def _other_tray(stage: int) -> str:
    return REMOTE if stage < LOCAL else ADDRESS


def _assert_each_tray_holds_its_stages(node, server, seq, anchor_tokens, h):
    """Every stage's rows below the anchor and its anchor image are on its
    own tray's server, as its forward left them, and on no other."""
    digests = e2e._digests(seq)
    prefix = tuple(seq.token_ids[:anchor_tokens])
    for stage in node.stages:
        own, other = _tray_of(stage.index), _other_tray(stage.index)
        image = server.at(own).get(stage.state.key(h))
        assert image is not None, f"stage {stage.index} stored no image"
        assert len(image) == image_bytes(stage.index)
        assert image == stage.state_image(prefix).numpy().tobytes()
        assert stage.state.key(h) not in server.at(other)
        for chunk in range(anchor_tokens // e2e.BLOCK):
            key = node.kv_key(stage.index, digests[chunk])
            assert server.at(own)[key] == (
                stage.kv_image(e2e._block_prefix(seq, chunk)).numpy().tobytes()
            )
            assert key not in server.at(other)


def _assert_every_call_stayed_on_its_tray(server):
    """No client named another tray's stage: each worker's puts, gets and
    touches, and each of the head's lookups, went to its stages' server."""
    for client in server.clients:
        ranks = {
            _rank(key)
            for call, *args in client.calls
            if call in ("put", "get", "exists")
            for key in args[0]
        }
        assert ranks <= set(TRAYS[client.address]), (client.address, ranks)


@pytest.mark.parametrize("policy", ["eager", "lazy"])
def test_a_k3_prompt_over_two_trays_comes_back_from_both_servers(two_trays, policy):
    server, build = two_trays
    node = build(policy=policy)
    # Each stage's startup probes (a chunk, an image) and its endpoint beacon,
    # on its own tray's server.
    for address, stages in TRAYS.items():
        assert sorted(_rank(key) for key in server.at(address)) == sorted(
            3 * list(stages)
        )
    first, anchor_tokens, h = e2e._sent_out_and_evicted(node)
    _assert_each_tray_holds_its_stages(node, server, first, anchor_tokens, h)
    assert h in node.bm.state_offload.hashes
    boundaries = node.bm.state_tier_boundaries
    resumes = len(node.resumes)
    resident = sum(
        node.bm.kv.lookup(x) >= 0
        for x in node.bm.prefix_hash_chain(first, [], e2e.PROMPT - 1)
    )

    again = e2e._next_turn(first)
    node.prefill(again)
    # A joint tier hit over both servers: the KV leg from the HBM prefix to
    # the anchor, the state leg the anchor's image, on every stage.
    assert node.bm.state_tier_boundaries == boundaries + 1
    (load,) = node.loads
    spec = load.load_spec
    assert (spec.hbm_cached_tokens, spec.lmcache_cached_tokens) == (
        resident * e2e.BLOCK,
        anchor_tokens,
    )
    assert [(rid, ph) for rid, ph, _slot in node.state_loads] == [(again.id, h)]
    assert node.resumes[resumes:][0] == (again.id, anchor_tokens, True, True)
    assert all(kv and state for _id, _lo, kv, state in node.resumes)
    assert node.holds(again)
    # Each tray's stages read their rows and image from their own server.
    for address, stages in TRAYS.items():
        read = {
            (_rank(key), key.startswith("atomumbp1s-"))
            for client in server.clients
            if client.address == address
            for call, *args in client.calls
            if call == "get"
            for key in args[0]
            if "/probe/" not in key
        }
        assert read == {(stage, image) for stage in stages for image in (False, True)}
    _assert_every_call_stayed_on_its_tray(server)
    statistics = node.sched.get_statistics()
    assert statistics["umbp_endpoint_mismatch"] == 0
    assert statistics["load_failures"] == 0
    assert node.bm.state_offload.stats()["loads_completed"] == 1


def test_a_chunk_tray1s_server_lost_caps_the_joint_and_counts_against_it(two_trays):
    server, build = two_trays
    node = build(policy="lazy")
    first, anchor_tokens, h = e2e._sent_out_and_evicted(node)
    lookup = node.sched._lookup_client
    assert lookup.xnode_uneven_lookups == 0
    # Tray 1's server evicted stage 6's rows of the anchor's block: the KV leg
    # reaches the block before it on every stage, below the only rung.
    digest = e2e._digests(first)[anchor_tokens // e2e.BLOCK - 1]
    del server.at(REMOTE)[node.kv_key(6, digest)]
    skips = node.bm.joint_skips.get("no_rung_above_hbm", 0)
    again = e2e._next_turn(first)
    node.prefill(again)
    assert node.bm.joint_skips.get("no_rung_above_hbm", 0) == skips + 1
    assert node.loads == [] and node.state_loads == []
    assert h in node.bm.state_offload.hashes  # the image is fine
    assert node.holds(again)
    statistics = node.sched.get_statistics()
    assert statistics["umbp_xnode_uneven_lookups"] >= 1
    assert statistics["umbp_xnode_lost_chunks"] >= 1
    assert statistics["umbp_xnode_short_node1"] >= 1
    assert "umbp_xnode_short_node0" not in statistics


def test_tray1s_images_need_no_clock_bound_its_rows_do(two_trays, monkeypatch, caplog):
    """Before the head holds a bound on tray 1's clock, a save it dispatches
    names only its own: tray 1's stages cannot place it and read nothing (the
    KV leg), while their image stores, timed from their own receipt, land."""
    server, build = two_trays
    monkeypatch.setattr(pp_clock, "BOUNDS", pp_clock.HeadClockBounds())
    node = build(policy="eager")
    first = e2e._seq(e2e.PROMPT)
    h = e2e._anchor_hash(node, first)
    offload = node.bm.state_offload
    with caplog.at_level(logging.WARNING, logger="atom"):
        node.serve(first)
        # The anchor is handed to the tier on the next scheduled batch.
        node.serve(e2e._seq(2, base=100_000))
        node.step_until(lambda: h in offload.hashes)
    prefix = tuple(first.token_ids[: (e2e.PROMPT - 1) * e2e.BLOCK])
    for stage in node.stages:
        image = server.at(_tray_of(stage.index)).get(stage.state.key(h))
        assert image == stage.state_image(prefix).numpy().tobytes()
        assert stage.state.stats().get("stores_past_read_window", 0) == 0
    digests = e2e._digests(first)
    for stage in node.stages:
        held = node.kv_key(stage.index, digests[0]) in server.at(_tray_of(stage.index))
        assert held == (stage.tray == 0)
    assert "with no bound on this host's clock; its save reads nothing" in caplog.text
