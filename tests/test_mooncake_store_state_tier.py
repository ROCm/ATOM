# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3 on the Mooncake Store (`mooncake_store.state_tier`), on CPU: the fakes
of `test_mooncake_store_offload`, and the state gather as a CPU copy."""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    BLOCK,
    CHUNK,
    CHUNK_BYTES,
    MASTER,
    METADATA,
    SLOT,
    FakeGPUConnector,
    _await_store_lookup,
    _completed_match,
    _config,
    _extra,
    _key,
    _load_req,
    _seq,
    aiter_arch,
    cluster,
    scheduler_clock,
)
from test_offload_load_fence import PendingForward
from test_state_checkpoint import (
    PAGED_COPY_RUNTIME,
    ckpt_config,
    make_scheduler,
    stateful_seq,
)
from wait_helpers import WAIT_S, wait_until

from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
    SaveOperationId,
    SaveSourceGroupId,
    StateStoreOperationId,
    StateTouchId,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload import muse_swa as mswa
from atom.kv_transfer.offload._offload_common import ProducerFence, StateOffloadFace
from atom.kv_transfer.offload.chunked_scheduler import DENSE_PAGE_SOURCE_SAFE_CHANNEL
from atom.kv_transfer.offload.hybrid.kimi_k3 import staging as staging_mod
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import STATE_TOUCH_CHANNEL
from atom.kv_transfer.offload.hybrid.kimi_k3.staging import StagedTransfer
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import TouchResult
from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import StateOffloadTier
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata, LoadSpec
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import keys, superseded_images
from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3
from atom.kv_transfer.offload.mooncake_store import taint as taint_mod
from atom.kv_transfer.offload.mooncake_store.config import (
    check_engine_compatibility,
    parse_mooncake_store_config,
)
from atom.kv_transfer.offload.mooncake_store.layouts import (
    KIMI_K3_CODEC_ID,
    mooncake_codec_id,
)
from atom.kv_transfer.offload.mooncake_store.pool import TransferSlotPool
from atom.model_engine import state_offload
from atom.model_engine.prefix_hash import chained_block_hashes

UNIT = 24  # bytes of one PAGE unit
UNITS = 8
LAYOUT_ID = "kda:test-layout"


def _k3_config(role="offload", **fields):
    return _config(
        role,
        hf_config=SimpleNamespace(num_hidden_layers=4, model_type="kimi_linear"),
        **fields,
    )


class CpuStaged:
    """`StagedTransfer` on CPU: the same gather and scatter, as tensor copies."""

    def __init__(self, device, staging_buffer_bytes, **_):
        self.device = device

    pack_units = StagedTransfer.pack_units

    def pack(self, segments, dst):
        flat = torch.cat([s.reshape(-1).view(torch.uint8) for s in segments])
        dst.tensor[: flat.numel()].copy_(flat)

    def unpack(self, src, segments):
        offset = 0
        for s in segments:
            n = s.numel() * s.element_size()
            s.reshape(-1).view(torch.uint8).copy_(src.tensor[offset : offset + n])
            offset += n


class Backend:
    """PAGE units holding a checkpoint image, and the Active Slots it loads into."""

    def __init__(self) -> None:
        self.units = torch.randint(0, 256, (UNITS, UNIT), dtype=torch.uint8)
        self.slots = torch.zeros((4, 2, UNIT), dtype=torch.uint8)
        spec = SimpleNamespace(layout_id=LAYOUT_ID, image_bytes=2 * UNIT)
        self.model_runner = SimpleNamespace(
            state_runtime=SimpleNamespace(checkpoint_spec=spec)
        )

    def page_unit_views(self, unit_ids):
        return [self.units[u] for u in unit_ids]

    def state_entry_views(self, slot):
        return [self.slots[slot, 0], self.slots[slot, 1]]


@pytest.fixture
def k3_worker(cluster, monkeypatch):
    """A K3 Store worker whose state tier is built over `Backend`."""
    monkeypatch.setattr(store_k3, "StagedTransfer", CpuStaged)
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(
            get_tp_group=lambda: SimpleNamespace(world_size=1, rank_in_group=0)
        ),
    )
    built = []

    def build(namespace="atomkv1-k3", backend=None):
        worker = store_k3.MooncakeStoreStateConnector(_k3_config())
        client = store_client.MooncakeStoreClient(
            local_hostname="10.0.0.2",
            metadata_server=METADATA,
            master_server_addr=MASTER,
            protocol="tcp",
            rdma_devices="",
        )
        worker._client = client
        worker._taint_marker = taint_mod.TaintMarker(client)
        worker._namespace = namespace
        worker._codec = SimpleNamespace(device=torch.device("cpu"))
        backend = backend or Backend()
        worker._build_state_tier(SimpleNamespace(state_backend=backend))
        built.append(worker)
        return worker, backend, cluster.stores[-1]

    yield build
    for worker in built:
        worker.close()


# --- resolution --------------------------------------------------------------


def test_kimi_k3_is_a_store_layout_with_its_own_namespace():
    cfg = parse_mooncake_store_config(_extra())
    check_engine_compatibility(cfg, _k3_config())
    assert mooncake_codec_id(_k3_config()) == KIMI_K3_CODEC_ID


@pytest.mark.parametrize("role", ["worker", "scheduler"])
def test_the_store_classes_resolve_to_k3_for_a_k3_model(cluster, role):
    from atom.kv_transfer.offload.mooncake_store.state_tier import (
        MooncakeStoreStateConnector,
        MooncakeStoreStateScheduler,
    )

    want = {
        "worker": MooncakeStoreStateConnector,
        "scheduler": MooncakeStoreStateScheduler,
    }[role]
    connector = KVConnectorFactory.create_connector(_k3_config(), role=role)
    assert type(connector) is want
    other = KVConnectorFactory.create_connector(_config(), role=role)
    assert not isinstance(other, want)
    for c in (connector, other):
        c.close()


def test_the_k3_scheduler_hosts_the_state_face_and_both_save_gates(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        assert isinstance(scheduler, StateOffloadFace)
        assert scheduler.has_state_tier
        assert not scheduler.supports_early_load
        assert scheduler._max_pending_saves >= 1
        assert scheduler._may_emit_save()
        # The Store's back-off after a failed save still holds saves.
        scheduler._saves_paused_until = float("inf")
        assert not scheduler._may_emit_save()
        scheduler._saves_paused_until = 0.0
        scheduler._save_inflight = dict.fromkeys(
            map(str, range(scheduler._max_pending_saves))
        )
        assert not scheduler._may_emit_save()
    finally:
        scheduler.close()


def test_the_k3_scheduler_lets_a_finished_requests_state_slot_go_early(cluster):
    """A store's image is read from the coordinator's PAGE units, not from the
    request's slot, so the slot need not wait out the KV save queue (the Store
    is slow, the slots few). Only with a checkpoint coordinator behind it, and
    only for a request that has per-request state."""
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        stateful = SimpleNamespace(has_per_req_cache=True)
        stateless = SimpleNamespace(has_per_req_cache=False)
        assert not scheduler.can_partially_deallocate_state(stateful), "unbound"
        scheduler._block_manager = SimpleNamespace(paged_state_checkpoints=None)
        assert not scheduler.can_partially_deallocate_state(stateful), "no PAGE ckpt"
        scheduler._block_manager = SimpleNamespace(paged_state_checkpoints=object())
        assert scheduler.can_partially_deallocate_state(stateful)
        assert not scheduler.can_partially_deallocate_state(stateless)
        # The KV blocks are still held whole: the Store state tier has not run
        # early block release, only this.
        assert not scheduler._early_release
        assert scheduler.protected_block_ids(stateful) is None
    finally:
        scheduler.close()


def test_the_k3_scheduler_takes_the_stores_source_safe_reports(cluster):
    """The Store's worker reports every saved chunk on the source-safe channel,
    early release or not: the K3 face forwards it, never answers unhandled."""
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        group = SaveSourceGroupId(SaveOperationId("r1", 0), ((0, CHUNK),))
        completion = ConnectorCompletion(DENSE_PAGE_SOURCE_SAFE_CHANNEL, group, True)
        assert scheduler.connector_completion(completion) is None
    finally:
        scheduler.close()


def test_the_state_tier_renews_synchronously(cluster, monkeypatch, caplog):
    """A load parked on its renewal would hold the KV leg while the state leg
    lands, and the request would resume over unfilled KV."""
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    with caplog.at_level("WARNING", logger="atom"):
        scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        assert scheduler.has_state_tier and not scheduler._async_renew
        assert "build_connector_meta" not in vars(scheduler)
        assert "ATOM_STORE_ASYNC_RENEW is off" in caplog.text
    finally:
        scheduler.close()


def test_state_stores_loads_and_touches_ride_the_store_metadata(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        _bind_state(scheduler)
        assert scheduler.enqueue_state_stores([("op", [1, 2])])
        assert scheduler.enqueue_state_loads([("7", 11, 0)])
        assert scheduler.has_pending_work()
        meta = scheduler.build_connector_meta()
        assert meta.state_stores == [("op", [1, 2])]
        assert meta.state_loads == [("7", 11, 0)]
        assert scheduler.build_connector_meta().state_stores == []
    finally:
        scheduler.close()


# --- keys --------------------------------------------------------------------


def test_state_keys_are_per_worker_and_groups_per_checkpoint():
    k0, g0 = store_k3.state_key_prefixes("ns", 0, 8, LAYOUT_ID)
    k5, g5 = store_k3.state_key_prefixes("ns", 5, 8, LAYOUT_ID)
    other, other_group = store_k3.state_key_prefixes("ns", 0, 8, LAYOUT_ID + "x")
    assert k0 != k5 and g0 == g5
    assert other != k0 and other_group != g0
    # Never a KV chunk key (a 32-hex digest) nor a chunk group.
    assert k0.startswith(keys.rank_key_prefix("ns", 0, 8) + "state-")
    assert not g0.startswith("ns/group/")


# --- images found by key ------------------------------------------------------


def _bind_state(
    scheduler, *, can_load=True, can_store=True, holders=(), verified_for_s=None
):
    """Bind `scheduler` to an engine with copy checkpoints and a state index."""
    index = state_offload.StateOffloadIndex(
        can_load=can_load, can_store=can_store, verified_for_s=verified_for_s
    )
    spec = SimpleNamespace(layout_id=LAYOUT_ID, pipeline_holders=holders)
    coordinator = SimpleNamespace(store=SimpleNamespace(spec=spec))
    scheduler.bind_block_manager(
        SimpleNamespace(
            paged_state_checkpoints=coordinator,
            state_offload=index,
            hash_block_size=BLOCK,
        )
    )
    return index


def test_the_probe_asks_every_holder_at_each_chunk_boundary():
    probe = store_k3.StoreImageProbe("ns", 4, range(2, 4), LAYOUT_ID, BLOCK, CHUNK)
    seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
    hashes, asked = probe.keys(seq)
    # A hit stops a block short of the prompt: chunk boundaries up to 32 tokens.
    chain = chained_block_hashes(seq.token_ids, BLOCK, 0, 8, -1)
    assert hashes == chain[1::2]
    prefixes = [store_k3.state_key_prefixes("ns", r, 4, LAYOUT_ID)[0] for r in (2, 3)]
    assert asked == [f"{p}/{h:016x}" for h in hashes for p in prefixes]
    codes = [1, 1, 1, 0, 1, 1, 0, 0]
    assert probe.present(hashes, codes) == [hashes[0], hashes[2]]
    assert probe.keys(_seq(1, 7, num_tokens=7, cache_seed=-1)) == ([], [])


def test_an_image_is_found_in_the_kv_lookups_rpc(cluster, k3_worker):
    # Any hit is worth a load: a 40-token prompt is looked up.
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config(offload_min_load_tokens=0)
    )
    try:
        index = _bind_state(scheduler)
        worker, _backend, _store = k3_worker(namespace=scheduler._namespace)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        kv = keys.chunk_keys(
            scheduler._namespace, 0, 1, prompt_chunk_hashes(seq, CHUNK), 0, 5
        )
        cluster.objects.setdefault(MASTER, {}).update(dict.fromkeys(kv, b"kv"))
        chain = chained_block_hashes(seq.token_ids, BLOCK, 0, 8, -1)
        codec = worker._state_tier.codec
        assert codec.put(chain[7], [0, 1])  # the image at 32 tokens
        _completed_match(scheduler, seq)
        assert index.could_serve(chain[7]) and not index.could_serve(chain[5])
        [rpc] = [
            call[1]
            for store in cluster.stores
            for call in store.calls
            if call[0] == "exists" and len(call[1]) > 1
        ]
        image_keys = [codec.key(h) for h in chain[1::2]]
        assert rpc == [keys.STORE_TAINT_KEY, *kv, *image_keys]
    finally:
        scheduler.close()


def _exists_calls(cluster) -> list[list[str]]:
    return [c[1] for st in cluster.stores for c in st.calls if c[0] == "exists"]


@pytest.fixture
def k3_scheduler(cluster, request):
    config = _k3_config(offload_min_load_tokens=0)
    scheduler = store_k3.MooncakeStoreStateScheduler(config)
    request.addfinalizer(scheduler.close)
    return scheduler


@pytest.mark.parametrize("load_hash", [123, -1])
def test_a_loads_renewal_asks_for_its_state_image_too(cluster, k3_scheduler, load_hash):
    """In the RPC that renews its KV chunks. A KV-only load (-1) has no image."""
    _bind_state(k3_scheduler)
    seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
    seq.offload_joint = SimpleNamespace(load_hash=load_hash)
    # The Store holds neither: that does not stop the load.
    load = LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=40)
    assert k3_scheduler._ensure_lookup_pin(seq, "1", load)
    backend = k3_scheduler._lookup_client.backend
    image = backend.image_probe.image_keys(123) if load_hash == 123 else []
    chunks = backend.renew_key_snapshot(seq, 0, 40)
    assert _exists_calls(cluster) == [[keys.STORE_TAINT_KEY, *chunks, *image]]


def test_a_state_load_without_a_kv_leg_renews_its_image(cluster, k3_scheduler):
    """HBM still holds the KV, so no KV leg's renewal asks for the image: the build
    that sends the load does. A save of the same request is no such leg."""
    _bind_state(k3_scheduler)
    seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
    seq.num_cached_tokens = 40
    k3_scheduler.update_state_after_alloc(seq)
    k3_scheduler.enqueue_state_loads([(1, 11, 0), (2, 22, 1)])
    meta = k3_scheduler.build_connector_meta()
    assert [(r.req_id, r.load_spec) for r in meta.requests] == [(1, None)]
    image_keys = k3_scheduler._lookup_client.backend.image_probe.image_keys
    images = [*image_keys(11), *image_keys(22)]
    assert _exists_calls(cluster) == [[keys.STORE_TAINT_KEY, *images]]


@pytest.fixture
def parked_joint_load(cluster, monkeypatch, scheduler_clock, k3_scheduler):
    """An engine that admitted a joint load on a tick that builds no metadata: the
    rank yields its decode to a peer's prefill, so `schedule` returns None."""
    config = ckpt_config(num_kvcache_blocks=160, offload_min_load_tokens=0)
    engine = make_scheduler(config, state_runtime=PAGED_COPY_RUNTIME)
    manager = engine.block_manager
    # What an engine configured for the Store's state tier resolves at start.
    manager._joint_chunk_tokens = CHUNK
    manager.state_offload = state_offload.StateOffloadIndex()
    manager.paged_state_checkpoints.attach_offload(manager.state_offload)
    k3_scheduler.bind_block_manager(manager)
    engine.kv_connector = k3_scheduler
    seq = stateful_seq(list(range(48)))
    backend = k3_scheduler._lookup_client.backend
    images, image_keys = backend.image_probe.keys(seq)
    held = [*backend.renew_key_snapshot(seq, 0, 40), *image_keys]
    cluster.objects[MASTER] = dict.fromkeys(held, b"")
    engine.add(seq)
    _await_store_lookup(k3_scheduler, seq)
    monkeypatch.setattr(engine, "_should_yield_decode_to_group_prefill", lambda _: True)
    assert engine.schedule() is None
    assert seq.offload_joint.load_hash == images[40 // CHUNK - 1]
    return engine, seq


def test_a_build_without_a_publish_ships_both_legs(cluster, parked_joint_load):
    """A drain (`dispatch_new=False`) builds without publishing the state loads
    first. Its KV leg alone would resume the request before the image landed."""
    engine, seq = parked_joint_load
    asked = _exists_calls(cluster)
    meta = engine.kv_connector.build_connector_meta()
    assert [r.req_id for r in meta.requests if r.load_spec] == [seq.id]
    [(req_id, h, _slot)] = meta.state_loads
    assert (req_id, h) == (seq.id, seq.offload_joint.load_hash)
    # Its lookup has just leased both: nothing is renewed, with the KV or apart.
    assert _exists_calls(cluster) == asked
    # Handed over once: neither a publish nor the next build repeats it.
    engine._publish_state_loads()
    assert engine.kv_connector.build_connector_meta().state_loads == []


def test_a_build_leaves_other_state_loads_for_the_publish(parked_joint_load):
    """A queued state load whose KV leg is not in the metadata stays queued, also
    when a save of its request is."""
    engine, seq = parked_joint_load
    manager = engine.block_manager
    other = stateful_seq(list(range(48)))
    manager.state_offload.note_stored(0x123)
    assert manager._attach_state_slots(other, 0x123)
    other.block_table, other.num_cached_tokens = [*range(100, 112)], 48
    engine.kv_connector.update_state_after_alloc(other)
    meta = engine.kv_connector.build_connector_meta()
    assert [r.req_id for r in meta.requests if not r.load_spec] == [other.id]
    assert [req_id for req_id, _h, _slot in meta.state_loads] == [seq.id]
    assert manager.take_state_loads() == [(other.id, 0x123, other.state_slot)]


def test_an_engine_that_cannot_load_asks_for_no_image(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        _bind_state(scheduler, can_load=False)
        assert scheduler._lookup_client.backend.image_probe is None
    finally:
        scheduler.close()


def test_under_pp_every_rank_holds_an_image_part(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(pp=2, tp=2))
    try:
        _bind_state(scheduler)
        probe = scheduler._lookup_client.backend.image_probe
        namespace = scheduler._namespace
        assert probe._prefixes == [
            store_k3.state_key_prefixes(namespace, rank, 4, LAYOUT_ID)[0]
            for rank in range(4)
        ]
    finally:
        scheduler.close()


def test_under_pp_only_the_stages_holding_state_are_asked(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(pp=2, tp=2))
    try:
        _bind_state(scheduler, holders=(1,))
        probe = scheduler._lookup_client.backend.image_probe
        namespace = scheduler._namespace
        assert probe._prefixes == [
            store_k3.state_key_prefixes(namespace, rank, 4, LAYOUT_ID)[0]
            for rank in (2, 3)
        ]
    finally:
        scheduler.close()


# --- the codec over the Store --------------------------------------------------


def test_a_checkpoint_round_trips_through_the_store(k3_worker):
    worker, backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert isinstance(codec, store_k3.StoreStateCodec)
    assert codec.entry_bytes == 2 * UNIT
    released = []
    assert codec.put(0xABC, [5, 2], on_source_released=lambda: released.append(1))
    assert released == [1]
    image = bytes(backend.units[5].tolist() + backend.units[2].tolist())
    assert store.objects[codec.key(0xABC)] == image
    assert store.groups[codec.key(0xABC)] == codec._group(0xABC)
    assert codec.touch(0xABC) is TouchResult.REFRESHED
    assert codec.touch(0xABD) is TouchResult.GONE

    assert codec.get(0xABC, 3)
    assert torch.equal(backend.slots[3, 0], backend.units[5])
    assert torch.equal(backend.slots[3, 1], backend.units[2])
    assert not codec.get(0xABD, 2)  # a miss
    assert codec._free.qsize() == store_k3.STATE_LANES

    # Stored once: a second store finds it and only releases its source.
    puts = sum(1 for call in store.calls if call[0] == "put")
    assert codec.put(0xABC, [5, 2], on_source_released=lambda: released.append(2))
    assert released == [1, 2]
    assert sum(1 for call in store.calls if call[0] == "put") == puts


def test_the_tier_unregisters_its_lanes_at_close(k3_worker):
    worker, _backend, store = k3_worker()
    lanes = worker._state_tier.codec._lanes.data_ptr()
    assert store.registered.get(lanes) == store_k3.STATE_LANES * 2 * UNIT
    worker.close()
    assert ("unregister", lanes) in store.calls


def test_a_failed_store_returns_its_lane(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    store.put_codes[codec.key(1)] = store_client.TRANSFER_FAIL
    assert not codec.put(1, [0, 1])
    assert codec._free.qsize() == store_k3.STATE_LANES
    assert worker._store_distrusted is None


def test_a_given_up_store_retires_its_lane_and_taints_the_store(k3_worker, monkeypatch):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    store.put_codes[codec.key(1)] = store_client.TRANSFER_FAIL
    monkeypatch.setattr(
        store_client.CallClock, "seconds", lambda _self: store_client.BATCH_WAIT_S
    )
    assert not codec.put(1, [0, 1])
    assert codec._free.qsize() == store_k3.STATE_LANES - 1
    assert worker._store_distrusted is not None
    assert keys.STORE_TAINT_KEY in store.objects
    # Loads stop; the retired lane outlives the tier.
    gets = sum(1 for call in store.calls if call[0] == "get")
    assert not codec.get(1, 0)
    assert sum(1 for call in store.calls if call[0] == "get") == gets
    kept = list(pool_mod._UNSETTLED_ALLOCATIONS)
    worker.close()
    assert len(pool_mod._UNSETTLED_ALLOCATIONS) == len(kept) + 1


def test_a_raising_put_retires_its_lane_and_taints_the_store(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    store.raise_on = "put"
    with pytest.raises(RuntimeError, match="put blew up"):
        codec.put(1, [0, 1])
    assert codec._free.qsize() == store_k3.STATE_LANES - 1
    assert worker._store_distrusted is not None


def test_a_raising_get_retires_only_its_lane(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1])
    store.raise_on = "get"
    with pytest.raises(RuntimeError, match="get blew up"):
        codec.get(1, 0)
    assert codec._free.qsize() == store_k3.STATE_LANES - 1
    assert worker._store_distrusted is None


def test_a_load_from_a_marked_store_is_refused_before_and_after_its_get(
    k3_worker, cluster
):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1])
    cluster.objects[MASTER][keys.STORE_TAINT_KEY] = b""
    assert not codec.get(1, 0)
    assert not any(call[0] == "get" for call in store.calls)
    del cluster.objects[MASTER][keys.STORE_TAINT_KEY]
    worker._store_distrusted = None

    # Marked while the get ran: what it read may be another put's late write.
    real_get = store.batch_get_into

    def get_then_mark(*args):
        codes = real_get(*args)
        cluster.objects[MASTER][keys.STORE_TAINT_KEY] = b""
        return codes

    store.batch_get_into = get_then_mark
    assert not codec.get(1, 0)
    assert codec._free.qsize() == store_k3.STATE_LANES


def test_a_transfer_waits_for_a_lane_then_fails(k3_worker, monkeypatch):
    worker, _backend, _store = k3_worker()
    codec = worker._state_tier.codec
    monkeypatch.setattr(store_k3, "LANE_WAIT_S", 0.01)
    for _ in range(store_k3.STATE_LANES):
        codec._take_lane()
    with pytest.raises(RuntimeError, match="no state lane came free"):
        codec.put(1, [0, 1])


def _touch_verdicts(worker) -> dict:
    """What a `get_finished` reports for touches: still there, by touch."""
    out = SimpleNamespace(connector_completions=set())
    worker._emit_touch_verdicts(out)
    return {
        c.operation_id: c.succeeded
        for c in out.connector_completions
        if c.channel == STATE_TOUCH_CHANNEL
    }


def test_a_steps_touches_ask_the_store_once(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1]) and codec.put(2, [2, 3])
    touches = [StateTouchId(h, i) for i, h in enumerate((1, 2, 3))]
    asked = sum(1 for call in store.calls if call[0] == "exists")
    worker._touch_states(
        SimpleNamespace(
            state_touches=touches, state_removes=[], state_stores=[], state_loads=[]
        )
    )
    worker._touch_inflight[1].result(timeout=WAIT_S)
    assert sum(1 for call in store.calls if call[0] == "exists") == asked + 1
    assert _touch_verdicts(worker) == dict(zip(touches, (True, True, False)))


def test_a_hung_store_master_never_holds_the_step_thread(k3_worker, monkeypatch):
    """`exists` has no timeout: the touch waits on its own thread, and touches
    made meanwhile go out in one batch once it returns."""
    worker, _backend, _store = k3_worker()
    codec = worker._state_tier.codec
    master = threading.Event()
    asked = []

    def touch_many(hashes):
        asked.append(list(hashes))
        master.wait(timeout=WAIT_S)
        return [TouchResult.PRESENT] * len(hashes)

    monkeypatch.setattr(codec, "touch_many", touch_many)
    first, second, third = (StateTouchId(h, h) for h in (1, 2, 3))
    worker._touch_states(
        SimpleNamespace(
            state_touches=[first], state_removes=[], state_stores=[], state_loads=[]
        )
    )
    worker._touch_states(
        SimpleNamespace(
            state_touches=[second, third], state_removes=[], state_stores=[]
        )
    )
    assert _touch_verdicts(worker) == {}  # the step went on without a verdict
    master.set()
    worker._touch_inflight[1].result(timeout=WAIT_S)
    assert _touch_verdicts(worker) == {first: True}
    worker._touch_inflight[1].result(timeout=WAIT_S)
    assert _touch_verdicts(worker) == {second: True, third: True}
    assert asked == [[1], [2, 3]]


def test_a_hung_master_holds_one_queued_touch_per_hash(k3_worker, monkeypatch):
    """Touches keep coming while `exists` hangs: each hash waits once, and a
    repeat is answered at once as present, unrefreshed."""
    worker, _backend, _store = k3_worker()
    master = threading.Event()

    def touch_many(hashes):
        master.wait(timeout=WAIT_S)
        return [TouchResult.PRESENT] * len(hashes)

    monkeypatch.setattr(worker._state_tier.codec, "touch_many", touch_many)
    worker._touch_states(
        SimpleNamespace(
            state_touches=[StateTouchId(9, 0)], state_removes=[], state_stores=[]
        )
    )
    repeats = [StateTouchId(h, g) for g in range(1, 50) for h in (1, 2)]
    for touch in repeats:
        worker._touch_states(
            SimpleNamespace(
                state_touches=[touch], state_removes=[], state_stores=[], state_loads=[]
            )
        )
    assert sorted(t.prefix_hash for t in worker._touch_queue) == [1, 2]
    assert _touch_verdicts(worker) == dict.fromkeys(repeats[2:], True)
    master.set()


def test_closing_under_a_hung_touch_returns_and_keeps_the_client_open(
    k3_worker, monkeypatch
):
    worker, _backend, store = k3_worker()
    inside, master, returned = threading.Event(), threading.Event(), threading.Event()

    def touch_many(hashes):
        inside.set()
        master.wait(timeout=WAIT_S)
        returned.set()
        return [TouchResult.PRESENT] * len(hashes)

    monkeypatch.setattr(worker._state_tier.codec, "touch_many", touch_many)
    worker._touch_states(
        SimpleNamespace(
            state_touches=[StateTouchId(1, 1)], state_removes=[], state_stores=[]
        )
    )
    assert inside.wait(timeout=WAIT_S)
    worker.close()
    # close() came back while the touch was still hung on the master.
    assert not returned.is_set() and not store.closed
    assert worker._taint_marker is None  # the worker's own users stopped first
    master.set()


def test_closing_after_a_finished_touch_closes_the_client(k3_worker):
    worker, _backend, store = k3_worker()
    worker._touch_states(
        SimpleNamespace(
            state_touches=[StateTouchId(1, 1)], state_removes=[], state_stores=[]
        )
    )
    worker._touch_inflight[1].result(timeout=WAIT_S)
    worker.close()
    assert store.closed


def test_only_an_absent_answer_drops_an_image(k3_worker, monkeypatch):
    """A negative `exists` code (`RPC_FAIL`) or a raising touch is no answer:
    the image stays indexed."""
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    for h, code in ((1, store_client.RPC_FAIL), (2, 0), (3, 1)):
        store.exist_codes[codec.key(h)] = code
    assert codec.touch_many([1, 2, 3]) == [
        TouchResult.PRESENT,
        TouchResult.GONE,
        TouchResult.REFRESHED,
    ]

    def unreachable(hashes):
        raise RuntimeError("master unreachable")

    monkeypatch.setattr(codec, "touch_many", unreachable)
    touch = StateTouchId(1, 1)
    worker._touch_states(
        SimpleNamespace(
            state_touches=[touch], state_removes=[], state_stores=[], state_loads=[]
        )
    )
    with pytest.raises(RuntimeError):
        worker._touch_inflight[1].result(timeout=WAIT_S)
    assert _touch_verdicts(worker) == {touch: True}


def test_with_every_lane_retired_nothing_waits_for_one(k3_worker, monkeypatch):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    monkeypatch.setattr(store_k3, "LANE_WAIT_S", 3600.0)
    for _ in range(store_k3.STATE_LANES):
        codec._retire(codec._take_lane(), "test")
    released = []
    calls = len(store.calls)
    assert not codec.put(1, [0, 1], on_source_released=lambda: released.append(1))
    assert not codec.get(1, 0)
    assert released == [1] and len(store.calls) == calls


def _state_meta(dispatched_at, *, stores=(), loads=()):
    meta = LMCacheOffloadMetadata()
    meta.state_stores, meta.state_loads = list(stores), list(loads)
    meta.state_dispatched_at = dispatched_at
    meta.state_dispatch_clock = store_k3.monotonic_clock_id()
    return meta


def test_a_store_dispatched_a_window_ago_packs_and_puts_nothing(
    k3_worker, monkeypatch, forward_done
):
    """The read window counts from the scheduler's stamp, where the engine's
    reclaim clock starts: a store a PP stage receives that late reads nothing,
    since the engine may have given its units to another request."""
    worker, _backend, store = k3_worker()
    tier, codec = worker._state_tier, worker._state_tier.codec
    packed, pack = [], codec._staged.pack_units
    monkeypatch.setattr(
        codec._staged, "pack_units", lambda *a: (packed.append(a[1]), pack(*a))[1]
    )
    late, fresh = StateStoreOperationId(77, 0), StateStoreOperationId(78, 0)
    window = worker._source_read_window_s
    worker._start_state_stores(
        _state_meta(time.monotonic() - window - 1, stores=[(late, [3, 4])])
    )
    tier.drain()
    assert not packed and not any(call[0] == "put" for call in store.calls)
    assert tier.take_store_reports() == (set(), {late})
    assert tier.take_source_releases() == {late}
    worker._start_state_stores(_state_meta(time.monotonic(), stores=[(fresh, [3, 4])]))
    tier.drain()
    assert packed == [(3, 4)] and tier.take_store_reports() == ({fresh}, set())


def test_a_store_waiting_past_its_deadline_for_a_lane_returns_it_unread(
    k3_worker, monkeypatch
):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    lanes = [codec._take_lane() for _ in range(store_k3.STATE_LANES)]
    packed = []
    monkeypatch.setattr(codec._staged, "pack_units", lambda *a: packed.append(a))
    deadline = time.monotonic() + 0.05

    def free_past_the_deadline():
        wait_until(lambda: time.monotonic() > deadline, "the deadline passed")
        for lane in lanes:
            codec._free.put(lane)

    threading.Thread(target=free_past_the_deadline, daemon=True).start()
    assert not codec.put(1, [0, 1], deadline=deadline)
    assert not packed and not any(call[0] == "put" for call in store.calls)
    assert codec._free.qsize() == store_k3.STATE_LANES


def test_the_scheduler_stamps_a_steps_state_transfers_where_they_start(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        _bind_state(scheduler)
        assert scheduler.build_connector_meta().state_dispatched_at is None
        before = time.monotonic()
        assert scheduler.enqueue_state_stores([(StateStoreOperationId(1, 0), [0])])
        first = scheduler._state_dispatched_at
        # A later batch of the same step keeps the earlier, stricter stamp.
        assert scheduler.enqueue_state_loads([("r1", 1, 0)])
        meta = scheduler.build_connector_meta()
        assert len(meta.state_stores) == len(meta.state_loads) == 1
        assert before <= meta.state_dispatched_at == first <= time.monotonic()
        assert meta.state_dispatch_clock == store_k3.monotonic_clock_id()
        # A step with only a load gets its own stamp.
        assert scheduler.enqueue_state_loads([("r2", 2, 1)])
        assert scheduler.build_connector_meta().state_dispatched_at > first
    finally:
        scheduler.close()


def test_a_stalled_save_is_called_stalled_inside_the_stores_window(cluster):
    """The stall escape must fire before the engine reclaims the save, on the
    Store's `save_abandon_timeout_s`, not LMCache's pin timeout."""
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config(extra=_extra(save_abandon_timeout_s=20.0))
    )
    try:
        assert scheduler.save_abandon_timeout_s() == 20.0
        assert scheduler._save_stall_s() == 16.0
        scheduler._save_inflight = {"r": "op"}
        scheduler._save_inflight_since = {"op": time.monotonic() - 17.0}
        scheduler._refresh_save_stall()
        assert scheduler._save_stalled
    finally:
        scheduler.close()


@pytest.fixture
def forward_done(monkeypatch):
    """The state transfers of a test about something else find their fence done."""
    done = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(ProducerFence, "record", lambda _self: done)


@pytest.mark.parametrize("broken", [None, "record", "wait"])
def test_a_state_load_waits_for_the_forwards_before_it(
    cluster, k3_worker, monkeypatch, broken
):
    """The slot's previous owner may still have a forward running that writes it.
    The KV leg unpacks on that forward's stream, so it records and waits on
    nothing and lands meanwhile."""
    worker, backend, _store = k3_worker()
    load = _load_req("r1", hbm=0, lmc=2 * CHUNK, block_ids=list(range(4)))
    _pushing_loader(cluster, worker, load)
    assert worker._state_tier.codec.put(77, [3, 4])
    gpu = PendingForward(monkeypatch)
    gpu.fail_records = broken == "record"
    gpu.fail_waits = broken == "wait"
    metadata = _state_meta(time.monotonic(), loads=[("r1", 77, 1)])
    metadata.add_request(load)
    try:
        worker.start_load_kv(metadata)
        _wait_kv_terminal(worker, worker._load_terminal_pusher, load.load_operation)
        wait_until(lambda: "wait" in gpu.log or broken == "record", "the fence wait")
        if broken is None:
            assert not backend.slots[1].any()
            gpu.finish()
        worker._state_tier.drain()
        done, failed = _poll_until_reported(worker, load.load_operation)
    finally:
        gpu.finish()
    assert load.load_operation in (failed if broken else done)
    assert torch.equal(backend.slots[1, 0], backend.units[3]) is (broken is None)
    assert len(gpu.events) == 1 and gpu.misuse == []


def test_a_load_dispatched_a_window_ago_writes_nothing_into_its_slot(
    k3_worker, forward_done
):
    """The engine hands an aborted request's slot to another request once the
    window passes: a load that late neither gets nor writes, and fails."""
    worker, backend, store = k3_worker()
    tier, codec = worker._state_tier, worker._state_tier.codec
    assert codec.put(77, [3, 4])
    window = worker._source_read_window_s
    worker._start_state_loads(
        _state_meta(time.monotonic() - window - 1, loads=[("late", 77, 1)])
    )
    tier.drain()
    assert tier.get_finished() == (set(), {"late"})
    assert not backend.slots[1].any()
    assert not any(call[0] == "get" for call in store.calls)
    worker._start_state_loads(_state_meta(time.monotonic(), loads=[("fresh", 77, 1)]))
    tier.drain()
    assert tier.get_finished() == ({"fresh"}, set())
    assert torch.equal(backend.slots[1, 0], backend.units[3])
    assert codec._free.qsize() == store_k3.STATE_LANES


def test_a_get_returning_past_its_deadline_is_not_unpacked(k3_worker, monkeypatch):
    worker, backend, _store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(77, [3, 4])
    get = codec._client.get

    def slow_get(*args, **kwargs):
        time.sleep(0.2)
        return get(*args, **kwargs)

    monkeypatch.setattr(codec._client, "get", slow_get)
    assert not codec.get(77, 1, deadline=time.monotonic() + 0.05)
    assert not backend.slots[1].any()
    assert codec._free.qsize() == store_k3.STATE_LANES


def test_a_joint_park_waits_out_the_stores_abandon_window(k3_worker, monkeypatch):
    """Not LMCache's window: a park must outlive every load's deadline, or a
    late KV terminal passes unarmed while the state leg is still out."""
    worker, _backend, _store = k3_worker()
    windows = []
    monkeypatch.setattr(
        worker._joint_park, "reclaim_stale_parks", lambda s, _: windows.append(s) or 0
    )
    worker._reclaim_stale_parks()
    assert windows == [worker._store_cfg.save_abandon_timeout_s]
    assert windows[0] > worker._source_read_window_s


def test_the_tier_drives_the_codec_and_reports(k3_worker):
    worker, backend, _store = k3_worker()
    tier = worker._state_tier
    assert isinstance(tier, StateOffloadTier)
    op = StateStoreOperationId(77, 0)
    tier.submit_store(op, [3, 4], SimpleNamespace(synchronize=lambda: None))
    tier.drain()
    assert tier.take_store_reports() == ({op}, set())
    tier.submit_load("r1", 77, 1, SimpleNamespace(synchronize=int))
    tier.drain()
    assert tier.get_finished() == ({"r1"}, set())
    assert torch.equal(backend.slots[1, 0], backend.units[3])


# --- load terminals a PP stage pushes to the head ------------------------------


class _Pusher:
    """Stands in for `PPKVStatusPusher`: what a load thread sent the PP head."""

    def __init__(self):
        self.sent = []

    def try_send(self, output):
        self.sent.append(output)
        return True

    def close(self):
        pass


def _pushing_loader(cluster, worker, load):
    """Give a `k3_worker` the fakes a KV load runs on, a pusher, and `load`'s chunks."""
    worker._gpu_connector = FakeGPUConnector(worker._source_group_safe)
    worker._pool = TransferSlotPool(
        device="cpu",
        chunk_bytes=CHUNK_BYTES,
        save_bytes=16 * SLOT,
        load_bytes=16 * SLOT,
        client=worker._client,
    )
    worker._rank, worker._world = 0, 1
    worker._chunk_bytes = CHUNK_BYTES
    worker._load_terminal_pusher = pusher = _Pusher()
    objects = cluster.objects.setdefault(MASTER, {})
    for index in range(int(load.load_spec.lmcache_cached_tokens) // CHUNK):
        key = _key(load.chunk_hashes, index, namespace=worker._namespace)
        objects[key] = bytes(CHUNK_BYTES)
    return pusher


def _wait_kv_terminal(worker, pusher, completion):
    wait_until(
        lambda: pusher.sent or completion in worker._done_load,
        "the KV leg's report",
    )


def _poll(worker, rounds):
    done, failed = set(), set()
    for _ in range(rounds):
        out = worker.get_finished()
        done |= out.finished_loading
        failed |= out.failed_loading
        time.sleep(0.01)
    return done, failed


def _poll_until_reported(worker, operation):
    """`_poll` until `operation` is reported, then `_poll` on to catch a second
    report of it."""
    done, failed = set(), set()

    def reported():
        out = worker.get_finished()
        done.update(out.finished_loading)
        failed.update(out.failed_loading)
        return operation in done | failed

    wait_until(reported, f"{operation}'s report")
    later_done, later_failed = _poll(worker, 10)
    return done | later_done, failed | later_failed


def test_a_kv_only_load_terminal_is_pushed_to_the_pp_head(cluster, k3_worker):
    worker, _backend, _store = k3_worker()
    load = _load_req("r0", hbm=0, lmc=2 * CHUNK, block_ids=list(range(4)))
    pusher = _pushing_loader(cluster, worker, load)
    metadata = LMCacheOffloadMetadata()
    metadata.add_request(load)
    worker.start_load_kv(metadata)
    _wait_kv_terminal(worker, pusher, load.load_operation)
    assert [out.finished_loading for out in pusher.sent] == [{load.load_operation}]
    done, failed = _poll(worker, 5)
    assert load.load_operation not in done | failed


@pytest.mark.parametrize("state_ok", [True, False])
def test_a_joint_loads_kv_terminal_waits_on_the_poll_for_its_state_leg(
    cluster, k3_worker, forward_done, state_ok
):
    worker, _backend, _store = k3_worker()
    load = _load_req("r1", hbm=0, lmc=2 * CHUNK, block_ids=list(range(4)))
    pusher = _pushing_loader(cluster, worker, load)
    codec = worker._state_tier.codec
    assert codec.put(0xABC, [5, 2])
    gate = threading.Event()
    real_get = codec.get

    def held_get(h, slot, deadline=None):
        assert gate.wait(30)
        return real_get(h, slot, deadline=deadline) if state_ok else False

    codec.get = held_get
    metadata = LMCacheOffloadMetadata()
    metadata.add_request(load)
    metadata.state_loads = [("r1", 0xABC, 3)]
    worker.start_load_kv(metadata)
    # The KV leg lands while the state leg is held: kept for the poll, not pushed.
    _wait_kv_terminal(worker, pusher, load.load_operation)
    assert pusher.sent == []
    done, failed = _poll(worker, 10)
    assert load.load_operation not in done | failed
    gate.set()
    worker._state_tier.drain()
    done, failed = _poll_until_reported(worker, load.load_operation)
    assert pusher.sent == []
    if state_ok:
        assert load.load_operation in done and load.load_operation not in failed
    else:
        assert load.load_operation in failed and load.load_operation not in done
    assert not worker._joint_park.waits_for(load.load_operation)


def test_a_park_waits_for_a_state_get_that_outlasts_its_window(
    cluster, k3_worker, forward_done, monkeypatch
):
    """A Store `get` can outlast the park window (a 60 s batch wait, a master
    call with no timeout) without being lost: the park keeps the KV leg until
    the state leg reports, here a failure, which fails the pair."""
    worker, _backend, _store = k3_worker()
    load = _load_req("r1", hbm=0, lmc=2 * CHUNK, block_ids=list(range(4)))
    pusher = _pushing_loader(cluster, worker, load)
    codec = worker._state_tier.codec
    assert codec.put(0xABC, [5, 2])
    gate = threading.Event()

    def held_get(h, slot, deadline=None):
        assert gate.wait(30)
        return False

    codec.get = held_get
    monkeypatch.setattr(worker, "_joint_park_window_s", lambda: 1e-3)
    metadata = LMCacheOffloadMetadata()
    metadata.add_request(load)
    metadata.state_loads = [("r1", 0xABC, 3)]
    worker.start_load_kv(metadata)
    _wait_kv_terminal(worker, pusher, load.load_operation)
    done, failed = _poll(worker, 10)
    assert load.load_operation not in done | failed
    assert worker._joint_park.waits_for(load.load_operation)
    gate.set()
    worker._state_tier.drain()
    done, failed = _poll_until_reported(worker, load.load_operation)
    assert load.load_operation in failed and load.load_operation not in done
    assert pusher.sent == [] and worker._state_tier.loads_unreported() == set()


def _armed(worker):
    load = _load_req("r1", hbm=0, lmc=2 * CHUNK, block_ids=list(range(4)))
    worker._arm_joint_loads(
        SimpleNamespace(state_loads=[("r1", 0xABC, 3)], requests=[load])
    )
    return load.load_operation


def test_a_kv_leg_landing_after_its_park_expired_fails_the_pair(k3_worker, monkeypatch):
    """The state get missed at once; the KV get outlasts the park window. Its
    success must not resume the request over a state nothing loaded."""
    worker, _backend, _store = k3_worker()
    kv = _armed(worker)
    assert worker._settle_joint(set(), set(), set(), {"r1"}) == (set(), set())
    monkeypatch.setattr(worker, "_joint_park_window_s", lambda: 1e-3)
    time.sleep(0.01)
    worker._reclaim_stale_parks()
    assert not worker._joint_park.waits_for(kv)
    assert not worker._pushes_load_terminal(kv)  # kept for the poll, under PP too
    assert worker._settle_joint({kv}, set(), set(), set()) == (set(), {kv})
    assert worker._joint_park.take_dispositions() == {kv: False}
    # Reported once: a later report under the id is no longer the park's.
    assert worker._settle_joint({kv}, set(), set(), set()) == ({kv}, set())


def test_a_park_holding_its_kv_leg_fails_the_pair_when_it_expires(
    k3_worker, monkeypatch
):
    """The KV leg landed and was held; the state report never comes. The
    expiry wakes the request as a failure, the late state report is dropped."""
    worker, _backend, _store = k3_worker()
    kv = _armed(worker)
    assert worker._settle_joint({kv}, set(), set(), set()) == (set(), set())
    monkeypatch.setattr(worker, "_joint_park_window_s", lambda: 1e-3)
    time.sleep(0.01)
    worker._reclaim_stale_parks()
    assert worker._joint_park.take_ready() == (set(), {kv})
    assert worker._joint_park.take_dispositions() == {kv: True}
    assert worker._settle_joint(set(), set(), {"r1"}, set()) == (set(), set())


def test_an_expiring_park_is_never_unseen_by_a_kv_load_thread(k3_worker, monkeypatch):
    """The PP push asks `waits_for` then `expired` without the sweep's help:
    the tombstone is filed before the park is dropped, and a state leg that
    already reported leaves no bare-id tombstone to crowd the bounded memory."""
    worker, _backend, _store = k3_worker()
    kv = _armed(worker)
    worker._settle_joint(set(), set(), set(), {"r1"})
    park = worker._joint_park
    purge = park._purge

    def seen_purge(key):
        assert park.waits_for(kv) or park.expired(kv)
        purge(key)
        assert park.expired(kv)

    monkeypatch.setattr(park, "_purge", seen_purge)
    monkeypatch.setattr(worker, "_joint_park_window_s", lambda: 1e-3)
    time.sleep(0.01)
    worker._reclaim_stale_parks()
    assert park.expired(kv) and not park.expired("r1")


def test_a_park_armed_again_supersedes_its_expired_tombstone(k3_worker, monkeypatch):
    """Re-admitted before the expired park's KV report came: the new park
    settles, and no stale tombstone fails a later report under the id."""
    worker, _backend, _store = k3_worker()
    kv = _armed(worker)
    monkeypatch.setattr(worker, "_joint_park_window_s", lambda: 1e-3)
    time.sleep(0.01)
    worker._reclaim_stale_parks()
    assert worker._joint_park.expired(kv)
    assert _armed(worker) == kv and not worker._joint_park.expired(kv)
    assert worker._settle_joint({kv}, set(), {"r1"}, set()) == ({kv}, set())
    assert worker._settle_joint({kv}, set(), set(), set()) == ({kv}, set())


# --- the engine's view ---------------------------------------------------------


def _store_kvc(**overrides):
    kvc = {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
        "kv_connector_extra_config": _extra(chunk_tokens=512),
    }
    kvc.update(overrides)
    return kvc


def _multi_kvc():
    return {
        "kv_connector": "multi",
        "connectors": [
            {"kv_connector": "mooncake", "kv_role": "kv_producer"},
            _store_kvc(),
        ],
    }


@pytest.mark.parametrize("kvc", [_store_kvc(), _multi_kvc()], ids=["alone", "multi"])
def test_the_engine_sees_a_store_hosted_state_tier(kvc):
    config = _k3_config(kv_transfer_config=kvc)
    capability = state_offload.state_tier_capability(config)
    assert capability.hosts_state_tier, capability.reason
    assert capability.can_store_state and capability.can_load_state
    # The joint boundary is on the Store's chunk grid.
    assert state_offload.state_tier_chunk_tokens(config) == 512
    assert state_offload.state_tier_verified_for_s(config) == 5.0


def test_the_engine_index_takes_no_cpu_budget_cap_on_the_store():
    spec = SimpleNamespace(image_bytes=1 << 20, pipeline_op_bytes=0)
    store = _k3_config(kv_transfer_config=_store_kvc())
    assert state_offload.state_tier_index_cap(spec, store) is None
    lmcache = _k3_config(
        kv_transfer_config={"kv_connector": "lmcache_offload", "kv_role": "offload"}
    )
    cap = state_offload.state_tier_index_cap(spec, lmcache)
    assert cap == state_offload.state_tier_cpu_entries(spec, lmcache)
    assert state_offload.state_tier_index_cap(None, lmcache) is None


def test_a_store_image_is_trusted_for_the_floor(monkeypatch):
    """The Store evicts on its own clock: a confirmed image is trusted for the
    floor, however large an LMCache pool would make it."""
    pool = SimpleNamespace(max_local_cpu_size=4096.0)
    monkeypatch.setattr(state_offload, "_lmcache_engine_config", lambda c: pool)
    assert state_offload.tier_verified_for_s(4096.0) > (
        state_offload._TIER_VERIFIED_MIN_S
    )
    store = _k3_config(kv_transfer_config=_store_kvc())
    assert (
        state_offload.state_tier_verified_for_s(store)
        == state_offload._TIER_VERIFIED_MIN_S
    )


def test_the_store_hosts_no_state_tier_for_another_layout(monkeypatch):
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _config: "qwen")
    config = _k3_config(kv_transfer_config=_store_kvc())
    capability = state_offload.state_tier_capability(config)
    assert not capability.hosts_state_tier
    assert "mooncake_store keeps no 'qwen' state" in capability.reason


def test_two_state_tier_hosts_under_multi_are_refused():
    kvc = {
        "kv_connector": "multi",
        "connectors": [
            {"kv_connector": "lmcache_offload", "kv_role": "offload"},
            _store_kvc(),
        ],
    }
    with pytest.raises(ValueError, match="lists 2 offload connectors"):
        state_offload.state_tier_capability(_k3_config(kv_transfer_config=kvc))


def _windowed(monkeypatch, windowed=True):
    """An M3 model whose DSpark draft keeps its window as per-request state."""
    from atom.spec_decode import draft_window as dw

    window = dw.DraftWindow(window=40, read_page=4, lookahead=4, block_size=4)
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _config: "m3")
    monkeypatch.setattr(dw, "draft_window", lambda _c: window if windowed else None)


@pytest.mark.parametrize("windowed", [True, False])
def test_m3_hosts_a_store_state_tier_only_for_a_draft_window(monkeypatch, windowed):
    from atom.kv_transfer.offload.mooncake_store.config import store_state_tier

    _windowed(monkeypatch, windowed)
    config = _config(kv_transfer_config=_store_kvc())
    assert store_state_tier(config) is windowed
    capability = state_offload.state_tier_capability(config)
    assert capability.hosts_state_tier is windowed


def test_m3_draft_window_state_stays_off_lmcache(monkeypatch):
    _windowed(monkeypatch)
    config = _config(
        kv_transfer_config={"kv_connector": "lmcache_offload", "kv_role": "offload"}
    )
    assert not state_offload.state_tier_capability(config).hosts_state_tier


def _m3_dspark(window_state):
    """An M3.1 model with a DSpark draft; `window_state` keeps its window as state."""
    draft = SimpleNamespace(
        architectures=["DSparkMiniMaxDraftModel"], sliding_window=4096
    )
    return {
        "hf_config": SimpleNamespace(num_hidden_layers=4, model_type="minimax_m3"),
        "speculative_config": SimpleNamespace(
            draft_model_hf_config=draft, num_speculative_tokens=7
        ),
        "dspark": SimpleNamespace(draft_window_state=window_state),
    }


@pytest.mark.parametrize("window_state", [True, False])
def test_an_m3_draft_window_keeps_the_store_state_tier_under_pp(window_state):
    """Its PAGE checkpoints span the stages, a stage without the draft joining
    at no bytes."""
    config = _config(pp=2, kv_transfer_config=_store_kvc(), **_m3_dspark(window_state))
    capability = state_offload.state_tier_capability(config)
    assert capability.hosts_state_tier is window_state, capability.reason
    assert capability.keeps_empty_images is window_state


class EmptyBackend(Backend):
    """A PP stage holding none of the state: no slot bytes, no image."""

    def __init__(self) -> None:
        super().__init__()
        self.model_runner.state_runtime.checkpoint_spec.image_bytes = 0

    def state_entry_views(self, slot):
        return []


def test_a_stage_holding_no_state_gets_the_null_codec(k3_worker):
    worker, _, _ = k3_worker(backend=EmptyBackend())
    assert isinstance(worker._state_tier.codec, store_k3.NullStateCodec)


def test_a_stage_holding_no_state_answers_every_image_whole():
    codec = store_k3.NullStateCodec()
    released = []
    assert codec.put(1, [0, 1], on_source_released=lambda: released.append(1))
    assert released == [1]
    assert codec.get(1, 0)
    assert codec.touch(1) is TouchResult.REFRESHED
    assert codec.touch_many([1, 2]) == [TouchResult.REFRESHED] * 2


def test_a_segment_gather_is_built_on_the_stream_that_reads_it(monkeypatch):
    """Its device metadata comes from the caching allocator. Built on the
    thread's default stream, the address table could get storage a kernel
    still queued there writes after the upload, and the pack then reads a
    wild address."""
    from atom.kv_transfer.offload.hybrid.kimi_k3 import staging

    events = []

    class _Stream:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            events.append(("enter", self.name))

        def __exit__(self, *exc):
            events.append(("exit", self.name))

    state = SimpleNamespace(pack_stream="pack", stream_ctx=_Stream)

    def prepare(sizes, device):
        events.append(("prepare",))
        return SimpleNamespace(nbytes=int(sizes.sum()))

    monkeypatch.setitem(
        sys.modules,
        "atom.kv_transfer.offload.dense.triton_kv_staging",
        SimpleNamespace(
            prepare_segment_gather=prepare, fused_pack_segments=lambda *a: None
        ),
    )
    transfer = staging.StagedTransfer("cpu", staging_buffer_bytes=64)
    monkeypatch.setattr(transfer, "thread_state", lambda: state)
    monkeypatch.setattr(transfer, "_gather", lambda nbytes, dst, launch: None)
    sizes = np.array([32, 32], dtype=np.int64)
    transfer.pack_segments([1, 2], sizes, None)
    transfer.pack_segments([3, 4], sizes, None)  # cached: built once
    assert events == [("enter", "pack"), ("prepare",), ("exit", "pack")]


# --- ATOM_STORE_STATE_DROP_SUPERSEDED --------------------------------------------


def test_superseded_images_need_the_switch_and_a_storing_engine(cluster, monkeypatch):
    monkeypatch.delenv("ATOM_STORE_STATE_DROP_SUPERSEDED", raising=False)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler, verified_for_s=5.0)
        assert index.retention is None
        index.note_stored(9)
        index.on_release("r1", 4, (9,), lambda h: False, lambda: (9,))
        index.publish_touches(scheduler)
        meta = scheduler.build_connector_meta()
        assert meta.state_removes == [] and meta.state_touches == []
    finally:
        scheduler.close()


@pytest.fixture
def remove_clock(monkeypatch):
    """The retention policy's monotonic clock, advanced by hand."""
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        superseded_images, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    return clock


def test_retired_images_ride_the_metadata_once_and_leave_discovery(
    cluster, monkeypatch, remove_clock
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler)
        policy = index.retention
        assert isinstance(policy, superseded_images.SupersededImages)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        chain = chained_block_hashes(seq.token_ids, BLOCK, 0, 8, -1)
        index.note_stored(chain[5])
        index.on_release("r1", chain[5], (chain[7],), lambda h: False, lambda: chain)
        assert not scheduler.has_pending_work()
        index.note_stored(chain[7])
        # Held until its readers' lease is over, and no idle engine polls for it.
        remove_clock.now += store_client.READ_LEASE_S
        assert not scheduler.has_pending_work()
        meta = scheduler.build_connector_meta()
        assert meta.state_removes == [] and not meta.has_work()
        remove_clock.now = 1000.0 + superseded_images._REMOVE_DELAY_S
        # Due: work enough for a step that has no other.
        assert scheduler.has_pending_work()
        meta = scheduler.build_connector_meta()
        assert meta.state_removes == [chain[5]] and meta.has_work()
        assert not scheduler.has_pending_work()
        assert scheduler.build_connector_meta().state_removes == []
        # A retired image is neither asked by the lookup nor found again.
        probe = scheduler._lookup_client.backend.image_probe
        hashes, _keys = probe.keys(seq)
        assert chain[5] not in hashes and chain[7] in hashes
    finally:
        scheduler.close()


def test_an_image_stored_again_while_its_removal_is_held_stays(
    cluster, monkeypatch, remove_clock
):
    """One decision, on the scheduler: a store that goes out, or one reported,
    before the removal is due drops it, and the workers never hear of it."""
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler)
        for old in (4, 5, 6):
            index.note_stored(old)
            index.on_release(f"r{old}", old, (9,), lambda h: False, lambda: (9,))
        index.note_stored(9)
        assert list(index.retention.retired) == [4, 5, 6]
        remove_clock.now += superseded_images._REMOVE_DELAY_S
        assert scheduler.enqueue_state_stores([(SimpleNamespace(prefix_hash=4), [0])])
        index.note_stored(5)
        assert scheduler.build_connector_meta().state_removes == [6]
        assert not scheduler.has_pending_work()
        # Retired once more: held anew from there.
        index.on_release("r5", 5, (9,), lambda h: False, lambda: (9,))
        index.note_stored(9)
        assert not scheduler.has_pending_work()
        remove_clock.now += superseded_images._REMOVE_DELAY_S
        assert scheduler.build_connector_meta().state_removes == [5]
    finally:
        scheduler.close()


def _step(scheduler, index, workers, connector=None) -> list[KVConnectorOutput]:
    """A step's touches and questions, and what each worker reports for them."""
    index.publish_touches(connector or scheduler)
    meta = scheduler.build_connector_meta()
    outputs = []
    for worker in workers:
        outputs.append(KVConnectorOutput())
        worker._touch_states(meta)
        while worker._touch_inflight is not None:
            wait_until(worker._touch_inflight[1].done, "the Store's answer")
            worker._emit_touch_verdicts(outputs[-1])
    return outputs


@pytest.mark.parametrize("switch", ["0", "1"])
def test_retiring_an_image_leaves_the_eviction_order_as_it_was(
    cluster, k3_worker, monkeypatch, offload_clock, remove_clock, switch
):
    """The Store evicts the oldest lease first. A lease on the newer image at the
    release would move it behind the KV chunks other conversations put after it,
    and the Store would evict one of those in its place."""
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", switch)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler, verified_for_s=5.0)
        worker, _backend, store = k3_worker()
        codec = worker._state_tier.codec
        for h in (4, 9):
            assert codec.put(h, [0, 1])
            index.note_stored(h)
        cluster.now = 5.0
        for chunk in ("kv0", "kv1"):
            store.objects[chunk], store.leases[chunk] = b"kv", cluster.now
        cluster.now = 30.0
        offload_clock[0] += 30.0
        remove_clock.now += 30.0
        index.on_release("r1", 4, (9,), lambda h: False, lambda: (9,))
        [output] = _step(scheduler, index, [worker])
        scheduler.process_completions(output)
        index.collect_touch_verdicts(scheduler)
        assert index.could_serve(4) is (switch == "0")  # retired, not yet removed
        assert cluster.evict(MASTER, 2) == {codec.key(4), codec.key(9)}
        asked = [call for call in store.calls if call[0] == "probe"]
        assert asked == ([("probe", [codec.key(9)])] if switch == "1" else [])
    finally:
        scheduler.close()


class _AskedStore:
    """A Store scheduler with the policy, over workers with a Store client each.
    Image 4 was superseded by 9, which landed long before the release."""

    def __init__(self, k3_worker, advance, backends=(None, None)) -> None:
        self.scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
        self.index = _bind_state(self.scheduler, verified_for_s=5.0)
        built = [k3_worker(backend=backend) for backend in backends]
        self.workers = [worker for worker, _backend, _store in built]
        self.stores = [store for _worker, _backend, store in built]
        self.aggregator = KVOutputAggregator(world_size=len(built))
        self.advance = advance
        for h in (4, 9):
            self.index.note_stored(h)
        advance(60.0)
        self.index.on_release("r1", 4, (9,), lambda h: False, lambda: (9,))

    def step(self, connector=None) -> list[KVConnectorOutput]:
        return _step(self.scheduler, self.index, self.workers, connector)

    def report(self, outputs, connector=None) -> None:
        connector = connector or self.scheduler
        merged = self.aggregator.aggregate(outputs)
        assert not connector.process_completions(merged).connector_completions
        self.index.collect_touch_verdicts(connector)


@pytest.fixture
def asked_store(cluster, k3_worker, monkeypatch, offload_clock, remove_clock):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    built = []

    def advance(seconds):  # the index's clock and the policy's
        offload_clock[0] += seconds
        remove_clock.now += seconds

    def build(**kwargs):
        built.append(_AskedStore(k3_worker, advance, **kwargs))
        return built[-1]

    yield build
    for engine in built:
        engine.scheduler.close()


@pytest.mark.parametrize(
    "codes, retired, unanswered",
    [
        ((1, 1), [4], 0),
        ((1, store_client.RPC_FAIL), [], 1),
        ((store_client.RPC_FAIL, store_client.RPC_FAIL), [], 1),
        ((1, 0), [], 0),
        ((0, store_client.RPC_FAIL), [], 0),
    ],
)
def test_the_old_image_goes_once_every_rank_has_the_newer_one(
    asked_store, codes, retired, unanswered
):
    engine = asked_store()
    key = engine.workers[0]._state_tier.codec.key(9)
    for store, code in zip(engine.stores, codes):
        store.exist_codes[key] = code
    # The question goes out with the next step; an idle engine does not poll.
    assert not engine.scheduler.has_pending_work()
    first, second = engine.step()
    for store in engine.stores:  # one question, and no lease
        assert store.calls.count(("probe", [key])) == 1
        assert ("exists", [key]) not in store.calls and key not in store.leases
    engine.report([first, KVConnectorOutput()])  # one rank's answer is none
    assert not engine.index.retention.retired
    engine.report([KVConnectorOutput(), second])
    assert list(engine.index.retention.retired) == retired
    assert engine.index.could_serve(4) is (not retired)
    # Gone on one rank is gone; an unanswered question says nothing.
    assert engine.index.could_serve(9) is (0 not in codes)
    stats = engine.index.stats()
    assert stats["successors_gone"] == (0 in codes)
    assert stats["probes_unanswered"] == unanswered
    # The touch counters are about touches.
    assert stats["touch_misses"] == 0
    assert engine.scheduler.get_statistics()["state_touches_unrefreshed"] == 0
    # Asked once per release, whatever the answer.
    assert engine.scheduler.build_connector_meta().state_touches == []


def test_a_raising_question_leaves_the_old_image_waiting(asked_store):
    """As with a Store package that has no `batch_probe_key`."""
    engine = asked_store()
    assert engine.workers[0]._state_tier.codec.put(9, [0, 1])
    engine.stores[1].raise_on = "probe"
    engine.report(engine.step())
    assert engine.index.could_serve(4) and engine.index.could_serve(9)
    # A later release asks again, for every image that waits.
    engine.stores[1].raise_on = None
    engine.index.note_stored(5)
    engine.advance(60.0)
    engine.index.on_release("r2", 5, (9,), lambda h: False, lambda: (9,))
    engine.report(engine.step())
    assert sorted(engine.index.retention.retired) == [4, 5]


def test_a_failed_question_costs_an_admissions_touch_nothing(asked_store):
    """Both for the same image in one step: a batch each, the touch first."""
    engine = asked_store()
    codec = engine.workers[0]._state_tier.codec
    assert codec.put(9, [0, 1])
    for store in engine.stores:
        store.calls.clear()
        store.raise_on = "probe"
    engine.index.want_touch(9)
    engine.report(engine.step())
    for store in engine.stores:
        assert store.calls == [("exists", [codec.key(9)]), ("probe", [codec.key(9)])]
    assert engine.index.could_serve(4)  # the touch is no answer to the question
    assert engine.index.stats()["probes_unanswered"] == 1
    assert engine.scheduler.get_statistics()["state_touches_unrefreshed"] == 0


@pytest.mark.parametrize("answers_late", [False, True])
def test_waiting_touches_and_questions_take_turns(k3_worker, answers_late):
    """Every step brings a touch and a question, and sees one batch answered
    (`answers_late`: the first only a step later). A question is asked within two
    steps, and a touch waits for one batch of questions at most."""
    worker, _backend, store = k3_worker()
    key = worker._state_tier.codec.key
    store.calls.clear()
    sent: list[str] = []  # the kind of every batch so far
    asked: dict[str, int] = {}  # key -> the step it went out in
    waited: dict[str, int] = {}  # touched key -> question batches it waited for
    answered = longest = 0  # question batches; both queues

    def batch_out() -> None:
        wait_until(worker._touch_inflight[1].done, "the Store's answer")

    for step in range(12):
        touch = StateTouchId(1000 + step, step)
        probe = superseded_images.StateProbeId(step, step, 0.0)
        waited[key(1000 + step)] = -answered
        worker._touch_states(
            SimpleNamespace(
                state_touches=[touch, probe], state_removes=[], state_stores=[]
            )
        )
        batch_out()
        if step or not answers_late:
            answered += store.calls[-1][0] == "probe"
            worker._emit_touch_verdicts(KVConnectorOutput())
            batch_out()
        for kind, names in store.calls[len(sent) :]:
            sent.append(kind)
            for name in names:
                asked[name] = step
                if kind == "exists":
                    waited[name] += answered
        longest = max(longest, len(worker._touch_queue + worker._probe_queue))
    for step in range(10):
        assert asked.get(key(step), 99) <= step + 2
        assert asked[key(1000 + step)] <= step + 2 and waited[key(1000 + step)] <= 1
    assert longest <= 3


def test_a_question_and_a_touch_of_one_image_queue_beside_each_other(
    k3_worker, monkeypatch
):
    """While `exists` hangs: a touch the question replaced would grant no lease.
    A repeat of either is not queued."""
    worker, _backend, _store = k3_worker()
    master = threading.Event()

    def touch_many(hashes):
        master.wait(timeout=WAIT_S)
        return [TouchResult.REFRESHED] * len(hashes)

    monkeypatch.setattr(worker._state_tier.codec, "touch_many", touch_many)
    probe, again = (superseded_images.StateProbeId(9, n, 0.0) for n in range(2))
    touches = [StateTouchId(1, 0), probe, StateTouchId(9, 1), StateTouchId(9, 2), again]
    for touch in touches:
        worker._touch_states(
            SimpleNamespace(
                state_touches=[touch], state_removes=[], state_stores=[], state_loads=[]
            )
        )
    assert worker._touch_queue == [StateTouchId(9, 1)]
    assert worker._probe_queue == [probe]
    master.set()


def test_a_stage_holding_no_state_answers_for_the_newer_image(asked_store):
    engine = asked_store(backends=(None, EmptyBackend()))
    assert engine.workers[0]._state_tier.codec.put(9, [0, 1])
    engine.report(engine.step())
    assert list(engine.index.retention.retired) == [4]


def test_the_answer_reaches_the_policy_through_multi(asked_store):
    engine = asked_store()
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [SimpleNamespace(), engine.scheduler]
    assert engine.workers[0]._state_tier.codec.put(9, [0, 1])
    engine.report(engine.step(multi), multi)
    assert list(engine.index.retention.retired) == [4]


def test_a_refused_removal_is_not_sent_again(k3_worker, monkeypatch):
    """Past its own reader's lease, a refusal is another reader's: it stays."""
    worker, _backend, store = k3_worker()
    sent = []

    def batch_remove(keys, force=False):
        sent.append((list(keys), force))
        return [store_client.OBJECT_HAS_LEASE, store_client.OBJECT_NOT_FOUND]

    monkeypatch.setattr(store, "batch_remove", batch_remove, raising=False)
    for removes in ([7, 8], [], []):
        worker._touch_states(
            SimpleNamespace(
                state_touches=[],
                state_removes=removes,
                state_stores=[],
                state_loads=[],
            )
        )
        # The last counter the completion callback moves.
        wait_until(lambda: worker._remover.leased >= 1, "the refusals")
    key = worker._state_tier.codec.key
    assert sent == [([key(7), key(8)], False)]
    # The leased key was refused (and retried); the already-gone key counts as
    # removed under the one Store-code classification.
    assert worker._remover.removed == 1
    assert worker._remover.refused == 1
    assert worker._remover.leased == 1


def test_a_worker_removes_superseded_images_in_one_batch(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1]) and codec.put(2, [2, 3])
    worker._touch_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[1, 3],
            state_stores=[],
            state_loads=[],
        )
    )
    # The counters move in the completion callback, after `done()` turns true.
    wait_until(
        lambda: worker._remover.removed == 2  # 3 was already gone
        and worker._remover.refused == 0,
        WAIT_S,
    )
    assert codec.key(1) not in store.objects and codec.key(2) in store.objects


def test_one_remove_batch_is_out_at_a_time_and_keeps_the_client_open(k3_worker):
    from concurrent.futures import Future

    worker, _backend, _store = k3_worker()
    pending = Future()
    worker._remover.inflight = pending
    assert not worker._store_calls_done()
    worker._touch_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[5, 6, 5],
            state_stores=[],
            state_loads=[],
        )
    )
    # Queued behind the batch still out, coalesced, not submitted.
    assert worker._remover.inflight is pending
    assert list(worker._remover.queue) == [5, 6]
    pending.set_result([0])
    assert worker._store_calls_done()
    worker._touch_states(
        SimpleNamespace(
            state_touches=[], state_removes=[], state_stores=[], state_loads=[]
        )
    )
    assert worker._remover.inflight is not pending and not worker._remover.queue


def test_the_remove_queue_is_bounded(k3_worker, monkeypatch):
    from concurrent.futures import Future

    monkeypatch.setattr(store_k3, "_REMOVE_QUEUE_CAP", 2)
    worker, _backend, _store = k3_worker()
    worker._remover.inflight = Future()
    worker._touch_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[1, 2, 3],
            state_stores=[],
            state_loads=[],
        )
    )
    assert list(worker._remover.queue) == [1, 2]
    assert worker._remover.dropped == 1
    worker._remover.inflight.set_result([])


def test_a_producer_that_cannot_load_still_retires_superseded_images(
    cluster, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler, can_load=False)
        assert scheduler._lookup_client.backend.image_probe is None
        assert isinstance(index.retention, superseded_images.SupersededImages)
    finally:
        scheduler.close()


def test_a_finished_remove_batch_sends_the_queued_one_without_another_step(
    k3_worker,
):
    from concurrent.futures import Future

    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(7, [0, 1])
    first = Future()
    worker._remover.inflight = first
    worker._touch_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[7],
            state_stores=[],
            state_loads=[],
        )
    )
    assert list(worker._remover.queue) == [7]
    worker._remover.batches[first] = []
    first.add_done_callback(worker._note_removes)
    first.set_result(([], []))  # the batch out finishes; no metadata follows
    wait_until(lambda: codec.key(7) not in store.objects, WAIT_S)
    assert not worker._remover.queue


def test_a_state_store_drops_its_queued_removal(k3_worker):
    from concurrent.futures import Future

    worker, _backend, _store = k3_worker()
    worker._remover.inflight = Future()
    worker._touch_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[7, 8],
            state_stores=[],
            state_loads=[],
        )
    )
    op = SimpleNamespace(prefix_hash=7)
    worker._remove_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[],
            state_stores=[(op, [0])],
            state_loads=[],
        )
    )
    assert list(worker._remover.queue) == [8]
    worker._remover.inflight.set_result([])


def test_a_load_only_engine_gets_no_retention_policy(cluster, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler, can_store=False)
        assert index.retention is None and scheduler._superseded is None
    finally:
        scheduler.close()


def test_a_retired_image_found_by_a_lookup_is_not_adopted(
    cluster, k3_worker, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config(offload_min_load_tokens=0)
    )
    try:
        index = _bind_state(scheduler)
        policy = index.retention
        worker, _backend, _store = k3_worker(namespace=scheduler._namespace)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        kv = keys.chunk_keys(
            scheduler._namespace, 0, 1, prompt_chunk_hashes(seq, CHUNK), 0, 5
        )
        cluster.objects.setdefault(MASTER, {}).update(dict.fromkeys(kv, b"kv"))
        chain = chained_block_hashes(seq.token_ids, BLOCK, 0, 8, -1)
        assert worker._state_tier.codec.put(chain[7], [0, 1])
        policy.retired[chain[7]] = None
        # Asked anyway (the probe's skip set is bypassed) and found present:
        # the found-image path must still not adopt it.
        scheduler._lookup_client.backend.image_probe.skip = {}
        _completed_match(scheduler, seq)
        assert not index.could_serve(chain[7])
    finally:
        scheduler.close()


def test_images_a_lookup_finds_are_no_store_events_for_retention(
    cluster, k3_worker, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config(offload_min_load_tokens=0)
    )
    try:
        index = _bind_state(scheduler)
        policy = index.retention
        worker, _backend, _store = k3_worker(namespace=scheduler._namespace)
        codec = worker._state_tier.codec
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        kv = keys.chunk_keys(
            scheduler._namespace, 0, 1, prompt_chunk_hashes(seq, CHUNK), 0, 5
        )
        cluster.objects.setdefault(MASTER, {}).update(dict.fromkeys(kv, b"kv"))
        chain = chained_block_hashes(seq.token_ids, BLOCK, 0, 8, -1)
        old, new = chain[5], chain[7]
        index.note_stored(old)
        # old waits on new
        index.on_release("r1", old, (new,), lambda h: False, lambda: chain)
        # Another server stored both images; this engine's lookup finds them.
        assert codec.put(old, [0, 1]) and codec.put(new, [2, 3])
        _completed_match(scheduler, seq)
        assert index.could_serve(new)  # adopted for voting
        # Neither finding new nor finding old is a store this engine saw land.
        assert index.could_serve(old) and not policy.retired
        index.note_stored(new)  # new's store lands here
        assert not index.could_serve(old) and list(policy.retired) == [old]
    finally:
        scheduler.close()


def test_the_remove_thread_starts_only_with_a_removal(k3_worker):
    worker, _backend, _store = k3_worker()
    worker._touch_states(
        SimpleNamespace(
            state_touches=[], state_removes=[], state_stores=[], state_loads=[]
        )
    )
    assert worker._remover.executor is None
    worker.close()
    worker._remover.queue[5] = None
    worker._send_removes()  # after close: no thread is started
    assert worker._remover.executor is None


def test_superseded_images_stay_off_when_dp_ranks_share_the_store(
    cluster, monkeypatch, caplog
):
    import logging

    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    monkeypatch.delenv("ATOM_DP_SESSION_AFFINITY", raising=False)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        scheduler._config.parallel_config = SimpleNamespace(data_parallel_size=2)
        with caplog.at_level(logging.WARNING, logger="atom"):
            index = _bind_state(scheduler)
        assert index.retention is None and scheduler._superseded is None
        assert "DP ranks share the Store namespace" in caplog.text
    finally:
        scheduler.close()


@pytest.mark.parametrize(
    "ranks, affinity, on",
    [(8, "1", True), (8, "0", False), (1, "1", True), (1, "0", True)],
)
def test_dp_ranks_drop_superseded_images_only_with_session_affinity(
    cluster, monkeypatch, caplog, ranks, affinity, on
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", affinity)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        scheduler._config.parallel_config = SimpleNamespace(data_parallel_size=ranks)
        with caplog.at_level("INFO", logger="atom"):
            index = _bind_state(scheduler)
        assert (index.retention is not None) is on
        assert ("ATOM_DP_SESSION_AFFINITY=1 turns it on" in caplog.text) is not on
        # The ranks' start-up line names what affinity needs of a request.
        for name in ("X-Session-ID", "dp_session_id"):
            assert (name in caplog.text) is (on and ranks > 1)
        if on:
            assert index.retention is scheduler._superseded
    finally:
        scheduler.close()


@pytest.mark.parametrize("ranks", [1, 8])
def test_session_affinity_alone_turns_nothing_on(cluster, monkeypatch, ranks):
    monkeypatch.delenv("ATOM_STORE_STATE_DROP_SUPERSEDED", raising=False)
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        scheduler._config.parallel_config = SimpleNamespace(data_parallel_size=ranks)
        assert _bind_state(scheduler).retention is None
    finally:
        scheduler.close()


def test_retention_counters_reach_the_stats_lines(k3_worker, caplog, monkeypatch):
    import logging

    index = state_offload.StateOffloadIndex()
    policy = index.retention = superseded_images.SupersededImages()
    index.note_stored(4)
    index.on_release("r1", 4, (9,), lambda h: False, lambda: (9,))
    index.note_stored(9)
    assert index.stats()["images_retired"] == 1  # the `state checkpoints:` line
    assert list(policy.retired) == [4]
    worker, _backend, _store = k3_worker()
    worker._remover.removed, worker._remover.refused = 2, 4
    worker._remover.leased = 3
    worker._next_stats_log_at = 0.0
    # The fixture builds no KV pool or rank; the line needs both.
    monkeypatch.setattr(
        worker,
        "_pool",
        SimpleNamespace(quarantined=lambda kind: 0, close=lambda: None),
        raising=False,
    )
    monkeypatch.setattr(worker, "_rank", 0, raising=False)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._maybe_log_store_stats()
    assert (
        "state_images_removed=2 state_image_removes_refused=4 "
        "state_image_removes_dropped=0 state_image_removes_leased=3" in caplog.text
    )


def test_a_refused_remove_thread_is_logged_once_and_never_leaves_the_step(
    k3_worker, monkeypatch, caplog
):
    import logging

    def refuse(name, limit=None):
        raise RuntimeError("can't start new thread")

    worker, _backend, _store = k3_worker()
    monkeypatch.setattr(store_k3, "DaemonExecutor", refuse)
    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(2):
            worker._touch_states(
                SimpleNamespace(
                    state_touches=[], state_removes=[1], state_stores=[], state_loads=[]
                )
            )
    assert caplog.text.count("no thread for state-image removals") == 1
    assert worker._remover.closed and worker._remover.executor is None


def _stats_ready_worker(k3_worker, monkeypatch):
    worker, _backend, _store = k3_worker()
    # The fixture builds no KV pool or rank; the line needs both.
    monkeypatch.setattr(
        worker,
        "_pool",
        SimpleNamespace(quarantined=lambda kind: 0, close=lambda: None),
        raising=False,
    )
    monkeypatch.setattr(worker, "_rank", 0, raising=False)
    worker._next_stats_log_at = 0.0
    return worker


def test_no_removal_stats_line_while_the_counters_are_zero(
    k3_worker, caplog, monkeypatch
):
    import logging

    worker = _stats_ready_worker(k3_worker, monkeypatch)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._maybe_log_store_stats()
    assert "[OFFLOAD-STORE-STATS] rank=0 puts=" in caplog.text  # the base line
    assert "state_images_removed=" not in caplog.text


def test_the_removal_stats_line_keeps_the_base_cadence(k3_worker, caplog, monkeypatch):
    import logging

    worker = _stats_ready_worker(k3_worker, monkeypatch)
    worker._remover.removed = 1
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._maybe_log_store_stats()
        worker._maybe_log_store_stats()  # within the interval
    assert caplog.text.count("state_images_removed=1") == 1


def test_a_step_whose_only_work_is_a_retired_image_reaches_the_worker(
    cluster, monkeypatch, remove_clock
):
    from atom.kv_transfer.disaggregation.types import connector_metadata_has_work

    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler)
        index.note_stored(4)
        index.on_release("r1", 4, (9,), lambda h: False, lambda: (9,))
        index.note_stored(9)  # 4 retired: the only pending work
        remove_clock.now += superseded_images._REMOVE_DELAY_S
        meta = scheduler.build_connector_meta()
        assert meta.state_removes == [4]
        assert connector_metadata_has_work(meta)
    finally:
        scheduler.close()


@pytest.mark.parametrize(
    "protocol,pin_failure", [("tcp", False), ("tcp", True), ("rdma", False)]
)
def test_state_lanes_match_transport(monkeypatch, protocol, pin_failure):
    allocations = []
    calls = []
    empty = torch.empty

    def allocate(shape, *, dtype, device, pin_memory=False):
        allocations.append((torch.device(device).type, pin_memory))
        if pin_memory and pin_failure:
            raise RuntimeError("no pinned memory")
        return empty(shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch, "empty", allocate)
    worker = object.__new__(store_k3.MooncakeStoreStateConnector)
    worker._codec = SimpleNamespace(device=torch.device("cuda:0"))
    worker._namespace = "test-state"
    worker._store_cfg = SimpleNamespace(protocol=protocol)
    worker._client = SimpleNamespace(
        register=lambda ptr, size: calls.append(("register", ptr, size)),
        unregister=lambda ptr: calls.append(("unregister", ptr)),
    )
    codec = worker._make_state_codec(None, None, 1024, LAYOUT_ID, 0, 1)
    assert codec._staged.device == torch.device("cuda:0")
    expected = [("cpu", True)] if protocol == "tcp" else [("cuda", False)]
    if pin_failure:
        expected.append(("cpu", False))
    assert allocations == expected
    ptr = codec._lanes.data_ptr()
    codec.close()
    assert calls == [
        ("register", ptr, 1024 * store_k3.STATE_LANES),
        ("unregister", ptr),
    ]


class _FakeTensor:
    """A fake uint8 memory view for exercising `StagedTransfer` on CPU."""

    def __init__(self, *, is_cuda=False, pinned=False, device="cpu"):
        self.is_cuda = is_cuda
        self._pinned = pinned
        self.device = torch.device(device)
        self.copy_calls: list[tuple[object, bool]] = []

    def is_pinned(self) -> bool:
        return self._pinned

    def copy_(self, src, non_blocking=False):
        self.copy_calls.append((src, non_blocking))
        return self


def _cpu_transfer(monkeypatch) -> StagedTransfer:
    transfer = StagedTransfer(torch.device("cpu"), staging_buffer_bytes=64)
    monkeypatch.setattr(staging_mod, "memory_object_as_uint8", lambda obj, nbytes: obj)
    return transfer


@pytest.mark.parametrize("pinned,expected", [(True, True), (False, False)])
def test_staged_transfer_pack_sets_non_blocking_for_pinned_host(
    monkeypatch, pinned, expected
):
    transfer = _cpu_transfer(monkeypatch)
    transfer.ensure_buffer = lambda _buf, nbytes: torch.zeros(nbytes, dtype=torch.uint8)
    dst = _FakeTensor(is_cuda=False, pinned=pinned)
    transfer._gather(4, dst, lambda _buf: None)
    assert len(dst.copy_calls) == 1
    assert dst.copy_calls[0][1] is expected


@pytest.mark.parametrize("pinned,expected", [(True, True), (False, False)])
def test_staged_transfer_unpack_sets_non_blocking_for_pinned_host(
    monkeypatch, pinned, expected
):
    transfer = _cpu_transfer(monkeypatch)
    src = _FakeTensor(is_cuda=False, pinned=pinned)
    device_buf = _FakeTensor(is_cuda=False, pinned=False)
    transfer.ensure_buffer = lambda _buf, _nbytes: device_buf
    monkeypatch.setitem(
        sys.modules,
        "atom.kv_transfer.offload.dense.triton_kv_staging",
        SimpleNamespace(fused_unpack_chunk_major=lambda *_a, **_k: None),
    )
    transfer.unpack(src, [torch.zeros(4, dtype=torch.uint8)])
    assert device_buf.copy_calls == [(src, expected)]


def _raising_launch(*_a, **_k):
    raise KeyboardInterrupt


@pytest.mark.parametrize("direct", [True, False])
def test_staged_transfer_pack_drains_on_base_exception(monkeypatch, direct):
    transfer = _cpu_transfer(monkeypatch)
    transfer.ensure_buffer = lambda _buf, nbytes: torch.zeros(nbytes, dtype=torch.uint8)
    drains = []
    monkeypatch.setattr(transfer, "_drain_device", lambda: drains.append(True))
    dst = _FakeTensor(is_cuda=direct, pinned=False, device="cpu")
    with pytest.raises(KeyboardInterrupt):
        transfer._gather(4, dst, _raising_launch)
    assert drains == [True]


@pytest.mark.parametrize("direct", [True, False])
def test_staged_transfer_unpack_drains_on_base_exception(monkeypatch, direct):
    transfer = _cpu_transfer(monkeypatch)
    src = _FakeTensor(is_cuda=direct, pinned=False, device="cpu")
    device_buf = _FakeTensor(is_cuda=False, pinned=False)
    transfer.ensure_buffer = lambda _buf, _nbytes: device_buf
    monkeypatch.setitem(
        sys.modules,
        "atom.kv_transfer.offload.dense.triton_kv_staging",
        SimpleNamespace(fused_unpack_chunk_major=_raising_launch),
    )
    drains = []
    monkeypatch.setattr(transfer, "_drain_device", lambda: drains.append(True))
    with pytest.raises(KeyboardInterrupt):
        transfer.unpack(src, [torch.zeros(4, dtype=torch.uint8)])
    assert drains == [True]


# --- the state-image half of the 360 s grace reclaim -------------------------


def test_state_tier_grace_360s_defers_retire_and_drains_in_meta(
    cluster, monkeypatch, remove_clock
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    scheduler._superseded_grace_s = mswa.SUPERSEDED_GRACE_S
    try:
        index = _bind_state(scheduler, verified_for_s=5.0)
        policy = index.retention
        assert policy._grace_seconds == 360.0
        index.note_stored(4)
        index.on_release("r1", 4, (9,), lambda h: False, lambda: (9,))
        index.note_stored(9)
        assert index.could_serve(4) and 4 in policy._grace and not policy.retired
        remove_clock.now += 359.0
        meta = scheduler.build_connector_meta()
        assert meta.state_removes == [] and not scheduler.has_pending_work()
        remove_clock.now += 1.0
        # The due grace is drained by `build_connector_meta`, and the grace
        # already outlasted the read lease: the removal rides this step.
        meta = scheduler.build_connector_meta()
        assert meta.state_removes == [4]
        assert not scheduler.has_pending_work()
    finally:
        scheduler.close()


def test_enqueue_state_loads_cancels_the_state_image_grace(
    cluster, monkeypatch, remove_clock
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    scheduler._superseded_grace_s = mswa.SUPERSEDED_GRACE_S
    try:
        index = _bind_state(scheduler, verified_for_s=5.0)
        policy = index.retention
        index.note_stored(4)
        index.on_release("r1", 4, (9,), lambda h: False, lambda: (9,))
        index.note_stored(9)
        assert 4 in policy._grace
        assert scheduler.enqueue_state_loads([("r2", 4, 0)])
        assert policy.images_grace_cancelled == 1
        assert 4 not in policy._grace and policy._uses[4] >= 2
        remove_clock.now += 10 * mswa.SUPERSEDED_GRACE_S
        assert scheduler.build_connector_meta().state_removes == []
    finally:
        scheduler.close()


@pytest.mark.parametrize(
    "ranks, affinity, on", [(1, None, True), (8, None, False), (8, "1", True)]
)
def test_state_grace_follows_the_dp_rule(cluster, monkeypatch, ranks, affinity, on):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    if affinity is None:
        monkeypatch.delenv("ATOM_DP_SESSION_AFFINITY", raising=False)
    else:
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", affinity)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    scheduler._config.parallel_config = SimpleNamespace(data_parallel_size=ranks)
    scheduler._superseded_grace_s = mswa.SUPERSEDED_GRACE_S
    try:
        index = _bind_state(scheduler)
        assert (index.retention is not None) is on
        if on:
            assert index.retention._grace_seconds == 360.0
    finally:
        scheduler.close()


def _blocked_worker_removal(worker):
    from concurrent.futures import Future

    blocked = Future()
    worker._remover.inflight = blocked
    return blocked


def test_a_state_removal_is_cancelled_by_store_touch_and_load(k3_worker):
    worker, _backend, _store = k3_worker()
    blocked = _blocked_worker_removal(worker)
    worker._touch_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[7, 8, 9],
            state_stores=[],
            state_loads=[],
        )
    )
    assert list(worker._remover.queue) == [7, 8, 9]
    op = SimpleNamespace(prefix_hash=7)
    worker._remove_states(
        SimpleNamespace(
            state_touches=[StateTouchId(8, 0)],
            state_removes=[],
            state_stores=[(op, [0])],
            state_loads=[("r", 9, 0)],
        )
    )
    assert not worker._remover.queue
    blocked.set_result([])


def test_store_revive_cancels_key_in_an_in_flight_batch_when_queue_and_retry_are_empty(
    k3_worker,
):
    from concurrent.futures import Future

    worker, _backend, _store = k3_worker()
    removed = []
    worker._state_tier.codec.remove_many = lambda hashes: (
        removed.extend(hashes),
        [0] * len(hashes),
    )[1]
    gate = []

    class _DeferredExecutor:
        def submit(self, fn, *args):
            fut = Future()
            gate.append((fut, fn, args))
            return fut

        def shutdown(self, wait=True):
            pass

    worker._remover.executor = _DeferredExecutor()
    worker._remove_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[11, 12],
            state_stores=[],
            state_loads=[],
        )
    )
    # Queue and retry are now empty; only `batches` holds the in-flight batch.
    assert not worker._remover.queue and not worker._remover.retry
    assert worker._remover.has_pending()
    # A store of hash 11 arrives on the next step with no new `state_removes`.
    worker._remove_states(
        SimpleNamespace(
            state_touches=[],
            state_removes=[],
            state_stores=[(SimpleNamespace(prefix_hash=11), [0])],
            state_loads=[],
        )
    )
    fut, fn, args = gate.pop()
    fut.set_result(fn(*args))
    # Hash 11 was revived before `remove_many` ran, so only hash 12 is removed.
    assert len(removed) == 1
    assert worker._remover.removed == 1
