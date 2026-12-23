# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3 on the Mooncake Store (`mooncake_store.state_tier`), on CPU: the fakes
of `test_mooncake_store_offload`, and the state gather as a CPU copy."""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

import logging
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
    PAGE_CHUNK_BYTES,
    SLOT,
    FakeGPUConnector,
    FakeInPlaceCodec,
    FakeStream,
    _completed_match,
    _config,
    _extra,
    _key,
    _load_req,
    _page_pattern,
    _save_req,
    _seq,
    aiter_arch,
    cluster,
)

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    SaveOperationId,
    SaveSourceGroupId,
    StateStoreOperationId,
    StateTouchId,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import StateOffloadFace
from atom.kv_transfer.offload.chunked_scheduler import DENSE_PAGE_SOURCE_SAFE_CHANNEL
from atom.kv_transfer.offload.hybrid.kimi_k3 import connector as k3_connector
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import STATE_TOUCH_CHANNEL
from atom.kv_transfer.offload.hybrid.kimi_k3.staging import StagedTransfer
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import TouchResult
from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import StateOffloadTier
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import keys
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
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.scheduler import Scheduler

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

    def scatter_on(self, src, segments, stream):
        """The queued scatter, run at once; records the stream it was given."""
        self.scattered = getattr(self, "scattered", []) + [stream]
        self.unpack(SimpleNamespace(tensor=src), segments)
        return ("owner",)


class QueuedDone:
    """The event behind a scatter queued on the forward's stream: `ran` says
    whether the device got to it; every look is counted."""

    def __init__(self, ran: bool) -> None:
        self.ran, self.queries, self.waited = ran, 0, 0

    def query(self):
        self.queries += 1
        return self.ran

    def synchronize(self):
        self.waited += 1
        self.ran = True


def _queue_on_forward_stream(worker, monkeypatch, *, ran=True):
    """Give `worker` a forward stream for its state loads' scatters, and fake
    events behind them (`worker.dones`, each made `ran`)."""
    worker._forward_stream = FakeStream()
    worker.dones = []

    def record_done(_stream):
        worker.dones.append(QueuedDone(ran))
        return worker.dones[-1]

    monkeypatch.setattr(
        store_k3.StoreStateCodec, "_record_done", staticmethod(record_done)
    )
    return worker._forward_stream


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


@pytest.mark.parametrize("uncapped", [False, True])
@pytest.mark.parametrize("cap", [None, 2])
def test_the_k3_scheduler_hosts_the_state_face_and_both_save_gates(
    cluster, monkeypatch, cap, uncapped
):
    """Early loads (`test_mooncake_store_coherent_state`), no early release:
    KV saves take the state stores' bound (2 here), lifted only under
    ATOM_STORE_UNCAPPED_SAVES with no cap set; stall and pause hold."""
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    monkeypatch.setenv("ATOM_STORE_UNCAPPED_SAVES", "1" if uncapped else "0")
    extra = _extra() if cap is None else {**_extra(), "max_pending_saves": cap}
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(extra=extra))
    try:
        assert isinstance(scheduler, StateOffloadFace)
        assert scheduler.has_state_tier
        assert scheduler.supports_early_load
        assert not scheduler._supports_early_block_release
        assert not scheduler._early_release
        assert scheduler._overlapping_saves is uncapped
        want = None if uncapped and cap is None else (cap or 2)
        assert scheduler._max_pending_saves == want
        assert scheduler.max_pending_saves == (cap or 2)
        scheduler._save_inflight = dict.fromkeys(map(str, range(want or 64)))
        assert scheduler._may_emit_save() is (want is None)
        scheduler._save_inflight = {}
        assert scheduler._may_emit_save()
        # The Store's back-off after a failed save still holds saves.
        scheduler._saves_paused_until = float("inf")
        assert not scheduler._may_emit_save()
        scheduler._saves_paused_until = 0.0
        scheduler._save_stalled = True
        assert not scheduler._may_emit_save()
    finally:
        scheduler.close()


@pytest.mark.parametrize("uncapped", [False, True])
@pytest.mark.parametrize("cap", [None, 4])
def test_every_finished_request_sends_its_save_unless_capped(
    cluster, monkeypatch, cap, uncapped
):
    """At PP8 20 finished requests are held whether or not their save went out.
    Under ATOM_STORE_UNCAPPED_SAVES all 20 go out at once unless an operator
    caps them; off, the state stores' bound of 16 caps them."""
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "1")
    monkeypatch.setenv("ATOM_STORE_UNCAPPED_SAVES", "1" if uncapped else "0")
    extra = _extra() if cap is None else {**_extra(), "max_pending_saves": cap}
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config("kv_producer", pp=8, extra=extra)
    )
    try:
        seqs = [_seq(100 + i, 16) for i in range(20)]
        for seq in seqs:
            scheduler.update_state_after_alloc(seq)
            seq.num_cached_tokens = 16
            scheduler.request_finished(seq)
        sent = cap or (20 if uncapped else 16)
        saves = [r for r in scheduler.build_connector_meta().requests if r.save_spec]
        assert sorted(r.req_id for r in saves) == [s.id for s in seqs[:sent]]
        counters = scheduler.__dict__.get("_perf_counters", {})
        assert counters.get("save_cap_block_steps", 0) == (0 if sent == 20 else 1)
        # One save per request in flight; sent or not, each request holds its blocks.
        assert not scheduler.build_connector_meta().requests
        assert all(scheduler.should_defer_free(seq) for seq in seqs)
        # The state leg keeps its bound.
        engine = object.__new__(Scheduler)
        engine.kv_connector = scheduler
        assert engine._state_store_pending_cap() == (cap or 16)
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


def _bind_state(scheduler, *, can_load=True, holders=()):
    """Bind `scheduler` to an engine with copy checkpoints and a state index.

    K3's: no draft window (`state_rebuild`, which a real `BlockManager` always
    sets, None here), so the state stores keep the save bound."""
    index = state_offload.StateOffloadIndex(can_load=can_load)
    spec = SimpleNamespace(layout_id=LAYOUT_ID, pipeline_holders=holders)
    coordinator = SimpleNamespace(store=SimpleNamespace(spec=spec))
    scheduler.bind_block_manager(
        SimpleNamespace(
            paged_state_checkpoints=coordinator,
            state_offload=index,
            hash_block_size=BLOCK,
            state_rebuild=None,
            num_state_slots=0,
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


def test_a_joint_loads_renewal_asks_for_its_state_image(cluster):
    """In the RPC that renews its KV chunks: the image's lease runs from right
    before the load too, not from its lookup's."""
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config(offload_min_load_tokens=0)
    )
    try:
        _bind_state(scheduler)
        backend = scheduler._lookup_client.backend
        probe = backend.image_probe
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        seq.offload_joint = SimpleNamespace(load_hash=123)
        kv = keys.chunk_keys(
            scheduler._namespace, 0, 1, prompt_chunk_hashes(seq, CHUNK), 0, 5
        )
        image = probe.image_keys(123)
        assert image == [
            store_k3.state_key_prefixes(scheduler._namespace, 0, 1, LAYOUT_ID)[0]
            + f"/{123:016x}"
        ]
        objects = cluster.objects.setdefault(MASTER, {})
        objects.update(dict.fromkeys(kv + image, b"x"))
        assert scheduler._renew_before_load(seq, "1", 0, 40)
        assert _exists_calls(cluster) == [[keys.STORE_TAINT_KEY, *kv, *image]]
        assert backend.renewed_images == 1 and backend.renew_images_lost == 0
        assert scheduler._perf_counters["renew_joint"] == 1
        # The image evicted since its lookup: counted, and the load still goes
        # out (the engine parked the request; only a report wakes it). Its
        # state get fails and the joint park fails the pair.
        for key in image:
            del objects[key]
        assert scheduler._renew_before_load(seq, "1", 0, 40)
        assert backend.renewed_images == 2 and backend.renew_images_lost == 1
    finally:
        scheduler.close()


def test_a_kv_only_loads_renewal_asks_for_no_image(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config(offload_min_load_tokens=0)
    )
    try:
        _bind_state(scheduler)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        seq.offload_joint = SimpleNamespace(load_hash=-1)
        kv = keys.chunk_keys(
            scheduler._namespace, 0, 1, prompt_chunk_hashes(seq, CHUNK), 0, 5
        )
        assert scheduler._renew_before_load(seq, "1", 0, 40)
        assert _exists_calls(cluster) == [[keys.STORE_TAINT_KEY, *kv]]
        assert scheduler._lookup_client.backend.renewed_images == 0
        assert "renew_joint" not in vars(scheduler).get("_perf_counters", {})
    finally:
        scheduler.close()


def test_an_unanswered_image_is_not_counted_lost(cluster):
    """A pool that fails the renewal says nothing about the image."""
    scheduler = store_k3.MooncakeStoreStateScheduler(
        _k3_config(offload_min_load_tokens=0)
    )
    try:
        _bind_state(scheduler)
        backend = scheduler._lookup_client.backend
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        seq.offload_joint = SimpleNamespace(load_hash=123)
        assert scheduler._renew_before_load(seq, "1", 0, 40)  # opens the pool
        store = cluster.stores[-1]
        store.raise_on = "exists"
        for pool in backend._pools:
            pool.paused_until = 0.0
        assert scheduler._renew_before_load(seq, "1", 0, 40)
        assert backend.renew_images_lost == 1  # the first: nothing was stored
        assert backend.renewed_images == 1
    finally:
        scheduler.close()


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


# --- the window's stores -------------------------------------------------------

WINDOW = StateRebuild(tokens=48, resume_read_tokens=40)


@pytest.mark.parametrize(
    "rebuild, can_store, can_load, set_cap, env_cap, slots, per_slot, want",
    [
        (WINDOW, True, True, None, None, 160, "1", 160),  # one per state slot
        (WINDOW, True, True, None, None, 160, None, 160),  # on by default
        (WINDOW, True, False, None, None, 160, "1", 160),  # a store-only producer
        (WINDOW, True, True, None, None, 4, "1", 16),  # never below the PP bound
        (None, True, True, None, None, 160, "1", 16),  # K3 keeps the save bound
        (WINDOW, False, True, None, None, 160, "1", 16),  # a load-only engine
        (WINDOW, True, True, 4, None, 160, "1", 4),  # a set bound taken as given
        (WINDOW, True, True, None, 8, 160, "1", 8),
        (WINDOW, True, True, None, None, 160, "0", 16),  # switched off
    ],
)
def test_a_window_state_stores_at_least_one_image_in_flight_per_state_slot(
    cluster,
    monkeypatch,
    rebuild,
    can_store,
    can_load,
    set_cap,
    env_cap,
    slots,
    per_slot,
    want,
):
    """A window image stays pinned from its hand-out until the last stage
    gathered it, a pipeline round trip later (ATOM_STORE_WINDOW_STORES_PER_SLOT)."""
    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "1")
    if per_slot is None:
        monkeypatch.delenv("ATOM_STORE_WINDOW_STORES_PER_SLOT", raising=False)
    else:
        monkeypatch.setenv("ATOM_STORE_WINDOW_STORES_PER_SLOT", per_slot)
    if env_cap is None:
        monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    else:
        monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", str(env_cap))
    extra = _extra() if set_cap is None else {**_extra(), "max_pending_saves": set_cap}
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(pp=8, extra=extra))
    try:
        kv_cap = scheduler._max_pending_saves
        spec = SimpleNamespace(layout_id=LAYOUT_ID, pipeline_holders=())
        scheduler.bind_block_manager(
            SimpleNamespace(
                paged_state_checkpoints=SimpleNamespace(
                    store=SimpleNamespace(spec=spec)
                ),
                state_offload=state_offload.StateOffloadIndex(
                    can_store=can_store, can_load=can_load
                ),
                hash_block_size=BLOCK,
                state_rebuild=rebuild,
                num_state_slots=slots,
            )
        )
        assert scheduler.max_pending_saves == want
        assert scheduler._max_pending_saves == kv_cap, "KV saves keep their bound"
        engine = object.__new__(Scheduler)
        engine.kv_connector = scheduler
        assert engine._state_store_pending_cap() == want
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
    assert codec.touch(0xABC) is TouchResult.PRESENT
    assert codec.touch(0xABD) is TouchResult.GONE

    assert codec.get(0xABC, 3)
    assert torch.equal(backend.slots[3, 0], backend.units[5])
    assert torch.equal(backend.slots[3, 1], backend.units[2])
    assert not codec.get(0xABD, 2)  # a miss
    assert codec._free.qsize() == store_k3.STATE_LANES
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES

    # Stored once: a second store finds it and only releases its source.
    puts = sum(1 for call in store.calls if call[0] == "put")
    assert codec.put(0xABC, [5, 2], on_source_released=lambda: released.append(2))
    assert released == [1, 2]
    assert sum(1 for call in store.calls if call[0] == "put") == puts


def test_the_tier_unregisters_its_lanes_at_close(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    lanes = codec._lanes.data_ptr()
    # A store lane and the load lanes, each on an aligned stride.
    n = store_k3.STATE_LANES + store_k3.STATE_LOAD_LANES
    assert store.registered.get(lanes) == n * store_k3._LANE_ALIGN
    # Every lane as aligned as the allocation's base (512 B from the device's
    # caching allocator): one build of each kernel serves them all.
    assert (codec._lane(n - 1).data_ptr() - lanes) % store_k3._LANE_ALIGN == 0
    worker.close()
    assert ("unregister", lanes) in store.calls


def test_a_failed_store_returns_its_lane(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    store.put_codes[codec.key(1)] = store_client.NO_AVAILABLE_HANDLE
    assert not codec.put(1, [0, 1])
    assert codec._free.qsize() == store_k3.STATE_LANES
    assert worker._store_distrusted is None


@pytest.mark.parametrize("seconds", [0.01, store_client.BATCH_WAIT_S])
def test_a_given_up_store_retires_its_lane_and_taints_the_store(
    k3_worker, monkeypatch, seconds
):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    store.put_codes[codec.key(1)] = store_client.TRANSFER_FAIL
    monkeypatch.setattr(store_client.CallClock, "seconds", lambda _self: seconds)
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
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES - 1
    assert codec._free.qsize() == store_k3.STATE_LANES  # stores keep theirs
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
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES
    assert not _backend.slots[0].any()  # nothing it read reached the slot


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
    worker._touch_states(SimpleNamespace(state_touches=touches))
    worker._touch_inflight[1].result(timeout=5)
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
        master.wait(timeout=10)
        return [TouchResult.PRESENT] * len(hashes)

    monkeypatch.setattr(codec, "touch_many", touch_many)
    first, second, third = (StateTouchId(h, h) for h in (1, 2, 3))
    worker._touch_states(SimpleNamespace(state_touches=[first]))
    worker._touch_states(SimpleNamespace(state_touches=[second, third]))
    assert _touch_verdicts(worker) == {}  # the step went on without a verdict
    master.set()
    worker._touch_inflight[1].result(timeout=5)
    assert _touch_verdicts(worker) == {first: True}
    worker._touch_inflight[1].result(timeout=5)
    assert _touch_verdicts(worker) == {second: True, third: True}
    assert asked == [[1], [2, 3]]


def test_a_hung_master_holds_one_queued_touch_per_hash(k3_worker, monkeypatch):
    """Touches keep coming while `exists` hangs: each hash waits once, and a
    repeat is answered at once as present, unrefreshed."""
    worker, _backend, _store = k3_worker()
    master = threading.Event()

    def touch_many(hashes):
        master.wait(timeout=10)
        return [TouchResult.PRESENT] * len(hashes)

    monkeypatch.setattr(worker._state_tier.codec, "touch_many", touch_many)
    worker._touch_states(SimpleNamespace(state_touches=[StateTouchId(9, 0)]))
    repeats = [StateTouchId(h, g) for g in range(1, 50) for h in (1, 2)]
    for touch in repeats:
        worker._touch_states(SimpleNamespace(state_touches=[touch]))
    assert sorted(t.prefix_hash for t in worker._touch_queue) == [1, 2]
    assert _touch_verdicts(worker) == dict.fromkeys(repeats[2:], True)
    master.set()


def test_closing_under_a_hung_touch_returns_and_keeps_the_client_open(
    k3_worker, monkeypatch
):
    worker, _backend, store = k3_worker()
    inside, master = threading.Event(), threading.Event()

    def touch_many(hashes):
        inside.set()
        master.wait(timeout=10)
        return [TouchResult.PRESENT] * len(hashes)

    monkeypatch.setattr(worker._state_tier.codec, "touch_many", touch_many)
    worker._touch_states(SimpleNamespace(state_touches=[StateTouchId(1, 1)]))
    assert inside.wait(timeout=5)
    started = time.monotonic()
    worker.close()
    assert time.monotonic() - started < 2 and not store.closed
    assert worker._taint_marker is None  # the worker's own users stopped first
    master.set()


def test_closing_after_a_finished_touch_closes_the_client(k3_worker):
    worker, _backend, store = k3_worker()
    worker._touch_states(SimpleNamespace(state_touches=[StateTouchId(1, 1)]))
    worker._touch_inflight[1].result(timeout=5)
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
        TouchResult.PRESENT,
    ]

    def unreachable(hashes):
        raise RuntimeError("master unreachable")

    monkeypatch.setattr(codec, "touch_many", unreachable)
    touch = StateTouchId(1, 1)
    worker._touch_states(SimpleNamespace(state_touches=[touch]))
    with pytest.raises(RuntimeError):
        worker._touch_inflight[1].result(timeout=5)
    assert _touch_verdicts(worker) == {touch: True}


def test_with_every_lane_retired_nothing_waits_for_one(k3_worker, monkeypatch):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    monkeypatch.setattr(store_k3, "LANE_WAIT_S", 3600.0)
    for _ in range(store_k3.STATE_LANES):
        codec._retire(codec._take_lane(), "test")
    for _ in range(store_k3.STATE_LOAD_LANES):
        codec._retire(codec._load_free.get_nowait(), "test")
    released = []
    calls = len(store.calls)
    assert not codec.put(1, [0, 1], on_source_released=lambda: released.append(1))
    assert not codec.get(1, 0)
    assert released == [1] and len(store.calls) == calls


# --- a load's scatter, queued on the forward's stream --------------------------


def test_a_load_queues_its_scatter_and_waits_on_no_device_work(k3_worker, monkeypatch):
    """On the forward's stream behind the forwards queued there, reported at
    once: on a production PP producer each load waited seconds on a side stream."""
    worker, backend, _store = k3_worker()
    stream = _queue_on_forward_stream(worker, monkeypatch, ran=False)
    tier = worker._state_tier
    codec = tier.codec
    assert codec.put(0xABC, [5, 2])
    tier.submit_load("r1", 0xABC, 3)
    tier.drain()
    assert tier.get_finished() == ({"r1"}, set())
    assert codec._staged.scattered == [stream]
    assert torch.equal(backend.slots[3, 0], backend.units[5])
    assert torch.equal(backend.slots[3, 1], backend.units[2])
    [done] = worker.dones
    assert stream.synchronized == 0 and done.waited == 0
    assert codec.queued_scatters() == 1
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES - 1
    # Its lane comes back once the scatter is seen to have run.
    codec._release_ran_scatters()
    assert codec.queued_scatters() == 1
    done.ran = True
    codec._release_ran_scatters()
    assert codec.queued_scatters() == 0
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES


def test_loads_fill_the_lanes_then_wait_for_the_oldest_scatter(k3_worker, monkeypatch):
    """A load with no lane free polls the oldest queued scatter's event: no
    device wait, and it goes on as soon as that one ran."""
    worker, backend, _store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch, ran=False)
    codec = worker._state_tier.codec
    assert codec.put(1, [5, 2]) and codec.put(2, [3, 4])
    for slot in range(store_k3.STATE_LOAD_LANES):
        assert codec.get(1, slot)
    assert codec.queued_scatters() == store_k3.STATE_LOAD_LANES
    oldest = worker.dones[0]
    threading.Timer(0.05, setattr, (oldest, "ran", True)).start()
    started = time.monotonic()
    assert codec.get(2, 1)
    assert time.monotonic() - started >= 0.04
    assert oldest.queries > 1 and oldest.waited == 0
    assert torch.equal(backend.slots[1, 0], backend.units[3])
    assert codec.queued_scatters() == store_k3.STATE_LOAD_LANES


def test_a_load_with_no_lane_in_time_fails_and_says_so(k3_worker, monkeypatch, caplog):
    worker, _backend, store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch, ran=False)
    codec = worker._state_tier.codec
    assert codec.put(1, [5, 2])
    for slot in range(store_k3.STATE_LOAD_LANES):
        assert codec.get(1, slot)
    monkeypatch.setattr(store_k3, "LANE_WAIT_S", 0.0)
    gets = sum(1 for call in store.calls if call[0] == "get")
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert not codec.get(1, 0)
    assert "a state image load failed (lane_timeout" in caplog.text
    assert sum(1 for call in store.calls if call[0] == "get") == gets
    assert codec.queued_scatters() == store_k3.STATE_LOAD_LANES


def test_a_raising_scatter_fails_the_load_and_frees_its_lane(
    k3_worker, monkeypatch, caplog
):
    worker, _backend, _store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch)
    tier = worker._state_tier
    codec = tier.codec
    assert codec.put(1, [5, 2])

    def raising(*_args):
        raise RuntimeError("scatter blew up")

    codec._staged.scatter_on = raising
    with caplog.at_level(logging.WARNING, logger="atom"):
        tier.submit_load("r1", 1, 0)
        tier.drain()
    assert tier.get_finished() == (set(), {"r1"})
    assert "load of hash 1 failed" in caplog.text
    assert codec.queued_scatters() == 0
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES


def test_a_mark_placed_during_the_get_scatters_nothing(
    k3_worker, cluster, monkeypatch, caplog
):
    worker, backend, store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch)
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1])
    real_get = store.batch_get_into

    def get_then_mark(*args):
        codes = real_get(*args)
        cluster.objects[MASTER][keys.STORE_TAINT_KEY] = b""
        return codes

    store.batch_get_into = get_then_mark
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert not codec.get(1, 2)
    # Said, with the worker's own reason.
    assert "a state image load failed (store_distrusted" in caplog.text
    assert worker._store_distrusted in caplog.text
    assert not getattr(codec._staged, "scattered", [])
    assert not backend.slots[2].any()
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES


def test_a_load_past_its_deadline_after_the_get_scatters_nothing(
    k3_worker, monkeypatch
):
    worker, backend, _store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch)
    codec = worker._state_tier.codec
    assert codec.put(77, [3, 4])
    get = codec._client.get

    def slow_get(*args, **kwargs):
        time.sleep(0.2)
        return get(*args, **kwargs)

    monkeypatch.setattr(codec._client, "get", slow_get)
    assert not codec.get(77, 1, deadline=time.monotonic() + 0.05)
    assert not getattr(codec._staged, "scattered", [])
    assert not backend.slots[1].any()
    assert codec.queued_scatters() == 0
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES


def test_a_retired_store_lane_leaves_another_for_the_images(k3_worker):
    """A put that gave up with RDMA possibly posted retires its lane for good:
    with a spare, stores go on (with one lane, none would be stored again)."""
    worker, _backend, _store = k3_worker()
    codec = worker._state_tier.codec
    assert store_k3.STATE_LANES >= 2
    codec._retire(codec._take_lane(), "a put gave up")
    assert not codec._exhausted()
    assert codec.put(0xA1, [3, 4])
    assert codec.get(0xA1, 1)


def test_a_load_past_its_deadline_after_the_taint_look_scatters_nothing(
    k3_worker, monkeypatch
):
    """The look at the taint mark is a call to the Store's master, after the
    deadline check that follows the get: a deadline passed during that call
    still writes nothing into the slot."""
    worker, backend, _store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch)
    codec = worker._state_tier.codec
    assert codec.put(78, [3, 4])
    refusal = codec._refusal
    looks = []

    def slow_refusal():
        looks.append(1)
        if len(looks) == 2:  # the look after the get
            time.sleep(0.2)
        return refusal()

    monkeypatch.setattr(codec, "_refusal", slow_refusal)
    assert not codec.get(78, 1, deadline=time.monotonic() + 0.1)
    assert len(looks) == 2
    assert not getattr(codec._staged, "scattered", [])
    assert not backend.slots[1].any()
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES


def test_a_load_times_its_lane_wait_apart_from_its_get(k3_worker, monkeypatch):
    """`last_load_ms`: on the hip Store a get of the worker's own segment waits
    for the forwards queued on the device, which a lane wait does not explain."""
    worker, _backend, _store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch)
    codec = worker._state_tier.codec
    assert codec.last_load_ms() is None
    assert codec.put(79, [3, 4])
    get = codec._client.get

    def slow_get(*args, **kwargs):
        time.sleep(0.05)
        return get(*args, **kwargs)

    monkeypatch.setattr(codec._client, "get", slow_get)
    assert codec.get(79, 1)
    lane_ms, get_ms = codec.last_load_ms()
    assert get_ms >= 45 and lane_ms < get_ms
    # Per load thread.
    other = []
    thread = threading.Thread(target=lambda: other.append(codec.last_load_ms()))
    thread.start()
    thread.join()
    assert other == [None]


def test_a_get_that_finds_no_image_fails_and_says_so(k3_worker, monkeypatch, caplog):
    worker, backend, _store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch)
    codec = worker._state_tier.codec
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert not codec.get(0xDEAD, 1)  # never stored
    assert "a state image load failed (get_failed" in caplog.text
    assert not backend.slots[1].any()
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES


def test_slow_state_loads_are_one_line_an_interval_with_their_count(
    monkeypatch, caplog
):
    """Most loads of a busy producer pass the threshold: a line per load would
    flood the log. One line an interval, with how many and the longest, and
    the last load's own waits where its codec times them."""
    from atom.kv_transfer.offload.hybrid.kimi_k3 import state_tier as k3_tier

    clock = [100.0]
    monkeypatch.setattr(k3_tier, "monotonic", lambda: clock[0])
    tier = object.__new__(StateOffloadTier)
    tier._lock = threading.Lock()
    tier._slow_loads, tier._slowest_load_ms = 0, 0.0
    tier._next_slow_load_line_at = 0.0
    tier._store_submitted_at = {}
    tier.codec = SimpleNamespace(last_load_ms=lambda: (3.0, 250.0))
    with caplog.at_level(logging.WARNING):
        for took in (60.0, 400.0, 70.0):
            tier._note_slow_load(took)
        lines = [r.getMessage() for r in caplog.records]
        assert len(lines) == 1
        assert "took 60ms" in lines[0] and "the get 250ms" in lines[0]
        clock[0] += k3_tier._LOAD_WAIT_WARN_INTERVAL_S
        tier._note_slow_load(80.0)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 2
    assert "3 took 50ms or more" in lines[1] and "the longest 400ms" in lines[1]


def test_the_stream_the_forwards_move_to_waits_for_queued_scatters(
    k3_worker, monkeypatch
):
    """Their loads may have reported: the requests' next forwards run on the
    new stream, so it waits for every scatter still queued on the old one."""
    worker, _backend, _store = k3_worker()
    first = _queue_on_forward_stream(worker, monkeypatch, ran=False)
    codec = worker._state_tier.codec
    assert codec.put(1, [5, 2]) and codec.get(1, 0)
    [done] = worker.dones
    second = FakeStream()
    worker.set_forward_stream(second)
    assert worker._forward_stream is second and second.waited == [done]
    worker.set_forward_stream(second)  # the same stream: nothing more to wait
    assert second.waited == [done]
    # A scatter seen to have run is no longer waited for.
    done.ran = True
    codec._release_ran_scatters()
    worker.set_forward_stream(first)
    assert first.waited == []


def test_a_switch_while_a_load_scatters_has_the_new_stream_wait(k3_worker, monkeypatch):
    """The forwards move on after the load read the stream and before it
    queued: the queueing sees it under the switch's lock."""
    worker, _backend, _store = k3_worker()
    first = _queue_on_forward_stream(worker, monkeypatch, ran=False)
    codec = worker._state_tier.codec
    assert codec.put(1, [5, 2])
    second = FakeStream()
    scatter = codec._staged.scatter_on

    def scatter_then_switch(src, segments, stream):
        owner = scatter(src, segments, stream)
        worker._forward_stream = second
        return owner

    codec._staged.scatter_on = scatter_then_switch
    assert codec.get(1, 0)
    assert codec._staged.scattered == [first]
    assert second.waited == worker.dones and first.waited == []


def test_a_loads_report_leaves_after_its_thread_waits_for_the_scatter(
    k3_worker, monkeypatch
):
    """The thread `get_finished` reports from enqueues the forwards that read
    the slot: its stream waits for the queued scatters it is not running, so
    a runner that moved the forwards without saying so still runs them
    behind the scatter. Nothing to wait on the forward's own stream."""
    worker, _backend, _store = k3_worker()
    forward = _queue_on_forward_stream(worker, monkeypatch, ran=False)
    tier = worker._state_tier
    codec = tier.codec
    codec._on_device = True  # what a GPU codec is
    current = {"stream": forward}
    monkeypatch.setattr(codec, "_current_stream", lambda: current["stream"])
    assert codec.put(0xABC, [5, 2])
    tier.submit_load("r1", 0xABC, 3)
    tier.drain()
    worker.get_finished()
    assert forward.waited == []  # one stream: its order is enough
    other = FakeStream()
    current["stream"] = other
    worker.get_finished()
    assert other.waited == worker.dones
    # A scatter that ran is waited for by nobody.
    worker.dones[0].ran = True
    codec._release_ran_scatters()
    third = FakeStream()
    current["stream"] = third
    worker.get_finished()
    assert third.waited == []


def test_close_waits_for_queued_scatters_before_the_lanes_go(k3_worker, monkeypatch):
    worker, _backend, store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch, ran=False)
    codec = worker._state_tier.codec
    lanes = codec._lanes.data_ptr()
    assert codec.put(1, [5, 2]) and codec.get(1, 0)
    [done] = worker.dones
    worker.close()
    assert done.waited == 1 and ("unregister", lanes) in store.calls


def test_a_device_that_cannot_say_retires_the_queued_lanes(k3_worker, monkeypatch):
    worker, _backend, _store = k3_worker()
    _queue_on_forward_stream(worker, monkeypatch, ran=False)
    codec = worker._state_tier.codec
    assert codec.put(1, [5, 2]) and codec.get(1, 0)
    [done] = worker.dones

    def lost():
        raise RuntimeError("device lost")

    done.query = lost
    codec._release_ran_scatters()
    assert codec.queued_scatters() == 0 and codec._retired_loads == 1
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES - 1
    kept = list(pool_mod._UNSETTLED_ALLOCATIONS)
    worker.close()  # the retired lane outlives the tier
    assert len(pool_mod._UNSETTLED_ALLOCATIONS) == len(kept) + 1


def test_a_queued_loads_image_is_checked_behind_its_scatter(k3_worker, monkeypatch):
    """`ATOM_STATE_IMAGE_VERIFY`'s hook (`verify_loaded_image`): handed the
    stream the scatter is on, after it; a check that raises costs the check."""
    checked = []

    class Checked(Backend):
        def verify_loaded_image(self, h, slot, stream):
            checked.append((h, slot, stream, self.slots[slot].clone()))

    worker, backend, _store = k3_worker(backend=Checked())
    stream = _queue_on_forward_stream(worker, monkeypatch)
    codec = worker._state_tier.codec
    assert codec.put(0xABC, [5, 2]) and codec.get(0xABC, 3)
    [(h, slot, on, ring)] = checked
    assert (h, slot, on) == (0xABC, 3, stream)
    assert torch.equal(ring[0], backend.units[5])

    def raising(*_args):
        raise RuntimeError("check blew up")

    backend.verify_loaded_image = raising
    assert codec.get(0xABC, 2)


def test_without_a_forward_stream_a_load_waits_for_its_own_scatter(k3_worker):
    """A backend that stages on side streams has no stream to order the
    slot's reader after a queued scatter: the load unpacks and waits, as
    before, and its lane is back at once."""
    worker, backend, _store = k3_worker()
    assert worker._forward_stream is None
    codec = worker._state_tier.codec
    assert codec.put(0xABC, [5, 2]) and codec.get(0xABC, 3)
    assert not getattr(codec._staged, "scattered", [])
    assert torch.equal(backend.slots[3, 0], backend.units[5])
    assert codec.queued_scatters() == 0
    assert codec._load_free.qsize() == store_k3.STATE_LOAD_LANES


def test_the_tier_warms_its_transfers_once_built(k3_worker, monkeypatch):
    """Before the first store or load: their builds held the GIL on the tier's
    threads, against the stage's forward thread."""
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadConnector,
    )

    warmed = []
    monkeypatch.setattr(
        KimiK3OffloadConnector,
        "_warm_state_transfers",
        staticmethod(lambda *args: warmed.append(args)),
    )
    worker, backend, _store = k3_worker()
    [(codec, warmed_backend, spec, entry_bytes)] = warmed
    assert codec is worker._state_tier.codec and warmed_backend is backend
    assert spec is backend.model_runner.state_runtime.checkpoint_spec
    assert entry_bytes == codec.entry_bytes


@pytest.mark.parametrize(
    "device, fails", [("cuda", False), ("cuda", True), ("cpu", False)]
)
def test_a_warm_up_runs_on_the_device_and_never_fails_the_tier(device, fails, caplog):
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadConnector,
    )

    calls = []

    class Staged:
        def __init__(self):
            self.device = torch.device(device)

        def warm(self, backend, unit_ids, nbytes):
            calls.append((backend, list(unit_ids), nbytes))
            if fails:
                raise RuntimeError("no kernel")

    spec = SimpleNamespace(units_per_checkpoint=3)
    with caplog.at_level(logging.WARNING, logger="atom"):
        KimiK3OffloadConnector._warm_state_transfers(
            SimpleNamespace(_staged=Staged()), "backend", spec, 96
        )
        # A stage holding none of the state has nothing to warm.
        KimiK3OffloadConnector._warm_state_transfers(
            store_k3.NullStateCodec(), "backend", spec, 0
        )
    assert calls == ([] if device == "cpu" else [("backend", [0, 1, 2], 96)])
    assert ("could not be warmed" in caplog.text) is fails


def _state_meta(dispatched_at, *, stores=(), loads=()):
    meta = LMCacheOffloadMetadata()
    meta.state_stores, meta.state_loads = list(stores), list(loads)
    meta.state_dispatched_at = dispatched_at
    meta.state_dispatch_clock = store_k3.monotonic_clock_id()
    return meta


def test_a_store_dispatched_a_window_ago_packs_and_puts_nothing(k3_worker, monkeypatch):
    """The read window counts from the scheduler's stamp, where the engine's
    reclaim clock starts: a store a PP stage receives that late reads nothing,
    since the engine may have given its units to another request."""
    worker, _backend, store = k3_worker()
    tier, codec = worker._state_tier, worker._state_tier.codec
    monkeypatch.setattr(
        k3_connector, "record_save_fence", lambda: SimpleNamespace(synchronize=int)
    )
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
    threading.Timer(0.2, lambda: [codec._free.put(lane) for lane in lanes]).start()
    assert not codec.put(1, [0, 1], deadline=time.monotonic() + 0.05)
    assert not packed and not any(call[0] == "put" for call in store.calls)
    assert codec._free.qsize() == store_k3.STATE_LANES


def test_the_scheduler_stamps_a_steps_state_transfers_where_they_start(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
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


def test_a_load_dispatched_a_window_ago_writes_nothing_into_its_slot(k3_worker):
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
    tier.submit_load("r1", 77, 1)
    tier.drain()
    assert tier.get_finished() == ({"r1"}, set())
    assert torch.equal(backend.slots[1, 0], backend.units[3])


def test_a_state_load_rings_the_kv_progress_doorbell_once_reported(
    k3_worker, monkeypatch
):
    """As a KV load job does: an engine holding its step for an early joint
    load wakes when the leg that lands last is the state's."""
    from atom.kv_transfer import progress_doorbell

    worker, _backend, _store = k3_worker()
    tier = worker._state_tier
    assert tier.codec.put(77, [3, 4])
    seen = []
    monkeypatch.setattr(progress_doorbell, "ring", lambda: seen.append(1))
    tier.submit_load("r1", 77, 1)
    tier.submit_load("r2", 78, 2)  # a miss rings too
    tier.drain()
    deadline = time.monotonic() + 5
    while len(seen) < 2 and time.monotonic() < deadline:
        time.sleep(0.001)
    assert len(seen) == 2
    assert tier.get_finished() == ({"r1"}, {"r2"})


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
    worker._terminal_pusher = pusher = _Pusher()
    objects = cluster.objects.setdefault(MASTER, {})
    for index in range(int(load.load_spec.lmcache_cached_tokens) // CHUNK):
        key = _key(load.chunk_hashes, index, namespace=worker._namespace)
        objects[key] = bytes(CHUNK_BYTES)
    return pusher


def _wait_kv_terminal(worker, pusher, completion):
    deadline = time.monotonic() + 30
    while not pusher.sent and completion not in worker._done_load:
        assert time.monotonic() < deadline, "the KV leg never reported"
        time.sleep(0.01)


def _poll(worker, rounds):
    done, failed = set(), set()
    for _ in range(rounds):
        out = worker.get_finished()
        done |= out.finished_loading
        failed |= out.failed_loading
        time.sleep(0.01)
    return done, failed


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
    cluster, k3_worker, state_ok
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
    done, failed = _poll(worker, 40)
    assert pusher.sent == []
    if state_ok:
        assert load.load_operation in done and load.load_operation not in failed
    else:
        assert load.load_operation in failed and load.load_operation not in done
    assert not worker._joint_park.waits_for(load.load_operation)


def test_a_park_waits_for_a_state_get_that_outlasts_its_window(
    cluster, k3_worker, monkeypatch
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
    done, failed = _poll(worker, 40)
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
    assert codec.touch(1) is TouchResult.PRESENT
    assert codec.touch_many([1, 2]) == [TouchResult.PRESENT] * 2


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


# --- KV saves packed behind their forward on the state tier's worker ----------


class _RanEvent:
    """An event the fake stream has already run."""

    def synchronize(self):
        pass

    def elapsed_time(self, _end):
        return 0.0


def test_the_state_tier_worker_packs_kv_saves_behind_the_forward(
    cluster, k3_worker, monkeypatch
):
    """M3.1-Flash's Store worker is the state tier's: its KV saves pack at their
    metadata (`start_load_kv` through the tier's), the put thread pushes one
    terminal and no source-safe group (no early release), and a save short of
    slots is packed at the next KV poll, through the tier's `get_finished`."""
    from atom.kv_transfer.offload.dense import connector as dense_connector_mod

    monkeypatch.setenv("ATOM_STORE_SAVE_BEHIND_FORWARD", "1")
    worker, _backend, _store = k3_worker()
    assert not worker._early_release
    stream = FakeStream()
    codec = FakeInPlaceCodec()
    worker._codec = codec
    worker._gpu_connector = FakeGPUConnector(worker._source_group_safe)
    worker._pool = pool = TransferSlotPool(
        device="cpu",
        chunk_bytes=PAGE_CHUNK_BYTES,
        save_bytes=16 * PAGE_CHUNK_BYTES,
        load_bytes=PAGE_CHUNK_BYTES,
        client=worker._client,
    )
    worker._rank, worker._world = 0, 1
    worker._chunk_bytes = PAGE_CHUNK_BYTES
    worker._in_place = True
    worker._terminal_pusher = pusher = _Pusher()
    monkeypatch.setattr(worker, "_in_place_stream", lambda: stream)
    monkeypatch.setattr(worker, "_record_event", lambda _stream: _RanEvent())
    monkeypatch.setattr(dense_connector_mod, "record_save_fence", _RanEvent)
    # The put thread waits for the test, as for a pack still on the stream.
    packed = threading.Event()
    monkeypatch.setattr(worker, "_wait_for_pack", lambda _done: packed.wait(30))
    assert worker._packs_behind_forward()

    taken = pool.acquire("save", 14)  # two free: a piece of two now, four later
    request = _save_req("r9", 6 * CHUNK)
    metadata = LMCacheOffloadMetadata()
    metadata.add_request(request)
    worker.start_load_kv(metadata)
    packs = [call for call in codec.calls if call[0] == "pack"]
    assert packs == [("pack", [8, 9, 10, 11])]
    pool.release(taken)
    worker.get_finished()  # the state tier's, down to the KV-store worker's
    packs = [call for call in codec.calls if call[0] == "pack"]
    assert packs[1:] == [("pack", list(range(8)))]
    packed.set()

    deadline = time.monotonic() + 30
    while not any(out.finished_saving for out in pusher.sent):
        assert time.monotonic() < deadline, "the save never reported"
        time.sleep(0.01)
    worker._put_executor.submit(lambda: None).result()
    assert [out.finished_saving for out in pusher.sent] == [{request.save_operation}]
    assert not any(out.connector_completions for out in pusher.sent)
    objects = cluster.objects[MASTER]
    for index in range(6):
        expected = _page_pattern(2 * index) + _page_pattern(2 * index + 1)
        assert objects[
            _key(request.chunk_hashes, index, namespace=worker._namespace)
        ] == (expected)
    assert sum(slot.leased for slot in pool._slots["save"]) == 0
