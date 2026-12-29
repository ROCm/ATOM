# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3 on the Mooncake Store (`mooncake_store.state_tier`), on CPU: the fakes
of `test_mooncake_store_offload`, and the state gather as a CPU copy."""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

import random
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
    _arm_load,
    _completed_lookup,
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
from wait_helpers import WAIT_S, wait_until

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    LoadOperationId,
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
from atom.kv_transfer.offload.mooncake_store import scheduler as store_scheduler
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
from atom.model_engine.sequence import OffloadJointRecord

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


def _joint_seq(seq_id, num_tokens):
    seq = _seq(seq_id, num_tokens)
    seq.offload_joint = OffloadJointRecord()
    return seq


@pytest.mark.parametrize("flag", ["1", "0"])
def test_a_load_over_the_state_tier_never_parks_on_its_renewal(
    cluster, scheduler_clock, monkeypatch, flag
):
    """Parked, it would hold the KV leg while the state leg lands, and the
    request would resume over unfilled KV. With the flag the load goes out while
    the Store is still busy with another call, and the renewal asks for the same
    keys once the Store is free; without it the scheduler waits for the answer."""
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", flag)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    client = scheduler._lookup_client
    asked = []
    monkeypatch.setattr(
        client.backend,
        "_exists_each",
        lambda asks, method: [asked.append(keys) for _, keys in asks],
    )
    try:
        assert scheduler.has_state_tier and not scheduler._async_renew
        assert "build_connector_meta" not in vars(scheduler)
        seq = _joint_seq(57, 50)
        _arm_load(scheduler, seq, hbm=16, lmc=40)
        scheduler_clock.now += 2.0  # its lookup is old: the leases are renewed
        if flag == "1":
            with client.backend_slot.take():
                [request] = scheduler.build_connector_meta().requests
                assert not asked
            wait_until(lambda: asked, "the renewal beside the load")
        else:
            [request] = scheduler.build_connector_meta().requests
        assert request.load_spec is not None and not scheduler._reqs_need_recv
        [keys_asked] = asked
        asked.clear()
        client.backend.renew(seq, 16, 40)
        assert asked == [keys_asked] and keys_asked
    finally:
        scheduler.close()


def test_a_failed_renewal_beside_a_load_is_only_logged(
    cluster, scheduler_clock, monkeypatch, caplog
):
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())

    def fail(asks, method):
        raise RuntimeError("renew boom")

    monkeypatch.setattr(scheduler._lookup_client.backend, "_exists_each", fail)
    try:
        _arm_load(scheduler, _joint_seq(57, 50), hbm=16, lmc=40)
        scheduler_clock.now += 2.0
        with caplog.at_level("WARNING", logger="atom"):
            assert len(scheduler.build_connector_meta().requests) == 1
            wait_until(lambda: "renew boom" in caplog.text, "the renewal's failure")
    finally:
        scheduler.close()


@pytest.mark.parametrize("leg", ["state", "kv"])
def test_no_save_leaves_while_a_load_of_its_request_is_out(cluster, leg):
    """If that load fails, the request gives back the blocks such a save would read. A
    request that ends meanwhile is held for the load alone: it has no save pending."""
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        seq = _joint_seq(6, 30)
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = 16
        assert scheduler._has_pending_save(seq)
        if leg == "state":
            seq.offload_joint.load_hash = 7
        else:
            scheduler._active_load_operations["6"] = (seq, LoadOperationId(6, 0))
        assert scheduler.build_connector_meta().requests == []
        assert not scheduler._has_pending_save(seq)
        seq.offload_joint.load_hash = -1
        scheduler._active_load_operations.clear()
        [request] = scheduler.build_connector_meta().requests
        assert request.save_spec.skip_leading_tokens == 0
        assert request.chunk_hashes == prompt_chunk_hashes(seq, CHUNK)[: 2 * 16]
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


def test_superseded_images_ride_the_store_metadata(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        assert scheduler.enqueue_state_drops([5, 9])
        assert scheduler.has_pending_work()
        meta = scheduler.build_connector_meta()
        assert meta.state_drops == [5, 9]
        assert meta.has_work()
        assert scheduler.build_connector_meta().state_drops == []
        assert not scheduler.has_pending_work()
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


def _bind_state(scheduler, *, can_load=True, can_store=True, holders=()):
    """Bind `scheduler` to an engine with copy checkpoints and a state index."""
    index = state_offload.StateOffloadIndex(can_load=can_load, can_store=can_store)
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
    # Where each holder's keys are, behind five others.
    behind = ["kv"] * 5 + asked
    assert [(rank, behind[at]) for rank, at in probe.holder_slices(5)] == [
        (rank, [f"{p}/{h:016x}" for h in hashes]) for rank, p in zip((2, 3), prefixes)
    ]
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


@pytest.mark.parametrize("coevict", ["0", "1"])
@pytest.mark.parametrize("homes", [False, True])
@pytest.mark.parametrize("holders", [(1, 3), (0, 1, 2, 3)])
def test_a_found_image_is_one_every_holder_stored(
    cluster, monkeypatch, holders, homes, coevict
):
    """What a lookup reports, against what the pools hold. The keys, the part of
    them each pool is asked for and the codes that come back have to agree on one
    order: another one reports images whose parts are not there, and says nothing."""
    monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", coevict)
    monkeypatch.setattr(store_scheduler, "_HOME_AFTER", 10)
    monkeypatch.setattr(store_scheduler, "_ASK_ALL_EVERY", 5)
    masters = [f"10.0.0.1:26{n}51" for n in range(4)]
    pools = {
        f"rdma{n}": {"master": m, "metadata": METADATA} for n, m in enumerate(masters)
    }
    extra = _extra(
        master=None, metadata=None, protocol="rdma", pools=pools, ask_home_pool=homes
    )
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(pp=4, extra=extra))
    try:
        _bind_state(scheduler, holders=holders)
        backend = scheduler._lookup_client.backend
        probe, namespace = backend.image_probe, scheduler._namespace
        assert probe.holders == list(holders)
        seq = _seq(1, 100, num_tokens=100, cache_seed=-1)
        chunks = prompt_chunk_hashes(seq, CHUNK)
        kv = [set(keys.chunk_keys(namespace, r, 4, chunks, 0, 12)) for r in range(4)]
        images, _ = probe.keys(seq)
        assert len(images) == 12
        part = {
            (rank, h): store_k3._image_key(
                store_k3.state_key_prefixes(namespace, rank, 4, LAYOUT_ID)[0], h
            )
            for rank in holders
            for h in images
        }
        rng, alone = random.Random(len(holders)), 0
        for step in range(40):
            stored = {key for key in part if rng.random() < 0.8}
            for rank, master in enumerate(masters):
                cluster.objects[master] = {
                    **dict.fromkeys(kv[rank], b"kv"),
                    **{part[r, h]: b"image" for r, h in stored if r == rank},
                }
            for store in cluster.stores:  # each points at its pool's objects
                store.objects = cluster.objects[store.setup_args[6]]
                store.calls.clear()
            assert _completed_lookup(scheduler._lookup_client, seq, "L") == 96
            want = [h for h in images if all((r, h) in stored for r in holders)]
            assert backend.take_found_images("L") == want, step
            asked = [
                {k for c in store.calls if c[0] == "exists" for k in c[1][1:]}
                for store in cluster.stores
            ]
            everything = set().union(*kv, part.values())
            if any(keys_asked != everything for keys_asked in asked):
                alone += 1  # each pool for its own rank's keys, all of them
                for store, keys_asked in zip(cluster.stores, asked):
                    rank = masters.index(store.setup_args[6])
                    own = {part[r, h] for r, h in part if r == rank}
                    assert keys_asked == kv[rank] | own
        assert (alone > 25) if homes else not alone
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

    # Stored once: a second store finds it and only releases its source.
    puts = sum(1 for call in store.calls if call[0] == "put")
    assert codec.put(0xABC, [5, 2], on_source_released=lambda: released.append(2))
    assert released == [1, 2]
    assert sum(1 for call in store.calls if call[0] == "put") == puts


class TypedBackend(Backend):
    """A slot of fp32 state between BF16 parts, packed from units of raw bytes."""

    PARTS = ((torch.bfloat16, 6), (torch.float32, 5), (torch.bfloat16, 8))

    def __init__(self) -> None:
        super().__init__()  # an image is two units, 48 bytes
        self.parts = [torch.zeros((4, n), dtype=d) for d, n in self.PARTS]
        self.state = torch.tensor([1.0009765, -3.0e-3, 0.0, 65000.0, 7.0e-6])
        raw = [torch.arange(6), self.state, torch.arange(8)]
        flat = torch.cat(
            [r.to(d).view(torch.uint8) for r, (d, _) in zip(raw, self.PARTS)]
        )
        self.units[:2] = flat.view(2, UNIT)

    def state_entry_views(self, slot):
        return [p[slot] for p in self.parts]


@pytest.mark.parametrize("value", [None, 70000.0])
def test_a_halved_image_comes_back_rounded_once(k3_worker, monkeypatch, value):
    monkeypatch.setenv("ATOM_STATE_TIER_FP16", "1")
    backend = TypedBackend()
    if value is not None:
        backend.state[3] = value
        flat = backend.units[:2].reshape(-1)
        flat[12:32] = backend.state.view(torch.uint8)
        backend.units[:2] = flat.view(2, UNIT)
    worker, _, store = k3_worker(backend=backend)
    codec = worker._state_tier.codec
    assert (codec.entry_bytes, codec.stored_bytes) == (48, 38)
    assert codec._lanes.shape[1] == 38
    stored = codec.put(9, [0, 1])
    assert codec._free.qsize() == 2
    if value is not None:  # out of fp16's range: nothing under its key
        assert not stored and codec.touch(9) is TouchResult.GONE
        return
    assert len(store.objects[codec.key(9)]) == 38
    assert stored and codec.get(9, 2)
    first, state, last = (p[2] for p in backend.parts)
    assert torch.equal(first, torch.arange(6).bfloat16())
    assert torch.equal(last, torch.arange(8).bfloat16())
    assert torch.equal(state, backend.state.half().float())
    assert all(p[s].count_nonzero() == 0 for p in backend.parts for s in (0, 1, 3))
    # Rounding again changes nothing: a state resumed and stored unchanged is kept.
    assert torch.equal(state.half().float(), state)


def test_halved_images_have_keys_of_their_own(monkeypatch):
    plain = store_k3.stored_layout_id(LAYOUT_ID)
    monkeypatch.setenv("ATOM_STATE_TIER_FP16", "1")
    halved = store_k3.stored_layout_id(LAYOUT_ID)
    assert plain == LAYOUT_ID
    assert not set(store_k3.state_key_prefixes("ns", 0, 8, plain)) & set(
        store_k3.state_key_prefixes("ns", 0, 8, halved)
    )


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
        SimpleNamespace(state_touches=touches, state_removes=[], state_stores=[])
    )
    worker._touch_inflight[1].result(timeout=WAIT_S)
    assert sum(1 for call in store.calls if call[0] == "exists") == asked + 1
    assert _touch_verdicts(worker) == dict(zip(touches, (True, True, False)))


def _drop(worker, hashes):
    worker._drop_states(SimpleNamespace(state_drops=hashes))
    # The same thread's next task: the batch, and what follows it, is over.
    worker._touch_executor.submit(lambda: None).result(timeout=5)


def test_a_workers_part_of_a_superseded_image_is_removed(k3_worker, caplog):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(5, [0, 1]) and codec.put(9, [2, 3])
    _drop(worker, [5])
    assert codec.key(5) not in store.objects
    assert codec.key(9) in store.objects
    # Unforced: an image under a read lease stays for its reader.
    assert ("batch_remove", [codec.key(5)], False) in store.calls
    # A Store that fails the call costs nothing but the space.
    store.raise_on = "batch_remove"
    with caplog.at_level("WARNING"):
        _drop(worker, [9])
    assert codec.key(9) in store.objects
    assert "stay until the Store evicts them" in caplog.text
    worker._drop_states(SimpleNamespace())  # a step without any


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
        SimpleNamespace(state_touches=[first], state_removes=[], state_stores=[])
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
            SimpleNamespace(state_touches=[touch], state_removes=[], state_stores=[])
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
        TouchResult.PRESENT,
    ]

    def unreachable(hashes):
        raise RuntimeError("master unreachable")

    monkeypatch.setattr(codec, "touch_many", unreachable)
    touch = StateTouchId(1, 1)
    worker._touch_states(
        SimpleNamespace(state_touches=[touch], state_removes=[], state_stores=[])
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


def test_a_load_waits_for_the_forward_that_still_uses_its_slot(k3_worker):
    """The engine can hand an aborted request's slot on while a pass of it still
    runs here. That pass ends by writing its state into the slot, so the load
    comes behind it; it waits for no other slot's pass."""
    backend, ends = Backend(), {}
    backend.model_runner.track_state_slots = lambda: ends
    worker, _, _store = k3_worker(backend=backend)
    tier = worker._state_tier
    assert tier.codec.put(77, [3, 4])

    def the_pass_ends():
        if ends.pop(1, None) is not None:
            backend.slots[1] = 255

    def another_pass_ends():
        raise AssertionError("waited for another slot's pass")

    ends[1] = SimpleNamespace(synchronize=the_pass_ends)
    ends[2] = SimpleNamespace(synchronize=another_pass_ends)
    worker._start_state_loads(_state_meta(time.monotonic(), loads=[("b", 77, 1)]))
    tier.drain()
    the_pass_ends()  # had the load not waited for it
    assert tier.get_finished() == ({"b"}, set())
    assert torch.equal(backend.slots[1, 0], backend.units[3])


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
    done, failed = _poll_until_reported(worker, load.load_operation)
    assert pusher.sent == []
    if state_ok:
        assert load.load_operation in done and load.load_operation not in failed
    else:
        assert load.load_operation in failed and load.load_operation not in done
    assert not worker._joint_park.waits_for(load.load_operation)


# --- with `ATOM_PP_LOAD_AHEAD`: joint loads settle on the load threads -----------


def _dispositions(outputs):
    """`[(load, state intact)]` of every disposition in `outputs`."""
    return [
        (c.operation_id, c.succeeded)
        for out in outputs
        for c in out.connector_completions
        if c.channel == k3_connector.STATE_LOAD_DISPOSITION_CHANNEL
    ]


def _joint_loads(cluster, k3_worker, monkeypatch, n=1):
    """A worker that settles on its load threads, its pusher, and `n` joint loads
    with their step's metadata."""
    monkeypatch.setattr(store_k3, "stages_load_ahead", lambda config: True)
    worker, _backend, _store = k3_worker()
    assert worker._state_tier.codec.put(0xABC, [5, 2])
    loads = [
        _load_req(f"r{i}", hbm=0, lmc=2 * CHUNK, block_ids=list(range(4)))
        for i in range(n)
    ]
    for load in loads:
        pusher = _pushing_loader(cluster, worker, load)
    steps = []
    for i, load in enumerate(loads):
        metadata = LMCacheOffloadMetadata()
        metadata.add_request(load)
        metadata.state_loads = [(load.req_id, 0xABC, i % 4)]
        steps.append(metadata)
    return worker, pusher, [load.load_operation for load in loads], steps


@pytest.mark.parametrize("state_ok", [True, False])
@pytest.mark.parametrize("last", ["state", "kv"])
def test_ahead_a_joint_load_is_pushed_once_both_legs_landed(
    cluster, k3_worker, monkeypatch, last, state_ok
):
    """No poll runs meanwhile: the stage's RPC thread is inside a forward."""
    worker, pusher, [load], [step] = _joint_loads(cluster, k3_worker, monkeypatch)
    codec, gate = worker._state_tier.codec, threading.Event()
    real_get, real_load = codec.get, worker._do_load_req

    def get(h, slot, deadline=None):
        assert last == "kv" or gate.wait(30)
        return real_get(h, slot, deadline=deadline) and state_ok

    def load_kv(req):
        assert last == "state" or gate.wait(30)
        real_load(req)

    codec.get, worker._do_load_req = get, load_kv
    worker.start_load_kv(step)
    if last == "state":
        wait_until(
            lambda: worker._joint_park._need.get(load) == {"state"}, "the KV leg"
        )
    else:
        worker._state_tier.drain()
    assert pusher.sent == []
    gate.set()
    wait_until(lambda: pusher.sent, "the pair's report")
    [out] = pusher.sent
    assert (out.finished_loading, out.failed_loading) == (
        ({load}, set()) if state_ok else (set(), {load})
    )
    assert _dispositions([out]) == [(load, state_ok)]
    assert _poll(worker, 5) == (set(), set())


def test_ahead_a_pair_the_heads_pipe_refuses_waits_for_the_poll(
    cluster, k3_worker, monkeypatch
):
    worker, pusher, [load], [step] = _joint_loads(cluster, k3_worker, monkeypatch)
    refused = []
    pusher.try_send = refused.append  # None: not taken
    worker.start_load_kv(step)
    wait_until(lambda: refused, "the refused push")
    out = worker.get_finished()
    assert out.finished_loading == {load} and _dispositions([out]) == [(load, True)]
    out = worker.get_finished()
    assert out.finished_loading == set() and _dispositions([out]) == []


def test_ahead_loads_start_beside_polls_and_report_once_each(
    cluster, k3_worker, monkeypatch
):
    """The side channel's thread starts loads while the RPC thread polls and the
    load threads settle: three users of one joint park."""
    worker, pusher, loads, steps = _joint_loads(cluster, k3_worker, monkeypatch, n=60)
    polled = []
    side = threading.Thread(target=lambda: [worker.start_load_kv(s) for s in steps])
    side.start()

    def reported():
        polled.append(worker.get_finished())
        return [
            load for out in [*pusher.sent, *polled] for load in out.finished_loading
        ]

    wait_until(lambda: len(reported()) >= len(loads), "every pair's report")
    side.join()
    assert sorted(reported(), key=str) == sorted(loads, key=str)
    assert sorted(_dispositions([*pusher.sent, *polled]), key=str) == sorted(
        ((load, True) for load in loads), key=str
    )
    assert not any(out.failed_loading for out in [*pusher.sent, *polled])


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


# --- ATOM_STORE_STATE_DROP_SUPERSEDED --------------------------------------------


def test_superseded_images_need_the_switch_and_a_storing_engine(cluster, monkeypatch):
    monkeypatch.delenv("ATOM_STORE_STATE_DROP_SUPERSEDED", raising=False)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        assert _bind_state(scheduler).retention is None
        assert scheduler.build_connector_meta().state_removes == []
    finally:
        scheduler.close()


def test_retired_images_ride_the_metadata_once_and_leave_discovery(
    cluster, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler)
        policy = index.retention
        assert isinstance(policy, store_k3.SupersededImages)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        chain = chained_block_hashes(seq.token_ids, BLOCK, 0, 8, -1)
        index.note_stored(chain[5])
        index.on_release("r1", chain[5], (chain[7],), lambda h: False)
        assert not scheduler.has_pending_work()
        index.note_stored(chain[7])
        assert scheduler.has_pending_work()
        assert scheduler.build_connector_meta().state_removes == [chain[5]]
        assert scheduler.build_connector_meta().state_removes == []
        # A retired image is neither asked by the lookup nor found again.
        probe = scheduler._lookup_client.backend.image_probe
        hashes, _keys = probe.keys(seq)
        assert chain[5] not in hashes and chain[7] in hashes
    finally:
        scheduler.close()


def test_a_worker_removes_superseded_images_in_one_batch(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1]) and codec.put(2, [2, 3])
    worker._touch_states(
        SimpleNamespace(state_touches=[], state_removes=[1, 3], state_stores=[])
    )
    # The counters move in the completion callback, after `done()` turns true.
    wait_until(
        lambda: worker.state_images_removed == 1
        and worker.state_image_removes_refused == 1,  # 3 was never stored
        WAIT_S,
    )
    assert codec.key(1) not in store.objects and codec.key(2) in store.objects


def test_one_remove_batch_is_out_at_a_time_and_keeps_the_client_open(k3_worker):
    from concurrent.futures import Future

    worker, _backend, _store = k3_worker()
    pending = Future()
    worker._remove_inflight = pending
    assert not worker._store_calls_done()
    worker._touch_states(
        SimpleNamespace(state_touches=[], state_removes=[5, 6, 5], state_stores=[])
    )
    # Queued behind the batch still out, coalesced, not submitted.
    assert worker._remove_inflight is pending
    assert list(worker._remove_queue) == [5, 6]
    pending.set_result([0])
    assert worker._store_calls_done()
    worker._touch_states(
        SimpleNamespace(state_touches=[], state_removes=[], state_stores=[])
    )
    assert worker._remove_inflight is not pending and not worker._remove_queue


def test_the_remove_queue_is_bounded(k3_worker, monkeypatch):
    from concurrent.futures import Future

    monkeypatch.setattr(store_k3, "_REMOVE_QUEUE_CAP", 2)
    worker, _backend, _store = k3_worker()
    worker._remove_inflight = Future()
    worker._touch_states(
        SimpleNamespace(state_touches=[], state_removes=[1, 2, 3], state_stores=[])
    )
    assert list(worker._remove_queue) == [1, 2]
    assert worker.state_image_removes_dropped == 1
    worker._remove_inflight.set_result([])


def test_a_producer_that_cannot_load_still_retires_superseded_images(
    cluster, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler, can_load=False)
        assert scheduler._lookup_client.backend.image_probe is None
        assert isinstance(index.retention, store_k3.SupersededImages)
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
    worker._remove_inflight = first
    worker._touch_states(
        SimpleNamespace(state_touches=[], state_removes=[7], state_stores=[])
    )
    assert list(worker._remove_queue) == [7]
    first.add_done_callback(worker._note_removes)
    first.set_result([0])  # the batch out finishes; no metadata follows
    wait_until(lambda: codec.key(7) not in store.objects, WAIT_S)
    assert not worker._remove_queue


def test_a_state_store_drops_its_queued_removal(k3_worker):
    from concurrent.futures import Future

    worker, _backend, _store = k3_worker()
    worker._remove_inflight = Future()
    worker._touch_states(
        SimpleNamespace(state_touches=[], state_removes=[7, 8], state_stores=[])
    )
    op = SimpleNamespace(prefix_hash=7)
    worker._remove_states(
        SimpleNamespace(state_touches=[], state_removes=[], state_stores=[(op, [0])])
    )
    assert list(worker._remove_queue) == [8]
    worker._remove_inflight.set_result([])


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
        index.on_release("r1", old, (new,), lambda h: False)  # old waits on new
        # Another server stored both images; this engine's lookup finds them.
        assert codec.put(old, [0, 1]) and codec.put(new, [2, 3])
        _completed_match(scheduler, seq)
        assert index.could_serve(new)  # adopted for voting
        # Neither finding new nor finding old is a store this engine saw land.
        assert index.could_serve(old) and policy.take_removes() == []
        index.note_stored(new)  # new's store lands here
        assert not index.could_serve(old) and policy.take_removes() == [old]
    finally:
        scheduler.close()


def test_the_remove_thread_starts_only_with_a_removal(k3_worker):
    worker, _backend, _store = k3_worker()
    worker._touch_states(
        SimpleNamespace(state_touches=[], state_removes=[], state_stores=[])
    )
    assert worker._remove_executor is None
    worker.close()
    worker._remove_queue[5] = None
    worker._send_removes()  # after close: no thread is started
    assert worker._remove_executor is None


def test_superseded_images_stay_off_when_dp_ranks_share_the_store(
    cluster, monkeypatch, caplog
):
    import logging

    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        scheduler._config.parallel_config = SimpleNamespace(data_parallel_size=2)
        with caplog.at_level(logging.WARNING, logger="atom"):
            index = _bind_state(scheduler)
        assert index.retention is None and scheduler._superseded is None
        assert "DP ranks share the Store namespace" in caplog.text
    finally:
        scheduler.close()


def test_retention_counters_reach_the_stats_lines(k3_worker, caplog, monkeypatch):
    import logging

    index = state_offload.StateOffloadIndex()
    policy = index.retention = store_k3.SupersededImages()
    index.note_stored(4)
    index.on_release("r1", 4, (9,), lambda h: False)
    index.note_stored(9)
    assert index.stats()["images_retired"] == 1  # the `state checkpoints:` line
    assert policy.take_removes() == [4]
    worker, _backend, _store = k3_worker()
    worker.state_images_removed, worker.state_image_removes_refused = 2, 1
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
        "state_images_removed=2 state_image_removes_refused=1 "
        "state_image_removes_dropped=0" in caplog.text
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
                SimpleNamespace(state_touches=[], state_removes=[1], state_stores=[])
            )
    assert caplog.text.count("no thread for state-image removals") == 1
    assert worker._removes_closed and worker._remove_executor is None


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
    worker.state_images_removed = 1
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._maybe_log_store_stats()
        worker._maybe_log_store_stats()  # within the interval
    assert caplog.text.count("state_images_removed=1") == 1


def test_a_step_whose_only_work_is_a_retired_image_reaches_the_worker(
    cluster, monkeypatch
):
    from atom.kv_transfer.disaggregation.types import connector_metadata_has_work

    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler)
        index.note_stored(4)
        index.on_release("r1", 4, (9,), lambda h: False)
        index.note_stored(9)  # 4 retired: the only pending work
        meta = scheduler.build_connector_meta()
        assert meta.state_removes == [4]
        assert connector_metadata_has_work(meta)
    finally:
        scheduler.close()
