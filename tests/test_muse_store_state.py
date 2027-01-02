# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Muse Spark's DFlash2 draft ring on the Mooncake Store, on CPU: the layout and
codec that keep the ring out of the PAGE chunks, the state tier that moves it as an
image beside them, the namespace that keeps a ring server and a paged server from
reading each other's objects, and what refuses the topologies that cannot move it."""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    BLOCK,
    CHUNK,
    MASTER,
    _config,
    _seq,
    aiter_arch,
    cluster,
    scheduler_clock,
)
from test_mooncake_store_state_tier import (  # noqa: F401  # fixtures
    LAYOUT_ID,
    UNIT,
    _store_kvc,
    k3_worker,
)
from wait_helpers import WAIT_S, wait_until

from atom.kv_transfer.disaggregation.page_region import page_region
from atom.kv_transfer.disaggregation.types import KVTransferRegion, KVTransferTensors
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload import muse_swa
from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec
from atom.kv_transfer.offload.hybrid.dsv4.codec import DSV4PageSlotCodec
from atom.kv_transfer.offload.kv_store.layouts import (
    DENSE_CODEC_ID,
    MUSE_STATE_CODEC_ID,
)
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.metadata import LoadSpec
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store import state_tier as store_tier
from atom.kv_transfer.offload.mooncake_store.config import (
    check_engine_compatibility,
    parse_mooncake_store_config,
    store_scheduler_class,
    store_state_tier,
    store_worker_class,
)
from atom.kv_transfer.offload.mooncake_store.layouts import (
    build_mooncake_codec,
    mooncake_codec_id,
)
from atom.model_engine import state_offload
from atom.model_engine.per_request_state import holds_per_request_state

RING_BLOCKS = 129  # a ring at block 16: ceil((2048 + 14) / 16)
RING_ENTRY_BYTES = 81920


def _muse(ring=True, **fields):
    """A Muse Spark target with a DFlash2 draft that keeps its window as `ring`."""
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        sliding_window=2048,
        num_key_value_heads=8,
    )
    fields = {
        "hf_config": SimpleNamespace(
            num_hidden_layers=4,
            model_type="muse_spark",
            architectures=["MuseSparkForConditionalGeneration"],
        ),
        "speculative_config": SimpleNamespace(
            draft_model_hf_config=draft, num_speculative_tokens=7
        ),
        "dspark": SimpleNamespace(draft_window_state=ring),
        "enable_rapidserve": False,
        "enable_dp_attention": False,
        "kv_transfer_config": _store_kvc(),
        **fields,
    }
    return _config(**fields)


def _transfer(*, ring=True):
    """A Muse target's PAGE regions, and the draft's ring as slot regions."""
    fields = {
        name: torch.zeros((4, width), dtype=torch.uint8)
        for name, width in [("k", 2048), ("v", 2048)]
    }
    transfer = KVTransferTensors(
        pages=[
            page_region(t, semantic_role=f"muse.{name}") for name, t in fields.items()
        ]
    )
    if ring:
        transfer.slot_regions = [
            KVTransferRegion(
                base_addr=0x1000,
                total_bytes=13 * RING_BLOCKS * RING_ENTRY_BYTES,
                unit_bytes=RING_BLOCKS * RING_ENTRY_BYTES,
                semantic_role="draft-ring:k",
            )
        ]
        transfer.num_slots = 13
    transfer.set_block_count(4)
    return transfer


# --- which layout a Muse server is on ---------------------------------------


def test_a_ring_puts_muse_on_its_own_layout_and_pages_keep_dense():
    assert holds_per_request_state(_muse(ring=True))
    assert offcfg.select_offload_layout(_muse(ring=True)) == "muse"
    assert not holds_per_request_state(_muse(ring=False))
    assert offcfg.select_offload_layout(_muse(ring=False)) == "dense"
    # A model that is not Muse never reaches the ring's layout.
    assert offcfg.select_offload_layout(_config()) == "dense"


def test_a_layout_override_cannot_drop_or_invent_the_ring():
    ring, paged = _muse(ring=True), _muse(ring=False)
    ring.kv_transfer_config["offload_layout"] = "dense"
    with pytest.raises(ValueError, match="owns no tier for that state"):
        offcfg.select_offload_layout(ring)
    ring.kv_transfer_config["offload_layout"] = "muse"
    assert offcfg.select_offload_layout(ring) == "muse"
    paged.kv_transfer_config["offload_layout"] = "dense"
    assert offcfg.select_offload_layout(paged) == "dense"
    paged.kv_transfer_config["offload_layout"] = "muse"
    with pytest.raises(ValueError, match="Muse Spark's layout"):
        offcfg.select_offload_layout(paged)


def test_the_store_accepts_the_ring_layout():
    config = _muse()
    extra = config.kv_transfer_config["kv_connector_extra_config"]
    check_engine_compatibility(parse_mooncake_store_config(extra), config)


# --- codec id and namespace -----------------------------------------------------


@pytest.mark.parametrize("ring", [False, True], ids=["pages", "ring"])
def test_a_ring_and_a_paged_muse_never_read_each_others_objects(monkeypatch, ring):
    monkeypatch.setattr(offcfg, "build_page_namespace", lambda *args: "same-page")
    config = _muse(ring=ring)
    namespace = keys.store_namespace(config, CHUNK)
    expected = MUSE_STATE_CODEC_ID if ring else DENSE_CODEC_ID
    assert mooncake_codec_id(config) == expected
    assert keys.store_namespace(_muse(ring=not ring), CHUNK) != namespace


def test_a_paged_muse_keeps_the_namespace_it_had_before_the_ring_layout(monkeypatch):
    """Objects stored by a server whose draft keeps pages are still its own."""
    monkeypatch.setattr(offcfg, "build_page_namespace", lambda *args: "same-page")
    paged = keys.store_namespace(_muse(ring=False), CHUNK)
    ring = keys.store_namespace(_muse(ring=True), CHUNK)
    # What a server before the ring layout computed: Muse was always dense.
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _: "dense")
    assert keys.store_namespace(_muse(ring=False), CHUNK) == paged
    assert ring != paged


def test_the_ring_codec_version_changes_only_the_rings_namespace(monkeypatch):
    from atom.kv_transfer.offload.kv_store import layouts

    monkeypatch.setattr(offcfg, "build_page_namespace", lambda *args: "same-page")
    ring, paged = _muse(ring=True), _muse(ring=False)
    ring_ns = keys.store_namespace(ring, CHUNK)
    paged_ns = keys.store_namespace(paged, CHUNK)
    monkeypatch.setattr(layouts, "MUSE_STATE_CODEC_ID", "muse-next-version")
    assert keys.store_namespace(ring, CHUNK) != ring_ns
    assert keys.store_namespace(paged, CHUNK) == paged_ns


def test_the_page_namespace_names_the_ring_layout():
    ring = offcfg.build_page_namespace(
        _muse(ring=True), SimpleNamespace(chunk_size=CHUNK), 1
    )
    paged = offcfg.build_page_namespace(
        _muse(ring=False), SimpleNamespace(chunk_size=CHUNK), 1
    )
    assert ring != paged


def test_the_rings_state_images_are_keyed_under_its_namespace(monkeypatch):
    monkeypatch.setattr(offcfg, "build_page_namespace", lambda *args: "same-page")
    ring_ns = keys.store_namespace(_muse(ring=True), CHUNK)
    paged_ns = keys.store_namespace(_muse(ring=False), CHUNK)
    ring_keys = store_tier.state_key_prefixes(ring_ns, 0, 4, LAYOUT_ID)
    paged_keys = store_tier.state_key_prefixes(paged_ns, 0, 4, LAYOUT_ID)
    assert ring_keys[0] != paged_keys[0]
    # A ring of another window or block size is another image layout.
    other = store_tier.state_key_prefixes(ring_ns, 0, 4, "dspark-window-v1:w2048r33")
    assert other[0] != ring_keys[0]


# --- the codec -------------------------------------------------------------------


def test_the_ring_codec_moves_the_targets_pages_and_leaves_the_ring_out(monkeypatch):
    monkeypatch.setattr(
        DSV4PageSlotCodec, "has_fused_chunk_major_staging", property(lambda _: True)
    )
    codec = build_mooncake_codec(
        _muse(ring=True), {}, _transfer(), 4, permit_per_request_state=False
    )
    assert isinstance(codec, DSV4PageSlotCodec)
    # k and v of the target: the ring's 13 x 129 entries are no part of a block.
    assert codec.bytes_per_block == 2048 + 2048


def test_the_ring_layout_refuses_a_server_that_publishes_no_ring():
    config = _muse(ring=True)
    for transfer in (None, _transfer(ring=False)):
        with pytest.raises(ValueError, match="publishes no ring"):
            build_mooncake_codec(
                config, {}, transfer, 4, permit_per_request_state=False
            )


def test_a_paged_muse_still_builds_the_dense_codec():
    kv_caches = {
        "layer_0": SimpleNamespace(
            k_cache=torch.zeros((4, 16), dtype=torch.uint8),
            v_cache=torch.zeros((4, 16), dtype=torch.uint8),
            k_scale=None,
            v_scale=None,
            index_cache=None,
            index_scale=None,
            extra_planes=(),
            per_request_state=False,
            scale_is_per_tensor=False,
        )
    }
    codec = build_mooncake_codec(
        _muse(ring=False), kv_caches, None, 4, permit_per_request_state=False
    )
    assert isinstance(codec, DenseKVByteCodec)


# --- the state tier ----------------------------------------------------------------


def test_the_store_hosts_a_state_tier_for_a_ring_only():
    ring, paged = _muse(ring=True), _muse(ring=False)
    assert store_state_tier(ring)
    assert not store_state_tier(paged)
    assert store_worker_class(ring) is store_tier.MooncakeStoreStateConnector
    assert store_scheduler_class(ring) is store_tier.MooncakeStoreStateScheduler
    assert store_worker_class(paged) is not store_tier.MooncakeStoreStateConnector
    capability = state_offload.state_tier_capability(ring)
    assert capability.hosts_state_tier, capability.reason
    assert capability.can_store_state and capability.can_load_state
    assert not state_offload.state_tier_capability(paged).hosts_state_tier


def test_the_ring_state_tier_is_the_stores_alone():
    lmcache = _muse(
        ring=None,
        kv_transfer_config={"kv_connector": "lmcache_offload", "kv_role": "offload"},
    )
    # LMCache cannot keep the window: the ring is off, so is its layout and tier.
    assert not holds_per_request_state(lmcache)
    assert not state_offload.state_tier_capability(lmcache).hosts_state_tier


def test_the_ring_state_tier_does_not_span_pipeline_stages():
    config = _muse(ring=None, pp=2)
    assert not holds_per_request_state(config)
    assert not state_offload.state_tier_capability(config).hosts_state_tier
    assert not state_offload.state_tier_spans_pipeline("muse")


def test_the_engine_joins_the_ring_to_the_stores_chunk_grid():
    config = _muse(ring=True)
    assert state_offload.state_tier_chunk_tokens(config) == 512
    assert state_offload.state_tier_index_cap(SimpleNamespace(), config) is None


def test_a_ring_image_round_trips_through_the_store(k3_worker):
    """One ring checkpoint image put out of PAGE units and loaded back into a
    slot's ring views byte for byte, with nothing else in the object."""
    worker, backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(0x5EED, [3, 1])
    assert codec.get(0x5EED, 2)
    assert torch.equal(backend.slots[2, 0], backend.units[3])
    assert torch.equal(backend.slots[2, 1], backend.units[1])
    assert len(store.objects[codec.key(0x5EED)]) == 2 * UNIT


def test_an_image_another_process_stored_is_found_only_whole():
    probe = store_tier.StoreImageProbe(
        "atomkv1-ring",
        4,
        [0, 1, 2, 3],
        LAYOUT_ID,
        hash_block_size=4,
        chunk_tokens=8,
    )
    hashes = [11, 22]
    # Every holder has hash 11's part, but rank 3 never stored 22's: 22 is no hit.
    assert probe.present(hashes, [1] * 4 + [1, 1, 1, 0]) == [11]
    assert probe.present(hashes, [0] * 8) == []


def _bind(scheduler):
    spec = SimpleNamespace(layout_id=LAYOUT_ID, pipeline_holders=())
    scheduler.bind_block_manager(
        SimpleNamespace(
            swa=object(),
            swa_checkpoints=None,
            paged_state_checkpoints=SimpleNamespace(store=SimpleNamespace(spec=spec)),
            state_offload=state_offload.StateOffloadIndex(),
            hash_block_size=BLOCK,
        )
    )


def test_the_bound_lookup_asks_for_the_last_known_tail_and_none_being_saved(
    cluster, monkeypatch
):
    monkeypatch.setattr(muse_swa, "swa_hybrid_enabled", lambda _config: True)
    kvc = _config().kv_transfer_config  # 8-token chunks
    scheduler = muse_swa.MuseSwaScheduler(
        _muse(ring=False, tp=2, kv_transfer_config=kvc)
    )
    try:
        _bind(scheduler)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        hashes = prompt_chunk_hashes(seq, CHUNK)
        tails = [scheduler._digest(hashes, CHUNK * n) for n in range(1, 6)]
        scheduler._swa_tails.update({tails[0]: 0.0, tails[1]: 0.0})
        scheduler._swa_inflight.add(tails[3])
        backend = scheduler._lookup_client.backend
        asked, _ = backend.window_probe.keys(hashes, 5)
        assert asked == [tails[1], tails[2], tails[4]]
        # Only the tails it did not know count as found.
        monkeypatch.setattr(backend, "take_found_windows", lambda _sid: asked)
        scheduler._adopt_found_tails(seq)
        assert scheduler.swa_stats["tail_found"] == 2
        assert set(scheduler._swa_tails) == {*tails} - {tails[3]}
    finally:
        scheduler.close()


@pytest.mark.parametrize("ends", ["before", "during", "after"])
def test_what_a_lookup_leased_is_forgotten_with_a_request_never_matched(
    cluster, monkeypatch, ends
):
    """Aborted in the queue: while its arrival lookup waits for a renewal to give
    the Store client back, during the lookup, or after its answer."""
    monkeypatch.setattr(muse_swa, "swa_hybrid_enabled", lambda _config: True)
    kvc = _config().kv_transfer_config  # 8-token chunks
    scheduler = muse_swa.MuseSwaScheduler(
        _muse(ring=False, tp=2, kv_transfer_config=kvc)
    )
    try:
        _bind(scheduler)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        hashes = prompt_chunk_hashes(seq, CHUNK)
        client = scheduler._lookup_client
        tail = client.backend.window_probe.tail(scheduler._digest(hashes, CHUNK))
        held = [*tail, *keys.chunk_keys(scheduler._namespace, 0, 2, hashes, 0, 5)]
        held += keys.chunk_keys(scheduler._namespace, 1, 2, hashes, 0, 5)
        cluster.objects.setdefault(MASTER, {}).update(dict.fromkeys(held, b""))
        lookup = client.backend.lookup

        def answer(seq, lookup_id):
            hit = lookup(seq, lookup_id)
            assert client.backend.leased_beside(lookup_id)
            if ends == "during":
                scheduler.request_finished(seq)
            return hit

        monkeypatch.setattr(client.backend, "lookup", answer)
        with client.backend_slot.take(renewal=True):
            assert client.submit(seq, "1")
            query = client.pending["1"]
            wait_until(query.running, "the lookup waits for the client")
            if ends == "before":
                scheduler.request_finished(seq)
        assert query.result(WAIT_S) == 40
        if ends == "after":
            scheduler.request_finished(seq)
        assert not client.backend._leased_beside
        assert client.query_started("1") is None
    finally:
        scheduler.close()


@pytest.mark.parametrize("second_finds_it", [False, True])
def test_a_later_lookup_replaces_what_an_earlier_one_leased(
    cluster, monkeypatch, second_finds_it
):
    """A preempted request is looked up again under its id."""
    monkeypatch.setattr(muse_swa, "swa_hybrid_enabled", lambda _config: True)
    kvc = _config().kv_transfer_config  # 8-token chunks
    scheduler = muse_swa.MuseSwaScheduler(
        _muse(ring=False, tp=2, kv_transfer_config=kvc)
    )
    try:
        _bind(scheduler)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        hashes = prompt_chunk_hashes(seq, CHUNK)
        backend = scheduler._lookup_client.backend
        digest = scheduler._digest(hashes, CHUNK)
        tail = backend.window_probe.tail(digest)
        held = keys.chunk_keys(scheduler._namespace, 0, 2, hashes, 0, 5)
        held += keys.chunk_keys(scheduler._namespace, 1, 2, hashes, 0, 5)
        objects = cluster.objects.setdefault(MASTER, {})
        objects.update(dict.fromkeys([*held, *tail], b""))
        backend.lookup(seq, "1")
        assert backend.leased_beside("1") == {digest}
        if not second_finds_it:
            del objects[tail[0]]
        backend.lookup(seq, "1")
        assert backend.leased_beside("1") == ({digest} if second_finds_it else set())
    finally:
        scheduler.close()


def test_a_load_that_reads_no_tail_renews_none(cluster, monkeypatch):
    monkeypatch.setattr(muse_swa, "swa_hybrid_enabled", lambda _config: True)
    kvc = _config().kv_transfer_config  # 8-token chunks
    scheduler = muse_swa.MuseSwaScheduler(
        _muse(ring=False, tp=2, kv_transfer_config=kvc)
    )
    try:
        _bind(scheduler)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        digest = scheduler._digest(prompt_chunk_hashes(seq, CHUNK), 2 * CHUNK)
        load = LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=2 * CHUNK)
        assert scheduler._keys_beside_chunks(seq, load) == []
        scheduler._swa_tails[digest] = 0.0
        tail = scheduler._lookup_client.backend.window_probe.tail(digest)
        assert scheduler._keys_beside_chunks(seq, load) == list(tail) != []
        nothing = LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=0)
        assert scheduler._keys_beside_chunks(seq, nothing) == []
    finally:
        scheduler.close()


@pytest.mark.parametrize("async_renew", [False, True])
@pytest.mark.parametrize("resumes_at_the_last", [True, False])
def test_a_fresh_hit_is_renewed_when_its_lookup_did_not_lease_its_tail(
    cluster, monkeypatch, scheduler_clock, resumes_at_the_last, async_renew
):
    """The lookup asks for the last of the tails the engine knows. A hit that ends
    before it resumes at an older one, so the load renews what it reads as an older
    hit does: once, also when the hit gets old while an asynchronous renewal runs."""
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", str(int(async_renew)))
    monkeypatch.setattr(muse_swa, "swa_hybrid_enabled", lambda _config: True)
    monkeypatch.delenv("ATOM_STORE_COEVICT_ORPHANS", raising=False)
    kvc = _config().kv_transfer_config  # 8-token chunks
    scheduler = muse_swa.MuseSwaScheduler(
        _muse(ring=False, tp=2, kv_transfer_config=kvc)
    )
    try:
        _bind(scheduler)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        hashes = prompt_chunk_hashes(seq, CHUNK)
        backend = scheduler._lookup_client.backend
        tails = {n: scheduler._digest(hashes, CHUNK * n) for n in (2, 4)}
        scheduler._swa_tails.update({tails[2]: 0.0, tails[4]: 0.0})
        held = keys.chunk_keys(scheduler._namespace, 0, 2, hashes, 0, 5)
        held += keys.chunk_keys(scheduler._namespace, 1, 2, hashes, 0, 5)
        if not resumes_at_the_last:  # one rank lost the fourth chunk
            held.remove(keys.chunk_keys(scheduler._namespace, 1, 2, hashes, 3, 4)[0])
        for tail in tails.values():
            held += backend.window_probe.tail(tail)
        cluster.objects.setdefault(MASTER, {}).update(dict.fromkeys(held, b""))
        scheduler._lookup_starting("1")
        hit = backend.lookup(seq, "1")
        assert hit == (5 if resumes_at_the_last else 3) * CHUNK
        scheduler._lookup_results["1"] = (seq, hit)
        boundary = scheduler._swa_hit_cap(seq, hit)
        assert boundary == (4 if resumes_at_the_last else 2) * CHUNK
        store = cluster.stores[-1]
        before = len(store.calls)

        load = LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=boundary)
        if async_renew:  # never waits on this thread
            monkeypatch.setattr(scheduler._lookup_client, "_renew_now", None)
            with scheduler._lookup_client.backend_slot.take():
                goes_out = scheduler._ensure_lookup_pin(seq, "1", load) is True
                assert goes_out == resumes_at_the_last
            if not goes_out:
                scheduler_clock.now += 2.0
        wait_until(
            lambda: scheduler._ensure_lookup_pin(seq, "1", load) is True, "the renewal"
        )

        asked = [c[1] for c in store.calls[before:] if c[0] == "exists"]
        want = [keys.STORE_TAINT_KEY]
        for rank in range(2):
            want += keys.chunk_keys(scheduler._namespace, rank, 2, hashes, 0, 2)
        want += backend.window_probe.tail(tails[2])
        assert asked == ([] if resumes_at_the_last else [want])
        # What the lookup leased is remembered for its request only.
        assert backend.leased_beside("1") == {tails[4]}
        scheduler._clear_pending_load("1")
        assert not backend._leased_beside
    finally:
        scheduler.close()


@pytest.mark.parametrize(
    "scheduler_class, async_renew, hybrid",
    [
        (muse_swa.MuseSwaScheduler, False, True),
        (muse_swa.MuseSwaScheduler, True, True),
        (muse_swa.MuseSwaStateScheduler, False, True),
        (muse_swa.MuseSwaScheduler, False, False),
    ],
)
def test_a_loads_renewal_asks_for_its_window_tail_too(
    cluster, monkeypatch, scheduler_class, async_renew, hybrid
):
    """Every rank's first object of the tail at the load's boundary, in the RPC that
    renews the chunks, and the ring's image where the load has one. Without the
    hybrid layout there is no tail."""
    monkeypatch.setattr(muse_swa, "swa_hybrid_enabled", lambda _config: hybrid)
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", str(int(async_renew)))
    ring = scheduler_class is muse_swa.MuseSwaStateScheduler
    kvc = _config().kv_transfer_config  # 8-token chunks
    scheduler = scheduler_class(_muse(ring=ring, tp=2, kv_transfer_config=kvc))
    try:
        _bind(scheduler)
        seq = _seq(1, 40, num_tokens=40, cache_seed=-1)
        seq.offload_joint = SimpleNamespace(load_hash=123 if ring else -1)
        hashes = prompt_chunk_hashes(seq, CHUNK)
        namespace = scheduler._namespace
        want = [
            key
            for rank in range(2)
            for key in keys.chunk_keys(namespace, rank, 2, hashes, 1, 4)
        ]
        digest = hashes[3 * keys.DIGEST_BYTES : 4 * keys.DIGEST_BYTES]
        if hybrid:
            scheduler._swa_tails[digest] = 0.0
            want += [
                muse_swa.tail_keys(namespace, rank, 2, digest, 1)[0]
                for rank in range(2)
            ]
        if ring:
            want += [
                store_tier.state_key_prefixes(namespace, rank, 2, LAYOUT_ID)[0]
                + f"/{123:016x}"
                for rank in range(2)
            ]
        # Chunks 1-3: the boundary is token 32.
        load = LoadSpec(hbm_cached_tokens=CHUNK, lmcache_cached_tokens=4 * CHUNK)

        wait_until(lambda: scheduler._ensure_lookup_pin(seq, "1", load), "the renewal")

        asked = [c[1] for st in cluster.stores for c in st.calls if c[0] == "exists"]
        assert [rpc for rpc in asked if rpc[1:]] == [[keys.STORE_TAINT_KEY, *want]]
    finally:
        scheduler.close()
