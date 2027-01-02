# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A joint load on the Mooncake Store's state tier: its KV leg and its state
image leave the engine in one metadata, whatever builds it, also when the load
starts early (ATOM_STORE_STATE_EARLY_LOAD)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as offload
import test_mooncake_store_state_tier as state_tier
from test_state_checkpoint import (
    PAGED_COPY_RUNTIME,
    ckpt_config,
    make_scheduler,
    stateful_seq,
)

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.kv_transfer.offload._offload_common import ProducerFence
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import KimiK3OffloadConnector
from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import (
    StateOffloadTier,
    _JointPark,
)
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateScheduler,
)
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.scheduler import ScheduledBatchOutput
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.model_engine.state_offload import StateOffloadIndex
from atom.sampling_params import SamplingParams

aiter_arch = offload.aiter_arch
cluster = offload.cluster
scheduler_clock = offload.scheduler_clock
CHUNK, BLOCK = offload.CHUNK, offload.BLOCK
PROMPT = 48


@pytest.fixture
def state_engine(cluster):
    """The engine with paged state checkpoints, over the Store's state tier."""
    engine = make_scheduler(
        ckpt_config(
            num_kvcache_blocks=160,
            pool_entries={"state": 8},
            offload_min_load_tokens=0,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    manager = engine.block_manager
    # What an engine configured for the Store's state tier resolves at start.
    manager._joint_chunk_tokens = CHUNK
    index = StateOffloadIndex(verified_for_s=3600.0)
    manager.state_offload = index
    manager.paged_state_checkpoints.attach_offload(index)
    tier = MooncakeStoreStateScheduler(state_tier._k3_config())
    tier._min_load_tokens = 0
    tier.bind_block_manager(manager)
    engine.kv_connector = tier
    yield SimpleNamespace(engine=engine, tier=tier, index=index)
    tier.close()


def _tier_holds(cluster, tier, seq, *, chunks):
    """The Store holds `seq`'s first `chunks` KV chunks; returns the prefix
    hash of the state image at their end."""
    hashes = prompt_chunk_hashes(seq, CHUNK)
    objects = cluster.objects.setdefault(offload.MASTER, {})
    for key in keys.chunk_keys(tier._namespace, 0, 1, hashes, 0, chunks):
        objects[key] = bytes(offload.CHUNK_BYTES)
    blocks = chunks * CHUNK // BLOCK
    chain = chained_block_hashes(seq.token_ids, BLOCK, 0, blocks, seq.cache_seed)
    return chain[blocks - 1]


def _park_joint_load(cluster, state_engine, monkeypatch, *, image_in_store=True):
    """Admit a request with a joint load on a tick that builds no metadata: the
    rank yields its decode to a peer's prefill, so `schedule` returns None."""
    engine, tier = state_engine.engine, state_engine.tier
    seq = stateful_seq(list(range(PROMPT)))
    h = _tier_holds(cluster, tier, seq, chunks=5)
    if image_in_store:
        for key in tier._lookup_client.backend.image_probe.image_keys(h):
            cluster.objects[offload.MASTER][key] = b"image"
    state_engine.index.note_stored(h)
    engine.add(seq)
    offload._await_store_lookup(tier, seq)
    monkeypatch.setattr(
        engine, "_should_yield_decode_to_group_prefill", lambda _decision: True
    )
    assert engine.schedule() is None
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert seq.offload_joint.load_hash == h
    return seq, h


def test_a_build_without_a_publish_ships_both_legs(
    cluster, state_engine, monkeypatch, scheduler_clock
):
    """A drain (`dispatch_new=False`) builds without publishing the state loads
    first. Its KV leg alone would resume the request before the image landed."""
    engine, tier = state_engine.engine, state_engine.tier
    seq, h = _park_joint_load(cluster, state_engine, monkeypatch)
    asked = state_tier._exists_calls(cluster)
    monkeypatch.setattr(tier._lookup_client, "renew_images", None)  # never called

    meta = tier.build_connector_meta()

    [kv] = [r for r in meta.requests if r.load_spec is not None]
    assert kv.req_id == seq.id
    assert int(kv.load_spec.lmcache_cached_tokens) == 5 * CHUNK
    assert [(rid, int(hh)) for rid, hh, _slot in meta.state_loads] == [(seq.id, h)]
    # The hit is as fresh as its lookup, which leased the image too: the KV leg
    # asks for nothing again, and its image is not renewed apart, as one loaded
    # without KV is.
    assert state_tier._exists_calls(cluster) == asked
    # Handed over once: neither a publish nor the next build repeats it.
    engine._publish_state_loads()
    assert tier.build_connector_meta().state_loads == []


def test_a_fresh_hit_is_renewed_when_its_lookup_did_not_find_its_image(
    cluster, state_engine, monkeypatch, scheduler_clock
):
    tier = state_engine.tier
    seq, h = _park_joint_load(cluster, state_engine, monkeypatch, image_in_store=False)
    asked = state_tier._exists_calls(cluster)

    tier.build_connector_meta()

    [renewal] = state_tier._exists_calls(cluster)[len(asked) :]
    want = keys.chunk_keys(tier._namespace, 0, 1, prompt_chunk_hashes(seq, CHUNK), 0, 5)
    want += tier._lookup_client.backend.image_probe.image_keys(h)
    assert [key for key in renewal if key != keys.STORE_TAINT_KEY] == want


def test_a_build_leaves_other_state_loads_for_the_publish(
    cluster, state_engine, monkeypatch
):
    """A queued state load whose KV leg is not in the metadata stays queued, also
    when a save of its request is."""
    engine, tier = state_engine.engine, state_engine.tier
    seq, _h = _park_joint_load(cluster, state_engine, monkeypatch)
    other, h = stateful_seq(list(range(PROMPT))), 0x123
    state_engine.index.note_stored(h)
    assert engine.block_manager._attach_state_slots(other, h)
    other.block_table, other.num_cached_tokens = [*range(100, 112)], PROMPT
    tier.update_state_after_alloc(other)

    meta = tier.build_connector_meta()

    assert [r.req_id for r in meta.requests if r.load_spec is None] == [other.id]
    assert [rid for rid, _h, _slot in meta.state_loads] == [seq.id]
    assert engine.block_manager.take_state_loads() == [(other.id, h, other.state_slot)]


@pytest.mark.parametrize("switch", ["1", None])
def test_the_switch_reads_alike_on_the_config_and_the_connector(
    cluster, monkeypatch, switch
):
    """The engine decides on its load wait from the config, before it has a
    connector; the scheduler asks the connector."""
    if switch is None:
        monkeypatch.delenv("ATOM_STORE_STATE_EARLY_LOAD", raising=False)
    else:
        monkeypatch.setenv("ATOM_STORE_STATE_EARLY_LOAD", switch)
    config = state_tier._k3_config()
    tier = MooncakeStoreStateScheduler(config)
    try:
        assert KVConnectorFactory.loads_early(config) is bool(switch)
        assert tier.supports_early_load is bool(switch)
    finally:
        tier.close()


@pytest.mark.parametrize("image", [True, False])
def test_an_early_load_takes_both_legs_or_none(
    cluster, state_engine, monkeypatch, image
):
    """Without its image a stateful request cannot resume from the KV alone: the
    early admission is taken back and nothing leaves."""
    monkeypatch.setenv("ATOM_STORE_STATE_EARLY_LOAD", "1")
    engine, tier = state_engine.engine, state_engine.tier
    seq = stateful_seq(list(range(PROMPT)))
    h = _tier_holds(cluster, tier, seq, chunks=5)
    if image:
        state_engine.index.note_stored(h)
    engine.add(seq)
    offload._await_store_lookup(tier, seq)

    parked = engine._early_load_tier_prefixes()

    engine._publish_state_loads()
    meta = tier.build_connector_meta()
    kv_legs = [r.req_id for r in meta.requests if r.load_spec is not None]
    state_legs = [(rid, int(hh)) for rid, hh, _slot in meta.state_loads]
    assert seq in engine.waiting
    if image:
        assert parked == 1 and seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        assert kv_legs == [seq.id] and state_legs == [(seq.id, h)]
    else:
        assert seq.status == SequenceStatus.WAITING and not seq.block_table
        assert kv_legs == [] and state_legs == []


def _report_saves(engine, meta) -> None:
    """The workers stored every KV range `meta` had them save."""
    completions = {
        report(request.save_operation)
        for request in meta.requests
        if request.save_operation is not None
        for report in (offload._store, offload._quiescent)
    }
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(connector_completions=completions)
    )


def _run_first_turn(state_engine):
    """A conversation's first turn, to its end: HBM holds its KV, which nobody
    uses, and its prompt-end image. Returns that image's record."""
    engine, tier = state_engine.engine, state_engine.tier
    turn = Sequence(
        list(range(PROMPT)),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=1),
        has_per_req_cache=True,
    )
    engine.add(turn)
    offload._await_store_lookup(tier, turn)
    while not turn.is_finished:
        batch, scheduled = engine.schedule()
        engine.postprocess(
            list(scheduled.values()),
            ScheduledBatchOutput(
                req_ids=[turn.id],
                token_ids=[(7,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch,
        )
        _report_saves(engine, batch.connector_meta_output)
    assert engine.schedule() is None  # settles the last batch's image copies
    _report_saves(engine, tier.build_connector_meta())
    assert not turn.block_table
    [image] = engine.block_manager.paged_state_checkpoints.store.records.values()
    return image


def test_a_turn_whose_state_hbm_holds_is_admitted_once(
    cluster, state_engine, monkeypatch
):
    """The Store has the next turn's KV, but HBM has the image it resumes from:
    there is nothing to load. An early admission taken back would count that
    image as restored by two requests, a shared prefix, and ask the Store twice."""
    monkeypatch.setenv("ATOM_STORE_STATE_EARLY_LOAD", "1")
    engine, tier = state_engine.engine, state_engine.tier
    image = _run_first_turn(state_engine)
    used = []
    monkeypatch.setattr(state_engine.index, "on_restore", used.append)
    turn = stateful_seq(list(range(PROMPT + 2 * CHUNK)))
    assert _tier_holds(cluster, tier, turn, chunks=5) == image.prefix_hash
    engine.add(turn)
    offload._await_store_lookup(tier, turn)
    asked = state_tier._exists_calls(cluster)

    _, scheduled = engine.schedule()  # its early pass, then its admission pass

    assert turn.id in scheduled and turn.num_cached_tokens == 5 * CHUNK
    assert image.restores == 1 and used == [image.prefix_hash]
    assert state_tier._exists_calls(cluster) == asked
    assert engine._early_load.skips["no_joint_load"] == 1


@pytest.mark.parametrize("evicted", ["image", "kv"])
def test_an_early_load_brings_what_hbm_lost_of_the_last_turn(
    cluster, state_engine, monkeypatch, evicted
):
    """Either leg alone is a load: the image, or the KV below an image HBM has."""
    monkeypatch.setenv("ATOM_STORE_STATE_EARLY_LOAD", "1")
    engine, tier = state_engine.engine, state_engine.tier
    manager = engine.block_manager
    h = _run_first_turn(state_engine).prefix_hash
    turn = stateful_seq(list(range(PROMPT + 2 * CHUNK)))
    assert _tier_holds(cluster, tier, turn, chunks=5) == h
    if evicted == "image":
        manager.paged_state_checkpoints.unindex(h)
        state_engine.index.note_stored(h)
    else:
        second = chained_block_hashes(turn.token_ids, BLOCK, 0, 2, turn.cache_seed)[1]
        manager.kv.allocate(manager.kv.lookup(second))  # for another request
    engine.add(turn)
    offload._await_store_lookup(tier, turn)

    assert engine._early_load_tier_prefixes() == 1

    assert turn.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    engine._publish_state_loads()
    meta = tier.build_connector_meta()
    kv_ends = [
        int(r.load_spec.lmcache_cached_tokens)
        for r in meta.requests
        if r.load_spec is not None
    ]
    state_legs = [(rid, int(hh)) for rid, hh, _slot in meta.state_loads]
    if evicted == "image":
        assert (kv_ends, state_legs) == ([], [(turn.id, h)])
    else:
        assert (kv_ends, state_legs) == ([5 * CHUNK], [])


def test_a_state_load_rings_the_doorbell_once_it_has_reported(monkeypatch):
    """A joint load ends with its last leg: an engine that holds its step for it
    must wake for the state leg too."""
    seen = []
    tier = StateOffloadTier(SimpleNamespace(get=lambda *_a, **_k: True, close=list))
    monkeypatch.setattr(
        progress_doorbell, "ring", lambda: seen.append(tier.get_finished())
    )
    tier.submit_load("7", 123, 0, SimpleNamespace(synchronize=lambda: None))
    tier.shutdown()
    assert seen == [({"7"}, set())]


@pytest.mark.parametrize("has_tier", [True, False])
def test_a_state_load_no_job_runs_for_rings_too(monkeypatch, has_tier):
    """A refused submit, or no tier to submit to, ends the load on the spot."""
    worker = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    worker._do_load, worker._source_read_window_s = True, 60.0
    worker.producer_fence, worker._joint_park = ProducerFence(), _JointPark()

    def refuse(*_args, **_kwargs):
        raise RuntimeError("can't start new thread")

    worker._state_tier = SimpleNamespace(submit_load=refuse) if has_tier else None
    meta = state_tier._state_meta(time.monotonic(), loads=[("7", 123, 0)])
    worker._arm_joint_loads(meta)
    failed_at_ring = []
    monkeypatch.setattr(
        progress_doorbell,
        "ring",
        lambda: failed_at_ring.append(set(worker._joint_park._ready_failed)),
    )
    worker._start_state_loads(meta)
    assert failed_at_ring == [{"7"}]
