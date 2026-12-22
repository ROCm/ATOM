# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Store's state tier starts its loads early, both legs in one metadata.

`Scheduler._early_load_tier_prefixes` admits and parks a waiting request whose
lookup answered on any tick. Under the state tier a load is joint: the KV
leg and the state image at its boundary. The engine queues the image load at
admission and publishes it with the next metadata the KV leg rides, so the
workers' joint park holds the request until both legs report.

Ported from the P/D fork onto this tree's scheduler.
"""

from __future__ import annotations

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

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateScheduler,
)
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.sequence import SequenceStatus
from atom.model_engine.state_offload import StateOffloadIndex

aiter_arch = offload.aiter_arch
cluster = offload.cluster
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


def _tier_holds(cluster, tier, seq, *, chunks, image_at):
    """The Store holds `seq`'s first `chunks` KV chunks and the state image at
    token `image_at`; returns that image's prefix hash."""
    hashes = prompt_chunk_hashes(seq, CHUNK)
    objects = cluster.objects.setdefault(offload.MASTER, {})
    for key in keys.chunk_keys(tier._namespace, 0, 1, hashes, 0, chunks):
        objects[key] = bytes(offload.CHUNK_BYTES)
    blocks = image_at // BLOCK
    chain = chained_block_hashes(seq.token_ids, BLOCK, 0, blocks, seq.cache_seed)
    return chain[blocks - 1]


def test_the_store_state_tier_starts_its_loads_early(cluster, monkeypatch):
    from atom.kv_transfer.disaggregation.multi import multi_connector

    tier = MooncakeStoreStateScheduler(state_tier._k3_config())
    try:
        assert tier.supports_early_load
        assert not tier._supports_early_block_release
        # The renewal before a joint load stays synchronous: both legs leave
        # in the build that admits them.
        assert not tier.supports_async_renew and not tier._async_renew
        pd = SimpleNamespace(
            is_offload=False, is_producer=True, cancels_undispatched_loads=False
        )
        monkeypatch.setattr(
            multi_connector, "_build_subconnectors", lambda config, role: [pd, tier]
        )
        multi = multi_connector.MultiConnectorScheduler(SimpleNamespace())
        assert multi.supports_early_load  # a P/D producer beside the tier
    finally:
        tier.close()


def test_the_engine_reads_early_loads_off_the_state_tiers_class():
    """`KVConnectorFactory.loads_early` decides from the config alone, so the
    engine and its workers agree before either builds a connector."""
    assert KVConnectorFactory.loads_early(state_tier._k3_config())


def test_an_early_joint_load_ships_its_kv_and_state_legs_in_one_metadata(
    cluster, state_engine
):
    engine, tier, index = state_engine.engine, state_engine.tier, state_engine.index
    seq = stateful_seq(list(range(PROMPT)))
    h = _tier_holds(cluster, tier, seq, chunks=5, image_at=5 * CHUNK)
    index.note_stored(h)
    engine.add(seq)
    offload._await_store_lookup(tier, seq)

    assert engine._early_load_tier_prefixes() == 1
    # Parked on any tick, where it waits: the KV up to the image's boundary,
    # and the image.
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert seq in engine.waiting
    assert seq.offload_joint.boundary_tokens == 5 * CHUNK
    assert seq.offload_joint.load_hash == h
    # The next metadata carries both legs: a batch's and the idle dispatch's
    # alike publish the state loads right before they build it.
    engine._publish_state_loads()
    meta = tier.build_connector_meta()
    [kv] = [r for r in meta.requests if r.load_spec is not None]
    assert kv.req_id == seq.id
    assert int(kv.load_spec.lmcache_cached_tokens) == 5 * CHUNK
    assert [(rid, int(hh)) for rid, hh, _group in meta.state_loads] == [(seq.id, h)]


def test_an_early_joint_load_without_its_image_is_not_parked(cluster, state_engine):
    """No image at any boundary the KV reaches: a stateful request cannot
    resume from the KV alone, so the early admission is taken back (the
    request waits for its turn) and no KV leg leaves without its state."""
    engine, tier = state_engine.engine, state_engine.tier
    seq = stateful_seq(list(range(PROMPT)))
    _tier_holds(cluster, tier, seq, chunks=5, image_at=5 * CHUNK)
    engine.add(seq)
    offload._await_store_lookup(tier, seq)

    engine._early_load_tier_prefixes()
    assert seq.status == SequenceStatus.WAITING
    assert seq.id in engine._early_load.settled  # not tried again
    assert not seq.block_table  # nothing kept allocated
    assert seq.offload_joint.load_hash == -1
    engine._publish_state_loads()
    meta = tier.build_connector_meta()
    assert not [r for r in meta.requests if r.load_spec is not None]
    assert not meta.state_loads
