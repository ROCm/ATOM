# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The UMBP Kimi-K3 schedulers' state face, on CPU.

The engine drives the KDA state tier through the scheduler connector: it
enqueues the loads, stores and touches it decided, drains the reports the
workers' state channels carry (ANDed over the PP stages by the head), and
under ``multi`` finds the one sub that hosts the tier by `has_state_tier`.
The lazy K3 scheduler keeps the lazy policy's demotions: a channel the state
face does not own still reaches them.
"""

from __future__ import annotations

import array
from types import SimpleNamespace

import pytest
from kv_store_test_support import engine_config, install_fake_aiter
from test_umbp_store_k3_e2e import _multi, _Producer
from test_umbp_store_offload import ADDRESS

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
    LoadOperationId,
    StateStoreOperationId,
    StateTouchId,
)
from atom.kv_transfer.offload._offload_common import max_pending_saves
from atom.kv_transfer.offload.chunked_scheduler import DENSE_PAGE_STORE_CHANNEL
from atom.kv_transfer.offload.hybrid.kimi_k3.state_face import (
    STATE_INDEX_CHANNEL,
    STATE_LOAD_DISPOSITION_CHANNEL,
    STATE_SOURCE_CHANNEL,
    STATE_TOUCH_CHANNEL,
    STATE_TOUCH_REFRESH_CHANNEL,
)
from atom.kv_transfer.offload.umbp_store.scheduler import make_umbp_store_scheduler
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence
from atom.utils import envs

BLOCK = 4
STEP = 2 * BLOCK


@pytest.fixture(autouse=True)
def _aiter(monkeypatch):
    install_fake_aiter(monkeypatch)
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)


def _config(policy="lazy", *, pp=8, model="kimi_linear"):
    config = engine_config(
        "umbp_store",
        {
            "umbp_store.address": ADDRESS,
            "umbp_store.chunk_tokens": BLOCK,
            "umbp_store.save_policy": policy,
            "umbp_store.lookup_threads": 0,
        },
        pp=pp,
        layers=93,
        max_num_batched_tokens=STEP,
    )
    config.hf_config.model_type = model
    return config


@pytest.fixture
def sched():
    built = make_umbp_store_scheduler(_config())
    yield built
    built.close()


def test_the_state_channels_land_in_the_engines_drains(sched):
    stored, failed = StateStoreOperationId(1, 1), StateStoreOperationId(2, 1)
    touch = StateTouchId(3, 0)
    for completion, handled in (
        (ConnectorCompletion(STATE_SOURCE_CHANNEL, stored, True), True),
        (ConnectorCompletion(STATE_INDEX_CHANNEL, stored, True), True),
        (ConnectorCompletion(STATE_INDEX_CHANNEL, failed, False), True),
        (ConnectorCompletion(STATE_TOUCH_CHANNEL, touch, False), None),
        (ConnectorCompletion(STATE_TOUCH_REFRESH_CHANNEL, touch, False), None),
        (
            ConnectorCompletion(
                STATE_LOAD_DISPOSITION_CHANNEL, LoadOperationId("r1", 0), True
            ),
            True,
        ),
        (
            ConnectorCompletion(
                STATE_LOAD_DISPOSITION_CHANNEL, LoadOperationId("r2", 0), False
            ),
            True,
        ),
    ):
        assert sched.connector_completion(completion) is handled
    assert sched.take_state_source_releases() == {stored}
    assert sched.take_state_reports() == ({stored}, {failed})
    assert sched.take_state_touch_verdicts() == {3: False}
    assert sched.take_state_load_survived() == {"r1"}
    assert sched.get_statistics()["state_touches_unrefreshed"] == 1
    # Drained once.
    assert sched.take_state_reports() == (set(), set())


def test_the_queues_ride_the_next_metadata_once(sched):
    sched.bind_block_manager(
        SimpleNamespace(kv=BlockPool(64), enable_prefix_caching=True, hash_block_size=4)
    )
    op = StateStoreOperationId(9, 1)
    assert sched.enqueue_state_loads([("r", 9, 1)])
    assert sched.enqueue_state_stores([(op, (2,))])
    assert sched.enqueue_state_touches([9])
    assert sched.has_pending_work()
    meta = sched.build_connector_meta()
    assert meta.state_loads == [("r", 9, 1)] and meta.state_stores == [(op, (2,))]
    assert [t.prefix_hash for t in meta.state_touches] == [9]
    meta = sched.build_connector_meta()
    assert (meta.state_loads, meta.state_stores, meta.state_touches) == ([], [], [])


def test_multi_routes_the_state_face_to_the_k3_sub(sched):
    multi = _multi(_Producer(), sched)
    assert multi._state_tier_sub() is sched
    op = StateStoreOperationId(5, 1)
    assert multi.enqueue_state_stores([(op, (1,))])
    assert sched._pending_state_stores == [(op, (1,))]
    sched.connector_completion(ConnectorCompletion(STATE_INDEX_CHANNEL, op, True))
    assert multi.take_state_reports() == ({op}, set())
    assert multi.save_abandon_timeout_s() == 300.0
    # The engine's cap on image stores in flight comes off the K3 sub, scaled
    # with the eight stages.
    engine = SimpleNamespace(kv_connector=multi)
    expected = max_pending_saves({}, envs.OFFLOAD_COPY_WORKERS, pp_size=8)
    assert Scheduler._state_store_pending_cap(engine) == expected
    assert sched.max_pending_saves == expected


def test_only_the_k3_schedulers_host_the_tier():
    dense = make_umbp_store_scheduler(_config(model="llama"))
    eager = make_umbp_store_scheduler(_config("eager"))
    try:
        assert not getattr(dense, "has_state_tier", False)
        assert eager.has_state_tier
        assert _multi(_Producer(), dense)._state_tier_sub() is None
    finally:
        dense.close()
        eager.close()


def _hold(pool, seq):
    """`seq`'s prompt blocks as a finished prefill leaves them, published."""
    parent = seq.cache_seed
    for i in range(seq.num_prompt_tokens // BLOCK):
        tokens = array.array("i", seq.token_ids[i * BLOCK : (i + 1) * BLOCK])
        parent = hash((parent, tuple(tokens)))
        block_id = pool.pop()
        pool.allocate(block_id)
        pool.publish(block_id, parent, tokens)
        seq.block_table.append(block_id)
    seq.num_hashed_tokens = len(seq.block_table) * BLOCK


def test_a_demotion_report_still_reaches_the_lazy_policy(sched):
    pool = BlockPool(300, cache_policy="slru")
    sched.bind_block_manager(
        SimpleNamespace(kv=pool, enable_prefix_caching=True, hash_block_size=BLOCK)
    )
    seq = Sequence(list(range(2 * BLOCK)), BLOCK)
    _hold(pool, seq)
    filler = Sequence([10_000 + i for i in range((300 - 2 - 4) * BLOCK)], BLOCK)
    _hold(pool, filler)
    cold = list(seq.block_table)
    sched.request_finished(seq)
    for block_id in reversed(seq.block_table):
        pool.free(block_id)
    del seq.block_table[:]
    (req,) = sched.build_connector_meta().requests
    op = req.save_operation
    assert op in sched._demotions
    out = sched.process_completions(
        KVConnectorOutput(
            finished_saving={op},
            connector_completions={
                ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, op, True)
            },
        )
    )
    assert not sched._demotions
    assert all(sched._block_keys[b][2] for b in cold)
    assert out.connector_completions == set()


def _k3_block_manager(entries):
    """A BlockManager with a PP checkpoint store of `entries` images, hosting
    the state tier for a lazy UMBP K3 engine."""
    from conftest import MockConfig

    from atom.model_engine.block_manager import BlockManager
    from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
    from atom.model_engine.state_runtime import StateRuntime, StateTransfer

    spec = PagedStateCheckpointSpec(32, 32, "store", image_bytes=25)
    spec = spec.for_pipeline("pp2-joint:store", 1, 40)
    config = MockConfig(
        enable_prefix_caching=True,
        num_kvcache_blocks=64,
        kv_cache_block_size=BLOCK,
        hf_config=SimpleNamespace(model_type="kimi_linear", architectures=[]),
        kv_transfer_config=_config().kv_transfer_config,
        pool_entries={"state": 4, "state_checkpoint": entries},
        pool_entries_per_req={"state": 1},
    )
    return BlockManager(
        config,
        state_runtime=StateRuntime(
            transfer=StateTransfer.copy(spec.layout_id), checkpoint_spec=spec
        ),
    )


def test_cold_images_are_leased_only_while_the_checkpoint_store_is_short(
    monkeypatch,
):
    monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", "1")
    sched = make_umbp_store_scheduler(_config())
    bm = _k3_block_manager(entries=4)
    sched.bind_block_manager(bm)
    store = bm.paged_state_checkpoints.store

    def keep(h):
        assert store.begin_store(h, src_slot=0) is not None
        store.complete_inflight()

    try:
        assert sched.max_pending_saves == 1  # T2 below two free entries
        keep(11)
        assert sched.build_connector_meta().state_stores == []
        keep(12)
        keep(13)
        # One free entry: the coldest image the tier lacks is leased.
        [(op, _units)] = sched.build_connector_meta().state_stores
        assert op.prefix_hash == 11 and sched.state_leases_cold == 1
        # At the bound until it reports; then the next coldest, past the
        # image the tier now holds.
        assert sched.build_connector_meta().state_stores == []
        bm.release_state_store_source(op)
        bm.settle_state_store(op, ok=True)
        [(op, _units)] = sched.build_connector_meta().state_stores
        assert op.prefix_hash == 12
    finally:
        sched.close()


def test_the_state_face_counts_what_it_handed_the_workers(monkeypatch):
    monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", "1")
    sched = make_umbp_store_scheduler(_config())
    eager = make_umbp_store_scheduler(_config("eager"))
    bm = _k3_block_manager(entries=2)
    sched.bind_block_manager(bm)
    store = bm.paged_state_checkpoints.store
    try:
        assert store.begin_store(11, src_slot=0) is not None
        store.complete_inflight()
        sched.enqueue_state_loads([("r", 11, 0)])
        sched.enqueue_state_touches([11])
        sched.build_connector_meta()  # and leases 11 out of the short store
        stats = sched.get_statistics()
        assert stats["umbp_state_store_cap"] == 1
        assert (
            stats["umbp_state_stores_sent"],
            stats["umbp_state_loads_sent"],
            stats["umbp_state_touches_sent"],
        ) == (1, 1, 1)
        assert stats["umbp_state_leases_cold"] == 1
        assert stats["umbp_state_leases_with_kv"] == 0
        assert "umbp_state_leases_cold" not in eager.get_statistics()
        assert eager.get_statistics()["umbp_state_stores_sent"] == 0
    finally:
        sched.close()
        eager.close()
