# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_STORE_STATE_DROP_SUPERSEDED`: a request that resumed from a state
image and left a newer one removes the old image from the Mooncake Store. CPU
only: the Store fakes of `test_mooncake_store_offload`."""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_mooncake_store_state_tier import (  # noqa: F401  # fixtures
    _k3_config,
    aiter_arch,
    cluster,
    k3_worker,
)

from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3
from atom.model_engine import state_offload as state_offload_mod
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    PagedStateCheckpointSpec,
)
from atom.model_engine.state_offload import StateOffloadIndex


@pytest.fixture
def drop_on(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")


# --- index ---------------------------------------------------------------------


def test_a_landed_load_is_remembered_once_per_request(drop_on):
    index = StateOffloadIndex()
    index.note_stored(7)
    assert index.request_load("r1", 7)
    index.complete_load("r1")
    assert index.take_resumed_from("r1") == 7
    assert index.take_resumed_from("r1") == -1
    # A failed load resumed from nothing.
    index.note_stored(8)
    assert index.request_load("r2", 8)
    index.fail_load("r2")
    assert index.take_resumed_from("r2") == -1


def test_the_resumed_map_is_bounded(drop_on, monkeypatch):
    monkeypatch.setattr(state_offload_mod, "_RESUMED_FROM_CAP", 2)
    index = StateOffloadIndex()
    for i in range(4):
        index.note_stored(i)
        assert index.request_load(f"r{i}", i)
        index.complete_load(f"r{i}")
    assert index.take_resumed_from("r0") == -1  # the oldest went first
    assert index.take_resumed_from("r3") == 3


class _Connector:
    def __init__(self, carries=True):
        self.carries = carries
        self.removes = []

    def enqueue_state_removes(self, hashes):
        self.removes.append(list(hashes))
        return self.carries


def test_a_wanted_remove_leaves_the_index_and_is_published_once():
    index = StateOffloadIndex()
    index.note_stored(5)
    index.want_remove(5)
    index.want_remove(5)
    assert not index.could_serve(5)
    connector = _Connector()
    index.publish_removes(connector)
    index.publish_removes(connector)
    assert connector.removes == [[5]]
    assert index.stats()["removes_sent"] == 1


def test_a_connector_without_removes_drops_them():
    index = StateOffloadIndex()
    index.want_remove(5)
    index.publish_removes(object())
    index.publish_removes(_Connector())
    assert index.stats()["removes_sent"] == 0


# --- release (on_release) ------------------------------------------------------


def _shared(*hashes):
    return lambda h: h in hashes


def _resumed_from_tier(index, h=3, req_id="r1"):
    index.note_stored(h)
    assert index.request_load(req_id, h)
    index.complete_load(req_id)


def _published(index):
    connector = _Connector()
    index.publish_removes(connector)
    return connector.removes


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_STATE_DROP_SUPERSEDED", raising=False)
    index = StateOffloadIndex()
    _resumed_from_tier(index)
    # Off, a landed load is not even remembered.
    assert index.take_resumed_from("r1") == -1
    index.note_stored(9)
    index.on_release("r1", -1, (9,), _shared())
    assert index.could_serve(3) and _published(index) == []


def test_a_tier_resume_drops_the_old_image_once_the_newer_is_in_the_tier(
    drop_on,
):
    index = StateOffloadIndex()
    _resumed_from_tier(index)
    index.on_release("r1", -1, (9,), _shared())
    # The newer image is in HBM only: the old one stays the tier's fallback.
    assert index.could_serve(3) and _published(index) == []
    index.note_stored(9)
    assert not index.could_serve(3)
    assert _published(index) == [[3]]


def test_a_newer_image_already_in_the_tier_drops_the_old_one_at_once(drop_on):
    index = StateOffloadIndex()
    index.note_stored(4)
    index.note_stored(9)
    index.on_release("r1", 4, (4, 9), _shared())
    assert not index.could_serve(4) and index.could_serve(9)
    assert _published(index) == [[4]]


@pytest.mark.parametrize(
    "resumed, stored, shared",
    [
        (-1, (9,), ()),  # resumed from nothing
        (4, (), ()),  # left no newer image
        (4, (4,), ()),  # left only the image it resumed from
        (4, (9,), (4,)),  # a shared prefix HBM saw restored twice
    ],
)
def test_nothing_is_dropped_without_a_superseding_image(
    drop_on, resumed, stored, shared
):
    index = StateOffloadIndex()
    index.note_stored(4)
    index.note_stored(9)
    index.on_release("r1", resumed, stored, _shared(*shared))
    assert index.could_serve(4) and _published(index) == []


def test_the_superseded_map_is_bounded(drop_on, monkeypatch):
    monkeypatch.setattr(state_offload_mod, "_RESUMED_FROM_CAP", 2)
    index = StateOffloadIndex()
    for i in range(3):
        index.note_stored(i)
        index.on_release(f"r{i}", i, (100 + i,), _shared())
    index.note_stored(100)  # its entry was the oldest, trimmed
    index.note_stored(102)
    assert _published(index) == [[2]]


def test_a_coordinator_record_restored_twice_is_shared():
    c = PagedStateCheckpointCoordinator(
        BlockPool(9),
        PagedStateCheckpointSpec(10, 50, "drop-layout", image_bytes=25),
        enabled=True,
    )
    assert c.store.begin_store(101, src_slot=7) is not None
    c.complete_previous_batch()
    assert not c.restored_more_than_once(101)
    assert c.store.begin_restore(101, dst_slot=1) is not None
    assert not c.restored_more_than_once(101)
    assert c.store.begin_restore(101, dst_slot=2) is not None
    assert c.restored_more_than_once(101)
    assert not c.restored_more_than_once(202)  # not in HBM


# --- store -----------------------------------------------------------------------


def test_removes_ride_the_store_metadata_once(cluster):
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        assert not scheduler.has_pending_work()
        assert scheduler.enqueue_state_removes([11, 12])
        assert scheduler.has_pending_work()
        assert scheduler.build_connector_meta().state_removes == [11, 12]
        assert scheduler.build_connector_meta().state_removes == []
        # The class default stays empty: nothing is shared between instances.
        assert store_k3.MooncakeStoreStateScheduler._pending_state_removes == ()
    finally:
        scheduler.close()


def test_a_worker_removes_its_part_of_a_superseded_image(k3_worker):
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1]) and codec.put(2, [2, 3])
    worker._touch_states(SimpleNamespace(state_touches=[], state_removes=[1, 3]))
    worker._touch_executor.submit(lambda: None).result(timeout=5)
    removes = [call for call in store.calls if call[0] == "remove"]
    assert removes == [
        ("remove", codec.key(1), False),
        ("remove", codec.key(3), False),
    ]
    assert codec.key(1) not in store.objects and codec.key(2) in store.objects
    assert worker.state_images_removed == 1


def test_a_stage_without_state_removes_nothing():
    assert store_k3.NullStateCodec().remove_many([1, 2]) == 0


def test_a_remove_inside_the_store_keeps_the_client_open(k3_worker):
    from concurrent.futures import Future

    worker, _backend, _store = k3_worker()
    pending = Future()
    worker._remove_inflight = pending
    assert not worker._store_calls_done()
    pending.set_result(0)
    assert worker._store_calls_done()
