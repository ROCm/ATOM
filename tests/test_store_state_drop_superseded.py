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
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.state_offload import StateOffloadIndex

# --- index ---------------------------------------------------------------------


def test_a_landed_load_is_remembered_once_per_request():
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


def test_the_resumed_map_is_bounded(monkeypatch):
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


# --- block manager --------------------------------------------------------------


class _Checkpoints:
    def __init__(self, shared=()):
        self.shared = set(shared)

    def restored_more_than_once(self, h):
        return h in self.shared


def _manager(shared=()):
    manager = object.__new__(BlockManager)
    manager.state_offload = StateOffloadIndex()
    manager.paged_state_checkpoints = _Checkpoints(shared)
    return manager


def _seq(req_id="r1"):
    return SimpleNamespace(id=req_id)


@pytest.fixture
def drop_on(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "1")


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_STATE_DROP_SUPERSEDED", raising=False)
    manager = _manager()
    index = manager.state_offload
    index.note_stored(3)
    assert index.request_load("r1", 3)
    index.complete_load("r1")
    manager._drop_superseded_tier_image(_seq(), -1, (9,))
    assert index.could_serve(3)


def test_a_tier_resume_with_a_newer_image_drops_the_old_one(drop_on):
    manager = _manager()
    index = manager.state_offload
    index.note_stored(3)
    assert index.request_load("r1", 3)
    index.complete_load("r1")
    manager._drop_superseded_tier_image(_seq(), -1, (9,))
    assert not index.could_serve(3)
    connector = _Connector()
    index.publish_removes(connector)
    assert connector.removes == [[3]]


def test_an_hbm_resume_with_a_newer_image_drops_the_old_one(drop_on):
    manager = _manager()
    manager.state_offload.note_stored(4)
    manager._drop_superseded_tier_image(_seq(), 4, (4, 9))
    assert not manager.state_offload.could_serve(4)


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
    manager = _manager(shared)
    manager.state_offload.note_stored(4)
    manager._drop_superseded_tier_image(_seq(), resumed, stored)
    assert manager.state_offload.could_serve(4)
    connector = _Connector()
    manager.state_offload.publish_removes(connector)
    assert connector.removes == []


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
