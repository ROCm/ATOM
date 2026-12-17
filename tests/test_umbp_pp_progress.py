# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Pipeline progress under raw PAGE units in UMBP's part.

Every PP stage reports how far its device has got for its own part of a
slot, and UMBP reads or fills a slot from outside once the slowest part has
caught up with the stamp of the update. The head stamps what it decided while
building batch P; a downstream stage may not have issued the batches before
it, whose copies read and write the raw units that update releases. With the
fence (`fences_pipeline_progress`) each stage reports at most the stamp the
head flushed with the newest batch it has issued
(`ScheduledBatch.pool_progress_stamp`), so nothing the head decided in pass P
takes effect outside before every stage has issued batch P, however deep the
pipeline. Without it, a stage two batches behind already makes a slot
fillable that a batch it has not issued still reads.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import Mock

import pytest
from test_umbp_fabric_lifecycle import FakeEvent
from test_umbp_l1_pool import FakeL1, make_pool

from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.pool import UmbpPoolMemory


class PartsL1(FakeL1):
    """`FakeL1` with the native service's multipart commit: a slot has landed
    when its slowest part has."""

    parts = 2

    def commit(self, pool_id, committed, part=0, timeout_ms=None):
        pool = self.pools[pool_id]
        done = pool.setdefault("parts", [0] * self.parts)
        done[part] = max(done[part], committed)
        pool["committed"] = max(pool["committed"], min(done))


@pytest.fixture
def stages(monkeypatch):
    """The two PP stages' pool memories, each reporting to the model through
    its watcher thread; every device event has completed."""
    import torch

    event = FakeEvent()
    event.set()
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    monkeypatch.setattr(
        umbp_pool, "_load_native_l1_helpers", lambda: (lambda *_, **__: Mock(), None)
    )
    model = PartsL1()
    made = []

    def make(part):
        client = Mock()
        reported = threading.Event()

        def commit(pool_id, stamp, timeout_ms=None, part=part):
            model.commit("head", stamp, part=part)
            reported.set()

        client.commit.side_effect = commit
        memory = UmbpPoolMemory(
            client, "head", "group", 1.0, transport="fabric", part=part, num_parts=2
        )
        memory._mapped_base = 0x1000
        memory.reported = reported
        made.append(memory)
        return memory

    yield model, make
    for memory in made:
        memory._stopping.set()
        memory._wake.set()
        if memory._watcher is not None:
            memory._watcher.join(timeout=2)


def issue(memory, cap):
    """A stage issues a batch: its event is recorded after the batch's
    writes, and the report reaches UMBP once the event has completed."""
    memory.reported.clear()
    stamp = memory.writes_issued() if cap is None else memory.writes_issued(cap=cap)
    assert memory.reported.wait(2), "the stage never reported"
    return stamp


def scenario(model, make, *, fenced):
    """Pass 1 reserves an image's units (its store rides batch 1), pass 2
    releases them (a restore riding batch 1 read them, and the image went).
    Stage 0 keeps up; stage 1 is two batches behind and issues batch 0 only.
    Returns the released units and the head pool."""
    head = make_pool(model, "head", 6, raw_units=True, parts=2)
    stage0, stage1 = make(0), make(1)
    stamps = []
    # Pass 0: an ordinary batch.
    head.flush()
    stamps.append(head.owner_progress_stamp)
    # Pass 1: the store's units.
    units = head.reserve_units(2, ("state-checkpoint", 0))
    head.flush()
    stamps.append(head.owner_progress_stamp)
    time.sleep(0.001)
    # Pass 2: the units go back.
    head.release_units(units, ("state-checkpoint", 0))
    head.flush()
    released = head.owner_progress_stamp
    stamps.append(released)
    time.sleep(0.001)
    cap = (lambda k: stamps[k]) if fenced else (lambda k: None)
    for k in range(3):
        issue(stage0, cap(k))
    issue(stage1, cap(0))
    return units, head, (stage0, stage1), cap


@pytest.mark.parametrize("fenced", [False, True], ids=["today", "fenced"])
def test_a_lagging_stage_never_makes_a_unit_fillable_early(stages, fenced):
    model, make = stages
    units, _head, (_, stage1), cap = scenario(model, make, fenced=fenced)
    pool = "head"
    # Stage 1 has not issued batch 1, whose copy writes these units: a fetch
    # into them now would be overwritten by that copy, or race a restore.
    early = [model._fillable(pool, unit) for unit in units]
    assert all(early) is not fenced
    issue(stage1, cap(1))
    assert [model._fillable(pool, unit) for unit in units] == early
    issue(stage1, cap(2))
    assert all(model._fillable(pool, unit) for unit in units)


def test_a_part_reports_its_newest_cap_and_keeps_to_it(stages):
    model, make = stages
    make_pool(model, "head", 4, raw_units=True, parts=2)
    stage = make(0)
    now = time.monotonic_ns()
    assert issue(stage, None) >= now  # no fence yet: the device's own time
    assert not stage.caps_progress
    assert issue(stage, 123) == 123
    assert stage.caps_progress
    # A forward without a stamp (a dummy run) keeps to the last one.
    assert issue(stage, None) == 123
    assert issue(stage, 456) == 456


@pytest.mark.parametrize("fenced", [False, True], ids=["kv-only", "raw-units"])
def test_the_scheduler_stamps_a_batch_only_where_the_pool_fences(
    monkeypatch, seq_factory, fenced
):
    """`Scheduler.schedule` copies the pool's flush stamp onto the batch it
    returns; a pool without raw units under PP leaves batches as they were."""
    from conftest import MockConfig

    from atom.model_engine import block_manager as bm_module
    from atom.model_engine.scheduler import Scheduler

    model = FakeL1()

    def make(config, num_blocks, *, on_evict=None, on_remap=None, **_):
        return make_pool(
            model,
            "stamp",
            num_blocks,
            on_evict=on_evict,
            on_remap=on_remap,
            raw_units=fenced,
            parts=2,
        )

    monkeypatch.setattr(bm_module, "make_block_pool", make)
    scheduler = Scheduler(
        MockConfig(
            num_kvcache_blocks=16, kv_cache_block_size=4, enable_prefix_caching=True
        )
    )
    scheduler.add(seq_factory(list(range(10))))
    batch, _ = scheduler.schedule()
    kv = scheduler.block_manager.kv
    if fenced:
        # Every Apply of the pass is covered by it, none yet in this one.
        assert batch.pool_progress_stamp == kv.owner_progress_stamp
        assert "pool_progress_stamp" in vars(batch)
    else:
        assert batch.pool_progress_stamp is None
        assert "pool_progress_stamp" not in vars(batch)
