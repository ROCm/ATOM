# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KDA state tier's two halves as mixins (`hybrid/kimi_k3/state_face.py`).

What the extraction from the LMCache ``kimi_k3`` connector added: a channel
the scheduler mixin does not own goes down the MRO (the lazy save policy's
demotion reports reach it that way under UMBP), the receipt time reaches only
a codec that asks for it, and the tier's threads are named by their host. The
behaviour both hosts share is pinned by ``test_lmcache_offload_connector.py``.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    StateStoreOperationId,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
    KimiK3OffloadConnector,
    KimiK3OffloadScheduler,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_face import (
    STATE_INDEX_CHANNEL,
    K3StateTierSchedulerMixin,
    K3StateTierWorkerMixin,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import StateOffloadTier


class _Below:
    """What a chunked scheduler answers for the channels it owns."""

    def __init__(self):
        self.seen = []

    def connector_completion(self, completion):
        self.seen.append(completion.channel)
        return completion.channel == "dense.page.store"

    def get_statistics(self):
        return {}

    def build_connector_meta(self):
        return SimpleNamespace()

    def has_pending_work(self):
        return False


class _Hosted(K3StateTierSchedulerMixin, _Below):
    def __init__(self):
        _Below.__init__(self)
        self._init_state_tier_scheduler()


def test_a_channel_the_mixin_does_not_own_goes_down_the_mro():
    sched = _Hosted()
    store = ConnectorCompletion("dense.page.store", object(), True)
    assert sched.connector_completion(store) is True
    assert sched.seen == ["dense.page.store"]
    # Its own channels stop at the mixin.
    op = StateStoreOperationId(5, 1)
    assert sched.connector_completion(
        ConnectorCompletion(STATE_INDEX_CHANNEL, op, True)
    )
    assert sched.seen == ["dense.page.store"]
    assert sched.take_state_reports() == ({op}, set())
    # Nothing below handles it: the caller's "unhandled".
    assert sched.connector_completion(ConnectorCompletion("other", op, True)) is False


def test_lmcache_k3_still_answers_unhandled_for_a_foreign_channel():
    sched = KimiK3OffloadScheduler.__new__(KimiK3OffloadScheduler)
    sched._init_state_tier_scheduler()
    assert (
        sched.connector_completion(ConnectorCompletion("dense.page.store", 1, True))
        is False
    )


def test_the_state_face_queues_ride_the_metadata_once():
    sched = _Hosted()
    sched.enqueue_state_loads([("r", 7, 0)])
    sched.enqueue_state_stores([(StateStoreOperationId(7, 1), (3,))])
    sched.enqueue_state_touches([7])
    assert sched.has_pending_work()
    meta = sched.build_connector_meta()
    assert meta.state_loads == [("r", 7, 0)]
    assert [op.prefix_hash for op, _ in meta.state_stores] == [7]
    assert [t.prefix_hash for t in meta.state_touches] == [7]
    assert not sched.has_pending_work()
    assert sched.build_connector_meta().state_loads == []


class _Fence:
    def record(self, _stream=None):
        pass

    def synchronize(self):
        pass


def _store_worker(codec, monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Fence)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    submitted = []

    class _Tier:
        def __init__(self):
            self.codec = codec

        def submit_store(self, *args, **kwargs):
            submitted.append((args, kwargs))

    worker = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    worker._init_state_tier_worker()
    worker._state_tier = _Tier()
    return worker, submitted


def test_the_receipt_time_reaches_only_a_codec_that_asks_for_it(monkeypatch):
    op = StateStoreOperationId(9, 1)
    meta = SimpleNamespace(state_stores=[(op, [4])])
    worker, submitted = _store_worker(SimpleNamespace(), monkeypatch)
    worker._start_state_stores(meta, received_at=12.5)
    [(args, kwargs)] = submitted
    assert args[:2] == (op, (4,)) and kwargs == {}

    worker, submitted = _store_worker(
        SimpleNamespace(takes_receipt_time=True), monkeypatch
    )
    worker._start_state_stores(meta, received_at=12.5)
    [(args, kwargs)] = submitted
    assert kwargs == {"received_at": 12.5}


class _Codec:
    takes_receipt_time = True

    def __init__(self):
        self.puts = []
        self.thread = None

    def put(self, h, unit_ids, on_source_released=None, **kwargs):
        self.thread = threading.current_thread().name
        self.puts.append((h, tuple(unit_ids), kwargs))
        on_source_released()
        return True


def test_the_tier_names_its_threads_and_hands_the_receipt_to_put():
    codec = _Codec()
    tier = StateOffloadTier(codec, thread_name_prefix="umbp-state")
    op = StateStoreOperationId(3, 1)
    try:
        tier.submit_store(op, (2,), _Fence(), received_at=4.0)
        tier.drain()
        assert codec.puts == [(3, (2,), {"received_at": 4.0})]
        assert codec.thread.startswith("umbp-state-store")
        assert tier.take_store_reports() == ({op}, set())
        assert tier.take_source_releases() == {op}
        # Without a receipt the call is LMCache's three arguments.
        tier.submit_store(StateStoreOperationId(3, 2), (2,), _Fence())
        tier.drain()
        assert codec.puts[-1][2] == {}
    finally:
        tier.shutdown()


def test_the_worker_mixin_builds_its_fields_on_construction():
    class _Base:
        def __init__(self, config):
            self.config = config

    class _Worker(K3StateTierWorkerMixin, _Base):
        pass

    worker = _Worker("cfg")
    assert worker.config == "cfg" and worker._state_tier is None
    assert worker._store_failed_no_tier == set() and worker._touch_verdicts == {}
