# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routing events a rank publishes on its KV event stream for a router that
picks the rank itself: its prefill backlog (`PrefillBacklog`) and each request's
actual prefix reuse (`PrefixReuse`)."""

from __future__ import annotations

import queue
import time
from collections import deque
from types import SimpleNamespace

import msgspec
import zmq
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.config import KVEventsConfig
from atom.distributed import kv_events
from atom.distributed.kv_events import (
    AllBlocksCleared,
    EventBatch,
    PrefillBacklog,
    PrefixReuse,
)

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.engine_core_mgr import kv_event_sources

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.scheduler import Scheduler

# One batch of each event as ATOM puts it on the wire. ATOMesh decodes the same
# bytes in `kv_events::wire::tests::routing_events_as_atom_publishes_them`.
BACKLOG_BATCH = (
    "93cb41da455014000000"
    "9185a474797065ae50726566696c6c4261636b6c6f67a46c656674cd04d2"
    "a8696e67657374656407aa726563656e745f69647392a3723162a27232"
    "a777616974696e6702"
    "01"
)
REUSE_BATCH = (
    "93cb41da455014000000"
    "9183a474797065ab5072656669785265757365"
    "aa726571756573745f6964a27231a672657573656460"
    "01"
)


def _encode(events) -> str:
    batch = EventBatch(ts=1763000400.0, events=events, data_parallel_rank=1)
    return msgspec.msgpack.encode(batch).hex()


def test_wire_bytes_are_what_the_mesh_decodes():
    backlog = PrefillBacklog(left=1234, ingested=7, recent_ids=["r1b", "r2"], waiting=2)
    assert _encode([backlog]) == BACKLOG_BATCH
    assert _encode([PrefixReuse(request_id="r1", reused=96)]) == REUSE_BATCH
    decoded = msgspec.msgpack.decode(bytes.fromhex(BACKLOG_BATCH), type=EventBatch)
    assert decoded.events == [backlog]


def test_kinds_name_what_the_stream_carries():
    assert KVEventsConfig(enable=True).kinds() == ["blocks"]
    config = KVEventsConfig(enable=True, blocks=False, backlog=True, reuse=True)
    assert config.kinds() == ["backlog", "reuse"]


def _sources(events: KVEventsConfig) -> dict:
    from atom.config import ParallelConfig
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    config = SimpleNamespace(
        kv_events_config=events,
        parallel_config=ParallelConfig(data_parallel_size=2),
        enable_dp_attention=False,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        kv_cache_block_size=16,
        decode_context_parallel_size=1,
        kv_transfer_config=None,
        hf_config=SimpleNamespace(num_hidden_layers=4, model_type="glm_moe_dsa"),
        model="test-model",
        kv_cache_dtype="fp8",
        speculative_config=None,
    )
    config.offload_min_load_tokens = KVConnectorFactory.resolve_min_load_tokens(config)
    return kv_event_sources(config)


def test_sources_name_the_kinds_only_when_not_blocks_alone():
    endpoint = {"enable": True, "publisher": "zmq", "endpoint": "tcp://*:5557"}
    plain = _sources(KVEventsConfig(**endpoint))
    routed = _sources(KVEventsConfig(**endpoint, blocks=False, backlog=True))
    assert sorted(plain) == ["0", "1"]
    assert all("events" not in source for source in plain.values())
    assert [source["events"] for source in routed.values()] == [["backlog"]] * 2
    assert routed["1"]["endpoint"] == "tcp://*:5558"


def test_block_events_off_records_none():
    config = MockConfig(
        enable_prefix_caching=True,
        kv_events_config=KVEventsConfig(enable=True, blocks=False, backlog=True),
    )
    bm = BlockManager(config)
    assert bm.take_events() == []
    assert bm._event_log is None


class _Scheduler:
    """What `prefill_backlog` and the engine's report read of a scheduler."""

    publishes_backlog = True

    def __init__(self):
        self.waiting = deque()
        self.running = []
        self.published = []
        self.dp_reuse_reports = []

    def pending_prefill_tokens(self, seq, *, estimate=False):
        cached = max(seq.num_cached_tokens, seq.dp_est_cached_tokens if estimate else 0)
        return max(0, seq.num_tokens - cached)

    def publish_prefill_backlog(self, left, ingested, recent_ids):
        self.published.append((left, ingested, list(recent_ids)))


def _engine(report=False):
    engine = SimpleNamespace(
        scheduler=_Scheduler(),
        output_queue=queue.Queue(),
        _report_backlog=report,
        _publish_backlog=True,
        _ingested_seqs=0,
        _last_backlog_report=None,
        _next_backlog_report=0.0,
        _last_backlog_event=None,
        _next_backlog_refresh=0.0,
        _recent_request_ids=deque(maxlen=EngineCore.BACKLOG_EVENT_RECENT_IDS),
        BACKLOG_REPORT_INTERVAL_S=EngineCore.BACKLOG_REPORT_INTERVAL_S,
        BACKLOG_EVENT_REFRESH_S=EngineCore.BACKLOG_EVENT_REFRESH_S,
    )
    return engine


def _seq(rid, tokens, *, params=None, cached=0):
    from atom.model_engine.sequence import SequenceStatus

    return SimpleNamespace(
        id=hash(rid) & 0xFFFF,
        external_request_id=rid,
        num_tokens=tokens,
        num_cached_tokens=cached,
        dp_est_cached_tokens=0,
        kv_transfer_params=params,
        status=SequenceStatus.WAITING,
        block_table=[],
        num_completion_tokens=0,
        is_partial_prefill=False,
    )


def _ingest(engine, seqs):
    engine.scheduler.waiting.extend(seqs)
    engine._ingested_seqs += len(seqs)
    EngineCore._note_routed_requests(engine, seqs)


def test_backlog_is_published_when_it_changes_and_once_a_second():
    engine = _engine()
    report = lambda now: EngineCore._report_prefill_backlog(engine, now)
    published = engine.scheduler.published

    report(100.0)
    assert published == [(0, 0, [])]
    # Unchanged, and inside the report interval: nothing.
    report(100.005)
    report(100.02)
    assert len(published) == 1

    _ingest(engine, [_seq("a", 1000), _seq("b", 600)])
    report(100.021)  # rate limited: the last report was at 100.02
    assert len(published) == 1
    report(100.04)
    assert published[-1] == (1600, 2, ["a", "b"])

    # Unchanged for a second: the snapshot is sent again.
    report(100.5)
    assert len(published) == 2
    report(101.05)
    assert published[-1] == (1600, 2, ["a", "b"]) and len(published) == 3
    # Nothing goes to a CoreManager that does not route by it.
    assert engine.output_queue.empty()


def test_backlog_reaches_the_core_manager_too_when_it_routes():
    engine = _engine(report=True)
    _ingest(engine, [_seq("a", 1000)])
    EngineCore._report_prefill_backlog(engine, 5.0)
    assert engine.output_queue.get_nowait() == ("PREFILL_BACKLOG", (1, 1000, ()))
    assert engine.scheduler.published == [(1000, 1, ["a"])]


def test_recent_ids_keep_the_last_ingested():
    engine = _engine()
    count = EngineCore.BACKLOG_EVENT_RECENT_IDS + 3
    _ingest(engine, [_seq(f"r{i}", 10) for i in range(count)])
    EngineCore._report_prefill_backlog(engine, 1.0)
    _, ingested, recent = engine.scheduler.published[-1]
    assert ingested == count
    assert recent == [f"r{i}" for i in range(3, count)]


def test_a_routers_estimate_stands_for_a_waiting_request():
    engine = _engine()
    hinted = _seq(
        "a", 1000, params={"do_remote_decode": True, "est_cached_tokens": 800}
    )
    whole = _seq("b", 1000, params={"est_cached_tokens": 5000})
    plain = _seq("c", 1000, params={"do_remote_decode": True})
    bare = _seq("d", 1000)
    _ingest(engine, [hinted, whole, plain, bare])
    assert hinted.dp_est_cached_tokens == 800
    # The last token is always computed.
    assert whole.dp_est_cached_tokens == 999
    assert plain.dp_est_cached_tokens == 0 and bare.dp_est_cached_tokens == 0
    EngineCore._report_prefill_backlog(engine, 1.0)
    assert engine.scheduler.published[-1][0] == 200 + 1 + 1000 + 1000


def _reuse_scheduler(**kwargs):
    return SimpleNamespace(
        publishes_reuse=True, _reuse_events=[], dp_reuse_reports=[], **kwargs
    )


def test_reuse_is_published_once_per_request():
    scheduler = _reuse_scheduler()
    seq = SimpleNamespace(
        id=3,
        external_request_id="r1",
        dp_est_cached_tokens=0,
        reuse_published=False,
        replay=None,
        num_cached_tokens=96,
    )
    Scheduler._note_dp_reuse(scheduler, seq)
    # A later chunk of the same prefill, with more cached by then.
    seq.num_cached_tokens = 4096
    Scheduler._note_dp_reuse(scheduler, seq)
    assert scheduler._reuse_events == [PrefixReuse(request_id="r1", reused=96)]
    # No estimate of this engine's own routing: nothing for its CoreManager.
    assert scheduler.dp_reuse_reports == []


def test_reuse_is_reported_both_ways_for_an_estimated_request():
    scheduler = _reuse_scheduler()
    seq = SimpleNamespace(
        id=3,
        external_request_id="r1",
        dp_est_cached_tokens=512,
        reuse_published=False,
        replay=SimpleNamespace(until=128),
        num_cached_tokens=112,
    )
    Scheduler._note_dp_reuse(scheduler, seq)
    assert scheduler.dp_reuse_reports == [(3, 128)]
    assert scheduler._reuse_events == [PrefixReuse(request_id="r1", reused=128)]
    assert seq.dp_est_cached_tokens == 0


def test_a_session_request_is_named_by_the_id_its_router_sent():
    """A gRPC Session's sequence has no `external_request_id`: it is named by
    the id the Session read with it, which crosses to its rank with the
    sequence."""
    import pickle

    from atom.distributed.kv_events import routed_request_id
    from atom.model_engine.sequence import Sequence

    seq = Sequence([1, 2, 3, 4, 5, 6, 7, 8], block_size=4)
    assert seq.external_request_id is None and routed_request_id(seq) is None
    seq.routed_request_id = "req-7"  # as `GrpcServicer._submit` sets it
    seq = pickle.loads(pickle.dumps(seq))  # to its rank

    engine = _engine()
    EngineCore._note_routed_requests(engine, [seq])
    assert list(engine._recent_request_ids) == ["req-7"]

    scheduler = _reuse_scheduler()
    seq.num_cached_tokens = 4
    Scheduler._note_dp_reuse(scheduler, seq)
    assert scheduler._reuse_events == [PrefixReuse(request_id="req-7", reused=4)]


def test_a_request_with_its_own_id_keeps_it():
    seq = SimpleNamespace(external_request_id="r1", routed_request_id=None)
    assert kv_events.routed_request_id(seq) == "r1"
    seq.routed_request_id = "req-7"
    assert kv_events.routed_request_id(seq) == "req-7"
    assert kv_events.routed_request_id(SimpleNamespace()) is None


def test_reuse_off_keeps_the_core_manager_report_alone():
    scheduler = SimpleNamespace(publishes_reuse=False, dp_reuse_reports=[])
    seq = SimpleNamespace(
        id=3,
        dp_est_cached_tokens=512,
        reuse_published=False,
        replay=None,
        num_cached_tokens=64,
    )
    Scheduler._note_dp_reuse(scheduler, seq)
    assert scheduler.dp_reuse_reports == [(3, 64)]
    seq.dp_est_cached_tokens = 0
    Scheduler._note_dp_reuse(scheduler, seq)
    assert scheduler.dp_reuse_reports == [(3, 64)]


class _Recorder:
    def __init__(self):
        self.batches = []

    def publish(self, events):
        self.batches.append(list(events))


def test_reuse_rides_the_steps_batch():
    stored = AllBlocksCleared()
    scheduler = SimpleNamespace(
        block_manager=SimpleNamespace(take_events=lambda: [stored]),
        kv_event_publisher=_Recorder(),
        publishes_reuse=True,
        _reuse_events=[PrefixReuse(request_id="r1", reused=96)],
    )
    Scheduler.publish_kv_events(scheduler)
    assert scheduler.kv_event_publisher.batches == [
        [stored, PrefixReuse(request_id="r1", reused=96)]
    ]
    assert scheduler._reuse_events == []
    # With no block event either, nothing is published.
    scheduler.block_manager = SimpleNamespace(take_events=list)
    Scheduler.publish_kv_events(scheduler)
    assert len(scheduler.kv_event_publisher.batches) == 1


def test_a_subscriber_reads_the_snapshot_from_the_stream():
    endpoint = "inproc://routing-events"
    sub = zmq.Context.instance().socket(zmq.SUB)
    publisher = kv_events.make_publisher(True, "zmq", endpoint, data_parallel_rank=1)
    try:
        sub.connect(kv_events.offset_endpoint(endpoint, 1))
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        scheduler = SimpleNamespace(
            kv_event_publisher=publisher, waiting=deque([object(), object()])
        )
        decoder = msgspec.msgpack.Decoder(EventBatch)
        deadline = time.monotonic() + 30
        snapshot = None
        while snapshot is None and time.monotonic() < deadline:
            # PUB drops what no subscriber is connected for yet.
            Scheduler.publish_prefill_backlog(scheduler, 1234, 7, deque(["r1", "r2"]))
            if not sub.poll(timeout=50):
                continue
            _topic, _seq_bytes, payload = sub.recv_multipart()
            batch = decoder.decode(payload)
            events = [e for e in batch.events if isinstance(e, PrefillBacklog)]
            if events:
                snapshot = (batch.data_parallel_rank, events[0])
        assert snapshot == (
            1,
            PrefillBacklog(left=1234, ingested=7, recent_ids=["r1", "r2"], waiting=2),
        )
    finally:
        publisher.shutdown()
        sub.close(linger=0)


def test_reuse_is_published_ahead_of_the_steps_outputs():
    scheduler = SimpleNamespace(
        kv_event_publisher=_Recorder(),
        _reuse_events=[PrefixReuse(request_id="r1", reused=96)],
    )
    Scheduler.publish_prefix_reuse(scheduler)
    Scheduler.publish_prefix_reuse(scheduler)
    assert scheduler.kv_event_publisher.batches == [
        [PrefixReuse(request_id="r1", reused=96)]
    ]
