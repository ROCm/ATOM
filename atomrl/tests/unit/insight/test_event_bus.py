# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-sink delivery: ordering, bounds, isolation and bounded shutdown."""

from __future__ import annotations

import threading
import time

from atomrl.insight.api.events import SCHEMA_VERSION, InsightEvent
from atomrl.insight.core.event_bus import (
    DROP_QUEUE_FULL,
    DROP_UNDELIVERED,
    EventBus,
    SinkChannel,
)
from atomrl.insight.core.lifecycle import STATE_ABANDONED, STATE_FAILED, STATE_STOPPED


def _event(seq: int, kind: str = "span") -> InsightEvent:
    return InsightEvent(
        SCHEMA_VERSION, kind, "", "r", 0, "c", seq, 0, 0, None, None, None, None, {}
    )


class RecordingSink:
    def __init__(self) -> None:
        self.events: list[InsightEvent] = []
        self.closed = False

    def open(self, context) -> None:
        pass

    def write_batch(self, events) -> None:
        self.events.extend(events)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class BlockingSink(RecordingSink):
    """Blocks in ``write_batch`` until released."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()
        self.entered = threading.Event()

    def write_batch(self, events) -> None:
        self.entered.set()
        self.release.wait()
        super().write_batch(events)


class FailingSink(RecordingSink):
    def write_batch(self, events) -> None:
        raise OSError("disk full")


def _channel(sink, **kwargs) -> SinkChannel:
    options = {"max_events": 1000, "max_bytes": 10**9, "flush_interval_s": 0.01}
    options.update(kwargs)
    channel = SinkChannel("test", sink, **options)
    channel.start()
    return channel


def _wait(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.005)


def test_events_arrive_in_order() -> None:
    sink = RecordingSink()
    bus = EventBus()
    bus.add(_channel(sink, max_events=10_000))
    for seq in range(2000):
        bus.publish(_event(seq), 100)
    assert bus.close(5.0) == {"test": True}
    assert [e.sequence_id for e in sink.events] == list(range(2000))
    assert sink.closed


def test_stalled_sink_bounds_memory_in_events_and_bytes() -> None:
    sink = BlockingSink()
    channel = _channel(sink, max_events=100)
    channel.offer(_event(0), 10)
    _wait(sink.entered.is_set)  # the delivery thread now holds one batch
    accepted = sum(channel.offer(_event(i), 10) for i in range(1, 1000))
    assert accepted == 90  # non-critical kinds stop at nine-tenths
    snapshot = channel.snapshot()
    assert snapshot["queued"] == 90
    assert snapshot["dropped"][DROP_QUEUE_FULL] == 1000 - 1 - 90
    sink.release.set()
    channel.begin_close()
    assert channel.join(5.0)

    sink = BlockingSink()
    channel = _channel(sink, max_bytes=1000)
    channel.offer(_event(0), 10)
    _wait(sink.entered.is_set)
    accepted = sum(channel.offer(_event(i), 100) for i in range(1, 100))
    assert accepted == 9  # 900 of 1000 bytes for non-critical kinds
    assert channel.snapshot()["queued_bytes"] == 900
    sink.release.set()
    channel.begin_close()
    assert channel.join(5.0)


def test_critical_kinds_use_the_headroom() -> None:
    sink = BlockingSink()
    channel = _channel(sink, max_events=10)
    channel.offer(_event(0), 1)
    _wait(sink.entered.is_set)
    assert sum(channel.offer(_event(i), 1) for i in range(1, 20)) == 9
    assert channel.offer(_event(100, kind="step"), 1)
    assert not channel.offer(_event(101, kind="step"), 1)
    sink.release.set()
    channel.begin_close()
    assert channel.join(5.0)


def test_failing_sink_is_disabled_and_isolated() -> None:
    good, bad = RecordingSink(), FailingSink()
    bus = EventBus()
    bus.add(
        SinkChannel(
            "good", good, max_events=1000, max_bytes=10**9, flush_interval_s=0.01
        )
    )
    bus.add(
        SinkChannel("bad", bad, max_events=1000, max_bytes=10**9, flush_interval_s=0.01)
    )
    for channel in bus.channels:
        channel.start()
    for seq in range(50):
        bus.publish(_event(seq), 10)
        time.sleep(0.002)
    _wait(lambda: bus.channels[1].state == STATE_FAILED)
    bus.close(5.0)
    assert len(good.events) == 50
    assert bus.channels[0].state == STATE_STOPPED
    assert bus.snapshot()["bad"]["state"] == STATE_FAILED


def test_shutdown_is_bounded_and_marks_a_stuck_sink_abandoned() -> None:
    sink = BlockingSink()
    bus = EventBus()
    bus.add(_channel(sink))
    for seq in range(10):
        bus.publish(_event(seq), 10)
    _wait(sink.entered.is_set)
    bus.publish(_event(10), 10)
    started = time.monotonic()
    assert bus.close(0.2) == {"test": False}
    assert time.monotonic() - started < 2.0
    snapshot = bus.snapshot()["test"]
    assert snapshot["state"] == STATE_ABANDONED
    assert snapshot["dropped"][DROP_UNDELIVERED] >= 1
    sink.release.set()
