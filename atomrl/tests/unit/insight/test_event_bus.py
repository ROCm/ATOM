# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-sink delivery: ordering, bounds, isolation and bounded shutdown."""

from __future__ import annotations

import threading
import time

from atomrl.insight.api.events import SCHEMA_VERSION, InsightEvent
from atomrl.insight.core.event_bus import (
    DROP_IN_FLIGHT,
    DROP_NOT_RUNNING,
    DROP_QUEUE_FULL,
    DROP_SINK_ERROR,
    DROP_UNDELIVERED,
    MAX_CONSECUTIVE_FAILURES,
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


def test_the_batch_being_written_when_abandoned_is_counted_once() -> None:
    sink = BlockingSink()
    channel = _channel(sink)
    for seq in range(3):
        channel.offer(_event(seq), 10)
    _wait(sink.entered.is_set)
    in_flight = channel.snapshot()["in_flight"]
    assert 1 <= in_flight <= 3
    channel.offer(_event(99), 10)
    channel.begin_close()
    assert not channel.join(0.1)
    dropped = {DROP_IN_FLIGHT: in_flight, DROP_UNDELIVERED: 3 - in_flight + 1}
    snapshot = channel.snapshot()
    assert snapshot["dropped"] == dropped and snapshot["written"] == 0
    sink.release.set()
    _wait(lambda: sink.closed)
    after = channel.snapshot()
    assert after["dropped"] == dropped and after["written"] == 0
    assert after["state"] == STATE_ABANDONED and after["in_flight"] == 0


def test_a_full_queue_drops_the_new_event_and_keeps_the_old() -> None:
    sink = BlockingSink()
    channel = _channel(sink, max_events=10)
    channel.offer(_event(0, kind="step"), 1)
    _wait(sink.entered.is_set)
    accepted = [channel.offer(_event(seq, kind="step"), 1) for seq in range(1, 30)]
    assert accepted == [True] * 10 + [False] * 19
    sink.release.set()
    channel.begin_close()
    assert channel.join(5.0)
    assert [e.sequence_id for e in sink.events] == list(range(11))


class FlakyFlushSink(RecordingSink):
    """Its first ``failures`` flushes raise."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures
        self.flushes = 0

    def flush(self) -> None:
        self.flushes += 1
        if self.flushes <= self.failures:
            raise OSError("transient")


def test_a_transient_flush_failure_doesnt_disable_the_sink() -> None:
    sink = FlakyFlushSink(failures=MAX_CONSECUTIVE_FAILURES - 1)
    channel = _channel(sink)
    channel.offer(_event(0), 10)
    _wait(lambda: sink.flushes > MAX_CONSECUTIVE_FAILURES)
    channel.offer(_event(1), 10)
    channel.begin_close()
    assert channel.join(5.0)
    assert channel.state == STATE_STOPPED
    assert [e.sequence_id for e in sink.events] == [0, 1]


def test_flushes_that_keep_failing_disable_the_sink() -> None:
    sink = FlakyFlushSink(failures=10**6)
    channel = _channel(sink)
    channel.offer(_event(0), 10)
    _wait(lambda: channel.state == STATE_FAILED)
    assert sink.flushes == MAX_CONSECUTIVE_FAILURES


class SlowKind:
    """A queued event whose kind can be read only once ``release`` is set."""

    def __init__(self, reading: threading.Event, release: threading.Event) -> None:
        self._reading, self._release = reading, release

    @property
    def kind(self) -> str:
        self._reading.set()
        self._release.wait(5.0)
        return "span"


def test_a_failing_sink_doesnt_hold_the_lock_offer_needs() -> None:
    channel = SinkChannel(
        "test", RecordingSink(), max_events=1000, max_bytes=10**9, flush_interval_s=1.0
    )
    reading, release = threading.Event(), threading.Event()
    channel._queue.append((SlowKind(reading, release), 10))
    sweep = threading.Thread(target=channel._fail, args=(OSError("disk full"),))
    sweep.start()
    try:
        assert reading.wait(2.0)
        offered: list[bool] = []
        offer = threading.Thread(
            target=lambda: offered.append(channel.offer(_event(0), 10))
        )
        offer.start()
        offer.join(1.0)
        assert offered == [False], "offer() waited for the failure sweep"
    finally:
        release.set()
        sweep.join(5.0)
    snapshot = channel.snapshot()
    assert snapshot["state"] == STATE_FAILED
    assert snapshot["dropped"] == {DROP_SINK_ERROR: 1, DROP_NOT_RUNNING: 1}


class CloseFailingSink(RecordingSink):
    def close(self) -> None:
        raise OSError("disk full")


def test_a_sink_that_fails_to_close_is_failed_not_stopped() -> None:
    bus = EventBus()
    bus.add(_channel(CloseFailingSink()))
    bus.publish(_event(0), 10)
    assert bus.close(5.0) == {"test": True}
    snapshot = bus.snapshot()["test"]
    assert snapshot["state"] == STATE_FAILED and snapshot["written"] == 1
    assert snapshot["reason"] == "close failed: OSError: disk full"


class SlowSink(RecordingSink):
    def write_batch(self, events) -> None:
        time.sleep(0.002)
        super().write_batch(events)


def test_sustained_overload_keeps_the_bounds_and_accounts_for_every_event() -> None:
    sink = SlowSink()
    channel = _channel(sink, max_events=200, max_bytes=20_000)
    offered = 20_000

    def produce(first: int) -> None:
        for seq in range(first, offered, 4):
            channel.offer(_event(seq, kind="step" if seq % 10 == 0 else "span"), 100)

    producers = [threading.Thread(target=produce, args=(i,)) for i in range(4)]
    for producer in producers:
        producer.start()
    peak_events = peak_bytes = 0
    while any(producer.is_alive() for producer in producers):
        snapshot = channel.snapshot()
        peak_events = max(peak_events, snapshot["queued"])
        peak_bytes = max(peak_bytes, snapshot["queued_bytes"])
    for producer in producers:
        producer.join()
    channel.begin_close()
    assert channel.join(10.0)
    snapshot = channel.snapshot()
    assert peak_events <= 200 and peak_bytes <= 20_000
    assert snapshot["written"] + sum(snapshot["dropped"].values()) == offered
    assert len(sink.events) == snapshot["written"] > 0
