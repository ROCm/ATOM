# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One bounded queue and one delivery thread per sink.

``publish`` never blocks: a full queue drops the new event for that sink only.
A stalled network sink therefore can't hold back the local file or the
trainer, and a sink that keeps failing is disabled while the others go on.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from typing import Any

from atomrl.insight.api.events import CRITICAL_KINDS, InsightEvent
from atomrl.insight.api.plugins import EventSink
from atomrl.insight.core.lifecycle import (
    STATE_ABANDONED,
    STATE_FAILED,
    STATE_RUNNING,
    STATE_STOPPED,
)

logger = logging.getLogger(__name__)

# Non-critical kinds are refused once a queue is this full, in events or bytes.
NON_CRITICAL_FRACTION = 0.9
MAX_CONSECUTIVE_FAILURES = 3
BATCH_SIZE = 512

DROP_QUEUE_FULL = "queue_full"
DROP_SINK_ERROR = "sink_error"
DROP_NOT_RUNNING = "not_running"
DROP_UNDELIVERED = "undelivered_at_close"
# The batch an abandoned sink was still writing; it may or may not have landed.
DROP_IN_FLIGHT = "in_flight_at_close"


class SinkChannel:
    """Delivers events to one sink from its own thread.

    Args:
        name: The sink's name.
        sink: The sink, already opened.
        max_events: The queue's bound in events.
        max_bytes: The queue's bound in estimated bytes.
        flush_interval_s: How often the sink is flushed while events flow.
    """

    def __init__(
        self,
        name: str,
        sink: EventSink,
        *,
        max_events: int,
        max_bytes: int,
        flush_interval_s: float,
    ) -> None:
        if max_events < 1 or max_bytes < 1:
            raise ValueError("queue bounds must be positive")
        self.name = name
        self._sink = sink
        self._max_events = max_events
        self._max_bytes = max_bytes
        self._soft_events = max(1, int(max_events * NON_CRITICAL_FRACTION))
        self._soft_bytes = max(1, int(max_bytes * NON_CRITICAL_FRACTION))
        self._flush_interval_s = max(0.01, flush_interval_s)
        self._queue: deque[tuple[InsightEvent, int]] = deque()
        self._queued_bytes = 0
        self._in_flight: list[InsightEvent] = []
        self._cond = threading.Condition()
        self._closing = False
        self._state = STATE_RUNNING
        self._reason = ""
        self._failures = 0
        self._flush_failures = 0
        self._written = 0
        self._dropped: Counter[str] = Counter()
        self._dropped_kinds: Counter[str] = Counter()
        self._thread = threading.Thread(
            target=self._run, name=f"insight-sink-{name}", daemon=True
        )

    def start(self) -> None:
        """Start the delivery thread."""
        self._thread.start()

    @property
    def state(self) -> str:
        """``running``, ``stopped``, ``failed`` or ``abandoned``."""
        return self._state

    def _drop_locked(self, kind: str, reason: str, count: int = 1) -> None:
        self._dropped[reason] += count
        self._dropped_kinds[kind] += count

    def offer(self, event: InsightEvent, size: int) -> bool:
        """Queue an event without blocking. Returns whether it was accepted."""
        with self._cond:
            if self._state != STATE_RUNNING or self._closing:
                self._drop_locked(event.kind, DROP_NOT_RUNNING)
                return False
            critical = event.kind in CRITICAL_KINDS
            max_events = self._max_events if critical else self._soft_events
            max_bytes = self._max_bytes if critical else self._soft_bytes
            if len(self._queue) >= max_events or self._queued_bytes + size > max_bytes:
                self._drop_locked(event.kind, DROP_QUEUE_FULL)
                return False
            self._queue.append((event, size))
            self._queued_bytes += size
            self._cond.notify()
            return True

    def _take_batch(self) -> tuple[list[InsightEvent], bool]:
        with self._cond:
            deadline = time.monotonic() + self._flush_interval_s
            while not self._queue and not self._closing:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            batch: list[InsightEvent] = []
            while self._queue and len(batch) < BATCH_SIZE:
                event, size = self._queue.popleft()
                self._queued_bytes -= size
                batch.append(event)
            self._in_flight = batch
            finished = self._closing and not self._queue
            return batch, finished

    def _fail(self, exc: BaseException) -> None:
        with self._cond:
            self._state = STATE_FAILED
            self._reason = f"{type(exc).__name__}: {exc}"
            queue, self._queue = self._queue, deque()
            self._queued_bytes = 0
        # Counted outside the lock: offer() takes it on the trainer thread, and
        # the queue can hold tens of thousands of events.
        kinds = Counter(event.kind for event, _ in queue)
        with self._cond:
            self._dropped[DROP_SINK_ERROR] += len(queue)
            self._dropped_kinds.update(kinds)
        logger.warning("Insight sink %s disabled: %s", self.name, self._reason)

    def _run(self) -> None:
        last_flush = time.monotonic()
        while True:
            batch, finished = self._take_batch()
            if batch:
                error: Exception | None = None
                try:
                    self._sink.write_batch(batch)
                except Exception as exc:  # noqa: BLE001 -- isolate the sink
                    error = exc
                with self._cond:
                    self._in_flight = []
                    # join() has already counted an abandoned thread's batch.
                    abandoned = self._state == STATE_ABANDONED
                    if not abandoned and error is None:
                        self._written += len(batch)
                        self._failures = 0
                    elif not abandoned:
                        for event in batch:
                            self._drop_locked(event.kind, DROP_SINK_ERROR)
                        self._failures += 1
                if abandoned:
                    break
                if error is not None:
                    logger.warning(
                        "Insight sink %s failed to write: %s", self.name, error
                    )
                    if self._failures >= MAX_CONSECUTIVE_FAILURES:
                        self._fail(error)
                        break
            now = time.monotonic()
            if finished or now - last_flush >= self._flush_interval_s:
                last_flush = now
                try:
                    self._sink.flush()
                    self._flush_failures = 0
                except Exception as exc:  # noqa: BLE001 -- isolate the sink
                    # Flushes get their own budget of consecutive failures, so
                    # one transient error doesn't disable the sink. The closing
                    # flush can't be retried.
                    self._flush_failures += 1
                    logger.warning(
                        "Insight sink %s failed to flush: %s", self.name, exc
                    )
                    if finished or self._flush_failures >= MAX_CONSECUTIVE_FAILURES:
                        self._fail(exc)
                        break
            if finished:
                break
        try:
            self._sink.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Insight sink %s failed to close: %s", self.name, exc)
            with self._cond:
                if self._state == STATE_RUNNING:
                    self._state = STATE_FAILED
                    self._reason = f"close failed: {type(exc).__name__}: {exc}"
        with self._cond:
            if self._state == STATE_RUNNING:
                self._state = STATE_STOPPED

    def begin_close(self) -> None:
        """Ask the delivery thread to drain the queue and stop."""
        with self._cond:
            self._closing = True
            self._cond.notify_all()

    def join(self, timeout_s: float) -> bool:
        """Wait for the delivery thread. Returns whether it finished.

        A thread still running is marked abandoned. What it hadn't delivered
        is counted as dropped: the batch it was writing as in flight, since it
        may or may not have been written, and the rest as undelivered.
        """
        if self._thread.is_alive():
            self._thread.join(max(0.0, timeout_s))
        if not self._thread.is_alive():
            return True
        with self._cond:
            self._state = STATE_ABANDONED
            self._reason = "still delivering at the shutdown deadline"
            for event in self._in_flight:
                self._drop_locked(event.kind, DROP_IN_FLIGHT)
            for event, _ in self._queue:
                self._drop_locked(event.kind, DROP_UNDELIVERED)
            self._queue.clear()
            self._queued_bytes = 0
        logger.warning("Insight sink %s abandoned at shutdown", self.name)
        return False

    def snapshot(self) -> dict[str, Any]:
        """Counters and state for the health record."""
        with self._cond:
            info: dict[str, Any] = {
                "state": self._state,
                "written": self._written,
                "queued": len(self._queue),
                "queued_bytes": self._queued_bytes,
                "in_flight": len(self._in_flight),
                "dropped": dict(self._dropped),
                "dropped_by_kind": dict(self._dropped_kinds),
            }
            if self._reason:
                info["reason"] = self._reason
            return info


class EventBus:
    """Fans each event out to every sink's channel."""

    def __init__(self) -> None:
        self._channels: list[SinkChannel] = []

    def add(self, channel: SinkChannel) -> None:
        """Add a started channel."""
        self._channels.append(channel)

    @property
    def channels(self) -> tuple[SinkChannel, ...]:
        """The channels, in the order they were added."""
        return tuple(self._channels)

    def publish(self, event: InsightEvent, size: int) -> None:
        """Offer an event to every channel. Never blocks."""
        for channel in self._channels:
            channel.offer(event, size)

    def close(self, timeout_s: float) -> dict[str, bool]:
        """Drain and stop every channel within one shared deadline.

        Returns:
            Whether each channel finished, by name.
        """
        for channel in self._channels:
            channel.begin_close()
        deadline = time.monotonic() + max(0.0, timeout_s)
        return {
            channel.name: channel.join(deadline - time.monotonic())
            for channel in self._channels
        }

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Each channel's counters, by name."""
        return {channel.name: channel.snapshot() for channel in self._channels}
