# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A randomized CPU model of a Store state load's ordering.

`StoreStateCodec.get` reports a load as soon as its scatter is queued on the
forward's stream; nothing waits on the device. What makes that safe is
ordering alone: the forward that reads the slot is enqueued after the report,
on a stream that runs the scatter first or waits for it. Here the tier's real
load thread queues scatters while the "forward thread" polls the worker's
real `get_finished`, moves the forwards between streams and enqueues a read
of every slot it saw reported; a simulated device runs each stream in order,
honoring waits, in a random interleaving. No read may run before its load's
scatter, and the device must drain (no wait on an event that never runs).

Three runners: one stream; a runner that reports each forward's stream
(`set_forward_stream`, RapidServe's prefill); and one that moves the forwards
without saying so, whose reports and forwards share a thread and its stream.
"""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

import random
import threading
import time
from collections import deque

import pytest
from test_mooncake_store_state_tier import (  # noqa: F401  # fixtures
    aiter_arch,
    cluster,
    k3_worker,
)

from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3


class SimEvent:
    def __init__(self) -> None:
        self.ran = False

    def query(self) -> bool:
        return self.ran

    def synchronize(self) -> None:
        deadline = time.monotonic() + 10
        while not self.ran:
            assert time.monotonic() < deadline, "an event never ran"
            time.sleep(0.0005)


class SimDevice:
    """Streams run their ops in order; a wait holds its stream until the
    event ran. Ops: ("scatter", load), ("event", ev), ("wait", ev),
    ("read", load)."""

    def __init__(self, seed: int) -> None:
        self.lock = threading.Lock()
        self.rng = random.Random(seed)
        self.streams: list[SimStream] = []
        self.scattered: set = set()
        self.read: set = set()
        self.early_reads: list = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def stream(self) -> SimStream:
        stream = SimStream(self)
        self.streams.append(stream)
        return stream

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _step(self) -> bool:
        with self.lock:
            ready = [s for s in self.streams if s.ops and s.runnable()]
            if not ready:
                return False
            op = self.rng.choice(ready).ops.popleft()
            kind = op[0]
            if kind == "scatter":
                self.scattered.add(op[1])
            elif kind == "event":
                op[1].ran = True
            elif kind == "read":
                if op[1] not in self.scattered:
                    self.early_reads.append(op[1])
                self.read.add(op[1])
            return True

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._step():
                time.sleep(0.0002)

    def drained(self) -> bool:
        with self.lock:
            return not any(s.ops for s in self.streams)


class SimStream:
    def __init__(self, device: SimDevice) -> None:
        self.device = device
        self.ops: deque = deque()

    def runnable(self) -> bool:
        kind, arg = self.ops[0]
        return kind != "wait" or arg.ran

    def enqueue(self, op) -> None:
        with self.device.lock:
            self.ops.append(op)

    def wait_event(self, event) -> None:
        self.enqueue(("wait", event))


@pytest.mark.parametrize("runner", ["one_stream", "reports_streams", "silent_moves"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_read_runs_before_its_loads_scatter(k3_worker, monkeypatch, runner, seed):
    worker, _backend, _store = k3_worker()
    tier = worker._state_tier
    codec = tier.codec
    device = SimDevice(seed)
    rng = random.Random(seed + 100)
    streams = [device.stream() for _ in range(3)]
    default = device.stream()  # the reporting thread's, for "reports_streams"

    # The device the codec queues on: the scatter and its event on the stream
    # the load read, keyed by the load (its hash) the tier's thread runs.
    loading = threading.local()
    get = codec.get

    def tagged_get(h, slot, deadline=None):
        loading.h = h
        return get(h, slot, deadline=deadline)

    monkeypatch.setattr(codec, "get", tagged_get)

    def scatter_on(src, segments, stream):
        stream.enqueue(("scatter", loading.h))
        return ("owner",)

    def record_done(stream):
        event = SimEvent()
        stream.enqueue(("event", event))
        return event

    monkeypatch.setattr(codec._staged, "scatter_on", scatter_on)
    monkeypatch.setattr(
        store_k3.StoreStateCodec, "_record_done", staticmethod(record_done)
    )
    codec._on_device = True
    reporting = {"stream": streams[0]}
    monkeypatch.setattr(codec, "_current_stream", lambda: reporting["stream"])
    worker._forward_stream = streams[0]

    hashes = list(range(1, 41))
    for h in hashes:
        assert codec.put(h, [h % 8, (h + 3) % 8])
    device.start()
    try:
        reported: set = set()
        submitted = 0
        deadline = time.monotonic() + 30
        while len(reported) < len(hashes):
            assert time.monotonic() < deadline, f"{len(reported)} of {len(hashes)}"
            if submitted < len(hashes) and rng.random() < 0.6:
                h = hashes[submitted]
                tier.submit_load(f"r{h}", h, h % 4)
                submitted += 1
            # The forward thread: poll, then enqueue the next forward, which
            # reads every slot reported so far.
            if runner == "one_stream":
                forward = streams[0]
            elif runner == "reports_streams":
                reporting["stream"] = default
                forward = rng.choice(streams)
            else:  # moves the forwards, and the thread's stream, silently
                forward = rng.choice(streams)
                reporting["stream"] = forward
            out = worker.get_finished()
            assert not out.failed_loading
            if runner == "reports_streams":
                worker.set_forward_stream(forward)
            for req in out.finished_loading:
                forward.enqueue(("read", int(str(req)[1:])))
                reported.add(req)
            time.sleep(rng.random() * 0.002)
        tier.drain()
        deadline = time.monotonic() + 10
        while not device.drained():
            assert time.monotonic() < deadline, "the device did not drain"
            time.sleep(0.001)
    finally:
        device.stop()
    assert device.early_reads == []
    assert device.read == set(hashes)
