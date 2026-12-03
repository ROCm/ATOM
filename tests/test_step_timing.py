# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`StepTimer` (ATOM_STEP_TIMING): per-step wait / forward / gap from events, read back only once
they have completed. Fake events stand in for CUDA ones: a shared clock stamps `record`, and an
event reports done once the "GPU" has reached its stamp."""

import json

from atom.model_engine.step_timing import StepTimer


class _Gpu:
    def __init__(self):
        self.now = 0.0  # where the GPU's stream is (ms), set by the test
        self.done = 0.0  # how far the GPU has completed


class _Event:
    def __init__(self, gpu):
        self.gpu, self.t = gpu, None

    def record(self):
        self.t = self.gpu.now

    def query(self):
        return self.gpu.done >= self.t

    def elapsed_time(self, other):
        return other.t - self.t


def _timer(tmp_path, every=1):
    gpu = _Gpu()
    host = iter(x / 1000 for x in range(0, 10_000, 5))  # host clock: +5 ms a reading
    timer = StepTimer(
        str(tmp_path / "t.jsonl"),
        every=every,
        event_factory=lambda: _Event(gpu),
        clock=lambda: next(host),
        wall=lambda: 1.0,
    )
    return timer, gpu


def _lines(tmp_path):
    p = tmp_path / "t.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_a_pp_step_splits_into_the_upstream_wait_and_the_forward(tmp_path):
    timer, gpu = _timer(tmp_path)
    gpu.now = 0.0
    timer.begin()
    gpu.now = 2.0  # the receive lands at 2 ms
    timer.mark_forward()
    gpu.now = 10.0
    timer.end({"tok": 128})
    # nothing completed yet: nothing written, nothing synchronized
    assert _lines(tmp_path) == []
    gpu.now = 15.0  # the GPU idled 5 ms before the next step
    timer.begin()
    gpu.now = 20.0
    gpu.done = 10.0  # the first step has completed
    timer.end({"tok": 64})
    first = _lines(tmp_path)
    assert len(first) == 1
    assert first[0]["tok"] == 128
    assert (first[0]["wait_ms"], first[0]["fwd_ms"], first[0]["gap_ms"]) == (
        2.0,
        8.0,
        None,
    )
    gpu.done = 20.0
    timer.begin()  # a third step drains the second
    timer.end({"tok": 1})
    second = _lines(tmp_path)[1]
    # a graph replay marks no forward: all of it is the forward
    assert (second["wait_ms"], second["fwd_ms"], second["gap_ms"]) == (0.0, 5.0, 5.0)
    assert second["host_ms"] == 5.0 and second["t"] == 1.0


def test_every_nth_step_is_timed_and_no_gap_spans_a_skipped_one(tmp_path):
    timer, gpu = _timer(tmp_path, every=2)
    for i in range(4):
        gpu.now = 10.0 * i
        timer.begin()
        gpu.now = 10.0 * i + 4
        timer.end({"i": i})
    gpu.done = 100.0
    timer.begin()
    timer.end({"i": 4})
    lines = _lines(tmp_path)
    assert [x["i"] for x in lines] == [0, 2, 4]
    assert all(x["gap_ms"] is None for x in lines)


def test_the_file_is_named_by_prefix_tag_and_pid(tmp_path, monkeypatch):
    monkeypatch.setenv("ATOM_STEP_TIMING", str(tmp_path / "run"))
    monkeypatch.setenv("ATOM_STEP_TIMING_EVERY", "3")
    timer = StepTimer.from_env("pp3.dp0")
    assert timer.path.startswith(str(tmp_path / "run.pp3.dp0."))
    assert timer.path.endswith(".jsonl") and timer.every == 3
    monkeypatch.setenv("ATOM_STEP_TIMING", "")
    assert StepTimer.from_env("pp0.dp0") is None


def test_the_first_line_creates_the_directory(tmp_path):
    gpu = _Gpu()
    timer = StepTimer(
        str(tmp_path / "steptime" / "run.pp0.dp0.1.jsonl"),
        event_factory=lambda: _Event(gpu),
    )
    timer.begin()
    timer.end({"tok": 1})
    gpu.done = 1.0
    timer.begin()
    timer.end({"tok": 2})
    assert (tmp_path / "steptime" / "run.pp0.dp0.1.jsonl").exists()
