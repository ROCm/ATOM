# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import json
from contextlib import nullcontext
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from atom.profiler import ProfilerSession, span
from atom.profiler import session as implementation
from tools import merge_engine_runner_traces as traces


def test_inactive_span_uses_one_shared_context(monkeypatch):
    record = Mock()
    monkeypatch.setattr(implementation.profiler, "record_function", record)
    assert span("foo") is span("bar", "baz")
    with span("unused"):
        pass
    record.assert_not_called()


def test_cpu_profiler_exports_trace_and_clock(tmp_path):
    session = ProfilerSession(
        tmp_path,
        "engine",
        [torch.profiler.ProfilerActivity.CPU],
        role="engine",
        dp_rank=2,
    )
    session.start("capture")
    with span("ATOM::engine/schedule"):
        torch.arange(4).sum()
    path = session.stop()
    assert path is not None
    assert path.match("engine_ts_*.pt.trace.json.gz")
    clock = json.loads(path.with_suffix(".gz.clock.json").read_text(encoding="utf-8"))
    assert clock["role"] == "engine"
    assert clock["capture_id"] == "capture"
    assert clock["dp_rank"] == 2 and clock["tp_rank"] is None
    assert clock["end"]["monotonic_ns"] > clock["monotonic_ns"]
    assert {
        "ATOM::engine/schedule",
        "ATOM::profiler/clock_anchor",
        "ATOM::profiler/clock_anchor_end",
    } <= {e["name"] for e in traces.trace_events(path) if e.get("ph") == "X"}
    assert session.stop() is None
    assert span("one") is span("two")


@pytest.fixture
def engine_modules():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine import engine_core, engine_utility

        yield engine_core, engine_utility


def test_utility_controls_both_sessions(engine_modules, tmp_path):
    _, utility = engine_modules
    calls = Mock()
    session = calls.session
    session.capture_id = "capture"
    trace = tmp_path / "engine.pt.trace.json.gz"
    session.stop.return_value = trace
    result = {"trace_dir": str(tmp_path), "elapsed": 0.5}
    calls.runner.call_func.side_effect = [True, result]
    queue = Queue()
    scheduler = SimpleNamespace(profile_active=False)
    handler = utility.EngineUtilityHandler(
        calls.runner, queue, scheduler=scheduler, profiler_session=session
    )

    handler._handle_start_profile({})
    assert scheduler.profile_active
    assert queue.get_nowait()[1]["result"] is True
    handler._handle_stop_profile({})
    assert not scheduler.profile_active
    assert queue.get_nowait()[1]["result"] == {**result, "engine_trace": str(trace)}
    assert calls.mock_calls == [
        call.session.start("capture"),
        call.runner.call_func("start_profiler", None, "capture", wait_out=True),
        call.runner.call_func("stop_profiler", wait_out=True),
        call.session.stop(),
    ]


def test_utility_cleans_up_on_failed_runner_rpc(engine_modules):
    _, utility = engine_modules
    runner = Mock()
    session = Mock(capture_id=None)
    scheduler = SimpleNamespace(profile_active=False)
    handler = utility.EngineUtilityHandler(
        runner, Queue(), scheduler=scheduler, profiler_session=session
    )
    runner.call_func.side_effect = RuntimeError("runner failed")
    with pytest.raises(RuntimeError, match="runner failed"):
        handler._handle_start_profile({})
    session.stop.assert_called_once_with()
    assert not scheduler.profile_active

    scheduler.profile_active = True
    with pytest.raises(RuntimeError, match="runner failed"):
        handler._handle_stop_profile({})
    assert session.stop.call_count == 2
    assert not scheduler.profile_active


def test_dp_loop_marks_sync_and_dummy():
    from test_engine_loop_idle_accounting import STALLED, _Engine, _extract

    loop, scope = _extract("DPEngineCoreProc", "busy_loop")
    engine = _Engine([(0, STALLED)])
    labels = []

    def record(name):
        labels.append(name.removeprefix("ATOM::engine/"))
        return nullcontext()

    scope["span"] = record
    scope["time"].monotonic = engine.now
    with pytest.raises(StopIteration):
        loop(engine)
    assert labels[:8] == [
        "utility",
        "push_metrics",
        "ingest",
        "dp_vote",
        "dp_sync",
        "step",
        "dummy",
        "utility",
    ]


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_pd_marks_scheduler_forward_and_postprocess(engine_modules, monkeypatch, role):
    core, _ = engine_modules
    cls = core.PrefillEngineCore if role == "prefill" else core.DecodeEngineCore
    engine = cls.__new__(cls)
    labels = []

    def record(name):
        labels.append(name.removeprefix("ATOM::engine/"))
        return nullcontext()

    monkeypatch.setattr(core, "span", record)
    monkeypatch.setattr(core, "yield_gil", lambda: None)
    engine._apply_pending_assignments = Mock()
    engine._p2d_sock = Mock()
    engine.stream_output_queue = Queue()
    engine.output_queue = Queue()
    seq = SimpleNamespace(id=1)
    batch = SimpleNamespace(req_ids=[1], num_scheduled_tokens=[4])
    engine.scheduler = SimpleNamespace(
        has_requests=lambda: True,
        schedule=lambda: (batch, {1: seq}),
        metrics=Mock(),
        running=[seq],
        postprocess=lambda *a, **kw: [],
        publish_kv_events=Mock(),
    )
    engine.runner_mgr = Mock()
    engine.runner_mgr.call_func.return_value = [14]
    called = "prefill_forward" if role == "prefill" else "forward"
    assert engine._process_engine_step()
    engine.runner_mgr.call_func.assert_called_once_with(called, batch, wait_out=True)
    assert {"schedule", "record_forward", "runner_forward", "postprocess"} <= set(
        labels
    )
    if role == "prefill":
        assert {"apply_assignments", "prefill_handoff"} <= set(labels)
    else:
        assert "publish_kv_events" in labels


def _event(name, ts, duration, **kwargs):
    return {
        "ph": "X",
        "name": name,
        "ts": ts,
        "dur": duration,
        "pid": 1,
        "tid": 2,
        **kwargs,
    }


def _trace(root, role, base, events, end_shift_ns=0):
    import gzip

    path = root / f"{role}.pt.trace.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as dest:
        json.dump(
            {
                "metadata": {"traceEvents": "other"},
                "traceEvents": [
                    _event(traces._CLOCK_START, base, 1),
                    *events,
                    _event(traces._CLOCK_END, base + 200, 1),
                ],
            },
            dest,
        )
    path.with_suffix(".gz.clock.json").write_text(
        json.dumps(
            {
                "capture_id": "sample",
                "role": role,
                "hostname": "host",
                "dp_rank": 0,
                "tp_rank": 0 if role == "runner" else None,
                "pp_rank": None,
                "expected_runners": 1 if role == "engine" else None,
                "monotonic_ns": 5_000_000,
                "uncertainty_ns": 500,
                "end": {
                    "monotonic_ns": 5_200_000 + end_shift_ns,
                    "uncertainty_ns": 500,
                },
            }
        ),
        encoding="utf-8",
    )


def test_merge_aligns_tracks_and_measures_gpu_idle(tmp_path):
    phase = traces._ENGINE
    _trace(
        tmp_path,
        "engine",
        1000,
        [
            _event(phase + "step", 1020, 40),
            _event(phase + "runner_forward", 1040, 10),
            _event(phase + "dp_sync", 1060, 10),
            _event(phase + "step", 1070, 90),
            _event(phase + "runner_forward", 1085, 60),
        ],
    )
    _trace(tmp_path, "runner", 2000, [_event("kernel", 2100, 15, cat="kernel")])

    _, engine, runners = next(traces.captures(tmp_path))
    output = tmp_path / "merged.json"
    assert traces.merge(engine, runners, output, summary=True) == pytest.approx(2)
    events = json.loads(output.read_text(encoding="utf-8"))["traceEvents"]
    assert {(e["pid"], e["args"]["name"]) for e in events if e["ph"] == "M"} == {
        (1, "dp0 EngineCore"),
        (2, "dp0 Runner tp0"),
    }
    assert next(e for e in events if e["name"] == "kernel")["ts"] == 5100
    (step,) = json.loads(output.with_suffix(".summary.json").read_text())["steps"]
    assert step["gpu_idle_us"] == 85
    assert step["phases"]["runner_forward"]["gpu_idle_overlap_us"] == 45
    assert step["phases"]["dp_sync"]["gpu_idle_overlap_us"] == 10

    traces.merge(engine, runners, output, window=(0.11, 0.01))
    events = json.loads(output.read_text(encoding="utf-8"))["traceEvents"]
    assert next(e for e in events if e["name"] == "kernel")["dur"] == 5


def test_merge_rejects_clock_drift(tmp_path):
    _trace(tmp_path, "engine", 1000, [])
    _trace(tmp_path, "runner", 2000, [], end_shift_ns=200_000)
    _, engine, runners = next(traces.captures(tmp_path))
    with pytest.raises(ValueError, match="clock anchor error"):
        traces.merge(engine, runners, tmp_path / "merged.json")


def test_merge_skips_runners_on_other_nodes(tmp_path):
    _trace(tmp_path, "engine", 1000, [])
    _trace(tmp_path, "runner", 2000, [])
    remote = tmp_path / "remote.pt.trace.json.gz"
    remote.write_bytes((tmp_path / "runner.pt.trace.json.gz").read_bytes())
    clock = json.loads((tmp_path / "runner.pt.trace.json.gz.clock.json").read_text())
    clock.update(hostname="other", tp_rank=1)
    remote.with_suffix(".gz.clock.json").write_text(json.dumps(clock))
    _, _, runners = next(traces.captures(tmp_path))
    assert [runner.clock["hostname"] for runner in runners] == ["host"]
