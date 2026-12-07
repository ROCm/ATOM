# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import gzip
import json
import queue
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from atom.profiler import ProfilerSession
from atom.profiler.session import METADATA_KEY
from tools import merge_engine_runner_traces as traces


@pytest.fixture
def engine_modules():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.metrics import scheduler as metrics
        from atom.model_engine import (
            async_proc,
            block_manager,
            engine_core,
            engine_utility,
            scheduler,
        )
        from atom.profiler import engine as profiled

        yield SimpleNamespace(
            core=engine_core,
            utility=engine_utility,
            scheduler=scheduler,
            metrics=metrics,
            block_manager=block_manager,
            async_proc=async_proc,
            profiled=profiled,
        )


def test_traced_methods_exist_on_their_classes(engine_modules):
    m = engine_modules
    classes = {
        cls.__name__: cls
        for cls in (
            m.core.EngineCore,
            m.core.DPEngineCoreProc,
            m.core.PrefillEngineCore,
            m.utility.EngineUtilityHandler,
            m.scheduler.Scheduler,
            m.scheduler.PrefillScheduler,
            m.metrics.SchedulerMetrics,
            m.block_manager.BlockManager,
            m.async_proc.AsyncIOProcManager,
            queue.Queue,
        )
    }
    assert classes.keys() == m.profiled.TRACED_METHODS.keys()
    for name, methods in m.profiled.TRACED_METHODS.items():
        for method in methods:
            assert callable(getattr(classes[name], method)), (name, method)


def _engine(m, cls, scheduler_cls):
    engine = cls.__new__(cls)
    engine.utility_handler = m.utility.EngineUtilityHandler.__new__(
        m.utility.EngineUtilityHandler
    )
    engine.scheduler = scheduler_cls.__new__(scheduler_cls)
    engine.scheduler.metrics = m.metrics.SchedulerMetrics.__new__(
        m.metrics.SchedulerMetrics
    )
    engine.scheduler.block_manager = (
        m.block_manager.BlockManager.__new__(m.block_manager.BlockManager)
        if scheduler_cls is m.scheduler.Scheduler
        else None
    )
    engine.runner_mgr = m.async_proc.AsyncIOProcManager.__new__(
        m.async_proc.AsyncIOProcManager
    )
    engine.runner_mgr.outputs_queue = queue.Queue()
    engine.runner_mgr.call_func = Mock(return_value="out")
    return engine


def _wrapped(obj):
    return {name for name, value in vars(obj).items() if hasattr(value, "__wrapped__")}


def test_engine_spans_wrap_per_class_and_restore(engine_modules, monkeypatch):
    m = engine_modules
    labels = []
    record = m.profiled.profiler.record_function

    def recording(name):
        labels.append(name.removeprefix(m.profiled.ENGINE_PREFIX))
        return record(name)

    monkeypatch.setattr(m.profiled.profiler, "record_function", recording)
    engine = _engine(m, m.core.DPEngineCoreProc, m.scheduler.Scheduler)
    call_func = engine.runner_mgr.call_func
    remove = m.profiled.install_engine_spans(engine)
    assert {"_sync_dp_state", "_process_engine_step"} <= _wrapped(engine)
    assert "_apply_pending_assignments" not in _wrapped(engine)
    assert {"schedule", "postprocess"} <= _wrapped(engine.scheduler)
    assert _wrapped(engine.scheduler.block_manager) == {
        "complete_previous_checkpoint_batch"
    }
    engine.runner_mgr.outputs_queue.put(1)
    assert engine.runner_mgr.call_func("forward", 2, wait_out=True) == "out"
    assert engine.runner_mgr.outputs_queue.get() == 1
    assert labels == ["runner_mgr.call_func/forward", "runner_mgr.outputs_queue.get"]
    call_func.assert_called_once_with("forward", 2, wait_out=True)

    remove()
    assert engine.runner_mgr.call_func is call_func
    for obj in (engine, engine.scheduler, engine.runner_mgr.outputs_queue):
        assert not _wrapped(obj)

    prefill = _engine(m, m.core.PrefillEngineCore, m.scheduler.PrefillScheduler)
    m.profiled.install_engine_spans(prefill)
    assert "_apply_pending_assignments" in _wrapped(prefill)
    assert "_sync_dp_state" not in _wrapped(prefill)
    assert _wrapped(prefill.scheduler) == {"schedule", "publish_kv_events"}


def test_cpu_session_exports_engine_spans_and_clock(engine_modules, tmp_path):
    m = engine_modules
    engine = _engine(m, m.core.EngineCore, m.scheduler.Scheduler)
    session = ProfilerSession(
        tmp_path,
        "engine",
        [torch.profiler.ProfilerActivity.CPU],
        role="engine",
        dp_rank=2,
        install_spans=partial(m.profiled.install_engine_spans, engine),
    )
    assert not _wrapped(engine.runner_mgr.outputs_queue)
    session.start("capture")
    engine.runner_mgr.outputs_queue.put(1)
    engine.runner_mgr.outputs_queue.get()
    path = session.stop()
    assert not _wrapped(engine.runner_mgr.outputs_queue)
    assert path is not None
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    header = {}
    names = {e["name"] for e in traces.trace_events(path, header) if e["ph"] == "X"}
    clock = header[METADATA_KEY]
    assert clock["role"] == "engine"
    assert clock["capture_id"] == "capture"
    assert clock["dp_rank"] == 2 and clock["tp_rank"] is None
    assert clock["end"]["monotonic_ns"] > clock["monotonic_ns"]
    assert {
        "ATOM::engine/runner_mgr.outputs_queue.get",
        "ATOM::profiler/clock_anchor",
        "ATOM::profiler/clock_anchor_end",
    } <= names
    assert session.stop() is None


def test_utility_controls_both_sessions(engine_modules, tmp_path):
    utility = engine_modules.utility
    calls = Mock()
    session = calls.session
    session.capture_id = "capture"
    trace = tmp_path / "engine.pt.trace.json.gz"
    session.stop.return_value = trace
    result = {"trace_dir": str(tmp_path), "elapsed": 0.5}
    calls.runner.call_func.side_effect = [True, result]
    replies = queue.Queue()
    scheduler = SimpleNamespace(profile_active=False)
    handler = utility.EngineUtilityHandler(
        calls.runner, replies, scheduler=scheduler, profiler_session=session
    )

    handler._handle_start_profile({})
    assert scheduler.profile_active
    assert replies.get_nowait()[1]["result"] is True
    handler._handle_stop_profile({})
    assert not scheduler.profile_active
    assert replies.get_nowait()[1]["result"] == {**result, "engine_trace": str(trace)}
    assert calls.mock_calls == [
        call.session.start("capture"),
        call.runner.call_func("start_profiler", None, "capture", wait_out=True),
        call.runner.call_func("stop_profiler", wait_out=True),
        call.session.stop(),
    ]


def test_utility_cleans_up_on_failed_runner_rpc(engine_modules):
    utility = engine_modules.utility
    runner = Mock()
    session = Mock(capture_id=None)
    scheduler = SimpleNamespace(profile_active=False)
    handler = utility.EngineUtilityHandler(
        runner, queue.Queue(), scheduler=scheduler, profiler_session=session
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


@pytest.mark.parametrize(
    ("dp_size", "dp_local", "folder", "dp_rank"),
    [(1, 0, "engine", None), (2, 1, "dp1_engine", 1)],
)
def test_engine_session_follows_runner_naming(
    engine_modules, tmp_path, dp_size, dp_local, folder, dp_rank
):
    config = SimpleNamespace(
        torch_profiler_dir=str(tmp_path),
        pipeline_parallel_size=1,
        parallel_config=SimpleNamespace(
            data_parallel_rank_local=dp_local, data_parallel_size=dp_size
        ),
    )
    engine = SimpleNamespace(runner_mgr=SimpleNamespace(local_proc_num=4))
    session = engine_modules.profiled.engine_profiler_session(engine, config)
    assert session.out_dir == tmp_path / folder
    assert session.identity["dp_rank"] == dp_rank


def test_engine_core_hands_its_session_to_the_utility_handler():
    import ast
    from pathlib import Path

    source = Path(__file__).parents[1] / "atom" / "model_engine" / "engine_core.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    engine = next(n for n in tree.body if getattr(n, "name", "") == "EngineCore")
    init = next(n for n in engine.body if getattr(n, "name", "") == "__init__")
    (handler,) = [
        n
        for n in ast.walk(init)
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", "") == "EngineUtilityHandler"
    ]
    (session,) = [k.value for k in handler.keywords if k.arg == "profiler_session"]
    assert ast.unparse(session) == "engine_profiler_session(self, config)"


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


def _trace(root, role, base, events, end_shift_ns=0, file=None, **identity):
    clock = {
        "capture_id": "sample",
        "role": role,
        "hostname": "host",
        "dp_rank": 0,
        "tp_rank": 0 if role == "runner" else None,
        "pp_rank": None,
        "expected_runners": 1 if role == "engine" else None,
        "monotonic_ns": 5_000_000,
        "uncertainty_ns": 500,
        "end": {"monotonic_ns": 5_200_000 + end_shift_ns, "uncertainty_ns": 500},
        **identity,
    }
    dp, tp = clock["dp_rank"], clock["tp_rank"]
    if role == "engine":
        folder = "engine" if dp is None else f"dp{dp}_engine"
    else:
        folder = f"rank_{tp}" if dp is None else f"dp{dp}_tp{tp}"
    path = root / folder / f"{file or role}.pt.trace.json.gz"
    path.parent.mkdir(exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as dest:
        json.dump(
            {
                "metadata": {"traceEvents": "other"},
                METADATA_KEY: clock,
                "traceEvents": [
                    _event(traces._CLOCK_START, base, 1),
                    *events,
                    _event(traces._CLOCK_END, base + 200, 1),
                ],
            },
            dest,
        )


def _merged_events(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)["traceEvents"]


def test_merge_aligns_tracks_and_measures_gpu_idle(tmp_path):
    phase = traces._ENGINE
    _trace(
        tmp_path,
        "engine",
        1000,
        [
            _event(phase + traces._STEP, 1020, 40),
            _event(phase + "runner_mgr.call_func/forward", 1040, 10),
            _event(phase + "_sync_dp_state", 1060, 10),
            _event(phase + traces._STEP, 1070, 90),
            _event(phase + "runner_mgr.call_func/forward", 1085, 60),
        ],
    )
    _trace(tmp_path, "runner", 2000, [_event("kernel", 2100, 15, cat="kernel")])

    _, engine, runners = next(traces.captures(tmp_path))
    stem = tmp_path / "merged"
    assert traces.merge(engine, runners[0], stem, summary=True) == pytest.approx(2)
    events = _merged_events(tmp_path / "merged.json.gz")
    assert {(e["pid"], e["args"]["name"]) for e in events if e["ph"] == "M"} == {
        (1, "dp0_engine"),
        (2, "dp0_tp0"),
    }
    assert next(e for e in events if e["name"] == "kernel")["ts"] == 5100
    (step,) = json.loads((tmp_path / "merged.summary.json").read_text())["steps"]
    assert step["gpu_idle_us"] == 85
    assert step["phases"]["runner_mgr.call_func/forward"]["gpu_idle_overlap_us"] == 45
    assert step["phases"]["_sync_dp_state"]["gpu_idle_overlap_us"] == 10

    traces.merge(engine, runners[0], stem, window=(0.11, 0.01))
    events = _merged_events(tmp_path / "merged.json.gz")
    assert next(e for e in events if e["name"] == "kernel")["dur"] == 5


def test_merge_rejects_clock_drift(tmp_path):
    _trace(tmp_path, "engine", 1000, [])
    _trace(tmp_path, "runner", 2000, [], end_shift_ns=200_000)
    _, engine, runners = next(traces.captures(tmp_path))
    with pytest.raises(ValueError, match="clock anchor error"):
        traces.merge(engine, runners[0], tmp_path / "merged")


def test_merge_skips_runners_on_other_nodes(tmp_path):
    _trace(tmp_path, "engine", 1000, [])
    _trace(tmp_path, "runner", 2000, [])
    _trace(tmp_path, "runner", 2000, [], file="remote", hostname="other", tp_rank=1)
    _, _, runners = next(traces.captures(tmp_path))
    assert [runner.clock["hostname"] for runner in runners] == ["host"]


def test_merge_names_without_dp(tmp_path, monkeypatch):
    _trace(tmp_path, "engine", 1000, [], dp_rank=None)
    _trace(tmp_path, "runner", 2000, [], dp_rank=None)
    _, engine, runners = next(traces.captures(tmp_path))
    assert [t.name for t in (engine, *runners)] == ["engine", "rank_0"]
    monkeypatch.setattr(sys, "argv", ["merge", str(tmp_path)])
    traces.main()
    assert [p.name for p in (tmp_path / "merged").iterdir()] == [
        "rank_0_sample.json.gz"
    ]


def test_merge_writes_one_file_per_runner(tmp_path, monkeypatch):
    _trace(tmp_path, "engine", 1000, [], expected_runners=2)
    for tp in (0, 1):
        _trace(tmp_path, "runner", 2000, [_event(f"k{tp}", 2100, 5)], tp_rank=tp)
    monkeypatch.setattr(sys, "argv", ["merge", str(tmp_path)])
    traces.main()
    merged = sorted((tmp_path / "merged").iterdir())
    assert [p.name for p in merged] == [
        "dp0_tp0_sample.json.gz",
        "dp0_tp1_sample.json.gz",
    ]
    for tp, path in enumerate(merged):
        events = _merged_events(path)
        assert {e["args"]["name"] for e in events if e["ph"] == "M"} == {
            "dp0_engine",
            f"dp0_tp{tp}",
        }
        assert {e["name"] for e in events if e["name"].startswith("k")} == {f"k{tp}"}
