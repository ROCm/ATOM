# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`setup_process_gc`: the one callback that times a serving process's collections."""

import functools
import gc
import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from aiter_stub import stubbed_aiter
from prometheus_client import CollectorRegistry

from atom.metrics import gc_pause
from atom.metrics.background import BackgroundObserver
from atom.utils import gc_utils

with stubbed_aiter():
    from atom.model_engine import async_proc, engine_core


@pytest.fixture
def process(monkeypatch):
    """`setup` returns the callbacks added; only the test flushes the observer."""
    thresholds, callbacks = gc.get_threshold(), list(gc.callbacks)
    observer, registry = BackgroundObserver(), CollectorRegistry()
    monkeypatch.setattr(gc_pause, "background_observer", lambda: observer)
    recorder = functools.partial(gc_pause.gc_pause_recorder, registry=registry)
    monkeypatch.setattr(gc_utils, "gc_pause_recorder", recorder)

    def setup(*args, **ranks):
        gc_utils.setup_process_gc(*args, **ranks)
        added = gc.callbacks[len(callbacks) :]
        gc.callbacks[:] = callbacks  # not for this process's own collections
        return added

    yield SimpleNamespace(setup=setup, flush=observer.flush, registry=registry)
    gc.set_threshold(*thresholds)


LABELS = {"frontend": "worker1", "dp_rank": "3", "pp_rank": "1", "tp_rank": "0"}


def _pauses(registry, suffix):
    """The process's value of each generation."""
    labels = {"process": "model_runner", "engine_role": "", **LABELS}
    name = f"atom:gc_pause_seconds_{suffix}"
    return [registry.get_sample_value(name, labels | {"generation": g}) for g in "012"]


@pytest.mark.parametrize("debug", [False, True])
def test_a_pause_holds_nothing_the_debug_log_costs(process, monkeypatch, debug):
    """It is queued, as a collection can run inside the client's lock."""
    now, slow = [50.0], []

    def takes_10s(value):
        now[0] += 10.0
        slow.append(value)
        return value

    monkeypatch.setenv("ATOM_GC_DEBUG", str(int(debug)))
    monkeypatch.setattr(gc_utils.time, "perf_counter", lambda: now[0])
    [callback] = process.setup("DP3TP0", "model_runner", **LABELS)
    monkeypatch.setattr(gc_utils.gc, "get_objects", lambda _: takes_10s([0] * 7))
    monkeypatch.setattr(
        gc_utils.logger, "info", lambda line, *args: takes_10s(line % args)
    )
    ended = {"generation": 1, "collected": 3, "uncollectable": 0}
    callback("stop", ended)  # of the collection it was installed in: not timed
    callback("start", {"generation": 1})
    now[0] += 0.5
    callback("stop", ended)
    assert _pauses(process.registry, "count") == [0, 0, 0]
    process.flush()
    assert _pauses(process.registry, "count") == [0, 1, 0]
    assert _pauses(process.registry, "sum") == [0, 0.5, 0]
    line = "[gc] DP3TP0: gen-1 took 500.00 ms, reclaimed 3 of 7 tracked"
    assert slow == ([[0] * 7, line] if debug else [])


def test_without_a_metrics_directory_it_only_logs(process, monkeypatch, caplog):
    assert len(process.setup("ctx", "api_server")) == 1  # with one, and no ranks
    monkeypatch.setattr(gc_pause, "background_observer", lambda: None)
    monkeypatch.setenv("ATOM_GC_THRESHOLD", "701,11,12")
    assert process.setup("ctx", "api_server") == []
    assert gc.get_threshold() == (701, 11, 12)  # with neither of the two
    monkeypatch.setenv("ATOM_GC_DEBUG", "1")
    caplog.set_level("INFO", "atom")
    [callback] = process.setup("ctx", "api_server")
    callback("start", {"generation": 0})
    callback("stop", {"generation": 0, "collected": 0, "uncollectable": 0})
    assert "[gc] ctx: gen-0 took" in caplog.text


def test_the_interpreters_full_collection_is_timed_as_generation_2(process):
    [callback] = process.setup("ctx", "model_runner", **LABELS)
    gc.callbacks.append(callback)
    gc.collect()
    gc.callbacks.remove(callback)
    process.flush()
    assert _pauses(process.registry, "sum")[2] > 0


def test_no_two_processes_of_a_deployment_share_a_series(monkeypatch):
    """Each engine core and its two workers, under DP with PP and under RapidServe."""
    setup = MagicMock(side_effect=SystemExit)  # a process gets as far as its GC policy
    monkeypatch.setattr("atom.utils.enable_orphan_reaping", lambda: None)
    monkeypatch.setattr(engine_core.EngineCore, "_process_name", "")
    for module in (engine_core, async_proc):
        monkeypatch.setattr(module, "set_process_title", lambda *args: None)
        monkeypatch.setattr(module, "setup_process_gc", setup)

    def start(engine_cls, pp_rank=0, dp_rank=0):
        ranks = {"pipeline_parallel_rank": pp_rank, "data_parallel_rank": dp_rank}
        config = SimpleNamespace(
            pipeline_parallel_size=2,
            enable_rapidserve=engine_cls is not engine_core.EngineCore,
            disagg_is_decode=engine_cls is engine_core.DecodeEngineCore,
            parallel_config=SimpleNamespace(data_parallel_size=3, **ranks),
        )
        with pytest.raises(SystemExit):
            engine_cls.run_engine(config, "in", "out")
        for rank in (0, 1):
            args = ("w", None, 0, "x.Runner", rank, None, None, config)
            with pytest.raises(SystemExit):
                async_proc.AsyncIOProc(*args, rpc_output_addr="ipc://")

    for pp_rank, dp_rank in itertools.product((0, 1), (0, 1, 2)):
        start(engine_core.EngineCore, pp_rank, dp_rank)
    start(engine_core.PrefillEngineCore)
    start(engine_core.DecodeEngineCore)  # its own entry, then its two workers'
    seen = [(call.args[1], *call.kwargs.items()) for call in setup.call_args_list]
    assert len(seen) == len(set(seen)) == 24
    worker = {"dp_rank": 2, "pp_rank": 1, "tp_rank": 0, "engine_role": "default"}
    assert ("model_runner", *worker.items()) in seen
    assert seen[-3][0] == "engine_core" and seen[-3][-1] == ("engine_role", "decode")
