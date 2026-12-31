# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`setup_process_gc`: one callback times each collection of a serving process,
for `atom:gc_pause_seconds` and the ATOM_GC_DEBUG log, under its own labels."""

import gc
from types import SimpleNamespace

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
    """A process with an observer that only the test flushes, and a registry of
    its own; what `setup_process_gc` did to it is undone."""
    thresholds, callbacks = gc.get_threshold(), list(gc.callbacks)
    observer, registry = BackgroundObserver(), CollectorRegistry()
    monkeypatch.setattr(gc_pause, "background_observer", lambda: observer)
    recorder = gc_pause.gc_pause_recorder
    monkeypatch.setattr(
        gc_utils,
        "gc_pause_recorder",
        lambda *args, **ranks: recorder(*args, **ranks, registry=registry),
    )
    monkeypatch.delenv("ATOM_GC_DEBUG", raising=False)

    def setup(*args, **ranks):
        """The one callback it installs, detached: this process's own
        collections stay out of the test."""
        gc_utils.setup_process_gc(*args, **ranks)
        [callback] = gc.callbacks[len(callbacks) :]
        gc.callbacks.remove(callback)
        return callback

    yield SimpleNamespace(setup=setup, flush=observer.flush, registry=registry)
    gc.callbacks[:] = callbacks
    gc.set_threshold(*thresholds)


def _pauses(registry, suffix):
    """{generation: value} of the process's series."""
    return {
        int(s.labels["generation"]): s.value
        for metric in registry.collect()
        for s in metric.samples
        if s.name == f"atom:gc_pause_seconds_{suffix}"
    }


def test_what_an_observation_queues_waits_for_the_next_flush():
    """As a collection does that starts while an observation is made."""
    observer, seen = BackgroundObserver(), []

    def observe(n):
        seen.append(n)
        observer.later(observe, n + 1)

    observer.later(observe, 0)
    observer.flush()
    assert seen == [0]
    observer.flush()
    assert seen == [0, 1]


def test_a_pause_is_queued_in_the_collection_and_observed_by_the_flush(
    process, monkeypatch
):
    """A collection can run inside the client's non-reentrant lock."""
    now = [50.0]
    monkeypatch.setattr(gc_utils.time, "perf_counter", lambda: now[0])
    callback = process.setup("ctx", "engine_core")
    callback("start", {"generation": 1})
    now[0] += 0.125
    callback("stop", {"generation": 1, "collected": 3, "uncollectable": 0})
    assert _pauses(process.registry, "count") == {0: 0, 1: 0, 2: 0}
    process.flush()
    assert _pauses(process.registry, "count") == {0: 0, 1: 1, 2: 0}
    assert _pauses(process.registry, "sum") == {0: 0, 1: 0.125, 2: 0}


def test_the_debug_log_is_the_same_callback_and_outside_the_pause(process, monkeypatch):
    now, logged = [50.0], []
    monkeypatch.setattr(gc_utils.time, "perf_counter", lambda: now[0])

    def slow(seconds, value=None):
        now[0] += seconds
        return value

    monkeypatch.setattr(
        gc_utils.gc, "get_objects", lambda generation: slow(10.0, [0] * 7)
    )
    monkeypatch.setenv("ATOM_GC_DEBUG", "1")
    callback = process.setup("DP1TP0", "model_runner")
    monkeypatch.setattr(
        gc_utils.logger, "info", lambda *args: slow(20.0, logged.append(args))
    )
    callback("start", {"generation": 2})
    now[0] += 0.5
    callback("stop", {"generation": 2, "collected": 3, "uncollectable": 0})
    process.flush()
    assert _pauses(process.registry, "sum")[2] == 0.5
    [(line, *values)] = logged
    assert line % tuple(values) == (
        "[gc] DP1TP0: gen-2 took 500.00 ms, reclaimed 3 of 7 tracked"
    )


def test_a_callback_installed_inside_a_collection_skips_its_stop(process):
    callback = process.setup("ctx", "engine_core")
    callback("stop", {"generation": 0, "collected": 0, "uncollectable": 0})
    process.flush()
    assert _pauses(process.registry, "count") == {0: 0, 1: 0, 2: 0}


def test_a_full_collection_is_timed_as_generation_2(process):
    callback = process.setup("ctx", "engine_core")
    gc.callbacks.append(callback)
    gc.collect()
    gc.callbacks.remove(callback)
    process.flush()
    assert _pauses(process.registry, "count")[2] == 1
    assert _pauses(process.registry, "sum")[2] > 0


@pytest.mark.parametrize("debug", [False, True])
def test_the_setup_sets_the_policy_and_attaches_only_what_is_used(
    process, monkeypatch, debug
):
    """Without a metrics directory: the thresholds, and a callback to log."""
    monkeypatch.setattr(gc_pause, "background_observer", lambda: None)
    monkeypatch.setenv("ATOM_GC_THRESHOLD", "701,11,12")
    monkeypatch.setenv("ATOM_GC_DEBUG", str(int(debug)))
    logged = []
    monkeypatch.setattr(gc_utils.logger, "info", lambda *args: logged.append(args))
    before = list(gc.callbacks)
    gc_utils.setup_process_gc("ctx", "api_server")
    assert gc.get_threshold() == (701, 11, 12)
    added = gc.callbacks[len(before) :]
    gc.callbacks[:] = before
    assert len(added) == debug
    logged.clear()
    for callback in added:
        callback("start", {"generation": 0})
        callback("stop", {"generation": 0, "collected": 0, "uncollectable": 0})
    assert [line for line, *_ in logged] == [
        "[gc] %s: gen-%d took %.2f ms, reclaimed %s of %d tracked"
    ] * debug


def test_without_the_debug_log_a_collection_is_timed_and_no_more(process, monkeypatch):
    """The callback runs on every collection of a server: counting the tracked
    objects or writing a line each time is the debug log's price."""
    callback = process.setup("ctx", "engine_core")

    def refuse(*args):
        raise AssertionError("only under ATOM_GC_DEBUG")

    monkeypatch.setattr(gc_utils.gc, "get_objects", refuse)
    monkeypatch.setattr(gc_utils.logger, "info", refuse)
    callback("start", {"generation": 0})
    callback("stop", {"generation": 0, "collected": 0, "uncollectable": 0})
    process.flush()
    assert _pauses(process.registry, "count")[0] == 1


# -- Labels --------------------------------------------------------------------


class _SetUp(Exception):
    """The process got as far as its GC policy."""


def _labels(monkeypatch, start):
    """The labels under which the process that `start` enters is timed."""
    seen = []

    def setup(context, process, **ranks):
        seen.append({"process": process, **ranks})
        raise _SetUp

    monkeypatch.setattr("atom.utils.enable_orphan_reaping", lambda: None)
    monkeypatch.setattr(engine_core.EngineCore, "_process_name", "")
    for module in (engine_core, async_proc):
        monkeypatch.setattr(module, "set_process_title", lambda *args: None)
        monkeypatch.setattr(module, "setup_process_gc", setup)
    with pytest.raises(_SetUp):
        start()
    return seen[0]


def _config(pp=1, pp_rank=0, dp=1, dp_rank=0, rapidserve=False, is_decode=False):
    return SimpleNamespace(
        pipeline_parallel_size=pp,
        enable_rapidserve=rapidserve,
        disagg_is_decode=is_decode,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=pp_rank,
            data_parallel_size=dp,
            data_parallel_rank=dp_rank,
        ),
    )


def _engine(engine_cls, config, tp=2):
    """How an engine core's process and each of its workers' start."""
    yield lambda: engine_cls.run_engine(config, "in", "out")
    for rank in range(tp):
        yield lambda rank=rank: async_proc.AsyncIOProc(
            "w", None, 0, "x.Runner", rank, None, None, config, rpc_output_addr="ipc://"
        )


def test_no_two_processes_of_a_deployment_share_a_series(monkeypatch):
    engine_cls = engine_core.EngineCore
    dp_and_pp = [
        start
        for pp_rank in (0, 1)
        for dp_rank in (0, 1, 2)
        for start in _engine(engine_cls, _config(2, pp_rank, 3, dp_rank))
    ]
    halves = (
        (engine_core.PrefillEngineCore, _config(rapidserve=True)),
        (engine_core.DecodeEngineCore, _config(rapidserve=True, is_decode=True)),
    )
    rapidserve = [start for half in halves for start in _engine(*half)]
    names = ("process", "dp_rank", "pp_rank", "tp_rank", "engine_role")
    for starts, one in (
        (dp_and_pp, ("model_runner", 2, 1, 0, "default")),
        (rapidserve, ("engine_core", 0, 0, "", "decode")),
    ):
        seen = [_labels(monkeypatch, start) for start in starts]
        series = {tuple(labels[name] for name in names) for labels in seen}
        assert len(series) == len(starts) and one in series


def test_the_series_carry_the_labels(process):
    ranks = {"dp_rank": 3, "pp_rank": 1, "tp_rank": 0, "engine_role": "decode"}
    process.setup("ctx", "model_runner", **ranks)
    [labels] = {
        tuple(s.labels[name] for name in ("process", *ranks))
        for metric in process.registry.collect()
        for s in metric.samples
    }
    assert labels == ("model_runner", "3", "1", "0", "decode")
