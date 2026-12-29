# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:gc_pause_seconds`: each collection queued by its callback, observed by
the flush, installed once in every engine core and ModelRunner worker."""

import gc
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from prometheus_client import CollectorRegistry

from atom.metrics import gc_pause
from atom.metrics.gc_pause import GCPauseMetrics

with stubbed_aiter():
    from atom.model_engine import async_proc, engine_core


def _pauses(registry, suffix, generation, process="p"):
    return registry.get_sample_value(
        f"atom:gc_pause_seconds_{suffix}",
        {"process": process, "generation": generation},
    )


@pytest.fixture
def not_installed(monkeypatch):
    """A process that has installed nothing; drops what a test installs."""
    monkeypatch.setattr(gc_pause, "_installed", None)
    yield
    gc.callbacks[:] = [cb for cb in gc.callbacks if not isinstance(cb, GCPauseMetrics)]


def test_a_pause_is_observed_by_generation_only_at_the_flush():
    registry, now = CollectorRegistry(), [50.0]
    metrics = GCPauseMetrics("p", registry=registry, clock=lambda: now[0])
    for generation in "012":  # every generation's child exists before a pause
        assert _pauses(registry, "count", generation) == 0

    metrics("start", {"generation": 1})
    now[0] += 0.125
    metrics("stop", {"generation": 1, "collected": 3, "uncollectable": 0})
    assert _pauses(registry, "count", "1") == 0

    metrics.flush()
    assert _pauses(registry, "count", "1") == 1
    assert _pauses(registry, "sum", "1") == pytest.approx(0.125)
    assert _pauses(registry, "count", "0") == _pauses(registry, "count", "2") == 0


def test_the_callback_never_observes():
    """A collection can run inside the client's non-reentrant lock."""

    class _NoObserve:
        def observe(self, seconds):
            raise AssertionError("observed inside a collection")

    metrics = GCPauseMetrics("p", registry=CollectorRegistry())
    metrics._by_generation = [_NoObserve()] * 3
    metrics("start", {"generation": 0})
    metrics("stop", {"generation": 0})
    with pytest.raises(AssertionError, match="observed inside"):
        metrics.flush()


def test_a_stop_without_its_start_is_not_a_pause():
    registry = CollectorRegistry()
    metrics = GCPauseMetrics("p", registry=registry)
    metrics("stop", {"generation": 0})
    metrics.flush()
    assert _pauses(registry, "count", "0") == 0


def test_a_full_collection_is_timed_as_generation_2():
    registry = CollectorRegistry()
    metrics = GCPauseMetrics("p", registry=registry)
    gc.callbacks.append(metrics)
    try:
        gc.collect()
    finally:
        gc.callbacks.remove(metrics)
    metrics.flush()
    assert _pauses(registry, "count", "2") >= 1
    assert _pauses(registry, "sum", "2") > 0


@pytest.fixture
def started_threads(not_installed, monkeypatch, tmp_path):
    """A process with a metrics directory; the options of each thread it starts."""
    started = []

    class _Thread:
        def __init__(self, **options):
            self.options = options

        def start(self):
            started.append(self.options)

    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    monkeypatch.setattr(gc_pause.threading, "Thread", _Thread)
    return started


def _install(monkeypatch, process):
    registry = CollectorRegistry()
    monkeypatch.setattr(
        gc_pause,
        "GCPauseMetrics",
        lambda process: GCPauseMetrics(process, registry=registry),
    )
    return gc_pause.install_gc_pause_metrics(process), registry


def test_install_is_once_a_process_with_one_flush_thread(started_threads, monkeypatch):
    first, _ = _install(monkeypatch, "EngineCore")
    assert _install(monkeypatch, "EngineCore/TP0")[0] is first
    assert sum(cb is first for cb in gc.callbacks) == 1
    assert [o["name"] for o in started_threads] == ["gc-pause-metrics"]
    assert started_threads[0]["daemon"] is True


def test_the_flush_thread_observes_each_second_and_outlives_a_failed_flush(
    started_threads, monkeypatch, caplog
):
    metrics, registry = _install(monkeypatch, "p")
    gc.callbacks.remove(metrics)  # this process's own collections stay out
    [thread] = started_threads

    class _Stop(Exception):
        pass

    def fail(seconds):
        raise OSError("metrics directory removed")

    metrics._by_generation[1] = SimpleNamespace(observe=fail)
    slept = []

    def sleep(seconds):
        """Each round's pause is of its own generation: 0, 1 (failing), 2."""
        slept.append(seconds)
        if len(slept) > 3:
            raise _Stop
        metrics("start", {})
        metrics("stop", {"generation": len(slept) - 1})

    monkeypatch.setattr(gc_pause.time, "sleep", sleep)
    with pytest.raises(_Stop):
        thread["target"](*thread["args"])
    assert slept == [1.0] * 4
    assert [_pauses(registry, "count", g) for g in "012"] == [1, 0, 1]
    assert caplog.text.count("GC pause metrics: flush failed") == 1


def test_install_without_a_metrics_directory_does_nothing(not_installed, monkeypatch):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    before = list(gc.callbacks)
    assert gc_pause.install_gc_pause_metrics("EngineCore") is None
    assert gc.callbacks == before


def test_install_never_fails_startup(not_installed, monkeypatch, tmp_path):
    def unavailable(process):
        raise OSError("metrics directory removed")

    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    monkeypatch.setattr(gc_pause, "GCPauseMetrics", unavailable)
    assert gc_pause.install_gc_pause_metrics("EngineCore") is None
    assert gc_pause._installed is None


def _patch_process_setup(monkeypatch, module):
    """What an engine core or a worker does to its own process, not to this
    test's; the labels it installs the metrics under."""
    installed = []
    monkeypatch.setattr("atom.utils.enable_orphan_reaping", lambda: None)
    for helper in ("set_process_title", "tune_gc", "maybe_attach_gc_debug_callback"):
        monkeypatch.setattr(module, helper, lambda *args: None)
    monkeypatch.setattr(module, "install_gc_pause_metrics", installed.append)
    return installed


def test_an_engine_core_is_labelled_by_its_process_name(monkeypatch):
    """`_setup_engine_process`, which every `run_engine` calls."""
    installed = _patch_process_setup(monkeypatch, engine_core)
    monkeypatch.setattr(engine_core.EngineCore, "_process_name", "")
    engine_core.EngineCore._setup_engine_process("EngineCore_PP3")
    assert installed == ["EngineCore_PP3"]


class _QueueReached(Exception):
    """The worker's constructor got as far as its broadcast queue."""


@pytest.mark.parametrize(
    "pp, pp_rank, dp, dp_rank, process",
    [
        (8, 3, 1, 0, "EngineCore_PP3/TP0"),
        (1, 0, 2, 1, "EngineCore_DP1/DP1TP0"),
        (1, 0, 1, 0, "EngineCore/TP0"),
    ],
)
def test_a_worker_is_labelled_under_its_engine_core(
    monkeypatch, pp, pp_rank, dp, dp_rank, process
):
    def queue_reached(*args):
        raise _QueueReached

    installed = _patch_process_setup(monkeypatch, async_proc)
    monkeypatch.setattr(async_proc, "local_device_index", lambda config, rank: rank)
    monkeypatch.setattr(async_proc, "numa_bind_to_node", lambda gpu, label: None)
    monkeypatch.setattr(async_proc, "cap_worker_threads", lambda config: None)
    monkeypatch.setattr(
        async_proc, "MessageQueue", SimpleNamespace(create_from_handle=queue_reached)
    )
    config = SimpleNamespace(
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=pp_rank,
            data_parallel_size=dp,
            data_parallel_rank=dp_rank,
        ),
    )
    with pytest.raises(_QueueReached):
        async_proc.AsyncIOProc(
            "TP0", None, 0, "x.Runner", 0, None, None, config, rpc_output_addr="ipc://x"
        )
    assert installed == [process]
