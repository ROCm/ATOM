# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`background_observer`: one thread a process observes what others queue."""

import pytest

from atom.metrics import background


@pytest.fixture
def started_threads(monkeypatch, tmp_path):
    """A process with a metrics directory and no observer yet; the options of
    each thread it starts."""
    started = []

    class _Thread:
        def __init__(self, **options):
            self.options = options

        def start(self):
            started.append(self.options)

    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    monkeypatch.setattr(background.threading, "Thread", _Thread)
    monkeypatch.setattr(background, "_observer", None)
    return started


def test_a_process_has_one_observer_and_only_with_a_metrics_directory(
    started_threads, monkeypatch, tmp_path
):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR")
    assert background.background_observer() is None
    assert started_threads == []
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    observer = background.background_observer()
    assert background.background_observer() is observer
    [thread] = started_threads
    assert thread["daemon"] is True


def test_the_thread_observes_each_second_and_warns_once_of_failures(
    started_threads, monkeypatch, caplog
):
    observer = background.background_observer()
    observed, slept = [], []

    class _Stop(Exception):
        pass

    def fail(value):
        raise OSError("metrics directory removed")

    def sleep(seconds):
        """The first two rounds have a failing observation before a good one."""
        assert len(observed) == len(slept), "observed outside the thread's round"
        slept.append(seconds)
        if len(slept) > 3:
            raise _Stop
        if len(slept) < 3:
            observer.later(fail, "lost")
        observer.later(observed.append, len(slept))

    monkeypatch.setattr(background.time, "sleep", sleep)
    [thread] = started_threads
    with pytest.raises(_Stop):
        thread["target"]()
    assert slept == [1.0] * 4
    assert observed == [1, 2, 3]
    assert caplog.text.count("A metric was not recorded") == 1
