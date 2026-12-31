# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`background_observer`: one thread a process observes what others queue."""

from unittest.mock import MagicMock

import pytest

from atom.metrics import background


def test_one_thread_observes_what_others_queued(monkeypatch, tmp_path, caplog):
    """Once a second, and only with a metrics directory. A failure loses its own
    observation, and only the first is logged."""
    thread = MagicMock()
    monkeypatch.setattr(background.threading, "Thread", thread)
    monkeypatch.setattr(background, "_observer", None)
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    assert background.background_observer() is None
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    observer = background.background_observer()
    assert background.background_observer() is observer
    thread.return_value.start.assert_called_once_with()
    assert thread.call_args.kwargs["daemon"] is True

    fail = MagicMock(side_effect=OSError("metrics directory removed"))
    observed, slept = [], []

    def observe(n):
        observed.append(n)
        observer.later(fail)
        observer.later(observe, n + 1)  # as a collection that starts here would

    def sleep(seconds):
        assert observed == list(range(len(slept)))
        slept.append(seconds)
        if len(slept) > 3:
            raise SystemExit

    observer.later(observe, 0)
    monkeypatch.setattr(background.time, "sleep", sleep)
    with pytest.raises(SystemExit):
        thread.call_args.kwargs["target"]()
    assert slept == [1.0] * 4
    assert caplog.text.count("A metric was not recorded") == 1
