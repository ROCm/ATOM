# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A torch profiler run turns rocprofiler-register back on for its workers."""

import logging
import os

import pytest

from atom.utils.rocprofiler import (
    ROCPROFILER_REGISTER_ENABLED,
    enable_rocprofiler_for_torch_profiler,
)


def test_explicit_zero_is_turned_back_on_with_a_warning(caplog):
    env = {ROCPROFILER_REGISTER_ENABLED: "0"}
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert enable_rocprofiler_for_torch_profiler(env) is True
    assert env[ROCPROFILER_REGISTER_ENABLED] == "1"
    assert "queue signals" in caplog.text


@pytest.mark.parametrize("value", [None, "1", "true"])
def test_anything_but_zero_is_left_alone(value, caplog):
    env = {} if value is None else {ROCPROFILER_REGISTER_ENABLED: value}
    before = dict(env)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert enable_rocprofiler_for_torch_profiler(env) is False
    assert env == before
    assert caplog.text == ""


def test_defaults_to_the_process_environment(monkeypatch):
    monkeypatch.setenv(ROCPROFILER_REGISTER_ENABLED, "0")
    assert enable_rocprofiler_for_torch_profiler() is True
    assert os.environ[ROCPROFILER_REGISTER_ENABLED] == "1"
