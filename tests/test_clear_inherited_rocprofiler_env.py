# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``clear_inherited_rocprofiler_env`` keeps what rocprofiler-register exports
with C ``setenv`` (as HIP initializes) out of a spawned child's environment."""

import ctypes
import multiprocessing
import os

from atom.process_env import (
    _ROCPROFILER_INHERITED_ENVS,
    clear_inherited_rocprofiler_env,
)


def _child_env(queue):
    queue.put({name: os.environ.get(name) for name in _ROCPROFILER_INHERITED_ENVS})


def _spawned_child_env():
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_child_env, args=(queue,))
    proc.start()
    env = queue.get(timeout=120)
    proc.join(timeout=120)
    assert proc.exitcode == 0
    return env


def _c_setenv(name, value):
    # As rocprofiler-register does it: C setenv, which os.environ does not see.
    libc = ctypes.CDLL(None)
    libc.setenv.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    assert libc.setenv(name.encode(), value.encode(), 1) == 0


def test_child_starts_without_c_level_rocprofiler_env():
    try:
        for name in _ROCPROFILER_INHERITED_ENVS:
            _c_setenv(name, "librocprofiler-sdk.so.1")
            assert name not in os.environ
        # Without the call the child inherits them: what this test guards.
        assert all(_spawned_child_env().values())
        clear_inherited_rocprofiler_env()
        assert _spawned_child_env() == dict.fromkeys(_ROCPROFILER_INHERITED_ENVS)
    finally:
        clear_inherited_rocprofiler_env()
