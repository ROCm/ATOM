# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM's worker subprocesses start on PyTorch's default allocator, under each
of the three names torch 2.10 reads its settings from: `run_grpo.sh` sets
expandable segments under two of them.

The launch is faked: no vLLM import, no GPU, no subprocess."""

from __future__ import annotations

import subprocess
import tempfile

import pytest
from atomrl.core.config import VLLMConfig
from atomrl.engine.inference.vllm_engine import VLLMEngine
from atomrl.engine.inference.vllm_teacher_engine import VllmTeacherEngine

ALLOCATOR_VARS = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
)


class Launched(Exception):
    """Stops a start path at its worker's launch."""


@pytest.fixture
def launch_env(tmp_path, monkeypatch):
    """The environment the next worker launch is given."""
    for name in ALLOCATOR_VARS:
        monkeypatch.setenv(name, "expandable_segments:True")
    # The FIFO pair goes under tmp_path.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    env = {}

    def popen(cmd, **kwargs):
        env.update(kwargs["env"])
        raise Launched

    monkeypatch.setattr(subprocess, "Popen", popen)
    return env


@pytest.mark.parametrize("online", ["1", "0"], ids=["async-worker", "inline-worker"])
def test_rollout_workers_start_on_pytorchs_default_allocator(
    launch_env, monkeypatch, online
):
    monkeypatch.setenv("LUMEN_VLLM_ASYNC", online)

    with pytest.raises(Launched):
        VLLMEngine(config=VLLMConfig(gpu_id=3), model_name="model")._start_worker()

    assert launch_env["CUDA_VISIBLE_DEVICES"] == "3"
    assert not set(ALLOCATOR_VARS) & set(launch_env)


def test_the_teacher_starts_on_pytorchs_default_allocator(launch_env):
    with pytest.raises(Launched):
        VllmTeacherEngine("model", [0, 1]).start()

    assert launch_env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert not set(ALLOCATOR_VARS) & set(launch_env)
