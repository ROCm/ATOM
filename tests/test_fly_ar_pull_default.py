# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AITER's pull all-reduce + Gemma RMSNorm is on by default for MiniMax-M3 at
TP 4 on gfx950, and an explicit AITER_FLY_AR_PULL keeps deciding."""

import os
import sys
import types
from types import SimpleNamespace

import pytest

from atom import config as atom_config
from atom.process_env import setup_model_runner_process

PULL = "AITER_FLY_AR_PULL"


def _config(tp: int, arch: str):
    hf = SimpleNamespace(architectures=[arch], model_type="", text_config=None)
    return SimpleNamespace(tensor_parallel_size=tp, hf_config=hf)


@pytest.fixture
def gfx(monkeypatch):
    chip = types.ModuleType("aiter.jit.utils.chip_info")
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip)

    def set_arch(name: str, build: str | None = None):
        # The runtime arch decides; the build arch (GPU_ARCHS) may differ.
        chip.get_gfx_runtime = lambda: name
        chip.get_gfx = lambda: build or name

    return set_arch


@pytest.mark.parametrize(
    "tp,arch,gfx_name,expected",
    [
        (4, "MiniMaxM3ForCausalLM", "gfx950", True),
        (8, "MiniMaxM3ForCausalLM", "gfx950", False),
        (4, "MiniMaxM3ForCausalLM", "gfx942", False),
        (4, "LlamaForCausalLM", "gfx950", False),
    ],
)
def test_default_only_for_m3_tp4_gfx950(gfx, tp, arch, gfx_name, expected):
    gfx(gfx_name)
    assert atom_config.fly_ar_pull_default(_config(tp, arch)) is expected


@pytest.mark.parametrize(
    "runtime,build,expected",
    [("gfx950", "gfx942", True), ("gfx942", "gfx950", False)],
)
def test_the_live_gpu_decides_not_the_build_arch(gfx, runtime, build, expected):
    # e.g. an MI355X worker built with GPU_ARCHS='gfx950;gfx942'
    gfx(runtime, build)
    cfg = _config(4, "MiniMaxM3ForCausalLM")
    assert atom_config.fly_ar_pull_default(cfg) is expected


def _setup(fly_ar_pull: bool):
    setup_model_runner_process(
        master_addr="127.0.0.1",
        master_port="8006",
        quick_reduce_int4=False,
        gluon_fused_ar=False,
        mono_poll_sleep_units=None,
        fly_ar_pull=fly_ar_pull,
    )


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("MASTER_ADDR", "MASTER_PORT", PULL):
        monkeypatch.setenv(name, "")  # so what the setup writes is undone too
        monkeypatch.delenv(name)


def test_runner_setup_turns_pull_on(clean_env):
    _setup(True)
    assert os.environ[PULL] == "1"


def test_runner_setup_leaves_pull_alone_when_not_defaulted(clean_env):
    _setup(False)
    assert PULL not in os.environ


@pytest.mark.parametrize("explicit", ["0", "1"])
def test_explicit_value_wins(clean_env, monkeypatch, explicit):
    monkeypatch.setenv(PULL, explicit)
    _setup(True)
    assert os.environ[PULL] == explicit
