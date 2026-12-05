# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AITER_FLY_AR_PULL defaults to 1 for MiniMax-M3 at TP 4 on a gfx950 GPU; an
explicit value wins."""

import os
import sys
import types
from types import SimpleNamespace

import pytest

from atom import config as atom_config
from atom.process_env import setup_model_runner_process

PULL = "AITER_FLY_AR_PULL"


@pytest.mark.parametrize(
    "tp,arch,runtime,build,expected",
    [
        (4, "MiniMaxM3ForCausalLM", "gfx950", "gfx950", True),
        (4, "MiniMaxM3ForCausalLM", "gfx950", "gfx942", True),  # the live GPU decides
        (4, "MiniMaxM3ForCausalLM", "gfx942", "gfx950", False),
        (8, "MiniMaxM3ForCausalLM", "gfx950", "gfx950", False),
        (4, "LlamaForCausalLM", "gfx950", "gfx950", False),
    ],
)
def test_default(monkeypatch, tp, arch, runtime, build, expected):
    chip = types.ModuleType("aiter.jit.utils.chip_info")
    chip.get_gfx_runtime, chip.get_gfx = (lambda: runtime), (lambda: build)
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip)
    hf = SimpleNamespace(architectures=[arch], model_type="", text_config=None)
    cfg = SimpleNamespace(tensor_parallel_size=tp, hf_config=hf)
    assert atom_config.fly_ar_pull_default(cfg) is expected


@pytest.mark.parametrize(
    "explicit,fly_ar_pull,expected",
    [(None, True, "1"), (None, False, None), ("0", True, "0"), ("1", True, "1")],
)
def test_runner_setup(monkeypatch, explicit, fly_ar_pull, expected):
    for name in ("MASTER_ADDR", "MASTER_PORT", PULL):
        monkeypatch.setenv(name, "")  # so what the setup writes is undone too
        monkeypatch.delenv(name)
    if explicit is not None:
        monkeypatch.setenv(PULL, explicit)
    setup_model_runner_process(
        master_addr="127.0.0.1",
        master_port="8006",
        quick_reduce_int4=False,
        gluon_fused_ar=False,
        mono_poll_sleep_units=None,
        fly_ar_pull=fly_ar_pull,
    )
    assert os.environ.get(PULL) == expected
