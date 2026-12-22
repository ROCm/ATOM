# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 step kernel's TP (``kernels.dims.TP``) follows the serving config's tensor_parallel_size."""

import importlib
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

import atom.config as atom_config_mod
from atom.models.deepseek_v41.mono.gfx1250 import config as g_config

_DIMS = "atom.models.deepseek_v41.mono.gfx1250.kernels.dims"


@pytest.fixture
def restore_config():
    saved = atom_config_mod._current_atom_config
    yield
    atom_config_mod._current_atom_config = saved
    importlib.reload(importlib.import_module(_DIMS))


def _dims_with(tp):
    atom_config_mod.set_current_atom_config(SimpleNamespace(tensor_parallel_size=tp))
    return importlib.reload(importlib.import_module(_DIMS))


@pytest.mark.parametrize("tp", [4, 8])
def test_tp_follows_serving_config(restore_config, tp):
    d = _dims_with(tp)
    assert d.TP == tp
    # every per-rank width is derived from it, as the hand-edited TP8 builds had them
    assert d.HEADS == d.Q_HEADS // tp
    assert d.GROUPS == d.O_GROUPS // tp
    assert d.MOE_I == d.MOE_INTER // tp
    assert d.VR == d.VOCAB // tp
    assert d.RECV_SLOTS == d.TP_REGIONS * tp
    assert d.RECV_TAIL == (2 << 20) * max(1, tp // 4)


def test_tp4_without_a_serving_config(restore_config):
    atom_config_mod._current_atom_config = None
    d = importlib.reload(importlib.import_module(_DIMS))
    assert d.TP == 4


def test_supported_tp_is_the_built_set_not_the_config():
    assert g_config.SUPPORTED_TP == (4, 8)


def test_peek_current_atom_config(restore_config):
    atom_config_mod._current_atom_config = None
    assert atom_config_mod.peek_current_atom_config() is None
    cfg = SimpleNamespace(tensor_parallel_size=8)
    atom_config_mod.set_current_atom_config(cfg)
    assert atom_config_mod.peek_current_atom_config() is cfg


def test_config_reexports_the_dims_tp(restore_config):
    # gfx1250/runner.py imports TP from config (as it always did)
    d = _dims_with(8)
    cfg = importlib.reload(g_config)
    assert cfg.TP == d.TP == 8
    assert cfg.TP in cfg.SUPPORTED_TP
