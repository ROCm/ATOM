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

_ABI = "atom.models.deepseek_v41.mono.gfx1250.abi"


@pytest.fixture
def restore_config():
    saved = atom_config_mod._current_atom_config
    yield
    atom_config_mod._current_atom_config = saved
    importlib.reload(importlib.import_module(_ABI))


def _abi_with(tp):
    atom_config_mod.set_current_atom_config(SimpleNamespace(tensor_parallel_size=tp))
    return importlib.reload(importlib.import_module(_ABI))


@pytest.mark.parametrize("tp", [4, 8])
def test_tp_follows_serving_config(restore_config, tp):
    assert _abi_with(tp).TP == tp


def test_tp4_without_a_serving_config(restore_config):
    atom_config_mod._current_atom_config = None
    assert importlib.reload(importlib.import_module(_ABI)).TP == 4


def test_abi_constants_of_another_tp_are_refused(restore_config, tmp_path, monkeypatch):
    from atom.mono.runtime.consensus import MonoUnsupported

    a = _abi_with(4)
    (tmp_path / "manifest.json").write_text('{"abi_constants": {"tp": 8}}')
    monkeypatch.setattr(a, "PREBUILT_DIR", str(tmp_path))
    with pytest.raises(MonoUnsupported):
        a.constants()
    assert not a.available()


def test_missing_manifest_is_a_refusal_not_an_import_error(
    restore_config, tmp_path, monkeypatch
):
    a = _abi_with(4)
    monkeypatch.setattr(a, "PREBUILT_DIR", str(tmp_path))
    assert not a.available() and "manifest" in a.unavailable_reason()


def test_supported_tp_is_the_built_set_not_the_config():
    assert g_config.SUPPORTED_TP == (4, 8)


def test_peek_current_atom_config(restore_config):
    atom_config_mod._current_atom_config = None
    assert atom_config_mod.peek_current_atom_config() is None
    cfg = SimpleNamespace(tensor_parallel_size=8)
    atom_config_mod.set_current_atom_config(cfg)
    assert atom_config_mod.peek_current_atom_config() is cfg
