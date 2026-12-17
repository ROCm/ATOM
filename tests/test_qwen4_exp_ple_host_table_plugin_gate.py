# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where the PLE n-gram table goes under a framework plugin (SGLang).

`_host_table_available()` keeps the table in HBM unless the plugin's neutral
`ple_host_table` field asks for the host (see test_plugin_ple_host_table_config.py)
and the process runs with `HSA_USERPTR_FOR_PAGED_MEM=0`, so the page-locked table
is not userptr memory that compaction migrates. CPU only: the device and the
arch checks are faked.
"""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

from atom.plugin.config import PluginConfig
from atom.process_env import HOST_MEMORY_ENV
from atom.utils import envs


@pytest.fixture(scope="module")
def ple_layer():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.qwen4_exp.ple_layer")


@pytest.fixture
def gate(monkeypatch, ple_layer):
    """`_host_table_available()` on a validated ROCm device with UVA on, the
    GTT-backed host memory env set, under a plugin whose `plugin_config` is
    `gate(plugin_config)`'s argument."""
    fake_torch = SimpleNamespace(
        version=SimpleNamespace(hip="7.0"),
        empty=lambda *args, **kwargs: SimpleNamespace(
            device=SimpleNamespace(type="cuda")
        ),
    )
    monkeypatch.setattr(ple_layer, "torch", fake_torch)
    monkeypatch.setattr(ple_layer, "is_plugin_mode", lambda: True)
    monkeypatch.setattr(envs, "ATOM_ENGRAM_UVA", True, raising=False)
    monkeypatch.setattr(ple_layer, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setenv(HOST_MEMORY_ENV, "0")

    def available(plugin_config):
        config = SimpleNamespace(plugin_config=plugin_config, load_dummy=None)
        monkeypatch.setattr(ple_layer, "get_current_atom_config", lambda: config)
        return ple_layer._host_table_available()

    return available


def _plugin(ple_host_table):
    return PluginConfig(ple_host_table=ple_host_table)


@pytest.mark.parametrize("plugin_config", [None, PluginConfig(), _plugin(False)])
def test_a_plugin_that_does_not_ask_keeps_the_table_in_hbm(gate, plugin_config):
    assert gate(plugin_config) is False


@pytest.mark.parametrize(
    ("plugin_config", "reason"),
    [(None, "no plugin_config"), (_plugin(False), "ple_host_table off")],
)
def test_the_refusal_names_its_cause(gate, caplog, plugin_config, reason):
    with caplog.at_level("INFO", logger="atom"):
        assert gate(plugin_config) is False
    assert f"in HBM (plugin mode, {reason}" in caplog.text


def test_a_dummy_load_says_so(gate, monkeypatch, ple_layer, caplog):
    config = SimpleNamespace(plugin_config=_plugin(True), load_dummy="zero")
    monkeypatch.setattr(ple_layer, "get_current_atom_config", lambda: config)
    with caplog.at_level("INFO", logger="atom"):
        assert ple_layer._host_table_available() is False
    assert "in HBM (dummy load)" in caplog.text


def test_a_plugin_that_asks_puts_the_table_on_the_host(gate):
    assert gate(_plugin(True)) is True


@pytest.mark.parametrize("value", ["1", "", "true"])
def test_without_gtt_host_memory_the_table_stays_in_hbm(gate, monkeypatch, value):
    monkeypatch.setenv(HOST_MEMORY_ENV, value)
    assert gate(_plugin(True)) is False


def test_with_the_host_memory_env_unset_the_table_stays_in_hbm(gate, monkeypatch):
    monkeypatch.delenv(HOST_MEMORY_ENV, raising=False)
    assert gate(_plugin(True)) is False


def test_the_host_table_still_needs_uva_a_validated_arch_and_a_real_load(
    gate, monkeypatch, ple_layer
):
    plugin = _plugin(True)
    assert gate(plugin) is True
    monkeypatch.setattr(envs, "ATOM_ENGRAM_UVA", False, raising=False)
    assert gate(plugin) is False
    monkeypatch.setattr(envs, "ATOM_ENGRAM_UVA", True, raising=False)
    monkeypatch.setattr(ple_layer, "get_gfx_runtime", lambda: "gfx90a")
    assert gate(plugin) is False
    monkeypatch.setattr(ple_layer, "get_gfx_runtime", lambda: "gfx942")
    assert gate(plugin) is True
    config = SimpleNamespace(plugin_config=plugin, load_dummy="zero")
    monkeypatch.setattr(ple_layer, "get_current_atom_config", lambda: config)
    assert ple_layer._host_table_available() is False
