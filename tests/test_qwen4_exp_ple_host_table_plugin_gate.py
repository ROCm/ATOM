# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where the PLE n-gram table goes under a framework plugin (SGLang).

`_host_table_available()` keeps the table in HBM when the framework's own loader
is a dummy one or when `--ple-offload-embedding` is off, and only a real load
with the flag on moves it to page-locked host memory. CPU only: the device and
the arch checks are faked.
"""

from enum import Enum
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

from atom.utils import envs


@pytest.fixture(scope="module")
def ple_layer():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.qwen4_exp.ple_layer")


class _LoadFormat(str, Enum):
    """Shaped like SGLang's `LoadFormat`: the string is the member's `.value`."""

    AUTO = "auto"
    DUMMY = "dummy"
    SHARDED_STATE = "sharded_state"
    REMOTE_INSTANCE = "remote_instance"


@pytest.fixture
def gate(monkeypatch, ple_layer):
    """`_host_table_available()` on a validated ROCm device with UVA on, under a
    plugin whose `plugin_config` is `gate(plugin_config)`'s argument."""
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

    def available(plugin_config):
        config = SimpleNamespace(plugin_config=plugin_config, load_dummy=None)
        monkeypatch.setattr(ple_layer, "get_current_atom_config", lambda: config)
        return ple_layer._host_table_available()

    return available


def _plugin(load_format, offload):
    return SimpleNamespace(
        sglang_load_config=SimpleNamespace(load_format=load_format),
        sglang_ple_offload_embedding=offload,
    )


def test_a_plugin_without_a_load_config_keeps_the_table_in_hbm(gate):
    assert gate(None) is False
    assert gate(SimpleNamespace()) is False
    assert gate(SimpleNamespace(sglang_load_config=None)) is False
    assert (
        gate(
            SimpleNamespace(sglang_load_config=None, sglang_ple_offload_embedding=True)
        )
        is False
    )


class _LoaderClass:
    """A loader class as `load_format`, which SGLang builds the loader from."""


@pytest.mark.parametrize(
    "load_format",
    [
        "dummy",
        "DUMMY",
        _LoadFormat.DUMMY,
        "sharded_state",
        _LoadFormat.SHARDED_STATE,
        "remote_instance",
        _LoadFormat.REMOTE_INSTANCE,
        "remote",
        "gguf",
        None,
        "",
        _LoaderClass,
    ],
)
def test_a_load_that_may_skip_load_weights_keeps_the_table_in_hbm_with_the_flag_on(
    gate, load_format
):
    assert gate(_plugin(load_format, True)) is False


@pytest.mark.parametrize("offload", [None, False])
@pytest.mark.parametrize("load_format", ["auto", _LoadFormat.AUTO])
def test_a_real_load_keeps_the_table_in_hbm_unless_offload_is_asked(
    gate, load_format, offload
):
    assert gate(_plugin(load_format, offload)) is False


@pytest.mark.parametrize(
    "load_format",
    ["auto", _LoadFormat.AUTO, "pt", "safetensors", "npcache", "fastsafetensors"],
)
def test_a_real_load_with_offload_on_puts_the_table_on_the_host(gate, load_format):
    assert gate(_plugin(load_format, True)) is True


def test_the_host_table_still_needs_uva_a_validated_arch_and_a_real_load(
    gate, monkeypatch, ple_layer
):
    plugin = _plugin("auto", True)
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
