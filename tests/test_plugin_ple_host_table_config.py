# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`PluginConfig.ple_host_table` under SGLang: the operator passed
`--ple-offload-embedding`, SGLang runs one tensor-parallel rank and its in-effect
load format reaches `model.load_weights` (ATOM's loader). CPU only: the decision
is a pure function of the two flags and the load format `runtime_context` reads.
"""

import sys
import types
from enum import Enum
from types import SimpleNamespace

import pytest

from atom.plugin.config import (
    SGLANG_ATOM_LOAD_FORMATS,
    PluginConfig,
    _sglang_load_format,
    _sglang_ple_host_table,
    _sglang_weight_cache_mode,
)

# Written out, not read from the implementation: each is a `LoadFormat` that
# SGLang's DefaultModelLoader serves (loader.py, tag v0.5.22) and so calls
# `model.load_weights` with.
EXPECTED_LOAD_FORMATS = {
    "auto",
    "pt",
    "safetensors",
    "npcache",
    "fastsafetensors",
    "instanttensor",
}


class _LoadFormat(str, Enum):
    """Shaped like SGLang's `LoadFormat`: the string is the member's `.value`."""

    AUTO = "auto"
    SAFETENSORS = "safetensors"
    DUMMY = "dummy"
    SHARDED_STATE = "sharded_state"
    REMOTE_INSTANCE = "remote_instance"


_MISSING = object()


class _LoaderClass:
    """A loader class as `load_format`, which SGLang builds the loader from."""


@pytest.fixture
def runtime_context(monkeypatch):
    """A stub `sglang.srt.runtime_context` whose `get_model().load_format` is
    `resolve(load_format, weight_cache_mode)`; `resolve(error)` makes `get_model()`
    raise, and `_MISSING` leaves that field off the object."""
    state = {}

    def get_model():
        if isinstance(state["model"], Exception):
            raise state["model"]
        return state["model"]

    module = types.ModuleType("sglang.srt.runtime_context")
    module.get_model = get_model
    for name, mod in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.runtime_context", module),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    def resolve(load_format, weight_cache_mode="off"):
        if isinstance(load_format, Exception):
            state["model"] = load_format
            return
        fields = {"load_format": load_format, "weight_cache_mode": weight_cache_mode}
        state["model"] = SimpleNamespace(
            **{name: value for name, value in fields.items() if value is not _MISSING}
        )

    return resolve


def test_the_field_is_off_by_default():
    assert PluginConfig().ple_host_table is False


def test_the_supported_load_formats_are_exactly_the_expected_six():
    assert len(SGLANG_ATOM_LOAD_FORMATS) == len(EXPECTED_LOAD_FORMATS)
    assert set(SGLANG_ATOM_LOAD_FORMATS) == EXPECTED_LOAD_FORMATS


@pytest.mark.parametrize("load_format", sorted(EXPECTED_LOAD_FORMATS))
def test_a_loader_atom_runs_with_offload_on_asks_for_the_host_table(
    runtime_context, load_format
):
    runtime_context(load_format)
    assert _sglang_ple_host_table(True, 1) is True
    runtime_context(load_format.upper())
    assert _sglang_ple_host_table(True, 1) is True


@pytest.mark.parametrize("load_format", [_LoadFormat.AUTO, _LoadFormat.SAFETENSORS])
def test_an_enum_load_format_is_read_by_its_value(runtime_context, load_format):
    runtime_context(load_format)
    assert _sglang_ple_host_table(True, 1) is True


@pytest.mark.parametrize("offload", [None, False])
def test_a_real_load_without_offload_does_not_ask(runtime_context, offload):
    runtime_context("auto")
    assert _sglang_ple_host_table(offload, 1) is False


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_more_than_one_tp_rank_does_not_ask_and_says_why(
    runtime_context, caplog, tp_size
):
    runtime_context("auto")
    with caplog.at_level("INFO", logger="atom"):
        assert _sglang_ple_host_table(True, tp_size) is False
    assert f"tp_size={tp_size}" in caplog.text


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
def test_a_load_that_may_skip_load_weights_does_not_ask_with_offload_on(
    runtime_context, caplog, load_format
):
    runtime_context(load_format)
    with caplog.at_level("INFO", logger="atom"):
        assert _sglang_ple_host_table(True, 1) is False
    assert "load format" in caplog.text


def test_the_weight_cache_off_with_the_other_conditions_asks(runtime_context):
    runtime_context("auto", "off")
    assert _sglang_weight_cache_mode() == "off"
    assert _sglang_ple_host_table(True, 1) is True


@pytest.mark.parametrize("weight_cache_mode", ["daemon", "client", "", None])
def test_a_weight_cache_that_is_not_off_does_not_ask_and_says_why(
    runtime_context, caplog, weight_cache_mode
):
    """SGLang's IPC cache loader maps the daemon's weights and skips
    load_weights, while `get_model().load_format` stays `auto`."""
    runtime_context("auto", weight_cache_mode)
    with caplog.at_level("INFO", logger="atom"):
        assert _sglang_ple_host_table(True, 1) is False
    assert "weight cache mode" in caplog.text


def test_an_sglang_without_a_weight_cache_mode_keeps_the_table_off(
    runtime_context, caplog
):
    runtime_context("auto", _MISSING)
    assert _sglang_weight_cache_mode() is None
    with caplog.at_level("INFO", logger="atom"):
        assert _sglang_ple_host_table(True, 1) is False
    assert "weight cache mode" in caplog.text


def test_without_offload_the_load_format_is_not_read(runtime_context):
    runtime_context(RuntimeError())
    assert _sglang_ple_host_table(None, 1) is False


def test_the_in_effect_load_format_is_the_one_read(runtime_context):
    runtime_context("remote")
    assert _sglang_load_format() == "remote"


def test_an_unreadable_load_format_keeps_the_table_off(runtime_context, caplog):
    runtime_context(ValueError("config namespace 'model' not published"))
    assert _sglang_load_format() is None
    with caplog.at_level("INFO", logger="atom"):
        assert _sglang_ple_host_table(True, 1) is False
    assert "unreadable" in caplog.text


def test_an_sglang_without_runtime_context_keeps_the_table_off(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", None)
    assert _sglang_load_format() is None
    assert _sglang_weight_cache_mode() is None
    assert _sglang_ple_host_table(True, 1) is False
