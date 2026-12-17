# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`PluginConfig.ple_host_table` under SGLang: the framework runs ATOM's loader
(a load format that reaches `model.load_weights`) and the operator passed
`--ple-offload-embedding`. CPU only: the decision is a pure function of the two.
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
)


class _LoadFormat(str, Enum):
    """Shaped like SGLang's `LoadFormat`: the string is the member's `.value`."""

    AUTO = "auto"
    SAFETENSORS = "safetensors"
    DUMMY = "dummy"
    SHARDED_STATE = "sharded_state"
    REMOTE_INSTANCE = "remote_instance"


class _LoaderClass:
    """A loader class as `load_format`, which SGLang builds the loader from."""


def test_the_field_is_off_by_default():
    assert PluginConfig().ple_host_table is False


@pytest.mark.parametrize("load_format", list(SGLANG_ATOM_LOAD_FORMATS))
def test_a_loader_atom_runs_with_offload_on_asks_for_the_host_table(load_format):
    assert _sglang_ple_host_table(load_format, True) is True
    assert _sglang_ple_host_table(load_format.upper(), True) is True


@pytest.mark.parametrize("load_format", [_LoadFormat.AUTO, _LoadFormat.SAFETENSORS])
def test_an_enum_load_format_is_read_by_its_value(load_format):
    assert _sglang_ple_host_table(load_format, True) is True


@pytest.mark.parametrize("offload", [None, False])
@pytest.mark.parametrize("load_format", ["auto", _LoadFormat.AUTO])
def test_a_real_load_without_offload_does_not_ask(load_format, offload):
    assert _sglang_ple_host_table(load_format, offload) is False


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
def test_a_load_that_may_skip_load_weights_does_not_ask_with_offload_on(load_format):
    assert _sglang_ple_host_table(load_format, True) is False


@pytest.fixture
def runtime_context(monkeypatch):
    """A stub `sglang.srt.runtime_context` whose `get_model()` is `resolve(model)`'s
    result; `resolve(error)` makes it raise."""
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

    def resolve(model):
        state["model"] = model

    return resolve


def test_the_resolved_load_format_wins_over_the_raw_one(runtime_context):
    runtime_context(SimpleNamespace(load_format="remote"))
    args = SimpleNamespace(load_format="auto")
    assert _sglang_load_format(args) == "remote"


@pytest.mark.parametrize("model", [SimpleNamespace(load_format=None), RuntimeError()])
def test_the_raw_load_format_is_the_fallback(runtime_context, model):
    runtime_context(model)
    assert _sglang_load_format(SimpleNamespace(load_format="auto")) == "auto"


def test_an_sglang_without_runtime_context_falls_back_to_the_raw_load_format(
    monkeypatch,
):
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", None)
    assert _sglang_load_format(SimpleNamespace(load_format="auto")) == "auto"
