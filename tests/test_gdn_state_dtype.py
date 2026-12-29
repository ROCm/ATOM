# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen3.5/3.8 GDN temporal state stays at the model dtype unless the engine
config's ``hf_overrides`` asks for another one (the RL rollout's opt-in)."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

gdn_attn = None
GDNStateMixin = None


@pytest.fixture(scope="module", autouse=True)
def gdn_module():
    """The GDN module under the AITER stand-ins in the CPU job; a GPU host
    keeps the real kernels."""
    global gdn_attn, GDNStateMixin
    with atom_without_aiter() as load:
        gdn_attn = load("atom.model_ops.attentions.gdn_attn")
        GDNStateMixin = gdn_attn.GDNStateMixin
        yield


def _builder(model_type="qwen3_5_text", declared=None, overrides=None):
    builder = object.__new__(GDNStateMixin)
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            torch_dtype=torch.bfloat16,
            hf_overrides=overrides,
            hf_config=SimpleNamespace(
                model_type=model_type,
                mamba_ssm_dtype=declared,
            ),
        )
    )
    return builder


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3_5_moe_text"])
@pytest.mark.parametrize("declared", [None, "float32", "bfloat16"])
def test_serving_ignores_the_checkpoints_declared_state_dtype(model_type, declared):
    got = _builder(model_type, declared)._state_dtypes()
    assert got == (torch.bfloat16, torch.bfloat16)


@pytest.mark.parametrize(
    ("override", "expected"),
    [("float32", torch.float32), ("bfloat16", torch.bfloat16)],
)
def test_hf_override_picks_the_temporal_state_dtype(override, expected):
    builder = _builder(declared="bfloat16", overrides={"mamba_ssm_dtype": override})
    assert builder._state_dtypes() == (torch.bfloat16, expected)


@pytest.mark.parametrize("override", ["fp32", "float16", "auto"])
def test_unsupported_override_is_refused(override):
    with pytest.raises(ValueError):
        _builder(overrides={"mamba_ssm_dtype": override})._state_dtypes()


def test_unrelated_overrides_leave_the_dtype_alone():
    got = _builder(overrides={"foo": 1})._state_dtypes()
    assert got == (torch.bfloat16, torch.bfloat16)


def test_one_alias_table_for_every_gdn_state_dtype_reader():
    from atom.model_ops.qwen4_exp import qsa_cache_rules

    assert gdn_attn.GDN_STATE_DTYPES is qsa_cache_rules.GDN_STATE_DTYPES
