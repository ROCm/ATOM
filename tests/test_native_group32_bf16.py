# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_NATIVE_GROUP32_BF16 runs native group32 FP8 linears (DeepSeek-V4.1's
dense layers) in BF16, dequantized at load, as an RL rollout serving a BF16
trainer's weights does; a weight sync then copies them."""

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def linear():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.linear")


def test_the_switch_runs_group32_linears_in_bf16(linear, monkeypatch):
    monkeypatch.setenv("ATOM_NATIVE_GROUP32_BF16", "1")
    assert linear.native_group32_runs_bf16()


@pytest.mark.parametrize("value", ["", "0", "off"])
def test_the_switch_is_off_unless_set(linear, monkeypatch, value):
    from atom.utils import envs

    monkeypatch.setenv("ATOM_NATIVE_GROUP32_BF16", value)
    assert not envs.ATOM_NATIVE_GROUP32_BF16
