# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for the shuffled MLA KV layout switch (ATOM_MLA_KV_SHUFFLED). Its
# startup check, which imports attention_mla, is in
# tests/gpu/test_mla_kv_shuffled.py.

import pytest

from atom.utils import envs

_FLAGS = (
    "ATOM_MLA_KV_SHUFFLED",
    "ATOM_USE_TRITON_MLA",
    "ATOM_USE_TRITON_MLA_SHUFFLE_KV",
)


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, False),
        ({"ATOM_MLA_KV_SHUFFLED": "1"}, True),
        ({"ATOM_USE_TRITON_MLA": "1", "ATOM_USE_TRITON_MLA_SHUFFLE_KV": "1"}, True),
        ({"ATOM_USE_TRITON_MLA_SHUFFLE_KV": "1"}, False),
        ({"ATOM_USE_TRITON_MLA": "1"}, False),
    ],
)
def test_kv_shuffled_flag_mapping(monkeypatch, env, expected):
    for name in _FLAGS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert envs.ATOM_MLA_KV_SHUFFLED is expected
