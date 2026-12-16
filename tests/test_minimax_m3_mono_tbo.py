# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 mono under TBO, in the CPU job too (AITER stubbed there): its mono
routes inside the model, under `UBatchWrapper`, so prefill-only TBO keeps it
(`refuse_prefill_tbo=False`); decode TBO does not."""

import sys

import pytest
from aiter_stub import _drop, atom_without_aiter
from minimax_m3_mono_config import atom_config


@pytest.fixture(scope="module")
def modules():
    before = set(sys.modules)
    with atom_without_aiter() as load:
        yield (
            load("atom.models.minimax_m3.mono.dispatch"),
            load("atom.mono.runtime.deployment"),
        )
    for name in set(sys.modules) - before:
        if name.startswith(("atom.models.minimax_m3", "atom.mono")):
            _drop(name)


@pytest.fixture
def dispatch(modules, monkeypatch):
    dispatch, deployment = modules
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    return dispatch


def test_prefill_only_tbo_keeps_mono(dispatch):
    assert dispatch._config_refusal(atom_config(enable_tbo=True)) is None


def test_decode_tbo_refuses_mono(dispatch):
    why = dispatch._config_refusal(atom_config(enable_tbo=True, enable_tbo_decode=True))
    assert "decode TBO" in why
