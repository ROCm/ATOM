# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DSpark block read's fp8 q cast follows aiter's public Gluon gate,
called directly: an aiter without it is an error, not a silent bf16 read."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def dba():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attentions.dspark_block_attn")


def test_the_cast_asks_aiters_gate_with_the_reads_arguments(dba, monkeypatch):
    seen = []

    def gate(**kwargs):
        seen.append(kwargs)
        return kwargs["head_size"] == 64

    monkeypatch.setattr(
        dba, "ua", SimpleNamespace(unified_attention_gluon_supported=gate)
    )
    fp8 = torch.float8_e4m3fn
    assert dba.gluon_takes_pool_dtype_q(64, 1024, fp8)
    assert not dba.gluon_takes_pool_dtype_q(96, 1024, fp8)
    assert seen[0] == {
        "q_dtype": fp8,
        "kv_cache_dtype": fp8,
        "head_size": 64,
        "block_size": 1024,
        "head_size_v": 64,
        "shuffled_kv_cache": False,
        "softcap": 0.0,
        "use_alibi_slopes": False,
        "use_qq_bias": False,
        "all_decode": True,
        "sliding_window": False,
    }
    # A sliding-window draft's read asks for a windowed kernel.
    assert dba.gluon_takes_pool_dtype_q(64, 1024, fp8, window_left=2047)
    assert seen[-1]["sliding_window"] is True


def test_an_aiter_without_the_gate_raises(dba, monkeypatch):
    monkeypatch.setattr(dba, "ua", SimpleNamespace())
    with pytest.raises(AttributeError, match="unified_attention_gluon_supported"):
        dba.gluon_takes_pool_dtype_q(64, 1024, torch.float8_e4m3fn)
