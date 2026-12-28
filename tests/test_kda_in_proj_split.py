# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KDA_INPROJ_SPLIT_ROWS: a Kimi KDA layer's fused input projection as two
GEMMs gives the columns the one GEMM gives."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

HEADS, HEAD_DIM, HIDDEN = 2, 4, 6
LP = HEADS * HEAD_DIM
kimi = None


@pytest.fixture(scope="module", autouse=True)
def imported_modules():
    global kimi
    with atom_without_aiter() as load:
        kimi = load("atom.models.kimi_k3.model")
        yield
    kimi = None


@pytest.fixture
def layer(monkeypatch):
    calls = []

    def mm(x, weight, bias=None, otype=None):
        calls.append(weight.shape[0])
        return (x.float() @ weight.float().t()).to(torch.bfloat16)

    monkeypatch.setattr(kimi, "tgemm", SimpleNamespace(mm=mm))
    weight = torch.randn(4 * LP + HEADS + HEAD_DIM, HIDDEN).to(torch.bfloat16)

    class InProj:
        bias = None

        def __call__(self, x, x_scale=None):
            return mm(x, self.weight)

    in_proj = InProj()
    in_proj.weight = weight
    kda = kimi.KimiKDAAttention.__new__(kimi.KimiKDAAttention)
    torch.nn.Module.__init__(kda)
    kda.local_proj_size, kda.num_local_heads, kda.head_dim = LP, HEADS, HEAD_DIM
    kda.fuse_f_a_quant = False
    object.__setattr__(kda, "in_proj", in_proj)
    object.__setattr__(kda, "f_b_proj", lambda f_a: f_a * 2)
    return kda, calls


@pytest.mark.parametrize(
    "least, rows, split",
    [("0", 9, False), ("8", 7, False), ("8", 8, True), ("8", 9, True)],
)
def test_split_projection_gives_the_fused_columns(
    layer, monkeypatch, least, rows, split
):
    kda, calls = layer
    x = torch.randn(rows, HIDDEN).to(torch.bfloat16)
    monkeypatch.delenv("ATOM_KDA_INPROJ_SPLIT_ROWS", raising=False)
    want = kda._project_in(x, None)
    assert calls == [4 * LP + HEADS + HEAD_DIM]
    calls.clear()
    monkeypatch.setenv("ATOM_KDA_INPROJ_SPLIT_ROWS", least)
    got = kda._project_in(x, None)
    assert calls == ([4 * LP, HEADS + HEAD_DIM] if split else [sum(calls)])
    shapes = [(rows, 3 * LP), (rows, LP), (rows, HEADS), (rows, HEAD_DIM)]
    for a, b, shape in zip(want, got, shapes, strict=True):
        assert a.shape == shape and torch.equal(a, b)
        assert b.stride(-1) == 1  # the conv reads q|k|v by row stride


def test_a_quantized_input_keeps_the_one_gemm(layer, monkeypatch):
    kda, calls = layer
    monkeypatch.setenv("ATOM_KDA_INPROJ_SPLIT_ROWS", "1")
    kda._run_in_proj(torch.randn(3, HIDDEN).to(torch.bfloat16), torch.ones(3, 1))
    assert len(calls) == 1
