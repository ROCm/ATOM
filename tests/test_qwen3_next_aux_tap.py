# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The aux tensor a Qwen3-Next / Qwen3.5 layer hands a drafter is the full
residual stream: under all-reduce + RMSNorm fusion the MLP output is TP-partial,
so `aux_hidden_state` reduces it before adding the residual."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

qwen3_next = None
qwen3_5 = None


@pytest.fixture(scope="module", autouse=True)
def kernel_imports():
    global qwen3_next, qwen3_5
    with atom_without_aiter() as load:
        qwen3_next = load("atom.models.qwen3_next")
        qwen3_5 = load("atom.models.qwen3_5")
        yield
    qwen3_next = None
    qwen3_5 = None


def _tap(monkeypatch, *, tp, mlp_reduces):
    reduced = []

    def all_reduce(x):
        reduced.append(x)
        return x * tp  # every rank holds the same partial in this fake

    monkeypatch.setattr(qwen3_next, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(qwen3_next, "tensor_model_parallel_all_reduce", all_reduce)
    layer = SimpleNamespace(mlp=SimpleNamespace(reduce_results=mlp_reduces))
    hidden, residual = torch.full((3, 4), 2.0), torch.full((3, 4), 5.0)
    out = qwen3_next.Qwen3NextDecoderLayer.aux_hidden_state(layer, (hidden, residual))
    return out, reduced


@pytest.mark.parametrize("mlp_reduces", [True, False])
def test_tp1_tap_is_hidden_plus_residual(monkeypatch, mlp_reduces):
    out, reduced = _tap(monkeypatch, tp=1, mlp_reduces=mlp_reduces)
    assert torch.equal(out, torch.full((3, 4), 7.0))
    assert reduced == []


def test_tp_partial_mlp_output_is_reduced_before_the_sum(monkeypatch):
    out, reduced = _tap(monkeypatch, tp=2, mlp_reduces=False)
    assert len(reduced) == 1
    assert torch.equal(out, torch.full((3, 4), 2.0 * 2 + 5.0))


def test_an_already_reduced_mlp_output_is_not_reduced_again(monkeypatch):
    out, reduced = _tap(monkeypatch, tp=2, mlp_reduces=True)
    assert reduced == []
    assert torch.equal(out, torch.full((3, 4), 7.0))


def test_first_layer_input_without_residual_is_taken_verbatim(monkeypatch):
    monkeypatch.setattr(qwen3_next, "get_tensor_model_parallel_world_size", lambda: 2)
    layer = SimpleNamespace(mlp=SimpleNamespace(reduce_results=False))
    hidden = torch.ones(2, 4)
    assert (
        qwen3_next.Qwen3NextDecoderLayer.aux_hidden_state(layer, (hidden, None))
        is hidden
    )


def test_qwen3_5_layers_share_the_reducing_tap():
    assert (
        qwen3_5.Qwen3_5DecoderLayer.aux_hidden_state
        is qwen3_next.Qwen3NextDecoderLayer.aux_hidden_state
    )


def test_both_mlp_kinds_record_whether_they_reduce():
    # The tap reads `mlp.reduce_results`; both MLP kinds a Qwen3-Next or
    # Qwen3.5 layer builds must store it (an attribute store, not only the
    # keyword they forward to down_proj).
    for cls in (qwen3_next.Qwen3NextMLP, qwen3_next.Qwen3NextSparseMoeBlock):
        assert "reduce_results" in cls.__init__.__code__.co_names, cls
