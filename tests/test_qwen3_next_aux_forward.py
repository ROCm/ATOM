# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Qwen3Next auxiliary-state forward-path regressions."""

from __future__ import annotations

import dis
import sys
from types import ModuleType, SimpleNamespace

import torch
from aiter_stub import atom_under_stubs
from torch import nn


def _qwen3_next():
    with atom_under_stubs() as load:
        return load("atom.models.qwen3_next")


class _Layer(nn.Module):
    def __init__(self, layer_id: int):
        super().__init__()
        self.layer_id = layer_id

    def forward(self, positions, hidden_states, residual):
        del positions
        residual = torch.zeros_like(hidden_states) if residual is None else residual
        return hidden_states + self.layer_id, residual + 1

    def aux_hidden_state(self, output):
        hidden_states, residual = output
        return hidden_states + residual


class _IterableLayers(nn.Module):
    """Layer container that deliberately has no indexed interface."""

    def __init__(self, count: int):
        super().__init__()
        self._layers = nn.ModuleList(_Layer(index + 1) for index in range(count))

    def __iter__(self):
        return iter(self._layers)

    def __getitem__(self, _index):
        raise AssertionError("Qwen3Next forward must not index its layer container")


class _FinalNorm(nn.Module):
    def forward(self, hidden_states, residual):
        return hidden_states + residual, None


def _model(qwen3_next, aux_layers):
    model = qwen3_next.Qwen3NextModel.__new__(qwen3_next.Qwen3NextModel)
    nn.Module.__init__(model)
    model.start_layer = 0
    model.end_layer = 3
    model.layers = _IterableLayers(3)
    model.norm = _FinalNorm()
    model.get_input_embeddings = lambda _ids: torch.zeros(2, 4)
    model.aux_hidden_state_layers = aux_layers
    return model


def test_no_capture_forward_keeps_all_capture_work_off_hot_path(monkeypatch):
    qwen3_next = _qwen3_next()
    monkeypatch.setattr(
        qwen3_next,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = _model(qwen3_next, ())
    executed = []
    instructions = {
        instruction.offset: instruction.opname
        for instruction in dis.get_instructions(qwen3_next.Qwen3NextModel.forward)
    }

    def trace(frame, event, _arg):
        if frame.f_code is qwen3_next.Qwen3NextModel.forward.__code__:
            frame.f_trace_opcodes = True
            if event == "opcode":
                executed.append(instructions[frame.f_lasti])
        return trace

    sys.settrace(trace)
    try:
        output = qwen3_next.Qwen3NextModel.forward(
            model, torch.zeros(2, dtype=torch.long), torch.arange(2)
        )
    finally:
        sys.settrace(None)

    torch.testing.assert_close(output, torch.full((2, 4), 9.0))
    assert "BINARY_SUBSCR" not in executed
    assert "BUILD_LIST" not in executed
    assert "CONTAINS_OP" not in executed


def test_capture_forward_accepts_iterable_layers_and_uses_one_based_ids(monkeypatch):
    qwen3_next = _qwen3_next()
    monkeypatch.setattr(
        qwen3_next,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = _model(qwen3_next, (1, 3))

    output, aux = qwen3_next.Qwen3NextModel.forward(
        model, torch.zeros(2, dtype=torch.long), torch.arange(2)
    )

    torch.testing.assert_close(output, torch.full((2, 4), 9.0))
    assert len(aux) == 2
    torch.testing.assert_close(aux[0], torch.full((2, 4), 2.0))
    torch.testing.assert_close(aux[1], torch.full((2, 4), 9.0))


def test_qwen3_next_decoder_layer_materializes_its_completed_output():
    qwen3_next = _qwen3_next()
    layer = qwen3_next.Qwen3NextDecoderLayer.__new__(qwen3_next.Qwen3NextDecoderLayer)
    mlp_output = torch.tensor([[1.0, 2.0]])
    residual = torch.tensor([[10.0, 20.0]])

    actual = layer.aux_hidden_state((mlp_output, residual))

    torch.testing.assert_close(actual, torch.tensor([[11.0, 22.0]]))


def test_qwen35_keeps_its_fused_allreduce_aux_override(monkeypatch):
    with atom_under_stubs() as load:
        qwen35 = load("atom.models.qwen3_5")
    reduced = []
    # The TP all-reduce `materialize_aux_hidden_state` imports when it reduces.
    communication_op = ModuleType("aiter.dist.communication_op")
    communication_op.tensor_model_parallel_all_reduce = (
        lambda value: reduced.append(value) or value * 2
    )
    monkeypatch.setitem(sys.modules, "aiter.dist.communication_op", communication_op)
    layer = qwen35.Qwen3_5DecoderLayer.__new__(qwen35.Qwen3_5DecoderLayer)
    layer.fuse_allreduce_norm = True
    mlp_output = torch.tensor([[1.0, 2.0]])
    residual = torch.tensor([[10.0, 20.0]])

    actual = layer.aux_hidden_state((mlp_output, residual))

    assert len(reduced) == 1
    assert reduced[0] is mlp_output
    torch.testing.assert_close(actual, torch.tensor([[12.0, 24.0]]))
