# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Full target-forward regression for DeepSeek EAGLE3 auxiliary taps."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import torch
from aiter_stub import atom_under_stubs
from torch import nn


def _deepseek():
    with atom_under_stubs() as load:
        return load("atom.models.deepseek_v2")


def _eagle3():
    with atom_under_stubs() as load:
        return load("atom.models.eagle3_deepseek_mla")


def test_deepseek_target_aux_taps_feed_eagle3_draft_forward(
    monkeypatch,
):
    deepseek = _deepseek()
    eagle3 = _eagle3()
    hidden_size = 8
    reduced = []

    def all_reduce(value):
        reduced.append(value.clone())
        return value + 1000

    # The TP all-reduce `materialize_aux_hidden_state` imports when it reduces.
    communication_op = ModuleType("aiter.dist.communication_op")
    communication_op.tensor_model_parallel_all_reduce = all_reduce
    monkeypatch.setitem(sys.modules, "aiter.dist.communication_op", communication_op)
    monkeypatch.setattr(
        deepseek,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.layer_idx = index
            self.hidden_size = hidden_size
            self.fuse_ar_input_norm = index in {1, 31, 60}

        def forward(self, positions, hidden_states, residual):
            del positions
            carried = torch.zeros_like(hidden_states) if residual is None else residual
            return hidden_states + self.layer_idx + 1, carried + 0.25

        def aux_hidden_state(self, output):
            return deepseek.DeepseekV2DecoderLayer.aux_hidden_state(self, output)

    class FinalNorm(nn.Module):
        def forward(self, hidden_states, residual):
            return hidden_states + residual, None

    model = deepseek.DeepseekV2Model.__new__(deepseek.DeepseekV2Model)
    nn.Module.__init__(model)
    model.start_layer = 0
    model.end_layer = 64
    model.layers = nn.ModuleList(Layer(index) for index in range(64))
    model.norm = FinalNorm()
    model.get_input_embeddings = lambda _ids: torch.zeros(2, hidden_size)
    model.aux_hidden_state_layers = ()

    input_ids = torch.zeros(2, dtype=torch.long)
    positions = torch.arange(2)
    baseline = deepseek.DeepseekV2Model.forward(
        model,
        input_ids,
        positions,
        None,
    )

    outer = deepseek.DeepseekV2ForCausalLM.__new__(deepseek.DeepseekV2ForCausalLM)
    nn.Module.__init__(outer)
    outer.model = model
    taps = outer.get_eagle3_aux_hidden_state_layers()
    assert taps == (2, 32, 61)
    outer.set_aux_hidden_state_layers(taps)

    actual, aux = deepseek.DeepseekV2Model.forward(
        model,
        input_ids,
        positions,
        None,
    )

    torch.testing.assert_close(actual, baseline)
    assert len(aux) == len(taps)
    assert len(reduced) == len(taps)
    for value, layer_id in zip(aux, taps, strict=True):
        expected_hidden = sum(range(1, layer_id + 1))
        expected_residual = 0.25 * layer_id
        torch.testing.assert_close(
            value,
            torch.full_like(value, expected_hidden + expected_residual + 1000),
        )

    class DraftLayer(nn.Module):
        def forward(self, positions, embeds, hidden_states):
            del positions
            return hidden_states + embeds

    draft = eagle3.Eagle3DeepseekMLAModel.__new__(eagle3.Eagle3DeepseekMLAModel)
    nn.Module.__init__(draft)
    draft.num_aux_hidden_states = len(taps)
    draft.fc_norm = None
    draft.fc = nn.Linear(hidden_size * len(taps), hidden_size, bias=False)
    nn.init.constant_(draft.fc.weight, 1 / (hidden_size * len(taps)))
    draft.embed_tokens = nn.Embedding(4, hidden_size)
    nn.init.constant_(draft.embed_tokens.weight, 0.5)
    draft.layers = nn.ModuleList([DraftLayer()])
    draft.norm = nn.Identity()
    draft.norm_output = False

    target_taps = torch.cat(aux, dim=-1)
    combined = draft.combine_hidden_states(target_taps)
    draft_output = draft.forward(
        torch.ones(2, dtype=torch.long),
        positions,
        combined,
    )

    assert draft_output.shape == actual.shape
    torch.testing.assert_close(draft_output, combined + 0.5)
