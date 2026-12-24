# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono drafter's side of the MTP draft prefill on kept rows
(`ATOM_QWEN4_EXP_MTP_PREFILL_LAST_ROWS`): `MonoDraftModel` mirrors the wrapped
drafter's decision and runs ATOM's draft layer with `keep`. The layer itself
is tests/gpu/test_qwen4_exp_mtp_prefill_last_rows.py."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def draft_model():
    with atom_without_aiter() as load:
        yield load("atom.models.qwen38.mono.draft_model")


def _mono(monkeypatch, draft_model, prefill_last_rows, hc_count=4, hidden_size=8):
    monkeypatch.setattr(draft_model.draft_fallback, "prepare_experts", lambda p: None)
    monkeypatch.setattr(draft_model.heads, "prepare", lambda weight: (None, {}))
    draft = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(tp_size=1)],
            hc_count=hc_count,
            hidden_size=hidden_size,
        ),
        lm_head=SimpleNamespace(
            tp_size=1, bias=None, weight=torch.empty(248320, 2560, device="meta")
        ),
        prefill_last_rows=prefill_last_rows,
        _head_input=lambda state: state.sum(1),
    )
    mono = draft_model.MonoDraftModel(draft, runner=None)
    mono._fc_sum = lambda input_ids, hidden_states, inputs_embeds: hidden_states
    return draft, mono


@pytest.mark.parametrize("prefill_last_rows", [False, True])
def test_mono_drafter_mirrors_the_decision(monkeypatch, draft_model, prefill_last_rows):
    _, mono = _mono(monkeypatch, draft_model, prefill_last_rows)
    assert mono.prefill_last_rows is prefill_last_rows


@pytest.mark.parametrize("num_tokens", [10, 16, 17, 40])
def test_mono_forward_prefill_last(monkeypatch, draft_model, num_tokens):
    """Past `ROWS` (16) rows `forward_prefill_last` runs ATOM's layer with
    `keep` on its fc sum; up to it, `compact_forward` over every row as without
    `prefill_last_rows`. Either way it returns the kept rows' streams and their
    head input."""
    hc_count, hidden_size = 4, 8
    draft, mono = _mono(monkeypatch, draft_model, True, hc_count, hidden_size)
    calls = []

    def layer(positions, hidden, input_ids, keep=None):
        calls.append(("layer", hidden.shape[0], keep.tolist()))
        return hidden.index_select(0, keep)

    def compact_forward(layer0, positions, hidden):
        calls.append(("compact", hidden.shape[0]))
        return hidden

    draft.model.layers = [layer]
    monkeypatch.setattr(draft_model.draft_fallback, "compact_forward", compact_forward)
    state_in = torch.randn(num_tokens, hc_count, hidden_size)
    keep = torch.tensor([3, num_tokens - 1])
    state, head_input = mono.forward_prefill_last(
        torch.arange(num_tokens), torch.arange(num_tokens), state_in, keep
    )
    if num_tokens <= draft_model.ROWS:
        assert calls == [("compact", num_tokens)]
    else:
        assert calls == [("layer", num_tokens, [3, num_tokens - 1])]
    torch.testing.assert_close(state, state_in[keep])
    torch.testing.assert_close(head_input, state_in[keep].sum(1))
