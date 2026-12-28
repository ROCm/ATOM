# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono drafter's side of a draft prefill's first step and draft-KV pass
(`forward_with_head(selected_rows=...)` on a prefill): `MonoDraftModel` reads
the wrapped drafter's `draft_prefill_attends_selected_rows_only` and runs
ATOM's draft layer with `selected_rows`. The layer itself is
tests/gpu/test_qwen4_exp_mtp_prefill_last_rows.py."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def draft_model():
    with atom_without_aiter() as load:
        yield load("atom.models.qwen38.mono.draft_model")


def _mono(monkeypatch, draft_model, claim, is_prefill, hc_count=4, hidden_size=8):
    monkeypatch.setattr(draft_model.draft_fallback, "prepare_experts", lambda p: None)
    monkeypatch.setattr(draft_model.heads, "prepare", lambda weight: (None, {}))
    monkeypatch.setattr(
        draft_model,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=is_prefill)),
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(tp_size=1)],
            hc_count=hc_count,
            hidden_size=hidden_size,
        ),
        lm_head=SimpleNamespace(
            tp_size=1, bias=None, weight=torch.empty(248320, 2560, device="meta")
        ),
        draft_prefill_attends_selected_rows_only=claim,
        _head_input=lambda state: state.sum(1),
    )
    mono = draft_model.MonoDraftModel(draft, runner=None)
    mono._fc_sum = lambda input_ids, hidden_states, inputs_embeds: hidden_states
    return draft, mono


def _record(monkeypatch, draft_model, draft):
    calls = []

    def layer(positions, hidden, input_ids, selected_rows=None):
        rows = None if selected_rows is None else selected_rows.tolist()
        calls.append(("layer", hidden.shape[0], rows))
        return (
            hidden if selected_rows is None else hidden.index_select(0, selected_rows)
        )

    def compact_forward(layer0, positions, hidden):
        calls.append(("compact", hidden.shape[0]))
        return hidden

    def fallback(model, runner, experts, positions, hidden, selected_rows):
        calls.append(("fallback", hidden.shape[0]))
        raise AssertionError("a prefill must not take the decode fallback")

    draft.model.layers = [layer]
    monkeypatch.setattr(draft_model.draft_fallback, "compact_forward", compact_forward)
    monkeypatch.setattr(draft_model.draft_fallback, "forward", fallback)
    return calls


@pytest.mark.parametrize("num_tokens", [8, 10, 16, 17, 40])
@pytest.mark.parametrize("claim", [True, False], ids=["claim", "declined"])
def test_mono_prefill_forward_with_head(monkeypatch, draft_model, num_tokens, claim):
    """Past `ROWS` (16) rows a prefill runs ATOM's layer on its fc sum, with
    `selected_rows` when the wrapped drafter claims it; up to it,
    `compact_forward` over every row. 8 rows for 2 requests is `SPEC` rows a
    request: a prefill of that shape must still not take the decode fallback.
    Either way it returns the selected rows' streams and their head input."""
    hc_count, hidden_size = 4, 8
    draft, mono = _mono(monkeypatch, draft_model, claim, True, hc_count, hidden_size)
    calls = _record(monkeypatch, draft_model, draft)
    state_in = torch.randn(num_tokens, hc_count, hidden_size)
    selected = torch.tensor([3, num_tokens - 1])
    state, head_input = mono.forward_with_head(
        torch.arange(num_tokens), torch.arange(num_tokens), state_in, selected
    )
    if num_tokens <= draft_model.ROWS:
        assert calls == [("compact", num_tokens)]
    elif claim:
        assert calls == [("layer", num_tokens, [3, num_tokens - 1])]
    else:
        assert calls == [("layer", num_tokens, None)]
    torch.testing.assert_close(state, state_in[selected])
    torch.testing.assert_close(head_input, state_in[selected].sum(1))


def test_mono_decode_step_0_keeps_the_fallback(monkeypatch, draft_model):
    """A decode step 0 of `SPEC` rows a request still goes to the mono draft
    program / fallback draft with its `selected_rows`."""
    _, mono = _mono(monkeypatch, draft_model, True, False)
    seen = []

    def fallback(model, runner, experts, positions, hidden, selected_rows):
        seen.append((hidden.shape[0], selected_rows.tolist()))
        return "state", "head"

    monkeypatch.setattr(draft_model.draft_fallback, "forward", fallback)
    out = mono.forward_with_head(
        torch.arange(8), torch.arange(8), torch.randn(8, 4, 8), torch.tensor([3, 7])
    )
    assert out == ("state", "head")
    assert seen == [(8, [3, 7])]


def test_mono_decode_step_0_past_rows_runs_every_row(monkeypatch, draft_model):
    """A decode step 0 past `ROWS` rows (more than 4 requests) runs ATOM's
    layer on every row and picks the selected ones, with the claim too: only a
    prefill hands the layer `selected_rows`."""
    draft, mono = _mono(monkeypatch, draft_model, True, False)
    calls = _record(monkeypatch, draft_model, draft)
    state_in = torch.randn(40, 4, 8)
    selected = torch.arange(3, 40, 4)
    state, head_input = mono.forward_with_head(
        torch.arange(40), torch.arange(40), state_in, selected
    )
    assert calls == [("layer", 40, None)]
    torch.testing.assert_close(state, state_in[selected])
    torch.testing.assert_close(head_input, state_in[selected].sum(1))


@pytest.mark.parametrize("num_tokens", [10, 40])
@pytest.mark.parametrize("is_prefill", [True, False], ids=["prefill", "decode"])
@pytest.mark.parametrize("claim", [True, False], ids=["claim", "declined"])
def test_mono_forward_draft_kv(monkeypatch, draft_model, num_tokens, is_prefill, claim):
    """The draft-KV pass writes the K/V and index keys and returns nothing: a
    prefill past `ROWS` rows hands the layer `selected_rows` with the claim;
    otherwise `forward` runs every row (`compact_forward` up to `ROWS`). No
    head input is built and the decode fallback is never taken."""
    draft, mono = _mono(monkeypatch, draft_model, claim, is_prefill)
    calls = _record(monkeypatch, draft_model, draft)
    draft._head_input = lambda state: pytest.fail("no head input in the draft-KV pass")
    selected = torch.tensor([3, num_tokens - 1])
    out = mono.forward_draft_kv(
        torch.arange(num_tokens),
        torch.arange(num_tokens),
        torch.randn(num_tokens, 4, 8),
        selected,
    )
    assert out is None
    if num_tokens <= draft_model.ROWS:
        assert calls == [("compact", num_tokens)]
    elif claim and is_prefill:
        assert calls == [("layer", num_tokens, [3, num_tokens - 1])]
    else:
        assert calls == [("layer", num_tokens, None)]


@pytest.mark.parametrize(
    "num_tokens,is_prefill,claim,select",
    [
        (8, False, True, True),
        (10, True, True, True),
        (40, True, True, True),
        (40, True, False, True),
        (40, False, True, False),
    ],
    ids=["fallback", "compact", "selected-rows", "picked", "every-row"],
)
def test_mono_forward_with_head_writes_out(
    monkeypatch, draft_model, num_tokens, is_prefill, claim, select
):
    """`out` is written on every path, and the state returned is `out`."""
    draft, mono = _mono(monkeypatch, draft_model, claim, is_prefill)
    _record(monkeypatch, draft_model, draft)
    state_in = torch.randn(num_tokens, 4, 8)
    selected = torch.tensor([3, num_tokens - 1]) if select else None
    expected = state_in if selected is None else state_in[selected]

    def fallback(model, runner, experts, positions, hidden, selected_rows):
        state = hidden.view(-1, 4, 8).index_select(0, selected_rows)
        return state, state.sum(1)

    monkeypatch.setattr(draft_model.draft_fallback, "forward", fallback)
    buf = torch.full_like(expected, float("nan"))
    state, head_input = mono.forward_with_head(
        torch.arange(num_tokens), torch.arange(num_tokens), state_in, selected, out=buf
    )
    assert state is buf
    torch.testing.assert_close(buf, expected)
    torch.testing.assert_close(head_input, expected.sum(1))
