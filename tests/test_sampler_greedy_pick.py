# SPDX-License-Identifier: MIT
"""Greedy decoding where aiter's ``topk_select`` has no kernel (gfx1201)."""

import pytest
import torch

from atom.model_ops import sampler

SCORES = torch.tensor([[0.1, 0.5, 0.4], [0.3, 0.2, 0.5], [0.5, 0.5, 0.1]])


def test_greedy_pick_uses_topk_select_where_it_exists(monkeypatch):
    calls = []

    def topk_select(scores, k, tie):
        calls.append((scores.data_ptr(), k, tie))
        return torch.ones(3, 1), torch.tensor([[1], [2], [0]])

    monkeypatch.setattr(sampler, "topk_select", topk_select)
    monkeypatch.setattr(sampler, "_TOPK_SELECT_UNSUPPORTED", None)
    picked = sampler._greedy_pick(SCORES)
    assert picked.tolist() == [1, 2, 0] and picked.dtype == torch.int32
    assert calls == [(SCORES.data_ptr(), 1, "low")]


def test_greedy_pick_falls_back_to_argmax_on_unsupported_gpus(monkeypatch):
    def topk_select(*args, **kwargs):
        raise RuntimeError("topk_select is not supported on gfx1201")

    monkeypatch.setattr(sampler, "topk_select", topk_select)
    monkeypatch.setattr(sampler, "_TOPK_SELECT_UNSUPPORTED", None)
    with pytest.warns(UserWarning, match="not supported on gfx1201"):
        picked = sampler._greedy_pick(SCORES)
    # argmax is the same pick as topk with tie="low": the first maximal index
    assert picked.tolist() == [1, 2, 0] and picked.dtype == torch.int32

    # the unsupported arch is remembered: no retry, no second warning
    monkeypatch.setattr(
        sampler, "topk_select", lambda *a, **k: pytest.fail("topk_select tried again")
    )
    assert sampler._greedy_pick(SCORES).tolist() == [1, 2, 0]


def test_greedy_pick_raises_other_errors(monkeypatch):
    def topk_select(*args, **kwargs):
        raise RuntimeError("something else")

    monkeypatch.setattr(sampler, "topk_select", topk_select)
    monkeypatch.setattr(sampler, "_TOPK_SELECT_UNSUPPORTED", None)
    with pytest.raises(RuntimeError, match="something else"):
        sampler._greedy_pick(SCORES)
