# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 DSpark's context projection `fc` sharded by output columns across
TP (ATOM_M3_DRAFT_FC_SHARDED): each rank computes its columns and `_fc_out`
gathers them; replicated, the GEMM's own output is the answer."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def dspark(monkeypatch):
    if not torch.cuda.is_available():
        dispatch = types.ModuleType("atom.models.minimax_m3.mono.dispatch")
        dispatch.MonoDecode = type("MonoDecode", (), {})
        monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)
    with atom_without_aiter() as load:
        yield load("atom.models.minimax_m3.dspark")


def _draft(fc_tp, weight):
    """A `MiniMaxM3DSpark` stand-in whose fc multiplies the joined taps by ``weight``."""
    return SimpleNamespace(
        _fc_tp=fc_tp,
        fc=lambda x: x @ weight.t(),
        concat_taps=lambda taps: torch.cat(tuple(taps), dim=-1),
        hidden_norm=lambda x: x * 2,
    )


def test_replicated_fc_is_the_gemm(dspark):
    taps = [torch.randn(3, 4) for _ in range(5)]
    w = torch.randn(8, 20)
    draft = _draft(1, w)
    want = torch.cat(taps, dim=-1) @ w.t()
    assert torch.equal(dspark.MiniMaxM3DSpark._fc_out(draft, taps), want)


def test_sharded_fc_gathers_every_rank_columns(dspark, monkeypatch):
    """Rank r holds output columns [r * N / tp, (r + 1) * N / tp): the gather
    along the last dim puts them back in order."""
    taps = [torch.randn(3, 4) for _ in range(5)]
    w = torch.randn(8, 20)
    tp, rank = 4, 1
    shard = w.chunk(tp)[rank]
    gathered = []

    def all_gather(out, use_custom, dim):
        gathered.append((tuple(out.shape), dim))
        return torch.cat([torch.cat(taps, -1) @ s.t() for s in w.chunk(tp)], dim)

    monkeypatch.setattr(
        dspark, "get_tp_group", lambda: SimpleNamespace(all_gather=all_gather)
    )
    draft = _draft(tp, shard)
    out = dspark.MiniMaxM3DSpark._fc_out(draft, taps)
    assert gathered == [((3, 2), -1)]
    assert torch.allclose(out, torch.cat(taps, -1) @ w.t(), atol=1e-5)
    # project_context normalizes the gathered result
    ctx = dspark.MiniMaxM3DSpark.project_context(
        SimpleNamespace(_fc_out=lambda t: out, hidden_norm=draft.hidden_norm), taps
    )
    assert torch.equal(ctx, out * 2)


@pytest.mark.parametrize("flag, want", [("1", True), ("0", False)])
def test_the_flag_defaults_on(monkeypatch, flag, want):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_M3_DRAFT_FC_SHARDED", raising=False)
    assert envs.ATOM_M3_DRAFT_FC_SHARDED is True
    monkeypatch.setenv("ATOM_M3_DRAFT_FC_SHARDED", flag)
    assert envs.ATOM_M3_DRAFT_FC_SHARDED is want
