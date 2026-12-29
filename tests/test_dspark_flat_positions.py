# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`flat_token_positions`: one draft position per token for any target runner.

An MRoPE target (Qwen3.8) publishes a [3, N] plane stack. Flattening it gave 3N
rows, which overran the draft's context buffers once a prefill batch passed a
third of ``max_num_batched_tokens`` (a 37,908-row write into a 32,768-row buffer
for a 12,636-token prefill).
"""

import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def dspark_proposer():
    with atom_without_aiter() as load:
        yield load("atom.spec_decode.dspark_proposer")


@pytest.fixture(scope="module")
def flat_token_positions(dspark_proposer):
    return dspark_proposer.flat_token_positions


def test_flat_positions_pass_through(flat_token_positions):
    pos = torch.arange(7)
    assert torch.equal(flat_token_positions(pos), pos)


def test_a_retained_batch_dimension_is_flattened(flat_token_positions):
    pos = torch.arange(7).view(1, 7)
    assert torch.equal(flat_token_positions(pos), torch.arange(7))


def test_mrope_planes_give_one_row_per_token(flat_token_positions):
    n = 12636
    pos = torch.arange(n).expand(3, n).contiguous()
    out = flat_token_positions(pos)
    assert out.shape == (n,)
    assert torch.equal(out, torch.arange(n))


def _forward_context(monkeypatch, module, **context):
    """Point ``module``'s and the drafter's forward-context reads at a stub
    target forward (no PCP split, no served round)."""
    fwd = SimpleNamespace(
        context=SimpleNamespace(is_draft=False, target_pcp_split=False, **context),
        attn_metadata=SimpleNamespace(slot_mapping=None, served_by_round=None),
    )
    monkeypatch.setattr(module, "get_forward_context", lambda: fwd)
    monkeypatch.setitem(
        module.pcp_aux_rows.__globals__, "get_forward_context", lambda: fwd
    )
    return fwd


def _mrope(n):
    """An MRoPE target's [3, N] position planes; the height/width planes are
    offset so a gather that indexes planes instead of tokens shows."""
    return torch.stack([torch.arange(n), torch.arange(n) + 100, torch.arange(n) + 200])


def test_propose_stages_anchor_positions_from_the_token_plane(
    monkeypatch, dspark_proposer
):
    """`propose()` gets the target's raw [3, N] positions too: the CPU anchor
    gather (`positions[rows]`) must read token rows of the first plane, not
    whole planes."""
    _forward_context(monkeypatch, dspark_proposer, running_bs=4)
    buffers = {}

    def buffer(name, bs):
        return buffers.setdefault(name, torch.zeros(bs, dtype=torch.int64))

    pass_ = SimpleNamespace(buffer=buffer, stage=lambda bs, staged: staged)
    proposer = SimpleNamespace(
        _captures_aux=True,
        _with_draft=True,
        model=SimpleNamespace(vocab_size=100),
        _block_pass=lambda: pass_,
        _fused_block=lambda _fc: False,
        _propose_with_draft=lambda _pass, _fc, _md, staged, _bs: staged,
    )
    proposer._stage_anchors = types.MethodType(
        dspark_proposer.DSparkProposer._stage_anchors, proposer
    )
    staged = dspark_proposer.DSparkProposer._propose(
        proposer,
        None,
        _mrope(9),
        None,
        None,
        torch.tensor([7, 9]),
        torch.tensor([2, 8]),
    )
    assert staged["anchor_ids"].tolist() == [7, 9, 0, 0]
    assert staged["anchor_positions"].tolist() == [2, 8, 0, 0]


@pytest.mark.parametrize("n_hidden", [3, 9, 12])
def test_draft_kv_taps_are_the_rows_aux_for_serves(
    monkeypatch, dspark_proposer, n_hidden
):
    """Every DSpark flavor (Kimi-K3, MiniMax-M3.1, Qwen) gets its taps from
    `aux_for`, trimmed to the scheduled positions: one row per token for a
    [3, N] MRoPE target, and never the capture buffers' rows past this forward
    (left over from an earlier, longer one). `n_hidden=3` (fewer hidden rows
    than positions) is the case a capture-buffer read would serve stale rows."""
    _forward_context(monkeypatch, dspark_proposer)
    seen = {}
    stale = torch.full((32, 4), float("nan"))
    proposer = SimpleNamespace(
        _captures_aux=True,
        _aux_buffers=[stale, stale.clone()],
        _relayed_aux=None,
        aux_for=lambda h: [h, h + 1],
        _write_context=lambda taps, pos, kw, _fc, _n: seen.update(taps=taps, pos=pos),
    )
    hidden = torch.arange(n_hidden * 4, dtype=torch.float32).view(n_hidden, 4)
    dspark_proposer.DSparkProposer.compute_draft_kv(proposer, _mrope(9), hidden, None)

    assert torch.equal(seen["pos"], torch.arange(9))
    first, second = seen["taps"]
    assert torch.equal(first, hidden[:9]) and torch.equal(second, hidden[:9] + 1)
