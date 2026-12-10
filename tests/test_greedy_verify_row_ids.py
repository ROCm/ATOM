# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_GREEDY_VERIFY_ROW_IDS: an all-greedy verify on the logits path takes
every row's greedy id once and verifies on them (`forward_row_ids`).

CPU only. The runner's branch is checked with the head and the predicate
stubbed; the equivalence it rests on (each row's pick is a function of that
row: the target / bonus rows' picks are the picks of the rows they are
gathered from) with `topk_select(x, 1, tie="low")` mirrored by `torch.argmax`
(the largest, its first index). The aiter kernels and the rejection
sampler's Triton verify run on a GPU (b1204/opd3/opd3_rowids.py).
"""

import sys
import types

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def runner_module(monkeypatch):
    """`atom.model_engine.model_runner` against AITER's stand-ins where AITER
    cannot run here (and on a host without ``os.getuid``)."""
    import os

    if not hasattr(os, "getuid"):
        monkeypatch.setattr(os, "getuid", lambda: 0, raising=False)
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


class _Logits(torch.Tensor):
    pass


def _runner(runner_module, logits):
    r = object.__new__(runner_module.ModelRunner)
    r._served = None
    r.verify_head = None
    r._dp_picks_head = None
    r.step_dp_sync = types.SimpleNamespace(greedy_verify_across_dp=None)
    r.compute_logits = lambda hidden: logits
    return r


def _setup(monkeypatch, runner_module, *, switch, greedy):
    monkeypatch.setenv("ATOM_GREEDY_VERIFY_ROW_IDS", "1" if switch else "0")
    monkeypatch.setattr(runner_module, "dp_greedy_verify", lambda *a: greedy)
    fwd = types.SimpleNamespace(spec_decode_metadata=object())
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: fwd)
    seen = []

    def fake_row_ids(logits):
        seen.append(logits)
        return torch.arange(logits.shape[0], dtype=torch.int32)

    monkeypatch.setattr(runner_module, "greedy_row_ids", fake_row_ids)
    return seen


@pytest.mark.parametrize("switch", [False, True])
@pytest.mark.parametrize("greedy", [False, True])
def test_the_head_hands_row_ids_only_on_a_greedy_verify_with_the_switch(
    monkeypatch, runner_module, switch, greedy
):
    seen = _setup(monkeypatch, runner_module, switch=switch, greedy=greedy)
    logits = torch.randn(5, 11)
    out = _runner(runner_module, logits).run_lm_head(None, torch.zeros(5, 8), True)
    if switch and greedy:
        assert out.logits is None and out.verified is None
        assert out.row_ids.tolist() == [0, 1, 2, 3, 4]
        assert len(seen) == 1 and seen[0] is logits
    else:
        assert out.logits is logits and out.row_ids is None and not seen


def test_argmax_modes_ids_stay_the_logits(monkeypatch, runner_module):
    """`ATOM_DP_LM_HEAD_MODE=argmax` hands fp32 greedy ids [rows] for logits:
    not a [rows, V] the picks can read."""
    seen = _setup(monkeypatch, runner_module, switch=True, greedy=True)
    ids = torch.tensor([3.0, 1.0, 4.0])
    out = _runner(runner_module, ids).run_lm_head(None, torch.zeros(3, 8), True)
    assert out.logits is ids and out.row_ids is None and not seen


def test_the_dp_picks_keep_their_branch(monkeypatch, runner_module):
    """A bound DP picks head answers first; the switch does not reach it."""
    seen = _setup(monkeypatch, runner_module, switch=True, greedy=True)

    class Picks:
        def dp_greedy_row_ids(self, hidden, exchange=False):
            return torch.full((3,), 7, dtype=torch.int32)

    r = _runner(runner_module, torch.randn(3, 11))
    r._dp_picks_head = Picks()
    out = r.run_lm_head(None, torch.zeros(3, 8), True)
    assert out.row_ids.tolist() == [7, 7, 7] and not seen


def test_greedy_row_ids_is_topk_select_low_tie_int32(monkeypatch, runner_module):
    from atom.model_ops import verify_head

    calls = []

    def topk_select(x, k, tie=None):
        calls.append((k, tie))
        return x.max(dim=-1, keepdim=True).values, x.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(sys.modules["aiter"], "topk_select", topk_select, raising=False)
    logits = torch.randn(6, 9)
    ids = verify_head.greedy_row_ids(logits)
    assert calls == [(1, "low")]
    assert ids.dtype == torch.int32 and ids.is_contiguous()
    assert ids.tolist() == logits.argmax(dim=-1).tolist()


@pytest.mark.parametrize("seed", range(4))
def test_row_picks_read_through_the_indices_are_the_gathered_rows_picks(seed):
    """What `forward_row_ids` reads (a target's argmax and a request's bonus
    are their rows' ids, through target / bonus_logits_indices) against what
    `forward` computes (the argmax of the index_selected target rows, the
    greedy sampler's pick of the index_selected bonus rows), ties planted."""
    g = torch.Generator().manual_seed(seed)
    requests, k, vocab = 3, 7, 257
    rows = requests * (k + 1)
    logits = torch.randn(rows, vocab, generator=g).to(torch.bfloat16)
    top = logits.float().max()
    logits[1, 5] = logits[1, 200] = top + 1  # a tie: the lowest id wins
    logits[9, 0] = logits[9, vocab - 1] = top + 1
    target = torch.tensor(
        [r * (k + 1) + j for r in range(requests) for j in range(k)], dtype=torch.long
    )
    bonus = torch.tensor([r * (k + 1) + k for r in range(requests)], dtype=torch.long)

    def pick(x):  # topk_select(x, 1, tie="low")
        return x.float().argmax(dim=-1).to(torch.int32)

    row_ids = pick(logits)
    target_argmax = pick(torch.index_select(logits, 0, target))
    bonus_ids = pick(torch.index_select(logits, 0, bonus))
    assert torch.equal(row_ids[target], target_argmax)
    assert torch.equal(row_ids[bonus], bonus_ids)
    assert row_ids[1].item() == 5 and row_ids[9].item() == 0
