# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3.1 DSpark's Markov block over the DP group's vocab shards, on CPU.

Under DP attention the LM head is whole on every rank (TP 1). The block then
takes the DP-sharded draft head (`_dp_markov_sample_pad` /
`_head_and_sample_dp`, DeepSeek-V4.1's form of it): which draft passes take it
(the head's own DP gate, the fused Markov pick, the anchors fitting the
gather's extra row, a measured pad), and the plumbing (every rank's rows and
anchors gathered, this rank's vocab slice and first id, the block picked over
the DP group, this rank's rows kept). Collectives and launches are stubbed.
"""

import types

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

V, H, R = 16, 8, 4


class _DPGroup:
    def __init__(self, world, rank):
        self.world_size, self.rank_in_group = world, rank
        self.cpu_group = object()


def _draft(m3, *, dp_gate=True, fits=True, bias=None, confidence=False):
    draft = m3.MiniMaxM3DSpark.__new__(m3.MiniMaxM3DSpark)
    nn.Module.__init__(draft)
    w1 = torch.zeros(V, R, dtype=torch.bfloat16)
    draft.lm_head = types.SimpleNamespace(
        tp_size=1,
        bias=bias,
        num_embeddings=V,
        weight=torch.zeros(V, H, dtype=torch.bfloat16),
        _can_use_dp_sharded_argmax=lambda context: dp_gate,
        payload_fits_row=lambda x, payload: fits,
    )
    draft.markov_head = types.SimpleNamespace(
        fused_sample=True,
        markov_w1=types.SimpleNamespace(weight=w1),
        markov_w2=types.SimpleNamespace(weight=w1.clone()),
    )
    draft.emit_confidence = confidence
    draft.max_num_seqs, draft._dp_size, draft._mk_packed = 4, 2, None
    return draft


@pytest.fixture
def m3(monkeypatch):
    with atom_without_aiter() as load:
        module = load("atom.models.minimax_m3.dspark")
        group = _DPGroup(world=2, rank=1)
        pads = []

        def shard_gemm_pad(head, rows, rank, world, cpu_group):
            pads.append((head, rows, rank, world, cpu_group))
            return 3

        fc = types.SimpleNamespace(context=types.SimpleNamespace())
        monkeypatch.setattr(module, "get_dp_group", lambda: group)
        monkeypatch.setattr(module, "get_forward_context", lambda: fc)
        monkeypatch.setattr(module, "shard_gemm_pad", shard_gemm_pad)
        monkeypatch.setattr(module, "markov_weights_unsupported", lambda w1, w2: None)
        monkeypatch.setattr(module, "sp_is_enabled", lambda: False)
        module._test_group, module._test_pads = group, pads
        yield module


def test_the_dp_shard_takes_the_heads_dp_gate_and_a_measured_pad(m3, monkeypatch):
    bs, T = 3, 2
    hidden = torch.zeros(bs * T, H, dtype=torch.bfloat16)
    anchors = torch.arange(bs)
    draft = _draft(m3)
    assert draft._dp_markov_sample_pad(hidden, anchors) == 3
    group = m3._test_group
    assert m3._test_pads == [(draft.lm_head, bs * T, 1, 2, group.cpu_group)]

    def declined(**kw):
        return _draft(m3, **kw)._dp_markov_sample_pad(hidden, anchors)

    assert declined(dp_gate=False) is None  # not a DP-uniform pure-DP draft
    assert declined(fits=False) is None  # the anchors miss the extra row
    assert declined(bias=torch.zeros(V)) is None
    assert declined(confidence=True) is None  # the confidence head reads W1 rows
    monkeypatch.setattr(m3, "shard_gemm_pad", lambda *a: None)
    assert draft._dp_markov_sample_pad(hidden, anchors) is None  # no exact pad


def test_each_rank_picks_its_vocab_slice_and_keeps_its_rows(m3, monkeypatch):
    bs, T, world, rank = 3, 2, 2, 1
    draft = _draft(m3)
    draft._mk_packed = packed = torch.empty(T, world * bs, dtype=torch.int64)
    hidden = torch.zeros(bs * T, H, dtype=torch.bfloat16)
    anchors = torch.tensor([5, 6, 7])
    gathers, picks = [], []

    def gathered(x, group, *, pad=0, payload=None):
        gathers.append((tuple(x.shape), group, pad, payload))
        # rank-major: rank 0's anchors are 100 lower than this rank's (rank 1)
        every = torch.stack([payload - 100, payload])
        return torch.zeros(world * bs * T, V // world), every

    def block_argmax(base, anchor_ids, w1, w2, out, vocab_start, group, mk, **kw):
        picks.append((tuple(base.shape), vocab_start, group, mk))
        out.copy_(anchor_ids[:, None] + torch.arange(1, T + 1))

    draft.lm_head._dp_gathered_shard_logits = gathered
    monkeypatch.setattr(m3, "dspark_markov_block_argmax_tp", block_argmax)
    ids, confidence = draft._head_and_sample_dp(hidden, anchors, T, pad=3)

    group = m3._test_group
    assert gathers == [((bs * T, H), group, 3, anchors)]
    assert picks == [((world * bs, T, V // world), rank * V // world, group, packed)]
    assert ids.tolist() == [[6, 7], [7, 8], [8, 9]]  # this rank's rows only
    assert confidence is None


def test_the_block_takes_the_dp_shard_before_the_tp_one(m3, monkeypatch):
    """The DP shard reads 1 / dp of a whole head, so it goes first even where
    the TP path would also take a TP 1 head."""
    draft = _draft(m3)
    draft._sharded_markov_sample = lambda: True
    draft._head_and_sample_sharded = lambda *a: "tp"
    draft._head_and_sample_dp = lambda h, a, t, pad: ("dp", pad)
    hidden, anchors = torch.zeros(2, H, dtype=torch.bfloat16), torch.tensor([1])
    assert draft.head_and_sample(hidden, anchors, 2) == ("dp", 3)
    monkeypatch.setattr(m3, "shard_gemm_pad", lambda *a: None)
    assert draft.head_and_sample(hidden, anchors, 2) == "tp"
