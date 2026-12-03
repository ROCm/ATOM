# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 DSpark's sharded Markov sampling over the DP group (ATOM_DSPARK_SHARDED_MARKOV under DP attention,
where the LM head is whole on every rank): which draft passes take it, and the plumbing -- the DP group's block rows
gathered rank-major, this rank's vocab slice of the head, one Markov argmax a position over the DP group with this
slice's first id, this rank's rows kept. Collectives and launches are stubbed (CPU)."""

from types import SimpleNamespace

import pytest
import torch

ds = pytest.importorskip("atom.models.minimax_m3.dspark")
DSpark = ds.MiniMaxM3DSpark
V, H, R = 16, 8, 4


class _DPGroup:
    """Rank `rank` of `world`; rank i's tensors are the local one + 1000 * (i - rank) (ints) / + (i - rank) (floats)."""

    def __init__(self, world, rank):
        self.world_size, self.rank_in_group = world, rank
        self.gathers = []

    def all_gather(self, t, dim=0, use_custom=True):
        self.gathers.append((tuple(t.shape), t.dtype))
        step = 1000 if not t.dtype.is_floating_point else 1
        return torch.cat(
            [t + step * (i - self.rank_in_group) for i in range(self.world_size)],
            dim=dim,
        )


def _draft(tp_size=1, on=True):
    head = SimpleNamespace(
        tp_size=tp_size,
        bias=None,
        weight=torch.arange(V * H, dtype=torch.bfloat16).view(V, H),
    )
    w1 = torch.zeros(V, R, dtype=torch.bfloat16)
    markov = SimpleNamespace(
        fused_sample=True,
        markov_w1=SimpleNamespace(weight=w1),
        markov_w2=SimpleNamespace(weight=w1.clone()),
    )
    return SimpleNamespace(lm_head=head, markov_head=markov)


def _context(monkeypatch, rows, unified=True, dp_metadata=True):
    fc = SimpleNamespace(
        context=SimpleNamespace(
            running_tokens=rows, running_tokens_are_unified=unified
        ),
        dp_metadata=object() if dp_metadata else None,
    )
    monkeypatch.setattr(ds, "get_forward_context", lambda: fc)


@pytest.fixture
def dp(monkeypatch):
    group = _DPGroup(world=2, rank=1)
    monkeypatch.setattr(ds, "get_dp_group", lambda: group)
    monkeypatch.setenv("ATOM_DSPARK_SHARDED_MARKOV", "1")
    return group


def test_the_dp_shard_takes_unified_draft_passes_only(dp, monkeypatch):
    rows = 3 * 7
    draft = _draft()
    _context(monkeypatch, rows)
    assert DSpark._dp_sharded_markov_sample(draft, rows)
    assert not DSpark._dp_sharded_markov_sample(
        _draft(tp_size=2), rows
    )  # a TP-sharded head shards over TP
    assert not DSpark._dp_sharded_markov_sample(draft, rows - 1)  # not the pass's rows
    _context(monkeypatch, rows, unified=False)
    assert not DSpark._dp_sharded_markov_sample(
        draft, rows
    )  # ranks at different heights
    _context(monkeypatch, rows, dp_metadata=False)
    assert not DSpark._dp_sharded_markov_sample(
        draft, rows
    )  # running_tokens not DP-reduced
    _context(monkeypatch, 10**6)
    assert not DSpark._dp_sharded_markov_sample(
        draft, 10**6
    )  # past ATOM_DP_DRAFT_ARGMAX_MAX_ROWS
    monkeypatch.setenv("ATOM_DSPARK_SHARDED_MARKOV", "0")
    _context(monkeypatch, rows)
    assert not DSpark._dp_sharded_markov_sample(draft, rows)


def test_each_rank_samples_its_vocab_slice_and_keeps_its_rows(dp, monkeypatch):
    bs, T = 3, 2
    draft = _draft()
    gemms, steps = [], []

    def mm(x, w):
        gemms.append((tuple(x.shape), w.data_ptr()))
        return torch.zeros(x.shape[0], w.shape[0], dtype=torch.bfloat16)

    def argmax_tp(
        base, prev, w1, w2, out, vocab_start, group, use_custom=True, embed_out=None
    ):
        steps.append((tuple(base.shape), vocab_start, group))
        out.copy_(prev + 1)  # each position: the previous id + 1
        embed_out.fill_(float(len(steps)))

    monkeypatch.setattr(ds.tgemm, "mm", mm)
    import atom.model_ops.dspark_markov_sample as sample

    monkeypatch.setattr(sample, "dspark_markov_argmax_tp", argmax_tp)
    hidden = torch.zeros(bs * T, H, dtype=torch.bfloat16)
    anchors = torch.tensor([5, 6, 7])
    out_ids = torch.full((bs, T + 1), -1, dtype=torch.int64)

    stack = DSpark._dp_sharded_markov(draft, hidden, anchors, T, out_ids)

    # the DP group's rows (2 ranks x bs x T) on this rank's slice: vocab rows V/2 .. V
    assert gemms == [((2 * bs * T, H), draft.lm_head.weight[V // 2 :].data_ptr())]
    assert [s[:2] for s in steps] == [((2 * bs, V // 2), V // 2)] * T and all(
        s[2] is dp for s in steps
    )
    # this rank (1) keeps rows bs .. 2 bs: its own anchors (rank 0's are 1000 lower), + k a position
    assert torch.equal(out_ids, torch.tensor([[5, 6, 7], [6, 7, 8], [7, 8, 9]]))
    assert stack.shape == (bs, T, R) and torch.equal(
        stack[:, 1], torch.full((bs, R), 2.0, dtype=torch.bfloat16)
    )
