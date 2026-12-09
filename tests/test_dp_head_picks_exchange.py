# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DP-sharded LM head's picks exchange (ATOM_DP_LM_HEAD_PICKS_EXCHANGE).

CPU only: the Triton kernels are mirrored in torch (`_tile`, `_pick_of`: the
rule each kernel applies) to show that reducing each shard first and then
picking over the shards gives the ids the all_to_all receive's picks give
(`dp_head_picks.row_ids`); the head's call flow and the runner's vote are
checked with the kernels and the collective stubbed. The kernels themselves
run on a GPU (b1204/opd/opd_picks.py).
"""

import types

import pytest
import torch
from aiter_stub import atom_without_aiter

SENTINEL = 2147483647
BLOCK = 4096


@pytest.fixture
def mods():
    """`embed_head`, `dp_head_picks` and `verify_head`, against AITER's
    stand-ins where AITER cannot run here."""
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            embed_head=load("atom.model_ops.embed_head"),
            dp_head_picks=load("atom.model_ops.dp_head_picks"),
            verify_head=load("atom.model_ops.verify_head"),
        )


def _argmax_lowest_id(vals, ids, mask):
    """`tile_argmax.argmax_lowest_id`: the max over the kept lanes and the
    lowest id holding it (NaN equals nothing)."""
    best = torch.where(mask, vals, torch.full_like(vals, float("-inf"))).max()
    hit = (vals == best) & mask
    return best.item(), (int(ids[hit].min()) if hit.any() else SENTINEL)


def _pick_of(vals, ids):
    """`dp_head_picks._pick_of` / `_a2a_row_winner_kernel`'s rule over a row's
    candidates in id order: the first NaN's, else the max at its lowest id."""
    mask = torch.ones_like(vals, dtype=torch.bool)
    nan_t = torch.isnan(vals)
    if nan_t.any():
        return float("nan"), int(ids[nan_t].min())
    best, winner = _argmax_lowest_id(vals, ids, mask)
    return best, 0 if winner == SENTINEL else winner


def _tile(vals):
    """`_a2a_tile_argmax_kernel` on one tile: (value, id within the tile)."""
    ids = torch.arange(vals.numel())
    nan = torch.isnan(vals)
    if nan.any():
        return float("nan"), int(ids[nan].min())
    return _argmax_lowest_id(vals, ids, torch.ones_like(vals, dtype=torch.bool))


def _flat_row(row, vshard, dp):
    """`row_ids` on one row: every tile of every source, in id order."""
    vals, ids = [], []
    for s in range(dp):
        shard = row[s * vshard : (s + 1) * vshard]
        for t in range(0, vshard, BLOCK):
            v, i = _tile(shard[t : t + BLOCK])
            vals.append(v)
            ids.append(s * vshard + t + i)
    return _pick_of(torch.tensor(vals), torch.tensor(ids))[1]


def _shard_then_sources(row, vshard, dp):
    """`shard_best` on each shard, then `source_winner` over the shards (the
    ids through f32, as the gathered pairs carry them)."""
    vals, ids = [], []
    for s in range(dp):
        shard = row[s * vshard : (s + 1) * vshard]
        tv, ti = [], []
        for t in range(0, vshard, BLOCK):
            v, i = _tile(shard[t : t + BLOCK])
            tv.append(v)
            ti.append(t + i)
        best, idx = _pick_of(torch.tensor(tv), torch.tensor(ti))
        vals.append(best)
        ids.append(float(idx + s * vshard))
    wire_ids = torch.tensor(ids, dtype=torch.float32).to(torch.int64)
    return _pick_of(torch.tensor(vals, dtype=torch.float32), wire_ids)[1]


def _rows(vshard, dp, gen):
    base = torch.randn(dp * vshard, generator=gen).to(torch.bfloat16).float()
    top = base.max()
    rows = [base.clone()]
    r = base.clone()  # a tie across two shards, and inside one tile
    r[3] = r[vshard + 5] = r[vshard + 7] = top + 1
    rows.append(r)
    r = base.clone()  # NaN in two places: a later tile, then an earlier shard
    r[(dp - 1) * vshard + BLOCK + 3] = float("nan")
    r[9] = float("nan")
    rows.append(r)
    r = base.clone()  # NaN in the last shard only
    r[(dp - 1) * vshard + 1] = float("nan")
    rows.append(r)
    rows.append(torch.full_like(base, float("-inf")))
    r = torch.full_like(base, -1.0)  # +0 / -0 tie at the max
    r[vshard + 1] = 0.0
    r[2] = -0.0
    rows.append(r)
    r = base.clone()  # the max in the last, ragged tile of the last shard
    r[-1] = top + 2
    rows.append(r)
    r = base.clone()  # inf in two shards
    r[(dp - 1) * vshard] = float("inf")
    r[vshard + vshard // 2] = float("inf")
    rows.append(r)
    return rows


@pytest.mark.parametrize("dp", [2, 4, 8])
def test_shard_then_sources_picks_the_receive_picks(dp):
    vshard = 200064 // dp
    gen = torch.Generator().manual_seed(dp)
    for row in _rows(vshard, dp, gen):
        flat = _flat_row(row, vshard, dp)
        assert _shard_then_sources(row, vshard, dp) == flat
        # both are torch.argmax's pick (first NaN, else the lowest max id)
        assert flat == int(torch.argmax(row))


class _Group:
    world_size = 4
    rank_in_group = 2

    def __init__(self):
        self.calls = []

    def all_gather(self, t, dim=0, use_custom=False):
        self.calls.append((tuple(t.shape), use_custom))
        return torch.cat([t] * self.world_size, dim=dim)


def test_the_picks_mode_reduces_then_gathers_then_picks(monkeypatch, mods):
    dp_head_picks, embed_head = mods.dp_head_picks, mods.embed_head
    group = _Group()
    seen = {}

    def fake_shard_best(logits, offset):
        seen["shard"] = (tuple(logits.shape), offset)
        return torch.zeros(logits.shape[0], 2)

    def fake_winner(gathered, dp, total_rows, start, rows):
        seen["winner"] = (tuple(gathered.shape), dp, total_rows, start, rows)
        return torch.arange(rows, dtype=torch.int32)

    monkeypatch.setattr(dp_head_picks, "shard_best", fake_shard_best)
    monkeypatch.setattr(dp_head_picks, "source_winner", fake_winner)
    monkeypatch.setattr(embed_head, "get_dp_group", lambda: group)
    fwd = types.SimpleNamespace(context=types.SimpleNamespace(running_tokens=16))
    monkeypatch.setattr(embed_head, "get_forward_context", lambda: fwd)
    head = object.__new__(embed_head.ParallelLMHead)
    head.num_embeddings = 200064

    def fake_gathered(x, dp_group, **kw):
        assert dp_group is group and x.shape[0] == 16  # padded to the group's rows
        return torch.zeros(4 * 16, 200064 // 4), None

    head._dp_gathered_shard_logits = fake_gathered
    ids = head._dp_sharded_logits(torch.zeros(14, 8), "picks", row_ids=True)
    assert ids.tolist() == list(range(14))
    assert seen["shard"] == ((64, 50016), 2 * 50016)
    use_custom = embed_head.envs.ATOM_USE_CUSTOM_ALL_GATHER
    assert group.calls == [((64, 2), use_custom)]  # one collective, [Σrows, 2]
    assert seen["winner"] == ((256, 2), 4, 64, 32, 14)


class _Picks:
    def __init__(self):
        self.calls = []

    def dp_greedy_row_ids(self, hidden, exchange=False):
        self.calls.append(exchange)
        return torch.zeros(3, dtype=torch.int32)


@pytest.fixture
def runner_module(monkeypatch):
    """`atom.model_engine.model_runner`, against AITER's stand-ins where AITER
    cannot run here (and on a host without ``os.getuid``, which an import on
    its way reads, with one)."""
    import os

    if not hasattr(os, "getuid"):
        monkeypatch.setattr(os, "getuid", lambda: 0, raising=False)
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


def _runner(runner_module, *, agreed, picks):
    r = object.__new__(runner_module.ModelRunner)
    r._served = None
    r.verify_head = None
    r._dp_picks_head = picks
    r.step_dp_sync = types.SimpleNamespace(greedy_verify_across_dp=agreed)
    r.compute_logits = lambda hidden: "logits"
    return r


@pytest.mark.parametrize("agreed", [None, False, True])
@pytest.mark.parametrize("greedy", [False, True])
def test_the_lm_head_takes_the_exchange_only_on_an_agreed_step(
    monkeypatch, runner_module, agreed, greedy
):
    monkeypatch.setattr(runner_module, "dp_greedy_verify", lambda *a: greedy)
    fwd = types.SimpleNamespace(spec_decode_metadata=object())
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: fwd)
    picks = _Picks()
    runner = _runner(runner_module, agreed=agreed, picks=picks)
    if agreed and not greedy:
        # the collective is entered, then the disagreement is an error
        with pytest.raises(RuntimeError, match="disagree"):
            runner.run_lm_head(None, torch.zeros(3, 8), True)
        assert picks.calls == [True]
        return
    out = runner.run_lm_head(None, torch.zeros(3, 8), True)
    if greedy:
        assert picks.calls == [bool(agreed)] and out.row_ids is not None
    else:
        assert picks.calls == [] and out.logits == "logits"


def test_the_vote_is_none_unless_the_exchange_is_bound(monkeypatch, runner_module):
    import numpy as np

    runner = object.__new__(runner_module.ModelRunner)
    assert runner._dp_picks_vote(types.SimpleNamespace()) is None
    runner._dp_picks_exchange = True
    runner.h2d_groups = {"spec_decode": object()}
    seen = {}

    def verifies(b, is_prefill):
        seen["is_prefill"] = is_prefill
        return True

    runner._verifies_drafts = verifies
    monkeypatch.setattr(runner_module, "dp_greedy_vote", lambda b, v, g: ("vote", v, g))
    batch = types.SimpleNamespace(
        has_prefill=False,
        total_seqs_num_prefill=0,
        is_mixed=False,
        temperatures=np.zeros(2, dtype=np.float32),
    )
    assert runner._dp_picks_vote(batch) == ("vote", True, True)
    assert seen["is_prefill"] is False
    batch.temperatures = np.array([0.0, 0.7], dtype=np.float32)
    assert runner._dp_picks_vote(batch) == ("vote", True, False)
    runner.h2d_groups = {}
    assert runner._dp_picks_vote(batch) == ("vote", False, False)
    # any prefill (a mixed step's included) is a no, before anything else
    runner.h2d_groups = {"spec_decode": object()}
    batch.has_prefill, batch.is_mixed, batch.total_seqs_num_prefill = True, True, 1
    assert runner._dp_picks_vote(batch) is False


def test_the_vote_is_the_verify_predicate_on_the_prepared_step(monkeypatch, mods):
    verify_head = mods.verify_head
    monkeypatch.setattr(verify_head, "has_constraints", lambda batch: False)
    monkeypatch.setattr(verify_head, "get_pcp_world_size", lambda: 1)
    for logprobs in (False, True):
        batch = types.SimpleNamespace(any_logprobs=logprobs)
        for verifies in (False, True):
            for greedy in (False, True):
                vote = verify_head.dp_greedy_vote(batch, verifies, greedy)
                spec = object() if verifies else None
                assert vote == verify_head.dp_greedy_verify(batch, spec, greedy)
                assert vote == (verifies and greedy and not logprobs)
