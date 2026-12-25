# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_MONO_CHECK``'s check of the V4.1 mono draft's fused race head
(``check.race_head_diff``) held to blocks `race_sample_block` drafted: its
race again of the logits a block stored (``has_stored_logits``) finds the
block its own; an id, a q row's id or meta word, M, log Z or q(x) that is
not the race's is reported, each in its own field and at race rows alone;
the block's stores are left as it wrote them; a block past the race's rows
is refused.

One rank (a one-rank TP group), a vocab shard that ends inside a tile; four
requests (sampled, sampled, greedy, sampled), one without a race row and one
without a q row, two seeds."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.spec_sampling.draft.race_sample import race_sample_block, race_work
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.models.deepseek_v41.mono.check import RaceHeadDiff, race_head_diff

DEV = "cuda"
STEPS = 5
# not a multiple of the race's 128-id tile: the shard's last tile is partial
VOCAB = 4000
RANK = 64
TEMPS = (1.0, 0.6, 0.0, 0.8)
# each request's first q row and first race row (< 0: none); race rows 15 ..
# 19 no request's
Q_BASE = (10, 0, -1, 5)
RACE_BASE = (5, -1, 0, 10)
RACE_SLOTS = 4
Q_SLOTS = 3
#: What the stores start filled with: rows nothing writes compare alike.
UNWRITTEN = -7


class _OneRank:
    """A TP group of one rank: its all-gather hands back its own records."""

    world_size = 1

    def all_gather(self, x, dim=0, use_custom=False):
        return x


def _drafted(seed, race_rows=None):
    """`race_sample_block` over the requests: (ids, the block's
    ``DraftSampling`` as the check reads it, its Markov tables, anchors)."""
    g = torch.Generator().manual_seed(1)  # one block's tables; the seed its noise
    rows = len(TEMPS)
    base = (torch.randn(rows, STEPS, VOCAB, generator=g) * 2).to(torch.bfloat16)
    w1 = (torch.randn(VOCAB, RANK, generator=g) * 0.3).to(torch.bfloat16)
    w2 = (torch.randn(VOCAB, RANK, generator=g) * 0.3).to(torch.bfloat16)
    anchor = torch.randint(0, VOCAB, (rows,), generator=g)
    base, w1, w2, anchor = (t.to(DEV) for t in (base, w1, w2, anchor))
    row_base = torch.tensor(RACE_BASE, dtype=torch.int32, device=DEV)
    race_rows = rows if race_rows is None else race_rows
    work = race_work(STEPS, race_rows, RACE_SLOTS * STEPS, VOCAB, row_base, DEV)
    work.store.logits.fill_(UNWRITTEN)
    work.store.row_stats.fill_(UNWRITTEN)
    q_store = SparseQStore.allocate(Q_SLOTS * STEPS, 1, DEV)
    for t in q_store:
        t.fill_(UNWRITTEN)
    sampling = SimpleNamespace(
        race=work,
        q_store=q_store,
        q_row_base=torch.tensor(Q_BASE, dtype=torch.int32, device=DEV),
        temperatures=torch.tensor(TEMPS, dtype=torch.float32, device=DEV),
        seed=torch.full((1,), seed, dtype=torch.int32, device=DEV),
        position_stride=Q_SLOTS * VOCAB,
    )
    ids = torch.full((rows, STEPS), -1, dtype=torch.int32, device=DEV)
    race_sample_block(
        base,
        anchor,
        w1,
        w2,
        ids,
        q_store,
        sampling.q_row_base,
        sampling.temperatures,
        sampling.seed,
        sampling.position_stride,
        work,
        0,
        _OneRank(),
    )
    torch.cuda.synchronize()
    return ids, sampling, w1, w2, anchor


def _diff(ids, sampling, w1, w2, anchor):
    got = race_head_diff(ids, anchor, w1, w2, sampling, 0, _OneRank())
    torch.cuda.synchronize()
    return got


RACED = sum(b >= 0 for b in RACE_BASE) * STEPS


@pytest.mark.parametrize("seed", [1234, -77])
def test_the_check_finds_a_race_sample_block_its_own(seed):
    ids, sampling, *tables = _drafted(seed)
    raced = torch.tensor([b >= 0 for b in RACE_BASE], device=DEV)
    assert ((ids[raced] >= 0) & (ids[raced] < VOCAB)).all(), ids
    store = sampling.race.store
    before = [t.clone() for t in (*sampling.q_store, store.logits, store.row_stats)]
    # the same race on the same logits: the same ids and M; log Z and q(x)
    # to fp32 rounding (the stored logits' sums are not the fused tile's)
    got = _diff(ids, sampling, *tables)
    assert got._replace(max_log_z_diff=0.0, max_q_x_diff=0.0) == RaceHeadDiff(
        0, RACED, 0.0, 0.0, 0.0
    )
    assert got.max_log_z_diff <= 1e-6 and got.max_q_x_diff <= 1e-6, got
    # the block's own stores untouched: the check reads the logits and writes
    # its own copies alone
    after = (*sampling.q_store, store.logits, store.row_stats)
    for b, a in zip(before, after):
        assert torch.equal(b, a)


def test_the_check_reports_each_difference_in_its_own_field():
    """A position counts once where its drafted id, or its q row's id or a
    meta word (the entry count, the draft's entry), is not the race's; M,
    log Z and q(x) each their own largest difference; only at race rows."""
    ids, sampling, *tables = _drafted(99)
    q_ids, q_probs, q_meta = sampling.q_store
    stats = sampling.race.store.row_stats
    wrong = ids.clone()
    # request 0 (race row 5, q row 10) at position 1; request 1 (no race row)
    # everywhere: only the first counted
    wrong[0, 1] = (wrong[0, 1] + 1) % VOCAB
    wrong[1] = (wrong[1] + 1) % VOCAB
    # request 0's q row at position 2 a wrong id, request 3's (q row 5) at
    # position 0 a wrong entry count and at position 1 a wrong draft entry;
    # request 1's q row (no race row): not read
    q_ids[12, 0] += 1
    q_meta[5, 0] = 0
    q_meta[6, 1] = 1
    q_ids[0, 0] += 1
    # M of request 0 at position 4 (race row 9), log Z of request 2 at
    # position 2 (race row 2), q(x) of request 0 at position 0 (q row 10); a
    # race row no request has (17): not read
    stats[9, 0] += 0.5
    stats[2, 1] += 0.25
    q_probs[10, 0] += 0.125
    stats[17] += 8.0
    got = _diff(wrong, sampling, *tables)
    assert got.num_differing_positions == 4, got
    assert got.num_race_positions == RACED, got
    assert got.max_row_max_diff == pytest.approx(0.5, abs=1e-5), got
    assert got.max_log_z_diff == pytest.approx(0.25, abs=1e-5), got
    assert got.max_q_x_diff == pytest.approx(0.125, abs=1e-5), got


def test_the_check_refuses_a_block_past_the_races_rows():
    """A block of more requests than the race work holds is refused before
    it launches."""
    ids, sampling, *tables = _drafted(5)
    sampling.race = sampling.race._replace(race_rows=len(TEMPS) - 1)
    with pytest.raises(AssertionError, match="races at most"):
        _diff(ids, sampling, *tables)
