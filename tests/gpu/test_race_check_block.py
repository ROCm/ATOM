# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`race_sample.race_check_block` held to `race_sample_block`: the race of
the logits a block stored at its race rows (``RaceBlock(logits_given=True)``)
draws the block's ids bit for bit and ``M`` exactly, ``log Z`` and q(x) to
fp32 rounding, and its tally (``RaceCheck.stats``) says so; ids that are
not the race's are counted. The check writes only its own buffers: the block's race store
and q store are left as the block wrote them.

One rank, a vocab shard that ends inside a tile; four requests (sampled,
sampled, greedy, sampled), one without a race row (the check skips it) and
one without a q row (no q(x) compared), two seeds."""

import pytest
import torch

from atom.model_ops.spec_sampling.draft.race_sample import (
    race_check_block,
    race_check_buffers,
    race_sample_block,
    race_work,
)
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

DEV = "cuda"
STEPS = 5
# not a multiple of the race's 128-id tile: the shard's last tile is partial
VOCAB = 4000
RANK = 64
TEMPS = (1.0, 0.6, 0.0, 0.8)
# each request's first q row and first race row (< 0: none)
Q_BASE = (10, 0, -1, 5)
RACE_BASE = (5, -1, 0, 10)
RACE_SLOTS = 3
Q_SLOTS = 3
#: What the stores start filled with: rows nothing writes compare alike.
UNWRITTEN = -7
# |log Z| and |q(x)| differences: the two races sum the same fp32 terms in
# another order (seen: 2.4e-7 and 2.8e-9)
LOGZ_TOL = 2e-5
Q_TOL = 1e-5


class _OneRank:
    """A TP group of one rank: its all-gather hands back its own records."""

    world_size = 1

    def all_gather(self, x, dim=0, use_custom=False):
        return x.clone()


def _inputs(seed):
    g = torch.Generator().manual_seed(seed)
    rows = len(TEMPS)
    base = (torch.randn(rows, STEPS, VOCAB, generator=g) * 2).to(torch.bfloat16)
    w1 = (torch.randn(VOCAB, RANK, generator=g) * 0.3).to(torch.bfloat16)
    w2 = (torch.randn(VOCAB, RANK, generator=g) * 0.3).to(torch.bfloat16)
    anchor = torch.randint(0, VOCAB, (rows,), generator=g)
    return base.to(DEV), w1.to(DEV), w2.to(DEV), anchor.to(DEV)


def _drafted(seed):
    """`race_sample_block` over the requests: (ids, q store, work, the
    block's other arguments as `race_check_block` takes them)."""
    rows = len(TEMPS)
    base, w1, w2, anchor = _inputs(1)  # one block's tables; the seed its noise
    q_row_base = torch.tensor(Q_BASE, dtype=torch.int32, device=DEV)
    row_base = torch.tensor(RACE_BASE, dtype=torch.int32, device=DEV)
    work = race_work(STEPS, rows, RACE_SLOTS * STEPS, VOCAB, row_base, DEV)
    work.store.logits.fill_(UNWRITTEN)
    work.store.row_stats.fill_(UNWRITTEN)
    q_store = SparseQStore.allocate(Q_SLOTS * STEPS, 1, DEV)
    for t in q_store:
        t.fill_(UNWRITTEN)
    temps = torch.tensor(TEMPS, dtype=torch.float32, device=DEV)
    seed_t = torch.full((1,), seed, dtype=torch.int32, device=DEV)
    ids = torch.full((rows, STEPS), -1, dtype=torch.int64, device=DEV)
    stride = Q_SLOTS * VOCAB
    race_sample_block(
        base,
        anchor,
        w1,
        w2,
        ids,
        q_store,
        q_row_base,
        temps,
        seed_t,
        stride,
        work,
        0,
        _OneRank(),
    )
    torch.cuda.synchronize()
    return ids, q_store, work, (anchor, w1, w2, q_row_base, temps, seed_t, stride)


def _check(ids, q_store, work, rest, check=None, group=None):
    """`race_check_block` of the block, tallied into ``check`` (new buffers
    where None), its records crossing ``group`` (none where None)."""
    anchor, w1, w2, q_row_base, temps, seed_t, stride = rest
    if check is None:
        check = race_check_buffers(work, q_store, len(TEMPS), STEPS)
    race_check_block(
        ids,
        anchor,
        w1,
        w2,
        q_store,
        q_row_base,
        temps,
        seed_t,
        stride,
        work,
        check,
        0,
        group,
    )
    torch.cuda.synchronize()
    return check


def _rows(bases):
    return torch.cat(
        [
            torch.arange(b, b + STEPS)
            for b, r in zip(bases, RACE_BASE)
            if b >= 0 and r >= 0
        ]
    ).to(DEV)


@pytest.mark.parametrize("group", [None, _OneRank()], ids=["no group", "tp group"])
@pytest.mark.parametrize("seed", [1234, -77])
def test_race_check_block_redraws_race_sample_blocks_ids_and_stores(seed, group):
    ids, q_store, work, rest = _drafted(seed)
    raced = torch.tensor([b >= 0 for b in RACE_BASE], device=DEV)
    assert ((ids[raced] >= 0) & (ids[raced] < VOCAB)).all(), ids
    before = [t.clone() for t in (*q_store, work.store.logits, work.store.row_stats)]
    check = _check(ids, q_store, work, rest, group=group)
    # the tally: no id differs, every race row checked, M the same, log Z and
    # q(x) to fp32 rounding
    miss, checked, dm, dlogz, dq = check.stats.tolist()
    assert miss == 0 and checked == int(raced.sum()) * STEPS, check.stats
    assert dm == 0 and dlogz <= LOGZ_TOL and dq <= Q_TOL, check.stats
    assert torch.equal(check.out[raced], ids[raced].to(check.out.dtype))
    race_rows = _rows(RACE_BASE)
    got, want = check.row_stats[race_rows], work.store.row_stats[race_rows]
    assert torch.equal(got[:, 0], want[:, 0])
    assert (got[:, 1] - want[:, 1]).abs().max() <= LOGZ_TOL
    q_rows = _rows(Q_BASE)
    assert torch.equal(check.q_store[0][q_rows], q_store[0][q_rows])
    assert (check.q_store[1][q_rows] - q_store[1][q_rows]).abs().max() <= Q_TOL
    # the block's own stores untouched: the check reads the logits, writes
    # its own buffers alone
    after = (*q_store, work.store.logits, work.store.row_stats)
    for b, a in zip(before, after):
        assert torch.equal(b, a)


def test_race_check_block_counts_ids_that_are_not_the_races():
    """A position counts once where its drafted id, or its q row's id or entry
    count, is not the race's; only at race rows."""
    ids, q_store, work, rest = _drafted(99)
    wrong = ids.clone()
    # request 0 (sampled, race row 5, q row 10) at positions 1 and 3; request 1
    # (no race row) everywhere: only the first two are counted
    wrong[0, 1] = (wrong[0, 1] + 1) % VOCAB
    wrong[0, 3] = (wrong[0, 3] + 1) % VOCAB
    wrong[1] = (wrong[1] + 1) % VOCAB
    # request 0's q row at position 2 a wrong id, request 3's (q row 5) at
    # position 0 a wrong count, request 0's at position 3 both (already
    # counted by its drafted id); request 1's q row (no race row): not read
    q_store[0][12, 0] += 1
    q_store[2][5, 0] = 0
    q_store[0][13, 0] += 1
    q_store[0][0, 0] += 1
    check = _check(wrong, q_store, work, rest)
    assert check.stats[0] == 4, check.stats
    # the tally adds up over blocks
    _check(wrong, q_store, work, rest, check)
    raced = sum(b >= 0 for b in RACE_BASE)
    assert check.stats[0] == 8 and check.stats[1] == 2 * raced * STEPS, check.stats


def test_race_check_block_refuses_a_block_its_buffers_do_not_hold():
    """A check sized for fewer requests than the block races is refused
    before it launches: its ids would land past ``check.out``."""
    ids, q_store, work, rest = _drafted(5)
    small = race_check_buffers(work, q_store, len(TEMPS) - 1, STEPS)
    with pytest.raises(AssertionError, match="the check holds"):
        _check(ids, q_store, work, rest, small)


def test_race_check_block_checks_a_block_narrower_than_its_buffers():
    """Buffers wider than the block's drafts: only the block's positions are
    compared, so the check of a correct block counts nothing."""
    ids, q_store, work, rest = _drafted(7)
    wide = race_check_buffers(work, q_store, len(TEMPS), STEPS + 2)
    check = _check(ids, q_store, work, rest, wide)
    raced = sum(b >= 0 for b in RACE_BASE)
    assert check.stats[0] == 0 and check.stats[1] == raced * STEPS, check.stats
