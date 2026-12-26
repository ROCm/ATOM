# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race draft (`race_sample`) over real TP ranks, its records crossing by
an all-gather: every rank drafts, stores and closes alike, and the same bits
as the ranks emulated in one process (the records gathered by hand)."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.model_ops.spec_sampling.draft.race_sample import (
    RaceBlock,
    race_sample_block,
    race_work,
)
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

DEV = "cuda"
STEPS = 5
VOCAB = 4096
RANK = 64
#: What the q and race stores start filled with (both are `torch.empty`).
UNWRITTEN = -7


class _Group:
    """The TP group's all-gather, over the gloo world."""

    def __init__(self, world_size):
        self.world_size = world_size

    def all_gather(self, x, dim=0, use_custom=False):
        parts = [torch.empty_like(x).cpu() for _ in range(self.world_size)]
        dist.all_gather(parts, x.cpu())
        return torch.cat(parts, dim).to(x.device)


def _inputs(num_rows, seed):
    g = torch.Generator().manual_seed(seed)
    base = (torch.randn(num_rows, STEPS, VOCAB, generator=g) * 2).to(torch.bfloat16)
    w1 = (torch.randn(VOCAB, RANK, generator=g) * 0.3).to(torch.bfloat16)
    w2 = (torch.randn(VOCAB, RANK, generator=g) * 0.3).to(torch.bfloat16)
    anchor = torch.randint(0, VOCAB, (num_rows,), generator=g)
    temps = torch.tensor([1.0, 0.6, 1e-6, 1.3] * num_rows)[:num_rows]
    return base, w1, w2, anchor, temps


def _work(num_rows, tp_size, custom_all_gather=False):
    """A rank's race work for ``num_rows`` rows, each row's race rows at
    ``row * STEPS`` (row 1 with none: it drafts, but writes no q or race
    rows). The race store starts filled with `UNWRITTEN`, so rows nothing
    writes compare alike."""
    row_base = (torch.arange(num_rows, dtype=torch.int32) * STEPS).to(DEV)
    if num_rows > 1:
        row_base[1] = -1
    work = race_work(
        STEPS,
        num_rows,
        num_rows * STEPS,
        VOCAB // tp_size,
        row_base,
        DEV,
        custom_all_gather=custom_all_gather,
    )
    work.store.logits.fill_(UNWRITTEN)
    work.store.row_stats.fill_(UNWRITTEN)
    return work


def _q_store(num_rows):
    """A q store filled with `UNWRITTEN`: rows the race does not write keep it."""
    store = SparseQStore.allocate(num_rows * STEPS, 1, DEV)
    for t in store:
        t.fill_(UNWRITTEN)
    return store


def _block(base, w1, w2, anchor, temps, seeds, tp_rank, tp_size, work, group):
    """``len(seeds)`` blocks on one rank: each block's (ids, store
    probs/ids/meta, row stats, logits)."""
    num_rows = base.shape[0]
    shard = VOCAB // tp_size
    own = base[:, :, tp_rank * shard : (tp_rank + 1) * shard].contiguous().to(DEV)
    store = _q_store(num_rows)
    q_row_base = (torch.arange(num_rows, dtype=torch.int32) * STEPS).to(DEV)
    seed = torch.zeros(1, dtype=torch.int32, device=DEV)
    ids = torch.zeros(num_rows, STEPS + 1, dtype=torch.int64, device=DEV)
    ids[:, 0] = anchor.to(DEV)
    args = (
        own,
        ids[:, 0],
        w1.to(DEV),
        w2.to(DEV),
        ids[:, 1:],
        store,
        q_row_base,
        temps.to(DEV),
        seed,
        num_rows * VOCAB,
        work,
        tp_rank * shard,
        group,
    )
    results = []
    for s in seeds:
        seed.fill_(s)
        race_sample_block(*args)
        torch.cuda.synchronize()
        results.append(
            [
                t.clone().cpu()
                for t in (ids, *store, work.store.row_stats, work.store.logits)
            ]
        )
    return results


def _emulated(base, w1, w2, anchor, temps, seeds, tp_size):
    """Every rank in this process, the records gathered by hand."""
    num_rows = base.shape[0]
    shard = VOCAB // tp_size
    results = []
    for s in seeds:
        ranks = []
        for r in range(tp_size):
            work = _work(num_rows, tp_size)
            store = _q_store(num_rows)
            ids = torch.zeros(num_rows, STEPS + 1, dtype=torch.int64, device=DEV)
            ids[:, 0] = anchor.to(DEV)
            own = base[:, :, r * shard : (r + 1) * shard].contiguous().to(DEV)
            q_row_base = (torch.arange(num_rows, dtype=torch.int32) * STEPS).to(DEV)
            seed = torch.full((1,), s, dtype=torch.int32, device=DEV)
            blk = RaceBlock(
                own,
                ids[:, 0],
                w1.to(DEV),
                w2.to(DEV),
                ids[:, 1:],
                store,
                q_row_base,
                temps.to(DEV),
                seed,
                num_rows * VOCAB,
                work,
                r * shard,
                tp_size,
            )
            ranks.append((blk, ids, store, work))
        gathered = None
        for k in range(STEPS):
            gathered = torch.cat([blk.step(k, gathered).clone() for blk, *_ in ranks])
        for blk, *_ in ranks:
            blk.last(gathered)
        torch.cuda.synchronize()
        results.append(
            [
                [
                    t.clone().cpu()
                    for t in (ids, *store, work.store.row_stats, work.store.logits)
                ]
                for _, ids, store, work in ranks
            ]
        )
    return results


def _worker(tp_rank, tp_size, init_method, out_dir, call):
    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        base, w1, w2, anchor, temps, seeds = call
        work = _work(base.shape[0], tp_size)
        res = _block(
            base, w1, w2, anchor, temps, seeds, tp_rank, tp_size, work, _Group(tp_size)
        )
        torch.save(res, os.path.join(out_dir, f"rank{tp_rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "tp_size",
    [
        pytest.param(2, marks=pytest.mark.multi_gpu(2)),
        pytest.param(4, marks=pytest.mark.multi_gpu(4)),
        pytest.param(8, marks=pytest.mark.multi_gpu(8)),
    ],
)
@pytest.mark.parametrize("num_rows", [1, 5])
def test_race_ranks_draw_what_the_emulated_ranks_draw(tp_size, num_rows):
    base, w1, w2, anchor, temps = _inputs(num_rows, 11 + num_rows)
    seeds = [7, 8, 9]
    want = _emulated(base, w1, w2, anchor, temps, seeds, tp_size)
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(
            _worker,
            args=(
                tp_size,
                f"file://{tmp}/init",
                tmp,
                (base, w1, w2, anchor, temps, seeds),
            ),
            nprocs=tp_size,
            join=True,
        )
        got = [torch.load(os.path.join(tmp, f"rank{r}.pt")) for r in range(tp_size)]
    for b in range(len(seeds)):
        for r in range(tp_size):
            for name, g, w in zip(
                ("ids", "q ids", "q probs", "q meta", "row stats", "logits"),
                got[r][b],
                want[b][r],
            ):
                assert torch.equal(g, w), f"block {b} rank {r}: {name} differ"
        assert torch.equal(got[0][b][0], want[b][0][0])
    # different seeds draw differently somewhere
    assert not all(
        torch.equal(want[0][0][0], want[b][0][0]) for b in range(1, len(seeds))
    )


@pytest.mark.parametrize("custom", [False, True])
def test_race_records_take_the_gather_the_work_names(custom):
    """Each position's records go to the TP group's all-gather with the
    work's choice (`race_custom_gather`'s, made at arm time)."""
    seen = []

    class _Recording:
        world_size = 1

        def all_gather(self, x, dim=0, use_custom=False):
            seen.append(use_custom)
            return x.clone()

    base, w1, w2, anchor, temps = _inputs(2, 3)
    work = _work(2, 1, custom_all_gather=custom)
    _block(base, w1, w2, anchor, temps, [7], 0, 1, work, _Recording())
    assert seen == [custom] * STEPS


def test_a_row_without_race_rows_drafts_but_writes_no_q_or_race_rows():
    """A row staged no race rows (-1) still drafts the ids it would with
    them, but writes neither its q row nor the race store: ``l`` at its draft
    was never stored, and its verify reads no q (`DraftQStaging` gives a
    raced request without a race slot the -1 q base). The rows with race
    rows store theirs as they would with every row staged."""
    num_rows = 3
    base, w1, w2, anchor, temps = _inputs(num_rows, 5)
    temps = torch.ones(num_rows)
    work = _work(num_rows, 1)

    class _One:
        world_size = 1

        def all_gather(self, x, dim=0, use_custom=False):
            return x.clone()

    ids_skip, q_ids, probs, meta, stats, logits = _block(
        base, w1, w2, anchor, temps, [7], 0, 1, work, _One()
    )[0]
    skipped = slice(STEPS, 2 * STEPS)  # row 1's rows (its race base is -1)
    assert (logits[skipped] == UNWRITTEN).all()
    assert (stats[skipped] == UNWRITTEN).all()
    for got in (q_ids, probs, meta):
        assert (got[skipped] == UNWRITTEN).all(), "no q row written"
    # the same block with every row's race rows staged: every row drafts the
    # same ids, and the rows with race rows store the same q rows
    all_rows = (torch.arange(num_rows, dtype=torch.int32) * STEPS).to(DEV)
    full = race_work(STEPS, num_rows, num_rows * STEPS, VOCAB, all_rows, DEV)
    ids_full, _, probs_full, _, _, logits_full = _block(
        base, w1, w2, anchor, temps, [7], 0, 1, full, _One()
    )[0]
    assert torch.equal(ids_skip, ids_full)
    assert (probs_full[:, 0] > 0).all()
    for row in (0, 2):
        rows = slice(row * STEPS, (row + 1) * STEPS)
        assert torch.equal(logits[rows], logits_full[rows])
        assert torch.equal(probs[rows], probs_full[rows])
