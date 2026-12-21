# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race verify (`race_verify`) over real TP ranks, its slot records
crossing by the peer buffer: every rank decides alike, and the same tokens and
outcome as the ranks emulated in one process (the records gathered by hand),
over back-to-back verifies (each verify's tag marks its words); a request
the top-n draft drafted (not ``raced``) keeps the chain's verdict."""

import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.model_ops.spec_sampling.draft.race_sample import RaceStore
from atom.model_ops.spec_sampling.verify.race_verify import (
    RaceVerifyWork,
    race_verify_decide,
    race_verify_fixup,
    race_verify_pass,
    race_verify_warmup,
)

DEV = "cuda"
STEPS = 5
VOCAB = 4096
SPR = STEPS + 1


def _inputs(batch_size, tp_size, seed):
    """One verify's inputs, the whole vocab (sharded per rank later)."""
    g = torch.Generator().manual_seed(seed)
    slots = batch_size * SPR
    temps = torch.tensor([1.0, 0.6, 1e-6, 1.3] * batch_size)[:batch_size]
    logits = (torch.randn(slots, VOCAB, generator=g) * 3).to(torch.bfloat16)
    lf = logits.float()
    t = temps.repeat_interleave(SPR)[:, None].clamp_min(1e-3)
    row_max = lf.max(1).values
    inv_z = 1.0 / torch.exp((lf - row_max[:, None]) / t).sum(1)
    s = torch.randn(batch_size * STEPS, VOCAB, generator=g) * 2
    renorm = {
        "row_max": row_max,
        "inv_z_f": inv_z,
        "floor_key": torch.zeros(slots, dtype=torch.int32),
        "px": torch.rand(slots, generator=g) * 0.5 + 0.05,
        "qx": torch.rand(slots, generator=g) * 0.5 + 0.05,
        "argmax": lf.argmax(1).to(torch.int32),
        "draft_token": torch.randint(
            0, VOCAB, (slots,), generator=g, dtype=torch.int32
        ),
    }
    outcome = torch.stack(
        [
            torch.full((batch_size,), 2, dtype=torch.int32),
            torch.full((batch_size,), STEPS - 2, dtype=torch.int32),
            torch.arange(batch_size, dtype=torch.int32) * 100 + 12,
        ]
    )
    return {
        "logits": logits.view(slots, tp_size, VOCAB // tp_size),
        "s": s,
        "lse": torch.logsumexp(s, 1),
        # requests 1, 4, 7, ...: drafted by the top-n draft (a block past the
        # threshold), the rest raced -- one verify mixes the two
        "raced": (torch.arange(batch_size * STEPS) // STEPS % 3 != 1).to(torch.int32),
        "renorm": renorm,
        "temps": temps,
        "streams": torch.arange(batch_size, dtype=torch.int64) * 3 + 1,
        "q_row_base": torch.arange(batch_size, dtype=torch.int32) * STEPS,
        # int64, as served (the drafter's target / bonus logits index buffers)
        "target": torch.tensor(
            [b * SPR + j for b in range(batch_size) for j in range(STEPS)],
            dtype=torch.int64,
        ),
        "bonus": torch.arange(batch_size, dtype=torch.int64) * SPR + STEPS,
        "out": torch.zeros(batch_size, SPR, dtype=torch.int32),
        "outcome": outcome,
    }


def _on_rank(x, tp_rank, tp_size):
    shard = VOCAB // tp_size
    sl = slice(tp_rank * shard, (tp_rank + 1) * shard)
    store = RaceStore(
        x["s"][:, sl].contiguous().to(DEV), x["lse"].to(DEV), x["raced"].to(DEV)
    )
    renorm = SimpleNamespace(**{k: v.to(DEV) for k, v in x["renorm"].items()})
    dev = {
        k: x[k].to(DEV)
        for k in (
            "logits",
            "temps",
            "streams",
            "q_row_base",
            "target",
            "bonus",
            "out",
            "outcome",
        )
    }
    return store, renorm, dev


def _emulated(calls, batch_size, tp_size, block, rates):
    """Every rank in this process, the records gathered by hand."""
    works = [RaceVerifyWork(batch_size * SPR, STEPS, DEV) for _ in range(tp_size)]
    results = []
    for step, x in calls:
        ranks = [_on_rank(x, r, tp_size) for r in range(tp_size)]
        recs = []
        for r, (store, renorm, d) in enumerate(ranks):
            works[r].verifies += 1
            recs.append(
                race_verify_pass(
                    d["out"],
                    d["logits"],
                    d["target"],
                    d["bonus"],
                    renorm,
                    store,
                    d["q_row_base"],
                    d["temps"],
                    d["streams"],
                    step,
                    block,
                    works[r],
                    r,
                    tp_size,
                ).clone()
            )
        gathered = torch.cat(recs)
        for r, (store, renorm, d) in enumerate(ranks):
            race_verify_decide(
                gathered,
                d["out"],
                d["outcome"],
                renorm,
                d["temps"],
                d["q_row_base"],
                store.raced,
                d["streams"],
                step,
                block,
                rates,
                works[r],
                tp_size,
            )
        torch.cuda.synchronize()
        results.append([(d["out"].cpu(), d["outcome"].cpu()) for *_, d in ranks])
    return results


def _worker(tp_rank, tp_size, init_method, out_dir, call):
    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        calls, batch_size, block, rates = call
        work = RaceVerifyWork(batch_size * SPR, STEPS, DEV)
        work.open_peers(dist.group.WORLD, tp_rank, tp_size)
        # as served: the kernels compiled first, which writes and pulls nothing
        store0 = _on_rank(calls[0][1], tp_rank, tp_size)[0]
        race_verify_warmup(work, store0, STEPS, tp_rank, tp_size, block, DEV)
        res = []
        for step, x in calls:
            store, renorm, d = _on_rank(x, tp_rank, tp_size)
            race_verify_fixup(
                d["out"],
                d["outcome"],
                d["logits"],
                d["target"],
                d["bonus"],
                renorm,
                store,
                d["q_row_base"],
                d["temps"],
                d["streams"],
                step,
                block,
                rates,
                work,
                tp_rank,
                None,
                tp_size,
            )
            torch.cuda.synchronize()
            res.append((d["out"].cpu(), d["outcome"].cpu()))
        torch.save(res, os.path.join(out_dir, f"rank{tp_rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _compiled(kernel) -> int:
    """How many specializations ``kernel`` (a `triton.jit` function) has
    compiled, over every device."""
    return sum(len(cache[0]) for cache in kernel.device_caches.values())


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32])
def test_race_verify_warmup_compiles_what_serving_runs(block, index_dtype):
    """After `race_verify_warmup`, a verify with serving's inputs (int64
    target / bonus logits indices, the drafter's buffers) compiles nothing:
    no rank's first raced verify compiles while its peers spin for its
    records. The int32 case shows the check sees a dtype the warmup missed."""
    from atom.model_ops.spec_sampling.verify import race_verify as rv

    x = _inputs(3, 1, 41)
    store, renorm, d = _on_rank(x, 0, 1)
    work = RaceVerifyWork(3 * SPR, STEPS, DEV)
    race_verify_warmup(work, store, STEPS, 0, 1, block, DEV)
    before = (_compiled(rv._race_pass), _compiled(rv._race_decide))
    for rates in (None, (0.9, 0.7, 0.5, 0.3, 0.2)):
        race_verify_fixup(
            d["out"],
            d["outcome"],
            d["logits"],
            d["target"].to(index_dtype),
            d["bonus"].to(index_dtype),
            renorm,
            store,
            d["q_row_base"],
            d["temps"],
            d["streams"],
            3,
            block,
            rates,
            work,
            0,
            None,
            1,
        )
    torch.cuda.synchronize()
    after = (_compiled(rv._race_pass), _compiled(rv._race_decide))
    if index_dtype == torch.int64:
        assert after == before, f"compiled after the warmup: {before} -> {after}"
    else:
        assert after[0] > before[0]


@pytest.mark.parametrize(
    "tp_size",
    [
        pytest.param(2, marks=pytest.mark.multi_gpu(2)),
        pytest.param(4, marks=pytest.mark.multi_gpu(4)),
        pytest.param(8, marks=pytest.mark.multi_gpu(8)),
    ],
)
# 20: a verify past the race's 16 rows still holds raced requests
@pytest.mark.parametrize("batch_size", [1, 5, 20])
@pytest.mark.parametrize("block", [False, True])
# forced acceptance: the accept decision follows the rates
@pytest.mark.parametrize("rates", [None, (0.9, 0.7, 0.5, 0.3, 0.2)])
def test_race_verify_peers_decide_what_the_gathered_ranks_decide(
    tp_size, batch_size, block, rates
):
    calls = [(step, _inputs(batch_size, tp_size, 31 + step)) for step in (3, 4, 5)]
    want = _emulated(calls, batch_size, tp_size, block, rates)
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(
            _worker,
            args=(
                tp_size,
                f"file://{tmp}/init",
                tmp,
                (calls, batch_size, block, rates),
            ),
            nprocs=tp_size,
            join=True,
        )
        got = [torch.load(os.path.join(tmp, f"rank{r}.pt")) for r in range(tp_size)]
    for v in range(len(calls)):
        for r in range(tp_size):
            for name, g, w in zip(("tokens", "outcome"), got[r][v], want[v][r]):
                assert torch.equal(g, w), f"verify {v} rank {r}: {name} differ"
    # the top-n drafted requests kept the chain's verdicts and tokens
    for v, (_, x) in enumerate(calls):
        for b in range(1, batch_size, 3):
            assert torch.equal(want[v][0][0][b], x["out"][b])
            assert torch.equal(want[v][0][1][:, b], x["outcome"][:, b])
    # the sampled requests' verdicts moved off the chain's somewhere
    assert any(
        not torch.equal(want[v][0][1], calls[v][1]["outcome"])
        for v in range(len(calls))
    )
