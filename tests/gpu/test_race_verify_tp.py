# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race verify (`race_verify`) over real TP ranks, its slot records
crossing by the peer buffer: every rank decides alike, and the same tokens and
outcome as the ranks emulated in one process (the records gathered by hand),
over back-to-back verifies (each verify's tag marks its words) after the
arm-time warmup, which compiles what they run; a request the top-n draft
drafted (no race rows) keeps the chain's verdict."""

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
SLOTS_PER_REQ = STEPS + 1


def _inputs(batch_size, seed, vocab_size=VOCAB):
    """One verify's inputs, the whole vocab (sharded per rank later)."""
    g = torch.Generator().manual_seed(seed)
    slots = batch_size * SLOTS_PER_REQ
    temps = torch.tensor([1.0, 0.6, 1e-6, 1.3] * batch_size)[:batch_size]
    logits = (torch.randn(slots, vocab_size, generator=g) * 3).to(torch.bfloat16)
    lf = logits.float()
    t = temps.repeat_interleave(SLOTS_PER_REQ)[:, None].clamp_min(1e-3)
    row_max = lf.max(1).values
    inv_z = 1.0 / torch.exp((lf - row_max[:, None]) / t).sum(1)
    # request b's draft position j: its logits, max and log Z
    draft_logits = torch.randn(batch_size, STEPS, vocab_size, generator=g) * 2
    draft_max = draft_logits.max(2).values
    draft_log_z = torch.logsumexp(
        (draft_logits.double() - draft_max.double()[..., None])
        / temps.double()[:, None, None],
        2,
    ).float()
    renorm = {
        "row_max": row_max,
        "inv_z_f": inv_z,
        "floor_key": torch.zeros(slots, dtype=torch.int32),
        "px": torch.rand(slots, generator=g) * 0.5 + 0.05,
        "qx": torch.rand(slots, generator=g) * 0.5 + 0.05,
        "argmax": lf.argmax(1).to(torch.int32),
        "draft_token": torch.randint(
            0, vocab_size, (slots,), generator=g, dtype=torch.int32
        ),
    }
    outcome = torch.stack(
        [
            torch.full((batch_size,), 2, dtype=torch.int32),
            torch.full((batch_size,), STEPS - 2, dtype=torch.int32),
            torch.arange(batch_size, dtype=torch.int32) * 100 + 12,
        ]
    )
    # requests 1, 4, 7, ...: drafted by the top-n draft (no race rows), the
    # rest raced, their race rows in reverse order -- one verify mixes both
    race_row_base = (batch_size - 1 - torch.arange(batch_size, dtype=torch.int32)) * (
        STEPS
    )
    race_row_base[1::3] = -1
    return {
        "logits": logits.view(slots, 1, vocab_size),
        # the race store, by race row: request b's rows at its race row base
        "draft_logits": draft_logits.flip(0).reshape(-1, vocab_size),
        "row_stats": torch.stack([draft_max, draft_log_z], 2).flip(0).reshape(-1, 2),
        "race_row_base": race_row_base,
        "renorm": renorm,
        "temps": temps,
        "streams": torch.arange(batch_size, dtype=torch.int64) * 3 + 1,
        # int64, as served (the drafter's target / bonus logits index buffers)
        "target": torch.tensor(
            [b * SLOTS_PER_REQ + j for b in range(batch_size) for j in range(STEPS)],
            dtype=torch.int64,
        ),
        "bonus": torch.arange(batch_size, dtype=torch.int64) * SLOTS_PER_REQ + STEPS,
        "out": torch.zeros(batch_size, SLOTS_PER_REQ, dtype=torch.int32),
        "outcome": outcome,
    }


def _on_rank(x, tp_rank, tp_size):
    shard = x["logits"].shape[-1] // tp_size
    sl = slice(tp_rank * shard, (tp_rank + 1) * shard)
    store = RaceStore(
        x["draft_logits"][:, sl].contiguous().to(DEV), x["row_stats"].to(DEV)
    )
    renorm = SimpleNamespace(**{k: v.to(DEV) for k, v in x["renorm"].items()})
    dev = {
        k: x[k].to(DEV)
        for k in (
            "logits",
            "temps",
            "streams",
            "race_row_base",
            "target",
            "bonus",
            "out",
            "outcome",
        )
    }
    return store, renorm, dev


def _emulated(calls, batch_size, tp_size, block, rates):
    """Every rank in this process, the records gathered by hand."""
    shard = VOCAB // tp_size
    works = [
        RaceVerifyWork(batch_size * SLOTS_PER_REQ, STEPS, shard, DEV)
        for _ in range(tp_size)
    ]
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
                    d["race_row_base"],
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
                d["race_row_base"],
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


def _compiled(kernel) -> int:
    """How many specializations ``kernel`` (a `triton.jit` function) has
    compiled, over every device."""
    return sum(len(cache[0]) for cache in kernel.device_caches.values())


def _fixup(work, x, step, block, rates, tp_rank, tp_size, index_dtype=torch.int64):
    store, renorm, d = _on_rank(x, tp_rank, tp_size)
    race_verify_fixup(
        d["out"],
        d["outcome"],
        d["logits"],
        d["target"].to(index_dtype),
        d["bonus"].to(index_dtype),
        renorm,
        store,
        d["race_row_base"],
        d["temps"],
        d["streams"],
        step,
        block,
        rates,
        work,
        tp_rank,
        tp_size,
    )
    torch.cuda.synchronize()
    return d["out"].cpu(), d["outcome"].cpu()


def _worker(tp_rank, tp_size, init_method, out_dir, call):
    from atom.model_ops.spec_sampling.verify import race_verify as rv

    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        calls, batch_size, block, rates = call
        work = RaceVerifyWork(batch_size * SLOTS_PER_REQ, STEPS, VOCAB // tp_size, DEV)
        work.open_peers(dist.group.WORLD, tp_rank, tp_size)
        # as served: the kernels compiled first, which writes and pulls nothing
        store0 = _on_rank(calls[0][1], tp_rank, tp_size)[0]
        race_verify_warmup(work, store0, tp_rank, tp_size, block, DEV)
        before = (_compiled(rv._race_pass), _compiled(rv._race_decide))
        res = [
            _fixup(work, x, step, block, rates, tp_rank, tp_size) for step, x in calls
        ]
        served = (_compiled(rv._race_pass), _compiled(rv._race_decide))
        # an index dtype the warmup did not see compiles: the count sees it
        step, x = calls[-1]
        _fixup(work, x, step + 1, block, rates, tp_rank, tp_size, torch.int32)
        control = _compiled(rv._race_pass)
        torch.save(
            (res, before, served, control), os.path.join(out_dir, f"rank{tp_rank}.pt")
        )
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
# 20: a verify past the race's 16 rows still holds raced requests
@pytest.mark.parametrize("batch_size", [1, 5, 20])
@pytest.mark.parametrize("block", [False, True])
# forced acceptance: the accept decision follows the rates
@pytest.mark.parametrize("rates", [None, (0.9, 0.7, 0.5, 0.3, 0.2)])
def test_race_verify_peers_decide_what_the_gathered_ranks_decide(
    tp_size, batch_size, block, rates
):
    """Real ranks through the peer buffer decide what the emulated ranks
    decide, and the arm-time warmup compiled the specialization they run
    (`PEER`, ``TP_SIZE=tp_size``, int64 indices): no rank's first raced
    verify compiles while its peers spin for its records."""
    calls = [(step, _inputs(batch_size, 31 + step)) for step in (3, 4, 5)]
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
    for r in range(tp_size):
        res, before, served, control = got[r]
        assert served == before, f"rank {r} compiled after the warmup"
        assert control > served[0], "the compile count missed a new dtype"
        for v in range(len(calls)):
            for name, g, w in zip(("tokens", "outcome"), res[v], want[v][r]):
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


# a V4.1 rank's vocab shard at TP8 (16 blocks) and at TP1 (127 blocks)
@pytest.mark.parametrize("vocab_size", [129280 // 8, 129280])
def test_race_verify_residual_mass_same_bits_in_any_block_order(vocab_size):
    """A slot's residual mass ``R`` -- the block rule's ``h`` turns on its
    last bit (``u <= h``) -- is the same bits however its blocks arrive:
    one verify replayed, every replay's records and decisions bit-identical.
    The blocks' partials span decades (a bias a block), so a sum in arrival
    order (a float ``atomic_add``) differs between replays."""
    batch_size, step, replays = 20, 7, 40
    x = _inputs(batch_size, 97, vocab_size)
    blocks = torch.arange(vocab_size) // 1024
    x["logits"] = (x["logits"].float() - 0.7 * blocks).to(torch.bfloat16)
    lf = x["logits"].float()[:, 0]
    t = x["temps"].repeat_interleave(SLOTS_PER_REQ)[:, None].clamp_min(1e-3)
    x["renorm"]["row_max"] = lf.max(1).values
    x["renorm"]["inv_z_f"] = 1.0 / torch.exp(
        (lf - lf.max(1, keepdim=True).values) / t
    ).sum(1)
    x["renorm"]["argmax"] = lf.argmax(1).to(torch.int32)
    store, renorm, d = _on_rank(x, 0, 1)
    work = RaceVerifyWork(batch_size * SLOTS_PER_REQ, STEPS, vocab_size, DEV)
    first = None
    for n in range(replays):
        out, outcome = d["out"].clone(), d["outcome"].clone()
        work.verifies += 1
        rec = race_verify_pass(
            out,
            d["logits"],
            d["target"],
            d["bonus"],
            renorm,
            store,
            d["race_row_base"],
            d["temps"],
            d["streams"],
            step,
            True,
            work,
            0,
            1,
        ).clone()
        race_verify_decide(
            rec,
            out,
            outcome,
            renorm,
            d["temps"],
            d["race_row_base"],
            d["streams"],
            step,
            True,
            None,
            work,
            1,
        )
        torch.cuda.synchronize()
        got = (rec.view(torch.int32).cpu(), out.cpu(), outcome.cpu())
        if first is None:
            first = got
            raced = (d["race_row_base"] >= 0).repeat_interleave(SLOTS_PER_REQ).cpu()
            assert (got[0][raced, 0].view(torch.float32) > 0).any()
            continue
        for name, g, w in zip(("records", "tokens", "outcome"), got, first):
            assert torch.equal(g, w), f"replay {n}: {name} differ"
