# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race verify (`race_verify`) over real TP ranks, its slot records
crossing by the peer buffer: every rank decides alike, and the same tokens and
outcome as the Triton oracle in one process (the records gathered by hand),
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
from atom.model_ops.spec_sampling.targets import RACE_ARCHS
from atom.model_ops.spec_sampling.verify.race_plan import (
    RACE_WORDS,
    geometry,
    rank_offset,
)
from atom.model_ops.spec_sampling.verify.race_verify import (
    HeadLogits,
    RaceVerifyWork,
    race_verify_fixup,
    race_verify_warmup,
)
from atom.sampling_params import SAMPLER_EPS
from gpu.race_oracle import (
    OracleRaceWork,
    oracle_race_decide,
    oracle_race_pass,
)

DEV = "cuda"
STEPS = 5
VOCAB = 4096
SLOTS_PER_REQ = STEPS + 1


def _inputs(batch_size, seed, vocab_size=VOCAB, steps=STEPS):
    """One verify's inputs, the whole vocab (sharded per rank later)."""
    g = torch.Generator().manual_seed(seed)
    width = steps + 1
    slots = batch_size * width
    temps = torch.tensor([1.0, 0.6, 1e-6, 1.3] * batch_size)[:batch_size]
    logits = (torch.randn(slots, vocab_size, generator=g) * 3).to(torch.bfloat16)
    lf = logits.float()
    t = temps.repeat_interleave(width)[:, None].clamp_min(1e-3)
    row_max = lf.max(1).values
    inv_z = 1.0 / torch.exp((lf - row_max[:, None]) / t).sum(1)
    # request b's draft position j: its logits, max and log Z
    draft_logits = torch.randn(batch_size, steps, vocab_size, generator=g) * 2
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
            torch.full((batch_size,), steps - 2, dtype=torch.int32),
            torch.arange(batch_size, dtype=torch.int32) * 100 + 12,
        ]
    )
    # requests 1, 4, 7, ...: drafted by the top-n draft (no race rows), the
    # rest raced, their race rows in reverse order -- one verify mixes both
    race_row_base = (batch_size - 1 - torch.arange(batch_size, dtype=torch.int32)) * (
        steps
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
            [b * width + j for b in range(batch_size) for j in range(steps)],
            dtype=torch.int64,
        ),
        "bonus": torch.arange(batch_size, dtype=torch.int64) * width + steps,
        "out": torch.zeros(batch_size, width, dtype=torch.int32),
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


def _emulated(calls, batch_size, tp_size, block, rates, stream_ids=None):
    """Triton oracle only. Gather each rank's records by hand."""
    shard = calls[0][1]["logits"].shape[-1] // tp_size
    works = [
        OracleRaceWork(
            calls[0][1]["out"].numel(), calls[0][1]["out"].shape[1] - 1, shard, DEV
        )
        for _ in range(tp_size)
    ]
    results = []
    for step, x in calls:
        ranks = [_on_rank(x, r, tp_size) for r in range(tp_size)]
        recs = []
        for r, (store, renorm, d) in enumerate(ranks):
            if stream_ids is not None:
                d["streams"] = stream_ids.to(DEV)
            works[r].verifies += 1
            recs.append(
                oracle_race_pass(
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
            oracle_race_decide(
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


def _fixup(work, x, step, block, rates, tp_rank, tp_size):
    store, renorm, d = _on_rank(x, tp_rank, tp_size)
    race_verify_fixup(
        d["out"],
        d["outcome"],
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
        rates,
        work,
    )
    torch.cuda.synchronize()
    return d["out"].cpu(), d["outcome"].cpu()


@pytest.mark.arch(*RACE_ARCHS)
@pytest.mark.parametrize(
    "field, dtype, reason",
    [
        ("target", torch.int32, "int64"),
        ("bonus", torch.int32, "int64"),
        ("logits", torch.float32, "bf16"),
    ],
)
def test_race_rejects_invalid_inputs_before_prepare(monkeypatch, field, dtype, reason):
    work = RaceVerifyWork(SLOTS_PER_REQ, STEPS, VOCAB, DEV, 0, 1)
    work.open_peers(None)
    x = _inputs(1, 37)
    prepared = []

    def stop(*args):
        prepared.append(args)
        raise RuntimeError("reached prepare")

    monkeypatch.setattr(work, "prepare", stop)
    with pytest.raises(RuntimeError, match="reached prepare"):
        _fixup(work, x, 1, True, None, 0, 1)
    x[field] = x[field].to(dtype)
    with pytest.raises(ValueError, match=reason):
        _fixup(work, x, 1, True, None, 0, 1)
    assert len(prepared) == 1


def _worker(tp_rank, tp_size, init_method, out_dir, call):

    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        calls, batch_size, block, rates = call
        work = RaceVerifyWork(
            batch_size * SLOTS_PER_REQ, STEPS, VOCAB // tp_size, DEV, tp_rank, tp_size
        )
        work.open_peers(dist.group.WORLD)
        # as served: the kernels compiled first, which writes and pulls nothing
        race_verify_warmup(work, block, rates is not None)
        before = len(work.launchers)
        res = [
            _fixup(work, x, step, block, rates, tp_rank, tp_size) for step, x in calls
        ]
        served = len(work.launchers)
        torch.save((res, before, served), os.path.join(out_dir, f"rank{tp_rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.arch(*RACE_ARCHS)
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
    """Real ranks through the peer buffer decide what the Triton oracle ranks
    decide, and the arm-time warmup compiled the specialization they run
    for this TP group, CTA count and acceptance rule. No rank compiles
    its first raced verify while peers wait for its records."""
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
        res, before, served = got[r]
        assert served == before, f"rank {r} compiled after the warmup"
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


# Product and oracle on the TP8 shard. Full vocabulary stresses only the oracle.
@pytest.mark.arch(*RACE_ARCHS)
@pytest.mark.parametrize(
    "vocab_size", [129280 // 8, pytest.param(129280, id="oracle-only-full-vocab")]
)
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
    work = OracleRaceWork(batch_size * SLOTS_PER_REQ, STEPS, vocab_size, DEV)
    product = None
    if vocab_size == 129280 // 8:
        product = RaceVerifyWork(
            batch_size * SLOTS_PER_REQ, STEPS, vocab_size, DEV, 0, 1
        )
        product.open_peers(None)
    first = None
    active = ((x["race_row_base"] >= 0) & (x["temps"] > SAMPLER_EPS)).repeat_interleave(
        SLOTS_PER_REQ
    )
    for n in range(replays):
        out, outcome = d["out"].clone(), d["outcome"].clone()
        work.verifies += 1
        rec = oracle_race_pass(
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
        oracle_race_decide(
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
        if product is not None:
            actual = _fixup(product, x, step, True, None, 0, 1)
            for value, oracle in zip(actual, got[1:], strict=True):
                assert torch.equal(value, oracle), n
            # One chunk per launch. Compare FlyDSL's tagged mass to itself
            # across replays, independent of the oracle's reduction order.
            tag = int(product.peers.launch_counts[0])
            assert tag == n + 1
            start = rank_offset(1, tag & 1)
            pairs = product.peers.bytes[start:].view(torch.int32)[
                : active.numel() * RACE_WORDS * 2
            ]
            mass = pairs.view(-1, RACE_WORDS, 2)[:, 4].cpu()[active]
            assert (mass[:, 1] == tag).all()
            bits = mass[:, 0].contiguous()
            if n == 0:
                baseline = bits
                assert (bits.view(torch.float32) > 0).any()
            else:
                assert torch.equal(bits, baseline), n
        if first is None:
            first = got
            raced = (d["race_row_base"] >= 0).repeat_interleave(SLOTS_PER_REQ).cpu()
            assert (got[0][raced, 0].view(torch.float32) > 0).any()
            continue
        for name, g, w in zip(("records", "tokens", "outcome"), got, first):
            assert torch.equal(g, w), f"replay {n}: {name} differ"


@pytest.mark.arch(*RACE_ARCHS)
@pytest.mark.parametrize(
    "batch_size,block,rates",
    [(1, False, None), (16, True, (1.0, 1.0, 0.0, 0.0, 0.0)), (85, True, None)],
)
def test_standalone_replay_advances_per_chunk(batch_size, block, rates):
    """Run the production stages with local peer storage, including empty chunks."""

    n = batch_size * SLOTS_PER_REQ
    x = _inputs(batch_size, 911, VOCAB)
    x["temps"].fill_(1.0)
    x["race_row_base"].fill_(-1)
    x["race_row_base"][-1] = 0
    x["streams"] += 1 << 40
    step = 7120
    streams = (x["streams"], x["streams"] + 217)
    ref = []
    for stream_ids in streams:
        ref.extend(_emulated([(step, x)], batch_size, 1, block, rates, stream_ids))
    store, renorm, d = _on_rank(x, 0, 1)
    work = RaceVerifyWork(n, STEPS, VOCAB, DEV, 0, 1)
    work.open_peers(None)
    counts = work.peers.launch_counts
    counts[0] = 2147483646
    logits = d["logits"][:, 0]
    copies = torch.stack((torch.zeros_like(logits), logits))
    parity = torch.ones(2, device=DEV, dtype=torch.int64)
    source = HeadLogits(copies, parity)

    def invoke():
        race_verify_fixup(
            d["out"],
            d["outcome"],
            source,
            d["target"],
            d["bonus"],
            renorm,
            store,
            d["race_row_base"],
            d["temps"],
            d["streams"],
            step,
            block,
            rates,
            work,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()
    requests_per_launch = geometry(batch_size, SLOTS_PER_REQ).requests_per_launch
    chunks = (batch_size - 1) // requests_per_launch + 1
    for j, stream_ids in enumerate(streams):
        d["streams"].copy_(stream_ids)
        if j:
            copies[0].copy_(logits)
            copies[1].zero_()
            parity.zero_()
        graph.replay()
        assert (
            counts[0].item() & 0x7FFFFFFF
            == (2147483646 + (2 + j) * chunks) & 0x7FFFFFFF
        )
        assert counts[1].item() == 0
        for k, got in enumerate((d["out"], d["outcome"])):
            assert torch.equal(got.cpu(), ref[j][0][k])


@pytest.mark.arch(*RACE_ARCHS)
@pytest.mark.parametrize("block,forced", [(False, False), (True, False), (True, True)])
def test_race_positions_across_wave32_boundary(block, forced):
    """The tail, bonus and high-half stripe winners survive a second lane group."""
    stops = torch.tensor([31, 32, 33, 63], device=DEV, dtype=torch.int32)
    if forced:
        stops.fill_(33)
    slots, vocab = 64, 16160
    steps = slots - 1
    batch = stops.numel()
    n = batch * slots
    pos = torch.arange(slots, device=DEV, dtype=torch.int32)
    draft = pos.expand(batch, slots).contiguous()
    keep = pos < stops[:, None]
    # Stripe 62, second half. Each row has exactly one possible target.
    tail = 16000 + pos
    winner = torch.where(keep, draft, tail)
    logits = torch.full((n, 1, vocab), -torch.inf, device=DEV, dtype=torch.bfloat16)
    logits.view(n, vocab).scatter_(1, winner.reshape(-1, 1).long(), 0.0)
    q = torch.full((batch * steps, vocab), -torch.inf, device=DEV)
    q.scatter_(1, draft[:, :steps].reshape(-1, 1).long(), 0.0)
    store = RaceStore(q, torch.zeros(batch * steps, 2, device=DEV))
    renorm = SimpleNamespace(
        px=keep.flatten().float(),
        qx=torch.ones(n, device=DEV),
        draft_token=draft.flatten(),
        row_max=torch.zeros(n, device=DEV),
        inv_z_f=torch.ones(n, device=DEV),
        argmax=torch.full_like(winner.flatten(), -3),  # poison unused fallback
        floor_key=torch.zeros(n, device=DEV, dtype=torch.int32),
    )
    rows = torch.arange(n, device=DEV).view(batch, slots)
    out = torch.full_like(draft, -2)
    status = torch.zeros(3, batch, device=DEV, dtype=torch.int32)
    work = RaceVerifyWork(n, steps, vocab, DEV, 0, 1)
    work.open_peers(None)
    race_verify_fixup(
        out,
        status,
        logits,
        rows[:, :steps].flatten(),
        rows[:, steps].contiguous(),
        renorm,
        store,
        torch.arange(batch, device=DEV, dtype=torch.int32) * steps,
        torch.ones(batch, device=DEV),
        torch.arange(batch, device=DEV),
        17,
        block,
        (1.0,) * 33 + (0.0,) * 30 if forced else None,
        work,
    )
    assert torch.equal(status, torch.stack((stops, steps - stops, stops)))
    assert torch.equal(out, torch.where(pos <= stops[:, None], winner, -1))
