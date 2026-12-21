# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fused race draft head (``draft_head``'s ``DraftHeadBuild.race``)
launched on two real TP ranks, held to race_sample's race of the s it stored
(``race_sample.race_check_block``, what the served
``MonoDraftModel._check_race`` compares): the ids bit for bit, the lse and
q(x) within float rounding, every rank alike. The stored s rows are held to
the host's ``(bf16(x . W) + W1[x_{j-1}] . W2) / T``, the raced marks and q
meta to the live q rows exactly.

One small build at DSv4.1's per-rank dims (TP 2: a 64640-id vocab shard,
hidden 5120, Markov rank 256, 5 positions), 3 requests (sampled, sampled,
greedy) on scattered q rows, x given (not from the backbone's state), two
seeds; the ranks' mailboxes a real ``PeerBuffer`` over HIP IPC.
"""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = [pytest.mark.multi_gpu(2), pytest.mark.arch("gfx950")]

TP = 2
VOCAB = 129280
HIDDEN = 5120
RANK_R = 256
WIDTH = 5
TEMPS = (1.0, 0.6, 0.0)
REQUESTS = len(TEMPS)
# each request's first q row; a fourth entry past the requests, so the noise
# counter's position stride (q rows x vocab) is not the requests' own
Q_BASE = (10, 0, 5, -1)
SEEDS = (1234, -77)
# |lse| and |q(x)| differences: served runs saw <= 3.8e-6
LSE_TOL = 2e-5
Q_TOL = 1e-5


class _Group:
    """The TP group's all-gather, over the gloo world."""

    world_size = TP

    def all_gather(self, x, dim=0, use_custom=False):
        parts = [torch.empty_like(x).cpu() for _ in range(TP)]
        dist.all_gather(parts, x.cpu())
        return torch.cat(parts, dim).to(x.device)


def _randn(gen, shape, seed, scale, dev):
    gen.manual_seed(seed)
    return (torch.randn(shape, generator=gen, device=dev) * scale).to(torch.bfloat16)


def _host_s(x, w, w1, w2_own, anchors, ids, temps):
    """[requests, WIDTH, shard] s of the head's own chain (its ids): the
    base logit rounded to bf16, the Markov bias in fp32, over T (greedy: 1);
    and each entry's tolerance, a bf16 ulp of the base (the MFMA's sum may
    round the other way) plus the bias's fp32 order."""
    base = (x.float() @ w.float().T).to(torch.bfloat16).float()
    base = base.view(REQUESTS, WIDTH, -1)
    prev = torch.cat([anchors[:, None], ids[:, :-1]], 1).long()
    val = base + w1[prev].float() @ w2_own.float().T
    t = torch.where(temps <= 1e-10, torch.ones_like(temps), temps)[:, None, None]
    ulp = torch.exp2(torch.floor(torch.log2(base.abs().clamp(min=1e-30))) - 7)
    return val / t, (ulp + 1e-4) / t


def _run(rank):
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from atom.model_ops.spec_sampling.draft.race_sample import (
        race_check_block,
        race_check_buffers,
        race_work,
    )
    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
    from atom.models.deepseek_v41.mono.kernels import draft_head as dh
    from atom.models.deepseek_v41.mono.kernels.peer_layout import peer_bytes
    from atom.mono.runtime import kernels
    from atom.mono.runtime.peer_memory import PeerBuffer
    from atom.sampling_params import SAMPLER_EPS

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda", rank)
    shard = VOCAB // TP
    key = dh.DraftHeadBuild(
        requests=REQUESTS,
        positions=WIDTH,
        vocab=shard,
        hidden=HIDDEN,
        rank_r=RANK_R,
        tp=TP,
        race=True,
        greedy_eps=SAMPLER_EPS,
    )
    assert key.refusal() is None, key.refusal()
    rows = REQUESTS * WIDTH

    gen = torch.Generator(device=dev)
    x = _randn(gen, (rows, HIDDEN), 1, 1.0, dev)
    w = _randn(gen, (shard, HIDDEN), 10 + rank, 0.02, dev)
    w1 = _randn(gen, (VOCAB, RANK_R), 2, 0.3, dev)
    w2 = _randn(gen, (VOCAB, RANK_R), 3, 0.3, dev)
    gen.manual_seed(4)
    anchors = torch.randint(
        0, VOCAB, (REQUESTS,), generator=gen, device=dev, dtype=torch.int32
    )

    peers = PeerBuffer(peer_bytes(key.peer), dist.group.WORLD, rank, TP, dev)
    q_row_base = torch.tensor(Q_BASE, dtype=torch.int32, device=dev)
    q_rows = len(Q_BASE) * WIDTH
    q_store = SparseQStore.allocate(q_rows, 1, dev)
    work = race_work(WIDTH, len(Q_BASE), q_rows, shard, dev)
    assert REQUESTS <= work.race_rows
    temps = torch.tensor(TEMPS, dtype=torch.float32, device=dev)
    seed = torch.zeros(1, dtype=torch.int32, device=dev)
    ids = torch.empty(rows, dtype=torch.int32, device=dev)
    embeds = torch.empty(rows, RANK_R, dtype=torch.bfloat16, device=dev)
    # race_sample's position stride: every q row base's whole vocab
    stride = len(Q_BASE) * VOCAB
    p = torch.Tensor.data_ptr
    args = {name: 0 for name in dh.ABI.names}
    args.update(
        x=p(x),
        w=p(w),
        w1=p(w1),
        w2=p(w2),
        anchor=p(anchors),
        ids=p(ids),
        embeds=p(embeds),
        temps=p(temps),
        seed=p(seed),
        qbase=p(q_row_base),
        qids=p(q_store[0]),
        qprobs=p(q_store[1]),
        qmeta=p(q_store[2]),
        lse=p(work.store.lse),
        raced=p(work.store.raced),
        sstore=p(work.store.logits),
        nstride=stride,
        qstride=q_store[0].stride(0),
        **peers.kernel_args(),
    )
    launch = kernels.launcher(key)
    live = torch.cat([torch.arange(b, b + WIDTH) for b in Q_BASE[:REQUESTS]])
    out = []
    for s in SEEDS:
        # every rank past the last launch's polls before its mailboxes clear
        torch.cuda.synchronize()
        dist.barrier()
        peers.bytes.zero_()
        for t in q_store:
            t.fill_(-1)
        work.store.logits.fill_(float("nan"))
        work.store.lse.fill_(float("nan"))
        work.store.raced.zero_()
        ids.fill_(-1)
        seed.fill_(s)
        torch.cuda.synchronize()
        dist.barrier()
        _run_compiled(launch, *dh.ABI.pack(args), torch.cuda.current_stream())
        torch.cuda.synchronize()
        head = ids.view(REQUESTS, WIDTH)
        check = race_check_buffers(work, q_store, len(Q_BASE), WIDTH)
        race_check_block(
            head,
            anchors,
            w1,
            w2,
            q_store,
            q_row_base[:REQUESTS],
            temps,
            seed,
            stride,
            work,
            check,
            rank * shard,
            _Group(),
        )
        torch.cuda.synchronize()
        want_s, tol = _host_s(
            x, w, w1, w2[rank * shard : (rank + 1) * shard], anchors, head, temps
        )
        got_s = work.store.logits[live.to(dev)].view(REQUESTS, WIDTH, shard)
        cpu = torch.Tensor.cpu
        out.append(
            {
                "ids": cpu(head),
                "check ids": cpu(check.out[:REQUESTS]),
                "q ids": cpu(q_store[0][:, 0]),
                "q probs": cpu(q_store[1][:, 0]),
                "q meta": cpu(q_store[2]),
                "lse": cpu(work.store.lse),
                "raced": cpu(work.store.raced),
                "check q probs": cpu(check.q_store[1][:, 0]),
                "check lse": cpu(check.lse),
                "check raced": cpu(check.raced),
                "stats": cpu(check.stats),
                # how far past its tolerance the stored s is (<= 0: within)
                "s excess": float(((got_s - want_s).abs() - tol).max()),
                "s stored": bool(torch.isfinite(got_s).all()),
            }
        )
    torch.cuda.synchronize()
    dist.barrier()
    peers.close()
    return out


def _worker(rank, init_method, out_dir):
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=TP)
    try:
        torch.save(_run(rank), os.path.join(out_dir, f"rank{rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_race_head_launch_matches_race_check_block():
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=(f"file://{tmp}/init", tmp), nprocs=TP, join=True)
        got = [torch.load(os.path.join(tmp, f"rank{r}.pt")) for r in range(TP)]
    live = torch.cat([torch.arange(b, b + WIDTH) for b in Q_BASE[:REQUESTS]])
    dead = torch.ones(len(Q_BASE) * WIDTH, dtype=torch.bool)
    dead[live] = False
    sampled = torch.tensor([t > 0 for t in TEMPS]).repeat_interleave(WIDTH)
    for k, s in enumerate(SEEDS):
        for r in range(TP):
            g = got[r][k]
            at = f"seed {s} rank {r}"
            ids = g["ids"].flatten()
            assert ((ids >= 0) & (ids < VOCAB)).all(), f"{at}: ids {g['ids']}"
            assert torch.equal(g["ids"], g["check ids"]), (
                f"{at}: head ids {g['ids'].tolist()} != race_check_block's "
                f"{g['check ids'].tolist()}"
            )
            assert g["s stored"], f"{at}: an s row not stored"
            assert g["s excess"] <= 0, f"{at}: s past the host's by {g['s excess']}"
            # each position's one-entry q row: the draft, q(x), lse, raced
            assert torch.equal(g["q ids"][live], ids), f"{at}: q ids"
            assert (g["q meta"][live] == torch.tensor([1, 0])).all(), f"{at}: q meta"
            assert (g["q meta"][dead] == -1).all(), f"{at}: q meta off the q rows"
            assert (g["q ids"][dead] == -1).all(), f"{at}: q ids off the q rows"
            assert (g["raced"][live] == 1).all(), f"{at}: raced marks"
            assert (g["raced"][dead] == 0).all(), f"{at}: raced off the q rows"
            assert g["lse"][dead].isnan().all(), f"{at}: lse off the q rows"
            assert torch.equal(g["raced"], g["check raced"]), f"{at}: raced"
            dq = (g["q probs"][live] - g["check q probs"][live]).abs().max()
            dlse = (g["lse"][live] - g["check lse"][live]).abs().max()
            assert dq <= Q_TOL, f"{at}: max |q(x) diff| {dq}"
            assert dlse <= LSE_TOL, f"{at}: max |lse diff| {dlse}"
            # a greedy request's q row: q(x) 1, lse 0
            greedy = live[~sampled]
            assert (g["q probs"][greedy] == 1).all(), f"{at}: greedy q(x)"
            assert (g["lse"][greedy] == 0).all(), f"{at}: greedy lse"
            assert (g["q probs"][live[sampled]] < 1).all(), f"{at}: sampled q(x)"
            # race_check_block's own tally agrees: no id differs
            assert g["stats"][0] == 0 and g["stats"][1] == live.numel(), g["stats"]
        # every rank picks, and publishes, alike
        for name in ("ids", "q ids", "q probs", "raced"):
            assert torch.equal(got[0][k][name], got[1][k][name]), f"seed {s}: {name}"
        assert torch.equal(got[0][k]["lse"][live], got[1][k]["lse"][live]), s
    # a greedy request draws the same block at any seed; the sampled ones not
    first, second = got[0][0]["ids"], got[0][1]["ids"]
    for b, t in enumerate(TEMPS):
        if t == 0:
            assert torch.equal(first[b], second[b])
    assert not torch.equal(first[:2], second[:2]), "two seeds drew the same blocks"
