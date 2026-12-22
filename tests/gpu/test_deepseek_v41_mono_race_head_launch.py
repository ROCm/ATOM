# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fused race draft head (``draft_head``'s ``DraftHeadBuild.race``)
launched on two real TP ranks, held to race_sample's race of the logits it
stored (``race_sample.race_check_block``, what the served
``MonoDraftModel._check_race`` compares): the ids bit for bit, the row max
``M`` exactly, ``log Z`` and q(x) within float rounding, every rank alike.
The stored logits are held to the host's ``bf16(x . W) + W1[x_{j-1}] . W2``,
the q rows and ``(M, log Z)`` to the rows the requests own exactly.

The build at DSv4.1's TP8 vocab shard (16160 ids, 127 tasks of 128: one race
tile each), hidden 5120, Markov rank 256, 5 positions, on two ranks (a
32320-id vocab); x given (not from the backbone's state); the ranks'
mailboxes a real ``PeerBuffer`` over HIP IPC. Two cases:

- random tables, 4 requests (sampled, sampled, greedy, sampled) on scattered
  q rows and race rows, the last with a q row and no race row, two seeds;
- a low temperature (as ``test_race_lossless_dist``'s): every row's logits
  20 at one id of each rank, tied or a float32 ulp apart, 0 elsewhere --
  the race still draws from ``softmax(l / T)`` and stores the q it draws
  from (tied: both ids drawn, q(x) 1/2 each).
"""

import math
import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = [pytest.mark.multi_gpu(2), pytest.mark.arch("gfx950")]

TP = 2
SHARD = 16160
VOCAB = SHARD * TP
HIDDEN = 5120
RANK_R = 256
WIDTH = 5
# each request's first q row and first race row; a fifth entry past the
# requests, so the noise counter's position stride (q rows x vocab) is not
# the requests' own
Q_BASE = (10, 0, 5, 15, -1)
RACE_BASE = (5, 10, 0, -1, -1)
RACE_SLOTS = 3
# |log Z| and |q(x)| differences: served runs saw <= 3.8e-6
LOGZ_TOL = 2e-5
Q_TOL = 1e-5
# the low-temperature case: the tied ids, one on each rank's shard (a task
# of its own on each), 20 at both, the second ``gap`` lower
TIE = (37, SHARD + 2000)
ULP = 2.0**-19  # a float32 ulp at 20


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


def _random_tables(rank, rows, dev):
    gen = torch.Generator(device=dev)
    x = _randn(gen, (rows, HIDDEN), 1, 1.0, dev)
    w = _randn(gen, (SHARD, HIDDEN), 10 + rank, 0.02, dev)
    w1 = _randn(gen, (VOCAB, RANK_R), 2, 0.3, dev)
    w2 = _randn(gen, (VOCAB, RANK_R), 3, 0.3, dev)
    gen.manual_seed(4)
    anchors = torch.randint(0, VOCAB, (4,), generator=gen, device=dev)
    return x, w, w1, w2, anchors.to(torch.int32)


def _tie_tables(rank, rows, gap, dev):
    """x one-hot (column 0), so the base logit of id v is ``W[v, 0]``: 20 at
    the tied ids, 0 elsewhere; the Markov term ``-gap`` at the second (W1's
    column 0 2^-10 at every id, W2's -2^-9 there), 0 elsewhere."""
    x = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
    x[:, 0] = 1.0
    w = torch.zeros(SHARD, HIDDEN, dtype=torch.bfloat16, device=dev)
    for gid in TIE:
        if gid // SHARD == rank:
            w[gid % SHARD, 0] = 20.0
    w1 = torch.zeros(VOCAB, RANK_R, dtype=torch.bfloat16, device=dev)
    w2 = torch.zeros(VOCAB, RANK_R, dtype=torch.bfloat16, device=dev)
    if gap:
        w1[:, 0] = 2.0**-10
        w2[TIE[1], 0] = -(2.0**-9)
    anchors = torch.zeros(4, dtype=torch.int32, device=dev)
    return x, w, w1, w2, anchors


def _host_logits(x, w, w1, w2_own, anchors, ids):
    """(requests, WIDTH, shard) logits of the head's own chain (its ids): the
    base logit rounded to bf16, the Markov bias in fp32; and each entry's
    tolerance, a bf16 ulp of the base (the MFMA's sum may round the other
    way) plus the bias's fp32 order."""
    requests = anchors.numel()
    base = (x.float() @ w.float().T).to(torch.bfloat16).float()
    base = base.view(requests, WIDTH, -1)
    prev = torch.cat([anchors[:, None], ids[:, :-1]], 1).long()
    val = base + w1[prev].float() @ w2_own.float().T
    ulp = torch.exp2(torch.floor(torch.log2(base.abs().clamp(min=1e-30))) - 7)
    return val, ulp + 1e-4


def _run(rank, case):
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
    temps_list, seeds = case["temps"], case["seeds"]
    requests = len(temps_list)
    key = dh.DraftHeadBuild(
        requests=requests,
        positions=WIDTH,
        vocab=SHARD,
        hidden=HIDDEN,
        rank_r=RANK_R,
        tp=TP,
        race=True,
        greedy_eps=SAMPLER_EPS,
    )
    assert key.refusal() is None, key.refusal()
    assert key.tasks == -(-SHARD // dh.VT) and key.blocks == 1
    rows = requests * WIDTH
    if case["gap"] is None:
        x, w, w1, w2, anchors = _random_tables(rank, rows, dev)
    else:
        x, w, w1, w2, anchors = _tie_tables(rank, rows, case["gap"], dev)
    anchors = anchors[:requests].contiguous()

    peers = PeerBuffer(peer_bytes(key.peer), dist.group.WORLD, rank, TP, dev)
    q_row_base = torch.tensor(Q_BASE, dtype=torch.int32, device=dev)
    race_row_base = torch.tensor(RACE_BASE, dtype=torch.int32, device=dev)
    q_rows = len(Q_BASE) * WIDTH
    q_store = SparseQStore.allocate(q_rows, 1, dev)
    work = race_work(WIDTH, 16, RACE_SLOTS * WIDTH, SHARD, race_row_base, dev)
    assert requests <= work.race_rows
    temps = torch.tensor(temps_list, dtype=torch.float32, device=dev)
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
        race_base=p(race_row_base),
        row_stats=p(work.store.row_stats),
        race_logits=p(work.store.logits),
        nstride=stride,
        qstride=q_store[0].stride(0),
        **peers.kernel_args(),
    )
    launch = kernels.launcher(key)
    raced = [b for b in range(requests) if RACE_BASE[b] >= 0]
    race_rows = torch.cat(
        [torch.arange(RACE_BASE[b], RACE_BASE[b] + WIDTH) for b in raced]
    )
    out = []
    for s in seeds:
        # every rank past the last launch's polls before its mailboxes clear
        torch.cuda.synchronize()
        dist.barrier()
        peers.bytes.zero_()
        for t in q_store:
            t.fill_(-1)
        work.store.logits.fill_(float("nan"))
        work.store.row_stats.fill_(float("nan"))
        ids.fill_(-1)
        seed.fill_(s)
        torch.cuda.synchronize()
        dist.barrier()
        _run_compiled(launch, *dh.ABI.pack(args), torch.cuda.current_stream())
        torch.cuda.synchronize()
        head = ids.view(requests, WIDTH)
        check = race_check_buffers(work, q_store, len(Q_BASE), WIDTH)
        race_check_block(
            head,
            anchors,
            w1,
            w2,
            q_store,
            q_row_base[:requests],
            temps,
            seed,
            stride,
            work,
            check,
            rank * SHARD,
            _Group(),
        )
        torch.cuda.synchronize()
        want, tol = _host_logits(
            x, w, w1, w2[rank * SHARD : (rank + 1) * SHARD], anchors, head
        )
        got = work.store.logits[race_rows.to(dev)].view(len(raced), WIDTH, SHARD)
        cpu = torch.Tensor.cpu
        out.append(
            {
                "ids": cpu(head),
                "check ids": cpu(check.out[:requests]),
                "q ids": cpu(q_store[0][:, 0]),
                "q probs": cpu(q_store[1][:, 0]),
                "q meta": cpu(q_store[2]),
                "row stats": cpu(work.store.row_stats),
                "check q probs": cpu(check.q_store[1][:, 0]),
                "check row stats": cpu(check.row_stats),
                "stats": cpu(check.stats),
                # how far past its tolerance the stored logits are (<= 0: within)
                "l excess": float(((got - want[raced]).abs() - tol[raced]).max()),
                "l stored": bool(torch.isfinite(got).all()),
            }
        )
    torch.cuda.synchronize()
    dist.barrier()
    peers.close()
    return out


def _worker(rank, init_method, out_dir, case):
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=TP)
    try:
        torch.save(_run(rank, case), os.path.join(out_dir, f"rank{rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _launch(case):
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=(f"file://{tmp}/init", tmp, case), nprocs=TP, join=True)
        return [torch.load(os.path.join(tmp, f"rank{r}.pt")) for r in range(TP)]


def _rows(bases, requests):
    return torch.cat(
        [torch.arange(b, b + WIDTH) for b in bases[:requests] if b >= 0]
    ).long()


def _check_against_race_sample(got, case):
    """Every seed, every rank: the head's ids and stores are race_sample's
    on the logits the head stored, on the rows the requests own only."""
    temps, seeds = case["temps"], case["seeds"]
    requests = len(temps)
    q_live = _rows(Q_BASE, requests)
    race_live = _rows(RACE_BASE, requests)
    q_dead = torch.ones(len(Q_BASE) * WIDTH, dtype=torch.bool)
    q_dead[q_live] = False
    race_dead = torch.ones(RACE_SLOTS * WIDTH, dtype=torch.bool)
    race_dead[race_live] = False
    # the requests with a race row: race_sample's check compares those
    raced = torch.tensor([RACE_BASE[b] >= 0 for b in range(requests)])
    for k, s in enumerate(seeds):
        for r in range(TP):
            g = got[r][k]
            at = f"seed {s} rank {r}"
            ids = g["ids"]
            assert ((ids >= 0) & (ids < VOCAB)).all(), f"{at}: ids {ids}"
            assert torch.equal(ids[raced], g["check ids"][raced]), (
                f"{at}: head ids {ids.tolist()} != race_check_block's "
                f"{g['check ids'].tolist()}"
            )
            assert g["l stored"], f"{at}: a logits row not stored"
            assert (
                g["l excess"] <= 0
            ), f"{at}: logits past the host's by {g['l excess']}"
            # each position's one-entry q row: the draft, q(x)
            q_ids = torch.cat([ids[b] for b in range(requests) if Q_BASE[b] >= 0])
            assert torch.equal(g["q ids"][q_live], q_ids), f"{at}: q ids"
            assert (g["q meta"][q_live] == torch.tensor([1, 0])).all(), f"{at}"
            assert (g["q meta"][q_dead] == -1).all(), f"{at}: q meta off the q rows"
            assert (g["q ids"][q_dead] == -1).all(), f"{at}: q ids off the q rows"
            # (M, log Z) at the race rows alone; M race_sample's exactly
            stats, want = g["row stats"], g["check row stats"]
            assert stats[race_dead].isnan().all(), f"{at}: stats off the race rows"
            assert torch.equal(stats[race_live, 0], want[race_live, 0]), f"{at}: M"
            dlogz = (stats[race_live, 1] - want[race_live, 1]).abs().max()
            assert dlogz <= LOGZ_TOL, f"{at}: max |log Z diff| {dlogz}"
            # q(x) at the q rows that have race rows, race_sample's
            both = _rows(
                [Q_BASE[b] if RACE_BASE[b] >= 0 else -1 for b in range(requests)],
                requests,
            )
            dq = (g["q probs"][both] - g["check q probs"][both]).abs().max()
            assert dq <= Q_TOL, f"{at}: max |q(x) diff| {dq}"
            # race_check_block's own tally agrees: no id differs
            assert g["stats"][0] == 0, g["stats"]
            assert g["stats"][1] == race_live.numel(), g["stats"]
            # a greedy request's q row: q(x) 1
            for b, t in enumerate(temps):
                if Q_BASE[b] >= 0 and t == 0:
                    q = g["q probs"][Q_BASE[b] : Q_BASE[b] + WIDTH]
                    assert (q == 1).all(), f"{at}: greedy q(x)"
        # every rank picks, and publishes, alike
        for name in ("ids", "q ids", "q probs", "row stats"):
            assert torch.equal(got[0][k][name], got[1][k][name]), f"seed {s}: {name}"


RANDOM = {"temps": (1.0, 0.6, 0.0, 0.8), "seeds": (1234, -77), "gap": None}


def test_race_head_launch_matches_race_check_block():
    got = _launch(RANDOM)
    _check_against_race_sample(got, RANDOM)
    # the request with a q row and no race row: its q(x) from the logit
    # carried with the winner, a probability
    q = got[0][0]["q probs"][Q_BASE[3] : Q_BASE[3] + WIDTH]
    assert ((q > 0) & (q < 1)).all(), q
    # a greedy request draws the same block at any seed; the sampled ones not
    first, second = got[0][0]["ids"], got[0][1]["ids"]
    for b, t in enumerate(RANDOM["temps"]):
        if t == 0:
            assert torch.equal(first[b], second[b])
    assert not torch.equal(first[:2], second[:2]), "two seeds drew the same blocks"


@pytest.mark.parametrize(
    "temperature, gap",
    [(1e-9, 0.0), (1e-5, 0.0), (1e-6, ULP)],
    ids=["tied-1e-9", "tied-1e-5", "ulp-1e-6"],
)
def test_race_head_at_a_low_temperature_draws_and_stores_its_q(temperature, gap):
    """At the lowest sampled temperatures the fused race draws and stores
    what race_sample does: tied ids 1/2 each (both drawn, not the lowest id
    every time; q(x) 1/2, not 1), ids a float32 ulp apart by ``exp(-ulp /
    T)``; the row max 20 and ``log Z`` the two ids'."""
    case = {
        "temps": (temperature,) * 3 + (0.0,),
        "seeds": tuple(range(11, 19)),
        "gap": gap,
    }
    got = _launch(case)
    _check_against_race_sample(got, case)
    p_low = 1.0 / (1.0 + math.exp(gap / temperature))
    want_q = {TIE[0]: 1.0 - p_low, TIE[1]: p_low}
    drawn = {gid: 0 for gid in TIE}
    for g in got[0]:
        ids = g["ids"]
        # a greedy request: the lowest id at the max, every seed
        assert (ids[3] == TIE[0]).all(), ids[3]
        for b in range(3):
            for j in range(WIDTH):
                x = int(ids[b, j])
                assert x in TIE, ids
                drawn[x] += 1
                q = float(g["q probs"][Q_BASE[b] + j])
                assert q == pytest.approx(want_q[x], abs=1e-5), (x, q)
        stats = g["row stats"][_rows(RACE_BASE, 3)]
        assert (stats[:, 0] == 20.0).all(), stats
        want_logz = math.log1p(math.exp(-gap / temperature))
        assert (stats[:, 1].double() - want_logz).abs().max() <= 1e-6, stats
    n = sum(drawn.values())
    if gap == 0.0:
        # 120 fair draws: each id within 4.5 sigma of 1/2
        assert abs(drawn[TIE[0]] - n / 2) < 4.5 * math.sqrt(n / 4), drawn
    else:
        assert abs(drawn[TIE[1]] - n * p_low) < 4.5 * math.sqrt(n * p_low), drawn


def test_a_head_task_is_one_race_tile():
    # the head draws race_sample's ids only where a task (one block) is a tile
    from atom.model_ops.dspark_markov_stage1 import BLOCK_V
    from atom.models.deepseek_v41.mono.kernels import draft_head as dh

    assert dh.VT == BLOCK_V
