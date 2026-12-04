# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The persistent sharded DSpark Markov block (`dspark_markov_persistent`) on
4 GPUs (TP4, MiniMax-M3.1's vocab shard): the ids of the whole-vocab greedy chain (`dspark_markov_argmax`
per position), eagerly and replayed from a CUDA graph, over many launches (the
epoch parity), with random and tie-heavy logits.

``DSPARK_MARKOV_PERSISTENT_BENCH=1`` also prints the graph-replayed block time.
"""

import os
import subprocess
import sys
import tempfile

import pytest
import torch

V = 200064  # MiniMax-M3.1's vocab
RANK = 256
CASES = [(1, 7), (8, 7), (37, 8), (64, 7)]  # (requests, positions)


def _reference(base, anchors, w1, w2):
    from atom.model_ops.dspark_markov_argmax import dspark_markov_argmax

    bs, T, _ = base.shape
    out = torch.empty(bs, T, dtype=torch.int64, device=base.device)
    prev = anchors
    for k in range(T):
        dspark_markov_argmax(base[:, k].contiguous(), prev, w1, w2, out[:, k])
        prev = out[:, k]
    return out


def _inputs(seed, bs, T, ties, device):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    base = torch.randn(bs, T, V, generator=g, device=device)
    if ties:
        base = (base * 2).round()  # few distinct logit values
    anchors = torch.randint(0, V, (bs,), generator=g, device=device)
    return base.to(torch.bfloat16), anchors


def _worker(rank, world, store, result):
    from types import SimpleNamespace

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world
    )
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    from atom.model_ops.dspark_markov_persistent import MarkovPersistent

    group = SimpleNamespace(
        rank_in_group=rank, world_size=world, cpu_group=dist.group.WORLD
    )
    g = torch.Generator(device=dev)
    g.manual_seed(7)
    w1 = (torch.randn(V, RANK, generator=g, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(V, RANK, generator=g, device=dev) * 0.05).to(torch.bfloat16)
    v_local = V // world
    lo = rank * v_local
    bad = []
    bench = os.environ.get("DSPARK_MARKOV_PERSISTENT_BENCH") == "1"
    states = {}
    for case, (bs, T) in enumerate(CASES):
        state = states.get(T)
        if state is None:
            state = states[T] = MarkovPersistent.build(T, group, dev)
            assert state is not None
        for it, ties in enumerate((False, True, False)):
            base, anchors = _inputs(100 * case + it, bs, T, ties, dev)
            ref = _reference(base, anchors, w1, w2)
            shard = base[:, :, lo : lo + v_local]  # strided rows, contiguous vocab
            assert state.fits(shard, w2)
            out = torch.full((bs, T), -1, dtype=torch.int64, device=dev)
            state.run(shard, anchors, w1, w2, out, lo)
            torch.cuda.synchronize()
            if not torch.equal(out, ref):
                bad.append(
                    f"eager bs={bs} T={T} ties={ties}: {(out != ref).sum().item()} ids differ"
                )
        # graph replay, several launches (epoch parity), new inputs each time
        base, anchors = _inputs(999 + case, bs, T, False, dev)
        shard_buf = base[:, :, lo : lo + v_local].clone()
        anchor_buf = anchors.clone()
        out = torch.full((bs, T), -1, dtype=torch.int64, device=dev)
        state.run(shard_buf, anchor_buf, w1, w2, out, lo)  # warm-up, eager
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            state.run(shard_buf, anchor_buf, w1, w2, out, lo)
        for rep in range(5):
            base, anchors = _inputs(5000 + 10 * case + rep, bs, T, rep % 2 == 1, dev)
            shard_buf.copy_(base[:, :, lo : lo + v_local])
            anchor_buf.copy_(anchors)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            ref = _reference(base, anchors, w1, w2)
            if not torch.equal(out, ref):
                bad.append(
                    f"graph bs={bs} T={T} rep={rep}: {(out != ref).sum().item()} ids differ"
                )
        if bench:
            n = 200
            bench_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bench_graph):
                for _ in range(n):
                    state.run(shard_buf, anchor_buf, w1, w2, out, lo)
            torch.cuda.synchronize()
            dist.barrier()
            bench_graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            t0.record()
            bench_graph.replay()
            t1.record()
            torch.cuda.synchronize()
            if rank == 0:
                print(
                    f"BENCH world={world} bs={bs} T={T}: {t0.elapsed_time(t1) * 1000 / n:.1f} us/block",
                    flush=True,
                )
        dist.barrier()
    # Exact ties across ranks and counter groups: W2 = 0 (no bias), every
    # position's maximum at several ids on different ranks' shards and in
    # different 256-wide tiles (so different counter groups): the lowest id wins.
    w2z = torch.zeros_like(w2)
    state = states[7]
    for bs in (1, 8, 64):
        base = torch.zeros(bs, 7, V, device=dev)
        for k in range(7):
            for i in range(bs):
                hi = 3.0 + k
                for r in range(world):
                    for t in (1, 2, 5):  # tiles 1, 2, 5 of each shard
                        base[i, k, r * v_local + t * 256 + (i + k) % 256] = hi
        base = base.to(torch.bfloat16)
        anchors = torch.arange(bs, device=dev)
        want = torch.empty(bs, 7, dtype=torch.int64, device=dev)
        for k in range(7):
            want[:, k] = 1 * 256 + (torch.arange(bs, device=dev) + k) % 256
        out = torch.full((bs, 7), -1, dtype=torch.int64, device=dev)
        state.run(base[:, :, lo : lo + v_local], anchors, w1, w2z, out, lo)
        torch.cuda.synchronize()
        if not torch.equal(out, want):
            bad.append(f"ties bs={bs}: {(out != want).sum().item()} ids not the lowest")
    # All-NaN rows (the warm-up's, over an unwritten fp8 KV pool) beside normal
    # rows: no tile hits them, they are pushed as NOHIT and answer id 0, as the
    # whole-vocab op does; eagerly and replayed over both epoch parities.
    bs = 8
    base, anchors = _inputs(4242, bs, 7, False, dev)
    base[2] = float("nan")
    base[5] = float("nan")
    ref = _reference(base, anchors, w1, w2)
    shard_buf = base[:, :, lo : lo + v_local].clone()
    out = torch.full((bs, 7), -1, dtype=torch.int64, device=dev)
    state.run(shard_buf, anchors, w1, w2, out, lo)
    torch.cuda.synchronize()
    if not torch.equal(out, ref) or bool(out[[2, 5]].any()):
        bad.append(
            f"nan rows eager: {out[[2, 5]].tolist()} vs ref {ref[[2, 5]].tolist()}"
        )
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.run(shard_buf, anchors, w1, w2, out, lo)
    for rep in range(4):  # both parities, twice
        out.fill_(-1)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        if not torch.equal(out, ref):
            bad.append(
                f"nan rows graph rep={rep}: {(out != ref).sum().item()} ids differ"
            )
    with open(f"{result}.{rank}", "w") as f:
        f.write("\n".join(bad))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 4,
    reason="needs 4 GPUs",
)
def test_persistent_block_matches_whole_vocab_chain():
    world = 4
    with tempfile.TemporaryDirectory() as tmp:
        store, result = os.path.join(tmp, "store"), os.path.join(tmp, "result")
        procs = [
            subprocess.Popen(
                [sys.executable, __file__, str(r), str(world), store, result],
                env=os.environ.copy(),
            )
            for r in range(world)
        ]
        try:
            codes = [p.wait(timeout=1200) for p in procs]
        finally:
            # a hang (or one worker's failure) must not leave the others spinning
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
        assert codes == [0] * world, codes
        bad = []
        for r in range(world):
            with open(f"{result}.{r}") as f:
                bad += [line for line in f.read().splitlines() if line]
        assert not bad, bad


if __name__ == "__main__":
    _worker(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4])
