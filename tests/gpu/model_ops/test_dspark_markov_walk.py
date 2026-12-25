# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`dspark_markov_walk._markov_walk_kernel` on one GPU (TP 1, Kimi-K3.1's
vocab shard of 20480 ids, Markov rank 512): the ids of the whole-vocab greedy
chain (`dspark_markov_argmax` per position) for 1 and 4 requests, with random,
tied and NaN logits, both wait arms and both W2 arms, over several launches on
one workspace (the step tags and the slot parity), exact ties across tiles
(the lowest id) and from a CUDA graph; and on 4 GPUs (``multi_gpu``), the
exchange across ranks through peer memory, its ties and NaNs included. The
checks run in child processes, so a walk that hangs ends only itself."""

import os
import subprocess
import sys
import tempfile

import pytest
import torch

V, RANK, T = 20480, 512, 7


def _reference(base, anchors, w1, w2):
    from atom.model_ops.dspark_markov_argmax import dspark_markov_argmax

    out = torch.empty(base.shape[0], T, dtype=torch.int64, device=base.device)
    prev = anchors
    for k in range(T):
        dspark_markov_argmax(base[:, k].contiguous(), prev, w1, w2, out[:, k])
        prev = out[:, k]
    return out


def _walk(
    base,
    anchors,
    w1,
    w2,
    addresses,
    out,
    poll_loads,
    resident,
    tp_rank=0,
    tp_size=1,
    vocab_offset=0,
):
    """One launch of this rank's walk over its vocab shard ``base``;
    ``addresses``: every rank's workspace address (made outside any
    capture)."""
    import triton

    from atom.model_ops import dspark_markov_walk as walk
    from atom.model_ops.dspark_markov_stage1 import (
        BLOCK_K,
        BLOCK_V,
        markov_launch_geometry,
    )

    num_rows, num_draft, vocab_size = base.shape
    num_tiles = triton.cdiv(vocab_size, BLOCK_V)
    geometry = markov_launch_geometry(num_rows, vocab_size)
    walk._markov_walk_kernel[(num_tiles,)](
        base,
        anchors,
        out,
        w1,
        w2,
        addresses,
        addresses,
        tp_rank,
        num_rows,
        num_draft,
        vocab_size,
        RANK,
        num_tiles,
        base.stride(0),
        base.stride(1),
        anchors.stride(0),
        out.stride(0),
        w1.stride(0),
        w2.stride(0),
        vocab_offset,
        MBOX=walk._HEAD_WORDS,
        NR=tp_size,
        NR_P2=triton.next_power_of_2(tp_size),
        MAXR=walk.MAX_ROWS,
        ROWS=triton.next_power_of_2(num_rows),
        BLOCK_ROW=geometry.block_row,
        BLOCK_V=BLOCK_V,
        BLOCK_K=BLOCK_K,
        BLOCK_TILE=triton.next_power_of_2(num_tiles),
        RANK_P2=RANK,
        W2_RESIDENT=resident,
        TRACE=False,
        POLL_LOADS=poll_loads,
        num_warps=geometry.num_warps,
        num_stages=2,
    )


def _logits(mode, num_rows, generator, device):
    if mode == "ties":
        base = torch.randint(
            -8, 9, (num_rows, T, V), generator=generator, device=device
        )
        return base.to(torch.bfloat16)
    base = torch.randn(num_rows, T, V, generator=generator, device=device) * 3
    if mode == "nan":
        base[:, 2, 777] = float("nan")  # a NaN column
        base[0, 4, :] = float("nan")  # a whole NaN row
    return base.to(torch.bfloat16)


def _check(poll_loads, resident):
    import triton

    from atom.model_ops import dspark_markov_walk as walk
    from atom.model_ops.dspark_markov_stage1 import BLOCK_V

    device = torch.device("cuda", 0)
    num_tiles = triton.cdiv(V, BLOCK_V)
    assert num_tiles <= torch.cuda.get_device_properties(0).multi_processor_count
    g = torch.Generator(device=device).manual_seed(5)
    w1 = (torch.randn(V, RANK, generator=g, device=device) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(V, RANK, generator=g, device=device) * 0.05).to(torch.bfloat16)
    words = walk._HEAD_WORDS + 2 * triton.next_power_of_2(num_tiles) * walk.MAX_ROWS
    workspace = torch.zeros(words, dtype=torch.int64, device=device)
    addresses = torch.tensor([workspace.data_ptr()], dtype=torch.int64, device=device)
    bad = []
    for num_rows in (1, walk.MAX_ROWS):
        for mode in ("random", "ties", "nan"):
            for launch in range(3):  # one workspace: the tags move on
                base = _logits(mode, num_rows, g, device)
                anchors = torch.randint(0, V, (num_rows,), generator=g, device=device)
                out = torch.full(
                    (num_rows, T + 1), -1, dtype=torch.int64, device=device
                )
                _walk(base, anchors, w1, w2, addresses, out, poll_loads, resident)
                ref = _reference(base, anchors, w1, w2)
                if not (
                    torch.equal(out[:, 0], anchors) and torch.equal(out[:, 1:], ref)
                ):
                    bad.append(f"B{num_rows} {mode} launch {launch}")
    # exact ties in three tiles (W2 = 0: no bias): the lowest id wins
    rows = walk.MAX_ROWS
    base = torch.zeros(rows, T, V, device=device)
    want = torch.empty(rows, T, dtype=torch.int64, device=device)
    for k in range(T):
        for row in range(rows):
            col = (row + k) % BLOCK_V
            for tied_tile in (1, 2, 5):
                base[row, k, tied_tile * BLOCK_V + col] = 3.0 + k
            want[row, k] = BLOCK_V + col
    anchors = torch.arange(rows, device=device)
    out = torch.full((rows, T + 1), -1, dtype=torch.int64, device=device)
    zero_bias = torch.zeros_like(w2)
    _walk(
        base.to(torch.bfloat16),
        anchors,
        w1,
        zero_bias,
        addresses,
        out,
        poll_loads,
        resident,
    )
    if not torch.equal(out[:, 1:], want):
        bad.append("exact ties: not the lowest id")
    # replayed from a graph, fresh inputs each replay
    base = _logits("random", walk.MAX_ROWS, g, device)
    anchors = torch.randint(0, V, (walk.MAX_ROWS,), generator=g, device=device)
    out = torch.full((walk.MAX_ROWS, T + 1), -1, dtype=torch.int64, device=device)
    _walk(base, anchors, w1, w2, addresses, out, poll_loads, resident)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _walk(base, anchors, w1, w2, addresses, out, poll_loads, resident)
    for replay in range(4):  # both slot parities, twice
        base.copy_(_logits("random", walk.MAX_ROWS, g, device))
        anchors.copy_(torch.randint(0, V, (walk.MAX_ROWS,), generator=g, device=device))
        graph.replay()
        if not torch.equal(out[:, 1:], _reference(base, anchors, w1, w2)):
            bad.append(f"graph replay {replay}")
    assert not bad, bad


def _check_ranks(rank, world, store, result, poll_loads):
    """TP ``world``: each rank walks its 20480-id shard of a ``world`` x 20480
    vocab, exchanging words with every other rank through peer memory, and
    every rank must give the whole-vocab chain's ids. Ties across ranks' shards
    (W2 = 0) and a NaN column on one rank decide by the cross-rank pick."""
    import torch.distributed as dist
    import triton

    from atom.model_ops import dspark_markov_walk as walk
    from atom.model_ops.dspark_markov_stage1 import BLOCK_V
    from atom.mono.runtime.peer_memory import SymmetricPeerBuffer

    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world
    )
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    vocab = V * world
    lo = rank * V
    num_tiles = triton.cdiv(V, BLOCK_V)
    words = (
        walk._HEAD_WORDS + 2 * world * triton.next_power_of_2(num_tiles) * walk.MAX_ROWS
    )
    peer = SymmetricPeerBuffer(8 * words, rank, world, dist.group.WORLD)
    peer.storage[: 8 * words].zero_()
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.Generator(device=device).manual_seed(11)  # the same tables on every rank
    w1 = (torch.randn(vocab, RANK, generator=g, device=device) * 0.05).to(
        torch.bfloat16
    )
    w2 = (torch.randn(vocab, RANK, generator=g, device=device) * 0.05).to(
        torch.bfloat16
    )
    bad = []
    for case in range(6):
        num_rows = 1 if case % 2 == 0 else walk.MAX_ROWS
        base = (torch.randn(num_rows, T, vocab, generator=g, device=device) * 3).to(
            torch.bfloat16
        )
        table = w2
        if case == 2:  # a NaN column in rank 1's shard
            base[:, 2, V + 777] = float("nan")
        if case == 3:  # exact ties in every rank's shard: the lowest id, rank 0's
            base = torch.zeros(num_rows, T, vocab, device=device)
            for r in range(world):
                base[:, :, r * V + 5 * BLOCK_V + 7] = 4.0
            base, table = base.to(torch.bfloat16), torch.zeros_like(w2)
        anchors = torch.randint(0, vocab, (num_rows,), generator=g, device=device)
        out = torch.full((num_rows, T + 1), -1, dtype=torch.int64, device=device)
        dist.barrier()
        _walk(
            base[..., lo : lo + V],
            anchors,
            w1,
            table,
            peer.addresses,
            out,
            poll_loads,
            True,
            rank,
            world,
            lo,
        )
        torch.cuda.synchronize()
        if not torch.equal(out[:, 1:], _reference(base, anchors, w1, table)):
            bad.append(f"case {case}: ids differ from the whole-vocab chain")
    with open(f"{result}.{rank}", "w") as f:
        f.write("\n".join(bad))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.multi_gpu(4)
@pytest.mark.parametrize("poll_loads", [False, True])
def test_walk_across_ranks_matches_the_whole_vocab_chain(poll_loads):
    world = 4
    with tempfile.TemporaryDirectory() as tmp:
        store, result = os.path.join(tmp, "store"), os.path.join(tmp, "result")
        procs = [
            subprocess.Popen(
                [sys.executable, __file__, "ranks", str(r), str(world), store, result]
                + [str(int(poll_loads))],
                env=os.environ.copy(),
            )
            for r in range(world)
        ]
        try:
            codes = [p.wait(timeout=600) for p in procs]
        finally:
            # a hang (or one rank's failure) must not leave the others spinning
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


def test_walk_ids_match_the_per_position_chain():
    for poll_loads in (False, True):
        for resident in (True, False):
            child = subprocess.run(
                [sys.executable, __file__, str(int(poll_loads)), str(int(resident))],
                check=False,
                capture_output=True,
                text=True,
                timeout=600,
            )
            assert child.returncode == 0, (poll_loads, resident, child.stderr[-3000:])


if __name__ == "__main__":
    if sys.argv[1] == "ranks":
        rank, world, store, result, poll_loads = sys.argv[2:7]
        _check_ranks(int(rank), int(world), store, result, bool(int(poll_loads)))
    else:
        _check(bool(int(sys.argv[1])), bool(int(sys.argv[2])))
