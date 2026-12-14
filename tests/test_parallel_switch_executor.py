# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The re-layout executor over a 4-rank gloo group on CPU: PP4 -> TP4 -> PP4
round trip of a toy arena, checked against the planner's simulation."""

import os
import socket

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed
mp = torch.multiprocessing

from atom.parallel_switch.executor import run_plan
from atom.parallel_switch.relayout import Piece, plan_relayout, simulate

RANKS, LAYERS, SHARD = 4, 8, 96


def _pieces():
    # layer l on PP rank l // 2 at slot (l % 2) * 4 + s for its shard s; under
    # TP shard s on rank s, slot k = l; a rank keeps its own shards' bytes
    # where both layouts agree, the rest permuted
    per = LAYERS // RANKS
    out = []
    for l in range(LAYERS):
        pr, li = divmod(l, per)
        for s in range(RANKS):
            src = (pr, (li * RANKS + s) * SHARD)
            dst = (s, l * SHARD)
            out.append(Piece(SHARD, src, (dst,)))
    # a replicated tensor: on rank 0 under PP, on every rank under TP
    tail = LAYERS * SHARD
    out.append(Piece(40, (0, tail), tuple((r, tail) for r in range(RANKS))))
    return out, tail + 40


def _worker(rank, port, out_q, max_ops=256):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=RANKS
    )
    pieces, size = _pieces()
    plan = plan_relayout(pieces, size, chunk_bytes=64, scratch_slots=2)
    back = plan_relayout(
        [Piece(p.nbytes, p.dsts[0], (p.src,)) for p in pieces[:-1]]
        + [Piece(40, (0, size - 40), ((0, size - 40),))],
        size,
        chunk_bytes=64,
        scratch_slots=2,
    )
    g = torch.Generator().manual_seed(11)
    init = {
        r: torch.randint(0, 256, (size,), dtype=torch.uint8, generator=g)
        for r in range(RANKS)
    }
    arena = init[rank].clone()
    run_plan(plan, arena, max_ops=max_ops)
    want = simulate(plan, {r: bytearray(t.tolist()) for r, t in init.items()})
    ok_fwd = bytes(arena.tolist()) == bytes(want[rank])
    run_plan(back, arena, max_ops=max_ops)
    # every piece's PP bytes are back (the TP-only copies of the replicated
    # tensor stay on ranks 1-3, which PP does not read)
    ok_back = all(
        torch.equal(
            arena[p.src[1] : p.src[1] + p.nbytes],
            init[rank][p.src[1] : p.src[1] + p.nbytes],
        )
        for p in pieces
        if p.src[0] == rank
    )
    out_q.put((rank, ok_fwd, ok_back))
    dist.destroy_process_group()


@pytest.mark.parametrize("max_ops", [256, 1])
def test_round_trip_over_gloo(max_ops):
    """``max_ops`` 1: every op its own sub-round, the bytes still land."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, port, q, max_ops)) for r in range(RANKS)
    ]
    for p in procs:
        p.start()
    res = sorted(q.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    assert res == [(r, True, True) for r in range(RANKS)]


def _switch_worker(rank, port, out_q, fast=False):
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_parallel_switch_pairing import FAST, _bytes, build_switch

    from atom.parallel_switch.executor import run_switch

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=RANKS
    )
    tp, pp, t_off, plan, size = build_switch(**(FAST if fast else {}))
    arena = torch.zeros(size, dtype=torch.uint8)
    for name, t in tp[rank].items():
        off, n = t_off[rank][name]
        arena[off : off + n] = _bytes(t)
    run_switch(plan, arena, "p")
    ok_p = all(
        torch.equal(arena[plan.p_offsets[rank][n] :][: t.numel()], _bytes(t))
        for n, t in pp[rank].items()
    )
    run_switch(plan, arena, "t")
    ok_t = all(
        torch.equal(arena[t_off[rank][n][0] :][: t.numel()], _bytes(t))
        for n, t in tp[rank].items()
    )
    out_q.put((rank, ok_p, ok_t))
    dist.destroy_process_group()


@pytest.mark.parametrize("fast", [False, True], ids=["plain", "fast"])
def test_switch_over_gloo(fast):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_switch_worker, args=(r, port, q, fast))
        for r in range(RANKS)
    ]
    for p in procs:
        p.start()
    res = sorted(q.get(timeout=300) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    assert res == [(r, True, True) for r in range(RANKS)]


def test_a_pulled_plan_reads_no_other_ranks_slot():
    from atom.parallel_switch.executor import check_pullable
    from atom.parallel_switch.relayout import Op, Plan

    fine = Plan(rounds=[[Op(0, 0, 1, 0, 8, dst_slot=0), Op(1, 0, 1, 8, 8, src_slot=0)]])
    check_pullable(fine)
    with pytest.raises(ValueError):
        check_pullable(Plan(rounds=[[Op(0, 0, 1, 0, 8, src_slot=0)]]))
