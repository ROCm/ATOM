# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Run a re-layout plan (``relayout.Plan``) on this rank's arena over a
process group: each round's sends and receives as one batch of P2P ops, its
local copies on the device, then a wait before the next round reads."""

from __future__ import annotations

import ctypes
import time

import torch
import torch.distributed as dist

from atom.parallel_switch.relayout import Op, Plan

MAX_GROUP_OPS = 256


def _view(arena, scratch, slot, off, n):
    if slot is not None:
        return scratch[slot][:n]
    return arena[off : off + n]


def _overlap(a: Op, b: Op) -> bool:
    return (
        a.src_slot is None
        and a.dst_slot is None
        and (a.src_off < b.dst_off + b.nbytes and b.dst_off < a.src_off + a.nbytes)
    )


def run_plan(
    plan: Plan,
    arena: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    scratch: list[torch.Tensor] | None = None,
    sync_every: int = 1,
    max_ops: int | None = None,
) -> None:
    """Move this rank's part of ``plan`` (ranks are ``group`` ranks).

    ``scratch``: ``plan.scratch_slots + plan.prefetch_slots`` uint8 buffers of
    ``plan.chunk_bytes`` each (borrow an idle workspace); allocated here when
    not given.

    Rounds are ordered by the device stream alone (a round's copies and
    transfers run after the previous round's, on every rank alike); the host
    synchronizes every ``sync_every`` rounds only to bound how far it queues
    ahead.

    ``max_ops``: a round runs as sub-rounds of at most this many of its ops
    (cut at the same places on every rank, so ranks still match): one NCCL
    group of ~1900 small transfers never completed on ROCm. A sub-round sees
    what an earlier one of its round wrote, which the plan allows (no op of a
    round writes what another reads).
    """
    me = dist.get_rank(group)
    if scratch is None:
        scratch = [
            torch.empty(plan.chunk_bytes, dtype=torch.uint8, device=arena.device)
            for _ in range(plan.scratch_slots + plan.prefetch_slots)
        ]
    need = plan.scratch_slots + plan.prefetch_slots
    if len(scratch) < need:
        raise ValueError(f"plan needs {need} scratch buffers")
    batched = dist.get_backend(group) == "nccl"

    def peer(r: int) -> int:
        return r if group is None else dist.get_global_rank(group, r)

    step = max(1, MAX_GROUP_OPS if max_ops is None else max_ops)
    rounds = [
        ops[i : i + step] for ops in plan.rounds for i in range(0, len(ops), step)
    ]
    for n, ops in enumerate(rounds, 1):
        p2p = []
        local = []
        for op in ops:
            if op.src_rank == me and op.dst_rank == me:
                local.append(op)
            elif op.src_rank == me:
                src = _view(arena, scratch, op.src_slot, op.src_off, op.nbytes)
                p2p.append(dist.P2POp(dist.isend, src, peer(op.dst_rank), group))
            elif op.dst_rank == me:
                dst = _view(arena, scratch, op.dst_slot, op.dst_off, op.nbytes)
                p2p.append(dist.P2POp(dist.irecv, dst, peer(op.src_rank), group))
        # a round's reads see the arena as it was at the start of the round:
        # the plan never writes a byte another op of the round reads, except a
        # local move onto its own source range, which goes through a copy
        for op in local:
            src = _view(arena, scratch, op.src_slot, op.src_off, op.nbytes)
            dst = _view(arena, scratch, op.dst_slot, op.dst_off, op.nbytes)
            dst.copy_(src.clone() if _overlap(op, op) else src)
        if p2p:
            if batched:
                works = dist.batch_isend_irecv(p2p)
            else:
                works = [o.op(o.tensor, o.peer, o.group) for o in p2p]
            for w in works:
                w.wait()
        if arena.is_cuda and (n % max(1, sync_every) == 0 or n == len(rounds)):
            # a bounded number of rounds in flight: a rank that queued rounds
            # far ahead (thousands of small copies) blocked enqueueing behind
            # its own NCCL kernel, which waited for a peer blocked the same way
            torch.cuda.synchronize(arena.device)


_streams: dict = {}


def _peer_stream(device, rank: int) -> torch.cuda.Stream:
    key = (device, rank)
    if key not in _streams:
        _streams[key] = torch.cuda.Stream(device)
    return _streams[key]


def check_pullable(plan: Plan) -> None:
    """A rank pulls each op it receives straight from the source rank's
    arena: no op may read another rank's scratch slot."""
    for ops in plan.rounds:
        for op in ops:
            if op.src_rank != op.dst_rank and op.src_slot is not None:
                raise ValueError("a plan op reads another rank's scratch slot")


def run_plan_peer(
    plan: Plan,
    arena: torch.Tensor,
    peers: dict[int, int],
    group: dist.ProcessGroup | None = None,
    scratch: list[torch.Tensor] | None = None,
) -> None:
    """``run_plan`` over the GPUs' own links, without NCCL: this rank copies
    each op it receives from the source rank's arena, mapped in this process
    at ``peers[rank]`` (CUDA IPC), one stream per source rank. A round's
    copies end, on every rank, before any copy of the next round starts: a
    one-element all-reduce over ``group`` on the device stream (no host wait).
    The plan must pass ``check_pullable``."""
    from atom.mono.runtime.hip_ipc import load_runtime

    hip = load_runtime()
    hip.hipMemcpyAsync.restype = ctypes.c_int
    hip.hipMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    me = dist.get_rank(group)
    dev = arena.device
    main = torch.cuda.current_stream(dev)
    flag = torch.zeros(1, dtype=torch.int32, device=dev)
    for ops in plan.rounds:
        start = torch.cuda.Event()
        start.record(main)
        used = []
        for op in ops:
            if op.dst_rank != me:
                continue
            dst = _view(arena, scratch, op.dst_slot, op.dst_off, op.nbytes)
            if op.src_rank == me:
                src = _view(arena, scratch, op.src_slot, op.src_off, op.nbytes)
                dst.copy_(src.clone() if _overlap(op, op) else src)
                continue
            stream = _peer_stream(dev, op.src_rank)
            if stream not in used:
                stream.wait_event(start)
                used.append(stream)
            rc = hip.hipMemcpyAsync(
                dst.data_ptr(),
                peers[op.src_rank] + op.src_off,
                op.nbytes,
                3,  # hipMemcpyDeviceToDevice
                stream.cuda_stream,
            )
            if rc:
                raise RuntimeError(f"parallel switch: hipMemcpyAsync failed ({rc})")
        for stream in used:
            main.wait_stream(stream)
        dist.all_reduce(flag, group=group)


def connect_peers(group: dist.ProcessGroup, device) -> None:
    """One exchange between every pair of the group's ranks, so the
    communicator sets up its point-to-point links (and their device buffers)
    now, before the KV cache takes the free memory, not at the first switch."""
    me, n = dist.get_rank(group), dist.get_world_size(group)
    if n < 2 or dist.get_backend(group) != "nccl":
        return
    send = torch.zeros(n, dtype=torch.uint8, device=device)
    recv = torch.empty(n, dtype=torch.uint8, device=device)
    ops = []
    for r in range(n):
        if r != me:
            g = dist.get_global_rank(group, r)
            ops.append(dist.P2POp(dist.isend, send[r : r + 1], g, group))
            ops.append(dist.P2POp(dist.irecv, recv[r : r + 1], g, group))
    for w in dist.batch_isend_irecv(ops):
        w.wait()
    torch.cuda.synchronize(device)


def run_switch(
    plan,
    arena: torch.Tensor,
    to: str,
    group: dist.ProcessGroup | None = None,
    tmp: torch.Tensor | None = None,
    scratch: list[torch.Tensor] | None = None,
    sync_every: int = 1,
    peers: dict[int, int] | None = None,
) -> dict[str, float]:
    """Switch this rank's arena to layout ``to`` ("p" or "t") of a
    ``pairing.SwitchPlan``. ``tmp``: a uint8 buffer of at least
    ``plan.tmp_bytes(rank)`` for the re-shard permutations (an idle workspace);
    allocated here when not given. ``peers``: every rank's arena address in
    this process; the moves then run over direct copies (``run_plan_peer``).
    Returns the seconds of its two phases,
    ``moves`` and ``permutes`` (each ends in a device synchronize)."""
    from atom.parallel_switch.reshard import to_concat, to_full

    me = dist.get_rank(group)
    mine = [p for p in plan.permutes if p.rank == me]
    need = max(
        [plan.tmp_bytes(me)]
        + [p.prefetch_slots * p.chunk_bytes for p in (plan.to_p, plan.to_t)]
    )
    if need and (tmp is None or tmp.numel() < need):
        tmp = torch.empty(need, dtype=torch.uint8, device=arena.device)

    took: dict[str, float] = {}

    def timed(name, fn, *args) -> None:
        t0 = time.perf_counter()
        fn(*args)
        if arena.is_cuda:
            torch.cuda.synchronize(arena.device)
        took[name] = time.perf_counter() - t0

    def permute(fn, t_side=False) -> None:
        for p in mine:
            if p.t_side == t_side:
                fn(arena[p.offset : p.offset + p.bmap.nbytes], p.bmap, tmp)

    def slots(moves) -> list[torch.Tensor] | None:
        """The scratch buffers, then the prefetch slots: chunks of ``tmp``,
        idle while the moves run (the permutations run before or after)."""
        if not moves.prefetch_slots:
            return scratch
        regular = list(scratch or [])[: moves.scratch_slots]
        while len(regular) < moves.scratch_slots:
            regular.append(
                torch.empty(moves.chunk_bytes, dtype=torch.uint8, device=arena.device)
            )
        cb = moves.chunk_bytes
        if tmp is None or tmp.numel() < moves.prefetch_slots * cb:
            raise ValueError(
                f"{moves.prefetch_slots} prefetch slots need {moves.prefetch_slots * cb}"
                " B of the re-shard buffer"
            )
        return regular + [
            tmp[i * cb : (i + 1) * cb] for i in range(moves.prefetch_slots)
        ]

    def moves(p) -> None:
        if peers is not None:
            run_plan_peer(p, arena, peers, group, slots(p))
        else:
            run_plan(p, arena, group, slots(p), sync_every)

    # a T tensor's permutes (`pairing` ``slice``) before T -> P, after P -> T
    if to == "p":
        if any(p.t_side for p in mine):
            timed("t_permutes", permute, to_concat, True)
        timed("moves", moves, plan.to_p)
        timed("permutes", permute, to_full)
    elif to == "t":
        timed("permutes", permute, to_concat)
        timed("moves", moves, plan.to_t)
        if any(p.t_side for p in mine):
            timed("t_permutes", permute, to_full, True)
    else:
        raise ValueError(to)
    return took
