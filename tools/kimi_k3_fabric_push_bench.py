# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How fast a rank pushes a block to every peer over torch.symm_mem (MORI) on
gfx1250, by store kind: the bulk transfer the DP TP-sliced MoE's
scatter-reduce makes (c64 at 16 ranks: 28 rows of 3584 bf16, 200 KB, to each
of 16 ranks).

Each rank pushes ``--bytes`` to every rank's receive region (its own slot),
``ctas / ranks`` CTAs a destination, each a contiguous chunk; a CTA waits its
stores out (``s_wait_storecnt``), counts itself in on an agent-scope counter
of its destination, and the last of them stores the launch's epoch into the
destination's flag for this rank (b32, system scope). CTA 0 then polls the 16
flags it receives. One launch is the whole exchange, so a call's time is the
push and its hand-off.

Store kinds (``--modes``):
  sys    16 B ``global_store_b128 scope:SCOPE_SYS`` a thread a word (the LL
         lines' store)
  dev    the same at ``scope:SCOPE_DEV``
  plain  the same with no scope
The data are checked word for word on every rank after the eager calls.

    torchrun --nnodes 4 --nproc_per_node 4 ... tools/kimi_k3_fabric_push_bench.py
"""

import argparse
import os

import torch
import torch.distributed as dist

THREADS = 256
CTAS = 256


def _symm_buffer(nbytes, group, device):
    import mori.allocator  # noqa: F401
    import torch.distributed._symmetric_memory as symm_mem

    symm_mem.set_backend("MORI")
    buffer = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
    buffer.zero_()
    torch.cuda.synchronize(device)
    ptrs = list(symm_mem.rendezvous(buffer, group).buffer_ptrs)
    assert len(ptrs) == dist.get_world_size(group) and all(ptrs), ptrs
    return buffer, ptrs


def build(ranks: int, nbytes: int, mode: str):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl._mlir.dialects import llvm
    from flydsl.expr import gpu, range_constexpr, rocdl
    from flydsl.expr.typing import Int32, Int64, T, as_ir_value

    from atom.mono.device.ops import load_ptr64, rsrc

    chunks = CTAS // ranks
    if CTAS % ranks or nbytes % (chunks * THREADS * 16):
        raise ValueError(
            f"{nbytes} B does not split into {chunks} chunks of 16 B words a thread"
        )
    words = nbytes // (chunks * 16)  # 16 B words a CTA
    per = words // THREADS
    scope = {"sys": " scope:SCOPE_SYS", "dev": " scope:SCOPE_DEV", "plain": ""}[mode]
    flags_at = ranks * nbytes  # the flags follow the receive slots

    def store16(address, value):
        llvm.InlineAsmOp(
            None,
            [as_ir_value(fx.Int64(address)), as_ir_value(value)],
            f"global_store_b128 $0, $1, off{scope}",
            "v,v",
            has_side_effects=True,
        )

    def store32_sys(address, value):
        llvm.InlineAsmOp(
            None,
            [as_ir_value(fx.Int64(address)), as_ir_value(fx.Int32(value))],
            "global_store_b32 $0, $1, off scope:SCOPE_SYS",
            "v,v",
            has_side_effects=True,
        )

    def load32_sys(address):
        return fx.Int32(
            llvm.InlineAsmOp(
                T.i32,
                [as_ir_value(fx.Int64(address))],
                "global_load_b32 $0, $1, off scope:SCOPE_SYS\ns_wait_loadcnt 0x0",
                "=v,v",
                has_side_effects=True,
            ).result
        )

    @flyc.kernel(
        name=f"k3_fabric_push_{mode}_r{ranks}_b{nbytes}",
        known_block_size=[THREADS, 1, 1],
    )
    def kernel(src: Int64, peers: Int64, counters: Int64, epochs: Int64, rank: Int32):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        epoch = (
            fx.Int32(bo.buffer_load(rsrc(epochs), bid, vec_width=1, dtype=T.i32)) + 1
        )
        dest = bid % ranks
        chunk = bid // ranks
        base = load_ptr64(peers, dest)
        to = base + fx.Int64(rank * nbytes + chunk * words * 16)
        local = rsrc(src)
        values = [
            fx.Vector(
                bo.buffer_load(
                    local,
                    (chunk * words + tid + i * THREADS) * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for i in range_constexpr(per)
        ]
        for i in range_constexpr(per):
            store16(to + fx.Int64((tid + i * THREADS) * 16), values[i])
        rocdl.s_wait_storecnt(0)
        gpu.barrier()
        if tid == 0:
            counter = fx.inttoptr(
                fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                counters + fx.Int64(dest * 4),
            )
            old = fx.llvm.atomic_add(counter, fx.Int32(1), syncscope="agent")
            if old == epoch * chunks - 1:
                store32_sys(base + fx.Int64(flags_at + rank * 4), epoch)
        if bid == 0 and tid < ranks:
            mine = load_ptr64(peers, rank) + fx.Int64(flags_at + tid * 4)
            flag = load32_sys(mine)
            while flag != epoch:
                rocdl.s_sleep(1)
                flag = load32_sys(mine)
        gpu.barrier()
        if tid == 0:
            bo.buffer_store(epoch, rsrc(epochs), bid)

    @flyc.jit
    def launch(
        src: Int64,
        peers: Int64,
        counters: Int64,
        epochs: Int64,
        rank: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(src, peers, counters, epochs, rank).launch(
            grid=(CTAS,), block=(THREADS,), stream=stream
        )

    return launch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bytes", type=int, default=28 * 3584 * 2, help="bytes to each rank"
    )
    parser.add_argument("--modes", default="sys,dev,plain")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--calls", type=int, default=16, help="launches a graph")
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    nbytes = args.bytes
    chunks = CTAS // ranks
    unit = chunks * THREADS * 16
    nbytes = (nbytes + unit - 1) // unit * unit
    _buffer, ptrs = _symm_buffer(ranks * nbytes + 4 * ranks, dist.group.WORLD, device)
    peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
    # the block this rank pushes: its rank and the word index in every word
    src = (
        torch.arange(nbytes // 4, dtype=torch.int32, device=device) * 16 + rank
    ).contiguous()
    for mode in args.modes.split(","):
        launch = build(ranks, nbytes, mode)
        counters = torch.zeros(ranks, dtype=torch.int32, device=device)
        epochs = torch.zeros(CTAS, dtype=torch.int32, device=device)

        def call(launch=launch, counters=counters, epochs=epochs):
            launch(
                src.data_ptr(),
                peers.data_ptr(),
                counters.data_ptr(),
                epochs.data_ptr(),
                rank,
                stream=torch.cuda.current_stream(),
            )

        dist.barrier()
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        dist.barrier()
        recv = _buffer[: ranks * nbytes].view(torch.int32).view(ranks, nbytes // 4)
        want = torch.arange(nbytes // 4, dtype=torch.int32, device=device) * 16
        ok = all(bool((recv[p] == want + p).all()) for p in range(ranks))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.calls):
                call()
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(args.iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        us = torch.tensor(
            start.elapsed_time(end) * 1e3 / (args.iters * args.calls), device=device
        )
        dist.all_reduce(us, op=dist.ReduceOp.MAX)
        if rank == 0:
            total = ranks * nbytes
            print(
                f"{mode:5s}: {'EXACT' if ok else 'MISMATCH'}; {ranks} ranks x {nbytes} B to each"
                f" ({total / 1e6:.2f} MB out a rank): {us.item():.2f} us a call (slowest rank),"
                f" {total / us.item() / 1e6:.2f} TB/s out a rank",
                flush=True,
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
