# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Exactness and timing of the DP + TP-sliced MoE exchanges
(``dp_moe_exchange_gfx1250``) on real ranks, one process a GPU (torchrun),
over torch.symm_mem's MORI transport: within a tray or across trays.

* row gather: every rank's packed rows (random words) must arrive unpacked,
  word for word, on every rank;
* scatter-reduce: each rank's ``grouped`` rows (small integers in bf16) and the
  step's route weights (0.25 / 0.5) keep every product and route sum exact, so
  each rank's routed rows must equal, bit for bit, the rank-order fp32 sum of
  every rank's bf16 partial rounded to bf16.

``--valid N`` makes rows N.. of every rank pad rows (routes -1): they must
come back zero and are never pushed or polled. ``--bank-rows B`` lays the banks
out for a wider step, as builds of several widths sharing one set of banks do.

Each check runs ``--steps`` launches (epochs and both banks), eagerly and as a
CUDA graph's replays. Then each kernel, and the pair, is timed in a graph.

    torchrun --nnodes 2 --nproc_per_node 4 ... tools/kimi_k3_dp_moe_exchange_check.py --rows 5
"""

import argparse
import os

import torch
import torch.distributed as dist

LATENT, TOPK = 3584, 16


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


def _timed(fn, iters):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=5, help="tokens a rank")
    parser.add_argument(
        "--valid",
        type=int,
        default=None,
        help="scheduled rows a rank (the rest are pad rows, routes -1); --rows",
    )
    parser.add_argument(
        "--bank-rows",
        type=int,
        default=None,
        help="the banks' widest step (shared by narrower builds); --rows",
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--calls", type=int, default=16, help="launches a graph")
    parser.add_argument(
        "--bulk",
        action="store_true",
        help="the scatter-reduce over dense banks and a flag a source (build_scatter_bulk)",
    )
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD

    from atom.models.kimi_k3.mono.kernels.stages import dp_moe_exchange_gfx1250 as ex
    from atom.mono.runtime.compile import compile_kernels, launcher_resources

    rows = args.rows
    valid = rows if args.valid is None else args.valid
    bank_rows = rows if args.bank_rows is None else args.bank_rows
    tokens = ranks * rows
    gather = ex.build_row_gather(ranks, rows, bank_rows=bank_rows)
    if args.bulk:
        scatter = ex.build_scatter_bulk(ranks, rows, bank_rows=bank_rows)
        scatter_bytes = ex.scatter_bulk_bank_bytes(ranks, bank_rows)
    else:
        scatter = ex.build_scatter_reduce(ranks, rows, bank_rows=bank_rows)
        scatter_bytes = ex.scatter_bank_bytes(ranks, bank_rows)
    compile_kernels([(k.launcher, k.abi) for k in (gather, scatter)])
    if rank == 0:
        for k in (gather, scatter):
            for resource in launcher_resources(k.launcher):
                print(f"{k.name} grid {k.grid}: {resource}", flush=True)

    gather_bytes = ex.gather_bank_bytes(ranks, bank_rows)
    _buffer, ptrs = _symm_buffer(gather_bytes + scatter_bytes, group, device)
    gather_peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
    scatter_peers = gather_peers + gather_bytes
    gather_epochs = torch.zeros(ex.MAX_CTAS, dtype=torch.int32, device=device)
    scatter_epochs = torch.zeros(ex.MAX_CTAS, dtype=torch.int32, device=device)
    scatter_counters = torch.zeros(ranks, dtype=torch.int32, device=device)

    i32 = {"dtype": torch.int32, "device": device}
    packed = torch.zeros(rows, ex.ROW_WORDS, **i32)
    latent = torch.empty(tokens, ex.LATENT_WORDS, **i32)
    scales = torch.empty(tokens, ex.SCALE_WORDS, **i32)
    ids = torch.empty(tokens, TOPK, **i32)
    weights_i = torch.empty(tokens, TOPK, **i32)
    grouped = torch.empty(tokens * TOPK, LATENT, dtype=torch.bfloat16, device=device)
    route_weights = torch.empty(tokens, TOPK, dtype=torch.float32, device=device)
    routed = torch.empty(rows, LATENT, dtype=torch.bfloat16, device=device)

    def launch_gather():
        gather.launcher(
            packed.data_ptr(), latent.data_ptr(), scales.data_ptr(), ids.data_ptr(),
            weights_i.data_ptr(), gather_peers.data_ptr(), gather_epochs.data_ptr(),
            rank, stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def launch_scatter():
        if args.bulk:
            scatter.launcher(
                grouped.data_ptr(), ids.data_ptr(), route_weights.data_ptr(),
                routed.data_ptr(), scatter_peers.data_ptr(), scatter_counters.data_ptr(),
                scatter_epochs.data_ptr(), rank, stream=torch.cuda.current_stream(),
            )  # fmt: skip
            return
        scatter.launcher(
            grouped.data_ptr(), ids.data_ptr(), route_weights.data_ptr(), routed.data_ptr(),
            scatter_peers.data_ptr(), scatter_epochs.data_ptr(), rank,
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def packed_of(source, step):
        g = torch.Generator().manual_seed(1000 * step + source)
        packed_rows = torch.randint(
            -(2**31), 2**31 - 1, (rows, ex.ROW_WORDS), generator=g, dtype=torch.int32
        )
        # routes: real expert ids on scheduled rows, -1 on pad rows
        ids_at = ex.packed_offset(2)
        packed_rows[:, ids_at : ids_at + TOPK] = torch.randint(
            0, 896, (rows, TOPK), generator=g, dtype=torch.int32
        )
        packed_rows[valid:, ids_at : ids_at + TOPK] = -1
        return packed_rows

    def grouped_of(source, step):
        g = torch.Generator().manual_seed(7000 * step + source + 1)
        return torch.randint(-2, 3, (tokens * TOPK, LATENT), generator=g).to(
            torch.bfloat16
        )

    def weights_of(step):
        g = torch.Generator().manual_seed(99 + step)
        return torch.randint(1, 3, (tokens, TOPK), generator=g).float() * 0.25

    def expect_gather(step):
        rows_all = torch.cat([packed_of(s, step) for s in range(ranks)])
        off = [ex.packed_offset(i) for i in range(4)]
        return (
            rows_all[:, off[0] : off[0] + ex.LATENT_WORDS],
            rows_all[:, off[1] : off[1] + ex.SCALE_WORDS],
            rows_all[:, off[2] : off[2] + TOPK],
            rows_all[:, off[3] : off[3] + TOPK],
        )

    def expect_scatter(step):
        w = weights_of(step)
        total = None
        for s in range(ranks):
            parts = grouped_of(s, step).float().view(tokens, TOPK, LATENT)
            partial = (parts * w[:, :, None]).sum(1).to(torch.bfloat16).float()
            total = partial if total is None else total + partial
        mine = total.to(torch.bfloat16)[rank * rows : (rank + 1) * rows]
        mine[valid:] = 0  # pad rows are neither pushed nor polled: zero
        return mine

    def load(step):
        packed.copy_(packed_of(rank, step).to(device))
        grouped.copy_(grouped_of(rank, step).to(device))
        route_weights.copy_(weights_of(step).to(device))

    ok = True
    for mode in ("eager", "graph"):
        graph = None
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch_gather()
                launch_scatter()
        for step in range(args.steps):
            load(step)
            torch.cuda.synchronize()
            dist.barrier()
            if graph is None:
                launch_gather()
                launch_scatter()
            else:
                graph.replay()
            torch.cuda.synchronize()
            got = (latent, scales, ids, weights_i)
            same = [torch.equal(g.cpu(), e) for g, e in zip(got, expect_gather(step))]
            routed_ok = torch.equal(routed.cpu(), expect_scatter(step))
            if not (all(same) and routed_ok):
                ok = False
                print(
                    f"rank {rank} {mode} step {step}: gather {same} scatter {routed_ok}",
                    flush=True,
                )
                if not routed_ok:
                    diff = (routed.cpu().float() - expect_scatter(step).float()).abs()
                    print(
                        f"  max diff {diff.max().item()} at {divmod(int(diff.argmax()), LATENT)}",
                        flush=True,
                    )
    flags = torch.tensor([int(ok)])
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(
            f"{ranks} ranks x {rows} rows ({valid} scheduled, banks of {bank_rows}):"
            f" {'EXACT' if flags.item() else 'MISMATCH'}",
            flush=True,
        )

    calls = args.calls
    times = {}
    for name, fn in (
        ("gather", lambda: [launch_gather() for _ in range(calls)]),
        ("scatter", lambda: [launch_scatter() for _ in range(calls)]),
        ("both", lambda: [(launch_gather(), launch_scatter()) for _ in range(calls)]),
    ):
        times[name] = _timed(fn, args.iters) / calls
    worst = torch.tensor([times[n] for n in ("gather", "scatter", "both")])
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(
            f"us a call (slowest rank, {calls} calls a graph): gather {worst[0]:.2f}"
            f" scatter {worst[1]:.2f} gather+scatter {worst[2]:.2f}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
