# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DP TP-sliced MoE section's fused tail (``k2_dp_gfx1250.
build_scatter_norm_up``: the bulk scatter, the routed norm and the latent
up-projection in one launch) against the three launches it replaces: the bulk
scatter (``dp_moe_exchange_gfx1250.build_scatter_bulk``), AITER
``rmsnorm2d_fwd`` and K2-DP's up GEMV (``build_dp_up``), on real ranks
(torchrun, one process a GPU; 16 ranks: the EP2 x TP8 split, rank ``r``
serving expert half ``r // 8``).

Exactness: every rank's ``[rows, 7168]`` output equals the three launches'
bit for bit -- random grouped rows, routes and weights, the last ``--pad``
rows a rank pad rows (routes -1). Also printed: the largest difference from
the production up-projection at this width (``tgemm.mm``: another summation
order).

Timing (the slowest rank, a CUDA graph of ``--iters`` launches; the ranks
start each launch together, as no step does).

    torchrun --nnodes 4 --nproc_per_node 4 ... tools/kimi_k3_dp_tail_check.py --rows 28
"""

import argparse
import os

import torch
import torch.distributed as dist

LATENT, HIDDEN, TOPK, EXPERTS = 3584, 7168, 16, 896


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
    parser.add_argument("--rows", type=int, default=28, help="tokens a rank")
    parser.add_argument("--pad", type=int, default=3, help="pad rows a rank")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD

    from aiter.tuned_gemm import tgemm

    from atom.model_ops.layernorm import rmsnorm2d_fwd_
    from atom.models.kimi_k3.mono.kernels.stages import dp_moe_exchange_gfx1250 as ex
    from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as k2dp
    from atom.mono.runtime.compile import compile_kernels

    rows = args.rows
    tokens = ranks * rows
    half = EXPERTS // 2
    expert_range = (rank // 8 * half, half) if ranks == 16 else None
    group_rows = next(g for g in k2dp.GROUP_ROWS_CHOICES if g >= rows)
    scatter = ex.build_scatter_bulk(ranks, rows, expert_range)
    up = k2dp.build_dp_up(group_rows)
    tail = k2dp.build_scatter_norm_up(
        ranks, rows, expert_range, rows, group_rows, args.eps
    )
    compile_kernels([(k.launcher, k.abi) for k in (scatter, up, tail)])
    if rank == 0:
        print(f"{tail.name}: grid {tail.grid}", flush=True)

    bank_bytes = ex.scatter_bulk_bank_bytes(ranks, rows)
    _buf_a, ptrs_a = _symm_buffer(bank_bytes, group, device)
    _buf_b, ptrs_b = _symm_buffer(bank_bytes, group, device)
    peers_a = torch.tensor(ptrs_a, dtype=torch.int64, device=device)
    peers_b = torch.tensor(ptrs_b, dtype=torch.int64, device=device)
    i32 = {"dtype": torch.int32, "device": device}
    bf16 = {"dtype": torch.bfloat16, "device": device}
    counters_a, counters_b = torch.zeros(ranks, **i32), torch.zeros(ranks, **i32)
    epochs_a = torch.zeros(ex.MAX_CTAS, **i32)
    epochs_b = torch.zeros(ex.MAX_CTAS, **i32)
    flags = torch.zeros(ex.MAX_CTAS, **i32)
    row_epochs = torch.zeros(ex.MAX_CTAS, **i32)

    g = torch.Generator(device=device).manual_seed(args.seed + 31 * rank)
    grouped = (torch.randn(tokens * TOPK, LATENT, device=device, generator=g)).to(
        torch.bfloat16
    )
    ids = torch.rand(tokens, EXPERTS, device=device, generator=g).topk(TOPK, 1)
    ids = ids.indices.to(torch.int32).contiguous()
    weights = torch.rand(tokens, TOPK, device=device, generator=g) + 0.1
    weights = (weights / weights.sum(1, keepdim=True)).contiguous()
    valid = max(rows - args.pad, 0)
    view = ids.view(ranks, rows, TOPK)
    view[:, valid:] = -1
    weights.view(ranks, rows, TOPK)[:, valid:] = 0.0
    # the same weights on every rank
    gw = torch.Generator(device=device).manual_seed(args.seed + 999)
    norm_weight = (1.0 + 0.1 * torch.randn(LATENT, device=device, generator=gw)).to(
        torch.bfloat16
    )
    up_weight = (0.02 * torch.randn(HIDDEN, LATENT, device=device, generator=gw)).to(
        torch.bfloat16
    )

    routed = torch.empty(rows, LATENT, **bf16)
    normed_ref = torch.empty(rows, LATENT, **bf16)
    out_ref = torch.empty(rows, HIDDEN, **bf16)
    normed = torch.empty(rows, LATENT, **bf16)
    out = torch.empty(rows, HIDDEN, **bf16)
    stream = torch.cuda.current_stream

    def run_reference():
        scatter.launcher(
            grouped.data_ptr(), ids.data_ptr(), weights.data_ptr(), routed.data_ptr(),
            peers_a.data_ptr(), counters_a.data_ptr(), epochs_a.data_ptr(), rank,
            stream=stream(),
        )  # fmt: skip
        normed_ref.copy_(rmsnorm2d_fwd_(routed, norm_weight, args.eps, LATENT))
        up.launcher(
            normed_ref.data_ptr(), up_weight.data_ptr(), out_ref.data_ptr(), rows,
            stream=stream(),
        )  # fmt: skip

    def run_tail():
        tail.launcher(
            grouped.data_ptr(), ids.data_ptr(), weights.data_ptr(), peers_b.data_ptr(),
            counters_b.data_ptr(), epochs_b.data_ptr(), norm_weight.data_ptr(),
            up_weight.data_ptr(), normed.data_ptr(), out.data_ptr(), flags.data_ptr(),
            row_epochs.data_ptr(), rank, stream=stream(),
        )  # fmt: skip

    dist.barrier()
    run_reference()
    run_tail()
    torch.cuda.synchronize()
    exact = torch.equal(out.view(torch.int16), out_ref.view(torch.int16))
    normed_exact = torch.equal(normed.view(torch.int16), normed_ref.view(torch.int16))
    production = tgemm.mm(normed_ref, up_weight)
    gap = float((production.float() - out_ref.float()).abs().max())
    report = torch.tensor(
        [0 if exact else 1, 0 if normed_exact else 1], dtype=torch.int64, device=device
    )
    dist.all_reduce(report)
    if not exact:
        bad = int((out.view(torch.int16) != out_ref.view(torch.int16)).any(1).sum())
        print(
            f"rank {rank}: MISMATCH {bad} rows (normed exact {normed_exact})",
            flush=True,
        )
    t_ref = _timed(run_reference, args.iters)
    t_tail = _timed(run_tail, args.iters)
    slowest = torch.tensor([t_ref, t_tail], dtype=torch.float64, device=device)
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(
            f"{ranks} ranks x {rows} rows ({args.pad} pad): "
            f"{'EXACT' if int(report[0]) == 0 else 'MISMATCH'} (ranks with a "
            f"different output {int(report[0])}, normed {int(report[1])}); "
            f"max |production up - K2-DP up| {gap:.4g}; us (slowest rank): "
            f"scatter + norm + up {float(slowest[0]):.2f}, fused tail "
            f"{float(slowest[1]):.2f}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    raise SystemExit(0 if int(report[0]) == 0 else 1)


if __name__ == "__main__":
    main()
