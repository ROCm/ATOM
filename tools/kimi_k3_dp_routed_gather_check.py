# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DP TP-sliced MoE's routed row gather (``dp_moe_exchange_gfx1250.
build_row_gather_routed``: D's routing, the pack and the gather in one launch)
against D's production routing (AITER ``biased_grouped_topk``) followed by
``build_row_pack`` and ``build_row_gather``, on real ranks (torchrun, one
process a GPU).

Exactness: on every rank, the gathered ``latent`` / ``scales`` / ``ids`` /
``weights`` of every rank's rows equal the reference path's bit for bit --
random bf16 latents and router logits, an FP32 correction bias, the last
``--pad`` rows a rank past its valid count (routes -1, weights 0), and rows
with exact ties (a few experts given one logit and one bias).

Timing (the slowest rank, a CUDA graph of ``--iters`` launches): top-k + pack +
gather against the routed gather.

    torchrun --nnodes 4 --nproc_per_node 4 ... tools/kimi_k3_dp_routed_gather_check.py --rows 28
"""

import argparse
import os

import torch
import torch.distributed as dist

LATENT, TOPK, EXPERTS = 3584, 16, 896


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
    parser.add_argument("--ties", type=int, default=4, help="rows with exact ties")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD

    from aiter import biased_grouped_topk

    from atom.models.kimi_k3.mono.kernels.stages import dp_moe_exchange_gfx1250 as ex
    from atom.mono.runtime.compile import compile_kernels

    rows = args.rows
    tokens = ranks * rows
    pack = ex.build_row_pack(rows)
    gather = ex.build_row_gather(ranks, rows)
    routed = ex.build_row_gather_routed(ranks, rows)
    compile_kernels([(k.launcher, k.abi) for k in (pack, gather, routed)])
    if rank == 0:
        print(f"{routed.name}: grid {routed.grid}", flush=True)

    gather_bytes = ex.gather_bank_bytes(ranks, rows)
    _buf_a, ptrs_a = _symm_buffer(gather_bytes, group, device)
    _buf_b, ptrs_b = _symm_buffer(gather_bytes, group, device)
    peers_a = torch.tensor(ptrs_a, dtype=torch.int64, device=device)
    peers_b = torch.tensor(ptrs_b, dtype=torch.int64, device=device)
    epochs_a = torch.zeros(ex.MAX_CTAS, dtype=torch.int32, device=device)
    epochs_b = torch.zeros(ex.MAX_CTAS, dtype=torch.int32, device=device)

    g = torch.Generator(device=device).manual_seed(args.seed + 17 * rank)
    latent_bf16 = (torch.randn(rows, LATENT, device=device, generator=g) * 3).to(
        torch.bfloat16
    )
    logits = torch.randn(rows, EXPERTS, device=device, generator=g).to(torch.bfloat16)
    # the bias is the router's, the same on every rank
    gb = torch.Generator(device=device).manual_seed(args.seed + 999)
    bias = torch.randn(EXPERTS, device=device, generator=gb) * 1e-2
    # exact ties: a few rows whose first experts share one logit (and bias)
    for t in range(min(args.ties, rows)):
        tied = torch.arange(8 * t, 8 * t + 24, device=device) % EXPERTS
        logits[t, tied] = logits[t].max()
    bias_tied = bias.clone()
    bias_tied[: 24 + 8 * args.ties] = bias_tied[0]
    bias = bias_tied.contiguous()
    valid_n = max(rows - args.pad, 0)
    valid = torch.full((1,), valid_n, dtype=torch.int32, device=device)

    i32 = {"dtype": torch.int32, "device": device}
    packed = torch.zeros(rows, ex.ROW_WORDS, **i32)
    ids_own = torch.empty(rows, TOPK, **i32)
    weights_own = torch.empty(rows, TOPK, dtype=torch.float32, device=device)

    def arrays():
        return (
            torch.empty(tokens, ex.LATENT_WORDS, **i32),
            torch.empty(tokens, ex.SCALE_WORDS, **i32),
            torch.empty(tokens, TOPK, **i32),
            torch.empty(tokens, TOPK, **i32),
        )

    ref, out = arrays(), arrays()

    def run_reference():
        biased_grouped_topk(logits, bias, weights_own, ids_own, 1, 1, True, 1.0, valid)
        pack.launcher(
            latent_bf16.data_ptr(), ids_own.data_ptr(), weights_own.data_ptr(),
            packed.data_ptr(), stream=torch.cuda.current_stream(),
        )  # fmt: skip
        gather.launcher(
            packed.data_ptr(), *(a.data_ptr() for a in ref), peers_a.data_ptr(),
            epochs_a.data_ptr(), rank, stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def run_routed():
        routed.launcher(
            latent_bf16.data_ptr(), logits.data_ptr(), bias.data_ptr(),
            valid.data_ptr(), *(a.data_ptr() for a in out), peers_b.data_ptr(),
            epochs_b.data_ptr(), rank, stream=torch.cuda.current_stream(),
        )  # fmt: skip

    dist.barrier()
    run_reference()
    run_routed()
    torch.cuda.synchronize()
    names = ("latent", "scales", "ids", "weights")
    bad = [
        f"{n} {int((a != b).any(1).sum())} rows"
        for n, a, b in zip(names, ref, out)
        if not torch.equal(a, b)
    ]
    pads = int((out[2].view(ranks, rows, TOPK)[:, valid_n:] != -1).sum())
    report = torch.tensor([len(bad), pads], dtype=torch.int64, device=device)
    dist.all_reduce(report)
    if bad:
        print(f"rank {rank}: MISMATCH {'; '.join(bad)}", flush=True)
    t_ref = _timed(run_reference, args.iters)
    t_out = _timed(run_routed, args.iters)
    slowest = torch.tensor([t_ref, t_out], dtype=torch.float64, device=device)
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(
            f"{ranks} ranks x {rows} rows ({args.pad} pad, {args.ties} tied a rank): "
            f"{'EXACT' if int(report[0]) == 0 else 'MISMATCH'} (ranks with a "
            f"difference {int(report[0])}, pad routes not -1 {int(report[1])}); "
            f"us (slowest rank): top-k + pack + gather {float(slowest[0]):.2f}, "
            f"routed gather {float(slowest[1]):.2f}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    raise SystemExit(0 if int(report[0]) == 0 else 1)


if __name__ == "__main__":
    main()
