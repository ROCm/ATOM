# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3's routed experts under DP attention as a TP-sliced MoE on real ranks
(torchrun, one process a GPU): every rank's tokens gathered to every rank
(``dp_moe_exchange_gfx1250.build_row_gather``), each rank's TP8 slice of the
experts over all of them (``moe_tdm_gfx1250.build_moe``), and each token's
partials scattered back to its rank and summed there
(``build_scatter_reduce``).

Ranks: 8, a TP8 slice each of every expert; or, with ``--group g``, of
expert half ``g`` only (routes to the other half masked): one of the two
groups of the 16-rank EP2 x TP8 split, whose other eight ranks would add the
other half's partials to the same sums. Or 16: the EP2 x TP8 split itself
(``dp_tpmoe.TpMoeLayout``), rank ``r`` serving slice ``r % 8`` of half
``r // 8``; every rank gathers all 16 ranks' rows and its sums take all 16
partials.

Each rank's rows start as a BF16 latent, packed (MXFP4 by Kimi's rule) by
``build_row_pack``; ``--valid N`` makes rows N.. pad rows (routes -1, as
``num_valid_rows`` routes them), which must come back zero.

Exactness (``--check``): every rank's routed rows against one GPU's
recomputation -- the fused MoE over every token with each slice's weights in
turn, AITER's ``moe_gather_reduce`` of each, and the slices' bf16 partials
summed in rank order -- bit for bit.

Timing: ``--layers`` weight sets cycled in a CUDA graph; the slowest rank's
time a layer of the gather, the MoE, the scatter-reduce and all three.

    torchrun --nnodes 2 --nproc_per_node 4 ... tools/kimi_k3_dp_tpmoe_section_bench.py --rows 5
    torchrun --nnodes 4 --nproc_per_node 4 ... tools/kimi_k3_dp_tpmoe_section_bench.py --rows 35
"""

import argparse
import os

import torch
import torch.distributed as dist

LATENT, TOPK, EXPERTS = 3584, 16, 896
SLICE = 384
TP = 8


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


# a plane's bytes an expert: gate|up FP4, its E8M0, down FP4, its E8M0
PLANE_BYTES = (
    2 * SLICE * LATENT // 2,
    2 * SLICE * LATENT // 32,
    LATENT * SLICE // 2,
    LATENT * SLICE // 32,
)


def _weights(seed, device, planes=EXPERTS):
    """One TP8 slice of ``planes`` experts: random MXFP4 bytes, unit E8M0
    scales."""
    g = torch.Generator(device=device).manual_seed(seed)

    def fp4(n):
        return torch.randint(
            0, 256, (n,), dtype=torch.uint8, device=device, generator=g
        )

    def unit(n):
        return torch.full((n,), 0x7F, dtype=torch.uint8, device=device)

    return tuple(
        (fp4 if i % 2 == 0 else unit)(planes * PLANE_BYTES[i]) for i in range(4)
    )


def _bases(weights, first):
    """The planes' addresses ``first`` experts back: global ids address a
    group's planes."""
    return [w.data_ptr() - first * PLANE_BYTES[i] for i, w in enumerate(weights)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=5, help="tokens a rank")
    parser.add_argument(
        "--valid", type=int, default=None, help="scheduled rows a rank; --rows"
    )
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--group", type=int, default=None, help="serve expert half 0 or 1 only"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    if ranks not in (TP, 2 * TP):
        raise SystemExit(f"{ranks} ranks: run 8 or 16")
    groups = ranks // TP
    if groups > 1 and args.group is not None:
        raise SystemExit("--group emulates one half on 8 ranks; 16 ranks serve both")
    half = EXPERTS // 2
    my_group = rank // TP if groups > 1 else (args.group or 0)

    def experts_of(g):
        """Expert range of half ``g`` (None: all experts, 8 ranks without --group)."""
        if groups == 1 and args.group is None:
            return None
        return (g * half, half)

    experts = experts_of(my_group)
    planes = EXPERTS if experts is None else half
    first = 0 if experts is None else experts[0]
    group = dist.group.WORLD

    from atom.models.kimi_k3.mono.kernels.stages import dp_moe_exchange_gfx1250 as ex
    from atom.models.kimi_k3.mono.kernels.stages import moe_tdm_gfx1250 as moe
    from atom.mono.runtime.compile import compile_kernels, launcher_resources

    rows = args.rows
    valid = rows if args.valid is None else args.valid
    tokens = ranks * rows
    pack = ex.build_row_pack(rows)
    gather = ex.build_row_gather(ranks, rows)

    # pad routes (-1) are masked only through a group: all experts are one
    def build_fused(experts):
        mask = experts if experts is not None else (0, EXPERTS)
        return moe.build_moe(
            tokens, group=mask if valid < rows else experts, max_pick_tiles=3
        )

    fused = build_fused(experts)
    scatter = ex.build_scatter_reduce(ranks, rows, group=experts)
    kernels = (pack, gather, fused, scatter)
    compile_kernels([(k.launcher, k.abi) for k in kernels])
    if rank == 0:
        for k in kernels:
            for resource in launcher_resources(k.launcher):
                print(f"{k.name} grid {k.grid}: {resource}", flush=True)

    gather_bytes = ex.gather_bank_bytes(ranks, rows)
    _buffer, ptrs = _symm_buffer(
        gather_bytes + ex.scatter_bank_bytes(ranks, rows), group, device
    )
    gather_peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
    scatter_peers = gather_peers + gather_bytes
    gather_epochs = torch.zeros(ex.MAX_CTAS, dtype=torch.int32, device=device)
    scatter_epochs = torch.zeros(ex.MAX_CTAS, dtype=torch.int32, device=device)

    i32 = {"dtype": torch.int32, "device": device}
    # this rank's tokens: a BF16 latent, distinct routes, weights summing to
    # one; pad rows past ``valid`` route to -1 with zero weights
    g = torch.Generator(device=device).manual_seed(100 + rank)
    latent_bf16 = torch.randn(rows, LATENT, device=device, generator=g).to(
        torch.bfloat16
    )
    routes = torch.rand(rows, EXPERTS, device=device, generator=g).topk(TOPK, 1)
    route_ids = routes.indices.to(torch.int32).contiguous()
    route_weight = torch.rand(rows, TOPK, device=device, generator=g) + 0.1
    route_weight /= route_weight.sum(1, keepdim=True)
    route_ids[valid:] = -1
    route_weight[valid:] = 0.0
    packed = torch.zeros(rows, ex.ROW_WORDS, **i32)
    pack.launcher(
        latent_bf16.data_ptr(), route_ids.data_ptr(), route_weight.data_ptr(),
        packed.data_ptr(), stream=torch.cuda.current_stream(),
    )  # fmt: skip
    torch.cuda.synchronize()

    latent = torch.empty(tokens, ex.LATENT_WORDS, **i32)
    scales = torch.empty(tokens, ex.SCALE_WORDS, **i32)
    ids = torch.empty(tokens, TOPK, **i32)
    weights_i = torch.empty(tokens, TOPK, **i32)
    inter = torch.empty(tokens * TOPK, moe.INTER_ROW_WORDS, **i32)
    grouped = torch.empty(tokens * TOPK, LATENT, dtype=torch.bfloat16, device=device)
    flags = torch.zeros(max(tokens * TOPK, EXPERTS) * moe.FLAG_WORDS, **i32)
    state = torch.zeros(moe.MOE_STATE_WORDS, **i32)
    routed = torch.empty(rows, LATENT, dtype=torch.bfloat16, device=device)
    slice_index = rank % TP

    def seed(layer, g, s):
        """A slice's weights: one seed per (layer, half, slice)."""
        return 1000 * layer + 100 * g + s

    layers = [
        _weights(seed(layer, my_group, slice_index), device, planes)
        for layer in range(args.layers)
    ]

    def run_gather():
        gather.launcher(
            packed.data_ptr(), latent.data_ptr(), scales.data_ptr(), ids.data_ptr(),
            weights_i.data_ptr(), gather_peers.data_ptr(), gather_epochs.data_ptr(),
            rank, stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def run_moe(weights, kernel=None, base=None):
        kernel = fused if kernel is None else kernel
        w13, w13s, w2, w2s = _bases(weights, first if base is None else base)
        kernel.launcher(
            ids.data_ptr(), latent.data_ptr(), scales.data_ptr(), w13, w13s, w2,
            w2s, inter.data_ptr(), grouped.data_ptr(), flags.data_ptr(),
            state.data_ptr(), stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def run_scatter():
        scatter.launcher(
            grouped.data_ptr(), ids.data_ptr(), weights_i.data_ptr(), routed.data_ptr(),
            scatter_peers.data_ptr(), scatter_epochs.data_ptr(), rank,
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    ok = True
    if args.check:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import flydsl_moe_gather_reduce

        dist.barrier()
        run_gather()
        run_moe(layers[0])
        run_scatter()
        torch.cuda.synchronize()
        # rank 0 recomputes every slice; the others send it their rows
        everyone = [torch.empty_like(routed) for _ in range(ranks)]
        dist.all_gather(everyone, routed)
        if rank == 0:
            from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW

            total = None
            # the largest partial an element: its bf16 step bounds what one
            # partial rounded differently (see below) moves the sum by
            biggest = None
            w = weights_i.view(torch.float32)
            # every rank's slice in rank order: half g's slices are ranks 8g..
            for g in range(groups):
                exp_g = experts_of(g if groups > 1 else my_group)
                kernel_g = fused
                if g != my_group:
                    kernel_g = build_fused(exp_g)
                    compile_kernels([(kernel_g.launcher, kernel_g.abi)])
                route_rows = torch.arange(tokens * TOPK, **i32).view(tokens, TOPK)
                # pad routes (-1) and, under an expert group, the other group's
                theirs = ids < 0
                if exp_g is not None:
                    theirs |= (ids < exp_g[0]) | (ids >= exp_g[0] + exp_g[1])
                route_rows = torch.where(
                    theirs, torch.full_like(route_rows, DROPPED_ROUTE_ROW), route_rows
                )
                for s in range(TP):
                    run_moe(
                        _weights(
                            seed(0, g if groups > 1 else my_group, s), device, planes
                        ),
                        kernel_g,
                        0 if exp_g is None else exp_g[0],
                    )
                    partial = torch.empty(
                        tokens, LATENT, dtype=torch.bfloat16, device=device
                    )
                    # in chunks of 40 tokens: AITER picks its vector width by the
                    # token count, and the scatter-reduce sums as it does at 40
                    for t0 in range(0, tokens, 40):
                        t1 = min(tokens, t0 + 40)
                        flydsl_moe_gather_reduce(
                            grouped.view(1, tokens * TOPK, LATENT),
                            route_rows[t0:t1].contiguous(),
                            w[t0:t1].contiguous(),
                            partial[t0:t1],
                        )
                    total = (
                        partial.float() if total is None else total + partial.float()
                    )
                    size = partial.float().abs()
                    biggest = size if biggest is None else torch.maximum(biggest, size)
            expect = total.to(torch.bfloat16)
            got = torch.cat(everyone)
            # bit for bit, but for a partial rounded one bf16 step the other
            # way: the scatter-reduce's fp32 route sum and AITER's round
            # differently on a bf16 boundary once in ~10^5 values. That moves
            # the sum by the partial's bf16 step, which, with many large
            # partials cancelling, can be several steps of the sum itself.
            steps = (got.view(torch.int16).int() - expect.view(torch.int16).int()).abs()
            delta = (got.float() - expect.float()).abs()
            partial_step = torch.exp2(
                torch.floor(torch.log2(biggest.clamp_min(2.0**-100))) - 7
            )
            ok = bool(((steps <= 1) | (delta <= partial_step)).all())
            beyond = int(((steps > 1) & (delta <= partial_step)).sum())
            diff = delta.max().item()
            one_step = int((steps == 1).sum())
            print(
                f"check: {'EXACT' if ok else 'MISMATCH'} (max |diff| {diff};"
                f" {one_step} values one bf16 step apart, {beyond} more within one"
                f" step of their largest partial)",
                flush=True,
            )
            if diff > 0:
                wrong = delta > 0
                tokens_wrong = wrong.any(1).nonzero().flatten().tolist()
                rel = (delta / expect.float().abs().clamp_min(1e-6))[wrong]
                print(
                    f"  {int(wrong.sum())} of {wrong.numel()} values differ, in tokens"
                    f" {tokens_wrong[:12]}{'...' if len(tokens_wrong) > 12 else ''};"
                    f" max relative {rel.max().item():.3g}, |expect| there up to"
                    f" {expect.float().abs()[wrong].max().item():.4g}",
                    flush=True,
                )

    def layer_loop(parts):
        def run():
            for weights in layers:
                if "gather" in parts:
                    run_gather()
                if "moe" in parts:
                    run_moe(weights)
                if "scatter" in parts:
                    run_scatter()

        return run

    times = {}
    for name, parts in (
        ("gather", ("gather",)),
        ("moe", ("moe",)),
        ("scatter", ("scatter",)),
        ("section", ("gather", "moe", "scatter")),
    ):
        times[name] = min(
            _timed(layer_loop(parts), args.iters) for _ in range(2)
        ) / len(layers)
    worst = torch.tensor([times[n] for n in times])
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    picked = torch.unique(ids)
    if experts is not None:
        picked = picked[(picked >= experts[0]) & (picked < experts[0] + experts[1])]
    union = picked.numel()
    if rank == 0:
        print(
            f"{ranks} ranks x {rows} rows ({tokens} tokens, {union} experts), us a layer"
            f" (slowest rank): gather {worst[0]:.2f} moe {worst[1]:.2f}"
            f" scatter {worst[2]:.2f} section {worst[3]:.2f}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
