# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Timing of the gfx1250 fused MXFP4 MoE (``moe_tdm_gfx1250.build_moe``: TP8
slices, gate/up + down of every routed expert in one resident launch) at small
step widths, against the HBM bytes it has to read, one GPU.

A TP-sharded MoE reads each active expert's slice once a step, whatever its
picks, so at decode widths its floor is the union's weight bytes over HBM
bandwidth. This prints the union, those bytes and the achieved TB/s, so the
TP slicing can be judged against MegaMoE's expert-parallel time at the same
step (``bench_mega_moe``).

Weights and activations are random bytes with unit E8M0 scales: the kernel's
time does not depend on their values. ``--layers`` distinct weight sets are
cycled in one CUDA graph so no layer's weights are cache-resident.

    python3 tools/kimi_k3_tp_moe_bench.py --rows 5,10,20,40,48,64
"""

import argparse

import torch

LATENT, TOPK, EXPERTS = 3584, 16, 896
SLICE = 384  # TP8: a rank's intermediate columns of an expert


def _timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def _bytes(shape, gen, unit_scale=False):
    if unit_scale:
        return torch.full(shape, 0x7F, dtype=torch.uint8, device="cuda")
    return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)


def _routes(rows, gen, experts=EXPERTS):
    """Uniform distinct top-16 picks among the first ``experts`` experts."""
    scores = torch.rand(rows, experts, device="cuda", generator=gen)
    return scores.topk(TOPK, dim=1).indices.to(torch.int32).contiguous()


def expert_bytes():
    """One expert slice's bytes: gate|up (2 x SLICE rows of LATENT) and down
    (LATENT rows of SLICE), FP4 values plus E8M0 bytes a 32."""
    up = 2 * SLICE * (LATENT // 2 + LATENT // 32)
    down = LATENT * (SLICE // 2 + SLICE // 32)
    return up + down


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="5,10,20,40,48,64")
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--group",
        type=int,
        default=None,
        help="serve expert half 0 or 1 only (build_moe's group mask; EP2 x TP8)",
    )
    parser.add_argument("--ring", type=int, default=None)
    parser.add_argument(
        "--max-pick-tiles", type=int, default=None, help="build_moe's max_pick_tiles"
    )
    parser.add_argument("--resident", type=int, default=None)
    parser.add_argument(
        "--routes",
        default=None,
        help="a recorded routing file (rank<r>.pt: ids [layers, rows, 16]): each width's"
        " ids are its first rows of --routes-layer, not uniform picks",
    )
    parser.add_argument("--routes-layer", type=int, default=30)
    parser.add_argument(
        "--routes-layers",
        default=None,
        help="with --routes: comma list of recorded layers, one timing a layer at the first --rows width",
    )
    parser.add_argument(
        "--wide", type=int, default=None, help="build_moe's wide (default: the env's)"
    )
    parser.add_argument(
        "--staged",
        type=int,
        default=None,
        help="build_moe's staged_acts (default: on for a group's split build)",
    )
    parser.add_argument(
        "--dynamic", type=int, default=None, help="build_moe's dynamic (claimed tasks)"
    )
    parser.add_argument(
        "--down-direct", type=int, default=0, help="build_moe's down_direct"
    )
    parser.add_argument(
        "--experts",
        type=int,
        default=EXPERTS,
        help="route among the first N experts only (448: one half of an EP2 x TP8 split)",
    )
    args = parser.parse_args()
    torch.cuda.set_device(0)

    from atom.models.kimi_k3.mono.kernels.stages import moe_tdm_gfx1250 as moe
    from atom.mono.runtime.compile import compile_kernels, launcher_resources

    rows_list = [int(r) for r in args.rows.split(",")]
    half = EXPERTS // 2
    group = None if args.group is None else (args.group * half, half)
    kernels = {
        rows: moe.build_moe(
            rows,
            group=group,
            ring=args.ring,
            resident=args.resident,
            max_pick_tiles=args.max_pick_tiles,
            wide=None if args.wide is None else bool(args.wide),
            staged_acts=None if args.staged is None else bool(args.staged),
            dynamic=None if args.dynamic is None else bool(args.dynamic),
            down_direct=args.down_direct,
        )
        for rows in rows_list
    }
    compile_kernels([(k.launcher, k.abi) for k in kernels.values()])
    for rows, kernel in kernels.items():
        for resource in launcher_resources(kernel.launcher):
            print(f"rows {rows}: {kernel.name}: {resource}")

    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    layers = []
    for _ in range(args.layers):
        layers.append(
            (
                _bytes((EXPERTS * 2 * SLICE * LATENT // 2,), gen),
                _bytes((EXPERTS * 2 * SLICE * LATENT // 32,), gen, unit_scale=True),
                _bytes((EXPERTS * LATENT * SLICE // 2,), gen),
                _bytes((EXPERTS * LATENT * SLICE // 32,), gen, unit_scale=True),
            )
        )
    max_rows = max(rows_list)
    # a flag set a route (or an expert), as the DP section sizes them
    flags = torch.zeros(
        max(max(64, max_rows) * TOPK, EXPERTS) * moe.FLAG_WORDS,
        dtype=torch.int32,
        device="cuda",
    )
    state = torch.zeros(moe.MOE_STATE_WORDS, dtype=torch.int32, device="cuda")
    inter = torch.empty(
        max_rows * TOPK, moe.INTER_ROW_WORDS, dtype=torch.int32, device="cuda"
    )
    grouped = torch.empty(max_rows * TOPK, LATENT, dtype=torch.bfloat16, device="cuda")
    per_expert = expert_bytes()
    print(
        f"\nTP8 slice: {per_expert / 2**20:.3f} MiB an expert; {args.layers} layers cycled;"
        f" routes among {args.experts} experts"
    )
    if args.routes and args.routes_layers:
        recorded_all = torch.load(args.routes)["ids"]
        rows = rows_list[0]
        kernel = kernels[rows]
        latent = _bytes((rows * LATENT // 2,), gen)
        scales = _bytes((rows * LATENT // 32,), gen, unit_scale=True)
        print(" layer | union | entries | max picks | us/layer")
        for layer in [int(x) for x in args.routes_layers.split(",")]:
            ids = (
                recorded_all[layer][:rows]
                .to(device="cuda", dtype=torch.int32)
                .contiguous()
            )
            picked = ids[
                (ids >= (group[0] if group else 0))
                & (ids < (group[0] + group[1] if group else EXPERTS))
            ]
            counts = torch.bincount(picked.long(), minlength=EXPERTS)
            split = 16 * (args.max_pick_tiles or 1000)
            entries = int(((counts + split - 1) // split).sum())

            def run(kernel=kernel, ids=ids, latent=latent, scales=scales):
                for w13, w13s, w2, w2s in layers:
                    kernel.launcher(
                        ids.data_ptr(), latent.data_ptr(), scales.data_ptr(),
                        w13.data_ptr(), w13s.data_ptr(), w2.data_ptr(), w2s.data_ptr(),
                        inter.data_ptr(), grouped.data_ptr(), flags.data_ptr(), state.data_ptr(),
                        stream=torch.cuda.current_stream(),
                    )  # fmt: skip

            us = min(_timed(run, args.iters) for _ in range(2)) / args.layers
            print(
                f" {layer:5d} | {int((counts > 0).sum()):5d} | {entries:7d} | {int(counts.max()):9d} | {us:8.2f}"
            )
        return
    print(" rows | union | MB read |  us/layer | TB/s")
    for rows in rows_list:
        kernel = kernels[rows]
        if args.routes:
            recorded = torch.load(args.routes)["ids"][args.routes_layer]
            ids = recorded[:rows].to(device="cuda", dtype=torch.int32).contiguous()
        else:
            ids = _routes(rows, gen, args.experts)
        latent = _bytes((rows * LATENT // 2,), gen)
        scales = _bytes((rows * LATENT // 32,), gen, unit_scale=True)
        picked = torch.unique(ids)
        if group is not None:
            picked = picked[(picked >= group[0]) & (picked < group[0] + group[1])]
        union = int(picked.numel())

        def run(kernel=kernel, ids=ids, latent=latent, scales=scales):
            for w13, w13s, w2, w2s in layers:
                kernel.launcher(
                    ids.data_ptr(),
                    latent.data_ptr(),
                    scales.data_ptr(),
                    w13.data_ptr(),
                    w13s.data_ptr(),
                    w2.data_ptr(),
                    w2s.data_ptr(),
                    inter.data_ptr(),
                    grouped.data_ptr(),
                    flags.data_ptr(),
                    state.data_ptr(),
                    stream=torch.cuda.current_stream(),
                )

        us = min(_timed(run, args.iters) for _ in range(2)) / args.layers
        read = union * per_expert
        print(
            f" {rows:4d} | {union:5d} | {read / 1e6:7.1f} | {us:9.2f} | {read / us / 1e6:5.2f}"
        )


if __name__ == "__main__":
    main()
