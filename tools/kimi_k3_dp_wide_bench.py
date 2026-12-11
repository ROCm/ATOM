# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Wide K2-DP (four tasks a CTA, K split over a CTA pair) against K2-DP's
policy builds, one gfx1250 GPU: the largest |difference| of the outputs (the
two sum K in different orders) and µs a layer, ``--layers`` weight copies
cycled in one CUDA graph, interleaved.

    python3 tools/kimi_k3_dp_wide_bench.py --rows 64,80,96,112,128
"""

import argparse

import torch

HIDDEN, LATENT, EXPERTS = 7168, 3584, 896
BF16 = torch.bfloat16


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="64,80,96,112,128")
    parser.add_argument("--depths", default="4")
    parser.add_argument("--mc", default="0", help="token multicast in the pair: 0,1")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    torch.cuda.set_device(0)

    from atom.models.kimi_k3.mono.k2_dp import K2DpKernels
    from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as k2dp
    from atom.mono.runtime.compile import compile_kernels, launcher_resources

    rows_list = [int(r) for r in args.rows.split(",")]
    depths = [int(d) for d in args.depths.split(",")]
    mcs = [bool(int(m)) for m in args.mc.split(",")]
    policy = K2DpKernels()
    wide = {}
    for rows in rows_list:
        group = next(g for g in (64, 80, 96, 112, 128) if rows <= g)
        for depth in depths:
            for mc in mcs:
                key = (group, depth, mc)
                if key not in wide:
                    wide[key] = (
                        k2dp.build_dp_front_wide(group, depth, mc),
                        k2dp.build_dp_up_wide(group, depth, mc),
                    )
    kernels = [k for pair in wide.values() for k in pair]
    compile_kernels([(k.launcher, k.abi) for k in kernels])
    for kernel in kernels:
        for resource in launcher_resources(kernel.launcher):
            print(
                f"{kernel.name}: vgpr {resource['vgpr']} spill {resource['vgpr_spill']}"
                f" lds {resource['lds']}"
            )

    gen = torch.Generator(device="cuda").manual_seed(0)
    routers = [
        (torch.randn(EXPERTS, HIDDEN, device="cuda", generator=gen) * 0.02).to(BF16)
        for _ in range(args.layers)
    ]
    downs = [
        (torch.randn(LATENT, HIDDEN, device="cuda", generator=gen) * 0.02).to(BF16)
        for _ in range(args.layers)
    ]
    ups = [
        (torch.randn(HIDDEN, LATENT, device="cuda", generator=gen) * 0.02).to(BF16)
        for _ in range(args.layers)
    ]
    scratch = torch.zeros(
        k2dp.wide_scratch_words(128), dtype=torch.int32, device="cuda"
    )
    stream = torch.cuda.current_stream

    print(
        "\n rows depth mc | front: K2-DP  wide   x   max|d| | up: K2-DP  wide   x   max|d|"
    )
    for rows in rows_list:
        group = next(g for g in (64, 80, 96, 112, 128) if rows <= g)
        x = torch.randn(rows, HIDDEN, device="cuda", generator=gen).to(BF16)
        n = torch.randn(rows, LATENT, device="cuda", generator=gen).to(BF16)
        logits = [
            torch.empty(rows, EXPERTS, device="cuda", dtype=BF16) for _ in range(2)
        ]
        latent = [
            torch.empty(rows, LATENT, device="cuda", dtype=BF16) for _ in range(2)
        ]
        routed = [
            torch.empty(rows, HIDDEN, device="cuda", dtype=BF16) for _ in range(2)
        ]
        front_k, up_k = policy.front_for(rows), policy.up_for(rows)
        for depth in depths:
            for mc in mcs:
                wf, wu = wide[group, depth, mc]

                def front_policy(
                    x=x, rows=rows, logits=logits, latent=latent, front_k=front_k
                ):
                    for layer in range(args.layers):
                        front_k.launcher(
                            x.data_ptr(),
                            routers[layer].data_ptr(),
                            downs[layer].data_ptr(),
                            logits[0].data_ptr(),
                            latent[0].data_ptr(),
                            rows,
                            stream=stream(),
                        )

                def front_wide(x=x, wf=wf, rows=rows, logits=logits, latent=latent):
                    for layer in range(args.layers):
                        wf.launcher(
                            x.data_ptr(),
                            routers[layer].data_ptr(),
                            downs[layer].data_ptr(),
                            logits[1].data_ptr(),
                            latent[1].data_ptr(),
                            scratch.data_ptr(),
                            rows,
                            stream=stream(),
                        )

                def up_policy(n=n, rows=rows, routed=routed, up_k=up_k):
                    for layer in range(args.layers):
                        up_k.launcher(
                            n.data_ptr(),
                            ups[layer].data_ptr(),
                            routed[0].data_ptr(),
                            rows,
                            stream=stream(),
                        )

                def up_wide(n=n, wu=wu, rows=rows, routed=routed):
                    for layer in range(args.layers):
                        wu.launcher(
                            n.data_ptr(),
                            ups[layer].data_ptr(),
                            routed[1].data_ptr(),
                            scratch.data_ptr(),
                            rows,
                            stream=stream(),
                        )

                front_policy()
                front_wide()
                torch.cuda.synchronize()
                d_front = max(
                    (logits[0].float() - logits[1].float()).abs().max().item(),
                    (latent[0].float() - latent[1].float()).abs().max().item(),
                )
                if up_k is not None:
                    up_policy()
                up_wide()
                torch.cuda.synchronize()
                times = {"fp": [], "fw": [], "up": [], "uw": []}
                for _ in range(2):
                    times["fp"].append(_timed(front_policy, args.iters) / args.layers)
                    times["fw"].append(_timed(front_wide, args.iters) / args.layers)
                    if up_k is not None:
                        times["up"].append(_timed(up_policy, args.iters) / args.layers)
                    times["uw"].append(_timed(up_wide, args.iters) / args.layers)
                fp, fw, uw = min(times["fp"]), min(times["fw"]), min(times["uw"])
                if up_k is not None:
                    up_t = min(times["up"])
                    d_up = (routed[0].float() - routed[1].float()).abs().max().item()
                    up_cols = f"{up_t:9.2f} {uw:6.2f} {up_t / uw:5.2f} {d_up:8.4f}"
                else:
                    up_cols = f"{'prod':>9} {uw:6.2f}"
                print(
                    f" {rows:4d} {depth:5d} {int(mc):2d} | {fp:12.2f} {fw:6.2f} "
                    f"{fp / fw:5.2f} {d_front:8.4f} | {up_cols}"
                )


if __name__ == "__main__":
    main()
