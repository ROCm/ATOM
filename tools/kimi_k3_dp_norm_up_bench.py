# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP norm-up (the routed RMSNorm and the latent up-projection in one
launch) against D's production pair, AITER ``rmsnorm2d_fwd`` followed by
K2-DP's up launch, one gfx1250 GPU.

Exactness: the normed rows and the up-projection equal the pair's, bit for
bit, at every ``--rows`` width. Timing: ``--layers`` distinct weight copies
cycled in one CUDA graph, replayed ``--iters`` times, interleaved.

    python3 tools/kimi_k3_dp_norm_up_bench.py --rows 33,48,64,80,96,112
"""

import argparse

import torch

HIDDEN, LATENT = 7168, 3584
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
    parser.add_argument("--rows", default="33,48,64,80,96,112")
    parser.add_argument("--group-rows", default="64,80,96,112")
    parser.add_argument("--eps", type=float, default=1e-5)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    torch.cuda.set_device(0)

    from atom.model_ops.layernorm import rmsnorm2d_fwd_
    from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as k2dp
    from atom.mono.runtime.compile import compile_kernels, launcher_resources

    sizes = sorted(int(s) for s in args.group_rows.split(","))
    ups = {g: k2dp.build_dp_up(g) for g in sizes}
    fused = {g: k2dp.build_dp_norm_up(g, args.eps) for g in sizes}
    kernels = [*ups.values(), *fused.values()]
    compile_kernels([(k.launcher, k.abi) for k in kernels])
    for kernel in fused.values():
        for resource in launcher_resources(kernel.launcher):
            print(f"{kernel.name}: {resource}")

    gen = torch.Generator(device="cuda").manual_seed(0)
    up_weights = [
        (torch.randn(HIDDEN, LATENT, device="cuda", generator=gen) * 0.02).to(BF16)
        for _ in range(args.layers)
    ]
    norm_weights = [
        (1 + 0.1 * torch.randn(LATENT, device="cuda", generator=gen)).to(BF16)
        for _ in range(args.layers)
    ]
    flags = torch.zeros(k2dp.UP_CTAS, dtype=torch.int32, device="cuda")
    epochs = torch.zeros(k2dp.UP_CTAS, dtype=torch.int32, device="cuda")
    normed = torch.empty(max(sizes), LATENT, device="cuda", dtype=BF16)
    stream = torch.cuda.current_stream

    def group_of(rows):
        return next(g for g in sizes if rows <= g)

    def run_fused(layer, x, out):
        fused[group_of(x.shape[0])].launcher(
            x.data_ptr(),
            norm_weights[layer].data_ptr(),
            up_weights[layer].data_ptr(),
            normed.data_ptr(),
            out.data_ptr(),
            flags.data_ptr(),
            epochs.data_ptr(),
            x.shape[0],
            stream=stream(),
        )

    def run_pair(layer, x, out):
        n = rmsnorm2d_fwd_(x, norm_weights[layer], args.eps, LATENT)
        ups[group_of(x.shape[0])].launcher(
            n.data_ptr(),
            up_weights[layer].data_ptr(),
            out.data_ptr(),
            x.shape[0],
            stream=stream(),
        )
        return n

    rows_list = [int(r) for r in args.rows.split(",")]
    ok = True
    print("exactness:")
    for rows in rows_list:
        for scale in (1.0, 37.0, 1e-3):
            x = (torch.randn(rows, LATENT, device="cuda", generator=gen) * scale).to(
                BF16
            )
            out_f = torch.empty(rows, HIDDEN, device="cuda", dtype=BF16)
            out_p = torch.empty(rows, HIDDEN, device="cuda", dtype=BF16)
            run_fused(0, x, out_f)
            n = run_pair(0, x, out_p)
            torch.cuda.synchronize()
            same_n = torch.equal(normed[:rows], n)
            same = torch.equal(out_f, out_p)
            ok &= same_n and same
            detail = ""
            if not same_n:
                diff = (normed[:rows].float() - n.float()).abs()
                detail += f" normed max|d| {diff.max().item():.3g} at {int((diff > 0).sum())} elems"
            if not same:
                diff = (out_f.float() - out_p.float()).abs()
                detail += f" out max|d| {diff.max().item():.3g} at {int((diff > 0).sum())} elems"
            print(
                f"  rows {rows:4d} scale {scale:7g}: normed={'ok' if same_n else 'DIFF'} "
                f"up={'ok' if same else 'DIFF'}{detail}"
            )
    print("EXACT" if ok else "MISMATCH")
    print(f"\ntiming ({args.layers} layers cycled, us a layer):")
    print(" rows | norm+up  norm-up     x")
    for rows in rows_list:
        x = torch.randn(rows, LATENT, device="cuda").to(BF16)
        out = torch.empty(rows, HIDDEN, device="cuda", dtype=BF16)

        def pair(x=x, out=out):
            for layer in range(args.layers):
                run_pair(layer, x, out)

        def one(x=x, out=out):
            for layer in range(args.layers):
                run_fused(layer, x, out)

        times = {"pair": [], "fused": []}
        for _ in range(2):
            times["pair"].append(_timed(pair, args.iters) / args.layers)
            times["fused"].append(_timed(one, args.iters) / args.layers)
        p, f = min(times["pair"]), min(times["fused"])
        print(f" {rows:4d} | {p:7.2f} {f:8.2f} {p / f:6.2f}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
