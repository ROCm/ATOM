# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP against the production GEMMs it replaces, one gfx1250 GPU.

Per MoE layer of a TP 1 rank (K3's DP8 EP8 decode instance), at each step width:

* front: production's ``gate`` + ``routed_expert_down_proj`` (two ``tgemm.mm``)
  against K2-DP's one launch;
* up: production's ``routed_expert_up_proj`` (``tgemm.mm``) against K2-DP's.

``--layers`` distinct weight copies are cycled, as a step's layers do, so no
layer finds its weights in L2; each measurement is a CUDA graph of all of them,
replayed ``--iters`` times. Also prints the largest difference between the two
paths' outputs (they sum K in different orders).

    python3 tools/kimi_k3_k2_dp_bench.py --rows 8,64,128,160,192,256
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


def _measure(rows, args, tgemm, kernels, routers, downs, ups, front_bytes, up_bytes):
    """One step width: both paths timed over every layer copy, and their outputs
    compared."""
    stream = torch.cuda.current_stream
    x = torch.randn(rows, HIDDEN, device="cuda").to(BF16)
    n = torch.randn(rows, LATENT, device="cuda").to(BF16)
    logits = torch.empty(rows, EXPERTS, device="cuda", dtype=BF16)
    latent = torch.empty(rows, LATENT, device="cuda", dtype=BF16)
    routed = torch.empty(rows, HIDDEN, device="cuda", dtype=BF16)
    outs = {}

    def front_prod():
        for layer in range(args.layers):
            outs["logits"] = tgemm.mm(x, routers[layer], None, otype=BF16)
            outs["latent"] = tgemm.mm(x, downs[layer], None, otype=BF16)

    def front_dp():
        for layer in range(args.layers):
            kernels.front.launcher(
                x.data_ptr(),
                routers[layer].data_ptr(),
                downs[layer].data_ptr(),
                logits.data_ptr(),
                latent.data_ptr(),
                rows,
                stream=stream(),
            )

    def up_prod():
        for layer in range(args.layers):
            outs["routed"] = tgemm.mm(n, ups[layer], None, otype=BF16)

    def up_dp():
        for layer in range(args.layers):
            kernels.up.launcher(
                n.data_ptr(),
                ups[layer].data_ptr(),
                routed.data_ptr(),
                rows,
                stream=stream(),
            )

    t = [
        _timed(fn, args.iters) / args.layers
        for fn in (front_prod, front_dp, up_prod, up_dp)
    ]
    # both paths' last layer, after the timed replays
    for fn in (front_prod, front_dp, up_prod, up_dp):
        fn()
    torch.cuda.synchronize()
    diff = max(
        (outs["logits"].float() - logits.float()).abs().max().item(),
        (outs["latent"].float() - latent.float()).abs().max().item(),
        (outs["routed"].float() - routed.float()).abs().max().item(),
    )
    print(
        f"{rows:5d} | {t[0]:9.1f}u {t[1]:10.1f}u {t[0] / t[1]:5.2f} "
        f"{front_bytes / t[1] / 1e6:5.1f} | {t[2]:7.1f}u {t[3]:7.1f}u "
        f"{t[2] / t[3]:5.2f} {up_bytes / t[3] / 1e6:5.1f} | {diff:.3g}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rows", default="8,16,32,64,96,120,128,144,160,176,192,256,320,512"
    )
    parser.add_argument("--group-rows", type=int, default=None, help="64 or 80")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    from aiter.tuned_gemm import tgemm

    from atom.models.kimi_k3.mono.k2_dp import K2DpKernels

    kernels = K2DpKernels(args.group_rows)

    def weights(rows, cols):
        return [
            (torch.randn(rows, cols, device="cuda") * cols**-0.5).to(BF16)
            for _ in range(args.layers)
        ]

    routers, downs, ups = (
        weights(EXPERTS, HIDDEN),
        weights(LATENT, HIDDEN),
        weights(HIDDEN, LATENT),
    )
    front_bytes = (EXPERTS + LATENT) * HIDDEN * 2
    up_bytes = HIDDEN * LATENT * 2
    print(
        f"{'rows':>5} | {'front prod':>10} {'front K2-DP':>11} {'x':>5} {'TB/s':>5} "
        f"| {'up prod':>8} {'up K2-DP':>8} {'x':>5} {'TB/s':>5} | max |diff|"
    )
    for rows in (int(r) for r in args.rows.split(",")):
        _measure(rows, args, tgemm, kernels, routers, downs, ups, front_bytes, up_bytes)


if __name__ == "__main__":
    main()
