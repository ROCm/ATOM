# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 D (DP attention at TP 1) dense FP8 GEMMs at the decode widths of a
DP rank, each alone on one GPU: ATOM's per_1x128 path (the E8M0 activation
quant, then AITER's preshuffled block-scale GEMM), random weights quantized
as ATOM's online quant leaves them. Prints the GEMM's time and weight stream
rate a width, so a tuned-row gap (a width falling into a slow config) shows.

    python3 tools/kimi_k3_d_gemm_audit.py --rows 7,14,21,28,35
"""

import argparse

import torch

# name: (N, K) of D's FP8 per_1x128 linears at TP 1 (K3: hidden 7168, 96 heads
# of 128, MLA q_lora 1536 / kv_lora 512 + rope 64, 2 shared experts of 3072)
SHAPES = {
    "kda_in_proj (q/k/v/g)": (4 * 12288, 7168),
    "kda_o_proj": (7168, 12288),
    "shared_gate_up": (2 * 6144, 7168),
    "shared_down": (7168, 6144),
    "mla_q_a + kv_a": (1536 + 576, 7168),
    "mla_q_b": (96 * 192, 1536),
    "mla_o_proj": (7168, 96 * 128),
}


def _timed(fn, iters: int) -> float:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(10):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * 10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="7,14,21,28,35")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--only", default="", help="comma-separated shape names")
    args = parser.parse_args()
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(0)

    from aiter import QuantType, dtypes
    from aiter.ops.quant import per_group_quant_hip
    from aiter.ops.shuffle import shuffle_weight

    from atom.model_ops.linear import gemm_a8w8_blockscale_bpreshuffle
    from atom.quantization.quark.utils import quant_weight_online

    rows_list = [int(r) for r in args.rows.split(",")]
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    print(
        f"{'GEMM':24s} {'N':>6s} {'K':>6s} | "
        + " | ".join(f"M={m:<3d}" for m in rows_list)
    )
    for name, (n, k) in SHAPES.items():
        if only and name not in only:
            continue
        # rows zero-padded to 128, as ATOM's online per_1x128 quant pads them
        padded = -(-n // 128) * 128
        w = torch.zeros(padded, k, dtype=torch.bfloat16, device=dev)
        w[:n] = (torch.randn(n, k, generator=gen, device=dev) * 0.01).to(torch.bfloat16)
        q, s = quant_weight_online(
            w, QuantType.per_1x128, dtypes.fp8, scale_dtype=dtypes.fp8_e8m0
        )
        w_q = shuffle_weight(q, layout=(16, 16)).contiguous()
        w_s = s.contiguous()
        del w
        cells = []
        for m in rows_list:
            x = (torch.randn(m, k, generator=gen, device=dev)).to(torch.bfloat16)
            xq, xs = per_group_quant_hip(
                x,
                quant_dtype=dtypes.fp8,
                group_size=128,
                transpose_scale=True,
                scale_type=dtypes.fp8_e8m0,
            )

            def gemm(xq=xq, xs=xs, w_q=w_q, w_s=w_s):
                return gemm_a8w8_blockscale_bpreshuffle(
                    xq, w_q, xs, w_s, torch.bfloat16
                )

            us = _timed(gemm, args.iters)
            cells.append(f"{us:5.2f} us {n * k / us / 1e6:4.1f}")
        print(f"{name:24s} {n:6d} {k:6d} | " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
