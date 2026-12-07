# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Microbenchmark: online per-block FP8 quantization of one MoE layer's weights.

vLLM's ``Fp8PerBlockOnlineMoEMethod.process_weights_after_loading`` quantizes with
``per_block_cast_to_fp8`` (eager torch ops) in a Python loop over experts, two calls
(``w13``, ``w2``) per expert. This times that loop against batched versions over all
experts at once, for the MoE shapes of Qwen3-30B-A3B at each rollout layout, and against a
plain copy of the same bytes (the memory-bound floor). One layer is timed; the model has 48.

Run: python3 fp8_quant_bench.py [--layers 48] [--iters 5]
"""

from __future__ import annotations

import argparse
import time

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8).max)
BLOCK = 128


def _align(x: int, y: int) -> int:
    return (x + y - 1) // y * y


def vllm_per_block_cast(x: torch.Tensor, block=(BLOCK, BLOCK)):
    """``vllm.utils.deep_gemm.per_block_cast_to_fp8``, unchanged."""
    m, n = x.shape
    bm, bn = block
    xp = torch.zeros((_align(m, bm), _align(n, bn)), dtype=x.dtype, device=x.device)
    xp[:m, :n] = x
    xv = xp.view(-1, bm, xp.size(1) // bn, bn)
    amax = xv.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = amax / FP8_MAX
    xs = (xv * (1.0 / sf)).to(FP8)
    return xs.view_as(xp)[:m, :n].contiguous(), sf.view(xv.size(0), xv.size(2))


def loop_quant(w: torch.Tensor):
    """The vLLM loop: one eager call per expert."""
    e, m, n = w.shape
    q = torch.empty_like(w, dtype=FP8)
    s = torch.empty(
        e,
        _align(m, BLOCK) // BLOCK,
        _align(n, BLOCK) // BLOCK,
        dtype=torch.float32,
        device=w.device,
    )
    for i in range(e):
        q[i], s[i] = vllm_per_block_cast(w[i])
    return q, s


def batched_quant(w: torch.Tensor):
    """The same numbers for every expert at once (shapes are multiples of the block)."""
    e, m, n = w.shape
    xv = w.view(e, m // BLOCK, BLOCK, n // BLOCK, BLOCK)
    amax = xv.abs().float().amax(dim=(2, 4), keepdim=True).clamp(1e-4)
    sf = amax / FP8_MAX
    q = (xv * (1.0 / sf)).to(FP8).view(e, m, n)
    return q, sf.view(e, m // BLOCK, n // BLOCK)


# (name, experts per rank, w13 rows, w2 cols); hidden 2048, 128 experts, 48 layers.
# Intermediate shards are padded up to the block, as vLLM does for per-block FP8.
LAYOUTS = [
    ("TP8 EP8", 16, 2 * 768, 768),
    ("TP4 EP4", 32, 2 * 768, 768),
    ("TP2 EP2", 64, 2 * 768, 768),
    ("TP1", 128, 2 * 768, 768),
    ("TP2 no EP", 128, 2 * 384, 384),
    ("TP4 no EP", 128, 2 * 256, 256),  # 192 -> 256
    ("TP8 no EP", 128, 2 * 128, 128),  # 96 -> 128
]
HIDDEN = 2048


def timeit(fn, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(0), "fp8 max", FP8_MAX)
    try:
        compiled = torch.compile(batched_quant)
    except Exception:  # noqa: BLE001  # pragma: no cover
        compiled = None
    hdr = (
        f"{'layout':10} {'experts':>7} {'GB/layer':>9} | per layer ms: {'loop':>8} "
        f"{'batched':>8} {'compiled':>9} {'copy':>7} | x{args.layers} s: {'loop':>7} "
        f"{'batched':>8} {'compiled':>9} | equal"
    )
    print(hdr)
    for name, e, w13_rows, w2_cols in LAYOUTS:
        w13 = torch.randn(e, w13_rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        w2 = torch.randn(e, HIDDEN, w2_cols, dtype=torch.bfloat16, device=dev)
        nbytes = w13.numel() * 2 + w2.numel() * 2
        sink = torch.empty_like(w13), torch.empty_like(w2)

        def run(f, w13=w13, w2=w2):
            return lambda: (f(w13), f(w2))

        t_loop = timeit(run(loop_quant), args.iters)
        t_bat = timeit(run(batched_quant), args.iters)
        t_cmp = timeit(run(compiled), args.iters) if compiled else float("nan")
        t_copy = timeit(
            lambda sink=sink, w13=w13, w2=w2: (sink[0].copy_(w13), sink[1].copy_(w2)),
            args.iters,
        )
        a, b = loop_quant(w13), batched_quant(w13)
        eq = bool(torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8))) and bool(
            torch.equal(a[1], b[1])
        )
        L = args.layers
        print(
            f"{name:10} {e:7d} {nbytes / 1e9:9.2f} | {'':>14}{t_loop * 1e3:8.1f} "
            f"{t_bat * 1e3:8.1f} {t_cmp * 1e3:9.1f} {t_copy * 1e3:7.1f} | "
            f"{'':>10}{t_loop * L:7.2f} {t_bat * L:8.2f} {t_cmp * L:9.2f} | {eq}"
        )
        del w13, w2, sink
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
