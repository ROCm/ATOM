# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 D chain (``d_chain_gfx1250``) on one GPU: the streaming FP8 engine
alone -- the KDA layer's o_proj (7168 x 12288) or its in_proj (49152 x 7168)
-- against the production pair it replaces (ATOM's per_1x128 E8M0 activation
quant, then AITER's preshuffled FP8 block-scale GEMM) on the same quantized
rows: its output against an fp64 product of the dequantized operands and
against the production GEMM's bytes, then both launches' time (a CUDA graph
of launches over ``--layers`` weight sets).

    python3 tools/kimi_k3_d_chain_check.py --rows 7,14,28 --shapes 16:16:3,32:8:4
    python3 tools/kimi_k3_d_chain_check.py --proj in --prod-rows 49408 --rows 7,14,28 \\
        --shapes 16:8:3:256:4,32:8:3:256:4:2
"""

import argparse

import torch

HIDDEN, PROJ = 7168, 12288


def _ulps(got, want):
    steps = (got.view(torch.int16).int() - want.view(torch.int16).int()).abs()
    rel = (got.float() - want.float()).abs().max().item() / max(
        want.float().abs().max().item(), 1e-30
    )
    return int(steps.max().item()), rel


def _timed(fns, iters):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for fn in fns:
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * len(fns))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="7,14")
    parser.add_argument(
        "--proj",
        default="o",
        help="o: the o_proj (7168 x 12288); in: the KDA in_proj (49152 x 7168)",
    )
    parser.add_argument(
        "--shapes",
        default="16:16:3",
        help="rows_max:ki_blocks:ring[:ctas[:item_groups[:tok_ring]]], comma list (in_proj: e.g."
        " 16:8:3:256:4, 32:8:3:256:4:2)",
    )
    parser.add_argument(
        "--prod-rows",
        type=int,
        default=0,
        help="the production GEMM's output rows when it merges more linears than the kernel"
        " computes (the KDA in_proj: 49408); the kernel's rows are its first ones",
    )
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument(
        "--same-set",
        action="store_true",
        help="time --layers launches of one weight set",
    )
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    from aiter import QuantType, dtypes
    from aiter.ops.quant import per_group_quant_hip
    from aiter.ops.shuffle import shuffle_weight

    from atom.model_ops.linear import gemm_a8w8_blockscale_bpreshuffle
    from atom.models.kimi_k3.mono.kernels.stages import d_chain_gfx1250 as dc
    from atom.mono.runtime.compile import compile_kernels, launcher_resources
    from atom.quantization.quark.utils import quant_weight_online

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, device=dev) * scale).to(dtype)

    HIDDEN, PROJ = (7168, 12288) if args.proj == "o" else (dc.IN_PROJ, 7168)
    W_ROWS = args.prod_rows or HIDDEN

    layers = []
    for _ in range(args.layers):
        q, s = quant_weight_online(
            randn(W_ROWS, PROJ, scale=0.01),
            QuantType.per_1x128,
            dtypes.fp8,
            scale_dtype=dtypes.fp8_e8m0,
        )
        layers.append(
            (shuffle_weight(q, layout=(16, 16)).contiguous(), s.contiguous(), q)
        )
    w_o, w_o_scale, q0 = layers[0]
    block_scale = torch.exp2(w_o_scale.view(torch.uint8).float() - 127.0)
    w_ref = q0.float() * block_scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    layers = [(w, s, None) for w, s, _ in layers]
    if args.same_set:
        layers = [layers[0]] * len(layers)
    del q0
    core = randn(48, PROJ)

    shapes = [tuple(int(v) for v in text.split(":")) for text in args.shapes.split(",")]

    def build(shape):
        if args.proj == "o" and len(shape) == 3:
            return dc.build_oproj(*shape[:3])
        ctas = shape[3] if len(shape) > 3 else 256
        groups = shape[4] if len(shape) > 4 else 2
        tok_ring = (shape[5] or None) if len(shape) > 5 else None
        return dc.build_fp8(
            HIDDEN, PROJ, ctas, *shape[:3], item_groups=groups, tok_ring=tok_ring
        )

    kernels = {shape: build(shape) for shape in shapes}
    compile_kernels([(k.launcher, k.abi) for k in kernels.values()])
    for kernel in kernels.values():
        for resource in launcher_resources(kernel.launcher):
            print(f"{kernel.name}: {resource}", flush=True)

    ok = True
    for rows in [int(r) for r in args.rows.split(",")]:
        xq, xs = per_group_quant_hip(
            core[:rows],
            quant_dtype=dtypes.fp8,
            group_size=128,
            transpose_scale=True,
            scale_type=dtypes.fp8_e8m0,
        )
        xq, xs = xq.contiguous(), xs.contiguous()
        codes = xs.view(torch.uint8)
        if rows == int(args.rows.split(",")[0]):
            print(
                f"quant: xq {tuple(xq.shape)} {xq.dtype}, xs {tuple(xs.shape)} {xs.dtype}",
                flush=True,
            )
        if tuple(codes.shape) != (rows, PROJ // 128):
            raise SystemExit(
                f"x_scale layout {tuple(codes.shape)}: expected [rows, K / 128]"
            )
        # the kernel gathers 16-row tensors and reads scale words: pad both
        x_buf = torch.zeros(48, PROJ, dtype=torch.uint8, device=dev)
        x_buf[:rows] = xq.view(torch.uint8).view(rows, PROJ)
        s_buf = torch.zeros(48 * (PROJ // 128) + 8, dtype=torch.uint8, device=dev)
        s_buf[: codes.numel()] = codes.flatten()
        # the quant's scales are block-major in memory under a [rows, K / 128] shape
        by_row = codes.flatten().view(PROJ // 128, rows).T
        x_ref = xq.float() * torch.exp2(by_row.float() - 127.0).repeat_interleave(
            128, 1
        )
        want = (x_ref @ w_ref.T).to(torch.bfloat16)[:, :HIDDEN].contiguous()
        prod = gemm_a8w8_blockscale_bpreshuffle(xq, w_o, xs, w_o_scale, torch.bfloat16)[
            :, :HIDDEN
        ].contiguous()
        p_steps, p_rel = _ulps(prod, want)
        for shape, kernel in kernels.items():
            if rows > shape[0]:
                continue
            out = torch.full(
                (48, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev
            )

            def launch(
                w=w_o, s=w_o_scale, out=out, kernel=kernel, rows=rows, x_buf=x_buf, s_buf=s_buf
            ):  # fmt: skip
                kernel.launcher(
                    x_buf.data_ptr(), s_buf.data_ptr(), w.data_ptr(), s.data_ptr(),
                    out.data_ptr(), rows, stream=torch.cuda.current_stream(),
                )  # fmt: skip

            launch()
            torch.cuda.synchronize()
            unwritten = int(torch.isnan(out[:rows].float()).sum())
            steps, rel = _ulps(out[:rows], want)
            same = int((out[:rows].view(torch.int16) == prod.view(torch.int16)).sum())
            good = unwritten == 0 and (same == rows * HIDDEN or rel <= 1e-2)
            if not good:
                # where it differs: by token row, and by 64-column chunk of a CTA's rows
                eq = out[:rows].view(torch.int16) == prod.view(torch.int16)
                per_ctas = HIDDEN // 256 if len(shape) < 4 else HIDDEN // shape[3]
                chunks = (
                    eq.view(rows, -1, 64)
                    .float()
                    .mean((0, 2))
                    .view(-1, per_ctas // 64)
                    .mean(0)
                )
                print(
                    f"  equal by row: {[round(float(v), 2) for v in eq.float().mean(1)]}; by 64-column chunk"
                    f" of a CTA's {per_ctas} rows: {[round(float(v), 2) for v in chunks]}",
                    flush=True,
                )
            ok &= good
            us = _timed(
                [lambda w=w, s=s: launch(w, s) for w, s, _ in layers], args.iters
            )
            print(
                f"{kernel.name} rows {rows:2d}: {'OK' if good else 'BAD'} | vs fp64 {steps} steps"
                f" ({rel:.1e}), unwritten {unwritten} | = production {same}/{rows * HIDDEN}"
                f" | {us:.2f} us ({HIDDEN * PROJ / us / 1e6:.1f} TB/s)",
                flush=True,
            )
        g_us = _timed(
            [
                lambda w=w, s=s, xq=xq, xs=xs: gemm_a8w8_blockscale_bpreshuffle(
                    xq, w, xs, s, torch.bfloat16
                )
                for w, s, _ in layers
            ],
            args.iters,
        )
        q_us = _timed(
            [
                lambda rows=rows: per_group_quant_hip(
                    core[:rows], quant_dtype=dtypes.fp8, group_size=128,
                    transpose_scale=True, scale_type=dtypes.fp8_e8m0,
                )
            ]
            * args.layers,
            args.iters,
        )  # fmt: skip
        print(
            f"production o_proj rows {rows:2d}: vs fp64 {p_steps} steps ({p_rel:.1e}) | GEMM {g_us:.2f} us"
            f" ({HIDDEN * PROJ / g_us / 1e6:.1f} TB/s), activation quant {q_us:.2f} us",
            flush=True,
        )
    print("D-CHAIN-CHECK", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
