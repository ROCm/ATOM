# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 D tail (``d_tail_gfx1250``) on one GPU: random step inputs and
weights in the layouts D's layer holds -- o_proj per_1x128 FP8 in AITER's
16x16 preshuffle with E8M0 block scales, BF16 router and latent down -- each
phase checked against a torch fp32 reference fed the kernel's own output of
the phase before (o_proj -> AttnRes -> front -> routing), then the launch's
time at each width (a CUDA graph of launches).

    python3 tools/kimi_k3_d_tail_check.py --rows 7,14,21,28,35 --blocks 3
"""

import argparse

import torch

LATENT, EXPERTS, HIDDEN, PROJ, TOPK = 3584, 896, 7168, 12288, 16


def _ulps(got: torch.Tensor, want: torch.Tensor) -> tuple[int, float]:
    """bf16 steps apart at most, and the max |diff| relative to max |want|."""
    steps = (got.view(torch.int16).int() - want.view(torch.int16).int()).abs()
    rel = (got.float() - want.float()).abs().max().item() / max(
        want.float().abs().max().item(), 1e-30
    )
    return int(steps.max().item()), rel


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
    parser.add_argument("--blocks", type=int, default=3, help="AttnRes bank blocks")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--phases",
        default="",
        help="also time builds keeping only these phase sets, e.g. o,oa,oaf",
    )
    parser.add_argument(
        "--shape",
        default="64:5:",
        help="token rows : o_proj FP8 depth : front depth ('' = k2_dp's)",
    )
    parser.add_argument(
        "--prod-front", action="store_true", help="also time K2-DP's front alone"
    )
    parser.add_argument(
        "--prod-oproj",
        action="store_true",
        help="also time the production o_proj (activation quant + FP8 GEMM) alone",
    )
    parser.add_argument(
        "--sweep",
        default="",
        help="shapes to time the o and f phases of, e.g. 48:5:,48:8:4,48:12:5",
    )
    args = parser.parse_args()
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    from aiter import QuantType, dtypes
    from aiter.ops.shuffle import shuffle_weight

    from atom.models.kimi_k3.mono.kernels.stages import d_tail_gfx1250 as dt
    from atom.mono.runtime.compile import compile_kernels, launcher_resources
    from atom.quantization.quark.utils import quant_weight_online

    eps, out_eps = 1e-6, 1e-5
    count = args.blocks

    def shape_of(text):
        """rows:o_depth[p]:f_depth[cN] -- p: paired FP8 slabs, cN: N-task copies"""
        rows, o_depth, f_depth = text.split(":")
        paired = o_depth.endswith("p")
        copies = int(f_depth.split("c")[1]) if "c" in f_depth else 1
        f_depth = f_depth.split("c")[0]
        return dt.DTailShape(
            int(rows),
            int(o_depth.rstrip("p")),
            int(f_depth) if f_depth else None,
            paired,
            copies,
        )

    kernel = dt.build_d_tail(count, eps, out_eps, shape=shape_of(args.shape))
    compile_kernels([(kernel.launcher, kernel.abi)])
    for resource in launcher_resources(kernel.launcher):
        print(f"{kernel.name}: {resource}", flush=True)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, device=dev) * scale).to(dtype)

    q, s = quant_weight_online(
        randn(HIDDEN, PROJ, scale=0.01),
        QuantType.per_1x128,
        dtypes.fp8,
        scale_dtype=dtypes.fp8_e8m0,
    )
    w_o = shuffle_weight(q, layout=(16, 16)).contiguous()
    w_o_scale = s.contiguous()
    block_scale = torch.exp2(s.view(torch.uint8).float() - 127.0)
    w_o_ref = q.float() * block_scale.repeat_interleave(128, 0).repeat_interleave(
        128, 1
    )
    router_w = randn(EXPERTS, HIDDEN, scale=0.02)
    latent_w = randn(LATENT, HIDDEN, scale=0.02)
    score_weight = randn(HIDDEN, scale=0.05, dtype=torch.float32)
    out_weight = (1.0 + 0.1 * torch.randn(HIDDEN, generator=gen, device=dev)).to(
        torch.bfloat16
    )
    bias = randn(EXPERTS, scale=0.01, dtype=torch.float32)

    m = dt.MAX_ROWS
    bank_blocks = dt.MAX_BLOCKS
    core = randn(m, PROJ)
    prefix = randn(m, HIDDEN, scale=0.5)
    blocks = randn(m, bank_blocks, HIDDEN, scale=0.5)
    attn = torch.zeros(m, HIDDEN, dtype=torch.bfloat16, device=dev)
    prefix_out = torch.zeros_like(prefix)
    y = torch.zeros_like(prefix)
    router_logits = torch.zeros(m, EXPERTS, dtype=torch.bfloat16, device=dev)
    latent = torch.zeros(m, LATENT, dtype=torch.bfloat16, device=dev)
    topk_ids = torch.zeros(m, TOPK, dtype=torch.int32, device=dev)
    topk_weights = torch.zeros(m, TOPK, dtype=torch.float32, device=dev)
    valid_rows = torch.zeros(1, dtype=torch.int32, device=dev)
    flags = torch.zeros(dt.FLAG_WORDS, dtype=torch.int32, device=dev)
    epochs = torch.zeros(dt.BLOCKS, dtype=torch.int32, device=dev)

    def launch(rows):
        kernel.launcher(
            core.data_ptr(), w_o.data_ptr(), w_o_scale.data_ptr(), attn.data_ptr(),
            prefix.data_ptr(), blocks.data_ptr(), bank_blocks * HIDDEN,
            score_weight.data_ptr(), out_weight.data_ptr(), prefix_out.data_ptr(),
            y.data_ptr(), router_w.data_ptr(), latent_w.data_ptr(),
            router_logits.data_ptr(), latent.data_ptr(), bias.data_ptr(),
            topk_ids.data_ptr(), topk_weights.data_ptr(), valid_rows.data_ptr(),
            flags.data_ptr(), epochs.data_ptr(), rows, stream=torch.cuda.current_stream(),
        )  # fmt: skip

    ok = True
    kernel_rows = shape_of(args.shape).rows
    for rows in [int(r) for r in args.rows.split(",")]:
        if rows > kernel_rows:
            continue
        valid_rows.fill_(rows)
        launch(rows)
        torch.cuda.synchronize()
        r = slice(0, rows)
        # o_proj: BF16 core rows against the dequantized FP8 weight
        attn_ref = (core[r].float() @ w_o_ref.T).to(torch.bfloat16)
        a_steps, a_rel = _ulps(attn[r], attn_ref)
        # AttnRes on the kernel's attn
        last = prefix[r].float() + attn[r].float()
        p_steps, _ = _ulps(prefix_out[r], last.to(torch.bfloat16))
        cands = [blocks[r, b].float() for b in range(count)] + [last]
        scores = torch.stack(
            [
                (c * score_weight).sum(-1) * torch.rsqrt((c * c).mean(-1) + eps)
                for c in cands
            ],
            -1,
        )
        odds = torch.softmax(scores, -1)
        mixed = sum(odds[:, i : i + 1] * c for i, c in enumerate(cands))
        y_ref = (
            mixed
            * torch.rsqrt((mixed * mixed).mean(-1, keepdim=True) + out_eps)
            * out_weight.float()
        ).to(torch.bfloat16)
        y_steps, y_rel = _ulps(y[r], y_ref)
        # front on the kernel's y
        logits_ref = (y[r].float() @ router_w.float().T).to(torch.bfloat16)
        latent_ref = (y[r].float() @ latent_w.float().T).to(torch.bfloat16)
        l_steps, l_rel = _ulps(router_logits[r], logits_ref)
        d_steps, d_rel = _ulps(latent[r], latent_ref)
        # routing on the kernel's logits: top-16 of sigmoid + bias, renormed
        sig = torch.sigmoid(router_logits[r].float())
        picks = (sig + bias).topk(TOPK, -1).indices
        want_ids = picks.sort(-1).values
        got_ids = topk_ids[r].long().sort(-1).values
        ids_same = int((want_ids == got_ids).all(-1).sum().item())
        want_w = sig.gather(1, picks)
        want_w = want_w / want_w.sum(-1, keepdim=True)
        got_w = topk_weights[r].gather(1, topk_ids[r].long().argsort(-1))
        want_w = want_w.gather(1, picks.argsort(-1))
        w_err = (
            (got_w - want_w).abs().max().item() if ids_same == rows else float("nan")
        )
        good = (
            a_rel < 2e-2
            and p_steps <= 1
            and y_rel < 2e-2
            and l_rel < 2e-2
            and d_rel < 2e-2
            and ids_same == rows
            and w_err < 1e-5
        )
        ok &= good
        us = _timed(lambda rows=rows: launch(rows), args.iters)
        print(
            f"rows {rows:2d}: {'OK' if good else 'MISMATCH'} | attn {a_steps} steps"
            f" ({a_rel:.1e}) | prefix_out {p_steps} | y {y_steps} ({y_rel:.1e}) |"
            f" logits {l_steps} ({l_rel:.1e}) latent {d_steps} ({d_rel:.1e}) |"
            f" ids {ids_same}/{rows} w err {w_err:.1e} | {us:.2f} us",
            flush=True,
        )
    jobs = [(p, shape_of(args.shape)) for p in args.phases.split(",") if p]
    jobs += [(p, shape_of(t)) for t in args.sweep.split(",") if t for p in ("o", "f")]
    for phases, shape in jobs:
        part = dt.build_d_tail(count, eps, out_eps, phases, shape)
        compile_kernels([(part.launcher, part.abi)])
        for rows in [int(r) for r in args.rows.split(",") if int(r) <= shape.rows]:
            valid_rows.fill_(rows)

            def run(rows=rows, part=part):
                part.launcher(
                    core.data_ptr(), w_o.data_ptr(), w_o_scale.data_ptr(),
                    attn.data_ptr(), prefix.data_ptr(), blocks.data_ptr(),
                    bank_blocks * HIDDEN, score_weight.data_ptr(),
                    out_weight.data_ptr(), prefix_out.data_ptr(), y.data_ptr(),
                    router_w.data_ptr(), latent_w.data_ptr(),
                    router_logits.data_ptr(), latent.data_ptr(), bias.data_ptr(),
                    topk_ids.data_ptr(), topk_weights.data_ptr(),
                    valid_rows.data_ptr(), flags.data_ptr(), epochs.data_ptr(),
                    rows,
                    stream=torch.cuda.current_stream(),
                )  # fmt: skip

            us = _timed(run, args.iters)
            mb = {"o": HIDDEN * PROJ, "f": (EXPERTS + LATENT) * HIDDEN * 2}.get(phases)
            rate = f" ({mb / us / 1e6:.1f} TB/s)" if mb else ""
            print(
                f"{part.name} rows {rows:2d}: {us:.2f} us{rate}",
                flush=True,
            )
    if args.prod_oproj:
        # the production o_proj alone: the per_1x128 E8M0 activation quant, then
        # AITER's preshuffled FP8 block-scale GEMM (ATOM's LinearBase path)
        from aiter.ops.quant import per_group_quant_hip

        from atom.model_ops.linear import gemm_a8w8_blockscale_bpreshuffle

        for rows in [int(r) for r in args.rows.split(",")]:
            x = core[:rows]

            def quant(x=x):
                return per_group_quant_hip(
                    x,
                    quant_dtype=dtypes.fp8,
                    group_size=128,
                    transpose_scale=True,
                    scale_type=dtypes.fp8_e8m0,
                )

            xq, xs = quant()

            def gemm(xq=xq, xs=xs):
                return gemm_a8w8_blockscale_bpreshuffle(
                    xq, w_o, xs, w_o_scale, torch.bfloat16
                )

            got = gemm()
            want = (x.float() @ w_o_ref.T).to(torch.bfloat16)
            rel = (got.float() - want.float()).abs().max().item() / max(
                want.float().abs().max().item(), 1e-30
            )
            q_us = _timed(quant, args.iters)
            g_us = _timed(gemm, args.iters)
            mb = HIDDEN * PROJ
            print(
                f"production o_proj rows {rows:2d}: quant {q_us:.2f} us + GEMM"
                f" {g_us:.2f} us ({mb / g_us / 1e6:.1f} TB/s); vs bf16 ref {rel:.1e}",
                flush=True,
            )
    if args.prod_front:
        # the production front (K2-DP's own launch) on the same rows, alone
        front = dt.dp.build_dp_front()
        compile_kernels([(front.launcher, front.abi)])
        for rows in [int(r) for r in args.rows.split(",")]:

            def run_front(rows=rows):
                front.launcher(
                    y.data_ptr(), router_w.data_ptr(), latent_w.data_ptr(),
                    router_logits.data_ptr(), latent.data_ptr(), rows,
                    stream=torch.cuda.current_stream(),
                )  # fmt: skip

            us = _timed(run_front, args.iters)
            mb = (EXPERTS + LATENT) * HIDDEN * 2
            print(
                f"{front.name} rows {rows:2d}: {us:.2f} us ({mb / us / 1e6:.1f} TB/s)",
                flush=True,
            )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
