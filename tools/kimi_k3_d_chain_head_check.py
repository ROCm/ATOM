# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 D chain head (``d_chain_gfx1250.build_head2``) on one GPU: from the
MoE's combined latent rows to a KDA layer's in_proj in one launch -- the routed
norm, the latent up-projection, the attention AttnRes, its per_1x128 FP8 quant
and the merged in_proj (49408 x 7168) -- against the four production launches
it replaces (K2-DP's norm-up, the AttnRes mix, ATOM's activation quant, AITER's
preshuffled FP8 block-scale GEMM):

* ``normed`` / ``routed`` against the production norm-up's (bytes);
* ``y`` against the production mix's on the kernel's own ``routed`` (BF16
  steps);
* ``xq`` / ``xs`` against the production quant of the kernel's own ``y``
  (bytes);
* ``out`` against the production GEMM on the kernel's own ``xq`` / ``xs``
  (bytes);
* both paths' time, a CUDA graph over ``--layers`` weight sets.

    python3 tools/kimi_k3_d_chain_head_check.py --rows 7,14
    python3 tools/kimi_k3_d_chain_head_check.py --rows-max 32 --u-ring 4 --tok-ring 2 --rows 7,14,28
"""

import argparse
import os

import torch

HIDDEN = 7168


def _ulps(got, want):
    steps = (got.view(torch.int16).int() - want.view(torch.int16).int()).abs()
    rel = (got.float() - want.float()).abs().max().item() / max(
        want.float().abs().max().item(), 1e-30
    )
    return int(steps.max().item()), rel


def _timed(fn, iters, layers):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(layers):
            fn(i)
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="7,14")
    parser.add_argument("--blocks", type=int, default=3, help="AttnRes bank blocks")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stress",
        type=int,
        default=0,
        help="this many more launches, each on fresh rows (the widths in turn): normed, routed,"
        " the quant and the in_proj against production's bits",
    )
    parser.add_argument("--ring", type=int, default=3)
    parser.add_argument(
        "--rows-max",
        type=int,
        default=16,
        help="the build's rows: 16, or 32 (two token tiles)",
    )
    parser.add_argument(
        "--u-ring", type=int, default=5, help="build_head2: the latent up's ring"
    )
    parser.add_argument(
        "--u-tok-ring",
        type=int,
        default=0,
        help="the latent up's rows ring (0: --u-ring)",
    )
    parser.add_argument(
        "--tok-ring",
        type=int,
        default=0,
        help="build_head2: the in_proj's row ring (0: --ring)",
    )
    parser.add_argument(
        "--phases", default="", help="also time these phase sets, e.g. nu,nua"
    )
    parser.add_argument(
        "--profile",
        type=int,
        default=0,
        help="print the phase stamps at this many rows",
    )
    args = parser.parse_args()
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    from aiter import QuantType, dtypes
    from aiter.ops.quant import per_group_quant_hip
    from aiter.ops.shuffle import shuffle_weight

    from atom.model_ops.linear import gemm_a8w8_blockscale_bpreshuffle
    from atom.models.kimi_k3.mono.kernels.stages import attn_res_gfx1250 as ar
    from atom.models.kimi_k3.mono.kernels.stages import d_chain_gfx1250 as dc
    from atom.models.kimi_k3.mono.kernels.stages import d_tail_gfx1250 as dt
    from atom.mono.runtime.compile import compile_kernels, launcher_resources
    from atom.quantization.quark.utils import quant_weight_online

    eps, out_eps = 1e-6, 1e-5
    count = args.blocks
    n = dc.IN_ROWS
    blocks_k = HIDDEN // 128

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, device=dev) * scale).to(dtype)

    sets = []
    for _ in range(args.layers):
        q, s = quant_weight_online(
            randn(n, HIDDEN, scale=0.01),
            QuantType.per_1x128,
            dtypes.fp8,
            scale_dtype=dtypes.fp8_e8m0,
        )
        sets.append((shuffle_weight(q, layout=(16, 16)).contiguous(), s.contiguous()))
        del q
    score_weight = randn(HIDDEN, scale=0.05, dtype=torch.float32)
    out_weight = (1.0 + 0.1 * torch.randn(HIDDEN, generator=gen, device=dev)).to(
        torch.bfloat16
    )

    def scratch(shape, dtype):
        """Zeroed uncached device memory, as the runner gives a step's
        hand-off buffers: rows one CTA writes and another reads in the same
        launch. In cached memory a reader's copy can be the line an earlier
        launch left in its cache."""
        from atom.mono.runtime import uncached

        count = 1
        for size in shape:
            count *= size
        nbytes = count * torch.empty((), dtype=dtype).element_size()
        kind = os.environ.get("K3_D_CHAIN_SCRATCH", "fine")
        if kind == "cached":
            return torch.zeros(shape, dtype=dtype, device=dev)
        make = (
            uncached.fine_grained_bytes if kind == "fine" else uncached.uncached_bytes
        )
        return make(nbytes, dev).view(dtype).view(*shape)

    m, bank = args.rows_max, dt.MAX_BLOCKS
    prefix = randn(m, HIDDEN, scale=0.5)
    blocks = randn(m, bank, HIDDEN, scale=0.5)
    prefix_out = torch.zeros_like(prefix)
    y = scratch((m, HIDDEN), torch.bfloat16)
    xq = scratch((m, HIDDEN), torch.uint8)
    xs = scratch((m * blocks_k + 8,), torch.uint8)
    out = torch.zeros(m, n, dtype=torch.bfloat16, device=dev)
    flags = scratch((dt.FLAG_WORDS + 64,), torch.int32)
    epochs = torch.zeros(256, dtype=torch.int32, device=dev)
    stamps = torch.zeros(256 * dc.WAVES * dc.STAMPS, dtype=torch.int32, device=dev)
    # build_head2: the MoE's combined latent rows, the routed norm, the latent up
    latent_k, norm_eps = 3584, 1e-6
    x_lat = randn(m, latent_k)
    norm_weight = (1.0 + 0.1 * torch.randn(latent_k, generator=gen, device=dev)).to(
        torch.bfloat16
    )
    ups = [randn(HIDDEN, latent_k, scale=0.02) for _ in range(args.layers)]
    normed = scratch((m, latent_k), torch.bfloat16)
    routed = scratch((m, HIDDEN), torch.bfloat16)
    full = "nuai"

    def make(phases=full, profile=False):
        return dc.build_head2(
            count,
            norm_eps,
            eps,
            out_eps,
            phases,
            m,
            args.ring,
            args.u_ring,
            profile,
            args.tok_ring or None,
            args.u_tok_ring or None,
        )

    kernel = make()
    compile_kernels([(kernel.launcher, kernel.abi)])
    for resource in launcher_resources(kernel.launcher):
        print(f"{kernel.name}: {resource}", flush=True)

    def launch(rows, layer=0, part=None):
        w, s = sets[layer]
        (kernel if part is None else part).launcher(
            x_lat.data_ptr(), norm_weight.data_ptr(), ups[layer].data_ptr(),
            normed.data_ptr(), routed.data_ptr(), prefix.data_ptr(), blocks.data_ptr(),
            bank * HIDDEN, score_weight.data_ptr(), out_weight.data_ptr(),
            prefix_out.data_ptr(), y.data_ptr(), xq.data_ptr(), xs.data_ptr(),
            w.data_ptr(), s.data_ptr(), out.data_ptr(), flags.data_ptr(),
            epochs.data_ptr(), stamps.data_ptr(), rows,
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    res = ar.build_attn_res(count, 1, True, eps, out_eps)
    compile_kernels([(res.launcher, res.abi)])
    norm_up = dt.dp.build_dp_norm_up(32, norm_eps)
    compile_kernels([(norm_up.launcher, norm_up.abi)])
    up_flags = torch.zeros(512, dtype=torch.int32, device=dev)
    up_epochs = torch.zeros(512, dtype=torch.int32, device=dev)

    def quant(x):
        return per_group_quant_hip(
            x, quant_dtype=dtypes.fp8, group_size=128, transpose_scale=True,
            scale_type=dtypes.fp8_e8m0,
        )  # fmt: skip

    ok = True
    for rows in [int(r) for r in args.rows.split(",") if int(r) <= m]:
        out.fill_(float("nan"))
        launch(rows)
        torch.cuda.synchronize()
        y2 = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        p2 = torch.zeros_like(y2)
        normed2 = torch.zeros(rows, latent_k, dtype=torch.bfloat16, device=dev)
        routed2 = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        xl = x_lat[:rows].contiguous()

        def up(layer=0, xl=xl, normed2=normed2, routed2=routed2, rows=rows):
            norm_up.launcher(
                xl.data_ptr(), norm_weight.data_ptr(), ups[layer].data_ptr(), normed2.data_ptr(),
                routed2.data_ptr(), up_flags.data_ptr(), up_epochs.data_ptr(), rows,
                stream=torch.cuda.current_stream(),
            )  # fmt: skip

        up()
        torch.cuda.synchronize()
        n_same = int(
            (normed[:rows].view(torch.int16) == normed2.view(torch.int16)).sum()
        )
        r_steps, r_rel = _ulps(routed[:rows], routed2)
        r_same = int(
            (routed[:rows].view(torch.int16) == routed2.view(torch.int16)).sum()
        )
        up_note = (
            f" normed = production {n_same}/{rows * latent_k} | routed vs production up"
            f" {r_steps} steps ({r_rel:.1e}), equal {r_same}/{rows * HIDDEN} |"
        )
        ok &= n_same == rows * latent_k and r_rel < 2e-2
        # the mix's addend: the kernel's own latent up
        ad = routed[:rows].contiguous()
        pfx, blk = prefix[:rows].contiguous(), blocks[:rows].contiguous()

        def mix(pfx=pfx, blk=blk, ad=ad, y2=y2, p2=p2, rows=rows):
            res.launcher(
                blk.data_ptr(), pfx.data_ptr(), ad.data_ptr(), ad.data_ptr(),
                score_weight.data_ptr(), out_weight.data_ptr(), y2.data_ptr(), p2.data_ptr(),
                bank * HIDDEN, rows, stream=torch.cuda.current_stream(),
            )  # fmt: skip

        mix()
        torch.cuda.synchronize()
        y_steps, y_rel = _ulps(y[:rows], y2)
        y_same = int((y[:rows].view(torch.int16) == y2.view(torch.int16)).sum())
        p_steps, _ = _ulps(prefix_out[:rows], p2)
        xq_p, xs_p = quant(y[:rows].contiguous())
        q_same = int(
            (xq[:rows] == xq_p.contiguous().view(torch.uint8).view(rows, HIDDEN)).sum()
        )
        codes = xs_p.contiguous().view(torch.uint8).flatten()
        s_same = int((xs[: codes.numel()] == codes).sum())
        prod = gemm_a8w8_blockscale_bpreshuffle(
            xq_p, sets[0][0], xs_p, sets[0][1], torch.bfloat16
        )
        o_same = int((out[:rows].view(torch.int16) == prod.view(torch.int16)).sum())
        unwritten = int(torch.isnan(out[:rows].float()).sum())
        good = (
            y_rel < 2e-2
            and p_steps <= 1
            and q_same == rows * HIDDEN
            and s_same == codes.numel()
            and o_same == rows * n
            and unwritten == 0
        )
        ok &= good
        us = _timed(
            lambda layer, rows=rows: launch(rows, layer), args.iters, args.layers
        )

        def chain(layer, parts="uaqg", y2=y2, mix=mix, up=up):
            if "u" in parts:
                up(layer)
            if "a" in parts:
                mix()
            if "q" in parts:
                chain.q = quant(y2)
            if "g" in parts:
                gemm_a8w8_blockscale_bpreshuffle(
                    chain.q[0],
                    sets[layer][0],
                    chain.q[1],
                    sets[layer][1],
                    torch.bfloat16,
                )

        chain(0)
        p_us = _timed(chain, args.iters, args.layers)
        a_us = _timed(lambda layer: chain(layer, "a"), args.iters, args.layers)
        q_us = _timed(lambda layer: chain(layer, "q"), args.iters, args.layers)
        g_us = _timed(lambda layer: chain(layer, "g"), args.iters, args.layers)
        u_us = _timed(lambda layer: chain(layer, "u"), args.iters, args.layers)
        print(
            f"rows {rows:2d}: {'OK' if good else 'MISMATCH'} |{up_note} y vs production mix {y_steps} steps"
            f" ({y_rel:.1e}), equal {y_same}/{rows * HIDDEN} | prefix_out {p_steps} | xq = production"
            f" quant {q_same}/{rows * HIDDEN}, xs {s_same}/{codes.numel()} | out = production GEMM"
            f" {o_same}/{rows * n}, unwritten {unwritten} | {us:.2f} us",
            flush=True,
        )
        print(
            f"production chain rows {rows:2d} (norm-up + AttnRes + quant + GEMM,"
            f" 4 launches, {args.layers} weight sets): {p_us:.2f} us | alone:"
            f" norm-up {u_us:.2f} + AttnRes {a_us:.2f} + quant {q_us:.2f} + GEMM {g_us:.2f}"
            f" = {u_us + a_us + q_us + g_us:.2f}",
            flush=True,
        )
    if args.stress:
        widths = [int(r) for r in args.rows.split(",") if int(r) <= m]
        bad = 0
        for i in range(args.stress):
            rows, layer = widths[i % len(widths)], i % args.layers
            x_lat[:rows] = randn(rows, latent_k)
            prefix[:rows] = randn(rows, HIDDEN, scale=0.5)
            out.fill_(float("nan"))
            launch(rows, layer)
            torch.cuda.synchronize()
            normed2 = torch.zeros(rows, latent_k, dtype=torch.bfloat16, device=dev)
            routed2 = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            norm_up.launcher(
                x_lat[:rows].contiguous().data_ptr(), norm_weight.data_ptr(), ups[layer].data_ptr(),
                normed2.data_ptr(), routed2.data_ptr(), up_flags.data_ptr(), up_epochs.data_ptr(),
                rows, stream=torch.cuda.current_stream(),
            )  # fmt: skip
            xq_p, xs_p = quant(y[:rows].contiguous())
            codes = xs_p.contiguous().view(torch.uint8).flatten()
            want = gemm_a8w8_blockscale_bpreshuffle(
                xq_p, sets[layer][0], xs_p, sets[layer][1], torch.bfloat16
            )
            # the AttnRes on what the kernel read: the production mix of its
            # own ``routed``
            y2 = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            p2 = torch.zeros_like(y2)
            ad = routed[:rows].contiguous()
            res.launcher(
                blocks[:rows].contiguous().data_ptr(), prefix[:rows].contiguous().data_ptr(),
                ad.data_ptr(), ad.data_ptr(), score_weight.data_ptr(), out_weight.data_ptr(),
                y2.data_ptr(), p2.data_ptr(), bank * HIDDEN, rows,
                stream=torch.cuda.current_stream(),
            )  # fmt: skip
            torch.cuda.synchronize()
            if (i + 1) % 500 == 0:
                print(f"  stress: {i + 1} launches, {bad} off so far", flush=True)
            fine = (
                _ulps(y[:rows], y2)[1] < 2e-2
                and _ulps(prefix_out[:rows], p2)[0] <= 1
                and bool(
                    (normed[:rows].view(torch.int16) == normed2.view(torch.int16)).all()
                )
                and bool(
                    (routed[:rows].view(torch.int16) == routed2.view(torch.int16)).all()
                )
                and bool(
                    (
                        xq[:rows]
                        == xq_p.contiguous().view(torch.uint8).view(rows, HIDDEN)
                    ).all()
                )
                and bool((xs[: codes.numel()] == codes).all())
                and bool((out[:rows].view(torch.int16) == want.view(torch.int16)).all())
            )
            bad += not fine
        print(
            f"stress: {args.stress} launches on fresh rows ({os.environ.get('K3_D_CHAIN_SCRATCH', 'fine')}"
            f" hand-off memory): {bad} with a byte off production's",
            flush=True,
        )
        ok &= bad == 0
    for phases in [p for p in args.phases.split(",") if p]:
        part = make(phases)
        compile_kernels([(part.launcher, part.abi)])
        for rows in [int(r) for r in args.rows.split(",") if int(r) <= m]:
            launch(rows)
            us = _timed(
                lambda layer, rows=rows, part=part: launch(rows, layer, part),
                args.iters,
                args.layers,
            )
            print(f"{part.name} rows {rows:2d}: {us:.2f} us", flush=True)
    if args.profile:
        names = {
            0: "in_proj entry", 1: "in_proj first item in", 2: "in_proj last pass done",
            3: "in_proj done", 5: "AttnRes pre-work done", 6: "AttnRes has its addend",
            7: "AttnRes scored", 18: "AttnRes mixed", 8: "AttnRes y + quant stored", 9: "flag X out",
            4: "routed norm, flag N out", 10: "latent up weights issued", 11: "latent up saw every N",
            12: "latent up first item in", 13: "latent up loop done", 14: "latent up rows stored",
            19: "in_proj saw every X", 20: "in_proj rows issued, scales staged",
        }  # fmt: skip
        prof = make(full, True)
        compile_kernels([(prof.launcher, prof.abi)])
        rows = args.profile
        for _ in range(8):
            stamps.zero_()
            launch(rows, 0, prof)
            torch.cuda.synchronize()
        st = stamps.cpu().to(torch.int64).view(256, dc.WAVES, dc.STAMPS)[:, 0]
        every = st[st != 0]
        t0 = int(every.min())
        print(f"{prof.name}: phase stamps at {rows} rows, us from the first stamp")
        for i in (4, 10, 11, 12, 13, 14, 5, 6, 7, 18, 8, 9, 0, 19, 20, 1, 2, 3):
            groups = ((names[i], st[:, i]),)
            if i <= 3 or i >= 19:
                groups = (
                    (names[i], st[dc.IN2_RIDERS :, i]),
                    (names[i] + " (+ a rider)", st[: dc.IN2_RIDERS, i]),
                )
            for label, v in groups:
                v = v[v != 0]
                if v.numel() == 0:
                    continue
                rel = ((v - t0) & 0xFFFFFFFF).double() / 100.0
                print(
                    f"  {i:2d} {label:44s} CTAs {v.numel():3d}  min {float(rel.min()):6.2f}  p50"
                    f" {float(rel.median()):6.2f}  max {float(rel.max()):6.2f}",
                    flush=True,
                )
        # the launch's dispatch order: each CTA's first stamp by its index
        first = torch.where(st == 0, torch.iinfo(torch.int64).max, st).min(1).values
        line = []
        for b0 in range(0, 256, 32):
            v = first[b0 : b0 + 32]
            v = v[v != torch.iinfo(torch.int64).max]
            if v.numel():
                rel = ((v - t0) & 0xFFFFFFFF).double() / 100.0
                line.append(
                    f"[{b0}, +32) {float(rel.min()):.2f}..{float(rel.max()):.2f}"
                )
        print("  first stamp by CTA index: " + "  ".join(line), flush=True)
        # the latent up's CTAs in the order they began (stamp 10), ten a line
        began = st[: dc.U_CTAS, 10]
        order = torch.argsort(began)
        rel = ((began[order] - t0) & 0xFFFFFFFF).double() / 100.0
        for at in (0, 10, 20, 100, 204, 214):
            print(
                f"  began #{at:3d}..: "
                + " ".join(
                    f"{int(order[i])}@{float(rel[i]):.2f}" for i in range(at, at + 10)
                ),
                flush=True,
            )
    print("D-HEAD-CHECK", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
