# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 D chain tail (``d_chain_gfx1250.build_tail2``) on one GPU: a KDA
layer's o_proj, the MLP AttnRes, K2-DP's front (router + latent down) and the
routing in one launch. Random step inputs and weights in the layouts D's layer
holds -- o_proj per_1x128 FP8 in AITER's 16x16 preshuffle with E8M0 block
scales, BF16 router and latent down. ``attn`` is checked against the
production GEMM's bytes; each later phase against a torch fp32 reference fed
the kernel's own output of the phase before; then the launch's time at each
width, a CUDA graph over ``--layers`` weight sets, and (``--prod-chain``) the
five production launches it replaces, timed the same way.

    python3 tools/kimi_k3_d_chain_tail_check.py --rows 7,14 --prod-chain
    python3 tools/kimi_k3_d_chain_tail_check.py --o-shape 32:8:4 --f-ring 2 --r-ring 3 --rows 7,14,28
"""

import argparse
import os

import torch

LATENT, EXPERTS, HIDDEN, PROJ, TOPK = 3584, 896, 7168, 12288, 16


def _ulps(got: torch.Tensor, want: torch.Tensor) -> tuple[int, float]:
    """bf16 steps apart at most, and the max |diff| relative to max |want|."""
    steps = (got.view(torch.int16).int() - want.view(torch.int16).int()).abs()
    rel = (got.float() - want.float()).abs().max().item() / max(
        want.float().abs().max().item(), 1e-30
    )
    return int(steps.max().item()), rel


def _timed(fn, iters: int, layers: int = 0) -> float:
    """us a call: a graph of ``fn(layer)`` over ``layers`` weight sets (each
    layer of a step reads its own weights, cold), or of 10 ``fn()``."""
    calls = layers or 10
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(calls):
            if layers:
                fn(i)
            else:
                fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * calls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="7,14")
    parser.add_argument(
        "--o-shape",
        default="16:8:6",
        help="the o_proj: rows_max:ki_blocks:ring[:tok_ring]",
    )
    parser.add_argument(
        "--f-ring", type=int, default=3, help="build_tail2: the front's ring"
    )
    parser.add_argument(
        "--r-ring", type=int, default=4, help="build_tail2: the router CTAs' ring"
    )
    parser.add_argument(
        "--f-item-k",
        type=int,
        default=1024,
        help="build_tail2: K columns an item of the latent groups",
    )
    parser.add_argument(
        "--r-item-k",
        type=int,
        default=1024,
        help="build_tail2: K columns an item of the router",
    )
    parser.add_argument(
        "--f-tok-ring",
        type=int,
        default=0,
        help="the latent groups' rows ring (0: --f-ring)",
    )
    parser.add_argument(
        "--r-tok-ring", type=int, default=0, help="the router's rows ring (0: --r-ring)"
    )
    parser.add_argument(
        "--prod-chain",
        action="store_true",
        help="also time the production launches it replaces, one after another in one graph:"
        " activation quant, FP8 GEMM, the AttnRes mix, K2-DP's front, biased_grouped_topk",
    )
    parser.add_argument(
        "--profile",
        type=int,
        default=0,
        help="build_tail2: print the phase stamps at this many rows",
    )
    parser.add_argument("--blocks", type=int, default=3, help="AttnRes bank blocks")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--layers", type=int, default=8, help="weight sets a timing graph cycles"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stress",
        type=int,
        default=0,
        help="this many more launches, each on fresh core rows (the widths in turn): the quant,"
        " attn and the routing against production's bits. What a launch reads of another"
        " CTA's writes is not the launch before's only if its inputs change",
    )
    parser.add_argument(
        "--phases",
        default="",
        help="also time builds keeping only these phase sets, e.g. o,oa,oaf",
    )
    parser.add_argument(
        "--stress-profile",
        action="store_true",
        help="the stress on the profile build: each wave's stamps of a CTA whose rows came out"
        " wrong",
    )
    parser.add_argument(
        "--stress-phases",
        default="",
        help="the stress on a build keeping only these phases (e.g. qo, qoa): which stage a"
        " fault needs",
    )
    args = parser.parse_args()
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    from aiter import QuantType, dtypes
    from aiter.ops.quant import per_group_quant_hip
    from aiter.ops.shuffle import shuffle_weight

    from atom.model_ops.linear import gemm_a8w8_blockscale_bpreshuffle
    from atom.models.kimi_k3.mono.kernels.stages import d_chain_gfx1250 as dc
    from atom.models.kimi_k3.mono.kernels.stages import d_tail_gfx1250 as dt
    from atom.mono.runtime.compile import compile_kernels, launcher_resources
    from atom.quantization.quark.utils import quant_weight_online

    eps, out_eps = 1e-6, 1e-5
    count = args.blocks

    o_shape = tuple(int(v) for v in args.o_shape.split(":"))

    def make(phases="qoafr"):
        return dc.build_tail2(
            count,
            eps,
            out_eps,
            phases,
            o_shape,
            args.f_ring,
            r_ring=args.r_ring,
            f_tok_ring=args.f_tok_ring or None,
            r_tok_ring=args.r_tok_ring or None,
            f_item_k=args.f_item_k,
            r_item_k=args.r_item_k,
        )

    kernel = make()
    compile_kernels([(kernel.launcher, kernel.abi)])
    for resource in launcher_resources(kernel.launcher):
        print(f"{kernel.name}: {resource}", flush=True)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, device=dev) * scale).to(dtype)

    def o_weight():
        q, s = quant_weight_online(
            randn(HIDDEN, PROJ, scale=0.01),
            QuantType.per_1x128,
            dtypes.fp8,
            scale_dtype=dtypes.fp8_e8m0,
        )
        return q, s, shuffle_weight(q, layout=(16, 16)).contiguous(), s.contiguous()

    _, _, w_o, w_o_scale = o_weight()
    router_w = randn(EXPERTS, HIDDEN, scale=0.02)
    latent_w = randn(LATENT, HIDDEN, scale=0.02)
    # the timing graphs' weight sets: set 0 is the checked one
    sets = [(w_o, w_o_scale, router_w, latent_w)]
    for _ in range(args.layers - 1):
        _, _, wq, ws = o_weight()
        sets.append(
            (
                wq,
                ws,
                randn(EXPERTS, HIDDEN, scale=0.02),
                randn(LATENT, HIDDEN, scale=0.02),
            )
        )
    score_weight = randn(HIDDEN, scale=0.05, dtype=torch.float32)
    out_weight = (1.0 + 0.1 * torch.randn(HIDDEN, generator=gen, device=dev)).to(
        torch.bfloat16
    )
    bias = randn(EXPERTS, scale=0.01, dtype=torch.float32)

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

    m = dt.MAX_ROWS
    bank_blocks = dt.MAX_BLOCKS
    core = randn(m, PROJ).contiguous()
    prefix = randn(m, HIDDEN, scale=0.5)
    blocks = randn(m, bank_blocks, HIDDEN, scale=0.5)
    attn = scratch((m, HIDDEN), torch.bfloat16)
    prefix_out = torch.zeros_like(prefix)
    y = scratch((m, HIDDEN), torch.bfloat16)
    router_logits = scratch((m, EXPERTS), torch.bfloat16)
    latent = torch.zeros(m, LATENT, dtype=torch.bfloat16, device=dev)
    topk_ids = torch.zeros(m, TOPK, dtype=torch.int32, device=dev)
    topk_weights = torch.zeros(m, TOPK, dtype=torch.float32, device=dev)
    valid_rows = torch.zeros(1, dtype=torch.int32, device=dev)
    flags = scratch((dc.FLAG_WORDS,), torch.int32)
    epochs = torch.zeros(dt.BLOCKS, dtype=torch.int32, device=dev)

    x_buf = scratch((m, PROJ), torch.uint8)
    s_buf = scratch((m * (PROJ // 128) + 8,), torch.uint8)

    def set_rows(rows):
        """The step's width; the production quant of its core rows (ATOM's
        per_1x128 E8M0 activation quant), for the comparison."""
        valid_rows.fill_(rows)
        return per_group_quant_hip(
            core[:rows],
            quant_dtype=dtypes.fp8,
            group_size=128,
            transpose_scale=True,
            scale_type=dtypes.fp8_e8m0,
        )

    stamps = torch.zeros(256 * dc.WAVES * dc.STAMPS, dtype=torch.int32, device=dev)

    def launch(rows, layer=0, router=None, gains=None, build=None):
        wq, ws, wr, wl = sets[layer]
        wr = wr if router is None else router
        gains = bias if gains is None else gains
        (build or kernel).launcher(
            core.data_ptr(), x_buf.data_ptr(), s_buf.data_ptr(), wq.data_ptr(), ws.data_ptr(),
            attn.data_ptr(),
            prefix.data_ptr(), blocks.data_ptr(), bank_blocks * HIDDEN,
            score_weight.data_ptr(), out_weight.data_ptr(), prefix_out.data_ptr(),
            y.data_ptr(), wr.data_ptr(), wl.data_ptr(),
            router_logits.data_ptr(), latent.data_ptr(), gains.data_ptr(),
            topk_ids.data_ptr(), topk_weights.data_ptr(), valid_rows.data_ptr(),
            flags.data_ptr(), epochs.data_ptr(), stamps.data_ptr(), rows,
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    from aiter import biased_grouped_topk

    def routing_matches(rows, gains, valid):
        """Whether the launch's picks and weights are AITER's
        ``biased_grouped_topk`` of the launch's own logits, bit for bit and in
        pick order (``valid`` rows; the rest pad rows)."""
        logits = router_logits[:rows].contiguous()
        want_ids = torch.zeros(rows, TOPK, dtype=torch.int32, device=dev)
        want_w = torch.zeros(rows, TOPK, dtype=torch.float32, device=dev)
        count = torch.tensor([valid], dtype=torch.int32, device=dev)
        biased_grouped_topk(logits, gains, want_w, want_ids, 1, 1, True, 1.0, count)
        torch.cuda.synchronize()
        ids_same = int((topk_ids[:rows] == want_ids).sum())
        w_same = int(
            (topk_weights[:rows].view(torch.int32) == want_w.view(torch.int32)).sum()
        )
        return ids_same, w_same, rows * TOPK

    ok = True
    kernel_rows = o_shape[0]
    for rows in [int(r) for r in args.rows.split(",")]:
        if rows > kernel_rows:
            continue
        xq, xs = set_rows(rows)
        launch(rows)
        torch.cuda.synchronize()
        r = slice(0, rows)
        # the core rows' quant: the production quant's bytes
        q_same = int(
            (x_buf[r] == xq.contiguous().view(torch.uint8).view(rows, PROJ)).sum()
        )
        codes = xs.contiguous().view(torch.uint8).flatten()
        s_same = int((s_buf[: codes.numel()] == codes).sum())
        # o_proj: the production GEMM on the production quant's rows
        attn_ref = gemm_a8w8_blockscale_bpreshuffle(
            xq, w_o, xs, w_o_scale, torch.bfloat16
        )
        a_same = int((attn[r].view(torch.int16) == attn_ref.view(torch.int16)).sum())
        _, a_rel = _ulps(attn[r], attn_ref)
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
            q_same == rows * PROJ
            and s_same == codes.numel()
            and a_rel < 2e-2
            and p_steps <= 1
            and y_rel < 2e-2
            and l_rel < 2e-2
            and d_rel < 2e-2
            and ids_same == rows
            and w_err < 1e-5
        )
        ok &= good
        # the routing against AITER's on the same logits: the step as it is,
        # then tied scores inside the survivors (router rows equal eight at a
        # time, no bias), every score tied (one router row, no bias), and pad
        # rows (the device's valid-row count below the step's)
        notes = []
        t_ids, t_w, t_all = routing_matches(rows, bias, rows)
        notes.append(f"{t_ids}+{t_w}/{2 * t_all}")
        route_ok = t_ids == t_all and t_w == t_all
        no_bias = torch.zeros_like(bias)
        eights = router_w.view(EXPERTS // 8, 8, HIDDEN)[:, :1].expand(-1, 8, -1)
        scenarios = (
            ("ties", eights.reshape(EXPERTS, HIDDEN).contiguous(), no_bias, rows),
            ("all tied", router_w[:1].expand(EXPERTS, -1).contiguous(), no_bias, rows),
            ("pad rows", None, bias, max(rows - 2, 0)),
        )
        for label, router, gains, valid in scenarios:
            valid_rows.fill_(valid)
            launch(rows, 0, router, gains)
            torch.cuda.synchronize()
            t_ids, t_w, t_all = routing_matches(rows, gains, valid)
            notes.append(f"{label} {t_ids}+{t_w}/{2 * t_all}")
            route_ok &= t_ids == t_all and t_w == t_all
        valid_rows.fill_(rows)
        launch(rows)
        torch.cuda.synchronize()
        good &= route_ok
        ok &= good
        us = _timed(
            lambda layer, rows=rows: launch(rows, layer), args.iters, args.layers
        )
        print(
            f"rows {rows:2d}: {'OK' if good else 'MISMATCH'} | routing = AITER's (ids + weight bits):"
            f" {', '.join(notes)}",
            flush=True,
        )
        print(
            f"rows {rows:2d}: {'OK' if good else 'MISMATCH'} | xq = production quant"
            f" {q_same}/{rows * PROJ}, xs {s_same}/{codes.numel()} | attn = production"
            f" {a_same}/{rows * HIDDEN} | prefix_out {p_steps} | y {y_steps} ({y_rel:.1e}) |"
            f" logits {l_steps} ({l_rel:.1e}) latent {d_steps} ({d_rel:.1e}) |"
            f" ids {ids_same}/{rows} w err {w_err:.1e} | {us:.2f} us",
            flush=True,
        )
    if args.stress:
        widths = [int(r) for r in args.rows.split(",") if int(r) <= kernel_rows]
        stressed = None
        if args.stress_phases:
            stressed = make(args.stress_phases)
            compile_kernels([(stressed.launcher, stressed.abi)])
        if args.stress_profile:
            stressed = dc.build_tail2(
                count, eps, out_eps, "qoafr", o_shape, args.f_ring, profile=True,
                r_ring=args.r_ring, f_tok_ring=args.f_tok_ring or None,
                r_tok_ring=args.r_tok_ring or None, f_item_k=args.f_item_k,
                r_item_k=args.r_item_k,
            )  # fmt: skip
            compile_kernels([(stressed.launcher, stressed.abi)])
        routes = "r" in (args.stress_phases or "qoafr")
        bad = 0
        tally, shown = {}, []
        for i in range(args.stress):
            rows, layer = widths[i % len(widths)], i % args.layers
            core[:rows] = randn(rows, PROJ)
            prefix[:rows] = randn(rows, HIDDEN, scale=0.5)
            xq, xs = set_rows(rows)
            before = (x_buf.clone(), s_buf.clone(), attn.clone())
            stamps.zero_()
            launch(rows, layer, build=stressed)
            torch.cuda.synchronize()
            codes = xs.contiguous().view(torch.uint8).flatten()
            want = gemm_a8w8_blockscale_bpreshuffle(
                xq, sets[layer][0], xs, sets[layer][1], torch.bfloat16
            )
            t_ids, t_w, t_all = (
                routing_matches(rows, bias, rows) if routes else (0, 0, 0)
            )
            parts = {
                "xq": bool(
                    (
                        x_buf[:rows]
                        == xq.contiguous().view(torch.uint8).view(rows, PROJ)
                    ).all()
                ),
                "xs": bool((s_buf[: codes.numel()] == codes).all()),
                "attn": bool(
                    (attn[:rows].view(torch.int16) == want.view(torch.int16)).all()
                ),
                "routing": t_ids == t_all and t_w == t_all,
            }
            if stressed is None:
                # the hand-offs past ``attn``, each on what the kernel read:
                # the AttnRes on its ``attn``, the front on its ``y``
                r = slice(0, rows)
                last = prefix[r].float() + attn[r].float()
                cands = [blocks[r, b].float() for b in range(count)] + [last]
                scores = torch.stack(
                    [
                        (c * score_weight).sum(-1) * torch.rsqrt((c * c).mean(-1) + eps)
                        for c in cands
                    ],
                    -1,
                )
                odds = torch.softmax(scores, -1)
                mixed = sum(odds[:, j : j + 1] * c for j, c in enumerate(cands))
                y_ref = (
                    mixed
                    * torch.rsqrt((mixed * mixed).mean(-1, keepdim=True) + out_eps)
                    * out_weight.float()
                ).to(torch.bfloat16)
                wr, wl = sets[layer][2], sets[layer][3]
                parts["y"] = _ulps(y[r], y_ref)[1] < 2e-2
                parts["logits"] = (
                    _ulps(
                        router_logits[r],
                        (y[r].float() @ wr.float().T).to(torch.bfloat16),
                    )[1]
                    < 2e-2
                )
                parts["latent"] = (
                    _ulps(latent[r], (y[r].float() @ wl.float().T).to(torch.bfloat16))[
                        1
                    ]
                    < 2e-2
                )
            if (i + 1) % 500 == 0:
                print(f"  stress: {i + 1} launches, {bad} off so far", flush=True)
            for name, fine in parts.items():
                if not fine:
                    tally[(rows, name)] = tally.get((rows, name), 0) + 1
                    if name == "attn" and len(shown) < (
                        90 if args.stress_profile else 24
                    ):
                        got = attn[:rows].view(torch.int16)
                        off = got != want.view(torch.int16)
                        x_old, s_old, a_old = before
                        # what the cells off would be had the o_proj read the
                        # rows / the codes as the launch found them
                        old_rows = gemm_a8w8_blockscale_bpreshuffle(
                            x_old[:rows].clone().view(xq.dtype).view(xq.shape),
                            sets[layer][0],
                            xs,
                            sets[layer][1],
                            torch.bfloat16,
                        ).view(torch.int16)
                        old_codes = gemm_a8w8_blockscale_bpreshuffle(
                            xq,
                            sets[layer][0],
                            s_old[: codes.numel()]
                            .clone()
                            .view(xs.dtype)
                            .view(xs.contiguous().shape),
                            sets[layer][1],
                            torch.bfloat16,
                        ).view(torch.int16)
                        rel = (attn[:rows].float() - want.float()).abs() / (
                            want.float().abs() + 1e-3
                        )
                        shown.append(
                            f"launch {i} rows {rows} (after {widths[(i - 1) % len(widths)]}):"
                            f" {int(off.sum())} off; sentinel {int((got[off] == 0x7FFF).sum())},"
                            f" = before the launch {int((got[off] == a_old[:rows].view(torch.int16)[off]).sum())},"
                            f" = on old rows {int((got[off] == old_rows[off]).sum())},"
                            f" = on old codes {int((got[off] == old_codes[off]).sum())};"
                            f" rel err median {float(rel[off].median()):.3f} max {float(rel[off].max()):.2f}"
                        )
                        st = stamps.cpu().to(torch.int64).view(256, dc.WAVES, dc.STAMPS)
                        t0 = (
                            int(st[:224, :, 0][st[:224, :, 0] != 0].min())
                            if args.stress_profile
                            else 0
                        )

                        def us(v, t0=t0):
                            return (
                                "-"
                                if int(v) == 0
                                else f"{((int(v) - t0) & 0xFFFFFFFF) / 100.0:.2f}"
                            )

                        if args.stress_profile:
                            tok = st[224 : 224 + rows, 0]
                            shown.append(
                                "    token CTAs (wave 0), us from the first o_proj entry: Q out"
                                f" {us(tok[:, 4].min())}..{us(tok[:, 4].max())}, attn read"
                                f" {us(tok[:, 7].min())}..{us(tok[:, 7].max())}, X out"
                                f" {us(tok[:, 9].min())}..{us(tok[:, 9].max())}"
                            )
                        for cta in sorted(
                            set((off.any(0).nonzero().flatten() // 32).tolist())
                        )[:6]:
                            cell = off[:, cta * 32 : cta * 32 + 32]
                            shown.append(
                                f"    CTA {cta}: tokens {cell.any(1).nonzero().flatten().tolist()},"
                                f" {int(cell.sum())} cells, by 16-column group"
                                f" {[int(cell[:, :16].sum()), int(cell[:, 16:].sum())]}"
                            )
                            if args.stress_profile:
                                for label, i in (
                                    ("loop done", 2),
                                    ("sums stored", 22),
                                    ("past the barrier", 23),
                                    ("rows stored", 3),
                                    ("front weights issued", 10),
                                    ("X flags seen", 11),
                                    ("front item 0 in", 12),
                                ):
                                    shown.append(
                                        f"      {label:21s} by wave: "
                                        + " ".join(
                                            us(st[cta, w, i]) for w in range(dc.WAVES)
                                        )
                                    )
            bad += not all(parts.values())
        print(
            f"stress{' ' + args.stress_phases if args.stress_phases else ''}: {args.stress} launches"
            f" on fresh rows ({os.environ.get('K3_D_CHAIN_SCRATCH', 'fine')}"
            f" hand-off memory): {bad} with a byte off production's"
            + (f"; by (rows, stage): {sorted(tally.items())}" if tally else ""),
            flush=True,
        )
        for line in shown:
            print("  " + line, flush=True)
        ok &= bad == 0
    for phases in [p for p in args.phases.split(",") if p]:
        part = make(phases)
        compile_kernels([(part.launcher, part.abi)])
        for rows in [int(r) for r in args.rows.split(",") if int(r) <= kernel_rows]:
            # the whole launch first: a part without the quant reads its rows
            set_rows(rows)
            launch(rows)

            def run(layer, rows=rows, part=part):
                wq, ws, wr, wl = sets[layer]
                part.launcher(
                    core.data_ptr(), x_buf.data_ptr(), s_buf.data_ptr(), wq.data_ptr(), ws.data_ptr(),
                    attn.data_ptr(), prefix.data_ptr(), blocks.data_ptr(),
                    bank_blocks * HIDDEN, score_weight.data_ptr(),
                    out_weight.data_ptr(), prefix_out.data_ptr(), y.data_ptr(),
                    wr.data_ptr(), wl.data_ptr(),
                    router_logits.data_ptr(), latent.data_ptr(), bias.data_ptr(),
                    topk_ids.data_ptr(), topk_weights.data_ptr(),
                    valid_rows.data_ptr(), flags.data_ptr(), epochs.data_ptr(),
                    stamps.data_ptr(), rows,
                    stream=torch.cuda.current_stream(),
                )  # fmt: skip

            us = _timed(run, args.iters, args.layers)
            mb = {"o": HIDDEN * PROJ, "f": (EXPERTS + LATENT) * HIDDEN * 2}.get(phases)
            rate = f" ({mb / us / 1e6:.1f} TB/s)" if mb else ""
            fresh = ""
            if "q" not in phases and "o" in phases:
                # its rows written by a kernel before every launch, as the
                # kernel ahead of the tail would leave them (rows no launch
                # has read yet): that kernel's time taken off
                xq_p, xs_p = set_rows(rows)
                xq_src = xq_p.contiguous().view(torch.uint8).view(rows, PROJ).clone()
                xs_src = xs_p.contiguous().view(torch.uint8).flatten().clone()

                def refresh(layer, rows=rows, xq_src=xq_src, xs_src=xs_src):
                    torch.maximum(xq_src, xq_src, out=x_buf[:rows])
                    torch.maximum(xs_src, xs_src, out=s_buf[: xs_src.numel()])

                def both(layer, refresh=refresh, run=run):
                    refresh(layer)
                    run(layer)

                with_rows = _timed(both, args.iters, args.layers)
                rows_only = _timed(refresh, args.iters, args.layers)
                fresh = (
                    f" | on rows a kernel wrote just before: {with_rows - rows_only:.2f} us"
                    f" ({with_rows:.2f} - {rows_only:.2f})"
                )
            print(
                f"{part.name} rows {rows:2d}: {us:.2f} us{rate}{fresh}",
                flush=True,
            )
    if args.profile:
        names = (
            "o_proj entry", "o_proj first item in", "o_proj loop done", "o_proj rows stored", "flag Q out",
            "AttnRes pre-work done", "AttnRes has its attn", "AttnRes attn scored", "AttnRes y stored",
            "flag X out", "front weights issued", "front saw every X", "front first item in", "front loop done",
            "front rows stored", "(unused)", "token CTA has its logits", "routed", "AttnRes mixed",
            "o_proj saw every Q", "o_proj rows issued, scales staged", "routing: survivors counted",
        )  # fmt: skip
        prof = dc.build_tail2(
            count,
            eps,
            out_eps,
            "qoafr",
            o_shape,
            args.f_ring,
            profile=True,
            r_ring=args.r_ring,
            f_tok_ring=args.f_tok_ring or None,
            r_tok_ring=args.r_tok_ring or None,
            f_item_k=args.f_item_k,
            r_item_k=args.r_item_k,
        )
        compile_kernels([(prof.launcher, prof.abi)])
        rows = args.profile
        set_rows(rows)
        runs = []
        for _ in range(8):
            stamps.zero_()
            prof.launcher(
                core.data_ptr(), x_buf.data_ptr(), s_buf.data_ptr(), w_o.data_ptr(), w_o_scale.data_ptr(),
                attn.data_ptr(),
                prefix.data_ptr(), blocks.data_ptr(), bank_blocks * HIDDEN,
                score_weight.data_ptr(), out_weight.data_ptr(), prefix_out.data_ptr(),
                y.data_ptr(), router_w.data_ptr(), latent_w.data_ptr(),
                router_logits.data_ptr(), latent.data_ptr(), bias.data_ptr(),
                topk_ids.data_ptr(), topk_weights.data_ptr(), valid_rows.data_ptr(),
                flags.data_ptr(), epochs.data_ptr(), stamps.data_ptr(), rows,
                stream=torch.cuda.current_stream(),
            )  # fmt: skip
            torch.cuda.synchronize()
            runs.append(
                stamps.cpu()
                .to(torch.int64)
                .view(256, dc.WAVES, dc.STAMPS)[:, 0, :22]
                .clone()
            )
        st = runs[-1]
        t0 = int(st[:224, 0].min())
        print(
            f"{prof.name}: phase stamps at {rows} rows, us from the first o_proj entry (last of 8 launches)"
        )
        for i, name in enumerate(names):
            parts = ((name, st[:, i]),)
            if 10 <= i <= 14:
                parts = (
                    (name + " (router)", st[: dc.ROUTER_CTAS, i]),
                    (name + " (latent)", st[dc.ROUTER_CTAS :, i]),
                )
            for label, v in parts:
                v = v[v != 0]
                if v.numel() == 0:
                    continue
                rel = ((v - t0) & 0xFFFFFFFF).double() / 100.0
                print(
                    f"  {i:2d} {label:38s} CTAs {v.numel():3d}  min {float(rel.min()):6.2f}  p50"
                    f" {float(rel.median()):6.2f}  max {float(rel.max()):6.2f}",
                    flush=True,
                )
    if args.prod_chain:
        from atom.models.kimi_k3.mono.kernels.stages import attn_res_gfx1250 as ar

        res = ar.build_attn_res(count, 1, True, eps, out_eps)
        front = dt.dp.build_dp_front()
        compile_kernels([(res.launcher, res.abi), (front.launcher, front.abi)])
        for rows in [int(r) for r in args.rows.split(",")]:
            x = core[:rows].contiguous()
            y2 = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            p2 = torch.zeros_like(y2)
            lg = torch.zeros(rows, EXPERTS, dtype=torch.bfloat16, device=dev)
            lt = torch.zeros(rows, LATENT, dtype=torch.bfloat16, device=dev)
            ids2 = torch.zeros(rows, TOPK, dtype=torch.int32, device=dev)
            w2 = torch.zeros(rows, TOPK, dtype=torch.float32, device=dev)
            valid = torch.tensor([rows], dtype=torch.int32, device=dev)
            pfx = prefix[:rows].contiguous()
            blk = blocks[:rows].contiguous()

            def chain(layer=0, parts="qgafr", x=x, y2=y2, p2=p2, lg=lg, lt=lt, ids2=ids2, w2=w2,
                      valid=valid, pfx=pfx, blk=blk, rows=rows):  # fmt: skip
                wq, ws, wr, wl = sets[layer]
                if "q" in parts:
                    chain.xq, chain.xs = per_group_quant_hip(
                        x, quant_dtype=dtypes.fp8, group_size=128, transpose_scale=True,
                        scale_type=dtypes.fp8_e8m0,
                    )  # fmt: skip
                xq, xs = chain.xq, chain.xs
                if "g" in parts:
                    chain.a = gemm_a8w8_blockscale_bpreshuffle(
                        xq, wq, xs, ws, torch.bfloat16
                    )
                a = chain.a
                if "a" not in parts:
                    return
                if parts == "a":
                    res.launcher(
                        blk.data_ptr(), pfx.data_ptr(), a.data_ptr(), a.data_ptr(),
                        score_weight.data_ptr(), out_weight.data_ptr(), y2.data_ptr(), p2.data_ptr(),
                        bank_blocks * HIDDEN, rows, stream=torch.cuda.current_stream(),
                    )  # fmt: skip
                    return
                res.launcher(
                    blk.data_ptr(), pfx.data_ptr(), a.data_ptr(), a.data_ptr(),
                    score_weight.data_ptr(), out_weight.data_ptr(), y2.data_ptr(), p2.data_ptr(),
                    bank_blocks * HIDDEN, rows, stream=torch.cuda.current_stream(),
                )  # fmt: skip
                front.launcher(
                    y2.data_ptr(), wr.data_ptr(), wl.data_ptr(),
                    lg.data_ptr(), lt.data_ptr(), rows, stream=torch.cuda.current_stream(),
                )  # fmt: skip
                biased_grouped_topk(lg, bias, w2, ids2, 1, 1, True, 1.0, valid)

            set_rows(rows)
            launch(rows)
            chain()
            torch.cuda.synchronize()
            same_y = int((y2.view(torch.int16) == y[:rows].view(torch.int16)).sum())
            same_ids = int(
                (ids2.sort(-1).values == topk_ids[:rows].sort(-1).values).sum()
            )
            us = _timed(chain, args.iters, args.layers)
            hot = _timed(chain, args.iters)
            q_us = _timed(lambda layer: chain(layer, "q"), args.iters, args.layers)
            g_us = _timed(lambda layer: chain(layer, "g"), args.iters, args.layers)
            a_us = _timed(lambda layer: chain(layer, "a"), args.iters, args.layers)
            f_us = _timed(
                lambda layer, y2=y2, lg=lg, lt=lt, rows=rows: front.launcher(
                    y2.data_ptr(), sets[layer][2].data_ptr(), sets[layer][3].data_ptr(),
                    lg.data_ptr(), lt.data_ptr(), rows, stream=torch.cuda.current_stream(),
                ),
                args.iters,
                args.layers,
            )  # fmt: skip
            r_us = _timed(
                lambda layer, lg=lg, w2=w2, ids2=ids2, valid=valid: biased_grouped_topk(
                    lg, bias, w2, ids2, 1, 1, True, 1.0, valid
                ),
                args.iters,
                args.layers,
            )
            print(
                f"production chain rows {rows:2d} (quant + GEMM + AttnRes + front + top-k, 5 launches,"
                f" {args.layers} weight sets): {us:.2f} us (one weight set: {hot:.2f}) | alone: quant"
                f" {q_us:.2f} + GEMM {g_us:.2f} + AttnRes {a_us:.2f} + front {f_us:.2f} + top-k {r_us:.2f}"
                f" = {q_us + g_us + a_us + f_us + r_us:.2f} | its y = the fused tail's"
                f" {same_y}/{rows * HIDDEN}, ids {same_ids}/{rows * TOPK}",
                flush=True,
            )
    print("D-TAIL-CHECK PASS" if ok else "D-TAIL-CHECK FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
