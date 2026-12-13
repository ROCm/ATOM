# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fused MXFP4 MoE (``moe_tdm_gfx1250.build_moe``) at a step's width
against itself on the same routes run as two halves, and against its own
repeats, one GPU.

A route's grouped row depends only on its token's latent and its expert's
weights, so ``build_moe(T)``'s rows must equal, bit for bit, those of
``build_moe(T // 2)`` on each half of the tokens; and every repeat of one
launch must give the same rows (a race would not). This covers the widths past
64 tokens, where the fused MoE keeps fewer latent K tiles resident (a DP step's
tokens gathered from every rank), with and without an expert group mask.

Weights and activations are random bytes with unit E8M0 scales.

    python3 tools/kimi_k3_tp_moe_width_check.py --tokens 64,80,96,128 --group 0
    python3 tools/kimi_k3_tp_moe_width_check.py --tokens 160,320 --max-pick-tiles 3 --hot 120
"""

import argparse

import torch

LATENT, TOPK, EXPERTS, SLICE = 3584, 16, 896, 384


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="64,80,96,128")
    parser.add_argument(
        "--group", type=int, default=None, help="serve expert half 0 or 1 only"
    )
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument(
        "--max-pick-tiles",
        type=int,
        default=None,
        help="build_moe's max_pick_tiles (3: hot experts split past 48 picks)",
    )
    parser.add_argument(
        "--hot",
        type=int,
        default=0,
        help="route that many first tokens' first pick to expert 5 (a hot expert)",
    )
    parser.add_argument(
        "--routes",
        default=None,
        help="a recorded routing file (rank<r>.pt: ids [layers, rows, 16]): each width's"
        " routes are its first rows of --routes-layer (real, skewed routing)",
    )
    parser.add_argument("--routes-layer", type=int, default=30)
    parser.add_argument(
        "--vs-unstable",
        action="store_true",
        help="also compare the full width against the build without the stable union",
    )
    parser.add_argument(
        "--vs-unstaged",
        action="store_true",
        help="also compare the full width against the build without staged activations",
    )
    parser.add_argument(
        "--scale-spread",
        type=int,
        default=0,
        help="the latent's E8M0 bytes uniform in 127 +- this (0: unit scales)",
    )
    parser.add_argument(
        "--save", default=None, help="save each width's grouped rows to this .pt"
    )
    parser.add_argument(
        "--compare",
        default=None,
        help="compare each width's grouped rows with a --save file (another build)",
    )
    parser.add_argument(
        "--dynamic", action="store_true", help="build_moe's dynamic (claimed tasks)"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    saved = {}
    reference_rows = torch.load(args.compare) if args.compare else {}
    torch.cuda.set_device(0)

    from atom.models.kimi_k3.mono.kernels.stages import moe_tdm_gfx1250 as moe
    from atom.mono.runtime.compile import compile_kernels

    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(args.seed)

    def fp4(n):
        return torch.randint(0, 256, (n,), dtype=torch.uint8, device=dev, generator=g)

    def unit(n):
        return torch.full((n,), 0x7F, dtype=torch.uint8, device=dev)

    weights = (
        fp4(EXPERTS * 2 * SLICE * LATENT // 2),
        unit(EXPERTS * 2 * SLICE * LATENT // 32),
        fp4(EXPERTS * LATENT * SLICE // 2),
        unit(EXPERTS * LATENT * SLICE // 32),
    )
    group = None if args.group is None else (args.group * EXPERTS // 2, EXPERTS // 2)

    def run(kernel, ids, latent, scales):
        tokens = ids.shape[0]
        i32 = {"dtype": torch.int32, "device": dev}
        inter = torch.empty(tokens * TOPK, moe.INTER_ROW_WORDS, **i32)
        grouped = torch.full(
            (tokens * TOPK, LATENT), float("nan"), dtype=torch.bfloat16, device=dev
        )
        flags = torch.zeros(max(tokens * TOPK, EXPERTS) * moe.FLAG_WORDS, **i32)
        state = torch.zeros(moe.MOE_STATE_WORDS, **i32)
        kernel.launcher(
            ids.data_ptr(), latent.data_ptr(), scales.data_ptr(),
            *(w.data_ptr() for w in weights), inter.data_ptr(), grouped.data_ptr(),
            flags.data_ptr(), state.data_ptr(), stream=torch.cuda.current_stream(),
        )  # fmt: skip
        torch.cuda.synchronize()
        return grouped

    ok = True
    for tokens in (int(t) for t in args.tokens.split(",")):
        half = tokens // 2
        cap = args.max_pick_tiles
        dyn = {"dynamic": True} if args.dynamic else {}
        whole = moe.build_moe(tokens, group=group, max_pick_tiles=cap, **dyn)
        part = moe.build_moe(half, group=group, max_pick_tiles=cap, **dyn)
        compile_kernels([(whole.launcher, whole.abi), (part.launcher, part.abi)])
        if args.routes:
            recorded = torch.load(args.routes)["ids"][args.routes_layer][:tokens]
            ids = recorded.to(device=dev, dtype=torch.int32).contiguous()
        else:
            ids = torch.rand(tokens, EXPERTS, device=dev, generator=g).topk(TOPK, 1)
            ids = ids.indices.to(torch.int32).contiguous()
        if args.hot:
            # a hot expert: these tokens' first pick becomes expert 5, a token
            # that had 5 elsewhere takes its old first pick there instead
            hot = ids[: args.hot]
            had = hot == 5
            hot[had] = hot[:, :1].expand_as(hot)[had]
            hot[:, 0] = 5
        latent = torch.randint(
            -(2**31), 2**31 - 1, (tokens, LATENT // 8), dtype=torch.int32, device=dev,
            generator=g,
        )  # fmt: skip
        scales = torch.randint(
            127 - args.scale_spread, 128 + args.scale_spread, (tokens, LATENT // 32),
            dtype=torch.uint8, device=dev, generator=g,
        ).view(torch.int32)  # fmt: skip
        runs = [run(whole, ids, latent, scales) for _ in range(args.repeats)]
        halves = torch.cat(
            [
                run(
                    part,
                    ids[i * half : (i + 1) * half].contiguous(),
                    latent[i * half : (i + 1) * half].contiguous(),
                    scales[i * half : (i + 1) * half].contiguous(),
                )
                for i in range(2)
            ]
        )
        live = torch.ones(tokens * TOPK, dtype=torch.bool, device=dev)
        if group is not None:
            live = ((ids >= group[0]) & (ids < group[0] + group[1])).flatten()
        first = runs[0][live]
        unwritten = int(torch.isnan(first.float()).any(1).sum())
        split = int(
            (first.view(torch.int16) != halves[live].view(torch.int16)).any(1).sum()
        )
        repeat = [
            int((r[live].view(torch.int16) != first.view(torch.int16)).any(1).sum())
            for r in runs[1:]
        ]
        unstable = 0
        if args.vs_unstable:
            other = moe.build_moe(
                tokens, group=group, max_pick_tiles=cap, stable_union=False
            )
            compile_kernels([(other.launcher, other.abi)])
            reference = run(other, ids, latent, scales)[live]
            unstable = int(
                (first.view(torch.int16) != reference.view(torch.int16)).any(1).sum()
            )
        unstaged = 0
        if args.vs_unstaged:
            other = moe.build_moe(
                tokens, group=group, max_pick_tiles=cap, staged_acts=False
            )
            compile_kernels([(other.launcher, other.abi)])
            reference = run(other, ids, latent, scales)[live]
            unstaged = int(
                (first.view(torch.int16) != reference.view(torch.int16)).any(1).sum()
            )
        saved[tokens] = first.cpu()
        versus = 0
        if args.compare:
            versus = int(
                (
                    first.cpu().view(torch.int16)
                    != reference_rows[tokens].view(torch.int16)
                )
                .any(1)
                .sum()
            )
        good = (
            versus == 0
            and unwritten == 0
            and split == 0
            and not any(repeat)
            and unstable == 0
            and unstaged == 0
        )
        ok &= good
        print(
            f"{tokens} tokens ({whole.name}): {'EXACT' if good else 'MISMATCH'};"
            f" routes {int(live.sum())}, unwritten {unwritten}, differ from halves"
            f" {split}, differ across repeats {repeat}"
            + (
                f", differ from the unstable union {unstable}"
                if args.vs_unstable
                else ""
            )
            + (
                f", differ from the unstaged build {unstaged}"
                if args.vs_unstaged
                else ""
            )
            + (f", differ from {args.compare} {versus}" if args.compare else ""),
            flush=True,
        )
    if args.save:
        torch.save(saved, args.save)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
