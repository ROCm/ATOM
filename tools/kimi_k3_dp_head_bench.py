# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP head (the front and the step's routing in one launch) against K2-DP's
front followed by D's production routing (AITER ``biased_grouped_topk``), one
gfx1250 GPU.

Exactness, at every ``--rows`` width:

* the head's router logits and latent equal the front's, bit for bit;
* its ids and weights equal ``biased_grouped_topk``'s on those logits, bit for
  bit: random rows, the last ``--pad`` rows past the valid count, and rows with
  exact ties (experts given one router row and one bias), a few (the ranked
  path) and past 64 (the arg-max fallback).

Timing: ``--layers`` distinct weight copies cycled in one CUDA graph, replayed
``--iters`` times: front + ``biased_grouped_topk`` per layer against the head.

    python3 tools/kimi_k3_dp_head_bench.py --rows 32,64,80,96,112,128
"""

import argparse

import torch

HIDDEN, LATENT, EXPERTS, TOPK = 7168, 3584, 896, 16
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


def _group_rows(rows, sizes):
    for size in sizes:
        if rows <= size:
            return size
    return sizes[-1]


class Bench:
    def __init__(self, args):
        from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as k2dp
        from atom.mono.runtime.compile import compile_kernels, launcher_resources

        self.args = args
        self.sizes = sorted({int(s) for s in args.group_rows.split(",")})
        self.fronts = {g: k2dp.build_dp_front(g) for g in self.sizes}
        self.heads = {g: k2dp.build_dp_head(g) for g in self.sizes}
        self.stages = (
            {(g, st): k2dp.build_dp_head(g, st) for g in self.sizes for st in (0, 1)}
            if args.stages
            else {}
        )
        kernels = [*self.fronts.values(), *self.heads.values(), *self.stages.values()]
        compile_kernels([(k.launcher, k.abi) for k in kernels])
        for kernel in kernels:
            for resource in launcher_resources(kernel.launcher):
                print(f"{kernel.name}: {resource}")
        g = torch.Generator(device="cuda").manual_seed(args.seed)
        self.routers = [
            (torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02).to(BF16)
            for _ in range(args.layers)
        ]
        self.downs = [
            (torch.randn(LATENT, HIDDEN, device="cuda", generator=g) * 0.02).to(BF16)
            for _ in range(args.layers)
        ]
        self.bias = torch.randn(EXPERTS, device="cuda", generator=g) * 1e-3
        self.flags = torch.zeros(k2dp.ROUTER_PAIRS, dtype=torch.int32, device="cuda")
        self.epochs = torch.zeros(k2dp.ROUTER_PAIRS, dtype=torch.int32, device="cuda")
        self.gen = g

    def head(self, layer, x, valid, out, router=None, bias=None, stage=2):
        rows = x.shape[0]
        g = _group_rows(rows, self.sizes)
        kernel = self.heads[g] if stage == 2 else self.stages[g, stage]
        logits, latent, ids, weights = out
        kernel.launcher(
            x.data_ptr(),
            (self.routers[layer] if router is None else router).data_ptr(),
            self.downs[layer].data_ptr(),
            logits.data_ptr(),
            latent.data_ptr(),
            (self.bias if bias is None else bias).data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            valid.data_ptr(),
            self.flags.data_ptr(),
            self.epochs.data_ptr(),
            rows,
            stream=torch.cuda.current_stream(),
        )

    def front(self, layer, x, out, router=None):
        rows = x.shape[0]
        kernel = self.fronts[_group_rows(rows, self.sizes)]
        logits, latent = out
        kernel.launcher(
            x.data_ptr(),
            (self.routers[layer] if router is None else router).data_ptr(),
            self.downs[layer].data_ptr(),
            logits.data_ptr(),
            latent.data_ptr(),
            rows,
            stream=torch.cuda.current_stream(),
        )

    @staticmethod
    def route(logits, bias, valid, out):
        from aiter import biased_grouped_topk

        ids, weights = out
        biased_grouped_topk(logits, bias, weights, ids, 1, 1, True, 1.0, valid)

    def outputs(self, rows):
        return (
            torch.empty(rows, EXPERTS, device="cuda", dtype=BF16),
            torch.empty(rows, LATENT, device="cuda", dtype=BF16),
            torch.empty(rows, TOPK, device="cuda", dtype=torch.int32),
            torch.empty(rows, TOPK, device="cuda", dtype=torch.float32),
        )

    def check(self, rows, case, router=None, bias=None, pad=0):
        """One exactness case: ``(ok, detail)``."""
        x = (torch.randn(rows, HIDDEN, device="cuda", generator=self.gen)).to(BF16)
        valid = torch.tensor([rows - pad], dtype=torch.int32, device="cuda")
        head = self.outputs(rows)
        self.head(0, x, valid, head, router, bias)
        ref = self.outputs(rows)
        self.front(0, x, ref[:2], router)
        self.route(ref[0], self.bias if bias is None else bias, valid, ref[2:])
        torch.cuda.synchronize()
        same = [
            torch.equal(head[0], ref[0]),
            torch.equal(head[1], ref[1]),
            torch.equal(head[2], ref[2]),
            torch.equal(head[3].view(torch.int32), ref[3].view(torch.int32)),
        ]
        detail = ""
        if not all(same):
            bad_rows = (head[2] != ref[2]).any(1) | (
                head[3].view(torch.int32) != ref[3].view(torch.int32)
            ).any(1)
            where = bad_rows.nonzero().flatten().tolist()[:4]
            detail = f" rows {where}"
            if where:
                r = where[0]
                detail += (
                    f" head ids {head[2][r].tolist()} ref ids {ref[2][r].tolist()}"
                    f" head w {head[3][r].tolist()[:4]} ref w {ref[3][r].tolist()[:4]}"
                )
        names = ("logits", "latent", "ids", "weights")
        status = " ".join(f"{n}={'ok' if s else 'DIFF'}" for n, s in zip(names, same))
        print(f"  rows {rows:4d} {case:22s} {status}{detail}")
        return all(same)

    def tied(self, ties):
        """A router and bias where experts ``0 .. ties-1`` (spread over lanes and
        quads) share one row and one bias: exact score ties."""
        router = self.routers[0].clone()
        bias = self.bias.clone()
        experts = torch.randperm(EXPERTS, device="cuda", generator=self.gen)[:ties]
        router[experts] = router[experts[0]].clone()
        # the tied block scores on top: its row scaled up
        router[experts] = (router[experts].float() * 4).to(BF16)
        bias[experts] = bias[experts[0]].clone()
        return router, bias

    def run(self):
        args = self.args
        rows_list = [int(r) for r in args.rows.split(",")]
        ok = True
        print("exactness:")
        for rows in rows_list:
            ok &= self.check(rows, "random")
            ok &= self.check(
                rows, f"random, {args.pad} pad", pad=min(args.pad, rows - 1)
            )
            router, bias = self.tied(6)
            ok &= self.check(rows, "6 tied", router, bias)
            router, bias = self.tied(80)
            ok &= self.check(rows, "80 tied (fallback)", router, bias)
        print("EXACT" if ok else "MISMATCH")
        print(f"\ntiming ({args.layers} layers cycled, us a layer):")
        print(
            " rows | front  front+topk   head      x"
            + ("   head-s0  head-s1" if args.stages else "")
        )
        for rows in rows_list:
            x = torch.randn(rows, HIDDEN, device="cuda").to(BF16)
            valid = torch.tensor([rows], dtype=torch.int32, device="cuda")
            head = self.outputs(rows)
            ref = self.outputs(rows)

            def prod(x=x, ref=ref, valid=valid):
                for layer in range(args.layers):
                    self.front(layer, x, ref[:2])
                    self.route(ref[0], self.bias, valid, ref[2:])

            def fused(x=x, valid=valid, head=head):
                for layer in range(args.layers):
                    self.head(layer, x, valid, head)

            def front_only(x=x, ref=ref):
                for layer in range(args.layers):
                    self.front(layer, x, ref[:2])

            def staged(st, x=x, valid=valid, head=head):
                def run():
                    for layer in range(args.layers):
                        self.head(layer, x, valid, head, stage=st)

                return run

            cases = {"front": front_only, "prod": prod, "head": fused}
            if args.stages:
                cases.update({"s0": staged(0), "s1": staged(1)})
            # interleaved, twice each, best of
            times = {name: [] for name in cases}
            for _ in range(2):
                for name, fn in cases.items():
                    times[name].append(_timed(fn, args.iters) / args.layers)
            t = {name: min(v) for name, v in times.items()}
            extra = f" {t['s0']:9.2f} {t['s1']:8.2f}" if args.stages else ""
            print(
                f" {rows:4d} | {t['front']:6.2f} {t['prod']:9.2f} {t['head']:9.2f} {t['prod'] / t['head']:6.2f}{extra}"
            )
        return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="32,64,80,96,112,128")
    parser.add_argument("--group-rows", default="64,80,96,112,128")
    parser.add_argument("--pad", type=int, default=5)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stages",
        action="store_true",
        help="also time the head with no routing (s0) and with its flags only (s1)",
    )
    args = parser.parse_args()
    torch.cuda.set_device(0)
    raise SystemExit(0 if Bench(args).run() else 1)


if __name__ == "__main__":
    main()
