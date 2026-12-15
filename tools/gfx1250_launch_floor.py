# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The per-launch floor of a HIP graph on one gfx1250 GPU: ``--count`` launches
of a FlyDSL kernel that stores one word, in one CUDA graph, replayed
``--iters`` times; µs a launch, by grid size, with and without the TDM GEMV's
4-CTA cluster launch.

    python3 tools/gfx1250_launch_floor.py
"""

import argparse

import torch


def build(ctas: int, clustered: bool):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr.typing import Int32, Int64

    from atom.models.kimi_k3.mono.kernels.stages import gemv_tdm_gfx1250 as gemv_tdm
    from atom.mono.device.ops import rsrc

    name = f"launch_floor_{ctas}{'_c' if clustered else ''}"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(out: Int64, value: Int32):
        if (fx.Int32(fx.block_idx.x) == 0) & (fx.Int32(fx.thread_idx.x) == 0):
            bo.buffer_store(value, rsrc(out), 0)

    @flyc.jit
    def launch(
        out: Int64,
        value: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        if clustered:
            kernel(
                out, value, value_attrs=gemv_tdm.CLUSTER_LAUNCH["value_attrs"]
            ).launch(
                grid=(ctas,),
                block=(256,),
                stream=stream,
                cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
            )
        else:
            kernel(out, value).launch(grid=(ctas,), block=(256,), stream=stream)

    return launch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream
    print(" ctas cluster | us a launch")
    for ctas in (1, 64, 140, 224, 256):
        for clustered in (False, True):
            if clustered and ctas % 4:
                continue
            launcher = build(ctas, clustered)

            def run(launcher=launcher):
                for i in range(args.count):
                    launcher(out.data_ptr(), i, stream=stream())

            run()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            graph.replay()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            best = None
            for _ in range(3):
                start.record()
                for _ in range(args.iters):
                    graph.replay()
                end.record()
                torch.cuda.synchronize()
                t = start.elapsed_time(end) * 1e3 / (args.iters * args.count)
                best = t if best is None else min(best, t)
            print(f" {ctas:4d} {int(clustered):7d} | {best:8.3f}")


if __name__ == "__main__":
    main()
