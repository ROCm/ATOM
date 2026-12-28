# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Microbenchmark for `TrackedBlockTableState` byte-budget vs legacy RowPlan.

GPU mode times real packed H2D publication (`prepare` + `stage` + `publish`,
host-only and synchronized GPU) across `(rows, cols, count, width, churn)`
cells. Host mode times `prepare` + `stage` on CPU buffers without a GPU.

Examples:
    python tools/bench_block_table_row_plan.py --mode gpu --repeats 3
    python tools/bench_block_table_row_plan.py --mode host --route budget
"""

import argparse
import statistics
import time

import numpy as np
import torch

from atom.model_engine.sequence import new_block_table
from atom.utils import CpuGpuBuffer
from atom.utils import block_tables as _bt
from atom.utils.h2d import PublicationOwner

_DEFAULT_SHAPES = ("256x2048", "256x4096", "256x8192")
_DEFAULT_COUNTS = (32, 64, 128, 192, 256)
_DEFAULT_WIDTHS = (256, 512, 1024, 1028, 2048, 4096, 8192)
_DEFAULT_CHURNS = (0.25, 0.5, 0.75, 1.0)


class _HostGroup:
    transport = "packed"

    def __init__(self):
        self.plan = None
        self._callbacks = []

    def set_count(self, _buf, _count):
        pass

    def set_row_plan(self, _buf, plan):
        self.plan = plan

    def after_publish(self, cb):
        self._callbacks.append(cb)

    def publish(self):
        self.plan = None
        cbs, self._callbacks = self._callbacks, []
        for cb in cbs:
            cb()


def _bench_cell_gpu(cell, warmup, iters):
    rows, cols, count, width, churn = cell
    table = CpuGpuBuffer(rows, cols, dtype=torch.int32, device="cuda")
    aux = CpuGpuBuffer(97, dtype=torch.int32, device="cuda")
    owner = PublicationOwner("cuda", torch.cuda.Event())
    group = owner.group("step", [owner.bind(table, "bt"), owner.bind(aux, "aux")])
    assert group.use_packed() == "packed"
    state = _bt.block_table_state(table)
    seqs = [new_block_table(list(range(1, width + 1))) for _ in range(count)]
    n_chg = max(1, round(count * churn))

    def run_step(idx, n_touch):
        owner.begin()
        for i in range(n_touch):
            seqs[i][0] = idx * count + i + 1
        t0 = time.perf_counter_ns()
        state.prepare(seqs, pad_to=count).stage(count, group)
        t1 = time.perf_counter_ns()
        aux.np[0] = idx
        group.set_count(aux, 1)
        plan = group._backend.plans[0]
        group.publish()
        t2 = time.perf_counter_ns()
        owner.finish()
        owner.completion.synchronize()
        t3 = time.perf_counter_ns()
        return t1 - t0, t2 - t0, t3 - t0, plan

    for k in range(2):
        run_step(k, 1)
    for w in range(warmup):
        run_step(w + 10, n_chg)
    ps_ns, host_ns, sync_ns = [], [], []
    last_plan = None
    for it in range(iters):
        ps, h, s, last_plan = run_step(it + 1000, n_chg)
        ps_ns.append(ps)
        host_ns.append(h)
        sync_ns.append(s)
    route = "plan" if last_plan is not None else "whole"
    p_bytes = (
        len(last_plan.rows) * last_plan.row_bytes
        if last_plan is not None
        else count * cols * 4
    )
    return (
        route,
        p_bytes,
        statistics.median(ps_ns) / 1e3,
        statistics.median(host_ns) / 1e3,
        statistics.median(sync_ns) / 1e3,
        float(np.percentile(sync_ns, 90)) / 1e3,
    )


def _bench_cell_host(cell, warmup, iters):
    rows, cols, count, width, churn = cell
    table = CpuGpuBuffer(rows, cols, dtype=torch.int32, device="cpu", pin_memory=False)
    group = _HostGroup()
    state = _bt.block_table_state(table)
    seqs = [new_block_table(list(range(1, width + 1))) for _ in range(count)]
    n_chg = max(1, round(count * churn))
    for k in range(2):
        seqs[0][0] = k + 1
        state.prepare(seqs, pad_to=count).stage(count, group)
        group.publish()
    for w in range(warmup):
        for i in range(n_chg):
            seqs[i][0] = w * count + i + 10
        state.prepare(seqs, pad_to=count).stage(count, group)
        group.publish()
    ps_ns, st_ns = [], []
    last_plan = None
    for it in range(iters):
        for i in range(n_chg):
            seqs[i][0] = it * count + i + 1000
        t0 = time.perf_counter_ns()
        state.prepare(seqs, pad_to=count)
        t1 = time.perf_counter_ns()
        state.stage(count, group)
        t2 = time.perf_counter_ns()
        last_plan = group.plan
        group.publish()
        ps_ns.append(t2 - t0)
        st_ns.append(t2 - t1)
    route = "plan" if last_plan is not None else "whole"
    p_bytes = (
        len(last_plan.rows) * last_plan.row_bytes
        if last_plan is not None
        else count * cols * 4
    )
    return (
        route,
        p_bytes,
        statistics.median(st_ns) / 1e3,
        statistics.median(ps_ns) / 1e3,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("gpu", "host"), default="gpu")
    p.add_argument("--route", choices=("auto", "budget", "legacy"), default="auto")
    p.add_argument("--shapes", nargs="+", default=list(_DEFAULT_SHAPES))
    p.add_argument("--counts", nargs="+", type=int, default=list(_DEFAULT_COUNTS))
    p.add_argument("--widths", nargs="+", type=int, default=list(_DEFAULT_WIDTHS))
    p.add_argument("--churns", nargs="+", type=float, default=list(_DEFAULT_CHURNS))
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    if args.route != "auto":
        fitted = args.route == "budget"
        _bt._is_byte_budget_arch = lambda _device, f=fitted: f
    arch = "cpu"
    if args.mode == "gpu":
        from aiter.jit.utils.chip_info import get_gfx_runtime

        arch = get_gfx_runtime()
    print(
        f"mode={args.mode} route={args.route} arch={arch} "
        f"torch={torch.__version__} hip={torch.version.hip}"
    )
    hdr = (
        "shape       bs  width churn route  kib_sent  "
        "prep+stg_us  host_us  sync_med_us  sync_p90_us"
        if args.mode == "gpu"
        else "shape       bs  width churn route  kib_sent  stage_us  prep+stg_us"
    )
    print(hdr)
    fn = _bench_cell_gpu if args.mode == "gpu" else _bench_cell_host
    shapes = [(int(r), int(c)) for s in args.shapes for r, c in [s.lower().split("x")]]
    for rows, cols in shapes:
        for count in args.counts:
            if count > rows:
                continue
            for width in args.widths:
                if width > cols:
                    continue
                for churn in args.churns:
                    cell = (rows, cols, count, width, churn)
                    runs = [
                        fn(cell, args.warmup, args.iters) for _ in range(args.repeats)
                    ]
                    route, p_bytes = runs[-1][0], runs[-1][1]
                    meds = [
                        statistics.median(r[i] for r in runs)
                        for i in range(2, len(runs[-1]))
                    ]
                    tail = (
                        f"{meds[0]:>11.2f} {meds[1]:>8.2f} "
                        f"{meds[2]:>12.2f} {meds[3]:>12.2f}"
                        if args.mode == "gpu"
                        else f"{meds[0]:>9.2f} {meds[1]:>11.2f}"
                    )
                    print(
                        f"{rows:>3}x{cols:<5} {count:>4} {width:>6} {churn:>5.2f} "
                        f"{route:<5} {p_bytes / 1024:>8.1f} {tail}"
                    )


if __name__ == "__main__":
    main()
