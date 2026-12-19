# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""[Diag] Minimal repro attempt (v5): early-passed fork barriers in a replayed graph.

In the Kimi DSpark server the side stream's barrier has been passed early at the
first fork of a captured graph: the side queue is idle, the host has just
written the main stream's fork marker and the side barrier, and the main stream
is still ~100 packets (4-5 ms) behind. This probe builds that shape without
ATOM: a graph whose main stream starts with PROLOGUE_MS of chained matmuls, then
LAYERS MoE-like forks: main posts, the side stream waits for it and runs a
"shared expert" matmul while main runs a "routed" matmul, then main joins and
adds the side result. Replayed with a host sync after every replay. The fork/join
waits are the HIP fence of atom/model_ops/stream_fence.py in mode 3, so an early
pass is counted and its barrier is read back (dep value, posting queue position)
instead of hanging. One process per GPU, no collectives.

v4 had no main-stream work in parallel with the side chain. hipGraph replay
assigns queues by DAG shape, not by capture stream, so the whole v4 graph ran on
one queue with no cross-queue barrier to pass early.

usage: k31_graph_probe.py SECONDS [LAYERS] [PROLOGUE_MS] [GAP_US]
"""

import importlib.util
import os
import sys
import time
import types

import torch
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
OPS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "atom", "model_ops"))


def _load_fence():
    """stream_fence(+_hip) by path, without importing the atom package."""
    os.environ["ATOM_DUAL_STREAM_DEVICE_FENCE"] = "3"
    pkg = types.ModuleType("atom")
    pkg.__path__ = []
    sub = types.ModuleType("atom.model_ops")
    sub.__path__ = []
    sys.modules.setdefault("atom", pkg)
    sys.modules.setdefault("atom.model_ops", sub)
    mods = {}
    for name in ("stream_fence_hip", "stream_fence"):
        spec = importlib.util.spec_from_file_location(
            f"atom.model_ops.{name}", os.path.join(OPS, f"{name}.py")
        )
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"atom.model_ops.{name}"] = m
        setattr(sys.modules["atom.model_ops"], name, m)
        spec.loader.exec_module(m)
        mods[name] = m
    return mods["stream_fence"], mods["stream_fence_hip"]


def run(rank: int, seconds: float, layers: int, prologue_ms: float, gap_us: int):
    torch.cuda.set_device(rank)
    sf, fh = _load_fence()
    dev = torch.device("cuda", rank)
    sf.reserve(dev)
    alt = torch.cuda.Stream()
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b2 = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    side_in = torch.randn(512, 4096, device=dev, dtype=torch.bfloat16)

    # size the prologue: how many chained a@b matmuls make PROLOGUE_MS
    for _ in range(3):
        a @ b  # library init and tuning out of the timing
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    per = (time.time() - t) / 20 * 1e3
    n_pro = max(1, round(prologue_ms / per))

    def body():
        cur = torch.cuda.current_stream()  # the capture stream inside torch.cuda.graph
        y = a
        for _ in range(n_pro):
            y = y @ b  # main runs ahead of nothing: the side has to wait for it
        for _ in range(layers):
            y = (y @ b).clamp_(-1, 1)
            slot = sf._new_slot()
            slot.post_fork()
            alt.wait_stream(cur)
            with torch.cuda.stream(alt):
                slot.wait_fork()
                s = side_in @ b  # shared expert
                slot.post_join()
            r = (y @ b2).clamp_(-1, 1)  # routed experts, in parallel with the side
            cur.wait_stream(alt)
            slot.wait_join()
            r[: s.shape[0]] += s
            y = r
        return y

    body()  # warm up kernels outside capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    # a second, single-stream graph between replays, like the drafter
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        for _ in range(8):
            (a @ b).clamp_(-1, 1)
    torch.cuda.synchronize()

    replays = 0
    end = time.time() + seconds
    while time.time() < end:
        g.replay()
        torch.cuda.synchronize()
        g2.replay()
        torch.cuda.synchronize()
        if gap_us:
            time.sleep(gap_us / 1e6)
        replays += 1
    torch.cuda.synchronize()
    v = sf._hlog.tolist()
    print(
        f"K31-PROBE-CAR rank={rank} v5 graph layers={layers} prologue_ms={prologue_ms}"
        f" (x{n_pro} of {per:.2f} ms) gap_us={gap_us} replays={replays}"
        f" forks={v[0]} missing={v[1]} joins={v[8]} join_early={v[9]} wrong=0",
        flush=True,
    )
    for k in range(min(int(v[16]), 4)):
        ev = v[fh.EV0 + k * fh.EVW : fh.EV0 + (k + 1) * fh.EVW]
        print(f"K31-PROBE-EV rank={rank} #{k} {fh.describe(ev)}", flush=True)


if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 300
    layers = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    prologue_ms = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    gap_us = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    n = torch.cuda.device_count()
    mp.spawn(run, args=(seconds, layers, prologue_ms, gap_us), nprocs=n, join=True)
