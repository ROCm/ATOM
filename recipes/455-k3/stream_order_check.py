#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""stream_order_check.py <D trace .pt.trace.json.gz> [...]

Stream-order check for Kimi-K3 D on a profiler trace already at hand (LLM-Booster #877), per MoE layer of every
decode step:
  - the router GEMM runs on the main stream;
  - the routed chain (latent down, top-k, plan / dispatch, expert GEMMs, combine) stays on the main stream;
  - the shared-expert branch runs on a side stream, one per MoE layer;
  - on eager steps, the CPU launches the router GEMM before the shared branch.
Reported, not judged: the shared branch's start relative to the router GEMM's start and end on the GPU. On ATOM
k3-455-dev (kimi_k3/model.py `_dual_stream_split`) the fork, `alt.wait_stream(current)`, is recorded before
`self.gate(...)`, so the branch is free to start alongside the router; a few start a fraction of a us before it.
Graph steps replay one hipGraphLaunch, so their CPU order is not visible.

Kernel names are regexes (defaults: the 1120 / 1126 images, LLM-Booster #738, and k3-455-dev @ 2c8c5048, #880);
override with env ROUTER_RX, TOPK_RX (the router is the last ROUTER_RX kernel on the main stream before each top-k),
SHARED_RX (the shared branch's first kernel, on a side stream) and ROUTED_RX when an image renames one.
Exit 1 if a check fails.
"""

import collections
import gzip
import json
import os
import re
import statistics
import sys

ROUTER = re.compile(os.environ.get("ROUTER_RX", r"kernel_gemm_a16w16"))
SHARED = re.compile(
    os.environ.get("SHARED_RX", r"dynamic_per_group_scaled_quant")
)  # shared experts' input quant
TOPK = re.compile(
    os.environ.get("TOPK_RX", r"topk_reg_mw")
)  # the router is the last ROUTER_RX kernel before it
ROUTED = re.compile(
    os.environ.get(
        "ROUTED_RX",
        r"hgemm_bf16|topk_reg_mw|tdm_compact_plan|ep_dispatch|mxfp4_tdm|ep_combine",
    )
)
STEP = re.compile(r"^(decode|eager_decode|prefill)\[")
LAUNCH = (
    "hipModuleLaunchKernel",
    "hipLaunchKernel",
    "hipDrvLaunchKernelEx",
    "hipExtLaunchKernel",
)


def check(path):
    with gzip.open(path, "rb") as f:
        ev = json.load(f)["traceEvents"]
    K = sorted((e for e in ev if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    if not K:
        return None, {}
    main = collections.Counter(e["args"]["stream"] for e in K).most_common(1)[0][0]
    launch = {
        e["args"]["correlation"]: e["ts"]
        for e in ev
        if e.get("cat") == "cuda_runtime"
        and e["name"] in LAUNCH
        and "correlation" in e.get("args", {})
    }
    # a graph step is annotated on every stream it touches; keep the main stream's
    steps = sorted(
        (
            e
            for e in ev
            if e.get("cat") == "gpu_user_annotation"
            and e.get("tid") == main
            and STEP.match(e["name"])
        ),
        key=lambda e: e["ts"],
    )
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    i0 = 0
    for s in steps:
        kind = STEP.match(s["name"]).group(1)
        while i0 < len(K) and K[i0]["ts"] < s["ts"]:
            i0 += 1
        w = []
        for k in K[i0:]:
            if k["ts"] > s["ts"] + s["dur"]:
                break
            w.append(k)
        r = rows[kind]
        r["steps"].append(1)
        # the router GEMM's kernel name can be shared with other BF16 GEMMs of the layer (latent up on k3-455-dev):
        # take the last such kernel on the main stream before each top-k
        routers, cand = [], None
        for k in w:
            if k["args"]["stream"] != main:
                continue
            if ROUTER.search(k["name"]):
                cand = k
            elif TOPK.search(k["name"]) and cand is not None:
                routers.append(cand)
                cand = None
        r["router_kernels_off_main"] += [
            k["name"][:60]
            for k in w
            if ROUTER.search(k["name"]) and k["args"]["stream"] != main
        ]
        shared = [
            k for k in w if k["args"]["stream"] != main and SHARED.search(k["name"])
        ]
        r["routed_off_main"] += [
            k["name"][:60]
            for k in w
            if ROUTED.search(k["name"]) and k["args"]["stream"] != main
        ]
        r["side_streams"] += sorted({k["args"]["stream"] for k in shared})
        r["layers"].append(len(routers))
        if len(shared) != len(
            routers
        ):  # one of each per MoE layer, paired in order; otherwise not paired
            r["unpaired_steps"].append(len(shared) - len(routers))
            continue
        for rt, sh in zip(routers, shared):
            r["start_us"].append(sh["ts"] - rt["ts"])
            r["during_router"].append(sh["ts"] < rt["ts"] + rt["dur"])
            a, b = launch.get(rt["args"]["correlation"]), launch.get(
                sh["args"]["correlation"]
            )
            if kind != "decode" and a is not None and b is not None:
                r["cpu_router_first"].append(a < b)
    return main, rows


def main():
    bad = 0
    for path in sys.argv[1:]:
        main_stream, rows = check(path)
        print(f"== {os.path.basename(path)}: main stream {main_stream}")
        if not any(kind != "prefill" for kind in rows):  # nothing judged is not a pass
            bad = 1
            print("  FAIL: no kernels or no decode steps in the trace, not analysed")
        for kind, r in rows.items():
            st, cpu = r["start_us"], r["cpu_router_first"]
            line = (
                f"  {kind:12s} steps {len(r['steps']):3d}, MoE layers/step {statistics.median(r['layers']):g} | router kernels "
                f"off main {len(r['router_kernels_off_main'])} | routed kernels off main {len(r['routed_off_main'])} | shared branch on side "
                f"stream(s) {sorted(set(r['side_streams']))}"
            )
            if st:
                q = (
                    statistics.quantiles(st, n=10, method="inclusive")
                    if len(st) > 1
                    else st * 9
                )
                line += (
                    f" | branch start - router start p10 {q[0]:.1f} / p50 {statistics.median(st):.1f} / p90 {q[-1]:.1f} us,"
                    f" router first {sum(x > 0 for x in st)}/{len(st)}, branch starts while the router runs "
                    f"{sum(r['during_router'])}/{len(st)}"
                )
            if cpu:
                line += f" | CPU launches router first {sum(cpu)}/{len(cpu)}"
            if r["unpaired_steps"]:
                line += f" | {len(r['unpaired_steps'])} steps not paired (shared - router count {sorted(set(r['unpaired_steps']))})"
            print(line)
            if r["routed_off_main"]:
                print(
                    "    routed off main:",
                    collections.Counter(r["routed_off_main"]).most_common(5),
                )
            if (
                kind == "prefill"
            ):  # prefill rows exceed ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD: single stream, not judged
                continue
            ok = (
                r["layers"]
                and not r["router_kernels_off_main"]
                and not r["routed_off_main"]
                and st
                and not r["unpaired_steps"]
                and all(cpu)
            )
            if not ok:
                bad = 1
                print(f"    FAIL ({kind})")
    print("STREAM ORDER", "FAIL" if bad else "PASS")
    sys.exit(bad)


if __name__ == "__main__":
    main()
