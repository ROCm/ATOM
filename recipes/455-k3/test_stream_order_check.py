# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tests for stream_order_check.py on a made-up two-layer eager decode trace."""

import gzip
import json
import os
import subprocess
import sys

import stream_order_check

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stream_order_check.py")
MAIN, SIDE = 2, 12


def trace(path, routed_stream=MAIN, shared_launched_first=False):
    """Two MoE layers of an eager decode step: router, shared quant (side stream), latent down, top-k."""
    ev = [
        {
            "cat": "gpu_user_annotation",
            "name": "eager_decode[bs=1]",
            "tid": MAIN,
            "ts": 0,
            "dur": 200,
        }
    ]
    corr = 0

    def kernel(name, stream, ts, launch_ts):
        nonlocal corr
        corr += 1
        ev.append(
            {
                "cat": "kernel",
                "name": name,
                "ts": ts,
                "dur": 4,
                "args": {"stream": stream, "correlation": corr},
            }
        )
        ev.append(
            {
                "cat": "cuda_runtime",
                "name": "hipLaunchKernel",
                "ts": launch_ts,
                "args": {"correlation": corr},
            }
        )

    for base in (10, 100):
        r, s = (base + 1, base) if shared_launched_first else (base, base + 1)
        kernel("kernel_gemm_a16w16_0", MAIN, base, r)
        kernel("_ZN5aiter37dynamic_per_group_scaled_quant_kernel", SIDE, base + 2, s)
        kernel("hgemm_bf16_t64x128", routed_stream, base + 6, base + 2)
        kernel("void aiter::topk_reg_mw_kernel<float>", MAIN, base + 10, base + 3)
        kernel("_attn_res_chunk_fn", MAIN, base + 14, base + 4)
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": ev}, f)
    return str(path)


def run(path):
    r = subprocess.run(
        [sys.executable, TOOL, path], capture_output=True, text=True, check=False
    )
    return r.returncode, r.stdout


def test_router_main_shared_side_passes(tmp_path):
    main, rows = stream_order_check.check(trace(tmp_path / "t.json.gz"))
    r = rows["eager_decode"]
    assert main == MAIN and r["layers"] == [2]
    assert (
        not r["router_kernels_off_main"]
        and not r["routed_off_main"]
        and not r["unpaired_steps"]
    )
    assert r["start_us"] == [2, 2] and all(r["cpu_router_first"])
    assert run(trace(tmp_path / "t.json.gz"))[0] == 0


def test_routed_chain_on_the_side_stream_fails(tmp_path):
    code, out = run(trace(tmp_path / "t.json.gz", routed_stream=SIDE))
    assert code == 1 and "routed kernels off main 2" in out


def test_shared_branch_launched_first_fails(tmp_path):
    code, out = run(trace(tmp_path / "t.json.gz", shared_launched_first=True))
    assert code == 1 and "CPU launches router first 0/2" in out


def test_a_trace_without_decode_steps_fails_as_not_analysed(tmp_path):
    path = tmp_path / "empty.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": []}, f)
    code, out = run(str(path))
    assert code == 1 and "not analysed" in out
