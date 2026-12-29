#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Profile one benchmark recipe at several concurrencies on a live ATOM server.

Each concurrency is one wave of exactly <input_len> prompt tokens and
<output_len> completion tokens per request (seeded token ids, so every run and
both variants of a model see the same inputs; ignore_eos), bracketed by
/start_profile and /stop_profile. The server's ATOM_PROFILER_DECODE_STEPS /
ATOM_PROFILER_MAX_FORWARDS bound what each profile keeps. After each
concurrency the finished trace files move from <trace_dir>/<rank>/ to
<trace_dir>/<cell>-<input_len>-<output_len>-<concurrency>/<rank>/, the layout
extract_atom_shapes.py reads a config name from; the startup CUDA-graph
capture traces move once to <trace_dir>/<cell>-graph-capture/<rank>/.

Usage: profile_sweep.py --cell kimi-k3 --input-len 8192 --output-len 1024 \
           --concurrencies 1,8,128,256 [--trace-dir /app/trace] [--summary out.json]
"""

import argparse
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path

# Token ids clear of the special and low ids of common vocabularies.
TOKEN_ID_RANGE = range(1000, 30000)
RANK_DIR_PREFIXES = ("rank_", "dp", "pp")


def call(path, payload=None, timeout=3600):
    conn = HTTPConnection(
        "127.0.0.1", int(os.getenv("ATOM_SERVER_PORT", "8000")), timeout=timeout
    )
    try:
        body = None if payload is None else json.dumps(payload)
        conn.request(
            "GET" if body is None else "POST",
            path,
            body,
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"{path} returned {response.status}: {data[:500]!r}")
        return json.loads(data) if data else {}
    finally:
        conn.close()


def prompt_token_ids(seed: int, input_len: int) -> list[int]:
    return random.Random(seed).choices(TOKEN_ID_RANGE, k=input_len)


def complete(model: str, seed: int, input_len: int, output_len: int) -> dict:
    start = time.monotonic()
    result = call(
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt_token_ids(seed, input_len),
            "max_tokens": output_len,
            "temperature": 0,
            "ignore_eos": True,
        },
    )
    usage = result.get("usage") or {}
    lengths = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
    if not result.get("choices") or lengths != (input_len, output_len):
        raise RuntimeError(
            f"request {seed}: expected {input_len}/{output_len} tokens, got {lengths}"
        )
    return {"seed": seed, "latency_s": round(time.monotonic() - start, 3)}


def rank_dirs(trace_dir: Path) -> list[Path]:
    return sorted(
        d
        for d in trace_dir.iterdir()
        if d.is_dir() and d.name.startswith(RANK_DIR_PREFIXES)
    )


def move_traces(trace_dir: Path, config_name: str, pattern: str) -> int:
    """Move each rank's finished traces matching `pattern` under config_name."""
    moved = 0
    for rank_dir in rank_dirs(trace_dir):
        for trace in sorted(rank_dir.glob(pattern)):
            if trace.is_dir() or not trace.name.endswith(".json.gz"):
                continue
            relative = trace.relative_to(rank_dir)
            target = trace_dir / config_name / rank_dir.name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(trace), str(target))
            moved += 1
    return moved


def sweep(cell, input_len, output_len, concurrencies, trace_dir: Path):
    model = call("/v1/models")["data"][0]["id"]
    moved = move_traces(trace_dir, f"{cell}-graph-capture", "capture_traces/*")
    print(
        f"[profile_sweep] model={model} moved {moved} graph-capture traces", flush=True
    )
    # One unprofiled request first: lazily built kernels stay out of the traces.
    complete(model, seed=10**6, input_len=input_len, output_len=16)
    summary = []
    for concurrency in concurrencies:
        config_name = f"{cell}-{input_len}-{output_len}-{concurrency}"
        seeds = [concurrency * 10**4 + i for i in range(concurrency)]
        call("/start_profile", {})
        start = time.monotonic()
        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                results = list(
                    pool.map(lambda s: complete(model, s, input_len, output_len), seeds)
                )
        finally:
            # A no-op on ranks whose profile window already closed.
            stop = call("/stop_profile", {})
        wall_s = round(time.monotonic() - start, 1)
        num_traces = move_traces(trace_dir, config_name, "*.pt.trace.json.gz")
        latencies = sorted(r["latency_s"] for r in results)
        record = {
            "config": config_name,
            "concurrency": concurrency,
            "num_requests": len(results),
            "wall_s": wall_s,
            "latency_s_min_median_max": [
                latencies[0],
                latencies[len(latencies) // 2],
                latencies[-1],
            ],
            "num_trace_files": num_traces,
            "stop_profile": stop,
        }
        print(f"[profile_sweep] {json.dumps(record)}", flush=True)
        if num_traces == 0:
            raise RuntimeError(f"{config_name}: the server wrote no trace")
        summary.append(record)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell", required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--concurrencies", required=True)
    parser.add_argument("--trace-dir", type=Path, default=Path("/app/trace"))
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    concurrencies = [int(c) for c in args.concurrencies.split(",") if c]
    summary = sweep(
        args.cell, args.input_len, args.output_len, concurrencies, args.trace_dir
    )
    if args.summary:
        args.summary.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
