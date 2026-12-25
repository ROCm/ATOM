#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stream the EP expert-load dumps in a torch profiler directory into a per-forward,
per-layer, per-rank CSV."""

import argparse
import bisect
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

MOE_GEMM = re.compile(r"mxfp\d+_tdm|_moe_gemm_|grouped_gemm|moe_gemm|fused_moe")
FORWARD = re.compile(
    r"^ATOM::forward tokens=(\d+) prefill=(\d+) decode=(\d+) ep_load_id=(\d+)\b"
)


def trace_times(path, kernel, num_layers):
    """Match GPU kernels to CPU forward labels via their launch correlation.

    A graph launch may own many kernels. The counter kernel runs once per
    routed layer, including on replay, so it also marks layer boundaries.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    forwards = defaultdict(list)
    batches = {}
    launches = {}
    kernels = []
    for event in events:
        if event.get("ph") != "X":
            continue
        cat = event.get("cat")
        name = event["name"]
        if cat == "user_annotation" and name.startswith("ATOM::forward "):
            match = FORWARD.match(name)
            if match:
                tokens, prefill, decode, fid = map(int, match.groups())
                if fid in batches:
                    raise ValueError(f"{path}: duplicate forward {fid}")
                batches[fid] = (tokens, prefill, decode)
                start = event["ts"]
                forwards[event["tid"]].append((start, start + event["dur"], fid))
        correlation = event.get("args", {}).get("correlation")
        if correlation is None:
            continue
        if cat in ("cuda_runtime", "cuda_driver"):
            launches[correlation] = event["tid"], event["ts"]
        elif cat == "kernel" and ("_ep_load_count" in name or kernel.search(name)):
            kernels.append((event["ts"], correlation, name, event["dur"]))
    if not forwards:
        raise ValueError(f"{path}: no ATOM::forward with ep_load_id")
    del events
    for spans in forwards.values():
        spans.sort()
    times = {}
    for _, correlation, name, duration in sorted(kernels):
        if correlation not in launches:
            continue
        tid, ts = launches[correlation]
        spans = forwards[tid]
        i = bisect.bisect_right(spans, ts, key=lambda span: span[0]) - 1
        if i < 0 or ts >= spans[i][1]:
            continue
        values = times.setdefault(spans[i][2], [])
        if "_ep_load_count" in name:
            values.append([])
        elif values:
            values[-1].append(duration)
    for spans in forwards.values():
        for _, _, fid in spans:
            if len(times.get(fid, [])) != num_layers:
                raise ValueError(f"{path}: incomplete layer markers for forward {fid}")
    return {fid: (batches[fid], times[fid]) for fid in batches}


def analyze(directory, timing=False, kernel=MOE_GEMM):
    with ExitStack() as stack:
        workers = {}
        for path in sorted(directory.glob("rank_*/ep_load_*.jsonl")):
            stream = stack.enter_context(path.open())
            meta = json.loads(next(stream))
            rank = meta["rank"]
            if path.parent.name != f"rank_{rank}":
                raise ValueError(f"{path}: dump is for EP rank {rank}")
            if rank in workers:
                raise ValueError(
                    f"Multiple dumps for rank {rank}. Use one profile window per directory."
                )
            workers[rank] = meta, stream
        if not workers or set(workers) != set(
            range(next(iter(workers.values()))[0]["ep_size"])
        ):
            raise ValueError("Expected one dump per EP rank")
        size = len(workers)
        layers = workers[0][0]["layers"]
        for meta, _ in workers.values():
            if meta["ep_size"] != size or [
                (m["layer_id"], m["top_k"]) for m in meta["layers"]
            ] != [(m["layer_id"], m["top_k"]) for m in layers]:
                raise ValueError("Inconsistent rank metadata")

        traces = {}
        if timing:
            for rank in sorted(workers):
                paths = [
                    p
                    for p in (directory / f"rank_{rank}").glob("*")
                    if p.suffix == ".json" or p.name.endswith(".json.gz")
                ]
                if len(paths) > 1:
                    raise ValueError(f"Select one trace for rank {rank}")
                if paths:
                    traces[rank] = trace_times(paths[0], kernel, len(layers))
            if not traces:
                raise ValueError(f"No rank_*/ trace files in {directory}")

        streams = [map(json.loads, workers[r][1]) for r in range(size)]
        for fid, records in enumerate(zip(*streams, strict=True)):
            first = records[0]
            for record in records:
                if (
                    record["forward_id"] != fid
                    or len(record["counts"]) != len(layers)
                    or any(
                        record[k] != first[k] for k in ("tokens", "prefill", "decode")
                    )
                ):
                    raise ValueError(f"Rank mismatch at forward {fid}")
            durations_by_rank = {}
            for rank, traced in traces.items():
                if fid in traced:
                    batch, durations_by_rank[rank] = traced.pop(fid)
                    if batch != (first["tokens"], first["prefill"], first["decode"]):
                        raise ValueError(
                            f"Trace batch mismatch at forward {fid}, rank {rank}"
                        )
            phase = (
                "decode"
                if not first["prefill"]
                else ("mixed" if first["decode"] else "prefill")
            )
            for i, layer in enumerate(layers):
                counts = [record["counts"][i] for record in records]
                loads = [sum(c) for c in counts]
                total = sum(loads)
                if total != first["tokens"] * layer["top_k"]:
                    raise ValueError(
                        f"Route total {total} disagrees with tokens * top_k at forward {fid}, layer {layer['layer_id']}"
                    )
                for r, c in enumerate(counts):
                    ids = workers[r][0]["layers"][i]["expert_ids"]
                    if len(ids) != len(c):
                        raise ValueError(f"Invalid expert count vector for rank {r}")
                    timing = durations_by_rank.get(r)
                    durations = timing[i] if timing else []
                    yield {
                        "forward_id": fid,
                        "phase": phase,
                        "tokens": first["tokens"],
                        "prefill": first["prefill"],
                        "decode": first["decode"],
                        "layer_id": layer["layer_id"],
                        "rank": r,
                        "routes": loads[r],
                        "active_experts": sum(x > 0 for x in c),
                        "peak_routes": max(c),
                        "hottest_expert": ids[c.index(max(c))] if loads[r] else None,
                        "max_over_mean": (
                            round(max(loads) * size / total, 5) if total else None
                        ),
                        "kernel_count": len(durations) if timing else None,
                        "kernel_us": round(sum(durations), 3) if durations else None,
                    }
        if any(traces.values()):
            raise ValueError("Trace contains forwards missing from the dump")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="The --torch-profiler-dir the server ran with (holds rank_N/)",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Also join each rank_N/ Chrome trace to sum kernel durations",
    )
    parser.add_argument(
        "--kernel",
        type=re.compile,
        default=MOE_GEMM,
        help="GPU kernel regex to sum after each layer marker (default: MoE GEMMs)",
    )
    args = parser.parse_args()
    writer = None
    for row in analyze(args.directory, args.timing, args.kernel):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
