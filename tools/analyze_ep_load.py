#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Report EP load by target step, layer and destination EP rank."""

import argparse
import bisect
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atom.model_ops.ep_load_format import (
    COUNTER_KERNEL,
    FORWARD,
    MAP,
    STEP,
    STOP,
    read_dump,
)

MOE_GEMM = re.compile(
    r"mxfp\d+_tdm|mfma_moe[12]_|grouped_gemm|moe_gemm|fused_moe|fmoe", re.IGNORECASE
)
STAGE_TOKENS = {"full": "tokens", "tail": "tail_tokens", "last": "last_tokens"}


def trace_times(path, kernel, layers, steps):
    """Join CPU launches inside a target pass to kernels, including graph replays."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    spans = defaultdict(list)
    launches = {}
    kernels = []
    times = {}
    for event in events:
        if event.get("ph") != "X":
            continue
        category = event.get("cat")
        name = event["name"]
        if category == "user_annotation" and (match := FORWARD.match(name)):
            tokens, prefill, decode, step_id = map(int, match.groups())
            if step_id in times:
                raise ValueError(f"{path}: duplicate forward {step_id}")
            if step_id not in steps:
                raise ValueError(f"{path}: step {step_id} missing from the dump")
            record = steps[step_id]
            if (tokens, prefill, decode) != tuple(
                record[key] for key in ("tokens", "prefill", "decode")
            ):
                raise ValueError(f"{path}: trace batch mismatch at step {step_id}")
            times[step_id] = []
            start = event["ts"]
            spans[event["tid"]].append((start, start + event["dur"], step_id))
        correlation = event.get("args", {}).get("correlation")
        if correlation is None:
            continue
        if category in ("cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"):
            launches[correlation] = event["tid"], event["ts"]
        elif category == "kernel" and (COUNTER_KERNEL in name or kernel.search(name)):
            kernels.append((event["ts"], correlation, name, event["dur"]))
    if not times:
        raise ValueError(f"{path}: no ATOM::ep_load labels")
    del events
    for intervals in spans.values():
        intervals.sort()
    for _, correlation, name, duration in sorted(kernels, key=lambda item: item[0]):
        if correlation not in launches:
            continue
        thread, timestamp = launches[correlation]
        intervals = spans[thread]
        index = bisect.bisect_right(intervals, timestamp, key=lambda span: span[0]) - 1
        if index < 0 or timestamp >= intervals[index][1]:
            continue
        values = times[intervals[index][2]]
        if COUNTER_KERNEL in name:
            values.append([])
        elif values:
            values[-1].append(duration)
    for step_id, values in times.items():
        visited = [
            layer["layer_id"]
            for layer in layers
            if layer["stage"] == "full" or not steps[step_id]["decoder_skipped"]
        ]
        if len(values) != len(visited):
            raise ValueError(
                f"{path}: expected {len(visited)} layer markers at step {step_id}, "
                f"found {len(values)}; check GPU profiling is enabled"
            )
        times[step_id] = dict(zip(visited, values, strict=True))
    return times


def _read_all(directory):
    workers, errors = {}, []
    for path in sorted(directory.glob("*/ep_load_*.bin")):
        header, records, closing = read_dump(path)
        rank = header["ep_rank"]
        if rank in workers:
            raise ValueError(
                f"Multiple dumps for rank {rank}. Use one profile window per directory."
            )
        workers[rank] = header, records, path.parent
        if closing is None:
            errors.append(f"rank {rank} has no closing record (possible process crash)")
        elif closing["kind"] == STOP:
            errors.append(f"rank {rank} stopped at forward {closing['forward_id']}")
    if errors:
        raise ValueError("; ".join(errors))
    if not workers:
        raise ValueError(
            f"No */ep_load_*.bin in {directory}. Check the server log for "
            "'EP expert-load dump off'."
        )
    if set(workers) != set(range(len(workers))) or any(
        header["ep_size"] != len(workers) for header, _, _ in workers.values()
    ):
        raise ValueError("Expected one dump per EP rank")
    return [workers[rank] for rank in range(len(workers))]


def _check_mapping(layer, mapping):
    shared = layer["shared_mode"] in ("EPLB_ROUTED", "LOCAL_REPLICA")
    num_logical = layer["num_routed"] + (layer["num_shared"] if shared else 0)
    if (
        not isinstance(mapping, list)
        or len(mapping) != layer["num_physical"]
        or any(type(expert) is not int for expert in mapping)
        or set(mapping) != set(range(num_logical))
    ):
        raise ValueError(
            f"Invalid physical-to-logical map at layer {layer['layer_id']}"
        )
    if layer["shared_mode"] == "LOCAL_REPLICA":
        width = layer["physical_per_rank"]
        shared_ids = list(range(layer["num_routed"], num_logical))
        if any(
            mapping[end - len(shared_ids) : end] != shared_ids
            for end in range(width, len(mapping) + 1, width)
        ):
            raise ValueError(
                f"Invalid pinned shared slots at layer {layer['layer_id']}"
            )


def _check_headers(workers):
    first = workers[0][0]
    layers = first["layers"]
    indices = [layer["layer_id"] for layer in layers]
    if not indices or indices != sorted(set(indices)):
        raise ValueError("Missing, unordered or duplicate layer IDs")
    unplaced = first.get("unplaced_layer_ids", [])
    if (
        not isinstance(unplaced, list)
        or any(type(index) is not int or index < 0 for index in unplaced)
        or unplaced != sorted(set(unplaced))
        or set(unplaced).intersection(indices)
        or (unplaced and not all(layer["placed"] for layer in layers))
    ):
        raise ValueError("Invalid unplaced EPLB layer IDs")
    for layer in layers:
        mode = layer["shared_mode"]
        num_shared = layer["num_shared"]
        num_routed = layer["num_routed"]
        num_physical = layer["num_physical"]
        local = layer["row_scope"] == "local"
        if (
            layer["layer_id"] < 0
            or not 0 < layer["top_k"] <= num_routed
            or not num_routed <= num_physical <= first["num_physical"]
            or layer["physical_per_rank"] * len(workers) != num_physical
            or num_shared < 0
            or (mode == "NONE") != (num_shared == 0)
            or mode not in ("NONE", "LEGACY_AITER", "LOCAL_REPLICA", "EPLB_ROUTED")
            or (mode == "EPLB_ROUTED" and not layer["placed"])
            or (mode == "LOCAL_REPLICA" and layer["placed"])
            or (mode in ("EPLB_ROUTED", "LOCAL_REPLICA") and not local)
            or (mode == "LEGACY_AITER" and local)
            or layer["row_scope"] not in ("local", "replicated")
            or layer["stage"] not in STAGE_TOKENS
            or (local and first["dp_size"] == 1)
        ):
            raise ValueError(f"Invalid layout for layer {layer['layer_id']}")
        if not layer["placed"] or not local:
            pinned = num_shared * len(workers) if mode == "LOCAL_REPLICA" else 0
            if num_physical != num_routed + pinned:
                raise ValueError(f"Unexpected replicas at layer {layer['layer_id']}")
    for rank, (header, _, _) in enumerate(workers):
        if header.get("unplaced_layer_ids", []) != unplaced:
            raise ValueError(f"Inconsistent unplaced EPLB layers at rank {rank}")
        tp_size, dp_size = header["tp_size"], header["dp_size"]
        if (
            tp_size * dp_size != len(workers)
            or min(tp_size, dp_size) != 1
            or divmod(rank, tp_size) != (header["dp_rank"], header["tp_rank"])
            or header["num_layers"] != len(layers)
            or any(
                header[key] != first[key]
                for key in ("tp_size", "dp_size", "num_physical")
            )
        ):
            raise ValueError(f"Inconsistent topology at rank {rank}")
        for reference, layer in zip(layers, header["layers"], strict=True):
            if any(
                layer[key] != value
                for key, value in reference.items()
                if key != "physical_to_logical"
            ):
                raise ValueError(f"Inconsistent layer metadata at rank {rank}")
            _check_mapping(layer, layer["physical_to_logical"])
    return layers


def _steps(header, records, start, end):
    """Apply all commits, including those before the common window starts."""
    layers = {layer["layer_id"]: layer for layer in header["layers"]}
    mapping = {index: layer["physical_to_logical"] for index, layer in layers.items()}
    for record in records:
        if record["kind"] == MAP:
            index = int(record["layer_id"])
            if index not in layers or not layers[index]["placed"]:
                raise ValueError(f"Unexpected placement update for layer {index}")
            current = record["counts"][0, : layers[index]["num_physical"]].tolist()
            _check_mapping(layers[index], current)
            mapping[index] = current
        elif start <= record["step_id"] <= end:
            yield record, mapping


def _check_step(records, maps, dp_size):
    first = records[0]
    step_id = first["step_id"]
    if first["decoder_skipped"] and (
        not any(record["prefill"] for record in records)
        or any(record["decode"] for record in records)
    ):
        raise ValueError(f"Unexpected decoder skip at step {step_id}")
    for rank, (record, mapping) in enumerate(zip(records, maps, strict=True)):
        tokens = record["tokens"]
        last, tail = record["last_tokens"], record["tail_tokens"]
        if (
            record["step_id"] != step_id
            or not np.array_equal(record["dp_tokens"], first["dp_tokens"])
            or tokens != first["dp_tokens"][rank if dp_size > 1 else 0]
            or record["decoder_skipped"] not in (0, 1)
            or record["decoder_skipped"] != first["decoder_skipped"]
            or not 0 <= last <= tail <= tokens
            or (record["decoder_skipped"] and tail)
            or min(record["prefill"], record["decode"]) < 0
            or int(record["prefill"]) + int(record["decode"]) > tokens
            or (
                dp_size == 1
                and any(
                    record[key] != first[key]
                    for key in ("prefill", "decode", "tail_tokens", "last_tokens")
                )
            )
        ):
            raise ValueError(f"Rank mismatch at step {step_id}, rank {rank}")
        if mapping != maps[0]:
            raise ValueError(f"Placement mismatch at step {step_id}, rank {rank}")
        if np.any(record["counts"] < 0):
            raise ValueError(f"Negative count at step {step_id}, rank {rank}")


def _layer_counts(layer, row, records, mapping, dp_size):
    """Validate ranks in sender space, then group assignments by physical owner."""
    step = records[0]["step_id"]
    index = layer["layer_id"]
    field = STAGE_TOKENS[layer["stage"]]
    expected = np.array([record[field] for record in records[:dp_size]], dtype=np.int64)
    num_tokens = int(expected.sum())
    if (
        not num_tokens
        and records[0]["dp_tokens"].any()
        and not records[0]["decoder_skipped"]
    ):
        raise ValueError(f"Unexpected zero rows at step {step}, layer {index}")
    width = layer["num_physical"]
    counts = np.stack([record["counts"][row] for record in records])
    if np.any(counts[:, width:]):
        raise ValueError(f"Nonzero padding at step {step}, layer {index}")
    counts = counts[:, :width]
    if layer["row_scope"] == "replicated":
        if not np.all(counts == counts[0]):
            rank = int(np.flatnonzero(np.any(counts != counts[0], axis=1))[0])
            raise ValueError(
                f"Replicated routes differ at step {step}, layer {index}, ranks 0 and {rank}. "
                "Check router determinism; no single histogram represents all ranks."
            )
        counts = counts[:1]
        expected = np.array([num_tokens])
    shared = np.asarray(mapping) >= layer["num_routed"]
    routed_totals = counts[:, ~shared].sum(axis=1, dtype=np.int64)
    if not np.array_equal(routed_totals, expected * layer["top_k"]):
        raise ValueError(
            f"Route total {routed_totals.tolist()} disagrees with expected rows * top_k "
            f"at step {step}, layer {index} (rows={expected.tolist()}, top_k={layer['top_k']})"
        )
    if shared.any() and not np.array_equal(
        counts[:, shared].sum(axis=1, dtype=np.int64), expected * layer["num_shared"]
    ):
        raise ValueError(f"Shared route total mismatch at step {step}, layer {index}")
    physical = counts.sum(axis=0, dtype=np.int64).reshape(len(records), -1)
    return num_tokens, physical, np.asarray(mapping).reshape(physical.shape)


def _traces(workers, layers, kernel, steps):
    if any(layer["placed"] for layer in layers):
        raise ValueError(
            "--timing needs standalone layer markers; EPLB records inside routing kernels"
        )
    result = {}
    for rank, (_, _, directory) in enumerate(workers):
        paths = [
            path
            for path in directory.iterdir()
            if path.name.endswith((".json", ".json.gz"))
        ]
        if len(paths) > 1:
            raise ValueError(f"Select one trace for rank {rank}")
        if paths:
            result[rank] = trace_times(paths[0], kernel, layers, steps[rank])
    if not result:
        raise ValueError("No trace files found next to the EP load dumps")
    for rank, rank_steps in enumerate(steps):
        missing = rank_steps.keys() - result.get(rank, {}).keys()
        if missing:
            print(
                f"warning: rank {rank} trace covers {len(rank_steps) - len(missing)}/"
                f"{len(rank_steps)} dump steps; first missing step {min(missing)}. "
                "Timing columns are blank for missing steps.",
                file=sys.stderr,
            )
    return result


def analyze(directory, timing=False, kernel=MOE_GEMM):
    workers = _read_all(directory)
    layers = _check_headers(workers)
    for index in workers[0][0].get("unplaced_layer_ids", []):
        print(
            f"layer {index}: not recorded (EPLB does not place this layer)",
            file=sys.stderr,
        )
    dp_size = workers[0][0]["dp_size"]
    steps = [
        {int(record["step_id"]): record for record in records if record["kind"] == STEP}
        for _, records, _ in workers
    ]
    if not all(steps):
        raise ValueError("An EP rank recorded no steps")
    start = max(min(rank_steps) for rank_steps in steps)
    end = min(max(rank_steps) for rank_steps in steps)
    if start > end:
        raise ValueError("No common steps across EP ranks")
    if any(len(rank_steps) != end - start + 1 for rank_steps in steps):
        print(f"warning: using common steps {start}..{end} only", file=sys.stderr)
    traces = _traces(workers, layers, kernel, steps) if timing else {}
    streams = [_steps(header, records, start, end) for header, records, _ in workers]
    for group in zip(*streams, strict=True):
        records, maps = zip(*group, strict=True)
        _check_step(records, maps, dp_size)
        step_id = int(records[0]["step_id"])
        tokens = int(records[0]["dp_tokens"].sum())
        prefill = sum(int(record["prefill"]) for record in records[:dp_size])
        decode = sum(int(record["decode"]) for record in records[:dp_size])
        if not tokens:
            phase = "idle"
        elif prefill and decode:
            phase = "mixed"
        else:
            phase = "prefill" if prefill else "decode"
        for row, layer in enumerate(layers):
            index = layer["layer_id"]
            actual, physical, logical = _layer_counts(
                layer, row, records, maps[0][index], dp_size
            )
            routed = np.where(logical < layer["num_routed"], physical, 0)
            loads = routed.sum(axis=1)
            total = int(loads.sum())
            for rank, counts in enumerate(routed):
                durations = traces.get(rank, {}).get(step_id, {}).get(index)
                yield {
                    "step_id": step_id,
                    "forward_id": int(records[rank]["forward_id"]),
                    "phase": phase,
                    "tokens": tokens,
                    "prefill": prefill,
                    "decode": decode,
                    "layer_id": index,
                    "rank": rank,
                    "scheduled_tokens": int(records[rank]["tokens"]),
                    "layer_tokens": actual,
                    "skipped": bool(
                        records[rank]["decoder_skipped"] and layer["stage"] != "full"
                    ),
                    "map_version": int(records[rank]["map_version"]),
                    "routes": int(loads[rank]),
                    "shared_routes": (
                        None
                        if layer["shared_mode"] == "LEGACY_AITER"
                        else int(physical[rank].sum() - loads[rank])
                    ),
                    "active_experts": int(np.count_nonzero(counts)),
                    "peak_routes": int(counts.max()),
                    "hottest_expert": (
                        int(logical[rank, counts.argmax()]) if loads[rank] else None
                    ),
                    "max_over_mean": (
                        round(int(loads.max()) * len(records) / total, 5)
                        if total
                        else None
                    ),
                    "kernel_count": len(durations) if durations is not None else None,
                    "kernel_us": round(sum(durations), 3) if durations else None,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="One --torch-profiler-dir window")
    parser.add_argument(
        "--timing", action="store_true", help="Join per-rank torch traces (EPLB off)"
    )
    parser.add_argument(
        "--kernel",
        type=re.compile,
        default=MOE_GEMM,
        help="GPU kernel regex (default: MoE GEMMs)",
    )
    args = parser.parse_args()
    writer = None
    try:
        for row in analyze(args.directory, args.timing, args.kernel):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
