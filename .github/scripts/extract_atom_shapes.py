#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extract CPU op shapes, GPU launch dimensions and logical Linear shapes from ATOM --mark-trace output (stdlib only).

Usage: python extract_atom_shapes.py TRACE_DIRECTORY_OR_ZIP OUTPUT_DIRECTORY
Accepts a combined GitHub artifact, an extracted directory or one .json.gz.
The M,N,K and types come from Linear.get_trace_prefix, not GPU launch metadata.
A CPU op listed here is temporally inside the named span on the same thread.
Replay counts, padding inside a kernel and tokens per expert are not inferred.
"""

import argparse
import csv
import gzip
import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

LINEAR = re.compile(r"(.*)\[M=(\d+),N=(\d+),K=(\d+),a=([^,]+),w=([^,]+),o=([^\]]+)\]")
GEMM = re.compile(
    r"gemm|(?:^|::)(?:linear|mm|addmm|bmm|_scaled_mm|matmul)$", re.IGNORECASE
)
MARKER = re.compile(r"(?:eager_)?(prefill|decode|draft_kv|propose_[\w]+)\[")
FORWARD = re.compile(r"ATOM::forward tokens=(\d+) prefill=(\d+) decode=(\d+)")
CONC = re.compile(r"conc_(\d+)_")
RANK = re.compile(r"(?:pp\d+_)?(?:rank_\d+|dp\d+_tp\d+)$")
KEYS = ["config", "M", "N", "K", "A_dtype", "W_dtype", "O_dtype"]


def sources(path):
    if path.is_dir():
        for f in sorted(path.rglob("*.json.gz")):
            with gzip.open(f, "rb") as stream:
                yield f.relative_to(path).as_posix(), stream
    elif path.suffix == ".zip":
        with ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if name.endswith(".json.gz"):
                    with z.open(name) as entry, gzip.GzipFile(fileobj=entry) as stream:
                        yield name, stream
    else:
        with gzip.open(path, "rb") as stream:
            yield path.name, stream


def metadata(name, fallback):
    parts = name.split("/")
    index = next((i for i, value in enumerate(parts) if RANK.fullmatch(value)), -1)
    rank = parts[index] if index >= 0 else ""
    cfg = parts[index - 1] if index > 0 else fallback
    if "capture_traces" not in parts and "_bs_" not in parts[-1]:
        # probe_shapes.py prefixes a concurrency wave's traces with conc_<N>_.
        conc = CONC.match(parts[-1])
        return cfg, rank, f"runtime_c{conc[1]}" if conc else "runtime", "", ""
    stem = parts[-1]
    bs = re.search(r"(?:^|_)bs_(\d+)", stem)
    q = re.search(r"_q_(\d+)", stem)
    kind = "capture_draft" if stem.startswith("draft_") else "capture_main"
    return cfg, rank, kind, bs[1] if bs else "", q[1] if q else ""


def family(name):
    for kind, pattern in (
        (
            "KDA / recurrent",
            r"kda|gated_delta|recurrent|linear_attn|replayssm|gdn_|causal_conv",
        ),
        ("MoE", r"moe|expert|rout(?:e|ing)|topk|top_k"),
        ("Attention / KV", r"attention|attn|mla|mha|pa_|kv_|rope|rotary|flash|indexer"),
        ("GEMM", GEMM.pattern),
        (
            "Communication",
            r"all_?reduce|reduce_scatter|all_?gather|all_?to_?all|nccl|rccl",
        ),
        ("Norm", r"norm"),
        ("Quantization", r"quant|pack|cast"),
    ):
        if re.search(pattern, name, re.IGNORECASE):
            return kind
    return "Other"


def shape_key(event):
    args = event.get("args") or {}
    if event["cat"] == "kernel":
        values = [args.get("grid"), args.get("block"), args.get("shared memory")]
    else:
        values = [
            args.get("Input Dims"),
            args.get("Input type"),
            args.get("Input Strides"),
        ]
    return (
        event["cat"],
        event["name"],
        *(
            json.dumps(v, separators=(",", ":")) if v is not None else ""
            for v in values
        ),
    )


def collect(event, signatures):
    args = event.get("args") or {}
    if not args or (event["cat"] == "cpu_op" and "Input Dims" not in args):
        key = (event["cat"], event["name"], "", "", "")
    else:
        key = shape_key(event)
    signatures[key] += 1


def write_ops(out, groups):
    with (out / "operators.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "config",
                "source",
                "family_hint",
                "category",
                "name",
                "input_dims",
                "input_types",
                "input_strides",
                "grid",
                "block",
                "shared_memory",
                "ranks",
                "capture_bs",
                "capture_q",
                "event_count_all_ranks",
            ]
        )
        for key, info in sorted(groups.items()):
            cfg, src, cat, name, x, y, z = key
            cols = ["", "", "", x, y, z] if cat == "kernel" else [x, y, z, "", "", ""]
            sets = [" | ".join(map(str, sorted(s))) for s in info[:3]]
            writer.writerow([cfg, src, family(name), cat, name, *cols, *sets, info[3]])


def link_kernels(events):
    """Keep every launch. Match unique IDs within this file only, never by time."""
    cpu = {}
    runtime = {}
    for event in events:
        if event.get("ph") != "X":
            continue
        args = event.get("args") or {}
        ext = str(args.get("External id") or "")
        if not ext.isdecimal() or not int(ext):
            continue
        category = event.get("cat")
        if category == "cpu_op":
            cpu[ext] = event if ext not in cpu else None
        elif category in ("cuda_runtime", "hip_runtime", "rocm_runtime"):
            corr = str(args.get("correlation") or "")
            if corr.isdecimal() and int(corr):
                runtime[corr] = ext if corr not in runtime else None

    pairs = Counter()
    for launch in events:
        if launch.get("cat") != "kernel" or launch.get("ph") != "X":
            continue
        args = launch.get("args") or {}
        direct = str(args.get("External id") or "")
        indirect = runtime.get(str(args.get("correlation") or ""))
        if not direct.isdecimal() or not int(direct):
            direct = ""
        ext = direct or indirect
        op = cpu.get(ext)
        status = "external_id" if direct else "runtime_correlation"
        if direct and indirect and direct != indirect:
            op, status = None, "conflict"
        elif op is None:
            status = "ambiguous" if ext in cpu else "unmatched"
        inputs = shape_key(op)[1:] if op else ("", "", "", "")
        pairs[(*shape_key(launch)[1:], status, *inputs)] += 1
    return pairs


def check_v41_events(events, stats):
    """Count CPU phase markers separately from device launches."""
    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        cat = e.get("cat")
        if cat == "user_annotation":
            phase = MARKER.match(name)
            if phase and phase[1] in ("prefill", "decode"):
                stats[phase[1]] += 1
                if not re.search(r"\bbs=1\b", name):
                    stats["wrong_bs"] += 1
                # Eager labels include tok and ctx. DSpark reports its
                # speculative width separately on the proposal marker.
                if phase[1] == "decode" and (
                    not re.search(r"\btok=6\b", name)
                    or ("spec=" in name and not re.search(r"\bspec=5\b", name))
                ):
                    stats["wrong_width"] += 1
            elif name.startswith("propose_dspark["):
                stats["draft"] += 1
                if not re.search(r"\bT=5\b", name):
                    stats["wrong_width"] += 1
            elif name == "sparse_attn_v41_paged_2src":
                stats["sparse_attention"] += 1
        elif cat == "kernel":
            if any(
                k in name
                for k in (
                    "v41_layer",
                    "v41_attn_pre",
                    "mono_step_begin",
                    "mono_lm_head",
                )
            ):
                stats["mono"] += 1
            if "fused_norm_rope_attn_rope_cast" in name:
                stats["fused_attention"] += 1
        elif cat in ("cuda_runtime", "hip_runtime", "rocm_runtime") and name.startswith(
            ("hipGraphLaunch", "cudaGraphLaunch")
        ):
            stats["graph_replay"] += 1


def verify_v41(out, stats):
    required = [
        "files",
        "prefill",
        "decode",
        "draft",
        "sparse_attention",
        "linked_dims",
    ]
    forbidden = ["wrong_bs", "wrong_width", "mono", "fused_attention", "graph_replay"]
    issues = []
    if set(stats) != {f"rank_{i}" for i in range(4)}:
        issues.append(f"expected TP4, got {sorted(stats)}")
    with (out / "v41_b1_check.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["rank", *required, *forbidden])
        for rank, counts in sorted(stats.items()):
            writer.writerow([rank, *(counts[k] for k in required + forbidden)])
            print(f"V4.1 B1 {rank}: {dict(counts)}")
            if any(not counts[k] for k in required) or any(
                counts[k] for k in forbidden
            ):
                issues.append(f"{rank} split trace check failed")
    if len({tuple(c[k] for k in required[:4]) for c in stats.values()}) > 1:
        issues.append("ranks disagree on trace files or forward counts")
    if issues:
        raise SystemExit(", ".join(issues))


def parse_trace(stream, v41_stats=None):
    # Process one rank/bucket at a time. Counts include graph warm-up and capture.
    spans = []
    phases = defaultdict(list)
    ops = defaultdict(list)
    signatures = Counter()
    forwards = Counter()
    kernels = 0
    shaped = 0
    events = json.load(stream)["traceEvents"]
    if v41_stats is not None:
        check_v41_events(events, v41_stats)
    for e in events:
        cat = e.get("cat")
        if cat in ("cpu_op", "kernel") and e.get("ph") == "X":
            collect(e, signatures)
            if cat == "kernel":
                kernels += 1
            else:
                dims = (e.get("args") or {}).get("Input Dims") or []
                if any(isinstance(d, list) and d for d in dims):
                    shaped += 1
        if e.get("ph") != "X" or cat not in ("cpu_op", "user_annotation"):
            continue
        name = e.get("name", "")
        if cat == "user_annotation" and (step := FORWARD.fullmatch(name)):
            forwards[tuple(map(int, step.groups()))] += 1
        if cat == "cpu_op" and not GEMM.search(name):
            continue
        tid = e["pid"], e["tid"]
        start = e["ts"]
        end = start + e["dur"]
        if cat == "cpu_op":
            ops[tid].append((start, end, name))
        elif match := LINEAR.fullmatch(name):
            module, m, n, k, a, w, o = match.groups()
            spans.append((tid, start, end, module, (int(m), int(n), int(k), a, w, o)))
        elif phase := MARKER.match(name):
            phases[tid].append((start, end, phase[1]))
    links = link_kernels(events) if kernels else Counter()
    del events
    for series in (phases, ops):
        for values in series.values():
            values.sort()
    rows = Counter()
    for tid, start, end, module, shape in spans:
        phase = "unscoped"
        markers = phases[tid]
        j = bisect_left(markers, (start + 0.002,)) - 1
        if j >= 0 and markers[j][1] >= end - 0.002:
            phase = markers[j][2]
        cpu = ops[tid]
        i = bisect_left(cpu, (start - 0.002,))
        nested = {}
        while i < len(cpu) and cpu[i][0] <= end:
            if cpu[i][1] <= end + 0.002:
                nested[cpu[i][2]] = None
            i += 1
        rows[shape, module, phase, " > ".join(nested)] += 1
    return rows, kernels, shaped, signatures, links, forwards


def grouped():
    return [set(), set(), set(), set(), set(), 0, 0]


def run(path, out, config, require_profile=False, verify_v41_b1=False):
    v41 = defaultdict(Counter)
    out.mkdir(exist_ok=True, parents=True)
    summary = defaultdict(grouped)
    counts = Counter()
    operators = defaultdict(lambda: [set(), set(), set(), 0])
    gpu_inputs = Counter()
    steps = Counter()
    runs = 0
    failed = 0
    with (
        gzip.open(
            out / "linear_by_layer.csv.gz", "wt", encoding="utf-8-sig", newline=""
        ) as f,
        (out / "trace_coverage.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as index,
    ):
        details = csv.writer(f)
        coverage = csv.writer(index)
        details.writerow(
            KEYS
            + [
                "source",
                "phase",
                "rank",
                "capture_bs",
                "capture_q",
                "module",
                "cpu_ops_in_span",
                "annotation_count",
                "file",
            ]
        )
        coverage.writerow(
            [
                "config",
                "rank",
                "source",
                "capture_bs",
                "capture_q",
                "gpu_kernel_events",
                "ops_with_input_dims",
                "kernels_linked_to_op",
                "kernels_linked_to_input_dims",
                "linear_annotations",
                "distinct_shapes",
                "file",
            ]
        )
        for name, stream in sources(path):
            cfg, rank, kind, bs, q = metadata(name, config or path.stem)
            stats = v41[rank] if verify_v41_b1 and kind == "runtime" else None
            rows, kernels, shaped, signatures, links, forwards = parse_trace(
                stream, stats
            )
            for step, hits in forwards.items():
                steps[(cfg, kind, rank, *step)] += hits
            linked = 0
            linked_dims = 0
            for pair, hits in links.items():
                gpu_inputs[(cfg, kind, rank, bs, q, *pair)] += hits
                op_name, dims = pair[5:7]
                if op_name:
                    linked += hits
                    if dims and any(
                        isinstance(d, list) and d for d in json.loads(dims)
                    ):
                        linked_dims += hits
            if stats is not None:
                stats["files"] += 1
                stats["linked_dims"] += linked_dims
            for sig, hits in signatures.items():
                item = operators[(cfg, kind, *sig)]
                if rank:
                    item[0].add(rank)
                if bs:
                    item[1].add(int(bs))
                if q:
                    item[2].add(int(q))
                item[3] += hits
            if kind.startswith("runtime"):
                runs += 1
                print(
                    f"{rank}: {kernels} kernels, {linked} linked to CPU ops, "
                    f"{linked_dims} linked to op shapes, {shaped} shaped CPU ops"
                )
                if not kernels or not shaped:
                    failed += 1
                    if require_profile:
                        print(
                            f"::error::{name}: GPU kernels={kernels}, shaped CPU ops={shaped}"
                        )
            count = sum(rows.values())
            counts[cfg, kind] += count
            coverage.writerow(
                [
                    cfg,
                    rank,
                    kind,
                    bs,
                    q,
                    kernels,
                    shaped,
                    linked,
                    linked_dims,
                    count,
                    len({key[0] for key in rows}),
                    name,
                ]
            )
            for (shape, module, phase, cpu), n in sorted(rows.items()):
                key = (cfg, *shape)
                phase = phase if kind.startswith("runtime") else ""
                details.writerow([*key, kind, phase, rank, bs, q, module, cpu, n, name])
                info = summary[key]
                info[0].add(
                    f"{kind}:{phase}"
                    if kind.startswith("runtime_c")
                    else phase if kind == "runtime" else kind
                )
                if bs:
                    info[1].add(int(bs))
                info[2].add(rank)
                info[3].add(
                    re.sub(r"\blayers\.\d+\.", "layers.*.", module) or "(unnamed)"
                )
                if cpu:
                    info[4].update(cpu.split(" > "))
                info[5 if kind.startswith("runtime") else 6] += n
    with (out / "linear_shapes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            KEYS
            + [
                "observed_in",
                "capture_bs",
                "ranks",
                "module_patterns",
                "cpu_ops_in_spans",
                "runtime_annotations_all_ranks",
                "capture_annotations_all_ranks",
            ]
        )
        for key, info in sorted(summary.items()):
            lists = [" | ".join(map(str, sorted(s))) for s in info[:5]]
            writer.writerow([*key, *lists, *info[5:]])
    for key in sorted(counts):
        print(*key, "annotations", counts[key])
    print("Unique config, MNK and dtype combinations:", len(summary))
    write_ops(out, operators)
    with (out / "kernel_inputs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "config",
                "source",
                "rank",
                "capture_bs",
                "capture_q",
                "kernel",
                "grid",
                "block",
                "shared_memory",
                "match",
                "cpu_op",
                "op_input_dims",
                "op_input_types",
                "op_input_strides",
                "launches",
            ]
        )
        for pair, count in sorted(gpu_inputs.items()):
            writer.writerow([*pair, count])
    # Each forward step a runtime trace holds: its token count and how many
    # sequences were in prefill and in decode (a mixed step has both).
    with (out / "forward_steps.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "config",
                "source",
                "rank",
                "tokens",
                "prefill_seqs",
                "decode_seqs",
                "steps",
            ]
        )
        for step, count in sorted(steps.items()):
            writer.writerow([*step, count])
    if verify_v41_b1:
        verify_v41(out, v41)
    if not operators:
        raise SystemExit("No profiler events found")
    if require_profile and (not runs or failed):
        raise SystemExit(
            f"Run traces found={runs}, missing kernels or input dims={failed}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", help="Model/config name for flat artifacts")
    parser.add_argument(
        "--require-profile",
        action="store_true",
        help="Fail after writing CSVs if any run trace lacks GPU or shape data",
    )
    parser.add_argument(
        "--verify-v41-b1",
        action="store_true",
        help="Check all TP4 ranks for eager B1 DSpark and standalone V4.1 attention",
    )
    args = parser.parse_args()
    run(args.input, args.output, args.config, args.require_profile, args.verify_v41_b1)
