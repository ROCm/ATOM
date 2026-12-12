#!/usr/bin/env python3
"""Compare RapidServe decode steps that ran solo against those that overlapped prefill.

A rapidserve decode step runs either alongside a prefill forward on the same
GPU or by itself, and `DecodeEngineCore` stamps which on every step's trace
label as ``ov=1`` / ``ov=0`` (see `atom/model_engine/run_labels.py`). This
groups the real ``decode[...]`` steps of one or more traces by that bit and
reports GPU time per step, so the cost of sharing the device is a number
rather than an impression.

Grouping is by the CUDAGraph batch size, not the scheduled one. ``bs=117/128``
replays the 128-wide graph, so 117 and 124 run identical kernels and only the
second number predicts cost; collapsing them by scheduled batch would compare
steps that never differed.

``sk`` (sum of KV lengths, from ``ATOM_ENABLE_DETAILED_ANNOTATION=1``) is
reported beside it because batch size alone does not make two steps
comparable: for MLA decode the KV length dominates, so a time delta between
two regimes at different ``sk`` is context drift, not contention.

Usage:
    python3 tools/split_trace_by_regime.py <trace.pt.trace.json.gz> [more...]
    python3 tools/split_trace_by_regime.py --top 10 <trace...>
"""

from __future__ import annotations

import argparse
import bisect
import os
import re
import sys
from collections import defaultdict
from typing import Any

# Standalone script in a non-package directory: make the sibling importable so
# kernel attribution is literally the same code `parse_trace.py` uses, rather
# than a second implementation of it that can drift.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parse_trace import event_end, load_events  # noqa: E402

# Real decode steps only. `dummy_decode[` does not start with `decode[`, so the
# anchor excludes the DP-sync dummies -- of which rapidserve produces many.
REAL_DECODE = re.compile(r"^decode\[")
# \b on every key, because the label's field names are SUFFIXES of each other:
# `sqsk=28000000000 sk=4000000` makes a bare `sk=(\d+)` match inside `sqsk=`
# and report the attention product as the KV sum -- four orders of magnitude
# wrong, in the one column used to decide whether a comparison is valid at all.
BS = re.compile(r"\bbs=(\d+)(?:/(\d+))?")
SK = re.compile(r"\bsk=(\d+)")
OV = re.compile(r"\bov=(\d)")

REGIME = {"0": "solo", "1": "overlap"}


def cpu_decode_steps(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The CPU-side annotation for each real decode step, in time order.

    Excludes ``gpu_user_annotation``, which kineto projects onto the GPU track
    under the SAME name: counting both would report every step twice. The GPU
    projection is still what times the step -- `decode_gpu_window` looks it up
    by ``External id`` -- it is just not the step list.
    """
    return sorted(
        (
            e
            for e in events
            if e.get("ph") == "X"
            and e.get("cat") != "gpu_user_annotation"
            and REAL_DECODE.match(str(e.get("name", "")))
        ),
        key=lambda e: e["ts"],
    )


def graph_bs(label: str) -> int:
    """The batch size actually replayed: the graph width, not the scheduled one."""
    m = BS.search(label)
    if not m:
        return -1
    return int(m.group(2) or m.group(1))


def busy_time(kernels: list[dict[str, Any]]) -> float:
    """Union of the kernel intervals -- how long the GPU was busy at all.

    Distinct from their sum: concurrent kernels on different streams (a draft
    pass beside the target forward) are counted once here and twice there, and
    the gap between the two numbers is how much of the step actually overlapped
    itself.
    """
    spans = sorted(
        (float(k["ts"]), float(k["ts"]) + float(k["dur"])) for k in kernels
    )
    total = 0.0
    cur_start = cur_end = None
    for start, end in spans:
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start
    return total


def index_trace(events: list[dict[str, Any]]) -> tuple[dict, list, list]:
    """Index what the per-step lookups need, in ONE pass.

    `parse_trace`'s `decode_gpu_window` and `replay_kernels_in_window` each
    rescan the whole event list per step. That is fine for the handful of
    steps it looks at, and quadratic here: a real whole-run trace is ~2k
    decode steps over ~11M events, which does not finish. Same semantics,
    indexed -- GPU annotations by ``External id``, kernels sorted once so the
    window is a pair of bisects.
    """
    gpu_by_ext: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    kernels: list[dict[str, Any]] = []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if cat == "gpu_user_annotation":
            ext = (e.get("args") or {}).get("External id")
            if ext is not None:
                gpu_by_ext[ext].append(e)
        elif cat == "kernel" and "dur" in e:
            kernels.append(e)
    kernels.sort(key=lambda e: float(e["ts"]))
    return gpu_by_ext, kernels, [float(k["ts"]) for k in kernels]


def step_gpu_window(
    step: dict[str, Any], gpu_by_ext: dict
) -> tuple[float, float] | None:
    """The GPU-side span of one decode step, or None if it has no projection.

    A step projects onto the GPU track as one or more `gpu_user_annotation`
    sharing its ``External id``; the step's GPU span is their extent.

    Returns None rather than falling back to the CPU span, which
    `parse_trace.decode_gpu_window` does. That fallback is right for its
    caller -- one hand-picked step, where a rough window beats no window --
    and quietly destructive here, where the result is averaged. The CPU span
    closes once the LAUNCHES are done, so a step without a projection
    contributes ~0 us and ~0 kernels to its group's mean. Measured on a real
    whole-run trace: 271 of 2016 steps had no projection, concentrated in the
    solo rows, dragging solo means down and inflating the overlap ratio they
    are compared against. Counted and excluded instead, and the count is
    reported so a trace that is mostly fallback cannot pass for a clean one.
    """
    anns = gpu_by_ext.get((step.get("args") or {}).get("External id"))
    if not anns:
        return None
    return min(float(a["ts"]) for a in anns), max(event_end(a) for a in anns)


def collect(paths: list[str]) -> tuple[dict, dict, dict]:
    """Return (per-group step rows, per-group kernel totals, per-group skipped)."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    kernel_us: dict[tuple[str, int], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    skipped: dict[tuple[str, int], int] = defaultdict(int)
    for path in paths:
        events = load_events(path)
        gpu_by_ext, kernels, k_ts = index_trace(events)
        for step in cpu_decode_steps(events):
            label = str(step["name"])
            ov = OV.search(label)
            sk = SK.search(label)
            key = (ov.group(1) if ov else "?", graph_bs(label))
            window_span = step_gpu_window(step, gpu_by_ext)
            if window_span is None:
                skipped[key] += 1
                continue
            start, end = window_span
            # `start <= ts < end`, matching replay_kernels_in_window.
            lo = bisect.bisect_left(k_ts, start)
            hi = bisect.bisect_left(k_ts, end)
            window = kernels[lo:hi]
            groups[key].append(
                {
                    "sum_us": sum(float(k["dur"]) for k in window),
                    "busy_us": busy_time(window),
                    "kernels": len(window),
                    "sk": int(sk.group(1)) if sk else None,
                }
            )
            for k in window:
                kernel_us[key][str(k["name"])] += float(k["dur"])
    return groups, kernel_us, skipped


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def report(groups: dict, kernel_us: dict, skipped: dict, top: int) -> None:
    header = (
        f"{'regime':>8} {'graph_bs':>9} {'steps':>6} "
        f"{'busy_us':>10} {'sum_us':>10} {'kernels':>8} {'sk':>14}"
    )
    print(header)
    print("-" * len(header))
    for key in sorted(groups, key=lambda k: (k[1], k[0])):
        rows = groups[key]
        sks = [r["sk"] for r in rows if r["sk"] is not None]
        print(
            f"{REGIME.get(key[0], 'unknown'):>8} {key[1]:>9} {len(rows):>6} "
            f"{mean([r['busy_us'] for r in rows]):>10,.0f} "
            f"{mean([r['sum_us'] for r in rows]):>10,.0f} "
            f"{mean([float(r['kernels']) for r in rows]):>8,.0f} "
            f"{(f'{mean(sks):,.0f}' if sks else 'n/a'):>14}"
        )

    if top:
        for key in sorted(kernel_us, key=lambda k: (k[1], k[0])):
            n_steps = len(groups[key])
            print(
                f"\ntop {top} kernels — {REGIME.get(key[0], 'unknown')} "
                f"bs={key[1]} ({n_steps} steps, us/step)"
            )
            ranked = sorted(kernel_us[key].items(), key=lambda kv: -kv[1])
            for name, total in ranked[:top]:
                print(f"  {total / n_steps:>10,.1f}  {name}")

    total_skipped = sum(skipped.values())
    if total_skipped:
        per_group = ", ".join(
            f"{REGIME.get(k[0], k[0])}/bs{k[1]}={v}"
            for k, v in sorted(skipped.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        )
        print(
            f"\nNOTE: {total_skipped} step(s) excluded for having no GPU "
            f"annotation to time against ({per_group}). Their CPU span closes "
            "once the launches are done, so including them would contribute "
            "~0 us and pull the mean down."
        )
    if any(k[0] == "?" for k in groups):
        print(
            "\nNOTE: steps with no ov= field. Either not a rapidserve decode "
            "trace, or captured by a build that does not stamp the regime."
        )
    if not any(r["sk"] is not None for rows in groups.values() for r in rows):
        print(
            "\nNOTE: no sk= field. Relaunch with ATOM_ENABLE_DETAILED_ANNOTATION=1 "
            "to compare the regimes at matched CONTEXT; batch size alone does "
            "not make two decode steps comparable."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare rapidserve decode steps by prefill-overlap regime."
    )
    parser.add_argument("traces", nargs="+", help="*.pt.trace.json[.gz] files")
    parser.add_argument(
        "--top",
        type=int,
        default=0,
        help="Also list the N costliest kernels per regime (default: 0, off).",
    )
    args = parser.parse_args(argv)
    groups, kernel_us, skipped = collect(args.traces)
    if not groups:
        print("No real decode[...] steps found. Dummy-only trace, or a prefill one?")
        return 1
    report(groups, kernel_us, skipped, args.top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
