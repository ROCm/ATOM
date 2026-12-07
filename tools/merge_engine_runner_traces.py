# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Align an EngineCore capture and its local ModelRunners for Perfetto."""

import argparse
import gzip
import json
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import count, pairwise
from pathlib import Path

_CLOCK_START = "ATOM::profiler/clock_anchor"
_CLOCK_END = "ATOM::profiler/clock_anchor_end"
_SIDECAR_SUFFIX = ".clock.json"
_ENGINE = "ATOM::engine/"
_STEP = "_process_engine_step"
_FORWARDS = (
    "runner_mgr.call_func/forward",
    "runner_mgr.call_func/prefill_forward",
    "_execute_dummy_batch",
)
_GPU_ACTIVITY = {"kernel", "gpu_memcpy", "gpu_memset"}


def trace_events(path):
    """Read Kineto's traceEvents array with bounded memory."""
    decoder = json.JSONDecoder()
    chunk_size = 1024 * 1024
    with gzip.open(path, "rt", encoding="utf-8") as source:
        buffer = ""
        pos = 0

        def refill():
            nonlocal buffer, pos
            chunk = source.read(chunk_size)
            buffer, pos = buffer[pos:] + chunk, 0
            return bool(chunk)

        def peek():
            nonlocal pos
            while True:
                while pos < len(buffer) and buffer[pos].isspace():
                    pos += 1
                if pos < len(buffer):
                    return buffer[pos]
                if not refill():
                    raise ValueError(f"{path}: unexpected end of trace")

        def expect(char):
            nonlocal pos
            if peek() != char:
                raise ValueError(f"{path}: expected {char!r} in trace")
            pos += 1

        def value():
            nonlocal pos
            peek()
            while True:
                try:
                    result, end = decoder.raw_decode(buffer, pos)
                    if end < len(buffer):
                        pos = end
                        return result
                except json.JSONDecodeError:
                    pass
                if not refill():
                    raise ValueError(f"{path}: incomplete or invalid JSON value")

        expect("{")
        while peek() != "}":
            key = value()
            expect(":")
            if key == "traceEvents":
                break
            value()
            if peek() != ",":
                raise ValueError(f"{path}: missing traceEvents")
            expect(",")
        expect("[")
        while peek() != "]":
            event = value()
            if not isinstance(event, dict):
                raise TypeError(f"{path}: trace event must be an object")
            yield event
            if peek() == "]":
                break
            expect(",")


@dataclass
class CaptureTrace:
    path: Path
    clock: dict

    def offset_and_error(self):
        end = self.clock["end"]
        start_name = self.clock.get("event_name", _CLOCK_START)
        end_name = end.get("event_name", _CLOCK_END)
        anchors = {}
        for event in trace_events(self.path):
            name = event.get("name")
            if event.get("ph") == "X" and name in (start_name, end_name):
                if name in anchors:
                    raise ValueError(f"{self.path}: duplicate {name}")
                anchors[name] = event["ts"]
        if len(anchors) != 2:
            raise ValueError(f"{self.path}: missing profiler clock anchors")
        offset = self.clock["monotonic_ns"] / 1000 - anchors[start_name]
        end_offset = end["monotonic_ns"] / 1000 - anchors[end_name]
        uncertainty = (self.clock["uncertainty_ns"] + end["uncertainty_ns"]) / 1000
        return offset, abs(end_offset - offset) + uncertainty

    @property
    def name(self):
        dp = self.clock["dp_rank"]
        prefix = "" if dp is None else f"dp{dp} "
        if self.clock["role"] == "engine":
            return f"{prefix}EngineCore"
        return f"{prefix}Runner tp{self.clock['tp_rank']}"


def captures(root):
    groups = defaultdict(list)
    for path in sorted(root.rglob("*.pt.trace.json.gz.clock.json")):
        clock = json.loads(path.read_text(encoding="utf-8"))
        capture_id = clock["capture_id"]
        if capture_id is not None:
            if not isinstance(capture_id, str) or not capture_id.isalnum():
                raise ValueError(f"{path}: invalid capture id")
            trace = path.with_name(path.name.removesuffix(_SIDECAR_SUFFIX))
            if not trace.is_file():
                raise ValueError(f"{path}: trace file is missing")
            groups[capture_id].append(CaptureTrace(trace, clock))

    for capture_id, traces in groups.items():
        engines = [trace for trace in traces if trace.clock["role"] == "engine"]
        if len(engines) != 1:
            raise ValueError(f"{capture_id}: expected one EngineCore trace")
        engine = engines[0]
        # Runners on other nodes (multinode TP) share the capture but not the clock.
        runners = sorted(
            (
                trace
                for trace in traces
                if trace.clock["role"] == "runner"
                and trace.clock["hostname"] == engine.clock["hostname"]
            ),
            key=lambda trace: trace.clock["tp_rank"],
        )
        expected = engine.clock["expected_runners"]
        if len(runners) != expected:
            raise ValueError(
                f"{capture_id}: found {len(runners)} ModelRunner traces, expected {expected}"
            )
        if len({runner.clock["tp_rank"] for runner in runners}) != len(runners):
            raise ValueError(f"{capture_id}: duplicate ModelRunner ranks")
        for runner in runners:
            for field in ("dp_rank", "pp_rank"):
                if runner.clock[field] != engine.clock[field]:
                    raise ValueError(
                        f"{capture_id}: EngineCore and Runner differ in {field}"
                    )
        yield capture_id, engine, runners


def remap_ids(event, trace_pid, threads, next_id, ids):
    original_pid = event.get("pid")
    event["pid"] = trace_pid
    if "tid" in event:
        key = original_pid, event["tid"]
        event["tid"] = threads.setdefault(key, len(threads) + 1)

    def mapped_id(scope, value):
        key = scope, value
        if key not in ids:
            ids[key] = next(next_id)
        return ids[key]

    for field in ("id", "bind_id"):
        if field in event:
            event[field] = mapped_id(None, event[field])
    if "id2" in event:
        event["id2"] = {
            scope: mapped_id(original_pid if scope == "local" else None, value)
            for scope, value in event["id2"].items()
        }


def aligned_events(trace, pid, offset, bounds, next_id):
    yield {
        "name": "process_name",
        "ph": "M",
        "pid": pid,
        "tid": 0,
        "args": {"name": trace.name},
    }
    threads, ids = {}, {}
    for event in trace_events(trace.path):
        if event.get("ph") == "M":
            if event.get("name") in {
                "process_name",
                "process_labels",
                "process_sort_index",
            }:
                continue
            event.pop("ts", None)
        elif "ts" in event:
            event["ts"] += offset
            if bounds is not None:
                begin, end = bounds
                start = event["ts"]
                if event.get("ph") == "X":
                    stop = start + event["dur"]
                    if stop <= begin or start >= end:
                        continue
                    event["ts"] = max(begin, start)
                    event["dur"] = min(end, stop) - event["ts"]
                elif not begin <= start < end:
                    continue
        remap_ids(event, pid, threads, next_id, ids)
        yield event


def union(intervals):
    result = []
    for begin, end in sorted(intervals):
        if result and begin <= result[-1][1]:
            result[-1] = result[-1][0], max(end, result[-1][1])
        else:
            result.append((begin, end))
    return result


class Intervals:
    def __init__(self, intervals):
        self.intervals = union(intervals)
        self.ends = [end for _, end in self.intervals]

    def within(self, begin, end):
        index = bisect_right(self.ends, begin)
        while index < len(self.intervals):
            left, right = self.intervals[index]
            if left >= end:
                break
            yield max(left, begin), min(right, end)
            index += 1

    def duration(self, begin, end):
        return sum(right - left for left, right in self.within(begin, end))


class StepSummary:
    def __init__(self):
        self.phases = defaultdict(list)
        self.gpu = []
        self.active_gpu_ranks = set()

    def add(self, event, engine):
        if event.get("ph") != "X" or event["dur"] <= 0:
            return
        begin = event["ts"]
        end = begin + event["dur"]
        if engine:
            if (name := event["name"]).startswith(_ENGINE):
                self.phases[name.removeprefix(_ENGINE)].append((begin, end))
        elif event.get("cat") in _GPU_ACTIVITY:
            self.gpu.append((begin, end))
            self.active_gpu_ranks.add(event["pid"])

    def report(self, anchor, runner_count):
        steps = sorted(self.phases.pop(_STEP, []))
        forward = Intervals([s for name in _FORWARDS for s in self.phases[name]])
        steps = [(a, b) for a, b in steps if forward.duration(a, b)]
        phases = {phase: Intervals(spans) for phase, spans in self.phases.items()}
        gpu = Intervals(self.gpu)
        have_gpu = len(self.active_gpu_ranks) == runner_count

        def idle(begin, end):
            return end - begin - gpu.duration(begin, end) if have_gpu else None

        result = []
        for (_, start), (_, end) in pairwise(steps):
            step_phases = {}
            for phase, intervals in phases.items():
                spans = list(intervals.within(start, end))
                if spans:
                    step_phases[phase] = {
                        "cpu_us": sum(b - a for a, b in spans),
                        "gpu_idle_overlap_us": (
                            sum(idle(a, b) for a, b in spans) if have_gpu else None
                        ),
                    }
            result.append(
                {
                    "start_ms": (start - anchor) / 1000,
                    "duration_us": end - start,
                    "gpu_idle_us": idle(start, end),
                    "phases": step_phases,
                }
            )
        return result


def merge(engine, runners, stem, window=None, summary=False):
    """Write `<stem>.json.gz` (and `<stem>.summary.json`); returns the anchor error."""
    traces = [engine, *runners]
    offsets, errors = zip(*(trace.offset_and_error() for trace in traces))
    alignment_error_us = errors[0] + max(errors[1:])
    if alignment_error_us >= 100:
        raise ValueError(
            f"{engine.path}: clock anchor error {alignment_error_us:.1f} us "
            "exceeds the 100 us limit"
        )

    anchor = engine.clock["monotonic_ns"] / 1000
    bounds = (
        None
        if window is None
        else (
            anchor + window[0] * 1000,
            anchor + (window[0] + window[1]) * 1000,
        )
    )
    stats = StepSummary() if summary else None
    output = stem.with_name(stem.name + ".json.gz")
    temporary = stem.with_name(stem.name + ".json.gz.tmp")
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as dest:
            dest.write('{"traceEvents":[\n')
            separator = ""
            next_id = count(1)
            for pid, (trace, offset) in enumerate(zip(traces, offsets), 1):
                for event in aligned_events(trace, pid, offset, bounds, next_id):
                    dest.write(separator)
                    dest.write(json.dumps(event, separators=(",", ":")))
                    separator = ",\n"
                    if stats is not None:
                        stats.add(event, engine=pid == 1)
            dest.write('\n],"displayTimeUnit":"ms"}\n')
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    if stats is not None:
        report = {
            "alignment_error_us": alignment_error_us,
            "steps": stats.report(anchor, len(runners)),
        }
        stem.with_name(stem.name + ".summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    return alignment_error_us


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="profile root (including prefill/decode)"
    )
    parser.add_argument("--output-dir", type=Path, help="defaults to <root>/merged")
    parser.add_argument(
        "--window",
        type=float,
        nargs=2,
        metavar=("START_MS", "LENGTH_MS"),
        help="crop relative to the EngineCore start anchor",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="write step-to-step phase and GPU idle overlaps next to each trace",
    )
    args = parser.parse_args()
    if args.window and (
        not all(map(math.isfinite, args.window)) or args.window[1] <= 0
    ):
        parser.error("--window requires a finite start and a positive finite length")
    try:
        output_dir = args.output_dir or args.root / "merged"
        count = 0
        for capture_id, engine, runners in captures(args.root):
            output_dir.mkdir(parents=True, exist_ok=True)
            dp = engine.clock["dp_rank"]
            stem = output_dir / (capture_id if dp is None else f"dp{dp}_{capture_id}")
            error = merge(engine, runners, stem, args.window, args.summary)
            print(f"{stem}.json.gz ({error:.1f} us clock anchor error)")
            count += 1
        if not count:
            raise ValueError(f"{args.root}: no framework captures with clock sidecars")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
