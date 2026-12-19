# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Chrome trace event encoding accepted by the Perfetto UI."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_utils import indexed, options_checked
from atomrl.insight.core.report_model import encode_json, write_text_atomic


def flow_id(run: str, attempt: Any, kind: str, identity: Any) -> str:
    """Deterministic identities do not collide across attempts or link kinds."""
    return hashlib.sha256(f"{run}/{attempt}/{kind}/{identity}".encode()).hexdigest()[
        :16
    ]


MARKER_US = 1  # duration of the slice a point event is drawn as
# rollout_state gauges drawn as counters; fully_async_rollout emits
# groups_in_flight (groups_inflight is kept for older records).
ROLLOUT_STATE_COUNTERS = (
    "groups_in_flight",
    "groups_inflight",
    "groups_queued",
    "tokens_queued",
)
UNALIGNED_PID_BASE = 100  # separate processes, after the grouped tracks
# Tracks grouped into processes, top to bottom in Perfetto: the controller,
# the learner, rollout groups and engine, weight sync, the active policy
# version, then GPU kernels.
PROCESS_GROUPS = (
    (10, "1 RL controller"),
    (11, "2 learner"),
    (12, "3 rollout groups"),
    (13, "4 weight sync"),
    (14, "5 active policy"),
    (15, "6 GPU"),
    (16, "7 other"),
)


def process_of(lane: str) -> int:
    """The process a track is shown under."""
    if lane == "controller/versions":
        return 14
    if lane.startswith("controller/") and "sync" in lane:
        return 13
    if lane == "controller/update" or lane.endswith("/annotations"):
        return 11
    if lane.startswith("controller/"):
        return 10
    if lane.startswith("rollout/"):
        return 12
    if "/GPU" in lane or "device" in lane:
        return 15
    return 16


def finite(value: Any) -> Any:
    """Trace args as strict JSON: P1 keeps NaN/Inf metrics, so name them."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # "nan", "inf", "-inf"
    if isinstance(value, Mapping):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


class Perfetto:
    """Export semantic tracks by default and raw kernels only on request."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, {"filename", "kernels"})
        self.filename = options.get("filename", "timeline.json")
        self.kernels = options.get("kernels")

    def render(self, context: ReportContext, out_dir: Path) -> None:
        """Use relative microseconds while preserving integer nanoseconds in args."""
        data = indexed(context.datasets[0])
        origin = data.window.start_ns
        events, tracks = [], {}
        unaligned_origins = {}

        def unaligned_span(
            name: str, source: str, clock: str, start: int, end: int
        ) -> None:
            # A separate process is deliberately unrelated to controller time.
            key = (source, clock)
            if key not in unaligned_origins:
                unaligned_origins[key] = (
                    len(unaligned_origins) + UNALIGNED_PID_BASE,
                    start,
                )
                events.append(
                    {
                        "ph": "M",
                        "name": "process_name",
                        "pid": unaligned_origins[key][0],
                        "args": {
                            "name": f"UNALIGNED {source} ({clock}); local origin only"
                        },
                    }
                )
            pid, local_origin = unaligned_origins[key]
            events.append(
                {
                    "ph": "X",
                    "name": name,
                    "pid": pid,
                    "tid": 1,
                    "ts": (start - local_origin) / 1000,
                    "dur": (end - start) / 1000,
                    "args": {
                        "alignment": "unavailable",
                        "original_start_ns": start,
                        "original_end_ns": end,
                        "clock": clock,
                    },
                }
            )

        def track(name: str) -> int:
            if name not in tracks:
                tracks[name] = len(tracks) + 1
                events.append(
                    {
                        "ph": "M",
                        "name": "thread_name",
                        "pid": 1,
                        "tid": tracks[name],
                        "args": {"name": name},
                    }
                )
            return tracks[name]

        def instant(
            name: str, timestamp: int, lane: str, args: Mapping[str, Any]
        ) -> None:
            if origin <= timestamp < data.window.end_ns:
                events.append(
                    {
                        "ph": "i",
                        "s": "t",
                        "name": name,
                        "pid": 1,
                        "tid": track(lane),
                        "ts": (timestamp - origin) / 1000,
                        "args": dict(args),
                    }
                )

        def marker(
            name: str, timestamp: int, lane: str, args: Mapping[str, Any]
        ) -> None:
            # A point event as a 1 us slice: Perfetto binds flow endpoints
            # only to slices, never to instants.
            if origin <= timestamp < data.window.end_ns:
                events.append(
                    {
                        "ph": "X",
                        "name": name,
                        "pid": 1,
                        "tid": track(lane),
                        "ts": (timestamp - origin) / 1000,
                        "dur": MARKER_US,
                        "args": {"original_wall_ns": timestamp, **args},
                    }
                )

        def span(
            name: str, start: int, end: int, lane: str, args: Mapping[str, Any]
        ) -> None:
            left, right = max(origin, start), min(data.window.end_ns, end)
            if right > left:
                events.append(
                    {
                        "ph": "X",
                        "name": name,
                        "pid": 1,
                        "tid": track(lane),
                        "ts": (left - origin) / 1000,
                        "dur": (right - left) / 1000,
                        "args": {
                            "original_start_ns": start,
                            "original_end_ns": end,
                            **args,
                        },
                    }
                )

        originals = {
            (event.source_id, event.sequence_id): event for event in data.raw_records
        }
        for event in data.records:
            raw = originals[(event.source_id, event.sequence_id)]
            args = {
                "source": event.source_id,
                "step": event.step,
                "original_wall_ns": raw.wall_time_ns,
                **event.attrs,
            }
            if (
                event.kind == "span"
                and event.start_ns is not None
                and event.end_ns is not None
            ):
                span(
                    event.name,
                    event.start_ns,
                    event.end_ns,
                    event.source_id + "/stages",
                    {
                        **args,
                        "original_start_ns": raw.start_ns,
                        "original_end_ns": raw.end_ns,
                        "original_clock": raw.clock,
                    },
                )
            elif event.kind == "group":
                start, end = event.attrs.get("submitted_wall_ns"), event.attrs.get(
                    "finished_wall_ns"
                )
                if type(start) is int and type(end) is int:
                    span(
                        "group",
                        start,
                        end,
                        f"rollout/{event.attrs.get('replica')}/groups",
                        args,
                    )
            elif event.kind == "step":
                instant("step", event.wall_time_ns, "controller/steps", args)
            elif event.kind in ("batch", "update", "weight_sync"):
                marker(
                    event.kind + "/" + event.name,
                    event.wall_time_ns,
                    "controller/" + event.kind,
                    args,
                )
                if (
                    event.name == "completed"
                    and event.kind in ("update", "weight_sync")
                    and data.window.contains(event)
                ):
                    version = event.attrs.get(
                        "policy_version"
                        if event.kind == "update"
                        else "activated_version"
                    )
                    if type(version) is int:
                        events.append(
                            {
                                "ph": "C",
                                "name": (
                                    "learner policy version"
                                    if event.kind == "update"
                                    else "rollout policy version"
                                ),
                                "pid": 1,
                                "tid": track("controller/versions"),
                                "ts": (event.wall_time_ns - origin) / 1000,
                                "args": {"version": version},
                            }
                        )
                    if event.kind == "weight_sync" and type(
                        event.attrs.get("duration_s")
                    ) in (int, float):
                        span(
                            "weight_sync",
                            event.wall_time_ns - round(event.attrs["duration_s"] * 1e9),
                            event.wall_time_ns,
                            "controller/sync duration",
                            args,
                        )
            if event.kind in ("engine", "rollout_state"):
                counters = (
                    event.attrs.get("gauges", {})
                    if event.kind == "engine"
                    else {
                        key: value
                        for key, value in event.attrs.items()
                        if key in ROLLOUT_STATE_COUNTERS
                    }
                )
                counters = {
                    key: value
                    for key, value in counters.items()
                    if type(value) in (int, float)
                }
                if event.kind == "engine":
                    preemptions = event.attrs.get("counters", {}).get("preemptions")
                    if type(preemptions) is int:
                        counters["preemptions"] = preemptions
                    if event.attrs.get("reset"):
                        instant(
                            "engine counter reset",
                            event.wall_time_ns,
                            f"rollout/{event.attrs.get('replica')}",
                            args,
                        )
                if counters and data.window.contains(event):
                    events.append(
                        {
                            "ph": "C",
                            "name": event.kind,
                            "pid": 1,
                            "tid": track(
                                f"rollout/{event.attrs.get('replica', 'scheduler')}"
                            ),
                            "ts": (event.wall_time_ns - origin) / 1000,
                            "args": counters,
                        }
                    )

        def link(
            kind: str,
            identity: Any,
            left_ns: int | None,
            right_ns: int | None,
            left_track: str,
            right_track: str,
        ) -> None:
            # Each endpoint must lie inside a slice drawn on its lane: the
            # 1 us marker of a point event, or the group span itself.
            if (
                type(left_ns) is not int
                or type(right_ns) is not int
                or right_ns <= left_ns
                or not origin <= left_ns < data.window.end_ns
                or not origin <= right_ns < data.window.end_ns
            ):
                return
            # One id per arrow; the hash separates kinds, attempts and pairs.
            token = flow_id(
                str(data.manifest.get("run_id")),
                data.manifest.get("attempt_id"),
                kind,
                identity,
            )
            for phase, timestamp, lane in (
                ("s", left_ns, left_track),
                ("f", right_ns, right_track),
            ):
                events.append(
                    {
                        "ph": phase,
                        "name": kind,
                        "cat": "atomrl",
                        "id": token,
                        "pid": 1,
                        "tid": track(lane),
                        "ts": (timestamp - origin) / 1000,
                        **({"bp": "e"} if phase == "f" else {}),
                    }
                )

        def at(event: Any) -> int | None:
            return event.wall_time_ns if event is not None else None

        def group_bounds(group: Any) -> tuple[int, int] | None:
            start = group.attrs.get("submitted_wall_ns") if group else None
            end = group.attrs.get("finished_wall_ns") if group else None
            if type(start) is int and type(end) is int and end > start:
                return start, end
            return None

        linked_syncs: set[tuple[str, int]] = set()
        for update_id, update in data.correlation.updates.items():
            started = data.correlation.update_starts.get(update_id)
            if started and started.wall_time_ns <= update.wall_time_ns:
                span(
                    "learner update",
                    started.wall_time_ns,
                    update.wall_time_ns,
                    "controller/update",
                    {
                        "update_id": update_id,
                        "policy_version": update.attrs.get("policy_version"),
                    },
                )
            batch = data.correlation.batches.get(update.attrs.get("batch_id"))
            link(
                "batch-update",
                update_id,
                at(batch),
                at(update),
                "controller/batch",
                "controller/update",
            )
            published = data.correlation.published.get(update_id)
            link(
                "update-sync",
                update_id,
                at(update),
                at(published),
                "controller/update",
                "controller/weight_sync",
            )
            # Several updates can be published by one sync: one arrow per sync.
            if published is None:
                continue
            identity = (published.source_id, published.sequence_id)
            if identity in linked_syncs:
                continue
            linked_syncs.add(identity)
            version = published.attrs.get("activated_version")
            duration = published.attrs.get("duration_s")
            # Groups can start on the new version before the controller records
            # completion, so the arrow leaves the sync's duration span at its
            # start (or its completed marker when the duration is unknown).
            timed = type(duration) in (int, float) and duration > 0
            began = published.wall_time_ns - (round(duration * 1e9) if timed else 0)
            # The version is active once a rollout group starts on it; with no
            # such group the arrow is dropped rather than drawn zero-length.
            first = min(
                (
                    (bounds[0], group)
                    for group in data.correlation.groups.values()
                    if type(version) is int
                    and group.attrs.get("start_version") == version
                    and (bounds := group_bounds(group))
                    and bounds[0] >= began
                ),
                key=lambda item: item[0],
                default=None,
            )
            if first is not None:
                link(
                    "sync-activated-version",
                    identity,
                    began,
                    first[0],
                    "controller/sync duration" if timed else "controller/weight_sync",
                    f"rollout/{first[1].attrs.get('replica')}/groups",
                )
        for group_id, batches in data.correlation.group_batches.items():
            group = data.correlation.groups.get(group_id)
            bounds = group_bounds(group)
            for batch_id in batches:
                link(
                    "group-batch",
                    (group_id, batch_id),
                    # Inside the group span, as close to its end as 1 us allows.
                    max(bounds[0], bounds[1] - MARKER_US * 1000) if bounds else None,
                    at(data.correlation.batches.get(batch_id)),
                    f"rollout/{group.attrs.get('replica') if group else 'unknown'}/groups",
                    "controller/batch",
                )
        sync_analysis = context.results.get("weight_sync")
        if sync_analysis:
            for row in sync_analysis.values.get("tables", {}).get("weight_sync", []):
                instant(
                    "sync phase measurements",
                    row["wall_time_ns"],
                    "controller/sync phases",
                    {
                        "sync_id": row["sync_id"],
                        "backend": row["backend"],
                        "phase_seconds": row["phases"],
                        "timing": "durations reported at sync completion; start times and overlap are unknown",
                    },
                )
        kernels = context.results.get("kernels")
        if kernels:
            for row in kernels.values.get("details", {}).get("busy_tracks", []):
                span(
                    "observed GPU busy",
                    row["start_ns"],
                    row["end_ns"],
                    row["device"],
                    {"coverage": "observed_only"},
                )
        for annotation in data.annotations():
            start = data.alignment.convert(
                annotation.source_id, annotation.start_ns, annotation.clock
            )
            end = data.alignment.convert(
                annotation.source_id, annotation.end_ns, annotation.clock
            )
            if start and end:
                span(
                    annotation.name,
                    start[0],
                    end[0],
                    annotation.source_id + "/annotations",
                    {},
                )
            else:
                unaligned_span(
                    annotation.name,
                    annotation.source_id,
                    annotation.clock,
                    annotation.start_ns,
                    annotation.end_ns,
                )
        if self.kernels is not None:
            window = data._window(self.kernels)
            for kernel in data.kernel_intervals():
                start = data.alignment.convert(
                    kernel.source_id, kernel.start_ns, kernel.clock
                )
                end = data.alignment.convert(
                    kernel.source_id, kernel.end_ns, kernel.clock
                )
                if start and end and window.start_ns <= start[0] < window.end_ns:
                    span(
                        kernel.name,
                        start[0],
                        end[0],
                        f"{kernel.source_id}/GPU{kernel.device}",
                        {},
                    )
                elif start is None or end is None:
                    # Native step selection is impossible without a clock mapping.
                    unaligned_span(
                        kernel.name,
                        kernel.source_id,
                        kernel.clock,
                        kernel.start_ns,
                        kernel.end_ns,
                    )
        for event in data.unaligned_events:
            if event.start_ns is not None and event.end_ns is not None:
                unaligned_span(
                    event.name,
                    event.source_id,
                    event.clock or "unknown",
                    event.start_ns,
                    event.end_ns,
                )
        # Every aligned track was drawn under pid 1; move each to its layer's
        # process so Perfetto shows RL steps over rollout over learner over GPU.
        lanes = {tid: lane for lane, tid in tracks.items()}
        for item in events:
            if item.get("pid") == 1 and item.get("tid") in lanes:
                item["pid"] = process_of(lanes[item["tid"]])
        used = {process_of(lane) for lane in tracks}
        for pid, title in PROCESS_GROUPS:
            if pid in used:
                events.append(
                    {
                        "ph": "M",
                        "name": "process_name",
                        "pid": pid,
                        "args": {"name": title},
                    }
                )
                events.append(
                    {
                        "ph": "M",
                        "name": "process_sort_index",
                        "pid": pid,
                        "args": {"sort_index": pid},
                    }
                )
        for lane, tid in tracks.items():
            events.append(
                {
                    "ph": "M",
                    "name": "thread_sort_index",
                    "pid": process_of(lane),
                    "tid": tid,
                    "args": {"sort_index": tid},
                }
            )
        events = [finite(item) for item in events]
        write_text_atomic(
            out_dir / self.filename,
            encode_json(
                {
                    "traceEvents": events,
                    "displayTimeUnit": "ms",
                    "metadata": {
                        "controller_origin_ns": origin,
                        "unavailable_clocks": "separate UNALIGNED processes use independent local origins; no cross-source timing or step filtering",
                        "unaligned_origins": [
                            {
                                "source": key[0],
                                "clock": key[1],
                                "pid": value[0],
                                "origin_ns": value[1],
                            }
                            for key, value in unaligned_origins.items()
                        ],
                        "window": data.window.to_dict(),
                    },
                }
            )
            + "\n",
        )
