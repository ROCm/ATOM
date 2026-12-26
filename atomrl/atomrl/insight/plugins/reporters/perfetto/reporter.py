# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Chrome trace event encoding accepted by the Perfetto UI."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.api.stages import SPAN_SYNC_DRAIN, SPAN_SYNC_PAUSE
from atomrl.insight.core.analysis_utils import (
    indexed,
    number,
    options_checked,
    snapshot_time_ns,
)
from atomrl.insight.core.report_model import encode_json, write_text_atomic


def flow_id(run: str, attempt: Any, kind: str, identity: Any) -> str:
    """Deterministic identities do not collide across attempts or link kinds."""
    return hashlib.sha256(f"{run}/{attempt}/{kind}/{identity}".encode()).hexdigest()[
        :16
    ]


MARKER_US = 1  # duration of the slice a point event is drawn as
# rollout_state gauges drawn as counters.
ROLLOUT_STATE_COUNTERS = ("groups_in_flight", "groups_queued", "tokens_queued")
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


class Lanes:
    """Splits a track whose slices overlap into lanes whose slices don't.

    A trace track is a stack: a slice that starts inside another and outlives
    it can't be drawn, and a flow endpoint binds to whichever slice is on top
    at its timestamp. Overlapping work therefore needs a lane each. Slices
    must arrive in start order.
    """

    def __init__(self) -> None:
        self._ends: dict[str, list[int]] = defaultdict(list)

    def place(self, track: str, start_ns: int, end_ns: int) -> str:
        """The first lane of ``track`` that is free for the whole slice."""
        ends = self._ends[track]
        # Leave a gap of one tick, so that touching slices never share an
        # endpoint's timestamp.
        lane = next(
            (i for i, end in enumerate(ends) if start_ns >= end + MARKER_US * 1000),
            len(ends),
        )
        if lane == len(ends):
            ends.append(end_ns)
        else:
            ends[lane] = end_ns
        return f"{track}/{lane}"


def span_lane(name: str, source: str) -> str:
    """The track of a recorded span.

    The engine stays paused until a sync has resumed it, so the pause outlives
    ``update_weights`` and can't share the stages' track.
    """
    if name in (SPAN_SYNC_DRAIN, SPAN_SYNC_PAUSE):
        return f"{source}/rollout sync"
    return f"{source}/stages"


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
        unaligned: list[tuple[int, int, str, str, str]] = []
        lanes = Lanes()
        group_tracks: dict[tuple[Any, Any], str] = {}
        recorded_reads = 0

        def draw_unaligned(
            start: int, end: int, source: str, clock: str, name: str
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
            lane = lanes.place(f"unaligned/{pid}", start, end)
            events.append(
                {
                    "ph": "X",
                    "name": name,
                    "pid": pid,
                    "tid": int(lane.rsplit("/", 1)[1]) + 1,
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

        def group_bounds(group: Any) -> tuple[int, int] | None:
            start = group.attrs.get("submitted_wall_ns") if group else None
            end = group.attrs.get("finished_wall_ns") if group else None
            if type(start) is int and type(end) is int and end > start:
                return start, end
            return None

        def group_track(group: Any) -> str:
            return group_tracks[group.attrs.get("replica"), group.attrs.get("group_id")]

        def drawn(start: int, end: int) -> bool:
            return min(data.window.end_ns, end) > max(origin, start)

        # Concurrent groups of a replica each get a lane, so a group's flow
        # endpoints can only bind to that group.
        for start, end, group in sorted(
            (
                (*bounds, event)
                for event in data.events("group")
                if (bounds := group_bounds(event)) and drawn(*bounds)
            ),
            key=lambda item: item[:2],
        ):
            replica = group.attrs.get("replica")
            group_tracks[replica, group.attrs.get("group_id")] = lanes.place(
                f"rollout/{replica}/groups", start, end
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
                    span_lane(event.name, event.source_id),
                    {
                        **args,
                        "original_start_ns": raw.start_ns,
                        "original_end_ns": raw.end_ns,
                        "original_clock": raw.clock,
                    },
                )
            elif event.kind == "group":
                bounds = group_bounds(event)
                if bounds and drawn(*bounds):
                    span("group", *bounds, group_track(event), args)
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
                # An engine snapshot belongs where the server read it, as in
                # the rollout analyzer, not where the poll recorded it.
                timestamp, name = event.wall_time_ns, "rollout_state"
                if event.kind == "engine":
                    timestamp, known = snapshot_time_ns(event)
                    recorded_reads += not known
                    # Perfetto keys a counter by process and name, not by
                    # thread, so the name says which replica it is.
                    name = f"engine/replica-{event.attrs.get('replica', 'unknown')}"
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
                    key: value for key, value in counters.items() if number(value)
                }
                if event.kind == "engine":
                    preemptions = event.attrs.get("counters", {}).get("preemptions")
                    if type(preemptions) is int:
                        counters["preemptions"] = preemptions
                    if event.attrs.get("reset"):
                        instant(
                            "engine counter reset",
                            timestamp,
                            f"rollout/{event.attrs.get('replica')}",
                            args,
                        )
                if counters and origin <= timestamp < data.window.end_ns:
                    events.append(
                        {
                            "ph": "C",
                            "name": name,
                            "pid": 1,
                            "tid": track(
                                f"rollout/{event.attrs.get('replica', 'scheduler')}"
                            ),
                            "ts": (timestamp - origin) / 1000,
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
                    and drawn(*bounds)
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
                    group_track(first[1]),
                )
        for group_id, batches in data.correlation.group_batches.items():
            group = data.correlation.groups.get(group_id)
            bounds = group_bounds(group)
            if bounds is None or not drawn(*bounds):
                continue
            for batch_id in batches:
                link(
                    "group-batch",
                    (group_id, batch_id),
                    # Inside the group span, as close to its end as 1 us allows.
                    max(bounds[0], bounds[1] - MARKER_US * 1000),
                    at(data.correlation.batches.get(batch_id)),
                    group_track(group),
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
                unaligned.append(
                    (
                        annotation.start_ns,
                        annotation.end_ns,
                        annotation.source_id,
                        annotation.clock,
                        annotation.name,
                    )
                )
        if self.kernels is not None:
            window = data._window(self.kernels)
            aligned = []
            for kernel in data.kernel_intervals():
                start = data.alignment.convert(
                    kernel.source_id, kernel.start_ns, kernel.clock
                )
                end = data.alignment.convert(
                    kernel.source_id, kernel.end_ns, kernel.clock
                )
                if start and end and window.start_ns <= start[0] < window.end_ns:
                    aligned.append(
                        (
                            start[0],
                            end[0],
                            f"{kernel.source_id}/GPU{kernel.device}",
                            kernel.name,
                        )
                    )
                elif start is None or end is None:
                    # Native step selection is impossible without a clock mapping.
                    unaligned.append(
                        (
                            kernel.start_ns,
                            kernel.end_ns,
                            kernel.source_id,
                            kernel.clock,
                            kernel.name,
                        )
                    )
            # A GPU runs kernels of several queues at once.
            for start_ns, end_ns, device, name in sorted(aligned):
                span(name, start_ns, end_ns, lanes.place(device, start_ns, end_ns), {})
        for event in data.unaligned_events:
            if event.start_ns is not None and event.end_ns is not None:
                unaligned.append(
                    (
                        event.start_ns,
                        event.end_ns,
                        event.source_id,
                        event.clock or "unknown",
                        event.name,
                    )
                )
        for item in sorted(unaligned):
            draw_unaligned(*item)
        # Every aligned track was drawn under pid 1; move each to its layer's
        # process so Perfetto shows RL steps over rollout over learner over GPU.
        lane_of = {tid: lane for lane, tid in tracks.items()}
        for item in events:
            if item.get("pid") == 1 and item.get("tid") in lane_of:
                item["pid"] = process_of(lane_of[item["tid"]])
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
                        # Drawn when the controller recorded them: the
                        # server's read time is missing or unaligned.
                        "engine_snapshots_at_recording_time": recorded_reads,
                        "window": data.window.to_dict(),
                    },
                }
            )
            + "\n",
        )
