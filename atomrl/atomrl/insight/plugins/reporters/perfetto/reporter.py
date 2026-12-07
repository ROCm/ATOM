# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Chrome trace event encoding accepted by the Perfetto UI."""

from __future__ import annotations

import hashlib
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

        for event in data.records:
            args = {
                "source": event.source_id,
                "step": event.step,
                "original_wall_ns": event.wall_time_ns,
                **event.attrs,
            }
            if (
                event.kind == "span"
                and event.start_ns is not None
                and event.end_ns is not None
            ):
                start = data.alignment.convert(
                    event.source_id, event.start_ns, event.clock
                )
                end = data.alignment.convert(event.source_id, event.end_ns, event.clock)
                if start and end:
                    span(
                        event.name, start[0], end[0], event.source_id + "/stages", args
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
                instant(
                    event.kind + "/" + event.name,
                    event.wall_time_ns,
                    "controller/" + event.kind,
                    args,
                )
            if event.kind in ("engine", "rollout_state"):
                counters = (
                    event.attrs.get("gauges", {})
                    if event.kind == "engine"
                    else {
                        key: value
                        for key, value in event.attrs.items()
                        if key in ("groups_inflight", "groups_queued", "tokens_queued")
                    }
                )
                counters = {
                    key: value
                    for key, value in counters.items()
                    if type(value) in (int, float)
                }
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
            left: Any,
            right: Any,
            left_track: str,
            right_track: str,
        ) -> None:
            if (
                not left
                or not right
                or not data.window.contains(left)
                or not data.window.contains(right)
            ):
                return
            token = flow_id(
                str(data.manifest.get("run_id")),
                data.manifest.get("attempt_id"),
                kind,
                identity,
            )
            for phase, event, lane in (
                ("s", left, left_track),
                ("f", right, right_track),
            ):
                events.append(
                    {
                        "ph": phase,
                        "name": kind,
                        "id": token,
                        "pid": 1,
                        "tid": track(lane),
                        "ts": (event.wall_time_ns - origin) / 1000,
                        **({"bp": "e"} if phase == "f" else {}),
                    }
                )

        for update_id, update in data.correlation.updates.items():
            batch = data.correlation.batches.get(update.attrs.get("batch_id"))
            link(
                "batch-update",
                update_id,
                batch,
                update,
                "controller/batch",
                "controller/update",
            )
            link(
                "update-sync",
                update_id,
                update,
                data.correlation.published.get(update_id),
                "controller/update",
                "controller/weight_sync",
            )
        for group_id, batches in data.correlation.group_batches.items():
            for batch_id in batches:
                group = data.correlation.groups.get(group_id)
                link(
                    "group-batch",
                    (group_id, batch_id),
                    group,
                    data.correlation.batches.get(batch_id),
                    f"rollout/{group.attrs.get('replica') if group else 'unknown'}/groups",
                    "controller/batch",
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
        write_text_atomic(
            out_dir / self.filename,
            encode_json(
                {
                    "traceEvents": events,
                    "displayTimeUnit": "ms",
                    "metadata": {
                        "controller_origin_ns": origin,
                        "unavailable_clocks": "unaligned intervals omitted",
                        "window": data.window.to_dict(),
                    },
                }
            )
            + "\n",
        )
