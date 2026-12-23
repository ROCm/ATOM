# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The reference report layout, as one view both text reporters render.

``build_view`` turns the summary model into sections of labeled blocks. Every
value a block shows is a ``Ref``: its JSON Pointer path into the summary model,
the raw value at that path, and its display text. Markdown prints the text;
HTML prints the text and binds the path and raw value, so the numbers of all
outputs come from one model. Nothing here computes a metric.

Layout (RFC "Reference report"): HEADER, L1 OUTCOME, L2 PIPELINE, L3 GPU,
L4 HARDWARE, ESTIMATES, NOT RUN, then COMPARISON (compare only) and PROVENANCE.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from atomrl.insight.core.numeric import number


@dataclass(frozen=True)
class Ref:
    """One displayed value: its summary path, raw value and display text."""

    path: tuple
    value: Any
    text: str


Fragment = str | Ref
Line = list  # list[Fragment]


@dataclass
class Block:
    """A labeled group of lines, or a table whose cells are lines."""

    label: str
    lines: list = field(default_factory=list)
    columns: tuple = ()
    rows: list = field(default_factory=list)
    note: str = ""


@dataclass
class Section:
    """One top-level report section."""

    id: str
    title: str
    blocks: list = field(default_factory=list)


SECTION_TITLES = (
    "HEADER",
    "L1 OUTCOME",
    "L2 PIPELINE",
    "L3 GPU",
    "L4 HARDWARE",
    "ESTIMATES",
    "NOT RUN",
)


def text_of(line: Sequence[Fragment]) -> str:
    """Plain text of a line."""
    return "".join(part.text if isinstance(part, Ref) else part for part in line)


def pointer(path: Sequence[Any]) -> str:
    """JSON Pointer for a summary path."""
    return "/" + "/".join(
        str(part).replace("~", "~0").replace("/", "~1") for part in path
    )


# ---------------------------------------------------------------- formatting


def sig(value: float, digits: int = 3) -> str:
    """A short human number: thousands separators, no exponent for normal sizes."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return f"{value:,}"
    if value == 0:
        return "0"
    if abs(value) >= 10 ** (digits - 1):
        return f"{value:,.0f}"
    if abs(value) < 1e-4:
        return f"{value:.2e}"
    return f"{value:.{digits}g}"


def compact(value: float) -> str:
    """Token counts and rates: 1.42M, 12.3k, 950."""
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= scale * 10 or (scale >= 1e6 and abs(value) >= scale):
            return f"{sig(value / scale)}{suffix}"
    return sig(value)


def format_value(value: Any, unit: str | None = None) -> str:
    """Format one value with its unit; never a Python repr."""
    if value is None:
        return "n/a"
    if isinstance(value, Mapping) and "lower" in value:
        lower, upper = value.get("lower"), value.get("upper")
        if upper is None:
            return f">= {format_value(lower, unit)}"
        return f"{format_value(lower)}-{format_value(upper, unit)}"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not number(value):
        if isinstance(value, (list, tuple)):
            return ", ".join(format_value(item) for item in value)
        if isinstance(value, Mapping):
            return ", ".join(f"{k} {format_value(v)}" for k, v in value.items())
        return str(value)
    if unit == "verbatim":
        # Identifiers, seeds and timestamps: not quantities.
        return str(value)
    if unit == "ratio":
        if value != 0 and abs(value) < 0.001:
            return "<0.1%"
        return f"{value * 100:.1f}%"
    if unit == "tokens":
        return f"{compact(value)} tokens"
    if unit == "tokens/s":
        return f"{compact(value)} tok/s"
    if unit in (None, "", "scalar", "source_unit", "count"):
        return sig(value, 4 if unit == "scalar" else 3)
    return f"{sig(value)} {unit}"


def format_metric(item: Mapping[str, Any] | None) -> str:
    """One formatting policy for every output, without changing raw values."""
    if item is None:
        return "n/a (not_computed)"
    value = item.get("value")
    if value is None:
        return f"n/a ({item.get('reason') or 'missing_data'})"
    text = format_value(value, item.get("unit"))
    if item.get("status") not in (None, "ok"):
        text += f" ({item['status']}: {item.get('reason') or 'see coverage'})"
    return text


# ---------------------------------------------------------------- references


class Refs:
    """Builds references into one summary model."""

    def __init__(self, model: Mapping[str, Any]) -> None:
        self.model = model

    def get(self, *path: Any) -> Any:
        node: Any = self.model
        for part in path:
            if (
                isinstance(node, Mapping)
                and part in node
                or isinstance(node, list)
                and isinstance(part, int)
                and part < len(node)
            ):
                node = node[part]
            else:
                return None
        return node

    def has(self, *path: Any) -> bool:
        node: Any = self.model
        for part in path:
            if (
                isinstance(node, Mapping)
                and part in node
                or isinstance(node, list)
                and isinstance(part, int)
                and part < len(node)
            ):
                node = node[part]
            else:
                return False
        return True

    def value(
        self, *path: Any, unit: str | None = None, missing: str = "n/a (not_recorded)"
    ) -> Fragment:
        """A raw value at a path, formatted with a unit."""
        if not self.has(*path):
            return missing
        raw = self.get(*path)
        if raw is None:
            return Ref(tuple(path), raw, missing)
        return Ref(tuple(path), raw, format_value(raw, unit))

    def metric(self, name: str) -> Fragment:
        """A metric's value, formatted by its unit, status and reason."""
        item = self.get("metrics", name)
        if item is None:
            return "n/a (not_computed)"
        return Ref(("metrics", name, "value"), item.get("value"), format_metric(item))

    def metric_ok(self, name: str) -> bool:
        return self.get("metrics", name, "value") is not None


def _join(parts: Sequence[Line], separator: str = ", ") -> Line:
    line: Line = []
    for i, part in enumerate(parts):
        if i:
            line.append(separator)
        line.extend(part)
    return line


def _labeled(refs: Refs, pairs: Sequence[tuple[str, str]]) -> Line:
    """``label value`` pairs for metrics, comma separated."""
    return _join([[f"{label} ", refs.metric(name)] for label, name in pairs])


def _status_line(refs: Refs, analyzer: str) -> Line | None:
    """Why an analyzer's block may be incomplete; None when it ran clean."""
    analysis = refs.get("analyses", analyzer)
    if analysis is None:
        return ["not run (analyzer not selected)"]
    if analysis["status"] == "ok":
        return None
    return [
        "status ",
        Ref(
            ("analyses", analyzer, "status"),
            analysis["status"],
            f"{analysis['status']} ({analysis.get('reason') or 'see coverage'})",
        ),
    ]


def _block(refs: Refs, label: str, analyzer: str | None, lines: list) -> Block:
    status = _status_line(refs, analyzer) if analyzer else None
    if analyzer and refs.get("analyses", analyzer) is None:
        return Block(label, [status])
    return Block(label, lines + ([status] if status else []))


# ---------------------------------------------------------------- sections


def _header(refs: Refs) -> Section:
    h = ("header",)
    job = refs.get("header", "job") or {}
    mode: Line = [refs.value(*h, "job", "mode", missing="mode not recorded")]
    if job.get("staleness_threshold") is not None:
        mode += [
            " (staleness_threshold ",
            refs.value(*h, "job", "staleness_threshold"),
            (
                ", partial rollout"
                if job.get("partial_rollout")
                else ", no partial rollout"
            ),
            ")",
        ]
    coverage = refs.get("header", "coverage") or {}
    diagnostics = refs.get("coverage", "diagnostics") or []
    reasons: dict[str, int] = {}
    for item in diagnostics:
        reason = str(item.get("reason", "unknown"))
        reasons[reason] = reasons.get(reason, 0) + 1
    kernel_state = coverage.get("kernel_traces")
    blocks = [
        Block(
            "RUN",
            [
                [
                    refs.value("run_id"),
                    ", attempt ",
                    refs.value("attempt_id"),
                    ", ",
                    refs.value("state"),
                ]
            ],
        ),
        Block(
            "JOB",
            [
                _join(
                    [
                        [refs.value(*h, "job", "algorithm", missing="algorithm n/a")],
                        [refs.value(*h, "job", "model", missing="model n/a")],
                        mode,
                    ]
                )
            ],
        ),
        Block(
            "POOLS",
            [
                [
                    "learner ",
                    refs.value(*h, "pools", "learner_gpus", unit="GPUs"),
                    " (",
                    refs.value(*h, "job", "training_backend"),
                    "), rollout ",
                    refs.value(*h, "pools", "rollout_gpus", unit="GPUs"),
                    " in ",
                    refs.value(*h, "pools", "rollout_replicas", unit="replicas"),
                    " (",
                    refs.value(*h, "job", "generation_backend"),
                    "), ",
                    refs.value(*h, "pools", "nodes", unit="nodes"),
                    "; weight sync ",
                    refs.value(*h, "job", "weight_sync_backend"),
                ]
            ]
            + (
                [["nodes: ", refs.value(*h, "pools", "node_names")]]
                if refs.get(*h, "pools", "node_names")
                else []
            ),
        ),
        Block(
            "WINDOW",
            [
                [
                    "steps ",
                    refs.value("window", "start_step"),
                    "-",
                    refs.value("window", "end_step"),
                    ": ",
                    refs.value("window", "wall_time_s", unit="s"),
                    " wall, ",
                    refs.metric("rl.allocated.gpu_hours"),
                    " allocated",
                ],
                ["native step indices; callback log steps may be one-based"],
            ],
        ),
        Block(
            "PROVENANCE",
            [
                [
                    "ATOM ",
                    refs.value(*h, "provenance", "atom"),
                    ", ROCm ",
                    refs.value(*h, "provenance", "rocm"),
                    ", HIP ",
                    refs.value(*h, "provenance", "hip"),
                    ", torch ",
                    refs.value(*h, "provenance", "torch"),
                    "; config ",
                    Ref(
                        ("header", "provenance", "config_hash"),
                        refs.get(*h, "provenance", "config_hash"),
                        str(refs.get(*h, "provenance", "config_hash") or "n/a")[:8],
                    ),
                    "; seed ",
                    refs.value(*h, "provenance", "seed", unit="verbatim"),
                ]
            ],
        ),
        Block(
            "COVERAGE",
            [
                [
                    "events ",
                    refs.value(*h, "coverage", "events_written"),
                    " written, ",
                    refs.value(*h, "coverage", "events_dropped"),
                    " dropped, ",
                    refs.value(*h, "coverage", "invalid_events"),
                    " invalid",
                ],
                [
                    "engine stats ",
                    refs.value(*h, "coverage", "engine_replicas", unit="replicas"),
                    ", ",
                    refs.value(*h, "coverage", "engine_snapshots"),
                    " snapshots, ",
                    refs.value(*h, "coverage", "engine_resets"),
                    " resets, ",
                    refs.value(*h, "coverage", "engine_timeouts"),
                    " timeouts",
                ],
                [
                    "kernel traces ",
                    (
                        "on"
                        if kernel_state in ("ok", "partial")
                        else f"off ({coverage.get('kernel_traces_reason') or kernel_state})"
                    ),
                    "; MORI RAS not running",
                ],
                [
                    "collection diagnostics: ",
                    (
                        ", ".join(f"{k} x{v}" for k, v in sorted(reasons.items()))
                        if reasons
                        else "none"
                    ),
                ],
                [refs.value("coverage", "consistency")],
            ],
        ),
    ]
    return Section("header", "HEADER", blocks)


def _outcome(refs: Refs) -> Section:
    blocks = [
        _block(
            refs,
            "QUALITY",
            "learning",
            [
                _labeled(refs, [("reward", "rl.learning.reward")])
                + ["; held-out validation not reported in the window"]
            ],
        ),
        _block(
            refs,
            "GOODPUT",
            "goodput",
            [
                _labeled(
                    refs,
                    [
                        ("admitted", "rl.token.admitted_goodput"),
                        ("committed", "rl.token.committed_goodput"),
                        ("published", "rl.token.published_goodput"),
                    ],
                ),
                _labeled(
                    refs,
                    [
                        ("admitted per GPU-hour", "rl.token.admitted_per_gpu_hour"),
                        ("committed per GPU-hour", "rl.token.committed_per_gpu_hour"),
                    ],
                ),
            ],
        ),
        _block(
            refs,
            "GPU-HOURS",
            "goodput",
            [
                _labeled(
                    refs,
                    [
                        ("allocated", "rl.allocated.gpu_hours"),
                        ("on", "rl.allocated.gpus"),
                    ],
                ),
                _labeled(
                    refs,
                    [
                        ("steps per hour", "rl.efficiency.steps_per_hour"),
                        ("GPU-hours per step", "rl.efficiency.gpu_hours_per_step"),
                        (
                            "GPU-hours per M admitted tokens",
                            "rl.efficiency.gpu_hours_per_million_tokens",
                        ),
                    ],
                ),
            ],
        ),
        _block(
            refs,
            "TIME-TO-QUALITY",
            "learning",
            [
                _labeled(
                    refs,
                    [
                        ("time", "rl.quality.time_to_target"),
                        ("GPU-hours", "rl.quality.gpu_hours_to_target"),
                        ("admitted tokens", "rl.quality.tokens_to_target"),
                    ],
                )
            ],
        ),
    ]
    return Section("l1", "L1 OUTCOME", blocks)


_STAGE_LABELS = {"adv": "adv + correction"}


def _step_time(refs: Refs) -> list[Block]:
    timing = refs.get("analyses", "stage_timing")
    if timing is None:
        missing = [["not run (analyzer not selected)"]]
        return [
            Block("STEP TIME", missing),
            Block("TRAINER WAIT", missing),
            Block("OLD LOG-PROB", missing),
        ]
    details = timing.get("details", {})
    totals = details.get("stage_totals_s", {})
    lines = [
        [
            "mean ",
            refs.metric("rl.step.duration"),
            ", P95 ",
            refs.metric("rl.step.duration_p95"),
            " over ",
            refs.value("analyses", "stage_timing", "details", "step_count"),
            " steps",
        ]
    ]
    status = _status_line(refs, "stage_timing")
    if status:
        lines.append(status)
    if details.get("unowned_s"):
        lines.append(
            [
                "stage time outside every step, in no share below: ",
                refs.metric("rl.stage.unowned"),
                " in the window",
            ]
        )
    rows = []
    for name in sorted(totals, key=lambda key: -(totals[key] or 0)):
        detail: Line = []
        if name == "update_weights":
            detail = _join(
                [
                    [f"{phase} ", refs.metric(f"rl.sync.{phase}.duration")]
                    for phase in ("gather", "pack", "transfer", "install")
                    if refs.metric_ok(f"rl.sync.{phase}.duration")
                ],
                "  ",
            )
        elif name == "wait_rollout":
            detail = [
                "starvation ",
                refs.metric("rl.trainer.starvation"),
                "; sync drain ",
                refs.metric("rl.trainer.sync_drain"),
                "; the learner waiting for rollout (a synchronous run shows gen)",
            ]
        elif name == "gen":
            detail = [
                (
                    "generation inside the step (an async run shows wait_rollout, "
                    "the learner's wait, since generation overlaps training)"
                )
            ]
        rows.append(
            [
                [_STAGE_LABELS.get(name, name)],
                [refs.metric(f"rl.stage.{name}.duration")],
                [refs.value("derived", "stage_share", name, unit="ratio")],
                detail,
            ]
        )
    rows.append(
        [
            ["untracked"],
            [refs.metric("rl.step.untracked")],
            [refs.value("derived", "stage_share", "untracked", unit="ratio")],
            ["time outside every recorded stage"],
        ]
    )
    wait = Block(
        "TRAINER WAIT",
        [
            [
                "wait ",
                refs.metric("rl.trainer.wait"),
                " per step (",
                refs.metric("rl.trainer.wait_share"),
                " of the step)",
            ],
            _labeled(
                refs,
                [
                    ("starvation", "rl.trainer.starvation"),
                    ("sync drain", "rl.trainer.sync_drain"),
                    ("sync pause", "rl.trainer.sync_pause"),
                ],
            ),
        ],
    )
    old = Block(
        "OLD LOG-PROB",
        [
            _labeled(
                refs,
                [
                    ("share of step", "rl.old_log_prob.share"),
                    ("GPU time", "rl.old_log_prob.allocated_gpu_seconds"),
                    ("forward", "rl.old_log_prob.forward_tokens_per_second"),
                ],
            )
        ],
    )
    return [
        Block(
            "STEP TIME",
            lines,
            columns=("stage", "per step", "share", "detail"),
            rows=rows,
        ),
        wait,
        old,
    ]


def finding_line(refs: Refs, key: str) -> Line:
    """Bottleneck primary/secondary: stage name, seconds per step, share, hint."""
    base = ("analyses", "bottleneck", "details", key)
    row = refs.get(*base)
    if not isinstance(row, Mapping):
        return [f"{key}: insufficient evidence"]
    name_key = "stage" if row.get("stage") else "kind"
    line: Line = [f"{key} ", refs.value(*base, name_key)]
    if row.get("kind") and row.get("stage") and row["kind"] != row["stage"]:
        line += [" (", refs.value(*base, "kind"), ")"]
    if "seconds_per_step" in row:
        line += [" ", refs.value(*base, "seconds_per_step", unit="s"), " per step"]
    else:
        line += [" ", refs.value(*base, "seconds", unit="s"), " in the window"]
    if "share" in row:
        line += [", ", refs.value(*base, "share", unit="ratio"), " of the step"]
    if row.get("hint"):
        line += [": hint: ", refs.value(*base, "hint")]
    return line


def finding_lines(refs: Refs, key: str) -> list[Line]:
    """The same finding as ``finding_line``, one fact per line: what, how much, hint."""
    base = ("analyses", "bottleneck", "details", key)
    row = refs.get(*base)
    if not isinstance(row, Mapping):
        return [["insufficient evidence"]]
    name_key = "stage" if row.get("stage") else "kind"
    what: Line = [refs.value(*base, name_key)]
    if row.get("kind") and row.get("stage") and row["kind"] != row["stage"]:
        what += [" (", refs.value(*base, "kind"), ")"]
    if "seconds_per_step" in row:
        size: Line = [refs.value(*base, "seconds_per_step", unit="s"), " per step"]
    else:
        size = [refs.value(*base, "seconds", unit="s"), " in the window"]
    if "share" in row:
        size += [", ", refs.value(*base, "share", unit="ratio"), " of the step"]
    lines = [what, size]
    if row.get("hint"):
        lines.append(["hint: ", refs.value(*base, "hint")])
    return lines


def _bottleneck(refs: Refs) -> Block:
    if refs.get("analyses", "bottleneck") is None:
        return Block("BOTTLENECK", [["not run (analyzer not selected)"]])
    lines = [finding_line(refs, "primary"), finding_line(refs, "secondary")]
    quality = ("analyses", "bottleneck", "details", "data_quality")
    if refs.get(*quality):
        lines.append(
            [
                "data quality: ",
                refs.value(*quality, "kind"),
                " ",
                refs.value(*quality, "seconds_per_step", unit="s"),
                " per step, ",
                refs.value(*quality, "share", unit="ratio"),
                " of the step: ",
                refs.value(*quality, "hint"),
            ]
        )
    evidence = refs.get("tables", "pipeline_evidence") or []
    parts = []
    for i, row in enumerate(evidence):
        name = row.get("stage") or row.get("kind")
        per_step = "seconds_per_step" in row
        value = refs.value(
            "tables",
            "pipeline_evidence",
            i,
            "seconds_per_step" if per_step else "seconds",
            unit="s",
        )
        parts.append([f"{name} ", value, "/step" if per_step else " total"])
    if parts:
        lines.append(["evidence: "] + _join(parts))
    lines.append(
        [
            (
                "a learner-dominated step isn't necessarily compute-bound; kernels and "
                "exposed communication (L3) decide"
            )
        ]
    )
    status = _status_line(refs, "bottleneck")
    return Block("BOTTLENECK", lines + ([status] if status else []))


def _rollout(refs: Refs) -> Block:
    shares = refs.get("derived", "rollout_submission_share") or {}
    submission = _join(
        [
            [
                f"{name} ",
                refs.value("derived", "rollout_submission_share", name, unit="ratio"),
            ]
            for name in sorted(shares, key=lambda key: -(shares[key] or 0))
        ]
    ) or ["n/a (no rollout_state events)"]
    kernels = refs.get("analyses", "kernels", "status")
    occupancy = []
    for i, row in enumerate(refs.get("tables", "rollout_replicas") or []):
        base = ("tables", "rollout_replicas", i, "metrics")
        occupancy.append(
            [
                f"replica {row.get('replica')}: occupancy ",
                refs.value(*base, "occupancy", "value", unit="ratio"),
                ", running ",
                refs.value(*base, "running", "value", unit="requests"),
                ", waiting ",
                refs.value(*base, "waiting", "value", unit="requests"),
                ", generation ",
                refs.value(*base, "generation_rate", "value", unit="tokens/s"),
            ]
        )
    lines = [
        ["submission ", *submission],
        [
            "engine ",
            *_labeled(
                refs,
                [
                    ("busy", "rl.rollout.engine.busy"),
                    ("paused", "rl.rollout.engine.paused"),
                    ("idle", "rl.rollout.engine.idle"),
                ],
            ),
        ],
        [
            "kernels ",
            "traced (see L3)" if kernels in ("ok", "partial") else "not traced",
        ],
        *occupancy,
        [
            "preempted at each sync ",
            refs.metric("rl.rollout.preemptions_per_sync"),
        ],
        [
            "KV cache use ",
            *_labeled(
                refs,
                [
                    ("P50", "rl.rollout.kv_usage_p50"),
                    ("max", "rl.rollout.kv_usage_max"),
                ],
            ),
        ],
        ["capacity ", refs.metric("rl.rollout.capacity")],
        ["activity isn't capacity: busy engines can still have throughput headroom"],
    ]
    return _block(refs, "ROLLOUT", "rollout", lines)


def _weight_sync(refs: Refs) -> Block:
    phases = [
        [f"{phase} ", refs.metric(f"rl.sync.{phase}.duration")]
        for phase in ("gather", "pack", "transfer", "install", "verify", "resume")
        if refs.get("metrics", f"rl.sync.{phase}.duration") is not None
    ]
    lines = [
        [
            "duration mean ",
            refs.metric("rl.sync.duration"),
            ", P95 ",
            refs.metric("rl.sync.duration_p95"),
            "; ",
            refs.value("derived", "weight_sync", "syncs"),
            " syncs, ",
            refs.value("derived", "weight_sync", "failed"),
            " not completed",
        ],
        ["phases ", *_join(phases)] if phases else ["phases n/a"],
        ["backend phase timers may overlap; they aren't summed as elapsed time"],
    ]
    return _block(refs, "WEIGHT SYNC", "weight_sync", lines)


def _tokens(refs: Refs) -> list[Block]:
    flow = _block(
        refs,
        "TOKEN FLOW (window)",
        "token_flow",
        [
            _labeled(
                refs,
                [
                    ("generated", "rl.token.generated"),
                    ("rejected", "rl.token.rejected"),
                    ("retained", "rl.token.retained"),
                    ("consumed", "rl.token.consumed"),
                ],
            ),
            _labeled(
                refs,
                [
                    ("admitted", "rl.token.admitted"),
                    ("committed", "rl.token.committed"),
                    ("published", "rl.token.published"),
                    ("queue change", "rl.token.queue_delta"),
                ],
            ),
        ],
    )
    c = ("analyses", "token_flow", "details", "cohort")
    cohort = _block(
        refs,
        "COHORT",
        "token_flow",
        [
            [
                refs.value(*c, "definition"),
                ": ",
                refs.value(*c, "resolved", unit="groups"),
                " resolved, ",
                refs.value(*c, "pending", unit="groups"),
                " pending",
            ],
            [
                "resolved: generated ",
                refs.value(*c, "generated", unit="tokens"),
                ", admitted ",
                refs.value(*c, "admitted", unit="tokens"),
                ", yield ",
                refs.metric("rl.token.cohort_yield"),
            ],
        ],
    )
    losses = _block(
        refs,
        "LOSSES",
        "token_flow",
        [
            ["algorithmic: "]
            + _labeled(
                refs,
                [("rejected", "rl.token.rejected"), ("masked", "rl.token.masked")],
            ),
            ["execution: "]
            + _labeled(
                refs,
                [
                    ("truncated", "rl.token.truncated"),
                    ("expired", "rl.token.expired"),
                    ("cancelled", "rl.token.cancelled"),
                    ("uncommitted", "rl.token.cohort_uncommitted"),
                ],
            ),
            _labeled(
                refs,
                [
                    ("cancelled groups", "rl.group.cancelled"),
                    ("unresolved groups", "rl.group.unresolved"),
                ],
            ),
        ],
    )
    return [flow, cohort, losses]


def _freshness(refs: Refs) -> Block:
    d = ("analyses", "staleness", "details")
    lines = [
        [
            "staleness bounds ",
            refs.metric("rl.staleness.s_min_token_mean"),
            " to ",
            refs.metric("rl.staleness.s_max_token_mean"),
            " (token-weighted)",
        ],
        ["per group "]
        + _labeled(
            refs,
            [
                ("P50", "rl.staleness.s_max_p50"),
                ("P95", "rl.staleness.s_max_p95"),
                ("max", "rl.staleness.s_max_max"),
            ],
        ),
        ["age from submission "]
        + _labeled(
            refs, [("P50", "rl.staleness.age_p50"), ("P95", "rl.staleness.age_p95")]
        ),
        [
            "groups that crossed a weight sync ",
            refs.metric("rl.staleness.mixed_group_fraction"),
        ],
    ]
    if refs.get(*d, "staleness_threshold") is not None:
        lines.append(
            [
                "staleness_threshold ",
                refs.value(*d, "staleness_threshold"),
                " is a budget, not a bound",
            ]
        )
    return _block(refs, "FRESHNESS", "staleness", lines)


def _learning(refs: Refs) -> Block:
    return _block(
        refs,
        "LEARNING",
        "learning",
        [
            _labeled(
                refs,
                [
                    ("rollout_corr/k3_kl", "rl.learning.k3_kl"),
                    ("IS effective sample size", "rl.learning.is_ess"),
                    ("IS max", "rl.learning.is_max"),
                    ("IS std", "rl.learning.is_std"),
                ],
            ),
            _labeled(
                refs,
                [
                    ("entropy", "rl.learning.entropy"),
                    ("clip fraction", "rl.learning.pg_clipfrac"),
                    ("grad norm", "rl.learning.grad_norm"),
                ],
            ),
            [
                "response length mean ",
                refs.metric("rl.learning.response_length"),
                " (P50 ",
                refs.metric("rl.learning.response_length_p50"),
                ", P95 ",
                refs.metric("rl.learning.response_length_p95"),
                "), clip ratio ",
                refs.metric("rl.learning.response_clip_ratio"),
            ],
        ],
    )


def _pipeline(refs: Refs) -> Section:
    step, wait, old = _step_time(refs)
    blocks = [step, _bottleneck(refs), wait, _rollout(refs), _weight_sync(refs)]
    blocks += _tokens(refs)
    blocks += [_freshness(refs), _learning(refs), old]
    return Section("l2", "L2 PIPELINE", blocks)


TOP_KERNELS = 10


def _table(
    refs: Refs,
    label: str,
    name: str,
    columns: Sequence[tuple[str, str | None]],
    limit: int | None = None,
    note: str = "",
) -> Block:
    rows = refs.get("tables", name) or []
    shown = rows if limit is None else rows[:limit]
    block = Block(label, columns=tuple(column for column, _ in columns), note=note)
    for i, _ in enumerate(shown):
        block.rows.append(
            [
                [refs.value("tables", name, i, column, unit=unit)]
                for column, unit in columns
            ]
        )
    if not rows:
        block.lines.append(["no rows"])
        block.columns = ()
    return block


def _gpu(refs: Refs) -> Section:
    kernels = refs.get("analyses", "kernels")
    blocks = []
    if kernels is None or kernels["status"] == "unavailable":
        blocks.append(
            Block(
                "KERNELS",
                [
                    [
                        "not run: ",
                        (
                            "analyzer not selected"
                            if kernels is None
                            else f"{kernels.get('reason')}; set insight.profilers.rtl.enabled=true"
                        ),
                    ]
                ],
            )
        )
    else:
        status = _status_line(refs, "kernels")
        blocks.append(
            Block(
                "KERNELS",
                [
                    ["observed busy ", refs.metric("rl.gpu.observed_busy")],
                    [
                        (
                            "busy is the union of captured kernel intervals over wall time;"
                            " it isn't MFU, and a category share isn't matrix-core use"
                        )
                    ],
                ]
                + ([status] if status else []),
            )
        )
        blocks.append(
            _table(
                refs,
                "PER GPU",
                "gpu_devices",
                [
                    ("device", None),
                    ("observed_busy_ratio", "ratio"),
                    ("compute_s", "s"),
                    ("communication_s", "s"),
                    ("overlap_s", "s"),
                    ("exposed_communication_s", "s"),
                ],
            )
        )
        blocks.append(
            _table(
                refs,
                "PER STAGE",
                "gpu_stages",
                [
                    ("device", None),
                    ("stage", None),
                    ("observed_busy_s", "s"),
                    ("observed_compute_s", "s"),
                    ("observed_communication_s", "s"),
                ],
            )
        )
        blocks.append(
            _table(
                refs,
                "TOP KERNELS",
                "kernels",
                [
                    ("name", None),
                    ("category", None),
                    ("device", None),
                    ("duration_s", "s"),
                    ("calls", None),
                ],
                TOP_KERNELS,
                note="the full list is in kernels.csv",
            )
        )
    memory = [
        [f"{key.removeprefix('rl.memory.')} ", refs.metric(key)]
        for key in sorted(refs.get("metrics") or {})
        if key.startswith("rl.memory.")
    ]
    blocks.append(
        _block(refs, "MEMORY", "allocation", memory or [["no mem/* step metrics"]])
    )
    return Section("l3", "L3 GPU", blocks)


def _hardware(refs: Refs) -> Section:
    incidents = refs.get("incidents") or []
    lines = [
        [
            "derived incidents ",
            Ref(("incidents",), incidents, str(len(incidents))),
            " (incidents.json)",
        ]
    ]
    for i, item in enumerate(incidents[:20]):
        lines.append(
            [
                refs.value("incidents", i, "id"),
                " ",
                refs.value("incidents", i, "severity"),
                " ",
                refs.value("incidents", i, "kind"),
                " from ",
                refs.value("incidents", i, "source"),
                ": ",
                format_value(item.get("detail")),
            ]
        )
    return Section(
        "l4",
        "L4 HARDWARE",
        [
            Block("POWER AND CLOCKS", [["not run: no amdsmi collector until P4"]]),
            Block("RELIABILITY", [["MORI RAS not running"]] + lines),
        ],
    )


def _estimates(refs: Refs) -> Section:
    rows = refs.get("tables", "opportunities") or []
    block = Block(
        "OPPORTUNITIES",
        [
            [
                (
                    "first-order: overlap, sample needs, staleness and quality assumed "
                    "unchanged; not measured speedups or allocation recommendations"
                )
            ]
        ],
        columns=("stage", "faster by", "projected step", "model"),
    )
    for i, row in enumerate(rows):
        base = ("tables", "opportunities", i)
        lower, upper = row.get("step_seconds_lower"), row.get("step_seconds_upper")
        if lower is None and upper is None:
            projected: Line = [f"n/a ({row.get('reason') or 'unknown'})"]
        elif lower == upper or upper is None:
            projected = [refs.value(*base, "step_seconds_lower", unit="s")]
            if upper is None:
                projected.append(f" (upper n/a: {row.get('reason') or 'unknown'})")
        else:
            projected = [
                refs.value(*base, "step_seconds_lower", unit="s"),
                " to ",
                refs.value(*base, "step_seconds_upper", unit="s"),
            ]
        block.rows.append(
            [
                [refs.value(*base, "stage")],
                [refs.value(*base, "fraction_reduction", unit="ratio")],
                projected,
                [refs.value(*base, "model")],
            ]
        )
    if not rows:
        block.columns = ()
        block.lines.append(["n/a (bottleneck analysis not available)"])
    return Section("estimates", "ESTIMATES", [block])


def _not_run(refs: Refs) -> Section:
    analyzers = [
        [refs.value("not_run", i, "analyzer"), ": ", refs.value("not_run", i, "reason")]
        for i, _ in enumerate(refs.get("not_run") or [])
    ]
    metrics = [
        [f"{key}: ", refs.metric(key)]
        for key, item in (refs.get("metrics") or {}).items()
        if item.get("value") is None
    ]
    later = [
        ["L4 power and clocks: P4 (amdsmi collector)"],
        ["L4 reliability: MORI RAS not running (track R)"],
        ["exact token versions: P3"],
    ]
    blocks = [Block("ANALYZERS", analyzers or [["none"]])]
    blocks.append(Block("METRICS", metrics or [["none"]]))
    blocks.append(Block("LATER PHASES", later))
    return Section("not-run", "NOT RUN", blocks)


def _comparison(refs: Refs) -> Section | None:
    if refs.get("analyses", "comparison") is None:
        return None
    details = ("analyses", "comparison", "details")
    lines = [
        [
            "mode ",
            refs.value(*details, "mode"),
            ", alignment ",
            refs.value(*details, "alignment"),
        ]
    ]
    for i, warning in enumerate(refs.get(*details, "warnings") or []):
        lines.append(["warning: ", format_value(warning)])
    lines.append(
        [
            "seeds known ",
            refs.value(*details, "known_seeds"),
            "; one seed isn't a conclusion",
        ]
    )
    runs = refs.get("tables", "runs") or []
    run_lines = []
    for i, row in enumerate(runs):
        run_lines.append(
            [
                f"run {i}: ",
                refs.value("tables", "runs", i, "run_id"),
                ", steps ",
                refs.value("tables", "runs", i, "window", "start_step"),
                "-",
                refs.value("tables", "runs", i, "window", "end_step"),
                ", ",
                refs.value("tables", "runs", i, "window", "wall_time_s", unit="s"),
            ]
        )
    deltas = _table(
        refs,
        "DIFFERENCES",
        "comparison",
        [
            ("run_index", None),
            ("metric", None),
            ("baseline", None),
            ("value", None),
            ("relative_change", "ratio"),
            ("status", None),
        ],
    )
    return Section(
        "comparison",
        "COMPARISON",
        [Block("COMPARABILITY", lines), Block("RUNS", run_lines or [["none"]]), deltas],
    )


def _flatten(prefix: tuple, value: Any, out: list, depth: int = 0) -> None:
    if isinstance(value, Mapping) and value and depth < 3:
        for key in sorted(value):
            _flatten(prefix + (key,), value[key], out, depth + 1)
    else:
        out.append(prefix)


def _provenance(refs: Refs) -> Section:
    paths: list = []
    _flatten(
        ("provenance", "recorded"), refs.get("provenance", "recorded") or {}, paths
    )
    lines = [
        ["/".join(str(p) for p in path[2:]) + ": ", refs.value(*path, unit="verbatim")]
        for path in paths
        if len(path) > 2
    ]
    lines.append(
        [
            "config hash: ",
            refs.value("provenance", "config", "hash"),
            " (the full snapshot is in summary.json under provenance/config)",
        ]
    )
    return Section("provenance", "PROVENANCE", [Block("RECORDED", lines)])


def build_view(model: Mapping[str, Any]) -> list[Section]:
    """The reference report's sections, in order."""
    refs = Refs(model)
    sections = [
        _header(refs),
        _outcome(refs),
        _pipeline(refs),
        _gpu(refs),
        _hardware(refs),
        _estimates(refs),
        _not_run(refs),
    ]
    comparison = _comparison(refs)
    if comparison:
        sections.append(comparison)
    sections.append(_provenance(refs))
    return sections
