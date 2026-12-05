# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Summarize matched AR and DSpark callback logs as JSON and Markdown."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

_PAIR = re.compile(
    r"(?<!\S)(?P<key>[^\s=]+)="
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def parse_callback_scalars(text: str) -> list[dict[str, Any]]:
    """Return every finite key=value scalar from each callback step line."""
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        pairs = [(m.group("key"), m.group("value")) for m in _PAIR.finditer(line)]
        step_values = [value for key, value in pairs if key == "step"]
        if not step_values:
            continue
        keys = {key for key, _ in pairs}
        if not keys.intersection(
            {"timing/step_s", "timing_s/step", "perf/time_per_step"}
        ):
            continue
        scalars: dict[str, float] = {}
        for key, value in pairs:
            if key == "step":
                continue
            number = float(value)
            if math.isfinite(number):
                scalars[key] = number
        if scalars:
            rows.append({"step": int(float(step_values[-1])), "scalars": scalars})
    return rows


def parse_log(path: str | Path) -> list[dict[str, Any]]:
    return parse_callback_scalars(
        Path(path).read_text(encoding="utf-8", errors="replace")
    )


def parse_step_list(value: str) -> set[int]:
    """Parse a comma-separated list of positive step numbers."""
    if not value.strip():
        return set()
    try:
        steps = {int(item.strip()) for item in value.split(",")}
    except ValueError as exc:
        raise ValueError("step lists must contain comma-separated integers") from exc
    if any(step <= 0 for step in steps):
        raise ValueError("step lists must contain positive integers")
    return steps


def _validate_rows(name: str, rows: list[dict[str, Any]]) -> list[int]:
    if not rows:
        raise ValueError(f"{name} log is empty")
    steps = [int(row["step"]) for row in rows]
    if len(steps) != len(set(steps)):
        raise ValueError(f"{name} log contains duplicate steps")
    expected = list(range(steps[0], steps[-1] + 1))
    if steps != expected:
        raise ValueError(f"{name} steps must be ordered and contiguous; got {steps}")
    return steps


def validate_pair(
    ar: list[dict[str, Any]],
    ds: list[dict[str, Any]],
    *,
    expected_steps: int | None = None,
    validation_steps: set[int] | None = None,
) -> None:
    """Reject incomplete or unmatched run pairs before computing comparisons."""
    ar_steps = _validate_rows("ar", ar)
    ds_steps = _validate_rows("dspark", ds)
    if set(ar_steps) != set(ds_steps):
        raise ValueError(f"AR and DSpark step sets differ: {ar_steps} != {ds_steps}")
    if expected_steps is not None:
        if expected_steps <= 0:
            raise ValueError("expected_steps must be positive")
        expected = list(range(1, expected_steps + 1))
        if ar_steps != expected:
            raise ValueError(
                f"expected exactly steps 1..{expected_steps}; got {ar_steps}"
            )
    requested = validation_steps or set()
    unknown = requested - set(ar_steps)
    if unknown:
        raise ValueError(f"validation steps are not present in logs: {sorted(unknown)}")
    for name, rows in (("ar", ar), ("dspark", ds)):
        by_step = {int(row["step"]): row for row in rows}
        for step in sorted(requested):
            if not any(key.startswith("val-") for key in by_step[step]["scalars"]):
                raise ValueError(f"{name} step {step} has no val-* scalar")


def _metric(row: dict[str, Any], *keys: str) -> float:
    scalars = row["scalars"]
    for key in keys:
        if key in scalars:
            return float(scalars[key])
    return 0.0


def _step_seconds(row: dict[str, Any]) -> float:
    return _metric(row, "timing_s/step", "timing/step_s", "perf/time_per_step")


def _rollout_seconds(row: dict[str, Any]) -> float:
    return _metric(row, "timing_s/gen", "timing/gen_s")


def _validation_seconds(row: dict[str, Any]) -> float:
    return _metric(row, "timing_s/testing", "timing/validation_s")


def _e2e_tokens(row: dict[str, Any]) -> float:
    return _metric(row, "perf/total_num_tokens", "tokens/total")


def _rollout_tokens(row: dict[str, Any]) -> float:
    total = _metric(row, "response_length/total", "tokens/response")
    if total:
        return total
    throughput = _metric(row, "throughput/gen_tok_per_s")
    return throughput * _rollout_seconds(row)


def _window(rows: list[dict[str, Any]], steps: set[int] | None) -> list[dict[str, Any]]:
    return rows if steps is None else [row for row in rows if row["step"] in steps]


def _pooled_ms(seconds: float, tokens: float) -> float | None:
    return seconds * 1000.0 / tokens if seconds > 0 and tokens > 0 else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _comparison(
    ar: list[dict[str, Any]],
    ds: list[dict[str, Any]],
    *,
    exclude_validation: bool = False,
) -> dict[str, Any]:
    def totals(rows: list[dict[str, Any]]) -> dict[str, float]:
        wall = sum(
            max(
                0.0,
                _step_seconds(row)
                - (_validation_seconds(row) if exclude_validation else 0.0),
            )
            for row in rows
        )
        return {
            "wall_s": wall,
            "rollout_s": sum(_rollout_seconds(row) for row in rows),
            "e2e_tokens": sum(_e2e_tokens(row) for row in rows),
            "rollout_tokens": sum(_rollout_tokens(row) for row in rows),
        }

    ar_t = totals(ar)
    ds_t = totals(ds)
    ar_e2e_ms = _pooled_ms(ar_t["wall_s"], ar_t["e2e_tokens"])
    ds_e2e_ms = _pooled_ms(ds_t["wall_s"], ds_t["e2e_tokens"])
    ar_roll_ms = _pooled_ms(ar_t["rollout_s"], ar_t["rollout_tokens"])
    ds_roll_ms = _pooled_ms(ds_t["rollout_s"], ds_t["rollout_tokens"])
    matched = {row["step"]: row for row in ds}
    ratios = [
        _step_seconds(row) / _step_seconds(matched[row["step"]])
        for row in ar
        if row["step"] in matched
        and _step_seconds(row) > 0
        and _step_seconds(matched[row["step"]]) > 0
    ]
    return {
        "steps": {
            "ar": [row["step"] for row in ar],
            "dspark": [row["step"] for row in ds],
        },
        "wall_s": {"ar": ar_t["wall_s"], "dspark": ds_t["wall_s"]},
        "wall_speedup": _ratio(ar_t["wall_s"], ds_t["wall_s"]),
        "median_matched_step_speedup": statistics.median(ratios) if ratios else None,
        "pooled_e2e_ms_per_token": {"ar": ar_e2e_ms, "dspark": ds_e2e_ms},
        "pooled_e2e_token_speedup": _ratio(ar_e2e_ms, ds_e2e_ms),
        "rollout_s": {"ar": ar_t["rollout_s"], "dspark": ds_t["rollout_s"]},
        "pooled_rollout_ms_per_token": {"ar": ar_roll_ms, "dspark": ds_roll_ms},
        "pooled_rollout_token_speedup": _ratio(ar_roll_ms, ds_roll_ms),
    }


def summarize_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect every scalar series plus acceptance, AIME, memory, and KL views."""
    series: dict[str, list[dict[str, float | int]]] = {}
    for row in rows:
        for key, value in row["scalars"].items():
            series.setdefault(key, []).append({"step": row["step"], "value": value})

    acceptance_key = next(
        (
            key
            for key in (
                "rollout/spec_acceptance_length",
                "spec_acceptance_length",
                "acceptance_length",
            )
            if key in series
        ),
        None,
    )
    acceptance: dict[str, Any] = {}
    if acceptance_key:
        values = [float(point["value"]) for point in series[acceptance_key]]
        acceptance = {
            "metric": acceptance_key,
            "start": values[0],
            "end": values[-1],
            "mean": statistics.fmean(values),
            "min": min(values),
            "max": max(values),
            "absolute_change": values[-1] - values[0],
            "percent_change": (
                (values[-1] / values[0] - 1.0) * 100.0 if values[0] else None
            ),
        }

    def selected(predicate) -> dict[str, Any]:
        return {key: values for key, values in series.items() if predicate(key.lower())}

    return {
        "num_steps": len(rows),
        "acceptance": acceptance,
        "aime": selected(
            lambda key: "val" in key and ("acc" in key or "reward" in key)
        ),
        "memory": selected(lambda key: key.startswith("mem/") or "memory" in key),
        "kl": selected(lambda key: "kl" in key),
        "series": series,
    }


def summarize_pair(
    ar: list[dict[str, Any]],
    ds: list[dict[str, Any]],
    *,
    expected_steps: int | None = None,
    validation_steps: set[int] | None = None,
) -> dict[str, Any]:
    validate_pair(
        ar,
        ds,
        expected_steps=expected_steps,
        validation_steps=validation_steps,
    )
    release_steady = set(range(2, 7))
    paper_steady = set(range(2, max([row["step"] for row in ar + ds], default=1) + 1))
    return {
        "methodology": {
            "wall_speedup": "sum(AR seconds) / sum(DSpark seconds)",
            "pooled_token_speedup": (
                "AR pooled ms/token / DSpark pooled ms/token; totals are pooled "
                "before division to normalize stochastic output lengths"
            ),
            "steady": "completed steps 2 through the final logged step",
            "release_steady_steps": "completed steps 2-6 inclusive",
            "core_no_validation": "per-step wall time minus timing_s/testing",
        },
        "all": _comparison(ar, ds),
        "steady": _comparison(_window(ar, paper_steady), _window(ds, paper_steady)),
        "steady_steps_2_6": _comparison(
            _window(ar, release_steady), _window(ds, release_steady)
        ),
        "core_no_validation": _comparison(ar, ds, exclude_validation=True),
        "ar": summarize_run(ar),
        "dspark": summarize_run(ds),
    }


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{value:.6g}"


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# RL draft co-training run summary",
        "",
        (
            "| Window | Wall AR (s) | Wall DSpark (s) | Wall speedup | "
            "Pooled E2E token speedup | Pooled rollout token speedup |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("all", "All steps"),
        ("steady", "Steady, steps 2-final"),
        ("steady_steps_2_6", "Steady steps 2-6"),
        ("core_no_validation", "Core, no validation"),
    ):
        item = summary[key]
        lines.append(
            f"| {label} | {_fmt(item['wall_s']['ar'])} | "
            f"{_fmt(item['wall_s']['dspark'])} | {_fmt(item['wall_speedup'])}x | "
            f"{_fmt(item['pooled_e2e_token_speedup'])}x | "
            f"{_fmt(item['pooled_rollout_token_speedup'])}x |"
        )
    lines.extend(
        [
            "",
            (
                "Pooled token rates divide summed time by summed tokens before taking "
                "the AR/DSpark ratio; this normalizes stochastic response-length differences."
            ),
        ]
    )

    lines.extend(["", "## Acceptance"])
    for arm in ("ar", "dspark"):
        acceptance = summary[arm]["acceptance"]
        if acceptance:
            lines.append(
                f"- {arm}: {_fmt(acceptance['start'])} → "
                f"{_fmt(acceptance['end'])}; mean {_fmt(acceptance['mean'])}, "
                f"range {_fmt(acceptance['min'])}–{_fmt(acceptance['max'])}."
            )
    if not any(summary[arm]["acceptance"] for arm in ("ar", "dspark")):
        lines.append("- No speculative-acceptance scalar was logged.")

    def append_scalar_section(
        title: str,
        key: str,
        reducer,
    ) -> None:
        lines.extend(["", f"## {title}"])
        found = False
        for arm in ("ar", "dspark"):
            for metric, points in summary[arm][key].items():
                values = [float(point["value"]) for point in points]
                lines.append(f"- {arm} `{metric}`: {_fmt(reducer(values))}")
                found = True
        if not found:
            lines.append("- No matching scalar was logged.")

    append_scalar_section("AIME / validation", "aime", lambda values: values[-1])
    append_scalar_section("Memory", "memory", max)
    append_scalar_section("KL", "kl", statistics.fmean)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ar-log", required=True, type=Path)
    parser.add_argument("--dspark-log", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument(
        "--expected-steps",
        type=int,
        help="require exact completed steps 1 through N",
    )
    parser.add_argument(
        "--validation-steps",
        default="",
        metavar="STEP[,STEP...]",
        help="require a val-* scalar in both arms at each listed step",
    )
    args = parser.parse_args()

    summary = summarize_pair(
        parse_log(args.ar_log),
        parse_log(args.dspark_log),
        expected_steps=args.expected_steps,
        validation_steps=parse_step_list(args.validation_steps),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
