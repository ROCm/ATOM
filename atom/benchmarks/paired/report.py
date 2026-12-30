# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pair by task and repetition, then resample independent units together."""

import math
import random
from collections import Counter, defaultdict


def validate(run, *, complete=True):
    plan, rows = run["plan"], run["rows"]
    expected = set(plan["tasks"])
    if (
        not expected
        or not rows.keys() <= expected
        or (complete and rows.keys() != expected)
    ):
        raise ValueError("incomplete or unexpected tasks")
    for row in rows.values():
        first = row.get("first") or {}
        if not first.get("request") or not row.get("scores"):
            raise ValueError("missing first request or score")
        if "prompt_tokens" not in first:
            raise ValueError("missing first prompt usage")
        if first["prompt_tokens"] is None:
            if not (
                plan.get("suite") == "deepswe"
                and row["stop"] == "agent_timeout"
                and not row["counts"].get("turns")
                and row["counts"].get("missing_first_reply") == 1
                and not row["smoke_ok"]
            ):
                raise ValueError("missing first prompt usage")
        elif type(first["prompt_tokens"]) is not int or first["prompt_tokens"] <= 0:
            raise ValueError("invalid first prompt usage")
        elif plan["options"].get("return_token_ids") and not first.get("tokens"):
            raise ValueError("missing prompt token fingerprint")
        for name, (num, den) in row["scores"].items():
            if (
                not math.isfinite(num)
                or num < 0
                or type(den) is not int
                or den <= 0
                or (name != "wer" and (den != 1 or num > 1))
            ):
                raise ValueError("invalid score")


def pairs(left, right):
    validate(left)
    validate(right)
    if left["plan"] != right["plan"]:
        raise ValueError("different inputs or protocols")
    for key in sorted(left["rows"]):
        a = left["rows"][key]
        b = right["rows"][key]
        x, y = a["first"], b["first"]
        if x["prompt_tokens"] is None or y["prompt_tokens"] is None:
            # A graded timeout before the first reply has only a request hash.
            if left["plan"]["options"].get("return_token_ids"):
                raise ValueError("cannot verify token IDs without a first reply")
            same_input = x["request"] == y["request"]
        else:
            same_input = x == y
        if (
            not same_input
            or a["scores"].keys() != b["scores"].keys()
            or a.get("group") != b.get("group")
            or a.get("stratum") != b.get("stratum")
        ):
            raise ValueError(f"mismatched pair {key}")
        yield key, a, b


def metric_report(name, entries, draws):
    strata = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    wins = Counter()
    for key, a, b in entries:
        x, n = a["scores"][name]
        y, m = b["scores"][name]
        if m != n:
            raise ValueError("different reference lengths")
        direction = y - x if name == "wer" else x - y
        wins["left" if direction > 0 else "right" if direction < 0 else "tie"] += 1
        # An utterance can belong to a speaker, a question to a video.
        # In the absence of a cluster all repeats of one task stay together.
        bucket = strata[a.get("stratum")][a.get("group", key.split(".")[0])]
        bucket[0] += x
        bucket[1] += y
        bucket[2] += n

    groups = [list(group.values()) for group in strata.values()]
    x, y, n = (sum(col) for col in zip(*(unit for group in groups for unit in group)))
    rng = random.Random(0)
    samples = []
    for _ in range(draws):
        delta = total = 0
        for group in groups:
            for a, b, count in rng.choices(group, k=len(group)):
                delta += a - b
                total += count
        samples.append(100 * delta / total)
    samples.sort()
    # Use mirrored order statistics so swapping the two runs reverses and
    # negates the interval, even with very few bootstrap draws.
    tail = (draws - 1) // 40
    return {
        "pairs": len(entries),
        "clusters": sum(map(len, groups)),
        "left": x / n,
        "right": y / n,
        "delta_pp": 100 * (x - y) / n,
        "ci95_pp": [samples[tail], samples[-1 - tail]],
        "left_wins": wins["left"],
        "right_wins": wins["right"],
        "ties": wins["tie"],
    }


def diagnostics(rows):
    counts = Counter()
    for row in rows.values():
        for name, value in row["counts"].items():
            if name == "peak_prompt":
                counts[name] = max(counts[name], value)
            else:
                counts[name] += value
    return {
        "counts": dict(counts),
        "stops": dict(Counter(r["stop"] for r in rows.values())),
        "smoke_failures": [key for key, r in rows.items() if not r["smoke_ok"]],
    }


def compare(left, right, draws=2000, *, policy=False):
    if policy:
        # Only this explicit mode may vary the compaction threshold.
        if (
            left["server"] != right["server"]
            or left["plan"]["suite"] != "deepswe"
            or not left["plan"]["compact_at"]
            or right["plan"]["compact_at"]
        ):
            raise ValueError(
                "expected compact and full history for the same deployment"
            )
        adjusted = dict(left["plan"], compact_at=0, id=right["plan"]["id"])
        left = dict(left, plan=adjusted)
    metrics = defaultdict(list)
    for key, a, b in pairs(left, right):
        for name in a["scores"]:
            metrics[name].append((key, a, b))
    return {
        "comparison": "compact_minus_full" if policy else "left_minus_right",
        "metrics": {
            name: metric_report(name, entries, draws)
            for name, entries in metrics.items()
        },
        "left": diagnostics(left["rows"]),
        "right": diagnostics(right["rows"]),
        "smoke_ok": all(
            row["smoke_ok"] for run in (left, right) for row in run["rows"].values()
        ),
    }
