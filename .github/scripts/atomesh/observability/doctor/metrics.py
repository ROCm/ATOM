# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Readers of the scrape targets of a run: counters and histograms over the
window, gauges scrape by scrape and unit by unit."""

from __future__ import annotations

import functools
import math
import statistics

from . import rundir

# `doctor scrapes` writes a gauge as the mean of one slice of the client's
# export, and beside it the slice's lowest and highest sample, as series of
# the gauge's name with these suffixes and the gauge's labels.
SLICE_MIN, SLICE_MAX = ":slice_min", ":slice_max"


@functools.cache
def labels(text: str) -> dict:
    return rundir.labels(text)


# The engines' own time to first token stands in for a pipeline's compute
# time where it has about as many samples as the stages' histogram.
MAX_STAGE_COUNT_SPREAD = 0.05


def fits(parsed: dict, match: dict) -> bool:
    """Whether the labels of a series include `match`; a tuple of values of a
    label is matched by any one of them."""
    return all(
        (
            parsed.get(key) in value
            if isinstance(value, tuple)
            else parsed.get(key) == value
        )
        for key, value in match.items()
    )


def series(targets: list, name: str, **match):
    """(target, labels, increase) of a counter's series whose labels include
    `match`. An increase that is no finite number (a sample of the series is
    NaN or Inf, which the exposition format allows) is named."""
    for target in targets:
        for (metric, text), value in target.increase.items():
            parsed = labels(text)
            if metric == name and fits(parsed, match):
                if not math.isfinite(value):
                    raise rundir.RunError(
                        f"metrics/{target.name}: {metric}{text} grows by {value} over "
                        "the window, not a number to count with"
                    )
                yield target, parsed, value


def increase(targets: list, name: str, **match) -> float | None:
    """The window's increase of a counter, its matching series together."""
    found = [value for _, _, value in series(targets, name, **match)]
    return sum(found) if found else None


def stage_means(targets: list, histogram: str, stage: str | None = None, **match):
    """(mean, samples) of a histogram over the window for each value of its
    `stage` label that has samples; without the label, of the histogram."""
    total: dict = {}
    for suffix in ("_sum", "_count"):
        for _, parsed, value in series(targets, histogram + suffix, **match):
            cell = total.setdefault(parsed.get(stage), {"_sum": 0.0, "_count": 0.0})
            cell[suffix] += value
    return [
        (cell["_sum"] / cell["_count"], cell["_count"])
        for cell in total.values()
        if cell["_count"]
    ]


def mean_of(targets: list, histogram: str, stage: str | None = None, **match):
    """(mean, samples) of a histogram over the window; with a `stage` label
    the means of its values add up."""
    stages = stage_means(targets, histogram, stage, **match)
    if not stages:
        return None
    return sum(mean for mean, _ in stages), max(count for _, count in stages)


def compute_time(targets: list, names: dict) -> dict | None:
    """The mean time the engines take to compute a request's prompt.

    An engine without pipeline stages records it as one histogram. The
    stages of a pipeline each record their own time on a request, and they
    work at the same time on the chunks of one request: the stages' means
    together count that time more than once and are the most the compute
    took, the longest stage's mean is the least. Between the two it is the
    engines' own time to first token less their rendering and queue time,
    where they record a time to first token for about as many requests.

    `value` is (seconds, samples), or None where only the two ends are known;
    `low` and `high` are the ends, `stages` their number, `how` the source."""
    stages = stage_means(targets, names["compute"], names["stage"])
    if not stages:
        return None
    count = max(samples for _, samples in stages)
    low, high = max(mean for mean, _ in stages), sum(mean for mean, _ in stages)
    found = {"low": low, "high": high, "stages": len(stages)}
    if len(stages) == 1:
        return found | {"value": (high, count), "how": f"mean {names['compute']}"}
    ends = (
        f"the {len(stages)} {names['stage']} stages of a pipeline work on a request at "
        f"the same time: their mean {names['compute']} together ({high:.3f} s) is the "
        f"most the compute took, the longest stage's ({low:.3f} s) the least"
    )
    own = mean_of(targets, names["ttft"]) if names.get("ttft") else None
    queue = mean_of(targets, names["queue"])
    if not own or not queue or abs(own[1] - count) > MAX_STAGE_COUNT_SPREAD * count:
        seen = "none" if not own else f"{own[1]:.0f}"
        why = (
            f"{ends}; the engines record {seen} samples of {names.get('ttft')} beside "
            f"{count:.0f} of the stages, so where it lies between the two is unknown"
        )
        return found | {"value": None, "how": why}
    render = mean_of(targets, names["render"]) if names.get("render") else None
    elapsed = own[0] - queue[0] - (render[0] if render else 0.0)
    how = (
        f"mean {names['ttft']} less mean {names['queue']}"
        + (f" and {names['render']}" if render else "")
        + f", kept between the two ends; {ends}"
    )
    return found | {"value": (min(max(elapsed, low), high), count), "how": how}


def grid(targets: list) -> tuple | None:
    """The first scrape time of the targets and their scrape interval; None
    without two scrapes of a target, and where the stamps do not tell the
    scrapes apart (a median interval of 0)."""
    spans = [b - a for t in targets for a, b in zip(t.times, t.times[1:])]
    if not spans or statistics.median(spans) <= 0:
        return None
    return min(t.times[0] for t in targets if t.times), statistics.median(spans)


def ticks(
    targets: list,
    gauge: tuple,
    unit_labels: tuple,
    keyed: bool = False,
    partial: bool = False,
    stamps: dict | None = None,
):
    """A gauge per unit at the scrape times every unit has a sample for.

    A unit is a scrape target, or one value of a unit label inside it. A
    tick is one scrape interval, and holds one scrape of a target: the
    series of that scrape add up per unit, and of two scrapes of a target
    that fall into one tick the later one counts. A target's ticks are
    counted from its own first scrape, so targets scraped half an interval
    apart share their ticks and none is split over two. With `keyed` the
    ticks come by their number, which is the same for every gauge of the
    same targets. With `partial` the ticks that lack a unit come too. Into
    `stamps` goes, per tick and target, the time of the scrape that counts.
    """
    name, match = gauge
    if grid(targets) is None:
        return {} if keyed else []
    origin, step = grid(targets)
    table: dict = {}
    units = set()
    for target in targets:
        first = target.times[0] if target.times else origin
        shift = math.floor((first - origin) / step + 0.5)
        for at, samples in zip(target.times, target.gauges):
            scrape: dict = {}
            for (metric, text), value in samples.items():
                parsed = labels(text)
                if metric != name or not fits(parsed, match):
                    continue
                unit = (
                    target.name,
                    next((parsed[k] for k in unit_labels if k in parsed), ""),
                )
                scrape[unit] = scrape.get(unit, 0.0) + value
            if scrape:
                units.update(scrape)
                tick = shift + math.floor((at - first) / step + 0.5)
                table.setdefault(tick, {})[target.name] = scrape
                if stamps is not None:
                    stamps.setdefault(tick, {})[target.name] = at
    whole = {}
    for at, scrapes in sorted(table.items()):
        row = {
            unit: value for scrape in scrapes.values() for unit, value in scrape.items()
        }
        if partial or len(row) == len(units):
            whole[at] = row
    return whole if keyed else list(whole.values())


def ranges(targets: list, gauge: tuple, unit_labels: tuple) -> dict:
    """Between which values a gauge of counted requests lay over what a
    unit's sample at a tick stands for.

    `spans`: per tick and unit, (lowest, highest). A scrape of an engine is
    an instant: both are the sample. A scrape that `doctor scrapes` wrote
    holds the mean of a slice of the client's export, with the slice's
    lowest and highest sample beside it (SLICE_MIN, SLICE_MAX): those are
    the two. A target that has a sample which is no whole number, and none
    of those series, holds means alone, as an earlier `doctor scrapes` wrote
    them: only a mean of 0 says where such a gauge lay, the others are
    (None, None). `sliced` and `means` name the targets of the two kinds.
    """
    name, match = gauge
    held = ticks(targets, gauge, unit_labels, keyed=True)
    low, high = (
        ticks(targets, (name + suffix, match), unit_labels, keyed=True, partial=True)
        for suffix in (SLICE_MIN, SLICE_MAX)
    )
    sliced = {unit[0] for rows in (low, high) for row in rows.values() for unit in row}
    averaged = sliced | {
        unit[0]
        for row in held.values()
        for unit, value in row.items()
        if not float(value).is_integer()
    }
    spans: dict = {}
    means = set()
    for at, row in held.items():
        spans[at] = {}
        for unit, value in row.items():
            if unit in low.get(at, ()) and unit in high.get(at, ()):
                spans[at][unit] = (low[at][unit], high[at][unit])
            elif unit[0] not in averaged or value == 0:
                spans[at][unit] = (value, value)
            else:
                spans[at][unit] = (None, None)
                means.add(unit[0])
    return {"spans": spans, "sliced": sorted(sliced), "means": sorted(means)}


def at_edges(targets: list, name: str, by: str, **match) -> tuple | None:
    """A counter as it stood at the window's first and at its last scrape, by
    the values of its label `by`; None when the last scrape has no such series."""
    first, last = {}, {}
    for target in targets:
        for held, scrapes in ((first, target.gauges[:1]), (last, target.gauges[-1:])):
            for scrape in scrapes:
                for (metric, text), value in scrape.items():
                    parsed = labels(text)
                    if metric == name and fits(parsed, match):
                        held[parsed.get(by)] = held.get(parsed.get(by), 0.0) + value
    return (first, last) if last else None
