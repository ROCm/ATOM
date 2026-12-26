# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor compare`: the scorecards of several runs side by side.

Runs of one configuration are its rounds. Per metric the comparison gives
every round, each configuration's mean, its difference from the first
configuration, and that difference as a multiple of the noise: the widest
spread among the rounds of a configuration that has two or more. The time
to first token is also set side by side over the window, bucket by bucket
on a grid that the window fixes, round by round.
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
from pathlib import Path

from .rundir import RunError
from .shadow import spared

# The lines of the text form: (metric, how it is shown).
HEADLINE = (
    ("controllable_share", "pct"),
    ("load.ttft_s", "s"),
    ("client.ttft_p50_s", "s"),
    ("client.ttft_p90_s", "s"),
    ("client.output_tokens_per_s", "tok"),
    ("load.queue_share", "pct"),
    ("cache.L0", "pct"),
    ("cache.L1", "pct"),
    ("cache.L2", "pct"),
    ("cache.L3", "pct"),
    ("cache.L4", "pct"),
    ("cache.L5", "pct"),
    ("cache.L5_gpu", "pct"),
    ("cache.rr", "pct"),
    ("cache.miss_per_request.L5", "tok"),
    ("cache.headroom", "pct"),
    ("cache.efficiency", "x"),
    ("cache.efficiency_observed", "x"),
    ("cache.efficiency_observed_gpu", "x"),
    ("load.idle_while_waiting", "pct"),
    ("load.empty_while_waiting", "pct"),
    ("load.misplaced_wait", "pct"),
    ("load.misplaced_wait_bound", "pct"),
    ("load.imbalance_p90", "x"),
    ("load.queue_slowest_over_fastest", "x"),
    ("capacity.computed_tokens_per_s_per_unit", "tok"),
    ("capacity.utilization", "x"),
    ("path.outside_engines_s", "s"),
    ("path.handover_s", "s"),
    ("decode.batch", "x"),
    ("decode.step_ms", "ms"),
    ("client.itl_p90_ms", "ms"),
    ("info.estimate_exact", "pct"),
    ("decision.session_switch_rate", "pct"),
    ("decision.regret_p50_ms", "ms"),
    ("decision.regret_p90_ms", "ms"),
    ("overhead.dispatch_wait_ms", "ms"),
)
# A card of a pool whose units step together carries IN_STEP: the numbers
# that set one unit beside another are then of each run alone.
IN_STEP = "load.units_in_step"
STEPPED = (
    "load.idle_while_waiting",
    "load.empty_while_waiting",
    "load.misplaced_wait",
    "load.misplaced_wait_bound",
)
# What two runs must share for their difference to be the configuration's.
SAME = ("backend", "model", "commit", "nodes")
# Two runs are set side by side on one grid over the window: this many
# buckets at most. A card with more than 60 scrapes cuts its own series into
# buckets of at most a 30th of what its scrapes cover, so on 30 the runs of
# one length get the same buckets whatever their scrape counts.
PAIRED_BUCKETS = 30
# `series.seconds` has one decimal and `series.bucket_s` three: two buckets
# of a card that touch can read just over a tenth of a second apart.
ROUNDING = 0.11


def read(path: Path) -> tuple[str, dict]:
    """(run, card) of a directory with scorecard.json, or of the file."""
    if path.suffix != ".json":
        path = path / "scorecard.json"
    if not path.is_file():
        raise RunError(f"{path} is missing: run `doctor analyze` on the run first")
    try:
        card = json.loads(path.read_text())
    except (OSError, ValueError) as problem:
        raise RunError(f"{path}: {problem}") from problem
    if not isinstance(card, dict):
        raise RunError(f"{path}: not a scorecard")
    return path.parent.name, card


def load(argument: str) -> tuple[str | None, str, dict]:
    """`[<configuration>=]<directory with scorecard.json, or the file>`. An
    argument that is a path as it stands is taken whole, also with a `=` in
    it; else the configuration is what stands before the first `=`."""
    name, where = "", argument
    if "=" in argument and not Path(argument).exists():
        name, _, where = argument.partition("=")
    return name or None, *read(Path(where))


def numbers(node, path: str = ""):
    """(dotted path, value) of every number of a card that is the live
    routing's: the `shadow` section, of a policy that decides nothing, is
    not among them."""
    if isinstance(node, dict) and "value" in node and "source" in node:
        if isinstance(node["value"], (int, float)):
            yield path, float(node["value"])
        node = {k: v for k, v in node.items() if k == "references"}
    if isinstance(node, dict):
        for key, child in node.items():
            if key not in ("validity", "series") and (path or key != "shadow"):
                yield from numbers(child, f"{path}.{key}" if path else key)


def shadow_of(card: dict) -> dict | None:
    """What a card says of its shadow policy, apart from the numbers compared."""
    section = card.get("shadow")
    if not section:
        return None
    found = {"policy": section.get("policy")}
    for name, path in (
        ("agreed", "agreement.agreed"),
        ("other_target", "agreement.other_target"),
        ("no_pick", "agreement.no_pick"),
        ("tokens_saved_per_request", "one_step.tokens_saved_per_request"),
    ):
        node = section
        for key in path.split("."):
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict) and "value" in node:
            found[name] = node["value"]
    return found


def facts(card: dict) -> dict:
    """What a card's run block says about where and what ran."""
    run = card.get("run", {})
    hosts = sorted(
        {re.sub(r"^\w+://|[:/@].*$", "", unit) for unit in run.get("units", ())}
    )
    found = {key: run[key] for key in SAME if key in run}
    return found | ({"hosts": " ".join(hosts)} if hosts else {})


def buckets_of(card: dict) -> tuple | str:
    """A card's time to first token over its window, as `side_by_side` reads
    it: the seconds of the window, the width of a bucket of `series`, and the
    buckets as (start, end, requests, mean), in seconds from the window's
    start. `series.seconds` are the buckets' middles; each is `bucket_s`
    long but the last. Or, as text, why the card gives none."""
    series = card.get("series")
    if not series:
        return "has no series"
    seconds = (card.get("window", {}).get("seconds") or {}).get("value")
    width = series.get("bucket_s")
    rows = [series.get(key) for key in ("seconds", "requests", "ttft_s")]
    if not (seconds and width and all(rows)) or len({len(row) for row in rows}) > 1:
        return (
            "lacks the window's seconds or, in its series, bucket_s, seconds, "
            "requests or ttft_s"
        )
    middles = rows[0]
    last = series.get("last_bucket_s")
    found = []
    for index, (middle, count, mean) in enumerate(zip(*rows)):
        start, end = middle - width / 2, middle + width / 2
        if index == len(middles) - 1 and last is not None:
            # The last bucket has a length of its own, where the card gives it.
            start, end = middle - last / 2, middle + last / 2
        elif 0 < index == len(middles) - 1:
            # Else it ends where the scrapes do, not after `bucket_s`: it starts
            # where the one before it ends, and `seconds` is its middle.
            start = middles[index - 1] + width / 2
            end = 2 * middle - start
        if end > start:
            found.append((start, end, 0 if mean is None else count, mean or 0.0))
    return seconds, width, sorted(found)


def on_grid(buckets: list, width: float, cells: int) -> list:
    """A card's `buckets` cut again into `cells` buckets of `width` seconds
    from the window's start: the mean time to first token in each. A bucket
    of the card gives one of the grid the share of its requests that the
    time the two have in common is of its own, as if its first tokens came
    evenly. None where the card's buckets leave a part of the grid's bucket
    uncovered, or put less than one request into it. A bucket of a card that
    missed a scrape is longer than `bucket_s`: it is read at that width
    about its middle, and what lies beyond counts as uncovered."""
    found = []
    for index in range(cells):
        low, high = index * width, (index + 1) * width
        reached, requests, total = low, 0.0, 0.0
        for start, end, count, mean in buckets:
            if end <= low:
                continue
            if start >= high or start > reached + ROUNDING:
                break
            share = (min(end, high) - max(start, low)) / (end - start)
            reached = max(reached, end)
            requests += share * count
            total += share * count * mean
        whole = reached >= high - ROUNDING
        found.append(total / requests if whole and requests >= 1 else None)
    return found


def side_by_side(mine: tuple, theirs: tuple) -> dict:
    """Two runs, each (run, card), bucket by bucket of the window: in how
    many buckets the first one's mean time to first token is below and above
    the second one's. The grid is fixed by the window, not by the scrapes:
    the seconds both windows have, from the window's start, in
    PAIRED_BUCKETS buckets, or in fewer where a card's own bucket is wider
    than that; so a bucket holds the same seconds of both runs. A pair that
    cannot be set side by side says why (`left_out`)."""
    found: dict = {"runs": [mine[0], theirs[0]]}
    cuts = [buckets_of(card) for _, card in (mine, theirs)]
    lacking = [
        f"{run} {cut}"
        for (run, _), cut in zip((mine, theirs), cuts)
        if isinstance(cut, str)
    ]
    if lacking:
        return found | {"left_out": "; ".join(lacking)}
    seconds = min(cut[0] for cut in cuts)
    widest = max(cut[1] for cut in cuts)
    cells = min(PAIRED_BUCKETS, int(seconds // widest))
    if cells < 1:
        why = f"the windows share {seconds:g} s, less than a bucket of {widest:g} s"
        return found | {"left_out": why}
    width = seconds / cells
    ours, base = (on_grid(cut[2], width, cells) for cut in cuts)
    diffs = [a - b for a, b in zip(ours, base) if a is not None and b is not None]
    if not diffs:
        why = (
            f"none of the {cells} buckets of {width:.3g} s is covered by the "
            "scrapes of both runs with a first token of each in it"
        )
        return found | {"left_out": why}
    return found | {
        "bucket_s": round(width, 3),
        "of": cells,
        "buckets": len(diffs),
        "lower": sum(diff < 0 for diff in diffs),
        "higher": sum(diff > 0 for diff in diffs),
        "median_diff_s": statistics.median(diffs),
    }


def paired(configs: dict, baseline: str, same: dict | None = None) -> dict:
    """The time to first token bucket by bucket of the window (see
    `side_by_side`). `ttft_s`: for a configuration other than the baseline,
    round by round, its run against the baseline's run of that round: a
    difference of the whole run shows in most buckets, one a burst made in
    few. The rounds are not added up: the buckets of a run share its level,
    so they are not that many independent agreements. A configuration with
    another number of rounds than the baseline has no round to set against
    which, as for `round_diffs`. `ttft_s_same`: every two runs of one
    configuration against each other, which shows what the counts are when
    nothing was changed. `same` names configurations whose runs are further
    runs of another one (the noise pair of an A/B): they are not set against
    the baseline, and count among that one's runs. The runs must replay one
    trace on one schedule for a bucket of one to be that bucket of the
    other. Cards none of which has a series give nothing."""
    same = same or {}
    against, among, runs = {}, {}, {}
    if not any(card.get("series") for each in configs.values() for _, card in each):
        return {"ttft_s": against, "ttft_s_same": among}
    base = configs[baseline]
    for name, rounds in configs.items():
        runs.setdefault(same.get(name, name), []).extend(rounds)
        if name == baseline or name in same:
            continue
        if len(rounds) == len(base):
            found = [side_by_side(mine, theirs) for mine, theirs in zip(rounds, base)]
        else:
            why = (
                f"the rounds do not pair up: {len(rounds)} of the configuration, "
                f"{len(base)} of the baseline"
            )
            found = [{"runs": [run], "left_out": why} for run, _ in rounds]
        against[name] = {"rounds": found}
    for name, each in runs.items():
        if len(each) > 1:
            among[name] = [
                side_by_side(later, earlier)
                for earlier, later in itertools.combinations(each, 2)
            ]
    return {"ttft_s": against, "ttft_s_same": among}


def compare(arguments: list, same: dict | None = None) -> dict:
    """The comparison of the cards named by `arguments`, the first
    configuration being the baseline. An argument is the command's
    `[<configuration>=]<directory>`, or (configuration, path) where the two
    are known apart. `same` is `paired`'s."""
    if len(arguments) < 2:
        raise RunError("compare needs two scorecards or more")
    configs: dict = {}
    for argument in arguments:
        if isinstance(argument, str):
            given, run, card = load(argument)
        else:
            given, (run, card) = argument[0], read(Path(argument[1]))
        if not isinstance(card.get("validity"), dict) or "verdict" not in card:
            raise RunError(f"{run}: not a scorecard: no `validity` or no `verdict`")
        about = card.get("run", {})
        name = given or about.get("config")
        name = name or f"{about.get('scene', run)}_{about.get('policy', '')}"
        configs.setdefault(name, []).append((run, card))
    baseline = next(iter(configs))
    flags = []
    seen: dict = {}
    for name, rounds in configs.items():
        for run, card in rounds:
            if not card.get("validity", {}).get("ok", False):
                flags.append(f"not comparable: {run} has no verdict: {card['verdict']}")
            for key, value in facts(card).items():
                seen.setdefault(key, {}).setdefault(value, []).append(run)
    for key, values in seen.items():
        if len(values) > 1:
            listed = "; ".join(f"{v} ({', '.join(r)})" for v, r in values.items())
            flags.append(f"not comparable: the runs differ in {key}: {listed}")
    scenes = {
        card.get("run", {}).get("scene") for r in configs.values() for _, card in r
    }
    if len(scenes) > 1:
        flags.append(f"note: scenes differ: {', '.join(sorted(map(str, scenes)))}")
    shadows = {
        name: sorted(
            {(shadow_of(card) or {}).get("policy") or "none" for _, card in rounds}
        )
        for name, rounds in configs.items()
    }
    if any(policies != ["none"] for policies in shadows.values()):
        listed = "; ".join(f"{n}: {', '.join(p)}" for n, p in shadows.items())
        flags.append(
            f"note: shadow policies ({listed}) decide nothing: what the runs' shadow sections "
            "differ by is no difference of the live routing, and no number of them is compared"
        )
    values: dict = {}
    for name, rounds in configs.items():
        for index, (_, card) in enumerate(rounds):
            for path, value in numbers(card):
                row = values.setdefault(path, {}).setdefault(name, [None] * len(rounds))
                row[index] = value
    metrics = {}
    for path, by_config in sorted(values.items()):
        cells = {}
        for name, row in by_config.items():
            known = [v for v in row if v is not None]
            cells[name] = {"values": row, "mean": sum(known) / len(known)}
            if len(known) > 1:
                cells[name]["spread"] = max(known) - min(known)
        spreads = {n: c["spread"] for n, c in cells.items() if "spread" in c}
        metric: dict = {"configs": cells}
        if spreads:
            widest = max(spreads, key=spreads.get)
            metric |= {"noise": spreads[widest], "noise_from": widest}
        base = cells.get(baseline)
        for name, cell in cells.items():
            if base is None or name == baseline:
                continue
            cell["diff"] = cell["mean"] - base["mean"]
            if metric.get("noise"):
                cell["ratio"] = cell["diff"] / metric["noise"]
            pairs = list(zip(cell["values"], base["values"]))
            if len(cell["values"]) == len(base["values"]) > 1 and all(
                None not in pair for pair in pairs
            ):
                cell["round_diffs"] = [mine - theirs for mine, theirs in pairs]
        metrics[path] = metric
    if IN_STEP in metrics:
        flags.append(
            f"note: units of a pool step together ({IN_STEP}): {', '.join(STEPPED)} are "
            "numbers of each run and do not order the configurations"
        )
    buckets = paired(configs, baseline, same)
    for name, found in buckets["ttft_s"].items():
        for index, pair in enumerate(found["rounds"], 1):
            if "left_out" in pair:
                flags.append(
                    f"note: time to first token by bucket: round {index} of {name} "
                    f"({' against '.join(pair['runs'])}) is left out: {pair['left_out']}"
                )
    return {
        "baseline": baseline,
        "configs": {
            name: {
                "runs": [
                    {
                        "name": run,
                        "ok": card.get("validity", {}).get("ok", False),
                        "verdict": card.get("verdict", ""),
                    }
                    | ({"shadow": shadow_of(card)} if shadow_of(card) else {})
                    for run, card in rounds
                ],
                "run": facts(rounds[0][1]),
            }
            for name, rounds in configs.items()
        },
        "comparable": not any(f.startswith("not comparable") for f in flags),
        "flags": flags,
        "metrics": metrics,
        "paired": buckets,
    }


def shown(value: float, kind: str, signed: bool = False) -> str:
    sign = "+" if signed else ""
    if kind == "pct":
        return f"{100 * value:{sign}.2f}" + (" pt" if signed else "%")
    unit = {"s": " s", "ms": " ms", "tok": " tokens", "x": ""}[kind]
    digits = 0 if kind == "tok" else 3 if kind == "s" else 2
    return f"{value:{sign},.{digits}f}{unit}"


def larger_side(pair: dict) -> float:
    """The share of a pair's buckets on the side that has more of them."""
    return max(pair["lower"], pair["higher"]) / pair["buckets"]


def buckets_text(pairs: dict) -> list[str]:
    """The lines of `paired`: a line per round of a configuration, and one
    per configuration for its own runs against each other."""
    against, among = pairs.get("ttft_s", {}), pairs.get("ttft_s_same", {})
    if not against and not among:
        return []
    lines = [
        "time to first token by bucket of the window, a run against the baseline's "
        "run of its round. The buckets of a run share its level, and two runs of "
        "one configuration differ this way too: "
        + (
            "hold a count against the lines `runs of`"
            if among
            else "no configuration has two runs here to hold a count against"
        )
    ]
    for name, found in against.items():
        for index, pair in enumerate(found["rounds"], 1):
            head = f"  {name} round {index} ({' against '.join(pair['runs'])}): "
            if "left_out" in pair:
                lines.append(head + f"left out: {pair['left_out']}")
                continue
            lines.append(
                head + f"below in {pair['lower']} of {pair['buckets']} buckets of "
                f"{pair['bucket_s']:.3g} s, above in {pair['higher']} (the larger "
                f"side {larger_side(pair):.0%}); median difference "
                f"{pair['median_diff_s']:+.3f} s"
            )
    for name, each in among.items():
        done = [pair for pair in each if "left_out" not in pair]
        pairs_said = "1 pair" if len(each) == 1 else f"{len(each)} pairs"
        head = f"  runs of {name} against each other, {pairs_said}: "
        if not done:
            lines.append(head + f"none set side by side: {each[0]['left_out']}")
            continue
        sides = sorted(larger_side(pair) for pair in done)
        share = f"{sides[0]:.0%}"
        if len(done) > 1:
            share += f" to {sides[-1]:.0%}"
        median = max(abs(pair["median_diff_s"]) for pair in done)
        left = len(each) - len(done)
        lines.append(
            head + f"the larger side holds {share} of the buckets, the median "
            f"difference is {'up to ' if len(done) > 1 else ''}{median:.3f} s"
            + (f" ({left} left out)" if left else "")
        )
    return lines


def render(result: dict) -> str:
    """The text form: per headline metric a line per configuration."""
    names = list(result["configs"])
    width = max(map(len, names))
    rounds = ", ".join(f"{n} ({len(result['configs'][n]['runs'])})" for n in names[1:])
    base = result["baseline"]
    title = (
        f"ROUTING COMPARISON  baseline {base} ({len(result['configs'][base]['runs'])})"
    )
    lines = [f"{title}  against {rounds}   (runs in brackets)"]
    lines += result["flags"]
    for name in names:
        for run in result["configs"][name]["runs"]:
            lines.append(
                f"  {name.ljust(width)}  {run['name']}: {run['verdict']}"[:150]
            )
            if "shadow" in run:
                seen = run["shadow"]
                text = f"shadow {seen['policy']}, not compared: " + ", ".join(
                    f"{what} {seen[key]:.1%}"
                    for key, what in (
                        ("agreed", "agreed"),
                        ("other_target", "other unit"),
                        ("no_pick", "no pick"),
                    )
                    if key in seen
                )
                if "tokens_saved_per_request" in seen:
                    text += f"; one step ahead {spared(seen['tokens_saved_per_request'])} tokens a request"
                lines.append(f"  {''.ljust(width)}    {text}")
    lines += buckets_text(result.get("paired", {}))
    for path, kind in HEADLINE:
        metric = result["metrics"].get(path)
        if metric is None:
            continue
        noise = metric.get("noise")
        head = f"{path}"
        if noise is not None:
            head += f"   noise {shown(noise, kind, True).lstrip('+')} (rounds of {metric['noise_from']})"
        lines.append(head)
        for name in names:
            cell = metric["configs"].get(name)
            if cell is None:
                lines.append(f"  {name.ljust(width)}  -")
                continue
            text = f"  {name.ljust(width)}  {shown(cell['mean'], kind):>14}"
            if len(cell["values"]) > 1:
                each = ", ".join(
                    "-" if v is None else shown(v, kind) for v in cell["values"]
                )
                text += f"  [{each}]"
            if "diff" in cell:
                text += f"  {shown(cell['diff'], kind, True)}"
                if "ratio" in cell:
                    text += f"  {abs(cell['ratio']):.1f} x noise"
                elif noise == 0:
                    text += "  the rounds do not differ"
            lines.append(text)
    return "\n".join(lines) + "\n"
