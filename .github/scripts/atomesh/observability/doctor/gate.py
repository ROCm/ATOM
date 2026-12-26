# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor gate`: the judgment of the routing gate.

The gate sets the scorecards of a scenario-by-policy matrix against a
baseline file kept in the repository. A cell is a scenario and a policy; its
cards are its first measurement and its retries. A cell fails only when
every attempt is out of tolerance on a number that judges. Running the
scenarios, and retrying, is the caller's.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .compare import load, numbers
from .rundir import RunError

# What `--update-baseline` writes for a number it has no entry for: the
# direction that is better, the tolerance, and whether the number judges.
# Numbers that do not depend on the machine's load judge: the levels, the
# shares of placement, the estimate's exactness. Times, rates and the load
# numbers only inform. A number of the card that is not listed here gets no
# entry: the gate neither judges it nor informs on it until one is added by
# hand.
DEFAULTS = (
    ("cache.L0", "equal", {"points": 0.5}, True),
    ("cache.L1", "equal", {"points": 0.5}, True),
    ("cache.L2", "equal", {"points": 0.5}, True),
    ("cache.L3", "higher", {"points": 0.5}, True),
    ("cache.L5", "higher", {"points": 0.5}, True),
    ("cache.L5_gpu", "higher", {"points": 2.0}, True),
    ("cache.efficiency", "higher", {"points": 5.0}, True),
    ("info.estimate_exact", "higher", {"points": 2.0}, True),
    ("decision.branches.", "equal", {"points": 5.0}, True),
    ("controllable_share", "equal", {"points": 10.0}, False),
    ("load.ttft_s", "lower", {"share": 0.2}, False),
    ("client.ttft_p50_s", "lower", {"share": 0.2}, False),
    ("client.ttft_p90_s", "lower", {"share": 0.2}, False),
    ("client.output_tokens_per_s", "higher", {"share": 0.2}, False),
    ("load.queue_share", "lower", {"points": 10.0}, False),
    ("load.idle_while_waiting", "lower", {"points": 10.0}, False),
    ("load.misplaced_wait", "lower", {"points": 10.0}, False),
    ("load.misplaced_wait_bound", "lower", {"points": 10.0}, False),
    ("load.imbalance_p90", "lower", {"share": 0.2}, False),
)


def cells_of(arguments: list[str]) -> dict:
    """(scene, policy) -> its cards in the order given: the first
    measurement, then the retries. A card that does not name its scene and
    its policy is of no cell, and is refused."""
    cells: dict = {}
    for argument in arguments:
        _, name, card = load(argument)
        run = card.get("run")
        cell = (run.get("scene"), run.get("policy")) if isinstance(run, dict) else ()
        if len(cell) != 2 or not all(isinstance(part, str) and part for part in cell):
            raise RunError(
                f"{argument}: not the scorecard of a run: it has no `run` with a "
                "`scene` and a `policy`"
            )
        cells.setdefault(cell, []).append((name, card))
    return cells


def has_verdict(card: dict) -> bool:
    """Whether every check of the card held (`validity.ok`)."""
    validity = card.get("validity")
    return isinstance(validity, dict) and validity.get("ok") is True


def malformed(entry) -> str | None:
    """What is wrong with an entry of the baseline file, if anything."""
    if not isinstance(entry, dict):
        return "is not an object"
    value = entry.get("baseline")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "has no number `baseline`"
    if isinstance(value, float) and not math.isfinite(value):
        # NaN and Infinity are JSON to the reader: against one of them every
        # number is out of tolerance, or none is.
        return f"has a `baseline` that is {value}, not a number"
    if entry.get("direction") not in ("higher", "lower", "equal"):
        return "has no `direction` of higher, lower or equal"
    tolerance = entry.get("tolerance", {})
    if not isinstance(tolerance, dict) or not all(
        isinstance(tolerance.get(key, 0), (int, float))
        and not isinstance(tolerance.get(key, 0), bool)
        for key in ("points", "share")
    ):
        return "has a `tolerance` that is not `points` or `share` with a number"
    return None


def check_entries(scene: str, policy: str, entries: dict) -> None:
    """Refuses a cell of the baseline with an entry of no known form."""
    for path, entry in entries.items():
        problem = malformed(entry)
        if problem:
            raise RunError(f"the baseline's entry {path} of {scene}/{policy} {problem}")


def allowed(entry: dict) -> float:
    tolerance = entry.get("tolerance", {})
    if "points" in tolerance:
        return tolerance["points"] / 100.0
    return tolerance.get("share", 0.0) * abs(entry["baseline"])


def within(value: float | None, entry: dict) -> bool:
    if value is None:
        return False
    delta, slack = value - entry["baseline"], allowed(entry) + 1e-12
    if entry["direction"] == "higher":
        return delta >= -slack
    if entry["direction"] == "lower":
        return delta <= slack
    return abs(delta) <= slack


def judge(arguments: list[str], baseline: dict) -> dict:
    """Pass or fail, per cell and attempt, with every number that was judged."""
    cells = cells_of(arguments)
    found, known = [], set()
    for scene, policies in baseline.get("cells", {}).items():
        for policy, entries in policies.items():
            check_entries(scene, policy, entries)
            apart = sorted(path for path in entries if path.split(".")[0] == "shadow")
            if apart:
                raise RunError(
                    f"the baseline judges {apart[0]} of {scene}/{policy}: a shadow policy decides "
                    "nothing, and no number of a card's shadow section is judged; take the entry out"
                )
            known.add((scene, policy))
            cell = {"scene": scene, "policy": policy, "attempts": []}
            for name, card in cells.get((scene, policy), ()):
                values = dict(numbers(card))
                metrics = {
                    path: {
                        "value": values.get(path),
                        "baseline": entry["baseline"],
                        "allowed": allowed(entry),
                        "direction": entry["direction"],
                        "unit": (
                            "points"
                            if "points" in entry.get("tolerance", {})
                            else "share"
                        ),
                        "judges": entry.get("judges", True),
                        "within": within(values.get(path), entry),
                    }
                    for path, entry in entries.items()
                }
                out = [p for p, m in metrics.items() if m["judges"] and not m["within"]]
                valid = has_verdict(card)
                cell["attempts"].append(
                    {
                        "card": name,
                        "valid": valid,
                        "pass": valid and not out,
                        "out": out,
                        "informs_out": [
                            p
                            for p, m in metrics.items()
                            if not m["judges"] and not m["within"]
                        ],
                        "metrics": metrics,
                    }
                )
            attempts = cell["attempts"]
            cell["pass"] = any(attempt["pass"] for attempt in attempts)
            if not attempts:
                cell["why"] = "no scorecard of this cell"
            elif not cell["pass"]:
                # What every attempt has against it; an attempt without a verdict has it all.
                cell["offending"] = sorted(
                    set.intersection(
                        *(
                            set(a["out"]) if a["valid"] else set(entries)
                            for a in attempts
                        )
                    )
                    & {p for p, e in entries.items() if e.get("judges", True)}
                )
                cell["why"] = "every attempt is out of tolerance" + (
                    "" if all(a["valid"] for a in attempts) else " or has no verdict"
                )
            found.append(cell)
    return {
        "pass": all(cell["pass"] for cell in found),
        "cells": found,
        "unjudged": sorted(f"{s}/{p}" for s, p in set(cells) - known),
    }


def update(
    arguments: list[str], baseline: dict | None
) -> tuple[dict, list[str], list[str]]:
    """The baseline file from a set of cards; what changed, line by line; and
    the cells that have cards and none with a verdict.

    A card without a verdict is not a reference: each cell's first card that
    has one gives the values, and the cards passed over before it are named.
    A cell none of whose cards has a verdict is not written: it stays as it
    was, is named, and is returned for the caller to end on. Entries that
    exist keep their direction, tolerance and whether they judge. Nothing of
    the old file is dropped: a cell without a card, and an entry whose number
    the card lacks, stay as they are and are named (an entry for a number of
    the shadow section is taken out, and named). An old file with an entry of
    no known form is refused, as `judge` refuses it. For a person to review
    before it is committed.
    """
    old = (baseline or {}).get("cells", {})
    for scene, policies in old.items():
        for policy, entries in policies.items():
            # Entries for a shadow number are taken out or named below, whatever their form.
            live = {p: e for p, e in entries.items() if p.split(".")[0] != "shadow"}
            check_entries(scene, policy, live)
    found = cells_of(arguments)
    cells = {scene: dict(policies) for scene, policies in old.items()}
    said, left = [], []
    for (scene, policy), cards in sorted(found.items(), key=str):
        kept = old.get(scene, {}).get(policy)
        first = next((i for i, (_, c) in enumerate(cards) if has_verdict(c)), None)
        if first is None:
            left.append(f"{scene}/{policy}")
            state = "NOT WRITTEN" if kept is None else "KEPT AS IT WAS"
            names = ", ".join(name for name, _ in cards)
            said.append(
                f"{scene}/{policy}: {state}, no card of this cell has a verdict: {names}"
            )
            continue
        name, card = cards[first]
        values = dict(numbers(card))
        # An entry for a shadow number, which `judge` refuses, is the one thing taken out.
        apart = sorted(p for p in kept or {} if p.split(".")[0] == "shadow")
        entries = {p: e for p, e in (kept or {}).items() if p not in apart}
        for path, value in values.items():
            rule = next(
                (
                    d
                    for d in DEFAULTS
                    if path == d[0] or (d[0][-1] == "." and path.startswith(d[0]))
                ),
                None,
            )
            if path in entries:
                entries[path] = entries[path] | {"baseline": value}
            elif rule is not None:
                entries[path] = {
                    "baseline": value,
                    "direction": rule[1],
                    "tolerance": dict(rule[2]),
                    "judges": rule[3],
                }
        cells.setdefault(scene, {})[policy] = entries
        fresh = sorted(set(entries) - set(kept or {}))
        moved = sorted(
            p for p in entries if p in (kept or {}) and kept[p] != entries[p]
        )
        stale = sorted(set(entries) - set(values))
        line = f"{scene}/{policy}: " + ("new cell, " if kept is None else "")
        line += f"{len(entries)} numbers from {name}"
        if first:
            passed = ", ".join(other for other, _ in cards[:first])
            line += f"; PASSED OVER, a card without a verdict is no reference: {passed}"
        line += f"; added {', '.join(fresh)}" if fresh and kept is not None else ""
        line += f"; changed {', '.join(moved)}" if moved else ""
        if stale:
            line += (
                f"; KEPT AS THEY WERE, the card has no such number: {', '.join(stale)}"
            )
        if apart:
            line += f"; TAKEN OUT, a shadow policy decides nothing: {', '.join(apart)}"
        said.append(line)
    for scene, policies in sorted(old.items()):
        for policy in sorted(policies):
            if (scene, policy) not in found:
                said.append(f"{scene}/{policy}: KEPT AS IT WAS, no card of this cell")
    return {"format": 1, "cells": cells}, said, left


def figure(value: float | None, metric: dict) -> str:
    """A number judged in points is a share of 1: shown as a percentage."""
    if value is None:
        return "missing"
    return f"{100 * value:.2f}%" if metric["unit"] == "points" else f"{value:.4g}"


def bound(metric: dict) -> str:
    low, high = (
        metric["baseline"] - metric["allowed"],
        metric["baseline"] + metric["allowed"],
    )
    if metric["direction"] == "higher":
        return f"at least {figure(low, metric)}"
    if metric["direction"] == "lower":
        return f"at most {figure(high, metric)}"
    return f"{figure(low, metric)} to {figure(high, metric)}"


def render(result: dict) -> str:
    """Markdown, short enough for an issue body."""
    failed = [cell for cell in result["cells"] if not cell["pass"]]
    total = len(result["cells"])
    state = "pass" if result["pass"] else f"FAIL ({len(failed)} of {total} cells)"
    lines = [f"## Routing gate: {state}"]
    if failed:
        lines += ["", "| Scenario | Policy | Attempts | Out of tolerance |"]
        lines += ["| --- | --- | --- | --- |"]
    for cell in failed:
        notes = []
        for index, attempt in enumerate(cell["attempts"], 1):
            if not attempt["valid"]:
                notes.append(f"attempt {index} ({attempt['card']}): no verdict")
            for path in attempt["out"]:
                metric = attempt["metrics"][path]
                notes.append(
                    f"attempt {index}: `{path}` {figure(metric['value'], metric)} "
                    f"(baseline {figure(metric['baseline'], metric)}, {bound(metric)})"
                )
        said = "<br>".join(notes) or cell["why"]
        lines.append(
            f"| {cell['scene']} | {cell['policy']} | {len(cell['attempts'])} | {said} |"
        )
    passed = [f"{c['scene']}/{c['policy']}" for c in result["cells"] if c["pass"]]
    if passed:
        lines += ["", f"Passed ({len(passed)}): {', '.join(passed)}."]
    informs = [
        f"{cell['scene']}/{cell['policy']} `{path}` "
        f"{figure(attempt['metrics'][path]['value'], attempt['metrics'][path])} "
        f"({bound(attempt['metrics'][path])})"
        for cell in result["cells"]
        for attempt in cell["attempts"][-1:]
        for path in attempt["informs_out"]
    ]
    if informs:
        lines += [
            "",
            "Out of tolerance on numbers that only inform: " + "; ".join(informs) + ".",
        ]
    if result["unjudged"]:
        lines += [
            "",
            "Scorecards without a baseline: " + ", ".join(result["unjudged"]) + ".",
        ]
    return "\n".join(lines) + "\n"


def read_baseline(path: Path) -> dict:
    """The baseline file. A file without `cells` is not an empty baseline:
    it is refused, as a key that is misspelled would judge nothing; so is a
    file that states another format than the one read here."""
    try:
        baseline = json.loads(path.read_text())
    except (OSError, ValueError) as problem:
        raise RunError(f"{path}: {problem}") from problem
    cells = baseline.get("cells") if isinstance(baseline, dict) else None
    if not isinstance(cells, dict) or not all(
        isinstance(entries, dict)
        for policies in cells.values()
        for entries in (policies.values() if isinstance(policies, dict) else [None])
    ):
        raise RunError(
            f"{path}: not a baseline file: `cells` is scene -> policy -> entries"
        )
    if baseline.get("format", 1) != 1:
        raise RunError(
            f"{path}: `format` is {baseline['format']!r}: this tool reads format 1"
        )
    return baseline
