# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor compare`: the scorecards of several runs side by side.

Runs of one configuration are its rounds. Per metric the comparison gives
every round, each configuration's mean, its difference from the first
configuration, and that difference as a multiple of the noise: the widest
spread among the rounds of a configuration that has two or more.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .rundir import RunError
from .shadow import spared

# The lines of the text form: (metric, how it is shown).
HEADLINE = (
    ("controllable_share", "pct"),
    ("load.ttft_s", "s"),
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
    ("cache.efficiency", "x"),
    ("cache.efficiency_observed", "x"),
    ("cache.efficiency_observed_gpu", "x"),
    ("load.idle_while_waiting", "pct"),
    ("load.empty_while_waiting", "pct"),
    ("load.imbalance_p90", "x"),
    ("info.estimate_exact", "pct"),
    ("decision.session_switch_rate", "pct"),
    ("decision.regret_p50_ms", "ms"),
    ("decision.regret_p90_ms", "ms"),
    ("overhead.dispatch_wait_ms", "ms"),
)
# What two runs must share for their difference to be the configuration's.
SAME = ("backend", "model", "commit", "nodes")


def load(argument: str) -> tuple[str | None, str, dict]:
    """`[<configuration>=]<directory with scorecard.json, or the file>`."""
    name, _, where = argument.rpartition("=")
    path = Path(where)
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
    return name or None, path.parent.name, card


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


def compare(arguments: list[str]) -> dict:
    """The comparison of the cards named by `arguments`, the first
    configuration being the baseline."""
    if len(arguments) < 2:
        raise RunError("compare needs two scorecards or more")
    configs: dict = {}
    for argument in arguments:
        given, run, card = load(argument)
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
    }


def shown(value: float, kind: str, signed: bool = False) -> str:
    sign = "+" if signed else ""
    if kind == "pct":
        return f"{100 * value:{sign}.2f}" + (" pt" if signed else "%")
    unit = {"s": " s", "ms": " ms", "tok": " tokens", "x": ""}[kind]
    digits = 0 if kind == "tok" else 3 if kind == "s" else 2
    return f"{value:{sign},.{digits}f}{unit}"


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
