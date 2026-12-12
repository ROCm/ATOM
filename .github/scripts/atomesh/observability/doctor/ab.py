# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor ab`: the A/B protocol of the routing evaluation, as a runner.

A plan names two or more configurations and, for each, the command that
leaves a run directory where the runner says. The runner measures the noise
first, with two runs of one configuration, then runs the configurations in
alternation, analyzes every run, and compares them at the end. It starts no
engine and takes no GPU: whatever a command needs (a lease, a launcher, the
mocker) is the command's business.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from . import compare, importer, scorecard
from .rundir import RunError

MIN_ROUNDS = 3
# The numbers a round is won on: +1 where more is better, -1 where less is.
BETTER = {
    "cache.L3": 1,
    "cache.L5": 1,
    "cache.L5_gpu": 1,
    "cache.efficiency": 1,
    "info.estimate_exact": 1,
    "cache.miss_per_request.L5": -1,
    "load.ttft_s": -1,
    "load.queue_share": -1,
    "load.idle_while_waiting": -1,
    "load.empty_while_waiting": -1,
    "load.imbalance_p90": -1,
    "decision.regret_p90_ms": -1,
}


FIELD = re.compile(r"\{(run|config|round|name)\}")


def read_plan(path: Path) -> dict:
    """The plan file: JSON with `configs` ({name: {"command": template}}),
    and optionally `rounds`, `order`, `noise`, `out` and `jobs`."""
    try:
        plan = json.loads(path.read_text())
    except (OSError, ValueError) as problem:
        raise RunError(f"{path}: {problem}") from problem
    configs = plan.get("configs") or {}
    if len(configs) < 2:
        raise RunError(f"{path}: a plan compares two configurations or more")
    for name, config in configs.items():
        if not isinstance(config, dict) or not config.get("command"):
            raise RunError(f"{path}: configuration {name} has no command")
    plan.setdefault("name", path.stem)
    plan.setdefault("rounds", MIN_ROUNDS)
    plan.setdefault("noise", next(iter(configs)))
    if plan["noise"] not in configs:
        raise RunError(f"{path}: noise names {plan['noise']}, not a configuration")
    order = plan.get("order")
    if order is None:
        if plan["rounds"] < MIN_ROUNDS:
            raise RunError(
                f"{path}: {MIN_ROUNDS} rounds of each configuration at least"
            )
    else:
        counts = {name: order.count(name) for name in configs}
        if set(order) - set(configs) or len(set(counts.values())) != 1:
            raise RunError(f"{path}: order must name every configuration equally often")
        if min(counts.values()) < MIN_ROUNDS:
            raise RunError(
                f"{path}: {MIN_ROUNDS} rounds of each configuration at least"
            )
    plan["out"] = (path.parent / plan.get("out", f"{plan['name']}_runs")).resolve()
    plan["dir"] = path.parent.resolve()
    return plan


def schedule(plan: dict) -> list[dict]:
    """The runs in their order: the noise pair, then the rounds. Without an
    `order` each round reverses the one before (A B, B A, A B, ...), so that
    a drift over the session does not favour one configuration."""
    names = list(plan["configs"])
    order = plan.get("order")
    if order is None:
        order = [
            name
            for index in range(plan["rounds"])
            for name in (names if index % 2 == 0 else reversed(names))
        ]
    steps = [("noise", plan["noise"], index) for index in (1, 2)]
    seen: dict = {}
    for name in order:
        seen[name] = seen.get(name, 0) + 1
        steps.append(("round", name, seen[name]))
    found = []
    for number, (kind, name, index) in enumerate(steps, 1):
        label = f"noise-{name}-{index}" if kind == "noise" else f"{name}-r{index}"
        run = f"{number:02d}-{label}"
        config = plan["configs"][name]
        where = plan["out"] / (f"{run}.delivered" if config.get("import") else run)
        fields = {"run": where, "config": name, "round": index, "name": plan["name"]}
        # Only the four fields: a shell's own braces (`${HOME}`) stay as they are.
        command = FIELD.sub(
            lambda field, fields=fields: str(fields[field[1]]), config["command"]
        )
        found.append(
            {
                "run": run,
                "kind": kind,
                "config": name,
                "round": index,
                "command": command,
            }
        )
    return found


def run_step(plan: dict, step: dict) -> dict:
    """One run: the command, the import when the plan asks for it, the
    scorecard. A run directory that is already analyzed is kept."""
    out, config = plan["out"], plan["configs"][step["config"]]
    run = out / step["run"]
    if (run / "scorecard.json").is_file():
        card = compare.load(str(run))[2]
        ok = card.get("validity", {}).get("ok", False)
        return {"status": "done", "ok": ok, "kept": True}
    delivered = out / f"{step['run']}.delivered"
    for left in (run, delivered):
        if left.exists():  # of an attempt that failed: kept beside the new one
            tries = len(list(out.glob(f"{left.name}.failed-*")))
            left.rename(out / f"{left.name}.failed-{tries + 1}")
    code = subprocess.run(
        step["command"], shell=True, check=False, cwd=plan["dir"]
    ).returncode
    if code:
        return {"status": "failed", "why": f"the command exited with {code}"}
    try:
        if config.get("import"):
            how = config["import"] if isinstance(config["import"], dict) else {}
            requests = how.get("requests") and delivered / how["requests"]
            missing = importer.import_run(delivered, run, requests, how.get("set", {}))
            if missing:
                raise RunError(f"the run block lacks {', '.join(missing)}")
        card = scorecard.analyze(run, jobs=plan.get("jobs", 1))
    except RunError as problem:
        return {"status": "failed", "why": str(problem)}
    scorecard.write(card, run.name, run)
    return {"status": "done", "ok": card["validity"]["ok"]}


def report(plan: dict, steps: list[dict]) -> dict:
    """Every round, the comparison against the noise, the rounds won, and a
    conclusion where the protocol allows one."""
    out, names = plan["out"], list(plan["configs"])
    why = [f"{s['run']}: {s['why']}" for s in steps if s.get("status") == "failed"]
    why += [f"{s['run']} was not run" for s in steps if "status" not in s]
    result = {"plan": plan["name"], "baseline": names[0], "schedule": steps}
    done = [s for s in steps if s.get("status") == "done"]
    rounds = [
        f"{s['config']}={out / s['run']}"
        for n in names
        for s in done
        if s["kind"] == "round" and s["config"] == n
    ]
    noise = [f"noise={out / s['run']}" for s in done if s["kind"] == "noise"]
    if len(rounds) + len(noise) < 2:
        return result | {"conclusion": None, "why_no_conclusion": why}
    found = compare.compare(rounds + noise)
    why += [flag for flag in found["flags"] if flag.startswith("not comparable")]
    result["comparison"] = found
    share = found["metrics"].get("controllable_share", {}).get("configs", {})
    result["controllable_share"] = {n: share[n]["values"] for n in names if n in share}
    result["cards"] = {s["run"]: str(out / s["run"] / "scorecard.json") for s in done}
    won, said = {}, {}
    for path, sign in BETTER.items():
        metric = found["metrics"].get(path)
        base = metric and metric["configs"].get(names[0])
        for name in names[1:] if base else ():
            cell = metric["configs"].get(name)
            if cell is None or "round_diffs" not in cell:
                continue
            wins = sum(sign * diff > 0 for diff in cell["round_diffs"])
            won.setdefault(path, {})[name] = {
                "won": wins,
                "of": len(cell["round_diffs"]),
            }
            beyond = abs(cell["diff"]) > metric.get("noise", 0.0)
            if beyond and wins in (0, len(cell["round_diffs"])):
                said.setdefault(path, {})[name] = "better" if wins else "worse"
            else:
                said.setdefault(path, {})[name] = "within the noise"
    result["rounds_won"] = won
    result["conclusion"] = None if why else said
    return result | ({"why_no_conclusion": why} if why else {})


def render(result: dict) -> str:
    lines = [f"A/B  {result['plan']}   baseline {result['baseline']}"]
    for step in result["schedule"]:
        state = step.get("status", "not run") + (
            f": {step['why']}" if "why" in step else ""
        )
        lines.append(f"  {step['run']:<24} {state}")
    if result.get("conclusion") is None:
        lines.append("NO CONCLUSION")
        lines += [f"  {reason}" for reason in result.get("why_no_conclusion", ())]
    else:
        lines.append(
            "CONCLUSION  against the baseline, where every round agrees and the "
            "difference is beyond the noise; else the difference is within what "
            "two runs of one configuration differ by, which says the system has "
            "no margin there, not that the configuration does nothing"
        )
        for path, cells in result["conclusion"].items():
            for name, verdict in cells.items():
                rounds = result["rounds_won"][path][name]
                lines.append(
                    f"  {path:<28} {name}: {verdict}, won {rounds['won']} of {rounds['of']} rounds"
                )
    shares = result.get("controllable_share") or {}
    for name, values in shares.items():
        each = ", ".join("-" if v is None else f"{v:.1%}" for v in values)
        lines.append(f"controllable share  {name}: {each}")
    text = "\n".join(lines) + "\n"
    if "comparison" in result:
        text += compare.render(result["comparison"])
    return text


def run(
    path: Path, dry: bool = False, jobs: int | None = None
) -> tuple[dict | None, str]:
    """Runs what is left of the plan and reports. With `dry` only the
    schedule is printed. Returns the report and its text."""
    plan = read_plan(path)
    if jobs:
        plan["jobs"] = jobs
    steps = schedule(plan)
    if dry:
        lines = [f"{step['run']:<24} {step['command']}" for step in steps]
        return None, "\n".join(lines) + "\n"
    out = plan["out"]
    out.mkdir(parents=True, exist_ok=True)
    try:
        for step in steps:
            step |= run_step(plan, step)
    finally:
        result = report(plan, steps)
        text = render(result)
        (out / "ab_report.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / "ab_report.txt").write_text(text)
    return result, text
