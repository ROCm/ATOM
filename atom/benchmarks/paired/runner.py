# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Plan, checkpoint and resume independent runs without retaining raw inputs."""

import asyncio
import json
import os
import tempfile
from importlib.metadata import version
from itertools import islice
from pathlib import Path

from . import automation, deepswe, multimodal
from .client import Chat, digest, http_workers
from .report import diagnostics, pairs, validate


def save(path, data):
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(data, tmp, allow_nan=False)
    os.replace(tmp.name, path)


def read(directory, *, complete=True):
    run = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if run["plan"]["id"] != digest({k: v for k, v in run["plan"].items() if k != "id"}):
        raise ValueError("changed run plan")
    run["rows"] = {}
    for path in (directory / "rows").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.pop("key") != path.stem or row.pop("run") != digest(
            [run["plan"]["id"], run["server"]]
        ):
            raise ValueError("row belongs to a different run or task")
        run["rows"][path.stem] = row
    validate(run, complete=complete)
    return run


def plan_run(args):
    if args.suite == "multimodal":
        inputs = multimodal.cases(args.input)
    elif args.suite == "automation":
        inputs = automation.cases(args.turns)
    else:
        inputs = deepswe.cases(args.input, args.seed)
    payloads, tasks = {}, {}
    for name, fingerprint, payload in islice(inputs, args.limit):
        if not isinstance(name, str) or not name:
            raise ValueError("expected a non-empty task ID")
        for repeat in range(args.repeats):
            key = f"{digest(name)}.{repeat}"
            if key in tasks:
                raise ValueError("duplicate task ID")
            tasks[key] = fingerprint
            payloads[key] = payload
    if not tasks:
        raise ValueError("no tasks selected")
    options = {
        "max_tokens": args.max_tokens,
        # JSON distinguishes 0, 0.0 and -0.0 when hashing the request.
        "temperature": args.temperature or 0.0,
        "seed": args.seed,
    }
    if args.token_ids:
        options["return_token_ids"] = True
    if args.stream:
        options.update(stream=True, stream_options={"include_usage": True})
    source = {
        path.name: path.read_text(encoding="utf-8")
        for path in Path(__file__).parent.glob("*.py")
    }
    plan = {
        "suite": args.suite,
        "tasks": tasks,
        "options": options,
        "turns": args.turns,
        "compact_at": args.compact_at,
        "workers": args.workers,
        "timeout": args.timeout,
        "client": digest(source),
    }
    baseline = {}
    if args.suite == "multimodal":
        plan["inline_thinking"] = args.inline_thinking
    elif args.suite == "automation":
        plan["verifiers"] = version("verifiers")
    elif args.suite == "deepswe":
        plan["pier"] = version("datacurve-pier")
    if args.replay:
        left, right = map(read, args.replay)
        old = left["plan"]
        old_cap = old["options"]["max_tokens"]
        original = dict(plan, options=dict(options, max_tokens=old_cap))
        if (
            original != {k: v for k, v in old.items() if k != "id"}
            or args.max_tokens <= old_cap
        ):
            raise ValueError("replay needs the original protocol and a larger budget")
        baseline = {
            k: a["first"]
            for k, a, b in pairs(left, right)
            if "length" in (a["stop"], b["stop"])
        }
        if not baseline:
            raise ValueError("no capped pairs")
        plan["tasks"] = {k: v for k, v in tasks.items() if k in baseline}
        # Identical original plans can still receive different token echoes.
        # Bind even the rows skipped on resume to their original prompts.
        plan["replay_of"] = digest([old["id"], baseline])
    plan["id"] = digest(plan)
    return plan, payloads, baseline, left["server"] if args.replay else None


async def run(args):
    plan, payloads, baseline, original_server = plan_run(args)
    if args.dry_run:
        return {"tasks": len(plan["tasks"]), "plan": plan["id"]}
    server = digest([args.url, args.model, args.revision])
    if args.replay and original_server != server:
        raise ValueError("supply this server's original run first")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (out / "plan.json").exists():
        prior = read(out, complete=False)
        if prior["plan"] != plan or prior["server"] != server:
            raise ValueError(
                "resume requires the same endpoint, revision, data and protocol"
            )
        done = prior["rows"]
    else:
        if any(out.iterdir()):
            raise ValueError("expected an empty output directory")
        save(out / "plan.json", {"plan": plan, "server": server})
        done = {}
    (out / "rows").mkdir(exist_ok=True)
    (out / "attempts").mkdir(exist_ok=True)

    async def evaluate(key):
        path = out / "attempts" / f"{key}.json"
        attempts = json.loads(path.read_text()) if path.exists() else []
        attempts.append("interrupted")
        save(path, attempts)
        options = dict(plan["options"])
        options["seed"] += int(key.split(".")[1])
        chat = Chat(args.url, args.model, options, args.timeout)
        try:
            payload = payloads[key]
            if args.suite == "multimodal":
                result = await multimodal.evaluate(
                    chat, payload, inline_thinking=plan["inline_thinking"]
                )
            elif args.suite == "automation":
                result = await automation.evaluate(chat, payload, args.turns)
            else:
                result = await deepswe.evaluate(
                    chat, payload, args.turns, args.compact_at, out / "trials"
                )
            if baseline and result["first"] != baseline[key]:
                raise ValueError("replay input changed")
            attempts[-1] = "scored"
            result["counts"]["retries"] = len(attempts) - 1
            save(
                out / "rows" / f"{key}.json",
                dict(result, key=key, run=digest([plan["id"], server])),
            )
        except Exception as exc:
            attempts[-1] = type(exc).__name__
            raise
        finally:
            save(path, attempts)

    # A traceback can retain an entire media request or tool conversation.
    # Keep only the first failure while the other trials finish and clean up.
    pending = (key for key in plan["tasks"] if key not in done)
    first_error = None

    async def worker():
        nonlocal first_error
        for key in pending:
            # Collect one outcome per worker so a failure does not cancel
            # other trials. Drop it before the next request starts.
            (error,) = await asyncio.gather(evaluate(key), return_exceptions=True)
            if isinstance(error, asyncio.CancelledError):
                raise error
            if first_error is None:
                first_error = error
            del error

    count = min(args.workers, len(plan["tasks"]) - len(done))
    if count:
        with http_workers(count):
            await asyncio.gather(*(worker() for _ in range(count)))
    if first_error is not None:
        raise first_error
    rows = read(out)["rows"]
    return {"tasks": len(rows), **diagnostics(rows)}
