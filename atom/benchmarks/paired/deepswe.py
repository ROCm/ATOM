# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Drive trusted local DeepSWE tasks through Pier's isolated trial lifecycle."""

import asyncio
import hashlib
import json
import random
import shlex
from time import monotonic

from .client import digest

OUTPUT_LIMIT = 16_000
COMMAND_SECONDS = 60

# GNU timeout creates a process group. Its deadline kills the whole group,
# including timeout itself. Send the command's own exit code as a trailer so
# even a normal exit 137 is distinguishable from the watchdog firing.
_SHELL = r"""
timeout --signal=KILL "$1" bash -c '
    bash -c "$1" 2>&1 | { head -c "$2"; cat >/dev/null; }
    printf "\n%d" "${PIPESTATUS[0]}"
' paired "$2" "$3" &
group=$!
wait "$group" 2>/dev/null
status=$?

# Stop any remaining writers before returning. Orphaned zombies cannot write
# and may linger in containers without a reaping init process.
if kill -0 -- "-$group" 2>/dev/null; then
    kill -KILL -- "-$group" 2>/dev/null || true
    set -o pipefail
    for attempt in {1..20}; do
        if ps -eo pgid=,state= | awk -v g="$group" '
            $1 == g && $2 != "Z" { live = 1 }
            END { exit live }
        '; then break; fi
        if [ "$attempt" = 20 ]; then exit 1; fi
        sleep 0.05
    done
fi
case "$status" in
    0) ;;
    137) printf '\ntimeout' ;;
    *) exit 1 ;;
esac
"""


def cases(root, seed):
    import tomllib

    tasks = sorted(root.resolve().glob("*/task.toml"))
    random.Random(seed).shuffle(tasks)
    for path in tasks:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        verifier = config["verifier"]
        if (
            verifier["environment_mode"] != "separate"
            or not verifier.get("collect")
            or any(
                config[role]["network_mode"] != "no-network"
                for role in ("agent", "verifier")
            )
        ):
            raise ValueError(
                "requires separate offline agent and verifier environments"
            )
        folder = path.parent
        files = {
            p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*")
            if p.is_file()
        }
        yield folder.name, digest(files), (folder, config["agent"].get("timeout_sec"))


async def run_command(environment, command, deadline=None):
    """Return the shell tool response and whether the command timed out."""
    seconds = COMMAND_SECONDS
    if deadline is not None:
        seconds = min(seconds, deadline - monotonic())
        if seconds <= 0:
            # A zero duration disables GNU timeout. Never start an expired call.
            return "Command timed out.", True
    script = shlex.join(
        ["bash", "-c", _SHELL, "paired", str(seconds), command, str(OUTPUT_LIMIT)]
    )
    # Pier's own timeout only terminates the Compose client. Never continue
    # after losing that transport without confirmation from the container.
    job = asyncio.create_task(
        environment.exec(script, timeout_sec=COMMAND_SECONDS + 15)
    )
    try:
        result = await asyncio.shield(job)
    except asyncio.CancelledError:
        # Do not let Pier collect the patch while a command can still write.
        _command_result(await job)
        raise
    return _command_result(result)


def _command_result(result):
    output, sep, status = (result.stdout or "").rpartition("\n")
    if result.return_code or not sep or not (status.isdecimal() or status == "timeout"):
        raise RuntimeError("could not confirm container command completion")
    if status == "timeout":
        return "Command timed out.", True
    return f"Exit {status}\n{output}"[:OUTPUT_LIMIT], False


def scores(rewards):
    counts = {}
    for category in ("f2p", "p2p"):
        passed, total = (rewards[f"{category}_{key}"] for key in ("passed", "total"))
        if not (
            0 <= passed <= total
            and float(passed).is_integer()
            and float(total).is_integer()
        ):
            raise ValueError("invalid test counts")
        counts[category] = (int(passed), int(total))
    (fixed, failing), (kept, passing) = counts.values()
    if not failing:
        raise ValueError("no fail-to-pass tests")
    binary = int(fixed == failing and kept == passing)
    if rewards["reward"] != binary:
        raise ValueError("inconsistent verifier reward")
    return {
        "reward": [binary, 1],
        "partial": [(fixed + kept) / (failing + passing), 1],
        "f2p": [fixed / failing, 1],
        "p2p": [kept / passing if passing else 1.0, 1],
    }


def collect(result, folder):
    error = result.exception_info.exception_type if result.exception_info else None
    if error not in (None, "AgentTimeoutError", "VerifierTimeoutError"):
        raise RuntimeError("trial failed before scoring")
    artifacts = folder / "artifacts"
    entries = json.loads((artifacts / "manifest.json").read_text(encoding="utf-8"))
    patch = artifacts / "model.patch"
    if (
        not any(
            item["destination"] == "artifacts/model.patch"
            and item["type"] == "file"
            and item["status"] == "ok"
            for item in entries
        )
        or patch.is_symlink()
        or not patch.is_file()
    ):
        raise ValueError("missing or failed patch collection")
    metadata = getattr(result.agent_result, "metadata", None)
    if not metadata or not metadata.get("evaluation"):
        raise RuntimeError("missing agent evaluation")
    row = metadata["evaluation"]
    row["counts"]["patch_bytes"] = patch.stat().st_size
    if error == "VerifierTimeoutError":
        row["scores"] = {name: [0, 1] for name in ("reward", "partial", "f2p", "p2p")}
        row["agent_stop"] = row["stop"]
        row["stop"] = "verifier_timeout"
        row["smoke_ok"] = False
    else:
        # Pier still grades the patch on agent timeout. A later verifier
        # failure can leave the original timeout recorded but no rewards.
        rewards = getattr(result.verifier_result, "rewards", None)
        if not rewards:
            raise RuntimeError("missing verifier rewards")
        row["scores"] = scores(rewards)
        if error == "AgentTimeoutError":
            row["stop"] = "agent_timeout"
            row["smoke_ok"] = False
    return row


async def evaluate(chat, payload, turns, compact_at, trials):
    from pier.models.trial.config import (
        AgentConfig,
        EnvironmentConfig,
        TaskConfig,
        TrialConfig,
    )
    from pier.trial.trial import Trial

    path, task_timeout = payload
    config = TrialConfig(
        task=TaskConfig(path=path),
        trials_dir=trials,
        environment=EnvironmentConfig(type="docker"),
        agent=AgentConfig(
            import_path="atom.benchmarks.paired.pier_agent:PairedAgent",
            model_name=chat.model,
            kwargs={
                "endpoint": chat.url,
                "options": chat.options,
                "request_timeout": chat.timeout,
                "task_timeout": task_timeout,
                "turns": turns,
                "compact_at": compact_at,
            },
        ),
    )
    trial = await Trial.create(config)
    result = await trial.run()
    return collect(result, trials / config.trial_name)
