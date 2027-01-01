# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Drive trusted local DeepSWE tasks through Pier's isolated trial lifecycle."""

import asyncio
import hashlib
import json
import random
import shlex
import stat
from pathlib import Path
from time import monotonic

from .client import digest

OUTPUT_LIMIT = 16_000
COMMAND_SECONDS = 60

_SHELL = Path(__file__).with_name("shell_runner.py").read_text(encoding="utf-8")


def task_inputs(folder):
    if folder.is_symlink():
        raise ValueError("expected a task directory without symlinks")
    # Docker build inputs include permissions and directories, even empty ones.
    entries = {".": ("directory", stat.S_IMODE(folder.stat().st_mode))}
    config = None
    for path in folder.rglob("*"):
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise ValueError("expected a self-contained task without symlinks")
        name = path.relative_to(folder).as_posix()
        permissions = stat.S_IMODE(mode)
        if stat.S_ISDIR(mode):
            entries[name] = ("directory", permissions)
        elif stat.S_ISREG(mode):
            data = path.read_bytes()
            entries[name] = ("file", permissions, hashlib.sha256(data).hexdigest())
            if name == "task.toml":
                config = data
        else:
            raise ValueError("expected regular files and directories in task")
    if config is None:
        raise ValueError("missing task.toml")
    return digest(entries), config


def cases(root, seed):
    import tomllib

    tasks = sorted(root.resolve().glob("*/task.toml"))
    random.Random(seed).shuffle(tasks)
    for path in tasks:
        folder = path.parent
        fingerprint, raw = task_inputs(folder)
        config = tomllib.loads(raw.decode("utf-8"))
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
        yield folder.name, fingerprint, (
            folder,
            config["agent"].get("timeout_sec"),
            fingerprint,
        )


def _command_timeout(counts):
    # A cancelled tool call never returns to the agent's execution loop.
    # Account for the timeout where it is confirmed, including during cleanup.
    if counts is not None:
        counts["command_timeouts"] = counts.get("command_timeouts", 0) + 1
    return "Command timed out.", True


async def run_command(environment, command, deadline=None, *, counts=None):
    """Return the shell tool response and whether the command timed out."""
    # The Linux controller and local Docker task share CLOCK_MONOTONIC.
    # Charge dispatch and interpreter startup to this same deadline.
    now = monotonic()
    command_deadline = now + COMMAND_SECONDS
    if deadline is not None:
        command_deadline = min(command_deadline, deadline)
    if command_deadline <= now:
        return _command_timeout(counts)
    script = shlex.join(
        [
            "python3",
            "-I",
            "-S",
            "-c",
            _SHELL,
            str(command_deadline),
            command,
            str(OUTPUT_LIMIT),
        ]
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
        _command_result(await job, counts)
        raise
    finally:
        # Break the task -> exception -> frame -> task reference cycle.
        del job
    return _command_result(result, counts)


def _command_result(result, counts):
    output, sep, status = (result.stdout or "").rpartition("\n")
    if result.return_code or not sep or not (status.isdecimal() or status == "timeout"):
        raise RuntimeError("could not confirm container command completion")
    if status == "timeout":
        return _command_timeout(counts)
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

    path, task_timeout, expected = payload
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
    if task_inputs(path)[0] != expected:
        raise ValueError("task changed after planning")
    trial = await Trial.create(config)
    result = await trial.run()
    if task_inputs(path)[0] != expected:
        raise ValueError("task changed during trial")
    return collect(result, trials / config.trial_name)
