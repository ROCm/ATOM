# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Drive trusted local DeepSWE tasks through Pier's isolated trial lifecycle."""

import hashlib
import json
import random
import shlex

from .client import digest

OUTPUT_LIMIT = 16_000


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
        yield folder.name, digest(files), folder


async def run_command(environment, command):
    """Return the shell tool response and whether the command timed out."""
    timeout_sec = 60
    # Pier buffers all output on the host. Limit the combined stream in the
    # container, draining the rest so SIGPIPE cannot interrupt a long command.
    script = (
        f"bash -c {shlex.quote(command)} 2>&1 | "
        f"{{ head -c {OUTPUT_LIMIT}; cat >/dev/null; }}\n"
        'exit "${PIPESTATUS[0]}"'
    )
    try:
        result = await environment.exec(script, timeout_sec=timeout_sec)
    except (TimeoutError, RuntimeError) as exc:
        # Pier 0.3.1's Docker backend wraps the timeout in a RuntimeError.
        # Other backend failures must still abort the trial.
        timeout_message = f"Command timed out after {timeout_sec} seconds"
        if isinstance(exc, RuntimeError) and str(exc) != timeout_message:
            raise
        return "Command timed out.", True
    output = f"Exit {result.return_code}\n{result.stdout or ''}\n{result.stderr or ''}"
    return output[:OUTPUT_LIMIT], False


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


async def evaluate(chat, path, turns, compact_at, trials):
    from pier.models.trial.config import (
        AgentConfig,
        EnvironmentConfig,
        TaskConfig,
        TrialConfig,
    )
    from pier.trial.trial import Trial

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
                "turns": turns,
                "compact_at": compact_at,
            },
        ),
    )
    trial = await Trial.create(config)
    result = await trial.run()
    return collect(result, trials / config.trial_name)
