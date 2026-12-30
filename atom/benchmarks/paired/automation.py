# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Optional adapter for the public AutomationBench API simulator."""

import hashlib
import json
from pathlib import Path

from .agent import interact
from .client import digest


def simulator_fingerprint(root):
    # The API simulator reads JSONC schemas at runtime, including in editable
    # installs where package versions do not track changes to those files.
    return digest(
        {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*")
            if p.suffix in {".py", ".jsonc"} and p.is_file()
        }
    )


def _search_index(search):
    # AutomationBench 1.5.0.1 ranks endpoints using the cached lines unless
    # a schema is newer. Reconstruct a cold index without writing during
    # planning, so a normal cache fill doesn't invalidate the next resume.
    index = search.INDEX_FILE
    if index.is_file():
        modified = index.stat().st_mtime
        if all(
            p.stat().st_mtime <= modified for p in search.SCHEMAS_DIR.glob("*.jsonc")
        ):
            return index.read_text().splitlines()
    return [
        search._build_index_line(name, endpoint)
        for name, schema in sorted(search._load_schemas().items())
        for endpoint in schema["endpoints"]
    ]


def cases(turns):
    import automationbench
    from automationbench.domains import PUBLIC_DOMAINS, get_combined_dataset
    from automationbench.rubric import create_rubric
    from automationbench.runner import AutomationBenchEnv
    from automationbench.tools.api import search

    dataset = get_combined_dataset(PUBLIC_DOMAINS)
    env = AutomationBenchEnv(
        dataset=dataset, rubric=create_rubric(), toolset="api", max_turns=turns
    )

    source = simulator_fingerprint(Path(automationbench.__file__).parent)
    simulator = digest([source, _search_index(search)])
    for row in dataset:
        info = row["info"]
        if isinstance(info, str):
            info = json.loads(info)
        yield info["task_name"], digest([simulator, row]), (env, row)


async def evaluate(chat, payload, turns):
    from automationbench.rubric import partial_credit
    from verifiers.types import AssistantMessage, ToolCall

    env, row = payload
    state = await env.setup_state(dict(row))
    tools = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in state["tool_defs"]
    ]

    async def execute(calls):
        message = AssistantMessage(
            tool_calls=[
                ToolCall(
                    id=c["id"],
                    name=c["function"]["name"],
                    arguments=c["function"]["arguments"],
                )
                for c in calls
            ]
        )
        responses = await env.env_response([message], state)
        return [r.model_dump(exclude_none=True) for r in responses]

    result = await interact(chat, row["prompt"], tools, execute, turns)
    score = partial_credit(state)
    result["scores"] = {"reward": [score, 1], "pass": [int(score == 1), 1]}
    return result
