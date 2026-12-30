# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Controller-side Pier agent. No model commands run on the controller."""

from json import loads
from time import monotonic

from pier.agents.base import BaseAgent

from .agent import interact
from .client import Chat
from .deepswe import run_command

SHELL = {
    "type": "function",
    "function": {
        "name": "shell",
        "description": "Run a command inside the task container. Each call starts in the repository.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}


class PairedAgent(BaseAgent):
    @staticmethod
    def name():
        return "paired-chat"

    def version(self):
        return "1"

    def __init__(
        self,
        *args,
        endpoint,
        options,
        request_timeout,
        task_timeout,
        turns,
        compact_at,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.chat = Chat(endpoint, self.model_name, options, request_timeout)
        self.task_timeout = task_timeout
        self.turns = turns
        self.compact_at = compact_at

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        deadline = (
            monotonic() + self.task_timeout if self.task_timeout is not None else None
        )
        timeouts = 0
        invalid = 0

        async def execute(calls):
            nonlocal timeouts, invalid
            results = []
            for call in calls:
                data = loads(call["function"]["arguments"])
                command = data.get("command")
                if (
                    set(data) != {"command"}
                    or not isinstance(command, str)
                    or not command.strip()
                    or "\x00" in command
                ):
                    invalid += 1
                    output = "Expected a non-empty command string without NUL."
                else:
                    output, timed_out = await run_command(
                        environment, command, deadline
                    )
                    timeouts += int(timed_out)
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": output,
                    }
                )
            return results

        prompt = [
            {
                "role": "system",
                "content": "Work inside the repository using shell. Test and commit your changes. "
                "Finish with a short report when ready for grading.",
            },
            {"role": "user", "content": instruction},
        ]
        row = {}
        try:
            await interact(
                self.chat,
                prompt,
                [SHELL],
                execute,
                self.turns,
                self.compact_at,
                progress=row,
            )
        except TimeoutError as exc:
            # Pier's wait_for would otherwise classify a transport timeout as
            # exhaustion of the task budget. Budget expiry cancels this coroutine.
            raise RuntimeError("agent request timed out") from exc
        finally:
            if row["first"] is None:
                row["first"] = {
                    "request": self.chat.first_request,
                    "prompt_tokens": None,
                }
                row["counts"]["missing_first_reply"] = 1
            row["counts"] = dict(
                row["counts"], command_timeouts=timeouts, invalid_arguments=invalid
            )
            row["smoke_ok"] &= not (invalid or timeouts)
            context.metadata = {"evaluation": row}
