# SPDX-License-Identifier: MIT
"""Controller-side Pier agent. No model commands run on the controller."""

from json import loads

from pier.agents.base import BaseAgent

from .agent import interact
from .client import Chat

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
        self, *args, endpoint, options, request_timeout, turns, compact_at, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.chat = Chat(endpoint, self.model_name, options, request_timeout)
        self.turns = turns
        self.compact_at = compact_at

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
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
                ):
                    invalid += 1
                    output = "Expected a non-empty command string."
                else:
                    try:
                        result = await environment.exec(command, timeout_sec=60)
                        output = f"Exit {result.return_code}\n{result.stdout or ''}\n{result.stderr or ''}"
                    except TimeoutError:
                        timeouts += 1
                        output = "Command timed out."
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": output[:16000],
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
        row = await interact(
            self.chat, prompt, [SHELL], execute, self.turns, self.compact_at
        )
        row["counts"].update(command_timeouts=timeouts, invalid_arguments=invalid)
        row["smoke_ok"] &= not (invalid or timeouts)
        context.metadata = {"evaluation": row}
