# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A bounded chat loop. Only a benchmark environment can execute actions."""

import json
from collections import Counter


def valid_calls(calls, tools):
    names = {tool["function"]["name"] for tool in tools}
    ids = set()
    try:
        for call in calls:
            function = call["function"]
            if (
                call["type"] != "function"
                or not isinstance(call["id"], str)
                or not call["id"]
                or call["id"] in ids
                or function["name"] not in names
                or not isinstance(json.loads(function["arguments"]), dict)
            ):
                return False
            ids.add(call["id"])
    except (KeyError, TypeError, ValueError):
        return False
    return True


async def interact(chat, prompt, tools, execute, turns, compact_at=0, *, progress=None):
    history = list(prompt)
    counts = Counter()
    # Pier can cancel the loop at any await and still grade the partial patch.
    if progress is None:
        progress = {}
    progress.update(first=None, counts=counts, stop="interrupted", smoke_ok=False)
    stop = "turn_limit"
    for _ in range(turns):
        reply = await chat(history, tools)
        if progress["first"] is None:
            progress["first"] = reply.identity
        counts["turns"] += 1
        counts["output_tokens"] += reply.completion
        counts["input_tokens"] += reply.prompt
        counts["peak_prompt"] = max(counts["peak_prompt"], reply.prompt)
        if reply.finish == "length":
            stop = "length"
            break
        content = reply.message.get("content") or ""
        calls = reply.message.get("tool_calls") or []
        if not calls and reply.finish == "stop":
            stop = "finished" if content.strip() else "empty"
            break
        if not calls or not valid_calls(calls, tools):
            stop = "malformed"
            break
        turn = {"role": "assistant", "content": content, "tool_calls": calls}
        # Some chat templates require the assistant's reasoning on tool turns.
        # Keep it in this conversation only, never in the saved results.
        for key in ("reasoning", "reasoning_content"):
            if reply.message.get(key) is not None:
                turn[key] = reply.message[key]
        history.append(turn)
        # Count calls issued by the model even if execution is cancelled mid-batch.
        counts["calls"] += len(calls)
        results = await execute(calls)
        if [r["tool_call_id"] for r in results] != [c["id"] for c in calls]:
            raise ValueError("missing or misordered tool result")
        history.extend(results)
        if (
            compact_at
            and reply.prompt + reply.completion >= compact_at
            and counts["turns"] < turns
        ):
            # A summary is data, never a tool invocation. On rejection the
            # original history, including every call/result pair, stays intact.
            summary = await chat(
                history
                + [
                    {
                        "role": "user",
                        "content": "Summarize progress, evidence and remaining work for continuation. Use plain text.",
                    }
                ]
            )
            counts["summary_tokens"] += summary.completion
            counts["summary_input_tokens"] += summary.prompt
            counts["peak_prompt"] = max(counts["peak_prompt"], summary.prompt)
            body = (summary.message.get("content") or "").strip()
            if (
                summary.finish == "stop"
                and not summary.message.get("tool_calls")
                and body
            ):
                counts["summaries"] += 1
                history = [
                    *prompt,
                    {"role": "assistant", "content": body},
                    {"role": "user", "content": "Continue the task from this summary."},
                ]
            else:
                counts["rejected_summaries"] += 1
    progress["stop"] = stop
    progress["smoke_ok"] = bool(
        stop == "finished" and counts["calls"] and not counts["rejected_summaries"]
    )
    progress["counts"] = dict(counts)
    return progress
