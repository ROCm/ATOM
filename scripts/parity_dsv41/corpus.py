# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Build the DeepSeek-V4.1 parity corpus (render + parse cases).

Writes one JSON file read by both sides: the ATOMesh dumper
(`atom/mesh/tests/parity_dsv41/dumper.rs`) and the vLLM driver
(`vllm_side.py`). Output token ids of the parse cases come from the
checkpoint's `tokenizer.json` (no special tokens added) plus the EOS id, so
both sides parse the very same ids.

Usage: python3 corpus.py --model-dir <ckpt> --out corpus.json
       [--agentx-mmap <aiperf mmap dir>] [--agentx-n 3]
"""

import argparse
import copy
import json
import os
import random

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
EOS_ID = 1

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "days": {"type": "integer", "description": "Days ahead"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "搜索文档 (search the docs).",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "filters": {
                    "type": "object",
                    "properties": {
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "after": {"type": "string"},
                        "limits": {
                            "type": "object",
                            "properties": {"max": {"type": "integer"}},
                        },
                    },
                },
                "exact": {"type": "boolean"},
            },
            "required": ["query"],
        },
    },
}
RUN = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a shell command.",
        "parameters": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}, "timeout": {"type": "number"}},
            "required": ["cmd"],
        },
    },
}
NOPARAM = {
    "type": "function",
    "function": {"name": "get_time", "description": "Current time."},
}
TOOLS = [WEATHER, SEARCH, RUN]


def call(cid, name, args):
    return {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def req(messages, **extra):
    body = {"model": MODEL, "messages": messages}
    body.update(extra)
    return body


U = lambda text: {"role": "user", "content": text}
A = lambda text, **kw: {"role": "assistant", "content": text, **kw}
S = lambda text: {"role": "system", "content": text}
T = lambda cid, text: {"role": "tool", "tool_call_id": cid, "content": text}

TOOL_HISTORY = [
    S("You are a helpful assistant."),
    U("What's the weather in Hangzhou and Paris for 3 days? Also search the docs."),
    A(
        "I'll check both cities.",
        reasoning_content="Need weather for two cities, call in parallel.",
        tool_calls=[
            call("call_1", "get_weather", {"city": "杭州", "days": 3}),
            call("call_2", "get_weather", {"city": "Paris", "days": 3, "unit": "c"}),
            call(
                "call_3",
                "search_docs",
                {
                    "query": "天气 API ☀️",
                    "filters": {"tags": ["a", "b"], "limits": {"max": 5}},
                    "exact": False,
                },
            ),
        ],
    ),
    T("call_1", "杭州: 晴, 25°C"),
    T("call_2", '{"forecast": ["sun", "rain"], "temp_c": [21, 18]}'),
    T("call_3", ""),
    A(
        "Hangzhou is sunny; Paris has sun then rain.",
        reasoning_content="Summarize results.",
    ),
    U("Thanks! And tomorrow?"),
]


# ---------------------------------------------------------------------------
# Render cases
# ---------------------------------------------------------------------------
def render_cases():
    cases = []

    def add(cid, cat, body):
        cases.append({"id": cid, "category": cat, "request": body})

    add("single_user", "single_turn", req([U("Hello, who are you?")]))
    add("single_user_stream", "single_turn", req([U("hi")], stream=True, max_tokens=16))
    add("system_user", "system", req([S("You are terse."), U("2+2?")]))
    add(
        "developer_user",
        "system",
        req([{"role": "developer", "content": "Be terse."}, U("2+2?")]),
    )
    add(
        "system_mid_conversation",
        "system",
        req([S("A"), U("q1"), A("a1"), S("Now answer in French."), U("q2")]),
    )
    add("system_two_leading", "system", req([S("First."), S("Second."), U("q")]))
    long = [S("You are a long-conversation bot.")]
    for i in range(12):
        long.append(U(f"Turn {i}: tell me fact #{i} about the number {i * 7}."))
        long.append(A(f"Fact {i}: {i * 7} is {'even' if i * 7 % 2 == 0 else 'odd'}."))
    long.append(U("Summarize all facts."))
    add("long_multi_turn", "multi_turn", req(long))
    add(
        "multi_turn_no_system",
        "multi_turn",
        req([U("a"), A("b"), U("c"), A("d"), U("e")]),
    )
    # Reasoning content in history.
    rc = [
        U("Solve x+1=3"),
        A("x = 2", reasoning_content="Subtract 1 from both sides."),
        U("And x+2=5?"),
    ]
    add("history_reasoning_content", "reasoning_history", req(rc))
    add(
        "history_reasoning_alias",
        "reasoning_history",
        req(
            [
                U("q"),
                {"role": "assistant", "content": "a", "reasoning": "r via alias"},
                U("q2"),
            ]
        ),
    )
    # The alias where the history's reasoning is kept: tools present, or
    # drop_thinking off (vLLM reads `reasoning` over `reasoning_content`).
    alias_history = [
        U("Weather in Hangzhou?"),
        {
            "role": "assistant",
            "content": "Checking.",
            "reasoning": "r via alias",
            "tool_calls": [call("call_a", "get_weather", {"city": "杭州"})],
        },
        T("call_a", "Sunny."),
        {
            "role": "assistant",
            "content": "It is sunny.",
            "reasoning": "alias wins",
            "reasoning_content": "not this",
        },
        U("And tomorrow?"),
    ]
    add(
        "history_reasoning_alias_tools",
        "reasoning_history",
        req(alias_history, tools=TOOLS),
    )
    add(
        "history_reasoning_alias_keep",
        "reasoning_history",
        req(
            [U("q"), {"role": "assistant", "content": "a", "reasoning": "r via alias"}, U("q2")],
            chat_template_kwargs={"drop_thinking": False},
        ),
    )
    add(
        "history_reasoning_keep",
        "reasoning_history",
        req(rc, chat_template_kwargs={"drop_thinking": False}),
    )
    add(
        "history_reasoning_last_assistant",
        "reasoning_history",
        req([U("q"), A("partial answer", reasoning_content="thinking...")]),
    )
    add(
        "history_reasoning_chat_mode",
        "reasoning_history",
        req(rc, reasoning_effort="none"),
    )
    # Tools.
    add("tools_defined_only", "tools", req([U("Weather in Tokyo?")], tools=TOOLS))
    add(
        "tools_with_system",
        "tools",
        req([S("Use tools wisely."), U("Weather in Tokyo?")], tools=TOOLS),
    )
    add(
        "tools_with_developer",
        "tools",
        req(
            [{"role": "developer", "content": "Dev rules."}, U("Weather?")], tools=TOOLS
        ),
    )
    add("tools_noparam", "tools", req([U("time?")], tools=[NOPARAM]))
    add("tools_history_parallel", "tools", req(TOOL_HISTORY, tools=TOOLS))
    add(
        "tools_history_parallel_chat",
        "tools",
        req(TOOL_HISTORY, tools=TOOLS, reasoning_effort="none"),
    )
    add(
        "tools_history_no_tools_field",
        "tools",
        req(TOOL_HISTORY),
    )
    add(
        "tools_history_null_content",
        "tools",
        req(
            [
                U("weather?"),
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [call("c1", "get_weather", {"city": "Oslo"})],
                },
                T("c1", "cold"),
            ],
            tools=TOOLS,
        ),
    )
    add(
        "tools_history_nested_args",
        "tools",
        req(
            [
                U("search"),
                A(
                    "",
                    tool_calls=[
                        call(
                            "c1",
                            "search_docs",
                            {
                                "query": 'quote " and \\ backslash\nnewline',
                                "filters": {
                                    "tags": [],
                                    "after": None,
                                    "limits": {"max": 0},
                                },
                                "exact": True,
                            },
                        )
                    ],
                ),
                T(
                    "c1",
                    [
                        {"type": "text", "text": "part one"},
                        {"type": "text", "text": "part two"},
                    ],
                ),
                U("next"),
            ],
            tools=TOOLS,
        ),
    )
    add(
        "tools_history_float_args",
        "tools",
        req(
            [
                U("run"),
                A(
                    "",
                    tool_calls=[
                        call("c1", "run_shell", {"cmd": "ls -la", "timeout": 1.5})
                    ],
                ),
                T("c1", "total 0"),
            ],
            tools=TOOLS,
        ),
    )
    add(
        "tools_history_raw_bad_json_args",
        "tools",
        req(
            [
                U("run"),
                A(
                    "",
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "run_shell",
                                "arguments": '{"cmd": "dir C:\\kdir"}',
                            },
                        }
                    ],
                ),
                T("c1", "ok"),
            ],
            tools=TOOLS,
        ),
    )
    add(
        "tools_two_rounds",
        "tools",
        req(
            [
                U("weather then search"),
                A("", tool_calls=[call("c1", "get_weather", {"city": "Rome"})]),
                T("c1", "hot"),
                A("", tool_calls=[call("c2", "search_docs", {"query": "rome"})]),
                T("c2", "results"),
                A("Done."),
                U("ok"),
            ],
            tools=TOOLS,
        ),
    )
    # Thinking / effort variants.
    base = [U("Explain recursion briefly.")]
    for effort in ["none", "minimal", "low", "medium", "high", "xhigh", "max"]:
        add(f"effort_top_{effort}", "thinking", req(base, reasoning_effort=effort))
    for name, kw in [
        ("ctk_thinking_false", {"thinking": False}),
        ("ctk_thinking_true", {"thinking": True}),
        ("ctk_enable_thinking_false", {"enable_thinking": False}),
        ("ctk_enable_thinking_true", {"enable_thinking": True}),
        ("ctk_effort_30", {"reasoning_effort": 30}),
        ("ctk_effort_max", {"reasoning_effort": "max"}),
        ("ctk_effort_low", {"reasoning_effort": "low"}),
        ("ctk_effort_none", {"reasoning_effort": "none"}),
        ("ctk_thinking_mode_chat", {"thinking_mode": "chat"}),
        (
            "ctk_thinking_false_effort_high",
            {"thinking": False, "reasoning_effort": "high"},
        ),
    ]:
        add(name, "thinking", req(base, chat_template_kwargs=kw))
    add("top_thinking_disabled", "thinking", req(base, thinking={"type": "disabled"}))
    add("top_thinking_enabled", "thinking", req(base, thinking={"type": "enabled"}))
    add(
        "effort_top_low_ctk_thinking_false",
        "thinking",
        req(base, reasoning_effort="low", chat_template_kwargs={"thinking": False}),
    )
    add(
        "effort_top_none_ctk_thinking_true",
        "thinking",
        req(base, reasoning_effort="none", chat_template_kwargs={"thinking": True}),
    )
    add(
        "effort_top_high_ctk_effort_30",
        "thinking",
        req(
            base, reasoning_effort="high", chat_template_kwargs={"reasoning_effort": 30}
        ),
    )
    # tool_choice.
    for tc_name, tc in [
        ("auto", "auto"),
        ("none", "none"),
        ("required", "required"),
        ("named", {"type": "function", "function": {"name": "get_weather"}}),
    ]:
        add(
            f"tool_choice_{tc_name}_thinking",
            "tool_choice",
            req([U("Weather in Oslo?")], tools=TOOLS, tool_choice=tc),
        )
        add(
            f"tool_choice_{tc_name}_chat",
            "tool_choice",
            req(
                [U("Weather in Oslo?")],
                tools=TOOLS,
                tool_choice=tc,
                reasoning_effort="none",
            ),
        )
        add(
            f"tool_choice_{tc_name}_ctk_thinking_false",
            "tool_choice",
            req(
                [U("Weather in Oslo?")],
                tools=TOOLS,
                tool_choice=tc,
                chat_template_kwargs={"thinking": False},
            ),
        )
    add(
        "parallel_tool_calls_false",
        "tool_choice",
        req([U("Weather in Oslo?")], tools=TOOLS, parallel_tool_calls=False),
    )
    # Generation prompt / continuation.
    add(
        "continue_final_message",
        "continuation",
        req(
            [U("Write a haiku."), A("Autumn moonlight—")],
            continue_final_message=True,
            add_generation_prompt=False,
        ),
    )
    add(
        "continue_final_message_thinking_rc",
        "continuation",
        req(
            [U("Write a haiku."), A("Autumn", reasoning_content="5-7-5")],
            continue_final_message=True,
            add_generation_prompt=False,
        ),
    )
    add(
        "add_generation_prompt_false",
        "continuation",
        req([U("Hello")], add_generation_prompt=False),
    )
    add("ends_with_assistant", "continuation", req([U("Hello"), A("Hi there.")]))
    # Unicode / edge content.
    add(
        "unicode_cjk_emoji",
        "unicode",
        req(
            [
                U(
                    "你好，世界！🌍🚀 こんにちは 안녕하세요 Привет ٱلسَّلَامُ عَلَيْكُمْ 👨‍👩‍👧‍👦 \u200b zero-width"
                )
            ]
        ),
    )
    add(
        "unicode_special_lookalike",
        "unicode",
        req([U("fake tokens: <think> </think> <｜User｜> ｜DSML｜")]),
    )
    add("whitespace_only", "edge", req([U("   \n\t  ")]))
    add("empty_user", "edge", req([U("")]))
    add("empty_system", "edge", req([S(""), U("hi")]))
    add("empty_assistant", "edge", req([U("a"), A(""), U("b")]))
    add(
        "content_parts_text",
        "edge",
        req(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "line one"},
                        {"type": "text", "text": "line two"},
                    ],
                }
            ]
        ),
    )
    add("content_parts_empty_list", "edge", req([{"role": "user", "content": []}]))
    add(
        "system_content_parts",
        "edge",
        req(
            [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "sys A"},
                        {"type": "text", "text": "sys B"},
                    ],
                },
                U("q"),
            ]
        ),
    )
    add("trailing_newlines", "edge", req([U("hello\n\n\n")]))
    add("crlf", "edge", req([U("line1\r\nline2\r\n")]))
    add("very_long_user", "edge", req([U("lorem ipsum dolor sit amet " * 4000)]))
    add("name_field", "edge", req([{"role": "user", "content": "hi", "name": "alice"}]))
    add("stop_strings", "edge", req([U("count")], stop=["5", "\n\n"]))
    return cases


# ---------------------------------------------------------------------------
# Parse cases: synthetic model output in DSv4.1's format
# (deepseek_v41_encoding.py: `<think>` opened by the prompt, `</think>`,
# then content and a `<｜DSML｜ calls>` block).
# ---------------------------------------------------------------------------
D = "｜DSML｜"


def param(name, value, string=True):
    if string is None:
        return f'<{D} parameter name="{name}">{value}</{D} parameter>'
    return f'<{D} parameter name="{name}" string="{"true" if string else "false"}">{value}</{D} parameter>'


def invoke(name, *params):
    return f'<{D} invoke name="{name}">\n' + "\n".join(params) + f"\n</{D} invoke>"


def calls(*invokes, block="calls"):
    return f"\n\n<{D} {block}>\n" + "\n".join(invokes) + f"\n</{D} {block}>"


def parse_cases():
    q = [U("Weather in Hangzhou?")]
    think = req(q, tools=TOOLS)
    chat = req(q, tools=TOOLS, reasoning_effort="none")
    chat_ctk = req(q, tools=TOOLS, chat_template_kwargs={"thinking": False})
    notools_think = req(q)
    notools_chat = req(q, reasoning_effort="none")
    w1 = invoke("get_weather", param("city", "杭州"), param("days", "3", False))
    w2 = invoke("get_weather", param("city", "Paris"), param("unit", "c"))
    s_nested = invoke(
        "search_docs",
        param("query", '天气 "quoted" ☀️\nline2'),
        param(
            "filters",
            json.dumps({"tags": ["a", "b"], "limits": {"max": 5}}, ensure_ascii=False),
            False,
        ),
        param("exact", "true", False),
    )
    cases = []

    def add(cid, cat, body, text, finish="stop", eos=True):
        cases.append(
            {
                "id": cid,
                "category": cat,
                "request": body,
                "text": text,
                "finish_reason": finish,
                "eos": eos,
            }
        )

    # No generation prompt after the final user turn: the prompt opens no
    # block, and the reply's start is vLLM's to decide (reasoning_ended).
    add(
        "no_generation_prompt_think",
        "reasoning",
        req(q, add_generation_prompt=False),
        "Hello there.",
    )
    # Thinking mode, tools present.
    add(
        "think_content",
        "reasoning",
        think,
        "The user asks about weather.\nI should answer.</think>It is sunny in Hangzhou.",
    )
    add(
        "think_tool_single",
        "tool_call",
        think,
        "Need the weather tool.</think>" + calls(w1).lstrip("\n"),
    )
    add(
        "think_content_then_tool",
        "tool_call",
        think,
        "Call it.</think>Let me check." + calls(w1),
    )
    add(
        "think_parallel_tools",
        "tool_call",
        think,
        "Two cities.</think>Checking both." + calls(w1, w2),
    )
    add("think_nested_args", "tool_call", think, "Search.</think>" + calls(s_nested))
    add(
        "think_tool_noparam",
        "tool_call",
        req(q, tools=[NOPARAM]),
        "Time.</think>" + calls(invoke("get_time", "").replace("\n\n", "\n")),
    )
    add("think_empty_reasoning", "reasoning", think, "</think>Direct answer.")
    add(
        "think_truncated_reasoning",
        "reasoning",
        think,
        "I am still thinking about the weather and",
        finish="length",
        eos=False,
    )
    add(
        "think_truncated_tool",
        "malformed",
        think,
        "x</think>" + calls(w1)[: len(calls(w1)) - 30],
        finish="length",
        eos=False,
    )
    add(
        "think_tool_inside_reasoning",
        "malformed",
        think,
        "Let me call" + calls(w1) + "</think>after",
    )
    add(
        "think_text_after_tool",
        "malformed",
        think,
        "x</think>" + calls(w1) + "\nTrailing text.",
    )
    add(
        "think_tool_no_string_attr",
        "malformed",
        think,
        "x</think>"
        + calls(
            invoke("get_weather", param("city", "Oslo", None), param("days", "2", None))
        ),
    )
    add(
        "think_tool_v4_block_name",
        "malformed",
        think,
        "x</think>" + calls(w1, block="tool_calls"),
    )
    add(
        "think_tool_unknown_name",
        "malformed",
        think,
        "x</think>" + calls(invoke("not_a_tool", param("a", "b"))),
    )
    add(
        "think_tool_wrapper_args",
        "malformed",
        think,
        "x</think>"
        + calls(
            invoke(
                "get_weather", param("arguments", json.dumps({"city": "Oslo"}), False)
            )
        ),
    )
    add(
        "think_tool_json_body",
        "malformed",
        think,
        "x</think>" + calls(invoke("get_weather", '{"city": "Oslo", "days": 1}')),
    )
    # A call without its block (vLLM's CONTENT -> INVOKE_PREFIX).
    add("think_bare_invoke", "malformed", think, "x</think>Let me check.\n" + w1)
    add("think_bare_invoke_only", "malformed", think, "x</think>\n\n" + w1)
    # Calls after a block's closer: a second block, a bare call; the text
    # between and after them dropped.
    add(
        "think_two_blocks",
        "malformed",
        think,
        "x</think>Hi." + calls(w1) + "\nmiddle text\n" + calls(w2) + "\ntrailing",
    )
    add(
        "think_block_then_bare_invoke",
        "malformed",
        think,
        "x</think>Hi." + calls(w1) + "\nmid\n" + w2 + "\nafter",
    )
    # Values typed by the tool's schema (`_fix_arg_types`).
    add(
        "think_schema_coercion",
        "malformed",
        think,
        "x</think>"
        + calls(
            invoke(
                "get_weather",
                param("city", "false", False),
                param("days", "3", True),
            ),
            invoke(
                "search_docs",
                param("query", "12", False),
                param("filters", '{"limits": {"max": "5"}}', True),
                param("exact", "True", True),
            ),
            invoke("run_shell", param("cmd", "ls"), param("timeout", "2.0", True)),
        ),
    )
    add(
        "think_bad_json_nonstring",
        "malformed",
        think,
        "x</think>"
        + calls(
            invoke("get_weather", param("city", "Oslo"), param("days", "three", False))
        ),
    )
    add("think_double_think_open", "malformed", think, "<think>again</think>Answer.")
    add("think_unicode", "unicode", think, "思考中… 🤔</think>答案：晴天 ☀️ 👨‍👩‍👧")
    add(
        "think_multiline_content",
        "reasoning",
        think,
        "r1\n\nr2\n</think>\n\nPara one.\n\nPara two.\n",
    )
    add(
        "think_whitespace_tool_param",
        "tool_call",
        think,
        "x</think>"
        + calls(
            invoke(
                "run_shell",
                param("cmd", "  echo  hi  \n"),
                param("timeout", " 2.5 ", False),
            )
        ),
    )
    # Chat mode (thinking off).
    add("chat_content", "chat_mode", chat, "It is sunny in Hangzhou.")
    add("chat_content_then_tool", "chat_mode", chat, "Let me check." + calls(w1))
    add("chat_tool_only", "chat_mode", chat, calls(w1).lstrip("\n"))
    add("chat_stray_think_close", "chat_mode", chat, "oops</think>visible text")
    add(
        "chat_ctk_thinking_false_content",
        "chat_mode",
        chat_ctk,
        "Plain answer, thinking disabled via chat_template_kwargs.",
    )
    add("chat_ctk_thinking_false_tool", "chat_mode", chat_ctk, "Checking." + calls(w1))
    # No tools in the request.
    add("notools_think_content", "no_tools", notools_think, "reason</think>answer")
    add(
        "notools_think_dsml_text",
        "no_tools",
        notools_think,
        "reason</think>text" + calls(w1),
    )
    add("notools_chat_content", "no_tools", notools_chat, "plain")
    # tool_choice none with tools.
    add(
        "toolchoice_none_dsml",
        "tool_choice",
        req(q, tools=TOOLS, tool_choice="none"),
        "r</think>text" + calls(w1),
    )
    # Forced tool choice (thinking off: ATOMesh refuses it in thinking mode).
    req_required = req(q, tools=TOOLS, tool_choice="required", reasoning_effort="none")
    req_named = req(
        q,
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        reasoning_effort="none",
    )
    add("required_dsml", "forced", req_required, calls(w1).lstrip("\n"))
    add(
        "required_json",
        "forced",
        req_required,
        json.dumps(
            [{"name": "get_weather", "parameters": {"city": "杭州", "days": 3}}],
            ensure_ascii=False,
        ),
    )
    add("named_dsml", "forced", req_named, calls(w1).lstrip("\n"))
    add(
        "named_json",
        "forced",
        req_named,
        json.dumps({"city": "杭州", "days": 3}, ensure_ascii=False),
    )
    add(
        "required_dsml_thinking",
        "forced",
        req(q, tools=TOOLS, tool_choice="required"),
        "r</think>" + calls(w1),
    )
    return cases


def schedules(n, seed):
    rng = random.Random(seed)
    out = {"whole": [n], "tok1": [1] * n}
    for name, hi in (("rand4", 4), ("rand13", 13)):
        sizes, left = [], n
        while left > 0:
            s = min(left, rng.randint(1, hi))
            sizes.append(s)
            left -= s
        out[name] = sizes
    return out


# ---------------------------------------------------------------------------
# AgentX (aiperf mmap of semianalysis cc-traces, as `agentx profile` sends it)
# ---------------------------------------------------------------------------
def agentx_cases(mmap_dir, n_convs, max_bytes=1_500_000):
    with open(os.path.join(mmap_dir, "index.dat")) as f:
        idx = json.load(f)
    cases = []
    with open(os.path.join(mmap_dir, "dataset.dat"), "rb") as f:
        ids = idx["conversation_ids"]
        picked = 0
        for cid in ids[1::37]:
            o = idx["offsets"][cid]
            f.seek(o["offset"])
            conv = json.loads(f.read(o["size"]))
            history = []
            made = 0
            for k, turn in enumerate(conv["turns"][:6]):
                if turn.get("reset_context"):
                    history = []
                history.extend(turn.get("raw_messages") or [])
                if conv.get("system_message"):
                    msgs = [S(conv["system_message"])] + history
                else:
                    msgs = list(history)
                body = req(
                    copy.deepcopy(msgs), max_tokens=turn.get("max_tokens"), stream=True
                )
                if turn.get("raw_tools"):
                    body["tools"] = turn["raw_tools"]
                if len(json.dumps(body)) > max_bytes or not msgs:
                    continue
                cases.append(
                    {
                        "id": f"agentx_{cid[:8]}_t{k}",
                        "category": "agentx",
                        "request": body,
                    }
                )
                made += 1
            picked += made > 0
            if picked >= n_convs:
                break
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--agentx-mmap", default=None)
    ap.add_argument("--agentx-n", type=int, default=3)
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    rcases = render_cases()
    if args.agentx_mmap and os.path.isdir(args.agentx_mmap):
        rcases += agentx_cases(args.agentx_mmap, args.agentx_n)
    pcases = parse_cases()
    for i, case in enumerate(pcases):
        ids = tok.encode(case["text"], add_special_tokens=False).ids
        if case.pop("eos"):
            ids.append(EOS_ID)
        case["output_ids"] = ids
        case["schedules"] = schedules(len(ids), 1000 + i)
    corpus = {
        "model": MODEL,
        "parser_configs": [
            # The gRPC router in front of vLLM (`--backend vllm`), no parser
            # flags: vLLM's reading, with deepseek_v41 / dsml_v41_vllm by default
            # for a DeepSeek-V4.1 checkpoint. Render cases use this one.
            {
                "name": "vllm_default",
                "reasoning_parser": None,
                "tool_call_parser": None,
                "reading": "vllm",
            },
            # The same, with the parsers named explicitly (`dsml_v41` is
            # ATOM's reading of the block, `dsml_v41_vllm` vLLM's).
            {
                "name": "vllm_explicit",
                "reasoning_parser": "deepseek_v41",
                "tool_call_parser": "dsml_v41_vllm",
                "reading": "vllm",
            },
            # Before this change (gRPC to other backends): the router's own
            # reading, the model name picking the parsers (none for reasoning).
            {
                "name": "router_default",
                "reasoning_parser": None,
                "tool_call_parser": None,
                "reading": "router",
            },
        ],
        "render_cases": rcases,
        "parse_cases": pcases,
    }
    with open(args.out, "w") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=1)
    print(
        f"corpus: {len(rcases)} render cases, {len(pcases)} parse cases -> {args.out}"
    )


if __name__ == "__main__":
    main()
