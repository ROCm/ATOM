# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A chat template's own refusal (``raise_exception``) is a 400 on every
chat-shaped route, with the template's text; it was a 500. And a history tool
call with empty ``arguments`` renders as ``{}``, not ``{"_raw": ""}``.

The template is rendered by a real Hugging Face tokenizer built offline, so
the error is the ``jinja2.TemplateError`` transformers raises for it."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from atom.entrypoints.openai import api_server

REFUSAL = "Conversation roles must alternate user/assistant/user/assistant/..."

# A generic template that refuses a conversation whose user and assistant
# turns do not alternate, and renders each tool call's arguments as JSON.
TEMPLATE = (
    "{%- for m in messages if m.role in ['user', 'assistant'] -%}"
    "{%- if (m.role == 'user') != (loop.index0 % 2 == 0) -%}"
    "{{- raise_exception('" + REFUSAL + "') -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- for m in messages -%}"
    "{{ m.role }}: {{ m.content }}"
    "{%- for tc in m.tool_calls or [] %} call {{ tc.function.name }}"
    " args={{ tc.function.arguments | tojson }};{% endfor %}\n"
    "{% endfor -%}"
    "assistant:"
)

OUT_OF_ORDER = [
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "hi"},
]


@pytest.fixture
def server(monkeypatch):
    """The real template path on a stub engine; records the prompts it gets."""
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
    )
    tokenizer.chat_template = TEMPLATE
    prompts = []

    async def fake_generate_async(prompt, _sampling, _request_id, **_kw):
        prompts.append(prompt)
        yield {
            "text": "ok",
            "finish_reason": "eos",
            "num_cached_tokens": 0,
            "num_tokens_input": 2,
            "num_tokens_output": 1,
        }

    monkeypatch.setattr(api_server, "model_name", "m")
    monkeypatch.setattr(api_server, "_request_logger", None)
    monkeypatch.setattr(api_server, "default_chat_template_kwargs", {})
    monkeypatch.setattr(api_server, "reasoning_toggle", None)
    monkeypatch.setattr(api_server, "custom_message_encoder", None)
    monkeypatch.setattr(api_server, "tool_call_parser_cls", None)
    monkeypatch.setattr(api_server, "preserve_tool_call_arguments", False)
    monkeypatch.setattr(api_server, "mid_system_supported", True)
    monkeypatch.setattr(api_server, "tokenizer", tokenizer)
    monkeypatch.setattr(
        api_server,
        "engine",
        SimpleNamespace(
            config=SimpleNamespace(
                generation_config=SimpleNamespace(), max_model_len=8192
            ),
            io_processor=SimpleNamespace(encode_prompt=lambda _text, **_kw: [1, 2]),
        ),
    )
    monkeypatch.setattr(api_server, "generate_async", fake_generate_async)
    return prompts


def _post(path, body):
    async def post():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_server.app), base_url="http://t"
        ) as client:
            return await client.post(path, json=body)

    return asyncio.run(post())


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/beta/chat/completions"])
@pytest.mark.parametrize("stream", [False, True])
def test_chat_completions(server, path, stream, caplog):
    reply = _post(
        path,
        {"model": "m", "messages": OUT_OF_ORDER, "max_tokens": 4, "stream": stream},
    )
    assert reply.status_code == 400, reply.text
    error = reply.json()["error"]
    assert error["message"] == REFUSAL
    assert error["type"] == "invalid_request_error"
    assert server == []
    assert any(REFUSAL in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("stream", [False, True])
def test_responses(server, stream, caplog):
    reply = _post(
        "/v1/responses",
        {"model": "m", "input": OUT_OF_ORDER, "stream": stream},
    )
    assert reply.status_code == 400, reply.text
    error = reply.json()["error"]
    assert error["message"] == REFUSAL
    assert error["type"] == "invalid_request_error"
    assert server == []
    assert any(REFUSAL in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("stream", [False, True])
def test_messages(server, stream, caplog):
    # No system message in the conversation, so not the mid-system 400 either.
    reply = _post(
        "/v1/messages",
        {"model": "m", "max_tokens": 4, "messages": OUT_OF_ORDER, "stream": stream},
    )
    assert reply.status_code == 400, reply.text
    assert reply.json() == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": REFUSAL},
    }
    assert server == []
    assert any(REFUSAL in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("arguments", ["", "  "])
def test_empty_history_tool_call_arguments_render_as_an_empty_object(server, arguments):
    call = {
        "id": "call_0",
        "type": "function",
        "function": {"name": "now", "arguments": arguments},
    }
    reply = _post(
        "/v1/chat/completions",
        {
            "model": "m",
            "max_tokens": 4,
            "messages": [
                {"role": "user", "content": "time?"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_0", "content": "noon"},
            ],
        },
    )
    assert reply.status_code == 200, reply.text
    assert "call now args={};" in server[0]
