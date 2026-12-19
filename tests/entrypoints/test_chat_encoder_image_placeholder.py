# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A message that merely mentions the image placeholder must still render.

DeepSeek-V4.1's own ``encode_messages`` refuses any message whose text carries
its image placeholder, so a tool result, a diff or a quoted file that names the
token failed the whole request with a 400 -- and, in an agent session, every
later turn with it. These tests load a stand-in encoder that refuses the same
way, through the real loader, and render through ``apply_chat_template``.
"""

import json
from types import SimpleNamespace

import pytest

from atom.entrypoints.openai.chat_encoders import (
    apply_chat_template,
    load_custom_message_encoder,
)
from atom.entrypoints.openai.prefix_completion import take_assistant_prefix
from atom.entrypoints.openai.protocol import ChatMessage

PLACEHOLDER = "<｜deepseek_image｜>"
INERT = "<|deepseek_image|>"

ENCODER_SOURCE = f"""
IMAGE_PLACEHOLDER = {PLACEHOLDER!r}


def _validate(msg):
    content = msg.get("content")
    if isinstance(content, str) and IMAGE_PLACEHOLDER in content:
        raise ValueError("Message content contains image special token")
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and IMAGE_PLACEHOLDER in reasoning:
        raise ValueError("reasoning_content contains image special token")


def process_image_messages(messages):
    out = []
    for msg in messages:
        _validate(msg)
        msg = dict(msg)
        if isinstance(msg.get("content"), list):
            texts = []
            for block in msg["content"]:
                if block.get("type") == "text":
                    if IMAGE_PLACEHOLDER in block["text"]:
                        raise ValueError("Text block contains image placeholder")
                    texts.append(block["text"])
            msg["content"] = "\\n\\n".join(texts)
        out.append(msg)
    return out, []


def encode_messages(messages, thinking_mode="thinking"):
    messages, _ = process_image_messages(messages)
    return "|".join(f"{{m['role']}}:{{m.get('content')}}" for m in messages)
"""


def make_encoder(tmp_path, model_type=None, source=ENCODER_SOURCE):
    (tmp_path / "encoding").mkdir()
    (tmp_path / "encoding" / "encoding.py").write_text(source)
    if model_type:
        (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return load_custom_message_encoder(str(tmp_path))


@pytest.fixture(params=[None, "deepseek_v41"], ids=["generic", "dsv41"])
def encoder(request, tmp_path):
    return make_encoder(tmp_path, request.param)


def test_stand_in_refuses_the_placeholder_as_the_real_encoder_does(encoder):
    with pytest.raises(ValueError, match="image special token"):
        encoder.encode([{"role": "user", "content": f"see {PLACEHOLDER}"}])


def test_loader_reads_the_placeholder_from_the_encoder_module(encoder):
    assert encoder.image_placeholder == PLACEHOLDER


@pytest.mark.parametrize("role", ["user", "assistant", "system", "tool"])
def test_placeholder_in_any_role_renders_as_text(encoder, role):
    message = {"role": role, "content": f"grep found {PLACEHOLDER} in tokenizer.py"}
    if role == "tool":
        message["tool_call_id"] = "call_1"
    prompt = apply_chat_template(None, encoder, [message])
    assert PLACEHOLDER not in prompt
    assert f"grep found {INERT} in tokenizer.py" in prompt


def test_placeholder_in_a_text_block_renders_as_text(encoder):
    message = {
        "role": "user",
        "content": [{"type": "text", "text": f"a {PLACEHOLDER} b"}],
    }
    prompt = apply_chat_template(None, encoder, [message])
    assert PLACEHOLDER not in prompt
    assert f"a {INERT} b" in prompt


def test_placeholder_in_reasoning_content_is_defused(encoder):
    adapted = encoder.neutralize_image_placeholder(
        [{"role": "assistant", "content": "ok", "reasoning_content": f"x{PLACEHOLDER}"}]
    )
    assert adapted[0]["reasoning_content"] == f"x{INERT}"


def test_image_blocks_are_left_alone(encoder):
    image = {"type": "image", "image": object()}
    message = {
        "role": "user",
        "content": [{"type": "text", "text": f"a {PLACEHOLDER}"}, image],
    }
    (adapted,) = encoder.neutralize_image_placeholder([message])
    assert adapted["content"][1] is image
    assert adapted["content"][0]["text"] == f"a {INERT}"


def test_messages_are_not_mutated_and_untouched_ones_are_shared(encoder):
    dirty = {"role": "user", "content": f"x {PLACEHOLDER}"}
    clean = {"role": "user", "content": "x"}
    adapted = encoder.neutralize_image_placeholder([dirty, clean])
    assert dirty["content"] == f"x {PLACEHOLDER}"
    assert adapted[0] is not dirty
    assert adapted[1] is clean


def test_inert_form_is_not_a_special_token_spelling(encoder):
    (adapted,) = encoder.neutralize_image_placeholder(
        [{"role": "user", "content": PLACEHOLDER}]
    )
    assert adapted["content"] == INERT
    assert "｜" not in adapted["content"]


def test_encoder_without_a_placeholder_is_untouched(tmp_path):
    source = (
        "def encode_messages(messages, thinking_mode='thinking'):\n"
        "    return '|'.join(str(m.get('content')) for m in messages)\n"
    )
    encoder = make_encoder(tmp_path, source=source)
    assert encoder.image_placeholder is None
    messages = [{"role": "user", "content": f"keep {PLACEHOLDER}"}]
    assert encoder.neutralize_image_placeholder(messages) is messages
    assert PLACEHOLDER in apply_chat_template(None, encoder, messages)


def test_chat_messages_reach_the_encoder_defused(encoder):
    messages = [
        ChatMessage(role="user", content="run it"),
        ChatMessage(role="tool", content=f"out: {PLACEHOLDER}", tool_call_id="c1"),
    ]
    prompt = apply_chat_template(None, encoder, messages)
    assert PLACEHOLDER not in prompt
    assert f"out: {INERT}" in prompt


def test_assistant_prefix_with_the_placeholder_is_defused(encoder):
    messages = [
        ChatMessage(role="user", content="continue"),
        ChatMessage.model_validate(
            {"role": "assistant", "content": f"so {PLACEHOLDER}", "prefix": True}
        ),
    ]
    _rest, prefix = take_assistant_prefix(messages, encoder)
    assert prefix.content == f"so {INERT}"


def test_no_encoder_leaves_the_generic_path_alone():
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kw: messages[0]["content"]
    )
    out = apply_chat_template(
        tokenizer, None, [{"role": "user", "content": f"keep {PLACEHOLDER}"}]
    )
    assert out == f"keep {PLACEHOLDER}"
