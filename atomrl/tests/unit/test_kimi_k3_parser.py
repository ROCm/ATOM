# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import pytest
from atomrl.data.kimi_k3_parser import KimiK3Parser

from tests.unit.kimi_k3_stub import KimiK3StubTokenizer

THINK_ONE = "<|open|>think<|sep|>plan one<|close|>think<|sep|>"
THINK_TWO = "<|open|>think<|sep|>plan two<|close|>think<|sep|>"
RESPONSE_ONE = "<|open|>response<|sep|>answer one<|close|>response<|sep|>"
RESPONSE_TWO = "<|open|>response<|sep|>answer two<|close|>response<|sep|>"


def _two_turns():
    return [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "<think>plan one</think>answer one"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "<think>plan two</think>answer two"},
    ]


def _masked_text(tokenizer, input_ids, loss_mask) -> str:
    return tokenizer.decode(
        token for token, keep in zip(input_ids.tolist(), loss_mask.tolist()) if keep
    )


def test_loss_mask_covers_assistant_interiors_and_nothing_else():
    tokenizer = KimiK3StubTokenizer()

    input_ids, loss_mask = KimiK3Parser(tokenizer).parse(_two_turns(), max_length=4096)

    assert input_ids.shape == loss_mask.shape
    call = tokenizer.template_calls[0]
    assert call["thinking"] is True
    assert call["add_generation_prompt"] is False
    assert tokenizer.decode(input_ids) == tokenizer.apply_chat_template(
        call["messages"],
        tokenize=False,
        thinking=True,
        add_generation_prompt=False,
    )
    assert (
        _masked_text(tokenizer, input_ids, loss_mask)
        == THINK_ONE + RESPONSE_ONE + THINK_TWO + RESPONSE_TWO
    )


def test_last_turn_only_masks_the_final_assistant_message():
    tokenizer = KimiK3StubTokenizer()

    input_ids, loss_mask = KimiK3Parser(tokenizer).parse(
        _two_turns(), max_length=4096, last_turn_only=True
    )

    assert _masked_text(tokenizer, input_ids, loss_mask) == THINK_TWO + RESPONSE_TWO


def test_truncation_clips_the_mask_to_the_window():
    tokenizer = KimiK3StubTokenizer()
    parser = KimiK3Parser(tokenizer)
    full_ids, full_mask = parser.parse(_two_turns(), max_length=4096)
    window = len(full_ids) - 20

    input_ids, loss_mask = parser.parse(_two_turns(), max_length=window)

    assert input_ids.tolist() == full_ids[:window].tolist()
    assert loss_mask.tolist() == full_mask[:window].tolist()


@pytest.mark.parametrize(
    ("content", "reasoning"),
    [
        ("<think> plan </think>\nanswer", "plan"),
        ("plan</think>answer", "plan"),
        ("<think></think>answer", None),
        ("answer", None),
    ],
    ids=["inline", "dropped-opener", "empty", "none"],
)
def test_inline_think_block_moves_to_reasoning_content(content, reasoning):
    tokenizer = KimiK3StubTokenizer()

    KimiK3Parser(tokenizer).format([{"role": "assistant", "content": content}])

    expected = {"role": "assistant", "content": "answer"}
    if reasoning is not None:
        expected["reasoning_content"] = reasoning
    assert tokenizer.template_calls[0]["messages"][0] == expected


@pytest.mark.parametrize(
    "field", ["thinking", "thinking_content", "reasoning_content", "reasoning"]
)
def test_explicit_reasoning_field_wins_and_inline_block_is_stripped(field):
    tokenizer = KimiK3StubTokenizer()

    KimiK3Parser(tokenizer).format(
        [
            {
                "role": "assistant",
                "content": "<think>inline</think>answer",
                field: "explicit",
            }
        ]
    )

    assert tokenizer.template_calls[0]["messages"][0] == {
        "role": "assistant",
        "content": "answer",
        "reasoning_content": "explicit",
    }


def test_non_thinking_mode_renders_no_think_segment():
    tokenizer = KimiK3StubTokenizer()
    parser = KimiK3Parser(tokenizer)

    input_ids, loss_mask = parser.parse(_two_turns(), max_length=4096, thinking=False)

    call = tokenizer.template_calls[0]
    assert call["thinking"] is False
    assert "reasoning_content" not in call["messages"][1]
    assert "<|open|>think" not in tokenizer.decode(input_ids)
    assert _masked_text(tokenizer, input_ids, loss_mask) == RESPONSE_ONE + RESPONSE_TWO


def test_tokenizer_without_a_chat_template_is_rejected():
    with pytest.raises(ValueError, match="apply_chat_template"):
        KimiK3Parser(object())
