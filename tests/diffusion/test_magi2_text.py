# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 prompt tokens: the chat turn the DiT was trained on."""

import pytest

from atom.diffusion.models.magi2 import text_encoder
from atom.diffusion.models.magi2.text_encoder import prompt_tokens


class CharTokenizer:
    """One token per character."""

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]


def text(ids):
    return "".join(map(chr, ids))


@pytest.mark.parametrize(
    "prompt", ["A cat runs.", "\n\n一只猫在跑", "# Scene\n\ncat:1"]
)
def test_prompt_tokens(prompt):
    ids, start = prompt_tokens(CharTokenizer(), prompt)
    assert text(ids[start:]) == prompt + "<|im_end|>\n"
    head = text(ids[:start])
    assert head.startswith("<|im_start|>user\n以下是")
    assert head.endswith("User Prompt:\n")


def test_prompt_limits(monkeypatch):
    monkeypatch.setattr(text_encoder, "MAX_PROMPT_TOKENS", 3)
    prompt_tokens(CharTokenizer(), "cat")
    with pytest.raises(ValueError, match="limit is 3"):
        prompt_tokens(CharTokenizer(), "cats")
    with pytest.raises(ValueError, match="non-empty"):
        prompt_tokens(CharTokenizer(), " \n")
