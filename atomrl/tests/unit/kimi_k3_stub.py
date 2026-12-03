# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A stand-in for the Kimi K3 tokenizer, so the K3 data path runs without it.

It renders the same nested message / think / response markup the real chat
template does and tokenizes it one character at a time, with each structural
marker as a single token. That is enough for the parser's loss-mask arithmetic,
which only relies on a prefix of the text tokenizing to a prefix of the ids.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import torch

MARKERS = ("<|open|>", "<|sep|>", "<|close|>", "<|end_of_msg|>")
_SPLIT = re.compile("(" + "|".join(re.escape(marker) for marker in MARKERS) + ")")
# Characters get ids from 100 up; nothing in these tests reaches VOCAB_SIZE.
_CHAR_BASE = 100
VOCAB_SIZE = 100_000


class KimiK3StubTokenizer:
    chat_template = None
    init_kwargs: dict = {}  # noqa: RUF012 -- read-only, mirrors the HF attribute
    vocab_size = VOCAB_SIZE

    def __init__(self):
        self.template_calls = []

    def __len__(self) -> int:
        return VOCAB_SIZE

    # -- rendering ---------------------------------------------------------

    def apply_chat_template(
        self, messages, *, tokenize, thinking, add_generation_prompt
    ):
        assert not tokenize
        self.template_calls.append(
            {
                "messages": [dict(message) for message in messages],
                "thinking": thinking,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        parts = []
        for message in messages:
            role = message["role"]
            parts.append(f'<|open|>message role="{role}"<|sep|>')
            if role == "assistant":
                if thinking:
                    reasoning = message.get("reasoning_content", "")
                    parts.append(
                        f"<|open|>think<|sep|>{reasoning}<|close|>think<|sep|>"
                    )
                parts.append(
                    f"<|open|>response<|sep|>{message['content']}"
                    "<|close|>response<|sep|>"
                )
            else:
                parts.append(message["content"])
            parts.append("<|close|>message<|sep|><|end_of_msg|>")
        return "".join(parts)

    # -- tokenizing --------------------------------------------------------

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        ids = []
        for piece in _SPLIT.split(text):
            if piece in MARKERS:
                ids.append(MARKERS.index(piece))
            else:
                ids.extend(_CHAR_BASE + ord(char) for char in piece)
        return ids

    def decode(self, ids) -> str:
        return "".join(
            MARKERS[i] if i < len(MARKERS) else chr(i - _CHAR_BASE)
            for i in (int(i) for i in ids)
        )

    def __call__(
        self, text, *, max_length, truncation, return_tensors, add_special_tokens
    ):
        assert truncation
        assert return_tensors == "pt"
        ids = self.encode(text, add_special_tokens=add_special_tokens)[:max_length]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def convert_tokens_to_ids(self, token):
        return MARKERS.index(token) if token in MARKERS else None

    def convert_ids_to_tokens(self, index):
        return self.decode([index])
