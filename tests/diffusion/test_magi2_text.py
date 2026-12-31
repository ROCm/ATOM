# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MAGI-2 prompt tokens against the encoder's own chat template."""

import os

import pytest

from atom.diffusion.models.magi2.text_encoder import _PREAMBLE, prompt_tokens

pytestmark = pytest.mark.skipif(
    "MAGI2_ROOT" not in os.environ, reason="needs the text encoder"
)


@pytest.mark.parametrize(
    "prompt", ["A cat runs.", "\n\n一只猫在跑", "# Scene\n\ncat:1"]
)
def test_prompt_tokens(prompt):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(os.environ["MAGI2_ROOT"], "text_encoder")
    )
    ids, start = prompt_tokens(tokenizer, prompt)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{_PREAMBLE}\n{prompt}"}], tokenize=False
    )
    assert tokenizer.decode(ids) == text
    assert tokenizer.decode(ids[start:]) == prompt + "<|im_end|>\n"
