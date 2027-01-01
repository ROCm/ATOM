# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A tokenizer made here, so the tests need no model. Run them from atomrl/:

  python3 -m pytest examples/DSv41RL/fde_triage/tests

LABEL_SFT_TOKENIZER=<model directory> also runs them with that model's tokenizer.
"""

import json
import os
import sys
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RECIPE / "train"))
SAMPLE = RECIPE / "data" / "sample_train.jsonl"
TEMPLATE = (
    "<|bos|>{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|><think>{% endif %}"
)


def _small(path: Path) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    special = ["<|bos|>", "<|user|>", "<|assistant|>", "<|end|>", "<think>", "</think>"]
    texts = [json.loads(x)["prompt"] for x in SAMPLE.read_text().splitlines()]
    tok.train_from_iterator(
        texts,
        trainers.BpeTrainer(
            vocab_size=400,
            special_tokens=special,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|end|>",
        bos_token="<|bos|>",
        chat_template=TEMPLATE,
    ).save_pretrained(path)
    return path


@pytest.fixture(
    scope="session",
    params=["small"] + ["model"] * bool(os.environ.get("LABEL_SFT_TOKENIZER")),
)
def tokenizer_dir(request, tmp_path_factory) -> str:
    if request.param == "model":
        return os.environ["LABEL_SFT_TOKENIZER"]
    return str(_small(tmp_path_factory.mktemp("tokenizer")))


@pytest.fixture
def tokenizer(tokenizer_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
