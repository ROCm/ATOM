# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import hashlib
import json
import logging
import os

import numpy as np
import pytest
import torch
from atomrl.data import dataset

from tests.unit.kimi_k3_stub import VOCAB_SIZE, KimiK3StubTokenizer


class _HFStubTokenizer:
    """Just enough of an HF tokenizer for the generic chat-template path."""

    chat_template = "{{ messages }}"
    init_kwargs: dict = {}  # noqa: RUF012 -- read-only, mirrors the HF attribute
    vocab_size = 1000
    _SPECIAL = {  # noqa: RUF012
        "<|im_assistant|>": 500,
        "<|im_middle|>": 501,
        "<|im_end|>": 502,
    }

    def convert_tokens_to_ids(self, token):
        return self._SPECIAL[token]

    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize):
        output = []
        for message in messages:
            output.extend(
                [
                    500 if message["role"] == "assistant" else 400,
                    501,
                    20 + len(str(message.get("content", ""))),
                    502,
                ]
            )
        return output


def _conversation(answer: str, question: str = "question") -> list[dict]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"<think>plan</think>{answer}"},
    ]


def _write_jsonl(path, conversations) -> str:
    path.write_text(
        "".join(
            json.dumps({"conversations": conversation}) + "\n"
            for conversation in conversations
        ),
        encoding="utf-8",
    )
    return str(path)


@pytest.fixture
def k3_tokenizer(monkeypatch):
    tokenizer = KimiK3StubTokenizer()
    monkeypatch.setattr(
        dataset.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer
    )
    return tokenizer


def _load_k3(tmp_path, conversations, **overrides):
    path = tmp_path / "train.jsonl"
    # Written once per test: the cache key includes the file's mtime.
    if not path.exists():
        _write_jsonl(path, conversations)
    kwargs = {
        "dataset_path": str(path),
        "tokenizer_path": "stub-tokenizer",
        "max_length": 4096,
        "chat_template": "kimi-k3",
        "num_workers": 1,
        "cache_dir": str(tmp_path / "cache"),
    }
    kwargs.update(overrides)
    return dataset.load_and_preprocess_dataset(**kwargs)


def _cache_files(tmp_path) -> list[str]:
    return sorted(os.listdir(tmp_path / "cache" / "tokenized_dataset"))


def test_kimi_k3_rows_are_int32_arrays(tmp_path, k3_tokenizer):
    rows = _load_k3(tmp_path, [_conversation("answer")])

    assert len(rows) == 1
    row = rows[0]
    assert set(row) == {"input_ids", "loss_mask"}
    assert isinstance(row["input_ids"], np.ndarray)
    assert row["input_ids"].dtype == np.int32
    assert isinstance(row["loss_mask"], np.ndarray)
    assert row["loss_mask"].dtype == np.uint8
    assert row["loss_mask"].shape == row["input_ids"].shape
    masked = k3_tokenizer.decode(row["input_ids"][row["loss_mask"] == 1])
    assert masked == (
        "<|open|>think<|sep|>plan<|close|>think<|sep|>"
        "<|open|>response<|sep|>answer<|close|>response<|sep|>"
    )


def test_out_of_vocab_rows_are_dropped_and_counted(tmp_path, k3_tokenizer, caplog):
    # chr(VOCAB_SIZE) tokenizes past the stub's embedding table, the way a K3
    # conversation quoting a ChatML marker tokenizes past the real one.
    out_of_vocab = chr(VOCAB_SIZE)
    conversations = [
        _conversation("first"),
        _conversation(f"bad {out_of_vocab} row"),
        _conversation("third"),
    ]

    with caplog.at_level(logging.WARNING, logger=dataset.logger.name):
        rows = _load_k3(tmp_path, conversations)

    assert len(rows) == 2
    for row in rows:
        assert int(row["input_ids"].max()) < VOCAB_SIZE
    dropped = [r for r in caplog.records if "no embedding row" in r.getMessage()]
    assert len(dropped) == 1
    assert "Dropped 1/3 samples" in dropped[0].getMessage()


def test_drop_overlong_drops_instead_of_truncating(tmp_path, k3_tokenizer, caplog):
    short = _conversation("ok")
    long = _conversation("x" * 400)
    short_len = len(
        k3_tokenizer.encode(
            k3_tokenizer.apply_chat_template(
                [
                    short[0],
                    {"role": "assistant", "content": "ok", "reasoning_content": "plan"},
                ],
                tokenize=False,
                thinking=True,
                add_generation_prompt=False,
            )
        )
    )
    window = short_len + 1

    with caplog.at_level(logging.WARNING, logger=dataset.logger.name):
        rows = _load_k3(tmp_path, [short, long], max_length=window, drop_overlong=True)

    assert [len(row["input_ids"]) for row in rows] == [short_len]
    assert any(
        "Dropped 1 samples longer than" in r.getMessage() for r in caplog.records
    )


def test_overlong_rows_are_truncated_by_default(tmp_path, k3_tokenizer):
    rows = _load_k3(tmp_path, [_conversation("x" * 400)], max_length=120)

    assert [len(row["input_ids"]) for row in rows] == [120]


def test_thinking_false_renders_without_think_segment(tmp_path, k3_tokenizer):
    rows = _load_k3(tmp_path, [_conversation("answer")], thinking=False)

    assert "<|open|>think" not in k3_tokenizer.decode(rows[0]["input_ids"])


def test_k3_dataset_without_a_conversations_column_is_refused(tmp_path, k3_tokenizer):
    """A ``messages`` column is not read; training on nothing must not start."""
    path = tmp_path / "train.jsonl"
    path.write_text(
        "".join(
            json.dumps({"messages": _conversation(f"answer {i}")}) + "\n"
            for i in range(3)
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="conversations") as excinfo:
        _load_k3(tmp_path, [])

    assert "messages" in str(excinfo.value)
    assert not (tmp_path / "cache").exists()


def test_k3_dataset_with_no_surviving_row_is_refused(tmp_path, k3_tokenizer):
    """An empty result is not cached, so a fixed dataset is read again."""
    with pytest.raises(ValueError, match="no training sample"):
        _load_k3(tmp_path, [_conversation("answer")], min_loss_tokens=10_000)

    assert not (tmp_path / "cache").exists()


def test_k3_empty_cache_from_an_earlier_run_is_refused(tmp_path, k3_tokenizer):
    """A cache hit skips preprocessing, so it has to be checked on its own."""
    _load_k3(tmp_path, [_conversation("answer")])
    (cache_file,) = _cache_files(tmp_path)
    cache_path = tmp_path / "cache" / "tokenized_dataset" / cache_file
    torch.save([], cache_path)

    with pytest.raises(ValueError, match="no training sample") as excinfo:
        _load_k3(tmp_path, [_conversation("answer")])

    assert str(cache_path) in str(excinfo.value)


@pytest.mark.parametrize("layout", ["no_conversations_column", "nothing_survives"])
def test_other_templates_still_load_an_empty_dataset(tmp_path, monkeypatch, layout):
    """The two Kimi K3 refusals must not reach the templates that predate them."""
    monkeypatch.setattr(
        dataset.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _HFStubTokenizer(),
    )
    path = tmp_path / "train.jsonl"
    column = "messages" if layout == "no_conversations_column" else "conversations"
    path.write_text(
        json.dumps({column: _conversation("answer")}) + "\n", encoding="utf-8"
    )

    rows = dataset.load_and_preprocess_dataset(
        dataset_path=str(path),
        tokenizer_path="stub-tokenizer",
        max_length=64,
        chat_template="hf",
        min_loss_tokens=10_000 if layout == "nothing_survives" else 0,
        num_workers=1,
        cache_dir=str(tmp_path / "cache"),
    )

    assert rows == []
    assert len(_cache_files(tmp_path)) == 1


def test_k3_cache_is_reused_and_keyed_on_thinking_and_drop_overlong(
    tmp_path, k3_tokenizer
):
    conversations = [_conversation("answer")]
    first = _load_k3(tmp_path, conversations)
    assert len(_cache_files(tmp_path)) == 1

    again = _load_k3(tmp_path, conversations)
    assert len(_cache_files(tmp_path)) == 1
    assert np.array_equal(again[0]["input_ids"], first[0]["input_ids"])

    _load_k3(tmp_path, conversations, thinking=False)
    assert len(_cache_files(tmp_path)) == 2
    _load_k3(tmp_path, conversations, drop_overlong=True)
    assert len(_cache_files(tmp_path)) == 3


def test_k3_cache_key_includes_the_parser_version(tmp_path, k3_tokenizer, monkeypatch):
    conversations = [_conversation("answer")]
    _load_k3(tmp_path, conversations)
    monkeypatch.setattr(
        dataset, "_KIMI_K3_PARSER_VERSION", dataset._KIMI_K3_PARSER_VERSION + 1
    )

    _load_k3(tmp_path, conversations)

    assert len(_cache_files(tmp_path)) == 2


def test_non_k3_cache_key_is_unchanged(tmp_path, monkeypatch):
    tokenizer = _HFStubTokenizer()
    monkeypatch.setattr(
        dataset.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer
    )
    path = _write_jsonl(tmp_path / "train.jsonl", [_conversation("answer")])
    stat = os.stat(path)
    # The payload a cache written before the Kimi K3 path existed was keyed on.
    payload = (
        f"{path}-{stat.st_size}-{stat.st_mtime_ns}-64-hf"
        "-ltlo=false-mlt=0-seed=42-dataset="
        f"-tokenizer={dataset._tokenizer_fingerprint(tokenizer, 'stub-tokenizer')}"
    )
    expected = hashlib.sha256(payload.encode("utf-8")).hexdigest() + ".pt"

    rows = dataset.load_and_preprocess_dataset(
        dataset_path=path,
        tokenizer_path="stub-tokenizer",
        max_length=64,
        chat_template="hf",
        num_workers=1,
        cache_dir=str(tmp_path / "cache"),
    )

    assert _cache_files(tmp_path) == [expected]
    assert isinstance(rows[0]["input_ids"], list)
    assert isinstance(rows[0]["loss_mask"], list)


@pytest.mark.parametrize(
    ("option", "value"), [("thinking", False), ("drop_overlong", True)]
)
def test_k3_only_options_require_kimi_k3(tmp_path, monkeypatch, option, value):
    monkeypatch.setattr(
        dataset.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _HFStubTokenizer(),
    )
    path = _write_jsonl(tmp_path / "train.jsonl", [_conversation("answer")])

    with pytest.raises(ValueError, match="kimi-k3") as excinfo:
        dataset.load_and_preprocess_dataset(
            dataset_path=path,
            tokenizer_path="stub-tokenizer",
            max_length=64,
            chat_template="hf",
            num_workers=1,
            cache_dir=str(tmp_path / "cache"),
            **{option: value},
        )

    assert option in str(excinfo.value)
    assert not (tmp_path / "cache").exists()
