# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The DSV4 pretraining data builder (examples/dsv4/fp8_pretrain/build_pretrain_data.py), with a word-level
tokenizer written for the test in place of the checkpoint's."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
tokenizers = pytest.importorskip("tokenizers")
pytest.importorskip("megatron.core.datasets.indexed_dataset")

REPO_ROOT = Path(__file__).parents[4]
_spec = importlib.util.spec_from_file_location(
    "_dsv4_build_pretrain_data",
    REPO_ROOT / "lumen/examples/dsv4/fp8_pretrain/build_pretrain_data.py",
)
data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data)

BOS, EOS = "<bos>", "<eos>"


def _problems(count):
    return [
        f"Solve problem {i}: what is ${i} + {i * 7}$?\n\nRemember the answer."
        for i in range(count)
    ]


@pytest.fixture
def tokenizer_dir(tmp_path):
    """A word-level tokenizer over the test problems, BOS 0 and EOS 1 like the checkpoint's."""
    pre = tokenizers.pre_tokenizers.Whitespace()
    words = sorted(
        {word for text in _problems(40) for word, _ in pre.pre_tokenize_str(text)}
    )
    vocab = {BOS: 0, EOS: 1, "<unk>": 2} | {w: i + 3 for i, w in enumerate(words)}
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre
    directory = tmp_path / "tokenizer"
    directory.mkdir()
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": BOS, "eos_token": {"content": EOS}})
    )
    return str(directory)


def _write_dapo(path, prompts):
    """DAPO-Math-17k's layout: one user message per row, plus the columns the builder ignores."""
    table = pa.table(
        {
            "data_source": ["math_dapo"] * len(prompts),
            "prompt": [[{"content": prompt, "role": "user"}] for prompt in prompts],
            "ability": ["MATH"] * len(prompts),
            "reward_model": [{"ground_truth": "1", "style": "rule-lighteval/MATH_v2"}]
            * len(prompts),
            "extra_info": [{"index": str(i)} for i in range(len(prompts))],
        }
    )
    pq.write_table(table, path, row_group_size=7)
    return path


def _read_documents(out, split):
    from megatron.core.datasets.indexed_dataset import IndexedDataset

    dataset = IndexedDataset(str(Path(out) / data.DATASETS[split]))
    return [tuple(dataset[i].tolist()) for i in range(len(dataset))]


def _build(tmp_path, tokenizer_dir, prompts, **kwargs):
    kwargs = {"valid_problems": 8, "seed": 1234, "vocab_size": 129280, **kwargs}
    parquet = _write_dapo(str(tmp_path / "dapo.parquet"), prompts)
    out = str(tmp_path / "out")
    return data.build(parquet, tokenizer_dir, out, **kwargs), out


def test_problems_are_deduplicated_and_split_between_train_and_valid(
    tmp_path, tokenizer_dir
):
    problems = _problems(40)
    rows = [problems[(i * 13) % 40] for i in range(200)]  # each problem 5 times
    manifest, out = _build(tmp_path, tokenizer_dir, rows)

    tokenizer = data.DocumentTokenizer(tokenizer_dir)
    expected = {
        tuple(document): problem
        for document, problem in zip(tokenizer(problems), problems, strict=True)
    }
    train, valid = _read_documents(out, "train"), _read_documents(out, "valid")

    assert (len(train), len(valid)) == (32, 8)
    assert {expected[d] for d in train} | {expected[d] for d in valid} == set(problems)
    assert not {expected[d] for d in train} & {expected[d] for d in valid}
    assert all(
        d[0] == tokenizer.bos_id == 0 and d[-1] == tokenizer.eos_id == 1
        for d in train + valid
    )
    assert manifest["source"]["rows"] == 200
    assert manifest["unique_problems"] == 40
    assert manifest["splits"]["train"]["tokens"] == sum(map(len, train))
    assert manifest["splits"]["valid"]["tokens"] == sum(map(len, valid))
    assert json.loads((Path(out) / "manifest.json").read_text()) == manifest


def test_validation_problems_depend_only_on_the_seed(tmp_path, tokenizer_dir):
    problems = _problems(40)

    def valid_set(name, seed, rows):
        directory = tmp_path / name
        directory.mkdir()
        _, out = _build(directory, tokenizer_dir, rows, seed=seed)
        return set(_read_documents(out, "valid"))

    first = valid_set("a", 1234, problems)
    assert valid_set("b", 1234, problems + problems) == first
    assert valid_set("c", 4321, problems) != first


def test_rows_must_hold_one_user_message(tmp_path):
    table = pa.table(
        {
            "prompt": [
                [{"content": "a", "role": "system"}, {"content": "b", "role": "user"}]
            ]
        }
    )
    pq.write_table(table, tmp_path / "bad.parquet")

    with pytest.raises(ValueError, match="one user message"):
        data.read_unique_prompts(str(tmp_path / "bad.parquet"))


def test_token_ids_must_fit_the_model_vocabulary(tmp_path, tokenizer_dir):
    with pytest.raises(ValueError, match="outside the model vocabulary"):
        _build(tmp_path, tokenizer_dir, _problems(40), vocab_size=10)
