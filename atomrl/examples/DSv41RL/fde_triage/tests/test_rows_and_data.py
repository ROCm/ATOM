# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Rows and the data tool: what is supervised, and what a training file holds."""

import json
import subprocess
import sys

import pytest
import torch
from conftest import RECIPE, SAMPLE
from label_sft import rows

TOOL = RECIPE / "data" / "jsonl_to_parquet.py"


def prepare(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def write(path, *lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


def table(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def test_only_the_labels_tokens_are_supervised(tokenizer) -> None:
    prompt = tokenizer("Which group?<think>", add_special_tokens=False)["input_ids"]
    opening = tokenizer(rows.PREFIX, add_special_tokens=False)["input_ids"]
    for label in json.loads(SAMPLE.read_text().splitlines()[0])["candidates"]:
        ids, n = rows.label_row(tokenizer, prompt, label)
        assert tokenizer.decode(ids[-n:]) == label
        assert ids[:-n] == prompt + opening
        # The row ends with the label: what the model would write next is not in it.
        assert len(ids) == len(prompt) + len(opening) + n


def test_a_token_across_the_labels_border_is_refused(tokenizer) -> None:
    with pytest.raises(ValueError, match="do not start and end with it"):
        rows.label_row(tokenizer, [], "ermina", prefix="germ", suffix="tion")
    with pytest.raises(ValueError, match="do not start and end with it"):
        rows.label_row(tokenizer, [], "")


def test_rows_with_several_right_labels_do_not_train() -> None:
    truth = [["a"], ["a", "b"], ["b"], []]
    cells = [{"ground_truth": json.dumps({"owners": x})} for x in truth]
    assert rows.trainable(cells) == [True, False, True, False]


def test_left_padding() -> None:
    ids, mask = rows.left_pad([[5, 6, 7], [8]], pad_id=0)
    assert ids.tolist() == [[5, 6, 7], [0, 0, 8]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]
    assert ids.dtype == mask.dtype == torch.long


def test_the_opening_comes_from_the_environment(monkeypatch) -> None:
    assert rows.answer_format() == (rows.PREFIX, rows.SUFFIX)
    monkeypatch.setenv("LABEL_SFT_PREFIX", "</think>Group: ")
    monkeypatch.setenv("LABEL_SFT_SUFFIX", "\n")
    assert rows.answer_format() == ("</think>Group: ", "\n")


def test_the_sample_becomes_a_training_file(tmp_path, tokenizer_dir) -> None:
    done = prepare(SAMPLE, tmp_path / "t.parquet", "--model", tokenizer_dir)
    assert done.returncode == 0, done.stderr
    assert "6 rows, 5 with one right label" in done.stdout
    out = table(tmp_path / "t.parquet")
    source = [json.loads(x) for x in SAMPLE.read_text().splitlines()]
    assert [r["extra_info"]["index"] for r in out] == [s["id"] for s in source]
    for r, s in zip(out, source):
        assert r["prompt"] == [{"role": "user", "content": s["prompt"]}]
        truth = json.loads(r["reward_model"]["ground_truth"])
        want = s["answer"] if isinstance(s["answer"], list) else [s["answer"]]
        assert truth == {"owners": want, "candidates": s["candidates"]}


def test_other_field_names_messages_and_shared_candidates(tmp_path) -> None:
    chat = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    src = write(tmp_path / "in.jsonl", {"q": chat, "label": "a"})
    names = tmp_path / "names.txt"
    names.write_text("a\nb\n")
    done = prepare(
        src,
        tmp_path / "t.parquet",
        *("--prompt-field", "q", "--answer-field", "label", "--candidates", names),
    )
    assert done.returncode == 0, done.stderr
    (row,) = table(tmp_path / "t.parquet")
    assert row["prompt"] == chat and row["extra_info"]["index"] == "1"
    truth = json.loads(row["reward_model"]["ground_truth"])
    assert truth == {"owners": ["a"], "candidates": ["a", "b"]}


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ({"prompt": "q", "candidates": ["a"], "answer": "b"}, "not among"),
        ({"prompt": "q", "candidates": ["a"]}, "no answer"),
        ({"prompt": "q", "candidates": ["a"], "answer": ""}, "no answer"),
        ({"prompt": [], "candidates": ["a"], "answer": "a"}, "neither text"),
        ({"prompt": "q", "candidates": ["a", "a"], "answer": "a"}, "listed twice"),
    ],
)
def test_bad_lines_are_named(tmp_path, line, why) -> None:
    ok = {"prompt": "q", "candidates": ["a"], "answer": "a"}
    done = prepare(write(tmp_path / "in.jsonl", ok, line), tmp_path / "t.parquet")
    assert done.returncode != 0 and "in.jsonl:2:" in done.stderr
    assert why in done.stderr and not (tmp_path / "t.parquet").exists()


def test_long_prompts_are_refused_or_dropped(tmp_path, tokenizer_dir) -> None:
    rows_ = [
        {"prompt": "water " * n, "candidates": ["a"], "answer": "a"} for n in (3, 900)
    ]
    src, out = write(tmp_path / "in.jsonl", *rows_), tmp_path / "t.parquet"
    args = (src, out, "--model", tokenizer_dir, "--max-prompt-tokens", 500)
    done = prepare(*args)
    assert done.returncode != 0 and "1 prompts are longer than 500" in done.stderr
    assert not out.exists()
    done = prepare(*args, "--drop-long")
    assert done.returncode == 0 and "dropped as too long: 1" in done.stdout
    assert len(table(out)) == 1
