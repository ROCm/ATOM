#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 pretraining data: the DAPO-Math-17k prompts as Megatron indexed datasets.

DAPO-Math-17k repeats each of its ~17.9k problems 100 times. The prompts are
deduplicated, a fixed random set of problems becomes the validation set, and
every problem becomes one document: BOS, the tokenized prompt, EOS. Megatron's
GPTDataset concatenates the documents into seq-length samples.

Writes <out>/dapo_{train,valid}_text_document.{bin,idx} and <out>/manifest.json.
Needs pyarrow, tokenizers and megatron.core on the path; runs on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable

import numpy as np
import pyarrow.parquet as pq

DATASETS = {"train": "dapo_train_text_document", "valid": "dapo_valid_text_document"}


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def read_unique_prompts(path: str) -> tuple[list[str], int]:
    """The distinct prompts in first-seen order, and the number of rows read."""
    prompts: dict[str, None] = {}
    rows = 0
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["prompt"], batch_size=65536
    ):
        for messages in batch.column("prompt").to_pylist():
            if len(messages) != 1 or messages[0]["role"] != "user":
                raise ValueError(
                    f"row {rows}: expected one user message, got {messages!r}"
                )
            prompts.setdefault(messages[0]["content"], None)
            rows += 1
    return list(prompts), rows


def validation_mask(num_problems: int, num_valid: int, seed: int) -> np.ndarray:
    if not 0 < num_valid < num_problems:
        raise ValueError(
            f"need 0 < valid problems ({num_valid}) < problems ({num_problems})"
        )
    mask = np.zeros(num_problems, dtype=bool)
    mask[
        np.random.default_rng(seed).choice(num_problems, size=num_valid, replace=False)
    ] = True
    return mask


class DocumentTokenizer:
    """The checkpoint's tokenizer, framing each document as BOS ... EOS."""

    def __init__(self, tokenizer_dir: str):
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(
            os.path.join(tokenizer_dir, "tokenizer.json")
        )
        with open(os.path.join(tokenizer_dir, "tokenizer_config.json")) as fh:
            config = json.load(fh)
        self.bos_id = self._special_id(config["bos_token"])
        self.eos_id = self._special_id(config["eos_token"])

    def _special_id(self, token) -> int:
        content = token["content"] if isinstance(token, dict) else token
        token_id = self._tokenizer.token_to_id(content)
        if token_id is None:
            raise ValueError(f"special token {content!r} is not in the vocabulary")
        return token_id

    def __call__(self, texts: list[str]) -> list[list[int]]:
        encodings = self._tokenizer.encode_batch(texts, add_special_tokens=False)
        return [[self.bos_id, *encoding.ids, self.eos_id] for encoding in encodings]


def write_indexed_dataset(
    prefix: str, documents: Iterable[list[int]], vocab_size: int
) -> int:
    """Write one document per entry; returns the token count."""
    from megatron.core.datasets.indexed_dataset import DType, IndexedDatasetBuilder

    builder = IndexedDatasetBuilder(
        prefix + ".bin", dtype=DType.optimal_dtype(vocab_size)
    )
    tokens = 0
    for document in documents:
        builder.add_document(np.asarray(document), [len(document)])
        tokens += len(document)
    builder.finalize(prefix + ".idx")
    return tokens


def check_indexed_dataset(prefix: str, documents: list[list[int]]) -> None:
    from megatron.core.datasets.indexed_dataset import IndexedDataset

    dataset = IndexedDataset(prefix)
    if len(dataset) != len(documents):
        raise RuntimeError(
            f"{prefix}: {len(dataset)} documents read back, {len(documents)} written"
        )
    for index in (0, len(documents) // 2, len(documents) - 1):
        if dataset[index].tolist() != documents[index]:
            raise RuntimeError(
                f"{prefix}: document {index} differs after reading it back"
            )


def build(
    parquet: str,
    tokenizer_dir: str,
    out: str,
    *,
    valid_problems: int,
    seed: int,
    vocab_size: int,
) -> dict:
    prompts, rows = read_unique_prompts(parquet)
    is_valid = validation_mask(len(prompts), valid_problems, seed)
    tokenizer = DocumentTokenizer(tokenizer_dir)
    documents = tokenizer(prompts)
    max_id = max(max(document) for document in documents)
    if max_id >= vocab_size:
        raise ValueError(
            f"token id {max_id} is outside the model vocabulary of {vocab_size}"
        )

    os.makedirs(out, exist_ok=True)
    splits = {
        "train": [
            document
            for document, valid in zip(documents, is_valid, strict=True)
            if not valid
        ],
        "valid": [
            document
            for document, valid in zip(documents, is_valid, strict=True)
            if valid
        ],
    }
    summary = {}
    for split, split_documents in splits.items():
        prefix = os.path.join(out, DATASETS[split])
        tokens = write_indexed_dataset(prefix, split_documents, vocab_size)
        check_indexed_dataset(prefix, split_documents)
        summary[split] = {
            "dataset": DATASETS[split],
            "problems": len(split_documents),
            "tokens": tokens,
        }

    manifest = {
        "source": {
            "path": os.path.abspath(parquet),
            "sha256": sha256(parquet),
            "rows": rows,
        },
        "tokenizer": {
            "dir": os.path.abspath(tokenizer_dir),
            "tokenizer.json sha256": sha256(
                os.path.join(tokenizer_dir, "tokenizer.json")
            ),
            "bos_id": tokenizer.bos_id,
            "eos_id": tokenizer.eos_id,
            "vocab_size": vocab_size,
            "max_token_id": max_id,
        },
        "unique_problems": len(prompts),
        "valid_seed": seed,
        "splits": summary,
        "files": {
            name: sha256(os.path.join(out, name))
            for dataset in DATASETS.values()
            for name in (dataset + ".bin", dataset + ".idx")
        },
    }
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--parquet", required=True, help="raw dapo-math-17k.parquet")
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="directory with tokenizer.json and tokenizer_config.json",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--valid-problems", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--vocab-size", type=int, default=129280)
    args = parser.parse_args()
    manifest = build(
        args.parquet,
        args.tokenizer,
        args.out,
        valid_problems=args.valid_problems,
        seed=args.seed,
        vocab_size=args.vocab_size,
    )
    print(
        json.dumps(
            {key: manifest[key] for key in ("unique_problems", "splits")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
