# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prepare revision-pinned models, filtered datasets, and 32 unique prompts."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

REVISIONS = {
    "qwen": "b968826d9c46dd6066d109eabc6255188de91218",
    "dspark": "03326e5043815da1f81b109078b2889737c26017",
    "dapo_math": "65877096c24ffa7abc4e4fa5edb95cf3413a5674",
    "aime": "aa49075e24ad594b79fdf0bdcefa735c2181be67",
}


def canonical_prompt_content(row: Mapping[str, Any]) -> str:
    """Serialize only prompt content canonically for stable deduplication."""
    if "prompt" not in row:
        raise ValueError("dataset row has no prompt field")
    return json.dumps(
        row["prompt"],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def select_unique_prompt_indices(
    rows: Iterable[Mapping[str, Any]], *, count: int = 32
) -> list[int]:
    """Select the first ``count`` rows with unique canonical prompt content."""
    selected: list[int] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        prompt = canonical_prompt_content(row)
        if prompt in seen:
            continue
        seen.add(prompt)
        selected.append(index)
        if len(selected) == count:
            return selected
    raise ValueError(f"dataset contains fewer than {count} unique prompt contents")


def validate_unique_prompt_rows(
    rows: Sequence[Mapping[str, Any]], *, count: int = 32
) -> None:
    """Validate a pre-existing fixed prompt dataset."""
    if len(rows) != count:
        raise ValueError(f"fixed prompt dataset must contain exactly {count} rows")
    unique = {canonical_prompt_content(row) for row in rows}
    if len(unique) != count:
        raise ValueError(
            f"fixed prompt dataset must contain exactly {count} unique prompt contents"
        )


def main(data_root: str) -> None:
    from datasets import Dataset, load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    root = Path(data_root).expanduser().resolve()
    models = root / "models"
    out = root / "data_cached" / "qwen3-8b-maxprompt4096"
    models.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        "Qwen/Qwen3-8B",
        revision=REVISIONS["qwen"],
        local_dir=models / "Qwen3-8B",
    )
    snapshot_download(
        "deepseek-ai/dspark_qwen3_8b_block7",
        revision=REVISIONS["dspark"],
        local_dir=models / "dspark_qwen3_8b_block7",
    )
    tokenizer = AutoTokenizer.from_pretrained(models / "Qwen3-8B")

    def prompt_length(row: Mapping[str, Any]) -> int:
        encoded = tokenizer.apply_chat_template(
            row["prompt"], add_generation_prompt=True, tokenize=True
        )
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return len(ids)

    def prepare(repo: str, revision: str, destination: Path) -> Dataset:
        if destination.exists():
            print(f"[skip] {destination}")
            return Dataset.from_parquet(str(destination))
        dataset = load_dataset(repo, revision=revision, split="train")
        filtered = dataset.filter(
            lambda row: prompt_length(row) <= 4096,
            num_proc=max(1, min(64, (os.cpu_count() or 8) // 4)),
        )
        temporary = destination.with_suffix(".tmp.parquet")
        filtered.to_parquet(str(temporary))
        temporary.replace(destination)
        print(f"[write] {destination}: {len(dataset)} -> {len(filtered)}")
        return filtered

    train = prepare(
        "BytedTsinghua-SIA/DAPO-Math-17k",
        REVISIONS["dapo_math"],
        out / "dapo-math-17k.filtered.parquet",
    )
    aime = prepare(
        "BytedTsinghua-SIA/AIME-2024",
        REVISIONS["aime"],
        out / "aime-2024.filtered.parquet",
    )
    if len(aime) != 960:
        raise RuntimeError(
            f"expected the existing 960-row AIME semantics, got {len(aime)}"
        )

    fixed = out / "dapo-math-fixed-prompts32.parquet"
    rebuild = not fixed.exists()
    if fixed.exists():
        existing = Dataset.from_parquet(str(fixed))
        try:
            validate_unique_prompt_rows(existing, count=32)
            print(f"[skip] {fixed}: 32 unique prompt contents verified")
        except ValueError as exc:
            print(f"[rebuild] {fixed}: {exc}")
            rebuild = True
    if rebuild:
        indices = select_unique_prompt_indices(train, count=32)
        selected = train.select(indices)
        validate_unique_prompt_rows(selected, count=32)
        temporary = fixed.with_suffix(".tmp.parquet")
        selected.to_parquet(str(temporary))
        temporary.replace(fixed)
        print(f"[write] {fixed}: 32 unique fixed prompt contents")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {Path(sys.argv[0]).name} DATA_ROOT")
    main(sys.argv[1])
