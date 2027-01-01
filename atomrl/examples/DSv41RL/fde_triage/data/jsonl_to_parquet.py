# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Any JSONL of prompts and right labels -> the training parquet.

  python3 jsonl_to_parquet.py IN.jsonl OUT.parquet [--model DIR] [--prompt-field ...]

A line is an object with
  prompt      the text, or a list of chat messages {"role", "content"}
  answer      the right label, or a list of them; [] marks a row that only holds its place
  candidates  the labels to choose from (or --candidates FILE, one a line, for every row)
  id, group   optional; kept in extra_info
The field names can be changed. The parquet has the columns the trainer reads (FORMAT.md), one row a line in the same order: the order matters, since a run's shuffle permutes row
numbers. With --model, each prompt is counted in tokens under the model's chat template, and each
label is checked to start and end on token borders after the answer's opening.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
SCHEMA = pa.schema(
    [
        ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
        ("reward_model", pa.struct([("ground_truth", pa.string())])),
        ("extra_info", pa.struct([("index", pa.string()), ("group", pa.string())])),
    ]
)  # fmt: skip


def messages(prompt) -> list[dict[str, str]]:
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    if not prompt or not all(
        isinstance(m, dict)
        and isinstance(m.get("role"), str)
        and isinstance(m.get("content"), str)
        for m in prompt
    ):
        raise ValueError("prompt is neither text nor a list of {role, content}")
    return [{"role": m["role"], "content": m["content"]} for m in prompt]


def convert(line: dict, number: int, args: argparse.Namespace, shared: list[str]):
    """One line as a row of SCHEMA. ValueError says what is wrong with it."""
    answer = line.get(args.answer_field)
    answer = [answer] if isinstance(answer, str) else answer
    candidates = [str(c) for c in line.get(args.candidates_field) or shared]
    if not isinstance(answer, list) or not all(
        isinstance(a, str) and a.strip() for a in answer
    ):
        raise ValueError("no answer")
    if len(set(candidates)) != len(candidates):
        raise ValueError("a candidate is listed twice")
    if set(answer) - set(candidates):
        raise ValueError("an answer is not among the candidates")
    group = line.get(args.group_field)
    return {
        "prompt": messages(line.get(args.prompt_field)),
        "reward_model": {
            "ground_truth": json.dumps(
                {"owners": answer, "candidates": candidates}, ensure_ascii=False
            )
        },
        "extra_info": {
            "index": str(line.get(args.id_field, number)),
            "group": None if group is None else str(group),
        },
    }


def token_report(rows: list[dict], model: str, limit: int) -> list[int]:
    """The rows whose prompt is longer than *limit* tokens; raises on a label that
    does not tokenize on its own."""
    from label_sft.rows import answer_format, label_row, owners
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    # As the examples' configs format it (policy.generation.chat_template_kwargs).
    template = {"thinking_mode": "thinking", "reasoning_effort": "low"}
    lengths = [
        len(
            tok(
                tok.apply_chat_template(
                    r["prompt"], tokenize=False, add_generation_prompt=True, **template
                ),
                add_special_tokens=False,
            )["input_ids"]
        )
        for r in rows
    ]
    for label in sorted({x for r in rows for x in owners(r["reward_model"])}):
        label_row(tok, [], label, *answer_format())
    print(
        f"prompt tokens: mean {sum(lengths) / len(lengths):.0f}, longest {max(lengths)}"
    )
    return [i for i, n in enumerate(lengths) if n > limit]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    for name in ("prompt", "answer", "candidates", "id", "group"):
        p.add_argument(f"--{name}-field", default=name)
    p.add_argument(
        "--candidates", type=Path, help="labels for every row without its own"
    )
    p.add_argument("--model", help="tokenizer directory; checks lengths and labels")
    p.add_argument("--max-prompt-tokens", type=int, default=8192)
    p.add_argument(
        "--drop-long", action="store_true", help="leave too long prompts out"
    )
    args = p.parse_args()
    shared = (
        [x.strip() for x in args.candidates.read_text().splitlines() if x.strip()]
        if args.candidates
        else []
    )
    rows = []
    with open(args.source, encoding="utf-8") as f:
        for number, text in enumerate(f, 1):
            if not text.strip():
                continue
            try:
                rows.append(convert(json.loads(text), number, args, shared))
            except (ValueError, TypeError, AttributeError) as e:
                sys.exit(f"{args.source}:{number}: {e}")
    if not rows:
        sys.exit(f"{args.source}: no rows")
    if args.model:
        long = token_report(rows, args.model, args.max_prompt_tokens)
        if long and not args.drop_long:
            sys.exit(
                f"{len(long)} prompts are longer than {args.max_prompt_tokens} tokens, "
                f"rows {long[:8]}: shorten them, or pass --drop-long"
            )
        rows = [r for i, r in enumerate(rows) if i not in set(long)]
        print(f"dropped as too long: {len(long)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), args.out)
    count = Counter(
        len(json.loads(r["reward_model"]["ground_truth"])["owners"]) for r in rows
    )
    print(
        f"{args.out}: {len(rows)} rows, {count[1]} with one right label (these train), "
        f"{len(rows) - count[1]} with none or several (kept, not trained)"
    )


if __name__ == "__main__":
    main()
