# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Data for dsv41-flash-fullparam-milesd22-2node: Miles' public convergence example, problem for problem.

Miles' DeepSeek-V4.1 convergence example trains on dapo-math-17k.jsonl (Hugging Face zhuzilin/dapo-math-17k,
17,398 problems whose prompt asks for the answer in \\boxed{}) with --rollout-shuffle: before the first step Miles
calls random.seed(42) and random.shuffle over the row indices (Dataset.shuffle, epoch 0, --rollout-seed 42), and step k
takes positions 16k..16k+15. This writes

  miles_d22_train.parquet    all 17,398 problems in that order, in AtomRL's schema (read with reward.shuffle=false),
                             Miles' prompt text and label;
  miles_d22_heldout.parquet  AtomRL's 256 held-out problems with Miles' prompt text, less those among Miles' first
                             81 x 16 (236 problems);
  miles_d22_order.json       the row numbers of each of the 81 steps.

Each Miles problem is matched to AtomRL's own split (dapo17k_train + dapo17k_heldout256 from ../prepare_data.py) by
its text without the instruction paragraphs and its label, to place the held-out problems. With --miles-data-py the
order is also checked against Miles' own Dataset.shuffle source.

Usage: python3 prepare_miles_d22.py MILES_JSONL F1_TRAIN_PARQUET F1_HELDOUT_PARQUET OUT_DIR [--miles-data-py FILE]
"""

import argparse
import ast
import hashlib
import json
import random
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

STEPS, PER = 81, 16


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def body(content):
    paras = content.split("\n\n")
    assert paras[0].startswith("Solve the following math problem step by step."), paras[
        0
    ][:80]
    rest = paras[1:]
    if rest and rest[-1].startswith(
        "Remember to put your answer on its own line after"
    ):
        rest = rest[:-1]
    return "\n\n".join(rest)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("miles_jsonl")
    p.add_argument("f1_train")
    p.add_argument("f1_heldout")
    p.add_argument("out_dir")
    p.add_argument(
        "--miles-data-py",
        help="Miles' miles/utils/data.py, to check the order with its own shuffle",
    )
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Miles' read_file: line order, blank lines skipped.
    lines = Path(a.miles_jsonl).read_text(encoding="utf-8").split("\n")
    rows = [json.loads(x) for x in lines if x.strip()]
    n = len(rows)
    assert n == 17398, n
    random.seed(42)
    perm = list(range(n))
    random.shuffle(perm)
    if a.miles_data_py:
        src = Path(a.miles_data_py).read_text()
        cls = next(
            x
            for x in ast.parse(src).body
            if isinstance(x, ast.ClassDef) and x.name == "Dataset"
        )
        fn = next(
            x
            for x in cls.body
            if isinstance(x, ast.FunctionDef) and x.name == "shuffle"
        )
        ns = {"random": random}
        # Runs Miles' own Dataset.shuffle source (a file the user points at) to check the order.
        exec(textwrap.dedent(ast.get_source_segment(src, fn)), ns)  # noqa: S102
        stand = SimpleNamespace(
            origin_samples=list(range(n)), samples=list(range(n)), epoch_id=-1, seed=42
        )
        ns["shuffle"](stand, 0)
        assert stand.samples == perm, "Miles' Dataset.shuffle gives another order"
        print("order equals Miles' Dataset.shuffle(epoch 0, seed 42)")
    first = perm[: STEPS * PER]

    f1 = {}
    for split, path in (("train", a.f1_train), ("heldout", a.f1_heldout)):
        for r in pq.read_table(path).to_pylist():
            key = (
                body(r["prompt"][0]["content"]),
                str(r["reward_model"]["ground_truth"]),
            )
            f1.setdefault(key, []).append((split, r["extra_info"]["index"]))
    match = []
    for r in rows:
        assert len(r["prompt"]) == 1 and r["prompt"][0]["role"] == "user"
        hit = f1.get((body(r["prompt"][0]["content"]), str(r["label"])), [])
        match.append(hit[0] if len(hit) == 1 else None)
    assert all(
        match[k] for k in first
    ), "a problem among the first 81 x 16 has no unique match"

    schema = pa.schema(list(pq.read_table(a.f1_train).schema), metadata=None)

    def row(content, label, idx):
        return {
            "data_source": "math_dapo",
            "prompt": [{"content": content, "role": "user"}],
            "ability": "MATH",
            "reward_model": {"ground_truth": label, "style": "rule-lighteval/MATH_v2"},
            "extra_info": {"index": idx},
        }

    train = [
        row(
            rows[k]["prompt"][0]["content"],
            str(rows[k]["label"]),
            f"miles:{k}:" + (match[k][1] if match[k] else ""),
        )
        for k in perm
    ]
    pq.write_table(
        pa.Table.from_pylist(train, schema=schema), out / "miles_d22_train.parquet"
    )
    inv = {m[1]: k for k, m in enumerate(match) if m}
    first_set = set(first)
    held, dropped = [], 0
    for r in pq.read_table(a.f1_heldout).to_pylist():
        k = inv.get(r["extra_info"]["index"])
        assert k is not None, r["extra_info"]["index"]
        if k in first_set:
            dropped += 1
            continue
        held.append(
            row(
                rows[k]["prompt"][0]["content"],
                str(r["reward_model"]["ground_truth"]),
                r["extra_info"]["index"],
            )
        )
    pq.write_table(
        pa.Table.from_pylist(held, schema=schema), out / "miles_d22_heldout.parquet"
    )
    order = [
        {"step": s + 1, "miles_step": s, "miles_rows": first[s * PER : (s + 1) * PER]}
        for s in range(STEPS)
    ]
    (out / "miles_d22_order.json").write_text(json.dumps(order, indent=0))
    print(
        f"train {len(train)} rows, held-out {len(held)} rows ({dropped} among the first {STEPS * PER} left out)"
    )
    for name in (
        "miles_d22_train.parquet",
        "miles_d22_heldout.parquet",
        "miles_d22_order.json",
    ):
        print(sha(out / name), name)


if __name__ == "__main__":
    main()
