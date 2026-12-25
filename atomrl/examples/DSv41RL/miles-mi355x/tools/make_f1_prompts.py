# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prompts for the timing runs (L1-L4): AtomRL's prompts in AtomRL's order, as a Miles prompt file.

AtomRL's full-parameter example shuffles data/dsv41rl/dapo17k_train.parquet (../../prepare_data.py) with
torch.randperm(seed 10086) and takes 16 problems a step. This writes the first 16 x STEPS of them, rendered with the
model's chat template in thinking mode, one JSON line each ({"prompt", "label", "metadata"}), for Miles with
--input-key prompt --label-key label and no second template or shuffle (driver/miles_cmd.py).

Checks: 8 x the prompt tokens of each step equal the input_tokens AtomRL logged for that step (the table below,
steps 1-30 of the 80-step reference run), i.e. the same prompts in the same order; with --miles, Miles' own
Dataset reads the file back unchanged. The levels' runs used STEPS=3 (L1-L3) and STEPS=24 (L4).

Usage: python3 make_f1_prompts.py TRAIN_PARQUET MODEL_DIR STEPS OUT_JSONL [--miles MILES_SRC]
"""

import argparse
import hashlib
import json
import sys

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

# AtomRL input_tokens (prompt tokens x 8 samples) for steps 1-30 of the reference run (repro/data/f1/steps.csv).
# fmt: off
F1_INPUT = [20640, 20744, 22528, 19000, 21152, 23104, 21064, 21648, 21416, 21984, 18376, 19904, 17056, 20504, 20656,
            22712, 22440, 18528, 20064, 24688, 23008, 24488, 19648, 19560, 22992, 20024, 25096, 21224, 21544, 23216]
# fmt: on


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("train_parquet")
    p.add_argument("model_dir")
    p.add_argument("steps", type=int)
    p.add_argument("out_jsonl")
    p.add_argument(
        "--miles", help="Miles source tree: read the file back with Miles' Dataset"
    )
    a = p.parse_args()
    assert 1 <= a.steps <= len(F1_INPUT)
    if a.miles:
        sys.path.insert(0, a.miles)
        from miles.utils.hf_config import register_hf_config_aliases

        register_hf_config_aliases()
    tab = pq.read_table(a.train_parquet)
    perm = torch.randperm(
        len(tab), generator=torch.Generator().manual_seed(10086)
    ).tolist()
    assert perm[:8] == [7644, 13153, 4174, 9087, 16778, 7544, 8069, 3754]
    tok = AutoTokenizer.from_pretrained(
        a.model_dir, trust_remote_code=True, local_files_only=True
    )
    samples = []
    for i in perm[: 16 * a.steps]:
        row = tab.slice(i, 1).to_pylist()[0]
        prompt = tok.apply_chat_template(
            row["prompt"],
            tokenize=False,
            add_generation_prompt=True,
            thinking_mode="thinking",
        )
        ids = tok.encode(prompt, add_special_tokens=False)
        label = str(row["reward_model"]["ground_truth"])
        assert label and len(ids) <= 1024
        meta = {
            "row": i,
            "num_tokens": len(ids),
            "token_sha": sha(json.dumps(ids)),
            "label_sha": sha(label),
        }
        samples.append({"prompt": prompt, "label": label, "metadata": meta})
    for s in range(a.steps):
        got = 8 * sum(
            x["metadata"]["num_tokens"] for x in samples[16 * s : 16 * (s + 1)]
        )
        assert got == F1_INPUT[s], (
            "prompt tokens differ from AtomRL's",
            s + 1,
            got,
            F1_INPUT[s],
        )
    print(f"steps 1..{a.steps}: prompt tokens equal AtomRL's input_tokens")
    with open(a.out_jsonl, "x") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in samples)
    with open(a.out_jsonl) as f:
        print("wrote", a.out_jsonl, sha(f.read()))
    if a.miles:
        from miles.utils.data import Dataset
        from miles.utils.processing_utils import load_tokenizer

        t2 = load_tokenizer(a.model_dir, trust_remote_code=True)
        ds = Dataset(
            a.out_jsonl,
            t2,
            None,
            1024,
            prompt_key="prompt",
            label_key="label",
            apply_chat_template=False,
        )
        assert len(ds.samples) == len(samples)
        assert all(
            y.prompt == x["prompt"] and y.label == x["label"]
            for x, y in zip(samples, ds.samples)
        )
        print("Miles Dataset reads it back unchanged")


if __name__ == "__main__":
    main()
