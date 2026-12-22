# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Split DAPO-Math-17k into the training set and the validation set of the DSv41RL examples.

Reads the filtered DAPO-Math-17k that examples/DAPO/tools/prepare_data.py writes (it repeats
each problem about 100 times), keeps each distinct prompt once, holds 256 of them out and trains
on the rest, so no copy of a validation problem reaches the training stream. The evaluation takes
128 of the 256 (verl #8403's evaluation: 128 problems x 8 samples).

    python3 examples/DSv41RL/prepare_data.py --data-root "$DATA_ROOT"

Produces, under the data root:

    data/dsv41rl/dapo17k_train.parquet        17,142 problems
    data/dsv41rl/dapo17k_heldout256.parquet   256 problems
    data/dsv41rl/dapo17k_heldout128.parquet   128 of them, the evaluation set
    data/dsv41rl/split.json                   sizes, seeds and the source
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

SOURCE = "data_cached/qwen3-8b-maxprompt1024/dapo-math-17k.filtered.parquet"
OUT = "data/dsv41rl"
SPLIT_SEED, HELDOUT = 20261209, 256
EVAL_SEED, EVAL = 20261210, 128


def main() -> None:
    import numpy as np
    import pandas as pd

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
    args = p.parse_args()
    if not args.data_root:
        p.error("--data-root (or DATA_ROOT) is required")
    root = Path(args.data_root)
    out = root / OUT
    files = [out / n for n in ("dapo17k_train.parquet", "dapo17k_heldout256.parquet",
                               "dapo17k_heldout128.parquet", "split.json")]  # fmt: skip
    if all(f.exists() for f in files):
        print(f"[skip] {out} is complete")
        return
    src = root / SOURCE
    if not src.exists():
        raise FileNotFoundError(f"{src}: run examples/DAPO/tools/prepare_data.py first")

    df = pd.read_parquet(src)
    key = df["prompt"].astype(str)
    uniq = df.loc[~key.duplicated()].reset_index(drop=True)
    pick = np.random.default_rng(SPLIT_SEED).choice(
        len(uniq), size=HELDOUT, replace=False
    )
    held = uniq.iloc[np.sort(pick)].reset_index(drop=True)
    train = uniq.drop(index=pick).reset_index(drop=True)
    sub = np.sort(
        np.random.default_rng(EVAL_SEED).choice(len(held), size=EVAL, replace=False)
    )
    evals = held.iloc[sub].reset_index(drop=True)
    train_prompts = set(train["prompt"].astype(str))
    assert not set(held["prompt"].astype(str)) & train_prompts
    assert evals["prompt"].astype(str).nunique() == EVAL

    out.mkdir(parents=True, exist_ok=True)
    for frame, path in zip((train, held, evals), files):
        tmp = path.with_suffix(".tmp.parquet")
        frame.to_parquet(tmp, index=False)
        tmp.rename(path)
    meta = {
        "source": SOURCE,
        "source_rows": len(df),
        "distinct_prompts": len(uniq),
        "split_seed": SPLIT_SEED,
        "train": len(train),
        "heldout": len(held),
        "eval_seed": EVAL_SEED,
        "eval": len(evals),
        "eval_rows_of_heldout": sub.tolist(),
    }
    files[3].write_text(json.dumps(meta, indent=2) + "\n")
    print({k: v for k, v in meta.items() if k != "eval_rows_of_heldout"})


if __name__ == "__main__":
    main()
